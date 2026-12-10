"""EFlow and EFM for variable-length language generation.

per-position local time: each position i has insertion time tau_i, local
time t_local_i = (t - tau_i) / (1 - tau_i), state x_i(t) = (1-t_local)*z +
t_local*onehot(x1_i), noise levels sigma_i = 1 - t_local_i. eflow is standard
flow matching; efm is flow map via psd/lsd self-distillation.
"""

import collections
import itertools
import os
import sys

import hydra
import lightning as L
import numpy as np
import omegaconf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from flm import utils as flm_utils
from flm import metrics as flm_metrics
from flm import models
import copy
from dataclasses import dataclass
from typing import Optional


@dataclass
class Loss:
    """training loss container (avoids circular import via flm dataloader)."""
    loss: torch.FloatTensor
    nlls: torch.FloatTensor
    prior_loss: torch.FloatTensor
    num_tokens: torch.FloatTensor

from eflow.augmentation import (
    PerPositionInterpolant, AugmentedState, build_insertion_schedule,
    compute_noise_levels_at_time, compute_local_times_at_time,
)
from eflow.backbone import (ExpandingDiT, InsertionHead, InsertionContentHead,
                             LengthHead)
from eflow.utils import sphere_normalize, exp_map, sphere_velocity_exact
from eflow.spline import get_interpolant
from adaptive_kl import adaptive_kl_weight
from types import SimpleNamespace


def stopgrad(x):
    """stop gradient."""
    return x.detach()


def _allocate_gap_counts(weights, counts):
    """Allocate each row's sampled count across its valid gaps."""
    gaps = torch.zeros_like(weights, dtype=torch.long)
    max_count = int(counts.max())
    if max_count:
        draws = torch.multinomial(weights, max_count, replacement=True)
        keep = torch.arange(max_count, device=weights.device) < counts[:, None]
        gaps.scatter_add_(1, draws, keep.long())
    return gaps


class ExpandingLanguageModel(L.LightningModule):
    """base class: per-position local time, each position has its own sigma_i."""

    def __init__(self, config, tokenizer):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self.num_tokens = config.model.length  # sequence length L

        # exp is for the polynomial schedule (concave => early insertion);
        # ignored by other schedule types
        insertion_schedule = build_insertion_schedule(
            schedule_type=getattr(config.algo, 'insertion_schedule', 'cosine'),
            insert_end=getattr(config.algo, 'insert_end', 1.0),
            min_val=getattr(config.algo, 'schedule_min', 1e-4),
            max_val=getattr(config.algo, 'schedule_max', 1.0),
            exp=getattr(config.algo, 'schedule_exp', 0.5),
            midpoint_mass=config.algo.get('schedule_midpoint_mass', 0.5),
            beta_shape=config.algo.get('schedule_beta_shape'),
            uniform_mass=config.algo.get('schedule_uniform_mass'),
        )
        # optional anchoring of special tokens (bos/eos) so they're never
        # deleted: 'present' keeps them always-active under the noise
        # schedule, 'clean' pins them to one-hot for the whole trajectory
        anchor_mode = getattr(config.algo, 'anchor_special_mode', 'none')
        anchor_token_ids: list = []
        if anchor_mode != 'none':
            # Anchors occupy fixed prefix positions. Override the IDs for variable-position terminators.
            cfg_ids = getattr(config.algo, 'anchor_token_ids', None)
            if cfg_ids:
                anchor_token_ids = [int(i) for i in cfg_ids]
            else:
                for attr in ('bos_token_id', 'cls_token_id',
                             'eos_token_id', 'sep_token_id'):
                    tok_id = getattr(self.tokenizer, attr, None)
                    if tok_id is not None and tok_id not in anchor_token_ids:
                        anchor_token_ids.append(int(tok_id))
        # interpolant geometry: 'linear' (default) or 'spherical' (s-flm)
        self.interpolant_type = getattr(config.algo, 'interpolant', 'linear')
        # optional non-linear mixing coefficient (path geometry), independent of
        # the tau<->t noise reparam. 'linear' (default) -> None -> existing
        # straight-line lerp untouched; other schedules remap the per-position
        # mixing via spline.Interpolant and require the linear geometry.
        self.mixing_schedule = getattr(config.algo, 'mixing_schedule', 'linear')
        if self.mixing_schedule != 'linear':
            assert self.interpolant_type == 'linear', (
                "mixing_schedule != 'linear' requires algo.interpolant='linear' "
                f"(got {self.interpolant_type!r})")
            self.mixing_interp = get_interpolant(SimpleNamespace(
                interp_type=self.mixing_schedule,
                vocab_size=self.vocab_size,
                interp_mixing_alpha=getattr(
                    config.algo, 'interp_mixing_alpha', 0.5),
                argmax_quadratic_eps=getattr(
                    config.algo, 'argmax_quadratic_eps', 0.05),
                argmax_quadratic_right_eps=config.algo.get('argmax_quadratic_right_eps')))
            # register the spline as a submodule so lightning moves its float64
            # buffers to the model device with .to() (no-op for cosine)
            if self.mixing_interp._spline is not None:
                self._mixing_spline = self.mixing_interp._spline
            # (B) per_position_adaln recovers the true per-position local time
            # from sigma = 1 - beta(local); precompute a monotone grid to invert
            # beta (torch-native, so it stays jvp-safe). 4097 pts -> ~2e-4 error.
            _g = torch.linspace(0.0, 1.0, 4097, dtype=torch.float64)
            _b = self.mixing_interp.beta(_g).to(torch.float64).clamp(0.0, 1.0)
            _b = torch.cummax(_b, dim=0).values  # enforce monotone for searchsorted
            self.register_buffer('_beta_inv_x', _b.float(), persistent=False)
            self.register_buffer('_beta_inv_y', _g.float(), persistent=False)
        else:
            self.mixing_interp = None
        # version A: optional token-importance insertion ordering. load the
        # (vocab_size,) score table once; 'random' (default) loads nothing.
        insertion_order_mode = getattr(
            config.algo, 'insertion_order_mode', 'random')
        importance_scores = None
        if insertion_order_mode == 'importance':
            imp_path = getattr(config.algo, 'importance_path', '')
            if not imp_path:
                raise ValueError(
                    "insertion_order_mode='importance' requires "
                    "algo.importance_path")
            importance_scores = torch.load(
                imp_path, map_location='cpu').float()
            assert importance_scores.shape[0] == self.vocab_size, (
                f"importance table {tuple(importance_scores.shape)} != "
                f"vocab {self.vocab_size}")
        self.augmentation = PerPositionInterpolant(
            insertion_schedule=insertion_schedule,
            vocab_size=self.vocab_size,
            pad_token=getattr(config.algo, 'pad_token', -1),
            noise_scale=getattr(config.algo, 'noise_scale', 1.0),
            compact=getattr(config.algo, 'compact_augmentation', True),
            anchor_token_ids=anchor_token_ids,
            anchor_mode=anchor_mode,
            interpolant_type=self.interpolant_type,
            slerp_eps=getattr(config.algo, 'slerp_eps', 1e-6),
            insertion_order_mode=insertion_order_mode,
            importance_scores=importance_scores,
            importance_descending=getattr(
                config.algo, 'importance_descending', True),
            ar_noise=getattr(config.algo, 'ar_noise', 0.0),
            mixing_interp=self.mixing_interp,
            fixed_length_fraction=getattr(
                config.algo, 'fixed_length_fraction', 0.0),
            tau_rescale_min=getattr(config.algo, 'tau_rescale_min', 1.0),
        )

        self.backbone = ExpandingDiT(config, vocab_size=self.vocab_size)

        # optional learned insertion head (must be before EMA)
        self.learned_insertion = getattr(config.algo, 'learned_insertion', False)
        self.insertion_loss_weight = getattr(
            config.algo, 'insertion_loss_weight', 1.0)
        # stop-gradient: when True the insertion head reads detached backbone
        # features, so insertion-loss gradients don't flow into the shared
        # denoiser backbone (protects flow-map quality)
        self.detach_insertion_head = getattr(
            config.algo, 'detach_insertion_head', False)
        # integrated-count supervision: when False (default) the head is a
        # per-gap rate λ_g at time s; when True off-diagonal samples are
        # supervised against integrated_gap_counts (activations over (s, t])
        # with no schedule weighting. only the efm student uses this
        self.integrated_insertion = getattr(
            config.algo, 'integrated_insertion', False)
        # insertion-head mode for off-diagonal supervision. back-compat:
        # 'integrated' iff integrated_insertion else 'rate'. 'distribution'
        # and 'conditioned_count' factor the total M(s,t)=L·(a(t)−a(s)) into
        # the head's loss target or its input
        mode_cfg = getattr(config.algo, 'insertion_head_mode', None)
        if mode_cfg is None or mode_cfg == 'rate':
            self.insertion_head_mode = (
                'integrated' if self.integrated_insertion else 'rate')
        else:
            self.insertion_head_mode = mode_cfg
        assert self.insertion_head_mode in (
            'rate', 'integrated', 'distribution', 'conditioned_count'), \
            f"unknown insertion_head_mode: {self.insertion_head_mode}"
        # interval law for the distribution head's sampler. 'poisson' keeps the
        # legacy poisson(m_step·π) draw with an unconditional total m_step=L·Δa.
        # 'binomial' uses the exact conditional interval law: per-gap
        # binomial(L−n_active, Δa/(1−a_curr)·π_g), mean (L−n)·Δa/(1−a)·π_g, which
        # is self-capping as n_active→L. sampling-only (π is trained the same).
        self.insertion_interval_law = getattr(
            config.algo, 'insertion_interval_law', 'poisson')
        assert self.insertion_interval_law in ('poisson', 'binomial'), \
            f"unknown insertion_interval_law: {self.insertion_interval_law}"
        if self.learned_insertion:
            dim = config.model.hidden_size
            cond_dim = config.model.cond_dim
            self.insertion_head = InsertionHead(
                dim, cond_dim,
                use_m_conditioning=(
                    self.insertion_head_mode == 'conditioned_count'),
                init_gap_rate=getattr(
                    config.algo, 'insertion_head_init_rate', None))
        else:
            self.insertion_head = None
        # length-belief head (option B): predicts E[L_target] so the sampler
        # anchors the insertion count to the target length instead of the buffer
        # width -> stops at the true length (negative feedback) instead of
        # over-inserting to L. off by default. requires the insertion head.
        self.use_length_head = bool(
            getattr(config.algo, 'length_head', False))
        if self.use_length_head and self.learned_insertion:
            self.length_head = LengthHead(
                config.model.hidden_size, config.model.cond_dim,
                self.num_tokens)
        else:
            self.length_head = None
        self.length_loss_weight = float(
            getattr(config.algo, 'length_loss_weight', 1.0))
        # learned insertion prior (context-conditioned v-space mean shift).
        # default off => head not built, no aux loss, fresh source = pure noise.
        self.learned_insert_prior = bool(getattr(
            config.algo, 'learned_insert_prior', False))
        if self.learned_insert_prior:
            self.insert_content_head = InsertionContentHead(
                d_model=config.model.hidden_size,
                vocab_size=self.vocab_size,
                cond_dim=config.model.cond_dim)
        else:
            self.insert_content_head = None
        self.insert_prior_loss_weight = float(getattr(
            config.algo, 'insert_prior_loss_weight', 1.0))
        self.insert_prior_sigma = float(getattr(
            config.algo, 'insert_prior_sigma', 1.0))
        self.insert_prior_detach = bool(getattr(
            config.algo, 'insert_prior_detach', True))
        self.insert_prior_warmup_steps = int(getattr(
            config.algo, 'insert_prior_warmup_steps', 2000))
        # insertion-head training knobs (#3-#5). defaults are no-ops.
        self.insertion_head_warmup_steps = int(getattr(
            config.algo, 'insertion_head_warmup_steps', 0))
        self.insertion_head_lr_mult = float(getattr(
            config.algo, 'insertion_head_lr_mult', 1.0))
        self.insertion_loss_pos_weight = float(getattr(
            config.algo, 'insertion_loss_pos_weight', 1.0))

        if config.algo.get('freeze_eflow_backbone', False):
            if config.algo.name not in ('eflow', 'bflm') or self.insertion_head is None:
                raise ValueError("A frozen EFlow backbone requires a learned insertion head.")
            self.backbone.requires_grad_(False)

        if config.training.ema > 0:
            self.ema = models.ema.ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)
        else:
            self.ema = None

        # time reparameterization luts (tau <-> t). time_reparam='auto' enables
        # the global warp only for mixing_schedule=linear: a non-linear beta
        # already linearizes per-position argmax recovery in local time, so
        # stacking the global warp double-concentrates commitment. luts are
        # always built (the frozen flm teacher stays in the warped convention).
        _tr = str(getattr(config.algo, 'time_reparam', 'auto')).lower()
        self.use_time_reparam = ((self.mixing_interp is None) if _tr == 'auto'
                                 else _tr in ('true', '1', 'yes'))
        self.lut_a2g, self.lut_g2a = flm_utils.build_luts(K=self.vocab_size)
        fmlm_grid = config.algo.get('fmlm_content_clock', False)
        self.content_signal_clock = fmlm_grid or config.algo.get('content_signal_clock', False)
        if self.content_signal_clock:
            if (self.mixing_interp is None or self.augmentation.noise_scale != 1.
                    or not config.algo.get('per_position_adaln', False)):
                raise ValueError("FMLM content time requires unit noise and per-position nonlinear mixing.")
            if fmlm_grid and config.algo.get('max_growth_intervals', 0) != 1:
                raise ValueError("The released FMLM grid requires one growth interval.")
            signal = np.linspace(0., 1., 16385)
            clock = torch.as_tensor(self.lut_g2a(signal).clip(0., 1.), dtype=torch.float32)
            self.register_buffer('_fmlm_content_times', clock, persistent=False)

        self.t_min = getattr(config.algo, 't_min', 0.0)
        self.t_max = getattr(config.algo, 't_max', 1.0)
        self.lr = config.optim.lr
        self.antithetic_sampling = config.training.antithetic_sampling
        self.neg_infinity = -1000000.0

        # gradient surgery (pcgrad): diagonal loss takes priority, the
        # distillation gradient's conflicting component is projected out.
        # needs two backward passes -> manual optimization. psd + single
        # device only. off by default.
        self.gradient_surgery = getattr(config.algo, 'gradient_surgery', False)
        if self.gradient_surgery:
            self.automatic_optimization = False
            self.gradient_surgery_clip = float(
                getattr(config.algo, 'gradient_surgery_clip', 1.0))
            # manual optimization forbids trainer.accumulate_grad_batches>1, so
            # accumulation is done in-loop with this factor instead
            self._gs_accum = int(
                getattr(config.algo, 'gradient_surgery_accum', 1))

        # metrics: lighter model for training val, full model for final eval
        val_ppl_model = getattr(
            config.eval, 'val_gen_ppl_model', 'gpt2')
        self.metrics = flm_metrics.Metrics(
            gen_ppl_eval_model_name_or_path=val_ppl_model,
            eval_ppl_batch_size=getattr(
                config.eval, 'perplexity_batch_size', 8))

        # per-step gen-ppl / sample-entropy buckets so one val epoch can
        # evaluate the same checkpoint at multiple sampling.steps values.
        # the first step count keeps the canonical metrics slots so legacy
        # val/gen_ppl logging stays stable; each extra step count gets its
        # own deep-copied torchmetrics instance with separate all_reduce
        steps_cfg = config.sampling.steps
        steps_list = (list(steps_cfg)
                      if isinstance(steps_cfg, (list, omegaconf.ListConfig))
                      else [steps_cfg])
        self._eval_step_counts = sorted({int(s) for s in steps_list})
        self._gen_ppl_by_steps: dict = {}
        self._entropy_by_steps: dict = {}
        for i, k in enumerate(self._eval_step_counts):
            if i == 0:
                self._gen_ppl_by_steps[k] = self.metrics.gen_ppl
                self._entropy_by_steps[k] = self.metrics.sample_entropy
            else:
                self._gen_ppl_by_steps[k] = copy.deepcopy(self.metrics.gen_ppl)
                self._entropy_by_steps[k] = copy.deepcopy(
                    self.metrics.sample_entropy)
        self._last_val_samples_by_steps: dict = {}
        self._last_val_text_by_steps: dict = {}

        self.sampling_eps = getattr(config.training, 'sampling_eps', 1e-5)

        # pad-logit suppression: stop the model from emitting pad as a
        # content token. training ce only rewards true-token mass and
        # leaves pad unconstrained, so without this pad leaks through the
        # euler trajectory. disabled when there's no pad_token_id or opted out
        suppress_pad = bool(getattr(
            config.algo, 'suppress_pad_logit', True))
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if (suppress_pad and pad_id is not None
                and 0 <= int(pad_id) < self.vocab_size):
            self._content_pad_id = int(pad_id)
        else:
            self._content_pad_id = None

        # checkpoint resumption tracking
        self._is_resuming = (
            getattr(config.checkpointing, 'resume_from_ckpt', False)
            and getattr(config.checkpointing, 'resume_ckpt_path', None) is not None
            and flm_utils.fsspec_exists(config.checkpointing.resume_ckpt_path))
        self._pending_ema_state = None
        self.fast_forward_epochs = None
        self.fast_forward_batches = None

    def _get_parameters(self):
        params = list(self.backbone.parameters())
        if self.insertion_head is not None:
            params += list(self.insertion_head.parameters())
        if self.length_head is not None:
            params += list(self.length_head.parameters())
        if self.insert_content_head is not None:
            params += list(self.insert_content_head.parameters())
        return params

    def _apply_edm_weighting(self, loss, s, t=None):
        # edm uncertainty weighting (karras edm2): loss/exp(w) + w, balancing
        # per-timestep gradient magnitude. single-time when t is None (a
        # constant second time is fed); two-time (s,t) otherwise.
        net = self.backbone.learnable_loss_weighting
        s_flat = s.reshape(-1)
        t_flat = torch.ones_like(s_flat) if t is None else t.reshape(-1)
        w = net(s_flat, t_flat).reshape(s.shape)
        if w.dim() < loss.dim():
            w = w.unsqueeze(-1)
        w = w.to(loss.dtype)
        return loss / w.exp() + w

    # -- time reparameterization --

    def _tau_to_t(self, tau):
        """discrete-equivalent time tau -> continuous time t."""
        if not self.use_time_reparam:
            return tau
        return flm_utils.alpha_to_gamma(tau, self.lut_a2g)

    def _t_to_tau(self, t):
        """continuous time t -> discrete-equivalent time tau."""
        if not self.use_time_reparam:
            return t
        return flm_utils.gamma_to_alpha(t, self.lut_g2a)

    def _d_tau_by_d_t(self, t):
        """derivative d(tau)/d(t) for lsd jacobian."""
        if not self.use_time_reparam:
            return torch.ones_like(t)
        return flm_utils.d_alpha_by_d_gamma(t, self.lut_g2a)

    def _local_from_sigma(self, noise_levels):
        """per-position local time from sigma = 1 - beta(local). exact for any
        mixing: linear -> 1 - sigma; non-linear -> beta^{-1}(1 - sigma) via the
        precomputed monotone grid. torch-native (jvp-safe)."""
        v = (1.0 - noise_levels).clamp(0.0, 1.0)
        if self.mixing_interp is None:
            return v
        x, y = self._beta_inv_x, self._beta_inv_y
        flat = v.reshape(-1)
        idx = torch.searchsorted(x, flat).clamp(1, x.numel() - 1)
        x0, x1 = x[idx - 1], x[idx]
        y0, y1 = y[idx - 1], y[idx]
        w = (flat - x0) / (x1 - x0).clamp(min=1e-8)
        return (y0 + w * (y1 - y0)).clamp(0.0, 1.0).reshape(v.shape).to(v.dtype)

    def _fmlm_content_time(self, signal):
        clock = self._fmlm_content_times.float()
        index = signal.float().clamp(0., 1.) * (clock.numel() - 1)
        lower = index.long().clamp_max(clock.numel() - 2)
        return torch.lerp(clock[lower], clock[lower + 1], index - lower)

    # -- time sampling --

    def _sample_t_interval(self, n, accum_step, t_min=None, t_max=None):
        """sample uniform times in [t_min, t_max] with antithetic sampling."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        if accum_step is not None:
            batch_dim = n
            # grad surgery forces accumulate_grad_batches=1 and accumulates
            # in-loop over _gs_accum steps, so the time pool must be built from
            # the true effective batch and chunked by _gs_accum, not by the
            # (=1) lightning accum factor.
            if self.gradient_surgery:
                accum_chunks = self._gs_accum
                n = (batch_dim * self.trainer.num_nodes
                     * self.trainer.num_devices * accum_chunks)
            else:
                accum_chunks = self.trainer.accumulate_grad_batches
                n = self.config.loader.global_batch_size

        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
            perm = torch.randperm(n, device=self.device)
            _eps_t = _eps_t[perm]

        t = (t_max - t_min) * _eps_t + t_min

        if accum_step is not None:
            t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t = t.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t = t.chunk(accum_chunks)[accum_step]
            t = t[:batch_dim]
        return t

    def _sample_multi_t_interval(self, n, accum_step, num_per_sample,
                                  t_min=None, t_max=None):
        """sample multiple sorted times per sample."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        if accum_step is not None:
            batch_dim = n
            # see _sample_t_interval: grad surgery chunks by _gs_accum.
            if self.gradient_surgery:
                accum_chunks = self._gs_accum
                total_n = (batch_dim * self.trainer.num_nodes
                           * self.trainer.num_devices
                           * accum_chunks * num_per_sample)
            else:
                accum_chunks = self.trainer.accumulate_grad_batches
                total_n = self.config.loader.global_batch_size * num_per_sample
        else:
            batch_dim = n
            total_n = n * num_per_sample

        _eps_t = torch.rand(total_n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(total_n, device=self.device) / total_n
            _eps_t = (_eps_t / total_n + offset) % 1
            perm = torch.randperm(total_n, device=self.device)
            _eps_t = _eps_t[perm]

        t_all = (t_max - t_min) * _eps_t + t_min

        if accum_step is not None:
            t_all = t_all.view(-1, num_per_sample)
            t_all = t_all.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t_all = t_all.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t_all = t_all.chunk(accum_chunks)[accum_step]
            t_all = t_all[:batch_dim]
        else:
            t_all = t_all.view(batch_dim, num_per_sample)

        t_sorted, _ = torch.sort(t_all, dim=-1)
        return [t_sorted[:, i] for i in range(num_per_sample)]

    # -- model forward --

    def _process_sigma(self, sigma):
        """process scalar global time conditioning input."""
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)
        assert sigma.ndim == 2
        sigma = sigma.mean(-1).squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not getattr(self.config.algo, 'time_conditioning', True):
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1
        return sigma

    def _process_model_output(self, model_output, cap_value=30.0):
        """cap, suppress pad logit, and log-softmax the model output.

        setting pad's logit to -inf before log_softmax guarantees zero pad
        mass. skipped when _content_pad_id is None (no pad class exists).
        """
        model_output = cap_value * torch.tanh(model_output / cap_value)
        if self._content_pad_id is not None:
            model_output = model_output.clone()
            model_output[..., self._content_pad_id] = self.neg_infinity
        return model_output.log_softmax(dim=-1)

    def forward(self, x_t, tau_s, noise_levels, tau_t=None,
                use_jvp_attn=False, return_hidden=False,
                active_mask=None, features_only=False):
        """full forward: backbone + post-processing.

        x_t: (B, L, V) corrupted input. tau_s: (B,) source time. tau_t: (B,)
        optional target time (flow map). active_mask only used when
        algo.use_active_embed is enabled. returns log-probs (B, L, V), or
        (log_D_st, hidden, t_cond) when return_hidden=True.
        """
        sigma = self._process_sigma(
            tau_s.unsqueeze(-1) if tau_s.ndim == 1 else tau_s)
        sigma_prime = None
        if tau_t is not None:
            sigma_prime = self._process_sigma(
                tau_t.unsqueeze(-1) if tau_t.ndim == 1 else tau_t)

        # (B) per_position_adaln: feed the true per-position local time (beta-
        # inverted from sigma) so the per-position adaLN is exact under any mixing.
        pp_time = None
        if getattr(self.backbone, 'per_position_adaln', False):
            pp_time = self._local_from_sigma(noise_levels)

        if not (return_hidden or features_only) and self.content_signal_clock:
            signal = 1. - noise_levels
            pp_time = self._fmlm_content_time(signal)
            if tau_t is not None:
                progress = self.mixing_interp.beta(self._tau_to_t(tau_t))
                if active_mask is not None:
                    mean_signal = (signal * active_mask).sum(1) / active_mask.sum(1).clamp_min(1)
                    progress = torch.where(tau_s == tau_t, mean_signal, progress)
                sigma_prime = self._process_sigma(self._fmlm_content_time(progress))

        if features_only:
            return self.backbone(
                x_t, sigma, noise_levels, sigma_prime,
                use_jvp_attn=use_jvp_attn, active_mask=active_mask,
                pp_time=pp_time, features_only=True)
        if return_hidden:
            model_output, hidden, t_cond = self.backbone(
                x_t, sigma, noise_levels, sigma_prime,
                use_jvp_attn=use_jvp_attn, return_hidden=True,
                active_mask=active_mask, pp_time=pp_time)
            return self._process_model_output(model_output), hidden, t_cond
        else:
            model_output = self.backbone(
                x_t, sigma, noise_levels, sigma_prime,
                use_jvp_attn=use_jvp_attn,
                active_mask=active_mask, pp_time=pp_time)
            return self._process_model_output(model_output)

    def forward_with_ema(self, *args, **kwargs):
        """forward using ema parameters."""
        assert self.ema is not None
        self.ema.store(self._get_parameters())
        self.ema.copy_to(self._get_parameters())
        try:
            with torch.no_grad():
                self.backbone.eval()
                out = self.forward(*args, **kwargs)
            return out
        finally:
            self.ema.restore(self._get_parameters())
            self.backbone.train()

    # -- corruption --

    def corrupt_augmented(self, x0, t, t_target=None):
        """corrupt data at time t using the per-position interpolant.

        x0: (B, L) token indices. t: (B,) times. t_target: optional (B,)
        second time ≥ t; when given, the state also carries
        integrated_gap_counts (activations over (t, t_target]).
        """
        embed_fn = (self.backbone.get_sphere_embeddings
                    if self.interpolant_type == 'spherical' else None)
        return self.augmentation.sample_interpolant(
            t, x0, t_target=t_target, embed_fn=embed_fn)

    def _local_bl1(self, t, insertion_times):
        """per-position local time (n, L, 1) at global time t (n,).

        the coordinate the mixing interpolant's Gamma/Delta/C/omega are
        evaluated at, so non-linear mixing composes per position (for linear
        the insertion time cancels and this equals the scalar global time).
        """
        return compute_local_times_at_time(t, insertion_times).unsqueeze(-1)

    # Clean-context conditioning

    def _sample_clean_context(self, active_mask, anchor_mask=None):
        """bernoulli per-position clean-context mask. off by default.

        when algo.clean_context_fraction > 0, draw a per-sample clean
        fraction f ~ U(0, frac) and mark active positions clean with prob f.
        clean positions are shown to the model at sigma=0 (one-hot) as
        context and dropped from the denoiser loss, training the conditional
        p(noisy tokens | clean context) that posterior refinement exploits.
        anchors are excluded (handled by the existing anchor machinery).
        """
        frac = float(getattr(self.config.algo, 'clean_context_fraction', 0.0))
        if frac <= 0.0:
            return None
        assert self.interpolant_type == 'linear', \
            "clean_context_fraction>0 requires algo.interpolant=linear"
        B, L = active_mask.shape
        # clean_context_beta > 0 draws f ~ frac * Beta(a, a): same mean as the
        # uniform, more mass on partially clean states
        beta_a = float(getattr(self.config.algo, 'clean_context_beta', 0.0))
        if beta_a > 0.0:
            f = torch.distributions.Beta(beta_a, beta_a).sample(
                (B, 1)).to(self.device) * frac
        else:
            f = torch.rand(B, 1, device=self.device) * frac
        clean = (torch.rand(B, L, device=self.device) < f) & active_mask
        if anchor_mask is not None:
            clean = clean & ~anchor_mask
        return clean

    def _apply_clean_context(self, x_t, noise_levels, target, clean_mask):
        """pin clean-context positions to sigma=0 one-hot in the model input."""
        if clean_mask is None:
            return x_t, noise_levels
        cm = clean_mask.unsqueeze(-1)
        x_t = torch.where(cm, target.to(x_t.dtype), x_t)
        noise_levels = torch.where(
            clean_mask, torch.zeros_like(noise_levels), noise_levels)
        return x_t, noise_levels

    # -- training --

    def training_step(self, batch, batch_idx):
        if self.gradient_surgery:
            return self._gradient_surgery_step(batch, batch_idx)

        x0 = batch['input_ids']
        valid_tokens = batch.get('attention_mask', torch.ones_like(x0))

        current_step = None
        if hasattr(self.trainer, 'accumulate_grad_batches'):
            if self.trainer.accumulate_grad_batches > 1:
                current_step = batch_idx % self.trainer.accumulate_grad_batches

        loss_result = self._loss(x0, valid_tokens, current_step, train_mode=True)

        self.log('train/loss', loss_result.loss, prog_bar=True, sync_dist=True)
        self.log('train/nlls', loss_result.nlls, sync_dist=True)
        self.log('train/num_tokens', loss_result.num_tokens, sync_dist=True)

        return loss_result.loss

    def _loss(self, x0, valid_tokens, current_accumulation_step=None,
              train_mode=False):
        """compute loss -- dispatches to self.loss()."""
        loss, active_mask, insertion_loss = self.loss(
            x0, current_accumulation_step, train_mode)

        # with compaction, active positions are always real (non-pad) tokens
        nlls = (loss * active_mask.float()).sum()
        num_tokens = active_mask.float().sum()
        token_nll = nlls / (num_tokens + 1e-8)

        total = token_nll + self.insertion_loss_weight * insertion_loss

        if self.learned_insertion and train_mode:
            self.log('train/insertion_loss', insertion_loss,
                     prog_bar=True, sync_dist=True)

        return Loss(loss=total, nlls=nlls,
                    prior_loss=insertion_loss,
                    num_tokens=num_tokens)

    def _gradient_surgery_step(self, batch, batch_idx):
        # pcgrad (yu et al. 2020): the diagonal loss has priority; the
        # distillation gradient is projected to remove the component that
        # conflicts with it (negative dot product). assumes bf16 (no grad
        # scaler) and a single device.
        opt = self.optimizers()
        accum = self._gs_accum
        current_step = batch_idx % accum if accum > 1 else None

        x0 = batch['input_ids']
        loss, active_mask, insertion_loss = self.loss(
            x0, current_step, train_mode=True)

        offdiag = self._gs_offdiag_rows.view(-1, 1).float()
        active = active_mask.float()
        num_tokens = active.sum() + 1e-8
        # split the same token_nll so the two gradients sum to the original
        # gradient when there is no conflict
        nll_diag = (loss * active * (1.0 - offdiag)).sum() / num_tokens
        nll_distill = (loss * active * offdiag).sum() / num_tokens
        l_priority = (nll_diag
                      + self.insertion_loss_weight * insertion_loss) / accum
        l_secondary = nll_distill / accum

        params = [p for p in self._get_parameters() if p.requires_grad]
        has_diag = bool((~self._gs_offdiag_rows).any())
        has_off = bool(self._gs_offdiag_rows.any())

        g_pri = (torch.autograd.grad(
                    l_priority, params,
                    retain_graph=has_off, allow_unused=True)
                 if has_diag else [None] * len(params))
        g_sec = (torch.autograd.grad(
                    l_secondary, params, allow_unused=True)
                 if has_off else [None] * len(params))

        conflict, scale = False, None
        if has_diag and has_off:
            zero = torch.zeros((), device=self.device)
            dot = sum(((a * b).sum() for a, b in zip(g_pri, g_sec)
                       if a is not None and b is not None), start=zero)
            if dot.item() < 0:
                pri_sq = sum(((a * a).sum() for a in g_pri if a is not None),
                             start=zero) + 1e-12
                conflict, scale = True, dot / pri_sq

        for p, gp, gs in zip(params, g_pri, g_sec):
            if gp is None and gs is None:
                continue
            gp0 = gp if gp is not None else 0.0
            gs0 = gs if gs is not None else 0.0
            if conflict and gp is not None:
                total = gp0 + gs0 - scale * gp
            else:
                total = gp0 + gs0
            if p.grad is None:
                p.grad = total.detach().clone()
            else:
                p.grad = p.grad + total.detach()

        self.log('train/loss', (nll_diag + nll_distill).detach(),
                 prog_bar=True, sync_dist=True)
        # Log on every rank so distributed metric reductions use the same keys.
        gs_scale_val = scale.detach() if conflict else torch.zeros((), device=self.device)
        self.log('train/gs_scale', gs_scale_val, sync_dist=True)

        if (batch_idx + 1) % accum == 0:
            # This path reduces gradients manually. Set strategy.find_unused_parameters=false.
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                # Zero-fill missing gradients so every rank reduces the same tensors.
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            if self.ema:
                self.ema.update(self._get_parameters())
            # gradient diagnostics: separate the priority (diag+insertion) and
            # secondary (distillation) gradient magnitudes, plus the total
            # (accumulated, pre-clip) norm. reveals warm-start over-driving.
            z = torch.zeros((), device=self.device)
            pri_norm = torch.sqrt(sum(
                (g.detach().float().pow(2).sum()
                 for g in g_pri if g is not None), z))
            sec_norm = torch.sqrt(sum(
                (g.detach().float().pow(2).sum()
                 for g in g_sec if g is not None), z))
            total_norm = torch.nn.utils.clip_grad_norm_(
                params, self.gradient_surgery_clip)
            self.log('train/grad_norm', total_norm, sync_dist=True)
            self.log('train/grad_norm_pri', pri_norm, sync_dist=True)
            self.log('train/grad_norm_sec', sec_norm, sync_dist=True)
            opt.step()
            sched = self.lr_schedulers()
            if sched is not None:
                sched.step()
            opt.zero_grad()
        return None

    def loss(self, x0, current_accumulation_step=None, train_mode=False):
        """override in subclasses. returns (loss, active_mask, insertion_loss)."""
        raise NotImplementedError

    def _content_prior_loss(self, hidden, t_cond, aug_state):
        """ce for the context-conditioned insertion prior. the content head reads
        each present position's (latent) context hidden and mu_V[:, i] predicts
        the clean token that will fill the gap on i's right -- supervised ONLY at
        positions whose right neighbour is a not-yet-inserted (absent) real token
        (aug_state.next_gap_mask). this matches the sampling seed exactly: the
        target token is absent from the context that predicts it, so the head is
        trained on the same 'predict a token the hidden has not seen' regime it
        faces at inference (no bidirectional leakage). no-op (returns 0) when the
        prior is off or nothing is maskable this batch. head gradients are
        detached from the backbone while insert_prior_detach is set or during
        warmup, so the fresh head cannot corrupt a warm-started denoiser."""
        if self.insert_content_head is None \
                or aug_state.next_gap_mask is None:
            return torch.tensor(0.0, device=hidden.device)
        h = hidden
        if (self.insert_prior_detach
                or self.global_step < self.insert_prior_warmup_steps):
            h = hidden.detach()
        mu_V = self.insert_content_head(h, t_cond)            # (B, L, V)
        tgt = aug_state.next_gap_token                        # (B, L)
        m = aug_state.next_gap_mask.float()                   # (B, L)
        ce = F.cross_entropy(
            mu_V.float().reshape(-1, self.vocab_size),
            tgt.reshape(-1), reduction='none').view_as(m)
        return (ce * m).sum() / m.sum().clamp(min=1.0)

    def _seed_insert_prior(self, z, new_slot, cur_K, prev_hidden, prev_t_cond):
        """seed freshly appended positions (new_slot) at the left-context AR prior
        mu_V(prev_hidden[last active]) + insert_prior_sigma * eps instead of pure
        gaussian noise, so an under-denoised readout defaults to the context-
        predicted next token rather than [CLS]. prev_hidden is the previous step's
        pre-output hiddens; the last active position (index cur_K-1) predicts the
        first appended token, broadcast to all new slots this step. returns z
        unchanged when the prior is off or no prior context exists (first step),
        so sampling with learned_insert_prior=false is byte-identical."""
        if (self.insert_content_head is None or prev_hidden is None
                or not new_slot.any()):
            return z
        B, L, V = z.shape
        mu = self.insert_content_head(prev_hidden, prev_t_cond)  # (B, L, V)
        last = (cur_K - 1).clamp(min=0).view(B, 1, 1).expand(B, 1, V)
        mu_left = mu.gather(1, last).squeeze(1)                  # (B, V)
        seed = (mu_left[:, None, :].to(z.dtype)
                + self.insert_prior_sigma * torch.randn_like(z))
        return torch.where(new_slot.unsqueeze(-1), seed, z)

    def _seed_insert_prior_shift(self, z, newly_inserted, valid_ctx,
                                 new_prev_hidden, prev_t_cond):
        """gap-insertion seed (broadcast-first). new_prev_hidden holds the shifted
        old hiddens at their post-insertion indices (valid_ctx marks those); new
        slots are forward-filled here so each inherits its nearest LEFT present
        hidden. content_head at a filled slot predicts the gap-fill token to the
        right of that present position, so every position in a gap shares the same
        left-context prediction (matching the trailing seed). seed = mu +
        insert_prior_sigma*eps. no-op when the prior is off or no context exists."""
        if (self.insert_content_head is None or new_prev_hidden is None
                or not newly_inserted.any()):
            return z
        B, L, d = new_prev_hidden.shape
        ar = torch.arange(L, device=z.device).expand(B, L)
        # index of the nearest valid (shifted-old) position at or to the left
        last_valid = torch.where(
            valid_ctx, ar, torch.zeros_like(ar)).cummax(dim=1).values
        filled = new_prev_hidden.gather(
            1, last_valid.unsqueeze(-1).expand(-1, -1, d))
        tc = prev_t_cond
        if tc is not None and tc.ndim == 3:
            tc = tc.gather(
                1, last_valid.unsqueeze(-1).expand(-1, -1, tc.shape[-1]))
        mu = self.insert_content_head(filled, tc)                  # (B, L, V)
        seed = mu.to(z.dtype) + self.insert_prior_sigma * torch.randn_like(z)
        return torch.where(newly_inserted.unsqueeze(-1), seed, z)

    def _length_loss(self, hidden, t_cond, active_mask, x0):
        """cross-entropy of the predicted length posterior against the true total
        content length (option B). length L is bin index L-1. pad excluded via
        the interpolant's pad_token so the target is the real length, not L."""
        pad = getattr(self.augmentation, 'pad_token', -1)
        if pad is not None and pad >= 0:
            L_true = (x0 != pad).long().sum(dim=1)
        else:
            L_true = torch.full(
                (x0.shape[0],), x0.shape[1], device=x0.device, dtype=torch.long)
        L_true = L_true.clamp(min=1, max=self.num_tokens)
        logits = self.length_head(hidden, t_cond, active_mask)
        loss = F.cross_entropy(logits.float(), L_true - 1)
        if self.config.algo.get('learn_initial_length', False):
            initial = self.length_head.initial_logits().expand(x0.shape[0], -1)
            loss = 0.5 * (loss + F.cross_entropy(initial.float(), L_true - 1))
        return loss

    def _gap_rate_multipliers(self, reference):
        spread = float(self.config.algo.get('shared_gap_rate_spread', 0.0))
        if not spread:
            return None
        quantiles = (torch.arange(9, device=reference.device, dtype=torch.float32) + 0.5) / 9
        log_rate = spread * torch.special.ndtri(quantiles)
        rate = log_rate.exp()
        return rate / rate.mean()

    def _integrated_gap_means(self, hidden, t_cond, lengths, source, target):
        means = self.insertion_head(hidden, t_cond).float()
        if not self.config.algo.get('scale_integrated_gap_means', False):
            return means
        # Scale each independently predicted gap mean by the available capacity.
        # Diagonal rows predict outstanding counts; jumps predict interval counts.
        schedule = self.augmentation.insertion_schedule
        survival = (1.0 - schedule.at(source)).clamp_min(1e-6)
        hazard = ((schedule.at(target) - schedule.at(source)) / survival).clamp(0, 1)
        interval = torch.where(target > source + 1e-6, hazard, 1.0)
        scale = (self.num_tokens - lengths).clamp_min(0) * interval / (lengths + 1)
        return means * scale[:, None]

    def _rate_gap_means(self, hidden, t_cond, lengths, source_time):
        if self.config.algo.get('rate_head_global_time', False):
            source_tau = self._process_sigma(self._t_to_tau(source_time))
            t_cond = F.silu(self.backbone.sigma_map(source_tau))
        means = self.insertion_head(hidden, t_cond).float()
        if self.config.algo.get('scale_rate_gap_means', False):
            capacity_per_gap = (self.num_tokens - lengths).clamp_min(0) / (lengths + 1)
            means = means * capacity_per_gap[:, None]
        return means

    def _compute_insertion_loss(self, hidden, t_cond, gap_counts, lengths, t,
                                 t_target=None, integrated_gap_counts=None,
                                 *, count_loss_weight=None):
        """flexmdm-style elbo insertion loss on per-gap counts.

        rate mode (default): head output is a per-gap rate λ_g at time t,
        target gap_counts, weighted by rate_scale_factor(t). integrated mode
        (integrated_insertion + t_target given): off-diagonal samples
        (t_target > t) supervise the expected count μ_g of activations over
        (t, t_target] against integrated_gap_counts with no weighting;
        diagonal samples fall back to rate mode. loss is the poisson bregman
        divergence elbo(k, λ) = λ - k + k*(log k - log λ), normalized by B*(L+1).

        hidden: (B, L, D). t_cond: (B, cond_dim). gap_counts: (B, L+1)
        inactive-real counts at t. lengths: (B,) active count per sample.
        t: (B,) corruption time. t_target/integrated_gap_counts: see above.
        """
        if self.insertion_head is None:
            return torch.tensor(0.0, device=hidden.device)
        # detach (#3): always if configured, and during the warmup window so the
        # freshly-initialized head's noisy gradients don't corrupt the
        # warm-started backbone before the head itself has stabilized.
        in_warmup = (self.insertion_head_warmup_steps > 0
                     and self.global_step < self.insertion_head_warmup_steps)
        if self.detach_insertion_head or in_warmup:
            hidden = hidden.detach()
        eps = 1e-6

        # 'distribution' mode: head outputs L+1 logits; schedule gives the
        # total M(s,t)=L·(a(t)−a(s)). per-gap mean μ_g = M·π_g with
        # π_g = softmax(logits), so the poisson nll reduces to the weighted
        # ce −∑_g k_g·log π_g. diagonal samples fall back to rate-mode
        if self.insertion_head_mode == 'distribution':
            logits = self.insertion_head(
                hidden, t_cond, return_logits=True).float()  # (B, L+1)
            B, Lp1 = logits.shape
            gap_arange = torch.arange(Lp1, device=hidden.device).view(1, -1)
            gap_valid_b = (gap_arange <= lengths.view(-1, 1))
            gap_valid = gap_valid_b.float()
            t_safe = t.clamp(min=eps, max=1.0 - eps)
            rate_w = (self.augmentation.insertion_schedule
                      .rate_scale_factor(t_safe)
                      .view(-1, 1).to(logits.dtype))

            use_offdiag = (t_target is not None
                           and integrated_gap_counts is not None)
            if not use_offdiag:
                # no off-diagonal info (e.g. eflow caller): rate-mode
                # supervision on softplus output
                expected_gaps = F.softplus(logits)
                target = gap_counts.float()
                x_safe = target.clamp(min=eps)
                y_safe = expected_gaps.clamp(min=eps)
                elbo = (y_safe - x_safe
                        + x_safe * (torch.log(x_safe) - torch.log(y_safe)))
                return (rate_w * elbo * gap_valid).sum() / float(B * Lp1)

            offdiag_mask = (t_target > t + eps).view(-1, 1).to(logits.dtype)
            diag_mask = 1.0 - offdiag_mask

            # mask invalid gaps with −inf so they get π_g=0 after softmax
            logits_masked = logits.masked_fill(
                ~gap_valid_b, float('-inf'))
            log_pi = F.log_softmax(logits_masked, dim=-1)
            # replace any -inf*0 with 0 to keep the ce clean
            log_pi = torch.where(gap_valid_b, log_pi,
                                 torch.zeros_like(log_pi))
            target_int = integrated_gap_counts.float()
            ce_offdiag = -(target_int * log_pi)

            # diagonal rate elbo on softplus(logits)
            expected_gaps = F.softplus(logits)
            target_rate = gap_counts.float()
            x_rate = target_rate.clamp(min=eps)
            y_rate = expected_gaps.clamp(min=eps)
            elbo_rate = (y_rate - x_rate
                         + x_rate * (torch.log(x_rate) - torch.log(y_rate)))

            loss_per_gap = (offdiag_mask * ce_offdiag
                            + diag_mask * rate_w * elbo_rate)
            return (loss_per_gap * gap_valid).sum() / float(B * Lp1)

        # all other modes use the softplus-positive head output
        if (self.insertion_head_mode == 'conditioned_count'
                and t_target is not None):
            schedule = self.augmentation.insertion_schedule
            t_safe_in = t.clamp(min=eps, max=1.0 - eps)
            t_tgt_safe = t_target.clamp(min=eps, max=1.0 - eps)
            m_value = ((schedule.at(t_tgt_safe) - schedule.at(t_safe_in))
                       .clamp(min=0.0)
                       * float(self.num_tokens))
            expected_gaps = self.insertion_head(
                hidden, t_cond, m_value=m_value).float()
        elif self.insertion_head_mode == 'integrated' and t_target is not None:
            expected_gaps = self._integrated_gap_means(hidden, t_cond, lengths, t, t_target)
        elif self.insertion_head_mode == 'rate':
            expected_gaps = self._rate_gap_means(hidden, t_cond, lengths, t)
        else:
            expected_gaps = self.insertion_head(hidden, t_cond).float()
        B, Lp1 = expected_gaps.shape
        gap_arange = torch.arange(Lp1, device=hidden.device).view(1, -1)
        gap_valid = (gap_arange <= lengths.view(-1, 1)).float()
        # clamp t away from {0, 1} so schedules with divergent rate_scale at
        # the boundaries can't produce inf weights that turn 0×inf into nan
        t_safe = t.clamp(min=eps, max=1.0 - eps)
        rate_w = self.augmentation.insertion_schedule.rate_scale_factor(
            t_safe).view(-1, 1).to(expected_gaps.dtype)  # (B, 1)

        # off-diagonal target only for 'integrated'/'conditioned_count';
        # 'rate' mode and eflow callers never pass t_target
        use_integrated = (self.insertion_head_mode in (
                              'integrated', 'conditioned_count')
                          and t_target is not None
                          and integrated_gap_counts is not None)
        if not use_integrated:
            target = gap_counts.float()
            x_safe = target.clamp(min=eps)
            y_safe = expected_gaps.clamp(min=eps)
            elbo = (y_safe - x_safe
                    + x_safe * (torch.log(x_safe) - torch.log(y_safe)))
            # (#5) upweight the rare nonzero-count gaps so the sea of zero
            # targets can't drive the head's rate to ~0 everywhere
            positive_weight = expected_gaps.new_tensor(self.insertion_loss_pos_weight)
            late_weight = self.config.algo.get('rate_late_pos_weight', None)
            if late_weight is not None:
                # Concentrate positive-gap supervision where remaining OWT
                # counts are underestimated, before the sparse cutoff tail.
                arrival_mass = self.augmentation.insertion_schedule.at(t)
                late_growth = (arrival_mass >= 0.65) & (arrival_mass < 0.97)
                positive_weight = torch.where(
                    late_growth[:, None], expected_gaps.new_tensor(float(late_weight)), positive_weight)
            pos_w = torch.where(target > 0, positive_weight, 1.0)
            loss = (pos_w * rate_w * elbo * gap_valid).sum()
            total_weight = float(self.config.algo.get('rate_total_count_weight', 0.0))
            growth_count_weight = float(self.config.algo.get('rate_total_count_growth_weight', 0.0))
            if total_weight or growth_count_weight:
                observed = (target * gap_valid).sum(dim=1)
                predicted = (expected_gaps * gap_valid).sum(dim=1)
                # A Poisson deviance on the sum of the existing gap predictions.
                # The optional growth term gives empty states a direct signal
                # even when the fitted schedule has very little initial hazard.
                log_ratio = observed.clamp_min(eps).log() - predicted.clamp_min(eps).log()
                total_deviance = predicted - observed + observed * log_ratio
                loss = loss + total_weight * (rate_w.squeeze(1) * total_deviance).sum()
                if growth_count_weight:
                    cutoff = getattr(self.augmentation.insertion_schedule, 'insert_end', 1.0)
                    loss = loss + growth_count_weight * ((t < cutoff) * total_deviance).sum()
            interval_weight = float(self.config.algo.get('rate_interval_loss_weight', 0.0))
            if self.insertion_head_mode == 'rate' and interval_weight and t_target is not None:
                source_mass = self.augmentation.insertion_schedule.at(t)
                target_mass = self.augmentation.insertion_schedule.at(t_target)
                interval_mass = ((target_mass - source_mass)
                                 / (1 - source_mass).clamp_min(eps)).clamp(0, 1)
                interval_mean = expected_gaps * interval_mass[:, None]
                count = integrated_gap_counts.float()
                log_ratio = count.clamp_min(eps).log() - interval_mean.clamp_min(eps).log()
                interval_deviance = interval_mean - count + count * log_ratio
                loss = loss + interval_weight * (interval_deviance * gap_valid).sum()
            return loss / float(B * Lp1)

        offdiag_mask = (t_target > t + eps).view(-1, 1).to(
            expected_gaps.dtype)
        diag_mask = 1.0 - offdiag_mask

        multipliers = self._gap_rate_multipliers(expected_gaps)
        if multipliers is not None:
            observed = offdiag_mask * integrated_gap_counts + diag_mask * gap_counts
            mean = expected_gaps.clamp_min(eps)
            # Marginalize one shared rate per document. The mixture uses the
            # total observed count and total mean as sufficient statistics.
            base_loss = (mean - observed
                         + observed * (observed.clamp_min(eps).log() - mean.log()))
            base_loss = (base_loss * gap_valid).sum(1)
            count_total = (observed * gap_valid).sum(1, keepdim=True)
            mean_total = (mean * gap_valid).sum(1, keepdim=True)
            adjustment = mean_total * (multipliers - 1) - count_total * multipliers.log()
            mixture_loss = (base_loss - torch.logsumexp(-adjustment, dim=1)
                            + np.log(multipliers.numel()))
            row_weight = (offdiag_mask + diag_mask * rate_w).squeeze(1)
            return (row_weight * mixture_loss).sum() / float(B * Lp1)

        # off-diagonal: head predicts integrated count μ_g over (t, t_target]
        target_int = integrated_gap_counts.float()
        x_int = target_int.clamp(min=eps)
        y_int = expected_gaps.clamp(min=eps)
        elbo_int = (y_int - x_int
                    + x_int * (torch.log(x_int) - torch.log(y_int)))

        # diagonal: rate-mode supervision so the head keeps a per-time
        # signal on samples whose t_target collapses to t
        target_rate = gap_counts.float()
        x_rate = target_rate.clamp(min=eps)
        elbo_rate = (y_int - x_rate
                     + x_rate * (torch.log(x_rate) - torch.log(y_int)))

        loss_per_gap = (offdiag_mask * elbo_int
                        + diag_mask * rate_w * elbo_rate)
        # (#5) upweight gaps with a nonzero count target (off-diagonal μ_g or
        # diagonal rate) to counter the zero-target collapse in count modes
        eff_target = offdiag_mask * target_int + diag_mask * target_rate
        pos_w = torch.where(
            eff_target > 0,
            loss_per_gap.new_tensor(self.insertion_loss_pos_weight),
            loss_per_gap.new_tensor(1.0))
        if count_loss_weight is not None:
            loss_per_gap = loss_per_gap * count_loss_weight[:, None]
        return (pos_w * loss_per_gap * gap_valid).sum() / float(B * Lp1)

    # -- validation --

    def _gen_in_val_enabled(self):
        # mirror flm/trainer_base: generate samples during validation, but
        # skip the startup sanity-check pass unless eval.compute_perplexity_on_sanity.
        # config-only predicate, identical on every rank, so the lockstep
        # .compute() in on_validation_epoch_end never desyncs
        return (getattr(self.config.eval, 'gen_ppl_in_val', False)
                and (not self.trainer.sanity_checking
                     or getattr(self.config.eval,
                                'compute_perplexity_on_sanity', False)))

    def validation_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid_tokens = batch.get('attention_mask', torch.ones_like(x0))
        loss_result = self._loss(x0, valid_tokens)
        self.log('val/loss', loss_result.loss, prog_bar=True, sync_dist=True)

        # gen-ppl / entropy on the first N val batches. runs on every rank
        # in lockstep -- torchmetrics reduces cross-rank in .compute(), so
        # no rank-0 gating, no broadcast, no nccl hang
        if (self._gen_in_val_enabled()
                and batch_idx < int(getattr(
                    self.config.eval, 'gen_ppl_val_batches', 1))):
            self._record_gen_ppl_and_entropy()

        return loss_result.loss

    def _decode_until_pad(self, samples):
        """decode each sample, dropping everything from its first pad on.

        expanding flow emits a trailing pad region at never-inserted positions; fmlm
        fills all L positions, so feeding expanding flow's pad tokens to gen_ppl is not
        comparable. truncating at the first pad strips that region while
        leaving content (and [cls]/[sep], which fmlm keeps too).
        """
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            return self.tokenizer.batch_decode(samples)
        rows = []
        for row in samples:
            is_pad = row == pad_id
            end = int(is_pad.long().argmax()) if bool(is_pad.any()) \
                else row.shape[0]
            rows.append(row[:end].tolist())
        return self.tokenizer.batch_decode(rows)

    def _strip_pad(self, samples):
        """drop pad tokens from each sample for pad-free diversity metrics.

        sample_entropy is a bag-of-tokens metric; expanding flow's trailing pad block
        spikes one token id and deflates it, while fmlm fills all L positions
        and has no pad. stripping pad measures entropy over real tokens only,
        matching what fmlm effectively computes.
        """
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            return samples
        rows = [row[row != pad_id] for row in samples]
        return [r for r in rows if r.numel() > 0]

    @torch.no_grad()
    def _record_gen_ppl_and_entropy(self):
        """sample at every configured step count and update gen-ppl/entropy.

        gen peak memory is B*L*V*dtype per step, which blows past gpu memory
        at the val batch size for large V, so a dedicated
        eval.gen_ppl_batch_size keeps a small sampling batch. step counts are
        iterated in deterministic order across ranks; each lives in its own
        bucket reduced independently in on_validation_epoch_end.
        """
        # keep metric state on this rank's device
        self.metrics.to(self.device)
        self._ins_diag_by_steps = {}
        for k in self._eval_step_counts:
            self._gen_ppl_by_steps[k] = (
                self._gen_ppl_by_steps[k].to(self.device))
            self._entropy_by_steps[k] = (
                self._entropy_by_steps[k].to(self.device))
        self._eval_mode()
        try:
            gen_bs = int(getattr(
                self.config.eval, 'gen_ppl_batch_size',
                self.config.loader.eval_batch_size))
            # the record_* methods read self.metrics.gen_ppl /
            # sample_entropy, so swap each bucket in during its update
            saved_gp = self.metrics.gen_ppl
            saved_se = self.metrics.sample_entropy
            try:
                for k in self._eval_step_counts:
                    self.metrics.gen_ppl = self._gen_ppl_by_steps[k]
                    self.metrics.sample_entropy = self._entropy_by_steps[k]
                    samples = self.generate_samples(
                        num_samples=gen_bs, num_steps=k)
                    self._ins_diag_by_steps[k] = getattr(
                        self, '_last_ins_diag', None)
                    self.metrics.record_entropy(self._strip_pad(samples))
                    text = self.tokenizer.batch_decode(samples)
                    self._last_val_samples_by_steps[k] = (
                        samples.detach().cpu())
                    self._last_val_text_by_steps[k] = text
                    # gen_ppl comparability with fmlm: fmlm fills all L
                    # positions, expanding flow leaves a trailing pad region. truncate
                    # each sample at its first pad so pad junk doesn't enter
                    # the per-token perplexity. [cls]/[sep] are kept since
                    # fmlm includes them too
                    ppl_text = self._decode_until_pad(samples)
                    self.metrics.record_generative_perplexity(
                        ppl_text, self.config.model.length,
                        retokenize=True, device=self.device)
            finally:
                self.metrics.gen_ppl = saved_gp
                self.metrics.sample_entropy = saved_se
        finally:
            self._train_mode()

    def on_validation_epoch_start(self):
        if getattr(self.config.eval, 'gen_ppl_in_val', False):
            for k in self._eval_step_counts:
                self._gen_ppl_by_steps[k].reset()
                self._entropy_by_steps[k].reset()

    def on_validation_epoch_end(self):
        if not self._gen_in_val_enabled():
            return
        # .compute() triggers torchmetrics' cross-rank all_reduce, so all
        # ranks must reach every bucket in lockstep
        per_step_results: dict = {}
        first_k = self._eval_step_counts[0]
        for k in self._eval_step_counts:
            gen_ppl_k = self._gen_ppl_by_steps[k].compute()
            entropy_k = self._entropy_by_steps[k].compute()
            per_step_results[k] = (gen_ppl_k, entropy_k)
            # per-step keys for all configured step counts
            self.log(f'val/gen_ppl_steps_{k}', gen_ppl_k,
                     prog_bar=False, rank_zero_only=False)
            self.log(f'val/sample_entropy_steps_{k}', entropy_k,
                     prog_bar=False, rank_zero_only=False)
            # insertion diagnostics per step count (how many / when inserted)
            diag = getattr(self, '_ins_diag_by_steps', {}).get(k)
            if diag is not None:
                for key in ('final_len_mean', 'final_len_std',
                            'final_len_frac_full', 'inserted_batch_std',
                            'ins_time_q10', 'ins_time_q50', 'ins_time_q90'):
                    self.log(f'val/{key}_steps_{k}', float(diag[key]),
                             prog_bar=False, rank_zero_only=False)
            # canonical legacy keys point at the first step count
            if k == first_k:
                self.log('val/gen_ppl', gen_ppl_k, prog_bar=True,
                         rank_zero_only=False)
                self.log('val/sample_entropy', entropy_k,
                         prog_bar=False, rank_zero_only=False)
        # entropy-gated selection metric for checkpointing: best (min) gen_ppl
        # among step counts whose samples are diverse enough (entropy > gate),
        # else a large sentinel so a degenerate low-entropy ckpt is never
        # picked (early warm-start copies the teacher at low entropy / low ppl).
        gate = float(getattr(self.config.eval, 'gen_ppl_entropy_gate', 3.5))
        cand = [gp for (gp, ent) in per_step_results.values()
                if torch.isfinite(gp) and torch.isfinite(ent)
                and float(ent) > gate]
        gated = (torch.stack(cand).min() if cand
                 else per_step_results[first_k][0].new_tensor(1e9))
        self.log('val/gen_ppl_gated', gated, prog_bar=False,
                 rank_zero_only=False)
        self._print_val_samples_multi(per_step_results)

    def _print_val_samples_multi(self, per_step_results):
        """print sample diagnostics for every configured step count.

        per_step_results maps num_steps -> (gen_ppl, entropy); samples/text
        come from the caches populated in _record_gen_ppl_and_entropy.
        """
        if self.trainer.global_rank != 0:
            return
        for k in self._eval_step_counts:
            samples = self._last_val_samples_by_steps.get(k)
            text = self._last_val_text_by_steps.get(k)
            if samples is None or text is None or k not in per_step_results:
                continue
            gen_ppl, entropy = per_step_results[k]
            self._print_val_samples_one(k, gen_ppl, entropy, samples, text)
        sys.stdout.flush()

    def _print_val_samples_one(self, num_steps, gen_ppl, entropy,
                                samples, text):
        """print generated samples + mode-collapse diagnostics for one
        sampling-step configuration."""
        eos_id = self.tokenizer.eos_token_id
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        n_show = min(8, len(text))
        L_total = samples.shape[-1]

        # per-sample eos position (first occurrence; -1 if none)
        eos_mask = (samples == eos_id) if eos_id is not None else \
            torch.zeros_like(samples, dtype=torch.bool)
        any_eos = eos_mask.any(dim=-1)
        first_eos = torch.where(
            any_eos,
            eos_mask.float().argmax(dim=-1),
            torch.full((samples.shape[0],), -1,
                       dtype=torch.long, device=samples.device))

        # per-sample active length (# non-pad tokens)
        if pad_id is not None:
            active_lens = (samples != pad_id).long().sum(dim=-1)
        else:
            active_lens = torch.full(
                (samples.shape[0],), L_total,
                dtype=torch.long, device=samples.device)

        # mode-collapse signals over the full batch
        flat = samples.flatten()
        uniq, counts = torch.unique(flat, return_counts=True)
        top_k = min(5, uniq.numel())
        top_counts, top_idx = torch.topk(counts, top_k)
        top_tokens = uniq[top_idx]
        total = flat.numel()
        top_share = (top_counts.float() / total).tolist()
        top_decoded = [
            self.tokenizer.decode([int(t)]).replace('\n', '\\n')
            for t in top_tokens.tolist()]
        unique_frac = uniq.numel() / total

        # per-sample repetition: largest single-token share within a row
        per_row_max_share = []
        for row in samples:
            _, c = torch.unique(row, return_counts=True)
            per_row_max_share.append((c.max().float() / row.numel()).item())
        per_row_max_share = torch.tensor(per_row_max_share)

        step = self.global_step
        tag = f'val/samples step={step} num_steps={num_steps}'
        print(f'\n[{tag}] '
              f'gen_ppl={float(gen_ppl):.3f} '
              f'sample_entropy={float(entropy):.3f} '
              f'unique_token_frac={unique_frac:.4f} '
              f'mean_per_row_top1_share={per_row_max_share.mean():.3f} '
              f'max_per_row_top1_share={per_row_max_share.max():.3f}')
        print(f'[{tag}] top tokens (share): ' + ', '.join(
            f'{repr(tok)}={share:.3f}'
            for tok, share in zip(top_decoded, top_share)))
        eos_str = first_eos.tolist()
        print(f'[{tag}] '
              f'first_eos_pos (L={L_total}): {eos_str[:n_show]}')
        al = active_lens.float()
        print(f'[{tag}] '
              f'active_len (L={L_total}): '
              f'mean={al.mean():.1f} min={al.min().long()} '
              f'max={al.max().long()} '
              f'first_{n_show}={active_lens.tolist()[:n_show]}')
        diag = getattr(self, '_ins_diag_by_steps', {}).get(num_steps)
        if diag is not None:
            traj = [round(x, 1) for x in diag['traj']]
            ins = [round(x, 1) for x in diag['inserted_mean']]
            print(f'[{tag}] insertion: len_traj={traj} '
                  f'inserted_per_step={ins} '
                  f'final_len={diag["final_len_mean"]:.1f}'
                  f'±{diag["final_len_std"]:.1f} '
                  f'frac_full={diag["final_len_frac_full"]:.2f} '
                  f'ins_t(q10/50/90)={diag["ins_time_q10"]:.2f}/'
                  f'{diag["ins_time_q50"]:.2f}/{diag["ins_time_q90"]:.2f}')
        for i in range(n_show):
            snippet = text[i].replace('\n', '\\n')
            if len(snippet) > 240:
                snippet = snippet[:240] + '...'
            print(f'[{tag}] [{i}] {snippet}')

    def _eval_mode(self):
        if self.ema and not getattr(self.config.eval, 'disable_ema', False):
            self.ema.store(self._get_parameters())
            self.ema.copy_to(self._get_parameters())
        self.backbone.eval()

    def _train_mode(self):
        if self.ema:
            self.ema.restore(self._get_parameters())
        self.backbone.train()

    # -- sampling --

    def _clamp_rate_scale(self, rate_scale):
        """cap the insertion hazard ȧ/(1-a) at sampling time.

        cosine's rate_scale diverges at insert_end (200 at t=0.495, 1.3e6 at the
        clamp for insert_end=0.5), so any residual over-prediction in the tail
        is multiplied by it. algo.rate_scale_max <= 0 leaves it uncapped.
        """
        cap = float(getattr(self.config.algo, 'rate_scale_max', 0.0) or 0.0)
        return rate_scale.clamp(max=cap) if cap > 0 else rate_scale

    def restore_model_and_sample(self, num_steps=None, **kwargs):
        """generate samples using ema parameters (for evaluation)."""
        self._eval_mode()
        try:
            samples = self.generate_samples(
                num_samples=self.config.loader.eval_batch_size,
                num_steps=num_steps, **kwargs)
        finally:
            self._train_mode()
        return samples

    def generate_samples(self, num_samples, num_steps=None):
        """override in subclasses."""
        raise NotImplementedError

    # Posterior refinement

    def _refinement_enabled(self):
        return int(getattr(self.config.sampling, 'refinement_rounds', 0)) > 0

    def _refine_predict(self, x_state, noise_levels, active_mask=None):
        """one-step clean-token log-probs given a mixed clean/noise state.

        overridden per subclass to route the (s, t) conditioning: eflow is
        single-time; efm queries the boundary flow map D_{0,1}.
        """
        raise NotImplementedError

    @torch.no_grad()
    def _refine_from_draft(self, num_samples, num_steps=None, eps=1e-5,
                           clue_mask=None, **kwargs):
        """draft via the existing sampler, then post-hoc refine its tokens."""
        self._in_refine_draft = True
        try:
            draft = self.generate_samples(
                num_samples, num_steps=num_steps, eps=eps, **kwargs)
        finally:
            self._in_refine_draft = False
        if float(getattr(
                self.config.sampling, 'refinement_mask_frac', 0.0)) > 0.0:
            return self._gibbs_refine(draft, clue_mask=clue_mask)
        return self._posterior_refine(draft, clue_mask=clue_mask)

    @torch.no_grad()
    def _gibbs_refine(self, draft, clue_mask=None):
        """iterative masked re-prediction against CLEAN context.

        each round re-noises only `sampling.refinement_mask_frac` of the
        positions and re-predicts them with every OTHER position presented as
        exact one-hot at sigma=0 -- i.e. the state the clean-context
        interpolant trains on. positions are chosen at random, so over
        `refinement_rounds` rounds this is a gibbs sweep over the joint.

        why a small fraction: the cloze curve (eval_context_usage.py) measured
        acc 0.426 -> 0.062 as the masked share goes 1 -> 64 of a ~32-token
        sentence. `_posterior_refine` re-noises EVERYTHING uncommitted, which
        puts round 1 at ~87% masked -- the prior-collapse regime, where the
        committed tokens are effectively prior draws that later rounds then
        treat as clean context. keeping k small stays where the model has
        signal.

        does NOT change length: insertion is not re-run, so the draft's length
        is frozen. that is the remaining piece for length consistency.
        """
        cfg = self.config.sampling
        rounds = int(getattr(cfg, 'refinement_rounds', 0))
        frac = float(getattr(cfg, 'refinement_mask_frac', 0.0))
        do_sample = bool(getattr(cfg, 'refinement_sample', False))
        temperature = float(getattr(cfg, 'temperature', 1.0))
        p_nucleus = float(getattr(cfg, 'p_nucleus', 1.0))

        device = self.device
        V = self.vocab_size
        B, L = draft.shape
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, 'eos_token_id', None) or 0

        active = draft != pad_id
        clue = (clue_mask & active) if clue_mask is not None \
            else torch.zeros_like(active)
        editable = active & ~clue
        tokens = draft.clone()
        zeros_bl = torch.zeros(B, L, device=device, dtype=self.dtype)
        ones_bl = torch.ones(B, L, device=device, dtype=self.dtype)
        arange = torch.arange(L, device=device).expand(B, L).contiguous()
        n_edit = editable.sum(1)
        k = torch.ceil(n_edit.float() * frac).long().clamp(min=1)
        self._last_refine_diag = []

        for r in range(rounds):
            # random subset of editable positions to re-noise this round
            score = torch.rand(B, L, device=device).masked_fill(
                ~editable, -1.0)
            order = score.argsort(dim=1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, arange)
            sel = editable & (rank < k.unsqueeze(1))
            if not sel.any():
                break

            x_state = F.one_hot(tokens.clamp(min=0), V).to(self.dtype)
            x_state = torch.where(
                sel.unsqueeze(-1), torch.randn_like(x_state), x_state)
            # clean everywhere except the re-noised subset; pad stays noise
            noise_levels = torch.where(
                active & ~sel, zeros_bl, ones_bl)

            log_pred = self._refine_predict(
                x_state, noise_levels, active_mask=active)
            probs = log_pred.exp()
            self._last_refine_diag.append({
                'round': r,
                'H_open': torch.special.entr(
                    probs.float()).sum(-1)[sel].mean().item(),
                'frac_masked': (sel.sum() / n_edit.sum().clamp(min=1)).item(),
            })

            if do_sample:
                logits = log_pred.clone()
                logits[..., pad_id] = float('-inf')
                if p_nucleus < 1.0:
                    for i in range(0, logits.shape[0], 16):
                        flm_utils.top_k_top_p_filtering(
                            logits[i:i + 16], top_p=p_nucleus)
                u = torch.rand_like(logits).clamp_(min=1e-12, max=1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                pred = (logits / max(temperature, 1e-8)
                        + gumbel).argmax(dim=-1)
            else:
                pred = probs.argmax(dim=-1)
            tokens = torch.where(sel, pred, tokens)

        return torch.where(active, tokens, torch.full_like(tokens, pad_id))

    @torch.no_grad()
    def _posterior_refine(self, draft, clue_mask=None):
        """commit/re-noise refinement over the draft's active region.

        presents the whole draft as clean context, reads each token's
        posterior confidence, commits tokens with max-prob >=
        sampling.refinement_threshold, re-noises the rest, and re-predicts
        for sampling.refinement_rounds rounds. clue_mask positions (e.g. a
        prompt prefix) stay frozen clean context; never-inserted (pad)
        positions are left untouched.
        """
        device = self.device
        V = self.vocab_size
        B, L = draft.shape
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, 'eos_token_id', None) or 0

        rounds = int(getattr(self.config.sampling, 'refinement_rounds', 0))
        p = float(getattr(self.config.sampling, 'refinement_threshold', 0.9))
        # commit SAMPLED tokens rather than the per-position argmax. the
        # sampler's marginal is broad (H~5.35 nats, p_top1~0.30), so argmax at
        # every position falls to the same global mode -> filler. sampling is
        # only safe here because committed tokens are fed back as clean context
        # for the next round, so the joint stays coherent.
        do_sample = bool(getattr(
            self.config.sampling, 'refinement_sample', False))
        temperature = float(getattr(self.config.sampling, 'temperature', 1.0))
        p_nucleus = float(getattr(self.config.sampling, 'p_nucleus', 1.0))

        active = draft != pad_id
        clue = (clue_mask & active) if clue_mask is not None \
            else torch.zeros_like(active)
        editable = active & ~clue

        committed = torch.zeros_like(active)
        is_noise = torch.zeros_like(active)
        tokens = draft.clone()
        x_state = F.one_hot(tokens.clamp(min=0), V).to(self.dtype)
        zeros_bl = torch.zeros(B, L, device=device, dtype=self.dtype)
        ones_bl = torch.ones(B, L, device=device, dtype=self.dtype)
        self._last_refine_diag = []

        for r in range(rounds):
            clean_now = clue | committed | (editable & ~is_noise)
            noise_levels = torch.where(clean_now, zeros_bl, ones_bl)
            log_pred = self._refine_predict(
                x_state, noise_levels, active_mask=active)
            probs = log_pred.exp()
            # per-round trace: mean predictive entropy over the positions still
            # uncommitted. the point of feeding commitments back as clean
            # context is that this should FALL round over round; if it stays at
            # the sampler's ~5.35 nats the model has not learned the joint.
            _open = editable & ~committed
            if _open.any():
                self._last_refine_diag.append({
                    'round': r,
                    'H_open': torch.special.entr(
                        probs.float()).sum(-1)[_open].mean().item(),
                    'frac_committed': (committed.sum()
                                       / editable.sum().clamp(min=1)).item(),
                })
            if do_sample:
                logits = log_pred.clone()
                logits[..., pad_id] = float('-inf')
                if p_nucleus < 1.0:
                    for i in range(0, logits.shape[0], 16):
                        flm_utils.top_k_top_p_filtering(
                            logits[i:i + 16], top_p=p_nucleus)
                u = torch.rand_like(logits).clamp_(min=1e-12, max=1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                pred = (logits / max(temperature, 1e-8)
                        + gumbel).argmax(dim=-1)
                # confidence = prob of the token actually drawn, so an unlucky
                # draw at a resolved position defers instead of locking in
                conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
            else:
                conf, pred = probs.max(dim=-1)

            refinable = editable & ~committed
            if r == rounds - 1:
                newly = refinable  # final round commits everything left
            elif p > 0:
                newly = (conf >= p) & refinable
            else:
                # confidence-ordered fraction schedule: commit ~1/rounds of the
                # editable positions each round. the threshold rule degenerates
                # to an identity -- round 0 presents the WHOLE draft as clean
                # context, so the model just autoencodes it (measured H 0.08,
                # p_top1 0.98), every position clears 0.9 at once, and nothing
                # is ever re-noised or reconsidered.
                target = torch.ceil(
                    editable.sum(1).float() * (r + 1) / rounds).long()
                k = (target - committed.sum(1)).clamp(min=0)
                score = conf.float().masked_fill(~refinable, -float('inf'))
                order = score.argsort(dim=1, descending=True)
                rank = torch.empty_like(order)
                rank.scatter_(1, order, torch.arange(
                    L, device=device).expand(B, L).contiguous())
                newly = refinable & (rank < k.unsqueeze(1))
            committed = committed | newly
            # commit on `newly`, NOT `committed`: with sampling on, re-applying
            # this round's draw to already-committed positions would resample
            # them every round and nothing would ever stay fixed
            tokens = torch.where(newly, pred, tokens)
            x_state = torch.where(
                newly.unsqueeze(-1),
                F.one_hot(pred, V).to(self.dtype), x_state)

            if r < rounds - 1:
                renoise = editable & ~committed
                x_state = torch.where(
                    renoise.unsqueeze(-1),
                    torch.randn_like(x_state), x_state)
                is_noise = renoise

        return torch.where(active, tokens, torch.full_like(tokens, pad_id))

    # -- optimizer --

    def configure_optimizers(self):
        # head LR multiplier (#4): the backbone is warm-started (wants a small
        # lr) but the insertion head trains from scratch -> give it its own
        # param group at lr * mult so it catches up without disturbing the
        # denoiser. mult=1.0 reproduces the single-group optimizer exactly.
        if (self.insertion_head is not None
                and self.insertion_head_lr_mult != 1.0):
            head_ids = {id(p) for p in self.insertion_head.parameters()}
            backbone_params = [p for p in self._get_parameters()
                               if id(p) not in head_ids]
            param_groups = [
                {'params': backbone_params, 'lr': self.lr},
                {'params': list(self.insertion_head.parameters()),
                 'lr': self.lr * self.insertion_head_lr_mult},
            ]
        else:
            param_groups = self._get_parameters()
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.config.optim.weight_decay,
        )
        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler,
            optimizer=optimizer)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
            }
        }

    def on_before_optimizer_step(self, optimizer):
        """update ema after optimizer step."""
        # manual optimization (gradient surgery) updates ema itself
        if self.automatic_optimization and self.ema:
            self.ema.update(self._get_parameters())

    def on_train_batch_end(self, *args, **kwargs):
        # project the sphere embedding table back onto the unit sphere after
        # the optimizer step (no-op for linear). get_sphere_embeddings also
        # normalizes at read time, so this only keeps the raw weights bounded
        if self.interpolant_type == 'spherical':
            self.backbone.renormalize_weights()

    # -- checkpointing --

    def on_load_checkpoint(self, checkpoint):
        self._is_resuming = True
        if self.ema:
            self._pending_ema_state = checkpoint.get('ema', None)
        self.fast_forward_epochs = checkpoint.get(
            'loops', {}).get('fit_loop', {}).get(
            'epoch_progress', {}).get('current', {}).get('completed', None)
        self.fast_forward_batches = checkpoint.get(
            'loops', {}).get('fit_loop', {}).get(
            'epoch_loop.batch_progress', {}).get(
            'current', {}).get('completed', None)

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()
        checkpoint['state_dict'] = collections.OrderedDict(
            (k, v) for k, v in checkpoint['state_dict'].items()
            if not k.startswith('teacher'))

    def on_train_start(self):
        if self.ema:
            # load the resumed shadow params (on cpu) BEFORE moving to device --
            # load_state_dict replaces shadow_params, so moving first leaves the
            # freshly-loaded cpu tensors on cpu and ema.update device-mismatches.
            if self._pending_ema_state is not None:
                self.ema.load_state_dict(self._pending_ema_state)
                self._pending_ema_state = None
            self.ema.move_shadow_params_to_device(self.device)

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)


#  eflow: flow language model (teacher -- standard flow matching)

class EFlow(ExpandingLanguageModel):
    """standard flow matching with per-position noise levels (teacher).

    each position has its own sigma_i from when it was inserted; target is
    always one-hot. loss: -(onehot * log_f).sum(-1) per active position.
    """

    def loss(self, x0, current_accumulation_step=None, train_mode=False):
        B = x0.shape[0]

        tau_t = self._sample_t_interval(
            B, current_accumulation_step,
            t_min=self.t_min, t_max=self.t_max)
        schedule = self.augmentation.insertion_schedule
        cutoff = getattr(schedule, 'insert_end', 1.0)
        growth_fraction = float(self.config.algo.get('rate_growth_training_fraction', 0.0))
        if train_mode and growth_fraction:
            if not 0.0 < growth_fraction < 1.0 or self.insertion_head_mode != 'rate':
                raise ValueError("Growth-state training requires a rate head and a fraction in (0, 1).")
            # Sample the same insertion CDF used by the inference growth grid.
            growth_time = schedule.inv(torch.rand_like(tau_t))
            tau_t = torch.where(
                torch.rand_like(tau_t) < growth_fraction, self._t_to_tau(growth_time), tau_t)
        tail_fraction = float(self.config.algo.get('denoise_tail_training_fraction', 0.0))
        if train_mode and tail_fraction:
            tail_start = float(self.config.algo.get('denoise_tail_training_start', cutoff))
            if not 0.0 < tail_fraction < 1.0 or not 0.0 < cutoff <= tail_start < 1.0:
                raise ValueError("Tail training requires a valid fraction and a start at or after the growth cutoff.")
            tail_time = tail_start + (1.0 - tail_start) * torch.rand_like(tau_t)
            tau_t = torch.where(
                torch.rand_like(tau_t) < tail_fraction, self._t_to_tau(tail_time), tau_t)
        empty_fraction = float(self.config.algo.get('rate_empty_training_fraction', 0.0))
        if train_mode and empty_fraction:
            if not 0.0 < empty_fraction < 1.0 or self.insertion_head_mode != 'rate':
                raise ValueError("Empty-state training requires a rate head and a fraction in (0, 1).")
            tau_t = torch.where(torch.rand_like(tau_t) < empty_fraction, 0.0, tau_t)
        t = self._tau_to_t(tau_t)

        rollout_fraction = float(self.config.algo.get('denoise_tail_rollout_fraction', 0.0))
        rollout_rows = None
        corruption_time = t
        if train_mode and rollout_fraction:
            rollout_steps = int(self.config.algo.get('denoise_tail_rollout_steps', 1))
            rollout_span = float(self.config.algo.get('denoise_tail_rollout_span', 1 / 16))
            if (not 0.0 < rollout_fraction <= 1.0 or not 0.0 < cutoff < 1.0
                    or self.interpolant_type != 'linear'
                    or rollout_steps < 1 or not 0.0 < rollout_span <= 1.0):
                raise ValueError("Invalid training rollout fraction, span, step count, cutoff, or interpolant.")
            rollout_rows = (t > cutoff) & (torch.rand_like(t) < rollout_fraction)
            # A tail rollout has constant support, so all selected positions
            # can retain the sampled training insertion times.
            source_time = t - torch.rand_like(t) * (t - cutoff).clamp(0.0, rollout_span)
            corruption_time = torch.where(rollout_rows, source_time, t)
        count_target = None
        if train_mode and self.config.algo.get('rate_interval_loss_weight', 0.0):
            source_mass = schedule.at(t)
            target_mass = source_mass + (1 - source_mass) * torch.rand_like(t)
            count_target = torch.maximum(t, schedule.inv(target_mass))
        aug_state = self.corrupt_augmented(x0, corruption_time, t_target=count_target)
        if rollout_rows is not None and rollout_rows.any():
            with torch.no_grad():
                source = corruption_time[rollout_rows]
                target_time = t[rollout_rows]
                arrivals = aug_state.insertion_times[rollout_rows]
                active = aug_state.active_mask[rollout_rows]
                latents = aug_state.x_t[rollout_rows]
                noise = aug_state.noise_levels[rollout_rows]
                update = active
                if self.augmentation.anchor_mode == 'clean' and aug_state.anchor_mask is not None:
                    update = active & ~aug_state.anchor_mask[rollout_rows]
                start = source
                for step in range(1, rollout_steps + 1):
                    end = target_time if step == rollout_steps else torch.lerp(start, target_time, step / rollout_steps)
                    prediction = self.forward(
                        latents, self._t_to_tau(source), noise, active_mask=active,
                    ).exp()
                    source_local = self._local_bl1(source, arrivals)
                    target_local = self._local_bl1(end, arrivals)
                    if self.mixing_interp is None:
                        fraction = ((target_local - source_local)
                                    / (1.0 - source_local).clamp_min(1e-6))
                        transported = torch.lerp(latents, prediction.to(latents.dtype), fraction)
                    else:
                        gamma = self.mixing_interp.Gamma(source_local, target_local).to(latents.dtype)
                        delta = self.mixing_interp.Delta(source_local, target_local).to(latents.dtype)
                        transported = gamma * latents + delta * prediction
                    latents = torch.where(update[..., None], transported, latents)
                    target_noise = compute_noise_levels_at_time(
                        end, arrivals, mixing_interp=self.mixing_interp)
                    noise = torch.where(update, target_noise, noise)
                    source = end
                aug_state.x_t[rollout_rows] = latents
                aug_state.local_times[rollout_rows] = torch.where(
                    update, target_local.squeeze(-1), aug_state.local_times[rollout_rows])
                aug_state.noise_levels[rollout_rows] = noise
        growth_rollout_fraction = float(self.config.algo.get('denoise_growth_rollout_fraction', 0.0))
        if train_mode and growth_rollout_fraction:
            growth_rollout_steps = int(self.config.algo.get('denoise_growth_rollout_steps', 1))
            if (not 0.0 < growth_rollout_fraction <= 1.0 or not 0.0 < cutoff < 1.0
                    or self.interpolant_type != 'linear' or self.mixing_interp is None
                    or growth_rollout_steps < 1):
                raise ValueError("Growth rollout requires nonlinear mixing in linear space and a valid fraction and cutoff.")
            growth_rows = (t < cutoff) & (torch.rand_like(t) < growth_rollout_fraction)
            if growth_rows.any():
                with torch.no_grad():
                    end = t[growth_rows]
                    start = end - torch.rand_like(end) * end.clamp(max=1 / 16)
                    arrivals = aug_state.insertion_times[growth_rows]
                    active = aug_state.active_mask[growth_rows]
                    update = active
                    if self.augmentation.anchor_mode == 'clean' and aug_state.anchor_mask is not None:
                        update = active & ~aug_state.anchor_mask[growth_rows]
                    start_noise = compute_noise_levels_at_time(start, arrivals, mixing_interp=self.mixing_interp)
                    end_noise = aug_state.noise_levels[growth_rows]
                    end_latents = aug_state.x_t[growth_rows]
                    # Undo the clean interpolation to recover the same Gaussian draw at start.
                    # Positions arriving in the interval are pure noise at start.
                    noise_ratio = (start_noise / end_noise.clamp_min(1e-6)).to(end_latents.dtype)
                    start_latents = torch.lerp(
                        aug_state.target[growth_rows].to(end_latents.dtype), end_latents, noise_ratio[..., None])
                    start_latents = torch.where(update[..., None], start_latents, end_latents)
                    start_noise = torch.where(update, start_noise, end_noise)
                    latents = start_latents
                    source = start
                    source_noise = start_noise
                    for step in range(1, growth_rollout_steps + 1):
                        target_time = end if step == growth_rollout_steps else torch.lerp(
                            start, end, step / growth_rollout_steps)
                        expanded = active & (arrivals <= target_time[:, None])
                        target_noise = end_noise if step == growth_rollout_steps else (
                            compute_noise_levels_at_time(target_time, arrivals, mixing_interp=self.mixing_interp))
                        if growth_rollout_steps == 1:
                            expanded = active
                            prediction = self.forward(
                                latents, self._t_to_tau(source), source_noise, active_mask=active,
                            ).exp().to(end_latents.dtype)
                        else:
                            # Keep one Gaussian draw per original token, but present
                            # each intermediate expansion to the model left-aligned.
                            order = torch.argsort(~expanded, dim=1, stable=True)
                            inverse = order.argsort(dim=1)
                            packed_latents = latents.gather(1, order[..., None].expand_as(latents))
                            packed_noise = source_noise.gather(1, order)
                            packed_active = expanded.gather(1, order)
                            prediction = self.forward(
                                packed_latents, self._t_to_tau(source), packed_noise,
                                active_mask=packed_active,
                            ).exp().to(end_latents.dtype)
                            prediction = prediction.gather(1, inverse[..., None].expand_as(prediction))
                        # Apply the same noise-ratio transport as the sampler.
                        fraction = (1.0 - target_noise / source_noise.clamp_min(1e-6)).clamp(0.0, 1.0)
                        rolled = torch.lerp(latents, prediction, fraction.to(end_latents.dtype)[..., None])
                        latents = torch.where((expanded & update)[..., None], rolled, latents)
                        source = target_time
                        source_noise = target_noise
                    aug_state.x_t[growth_rows] = torch.where(update[..., None], latents, end_latents)
        active_mask = aug_state.active_mask
        anchor_mask = aug_state.anchor_mask
        target = aug_state.target
        expansion_intervals = int(self.config.algo.get('denoise_expansion_intervals', 0))
        expanded = train_mode and expansion_intervals > 0 and bool((t < cutoff).any())

        # Clean-context conditioning: pin a bernoulli subset of
        # active positions to sigma=0 one-hot context and drop them from the
        # loss. no-op when algo.clean_context_fraction <= 0.
        clean_mask = self._sample_clean_context(
            aug_state.active_mask, aug_state.anchor_mask)
        x_t_in, nl_in = self._apply_clean_context(
            aug_state.x_t, aug_state.noise_levels, aug_state.target,
            clean_mask)
        loss_mask = (aug_state.active_mask if clean_mask is None
                     else (aug_state.active_mask & ~clean_mask))

        # return_hidden when the insertion head OR the content prior is active
        if self.learned_insertion or self.insert_content_head is not None:
            if expanded:
                hidden, t_cond = self.forward(
                    x_t_in, tau_t, nl_in, features_only=True,
                    active_mask=active_mask)
            else:
                log_f, hidden, t_cond = self.forward(
                    x_t_in, tau_t, nl_in, return_hidden=True,
                    active_mask=active_mask)
            if self.learned_insertion:
                insertion_loss = self._compute_insertion_loss(
                    hidden, t_cond,
                    aug_state.gap_counts, aug_state.lengths, t,
                    t_target=count_target,
                    integrated_gap_counts=aug_state.integrated_gap_counts)
                # The gap loss is zero after the cutoff, so compensate
                # for the lower probability of drawing a growth state.
                if train_mode and tail_fraction:
                    insertion_loss = insertion_loss / (1.0 - tail_fraction)
            else:
                insertion_loss = torch.tensor(0.0, device=self.device)
            if self.length_head is not None:
                length_loss = self._length_loss(
                    hidden, t_cond, aug_state.active_mask, x0)
                insertion_loss = insertion_loss \
                    + self.length_loss_weight * length_loss
                if train_mode:
                    self.log('train/length_loss', length_loss, sync_dist=True)
            if self.insert_content_head is not None:
                insertion_loss = insertion_loss + self.insert_prior_loss_weight \
                    * self._content_prior_loss(hidden, t_cond, aug_state)
        elif not expanded:
            log_f = self.forward(
                x_t_in, tau_t, nl_in,
                active_mask=active_mask)
            insertion_loss = torch.tensor(0.0, device=self.device)
        else:
            insertion_loss = torch.tensor(0.0, device=self.device)

        if expanded:
            # Keep gap supervision on the state at t. For the denoiser,
            # reveal arrivals up to the next CDF grid point at local time zero.
            cdf_index = (schedule.at(t) * expansion_intervals).floor() + 1
            next_mass = (cdf_index / expansion_intervals).clamp(max=1.0)
            target_time = torch.maximum(t, schedule.inv(next_mass))
            x_expanded, target, noise, active_mask, anchor_mask = (
                aug_state.expand_for_denoising(target_time))
            clean_mask = self._sample_clean_context(active_mask, anchor_mask)
            x_t_in, nl_in = self._apply_clean_context(
                x_expanded, noise, target, clean_mask)
            loss_mask = active_mask if clean_mask is None else active_mask & ~clean_mask
            log_f = self.forward(x_t_in, tau_t, nl_in, active_mask=active_mask)

        # Targets are one-hot. Gather the target log probability so backward
        # need not retain the full vocabulary-sized target tensor.
        target_ids = target.argmax(dim=-1, keepdim=True)
        loss = -log_f.gather(-1, target_ids).squeeze(-1).float()

        if getattr(self.config.algo, 'learnable_loss_weighting', False):
            loss = self._apply_edm_weighting(loss, tau_t)

        # adaptive l2 stabilizer (flm): sg(w)*||pred-target||^2,
        # w = 1/(||·||^2 + c)^(1-gamma). down-weights samples already close
        # to clean, up-weights far ones. disabled when weight <= 0 (default)
        adaptive_l2_weight = float(getattr(
            self.config.algo, 'adaptive_l2_weight', 0.0))
        if adaptive_l2_weight > 0:
            gamma_a = float(getattr(
                self.config.algo, 'adaptive_l2_gamma', 0.5))
            c_a = float(getattr(self.config.algo, 'adaptive_l2_c', 1e-3))
            err = (log_f.exp() - target) * active_mask.unsqueeze(-1).float()
            delta_sq = (err ** 2).mean(dim=(1, 2))      # (B,)
            w = 1.0 / (delta_sq + c_a).pow(1.0 - gamma_a)
            aux_l2 = (stopgrad(w) * delta_sq).mean()    # scalar
            # broadcast onto per-token loss so _loss aggregation yields
            # token_nll + λ·aux_l2
            loss = loss + adaptive_l2_weight * aux_l2
            if train_mode:
                self.log('train/adaptive_l2', aux_l2, sync_dist=True)

        # entropy floor at content positions (objective knob 2): penalize the
        # student's per-position predictive entropy when it drops below hmin, at
        # active non-anchor positions (pos>=1). directly counters the over-sharp
        # collapse that produces the filler token. off when weight<=0. hmin >>
        # max entropy (~ln V) degenerates to a plain entropy bonus (maximize H).
        efw = float(getattr(self.config.algo, 'entropy_floor_weight', 0.0))
        log_ent = bool(getattr(self.config.algo, 'log_content_entropy', False))
        if efw > 0 or log_ent:
            H = -(log_f.exp() * log_f).sum(dim=-1)          # (B, L) nats
            content = loss_mask.clone()
            content[:, 0] = False                           # drop anchor slot
            if anchor_mask is not None:
                content = content & ~anchor_mask
            cf = content.float()
            denom = cf.sum().clamp(min=1.0)
            mean_H = (H * cf).sum() / denom
            if efw > 0:
                hmin = float(getattr(
                    self.config.algo, 'entropy_floor_hmin', 6.0))
                floor_loss = (F.relu(hmin - H) * cf).sum() / denom
                loss = loss + efw * floor_loss
                if train_mode:
                    self.log('train/entropy_floor', floor_loss, sync_dist=True)
            if train_mode:
                self.log('train/content_entropy', mean_H, sync_dist=True)

        return loss, loss_mask, insertion_loss

    def _refine_predict(self, x_state, noise_levels, active_mask=None):
        # Derive global time from the mean active noise.
        m = (active_mask if active_mask is not None
             else torch.ones_like(noise_levels, dtype=torch.bool)).to(
                 noise_levels.dtype)
        sigma_bar = (noise_levels * m).sum(1) / m.sum(1).clamp(min=1)
        return self.forward(x_state, self._t_to_tau(1.0 - sigma_bar),
                            noise_levels, active_mask=active_mask)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5):
        """flexmdm-style growing-sequence euler sampler.

        the trajectory starts fully padded (K=0) and grows to length
        K_final ≤ L via per-step insertions; existing latents shift to make
        room and evolve under the mean-velocity euler step. positions in
        [K_final, L) are emitted as pad. active positions stay left-aligned
        (0..K-1); pad latents at K..L-1 are pure σ=1 noise never updated,
        matching the compact training distribution. without an insertion
        head, the plan is K(t) = #{τ ≤ t} for sorted τ ~ schedule.inv(U).
        """
        if self._refinement_enabled() and not getattr(
                self, '_in_refine_draft', False):
            return self._refine_from_draft(
                num_samples, num_steps=num_steps, eps=eps)
        if num_steps is None:
            num_steps = self.config.sampling.steps
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]

        B = num_samples
        V = self.vocab_size
        L = self.num_tokens
        device = self.device
        schedule = self.augmentation.insertion_schedule

        pos_arange = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
        batch_idx = (torch.arange(B, device=device)
                     .unsqueeze(1).expand(B, L))
        # τ_min lets the first euler step skip the dead t-interval the τ→t
        # lut concentrates near τ=0. default 0.0 preserves behavior
        tau_min_sample = float(getattr(
            self.config.sampling, 'tau_min', 0.0))
        # Use equal-CDF growth intervals before the cutoff and denoise after it.
        insert_end = float(getattr(schedule, 'insert_end', 1.0))
        legacy_grid = bool(getattr(
            self.config.sampling, 'legacy_uniform_grid', False))
        growth_steps = num_steps - 1
        split_grid = self.config.sampling.get('balanced_eflow_grid', False)
        if split_grid:
            if legacy_grid or not 0.0 < insert_end < 1.0 or num_steps < 2:
                raise ValueError("A split EFlow grid needs a cutoff and at least two intervals.")
            growth_fraction = self.config.sampling.get('eflow_growth_grid_fraction', insert_end)
            if not 0.0 < growth_fraction < 1.0:
                raise ValueError("The EFlow growth grid fraction must lie between zero and one.")
            growth_steps = min(num_steps - 1, max(1, round(num_steps * growth_fraction)))
        if not legacy_grid and insert_end < 1.0 and num_steps > 1:
            cdf = torch.linspace(0.0, 1.0, growth_steps + 1, device=device)
            t_ins = schedule.inv(cdf)
            tail = torch.linspace(insert_end, 1.0, num_steps - growth_steps + 1, device=device)
            diagnostic_readout = self.config.sampling.get('diagnostic_readout_time')
            if diagnostic_readout is not None:
                if not split_grid or num_steps - growth_steps < 2 or not insert_end < diagnostic_readout < 1.0:
                    raise ValueError("A fixed readout time needs a split grid and two denoising intervals.")
                tail[:-1] = torch.linspace(
                    insert_end, diagnostic_readout, num_steps - growth_steps, device=device)
            t_grid = torch.cat([t_ins, tail[1:]])
            tau_vals = self._t_to_tau(t_grid)
        else:
            tau_vals = torch.linspace(
                tau_min_sample, 1.0, num_steps + 1, device=device)

        spherical = self.interpolant_type == 'spherical'
        gaussian_scale = self.augmentation.noise_scale
        # pad latents: pure noise, σ=1, ins_time=2.0 (sentinel). spherical
        # latents live on the unit sphere in embedding space (B, L, d)
        if spherical:
            d = self.backbone.sphere_embed.embedding_dim
            z = sphere_normalize(
                torch.randn((B, L, d), device=device, dtype=self.dtype))
        else:
            z = torch.randn((B, L, V), device=device, dtype=self.dtype)
            if gaussian_scale != 1.0:
                z.mul_(gaussian_scale)
        ins_times = torch.full((B, L), 2.0, device=device)

        # special-token anchoring (matches training): seed anchors at
        # positions 0..A-1 with τ=0 (always-active); they shift right as
        # gaps fill, as in training compaction
        anchor_mode = getattr(self.augmentation, 'anchor_mode', 'none')
        anchor_token_ids = getattr(
            self.augmentation, 'anchor_token_ids', []) or []
        use_anchoring = (anchor_mode != 'none'
                         and len(anchor_token_ids) > 0)
        anchor_mask: Optional[torch.Tensor] = None
        anchor_grid: Optional[torch.Tensor] = None
        if use_anchoring:
            A = len(anchor_token_ids)
            ins_times[:, :A] = 0.0
            anchor_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
            anchor_mask[:, :A] = True
            if anchor_mode == 'clean':
                # pin anchor latents to the clean token representation
                # (re-clamped each step); anchor_grid carries the id through
                # shift-and-insert. one-hot (linear) or sphere embed (spherical)
                anchor_grid = torch.full(
                    (B, L), -1, dtype=torch.long, device=device)
                for i_a, tok_id in enumerate(anchor_token_ids):
                    if spherical:
                        e = self.backbone.get_sphere_embeddings(
                            torch.tensor([[int(tok_id)]], device=device))
                        z[:, i_a, :] = e[0, 0].to(z.dtype)
                    else:
                        z[:, i_a, :] = 0.0
                        z[:, i_a, int(tok_id)] = 1.0
                    anchor_grid[:, i_a] = int(tok_id)
            # 'present' mode: keep z as fresh noise; flow matching denoises
            # anchor slots toward their tokens

        use_insertion_head = (self.learned_insertion
                              and self.insertion_head is not None)

        # fixed-length sanity mode: all L positions active from t=0, no
        # insertion. drives the teacher forward fmlm-style so the same weights
        # can be compared apples-to-apples against the growing sampler
        fixed_length = bool(getattr(
            self.config.sampling, 'fixed_length', False))
        if fixed_length:
            ins_times = torch.zeros_like(ins_times)
            use_insertion_head = False
            ins_plan = torch.zeros(B, L, device=device)
        elif not use_insertion_head:
            # pre-sample sorted insertion plan: K(t) = #{τ ≤ t}, sorted so
            # insertions are trailing-gap appends (preserve left-alignment)
            eps_t = 1e-6
            u = torch.rand(B, L, device=device)
            ins_plan = schedule.inv(u)
            ins_plan = eps_t + (1 - 2 * eps_t) * ins_plan
            ins_plan, _ = ins_plan.sort(dim=1)

        # cached previous-step context hiddens for the learned insertion prior
        # (no-op when learned_insert_prior is off; stays None otherwise)
        prev_hidden = None
        prev_t_cond = None
        # insertion-timing diagnostics: active count + t after each step, and the
        # per-position insertion times, so _last_ins_diag can report WHEN in
        # t∈[0,1] tokens enter (mirrors the student sampler's diag).
        _traj_active: list = []
        _traj_t: list = []
        # length_draw=quantile: one u per sample, inverted through the length
        # head's posterior (truncated to L >= n_active) at every insertion node.
        # joint_insert: one binomial count to the target, split over gaps by a
        # multinomial, so the realized length lands on the target.
        # commit: each active position commits to a sampled token before the
        # final readout and is then held one-hot at sigma=0 (clean context).
        length_draw = str(getattr(self.config.sampling, 'length_draw', 'mean'))
        joint_insert = bool(getattr(self.config.sampling, 'joint_insert', False))
        commit = bool(getattr(self.config.sampling, 'commit', False))
        commit_order = str(getattr(self.config.sampling, 'commit_order', 'random'))
        assert not (commit and spherical), "sampling.commit needs the linear interpolant"
        u_len = (torch.rand(B, device=device)
                 if length_draw == 'quantile' else None)
        committed = torch.zeros(B, L, dtype=torch.bool, device=device)
        commit_tok = torch.zeros(B, L, dtype=torch.long, device=device)

        def _pin(z):
            if not committed.any():
                return z
            z = z.clone()
            b_idx, p_idx = committed.nonzero(as_tuple=True)
            z[b_idx, p_idx] = 0.0
            z[b_idx, p_idx, commit_tok[b_idx, p_idx]] = 1.0
            return z

        for i in range(num_steps):
            tau_curr = tau_vals[i].expand(B)
            tau_next = tau_vals[i + 1].expand(B)
            t_curr = self._tau_to_t(tau_curr)
            t_next = self._tau_to_t(tau_next)
            dt = t_next - t_curr

            # step 1a: trailing-gap insertion (no insertion head)
            if not use_insertion_head:
                target_K = (ins_plan <= t_curr.unsqueeze(1)).long().sum(1)
                cur_K = (ins_times < 2.0).long().sum(1)
                # newly-inserted positions: indices in [cur_K, target_K)
                new_slot = (
                    (pos_arange.expand(B, L) >= cur_K.unsqueeze(1))
                    & (pos_arange.expand(B, L) < target_K.unsqueeze(1)))
                if new_slot.any():
                    fresh = torch.randn(
                        (B, L, V), device=device, dtype=self.dtype)
                    if not spherical and gaussian_scale != 1.0:
                        fresh.mul_(gaussian_scale)
                    z = torch.where(new_slot.unsqueeze(-1), fresh, z)
                    # learned insertion prior: overwrite the fresh noise of the
                    # new trailing slots with mu_V(left context) + noise (no-op
                    # when off / first step)
                    z = self._seed_insert_prior(
                        z, new_slot, cur_K, prev_hidden, prev_t_cond)
                    ins_times = torch.where(
                        new_slot,
                        t_curr.unsqueeze(1).expand_as(ins_times),
                        ins_times)

            # Apply insertions before denoising.
            if use_insertion_head and i < growth_steps:
                active_pre = ins_times < 2.0
                nl_pre = compute_noise_levels_at_time(
                    t_curr, ins_times.clamp(max=1.0),
                    mixing_interp=self.mixing_interp)
                noise_levels_pre = torch.where(
                    active_pre, nl_pre,
                    torch.ones_like(ins_times, dtype=self.dtype))
                if anchor_mode == 'clean' and anchor_mask is not None:
                    noise_levels_pre = torch.where(
                        anchor_mask, torch.zeros_like(noise_levels_pre),
                        noise_levels_pre)
                noise_levels_pre = torch.where(
                    committed, torch.zeros_like(noise_levels_pre),
                    noise_levels_pre)
                hidden, t_cond = self.forward(
                    z, tau_curr, noise_levels_pre, features_only=True,
                    active_mask=active_pre)

                n_active = active_pre.sum(1)
                if self.length_head is not None:
                    # Draw the count from the remaining predicted length and use gap logits for placement.
                    place = self.insertion_head(
                        hidden, t_cond, return_logits=True).float()  # (B, L+1)
                    gv = (torch.arange(L + 1, device=device).view(1, -1)
                          <= n_active.view(-1, 1))
                    pi = F.softmax(place.masked_fill(~gv, float('-inf')), dim=-1)
                    len_logits = self.length_head(hidden, t_cond, active_pre)
                    if length_draw == 'quantile':
                        # untruncated inverse cdf: re-truncating to L >= n at a
                        # fixed u ratchets the target upward as n grows
                        cdf = F.softmax(len_logits.float(), dim=-1).cumsum(-1)
                        e_len = ((cdf < u_len.view(-1, 1)).sum(-1) + 1).float()
                    else:
                        e_len = self.length_head.expected_length(len_logits)
                    e_len = torch.maximum(
                        e_len.clamp(max=float(L)), n_active.float())
                    a_c = schedule.at(
                        t_curr.clamp(min=1e-6, max=1.0 - 1e-6)).float()
                    a_n = schedule.at(
                        t_next.clamp(min=1e-6, max=1.0 - 1e-6)).float()
                    p_ins = ((a_n - a_c).clamp(min=0.0)
                             / (1.0 - a_c).clamp(min=1e-6)).clamp(0.0, 1.0)
                    remaining = ((e_len.round() - n_active.float())
                                 .clamp(min=0.0))  # (B,) budget to the target
                    if joint_insert:
                        # last inserting step fills the rest of the budget.
                        # with insert_end < 1 the step reaching insert_end
                        # already has p_ins = 1 and later steps insert nothing
                        if i == num_steps - 2 and insert_end >= 1.0:
                            p_ins = torch.ones_like(p_ins)
                        k = torch.distributions.Binomial(
                            total_count=remaining, probs=p_ins).sample().long()
                        ext = torch.zeros(
                            B, L + 1, dtype=torch.long, device=device)
                        k_max = int(k.max().item())
                        if k_max > 0:
                            draws = torch.multinomial(
                                pi, k_max, replacement=True)  # (B, k_max)
                            keep = (torch.arange(k_max, device=device)
                                    .view(1, -1) < k.view(-1, 1))
                            ext.scatter_add_(1, draws, keep.long())
                    else:
                        probs = (p_ins.view(-1, 1) * pi).clamp(0.0, 1.0)
                        ext = torch.distributions.Binomial(
                            total_count=remaining.view(-1, 1),
                            probs=probs).sample().long()
                else:
                    expected_gaps = self._rate_gap_means(hidden, t_cond, n_active, t_curr)
                    if self.config.sampling.get('integrate_insertion_hazard', False):
                        # Freeze the predicted counts during this jump and
                        # integrate the schedule's conditional arrival mass.
                        source_mass = schedule.at(t_curr.float())
                        target_mass = schedule.at(t_next.float())
                        interval_mass = ((target_mass - source_mass)
                                         / (1 - source_mass).clamp_min(1e-6)).clamp(0, 1)
                        mean_ext = expected_gaps * interval_mass[:, None]
                    else:
                        rate_scale = self._clamp_rate_scale(
                            schedule.rate_scale_factor(
                                t_curr.clamp(min=1e-6, max=1.0 - 1e-6)).float())
                        len_rate = expected_gaps * rate_scale[:, None]
                        mean_ext = len_rate * dt.float()[:, None]
                    if self.insertion_interval_law == 'binomial':
                        # realize the per-gap mean as a binomial over the
                        # not-yet-inserted budget, so counts self-cap as
                        # n_active -> L instead of growing unbounded like the
                        # poisson draw (matches the flow-map sampler)
                        remaining = (L - n_active).clamp(min=0).float()
                        probs = (mean_ext / remaining.clamp(min=1.0).view(-1, 1)
                                 ).clamp(0.0, 1.0)
                        ext = torch.distributions.Binomial(
                            total_count=remaining.view(-1, 1),
                            probs=probs).sample().long()
                    else:
                        ext = torch.poisson(mean_ext).long()
                gap_arange = torch.arange(
                    L + 1, device=device).view(1, -1)
                gap_valid = gap_arange <= n_active.view(-1, 1)
                ext = ext * gap_valid.long()
                # row-cap (matches the flow-map sampler): drop only the excess
                # insertions per gap on overflow rather than zeroing the whole
                # row, so an overshooting step still inserts up to the buffer
                budget = (L - n_active).clamp(min=0).view(-1, 1)
                cumsum_before = ext.cumsum(dim=1) - ext
                allowed_per_gap = (budget - cumsum_before).clamp(min=0)
                ext = torch.minimum(ext, allowed_per_gap)

                # step 1c: shift-and-insert into expanded buffer
                ext_ex = ext.cumsum(dim=1)  # (B, L+1)
                new_len = (n_active + ext.sum(dim=1)).clamp(max=L)
                new_active = pos_arange.expand(B, -1) < new_len.unsqueeze(1)
                new_pos_orig = (pos_arange.expand(B, -1)
                                + ext_ex[:, :L])  # (B, L)

                # default new state: pad-noise + ins_time=2.0 everywhere
                new_z = torch.randn_like(z)
                if spherical:
                    new_z = sphere_normalize(new_z)
                elif gaussian_scale != 1.0:
                    new_z.mul_(gaussian_scale)
                new_ins_times = torch.full_like(ins_times, 2.0)

                # scatter old active latents to their shifted indices
                flat_b = batch_idx[active_pre]
                flat_old_p = pos_arange.expand(B, -1)[active_pre]
                flat_new_p = new_pos_orig[active_pre]
                new_z[flat_b, flat_new_p] = z[flat_b, flat_old_p]
                new_ins_times[flat_b, flat_new_p] = ins_times[
                    flat_b, flat_old_p]

                # shift anchor metadata along with the active set
                if anchor_mask is not None:
                    new_anchor_mask = torch.zeros_like(anchor_mask)
                    new_anchor_mask[flat_b, flat_new_p] = anchor_mask[
                        flat_b, flat_old_p]
                    anchor_mask = new_anchor_mask
                if anchor_grid is not None:
                    new_anchor_grid = torch.full_like(anchor_grid, -1)
                    new_anchor_grid[flat_b, flat_new_p] = anchor_grid[
                        flat_b, flat_old_p]
                    anchor_grid = new_anchor_grid
                if commit:
                    new_committed = torch.zeros_like(committed)
                    new_committed[flat_b, flat_new_p] = committed[
                        flat_b, flat_old_p]
                    new_commit_tok = torch.zeros_like(commit_tok)
                    new_commit_tok[flat_b, flat_new_p] = commit_tok[
                        flat_b, flat_old_p]
                    committed, commit_tok = new_committed, new_commit_tok

                # mark newly-inserted slots (active, not from an old
                # position): keep fresh-noise default, set ins_time = t_curr
                shifted_old = torch.zeros_like(new_active)
                shifted_old[flat_b, flat_new_p] = True
                newly_inserted = new_active & ~shifted_old
                new_ins_times = torch.where(
                    newly_inserted,
                    t_curr.unsqueeze(1).expand_as(new_ins_times),
                    new_ins_times)

                z = new_z
                ins_times = new_ins_times

                # learned insertion prior: seed the newly inserted gap slots from
                # their left neighbour's next-token prediction. shift the previous
                # step's hiddens (and per-position t_cond) through the SAME insert
                # mapping so they align with the post-insertion buffer. no-op when
                # the prior is off / first step.
                if self.insert_content_head is not None \
                        and prev_hidden is not None:
                    new_prev_h = torch.zeros_like(prev_hidden)
                    new_prev_h[flat_b, flat_new_p] = prev_hidden[
                        flat_b, flat_old_p]
                    tc = prev_t_cond
                    if tc is not None and tc.ndim == 3:
                        new_tc = torch.zeros_like(tc)
                        new_tc[flat_b, flat_new_p] = tc[flat_b, flat_old_p]
                        tc = new_tc
                    z = self._seed_insert_prior_shift(
                        z, newly_inserted, shifted_old, new_prev_h, tc)

            # step 2: active mask & per-position σ on post-insertion state
            active = ins_times < 2.0
            _traj_active.append(active.long().sum(1).float().mean().item())
            _traj_t.append(float(t_curr[0].item()))
            nl_active = compute_noise_levels_at_time(
                t_curr, ins_times.clamp(max=1.0),
                mixing_interp=self.mixing_interp)
            noise_levels = torch.where(
                active, nl_active,
                torch.ones_like(ins_times, dtype=self.dtype))
            # clean-anchor: σ=0 at anchor positions to match training
            if anchor_mode == 'clean' and anchor_mask is not None:
                noise_levels = torch.where(
                    anchor_mask, torch.zeros_like(noise_levels),
                    noise_levels)
            noise_levels = torch.where(
                committed, torch.zeros_like(noise_levels), noise_levels)

            # step 3: denoiser forward on post-insertion state. when the learned
            # insertion prior is on, also grab the pre-output hiddens to seed the
            # next step's trailing insertions from this step's left context.
            if self.insert_content_head is not None:
                log_pred, prev_hidden, prev_t_cond = self.forward(
                    z, tau_curr, noise_levels, active_mask=active,
                    return_hidden=True)
            else:
                log_pred = self.forward(z, tau_curr, noise_levels,
                                        active_mask=active)
            pred_probs = log_pred.exp()

            # step 4: final-step readout (active only; pad untouched).
            # spherical decodes from the predicted token distribution (z is a
            # (B,L,d) sphere point, not vocab probs), handled post-loop.
            if i == num_steps - 1:
                if spherical:
                    final_log_pred = log_pred
                else:
                    z = torch.where(active.unsqueeze(-1), pred_probs, z)
                    if anchor_mode == 'clean' and anchor_mask is not None:
                        one_hot_anchor = F.one_hot(
                            anchor_grid.clamp(min=0), V).to(z.dtype)
                        z = torch.where(
                            anchor_mask.unsqueeze(-1), one_hot_anchor, z)
                    z = _pin(z)
                break

            if commit:
                # commit time uniform on [insertion, final readout]: hazard
                # dt/(t_read - t), so every position commits before the readout
                t_read = self._tau_to_t(tau_vals[num_steps - 1].expand(B))
                p_commit = ((t_next - t_curr)
                            / (t_read - t_curr).clamp(min=1e-6)).clamp(0.0, 1.0)
                eligible = active & ~committed
                if anchor_mask is not None:
                    eligible = eligible & ~anchor_mask
                if commit_order == 'confidence':
                    # same per-row count as the random rule, but commit the
                    # positions with the most confident prediction first
                    n_c = torch.distributions.Binomial(
                        total_count=eligible.sum(1).float(),
                        probs=p_commit).sample().long()
                    conf = log_pred.max(-1).values.float().masked_fill(
                        ~eligible, float('-inf'))
                    rank = conf.argsort(dim=1, descending=True).argsort(dim=1)
                    new_c = eligible & (rank < n_c.view(-1, 1))
                else:
                    new_c = eligible & (torch.rand(B, L, device=device)
                                        < p_commit.view(-1, 1))
                if new_c.any():
                    pad_c = getattr(self.tokenizer, 'pad_token_id', None)
                    logits_c = log_pred[new_c].float().clone()  # (N, V)
                    if pad_c is not None:
                        logits_c[:, pad_c] = float('-inf')
                    temp_c = float(getattr(self.config.sampling, 'temperature', 1.0))
                    logits_c = logits_c / max(temp_c, 1e-8)
                    p_nuc = float(getattr(self.config.sampling, 'p_nucleus', 1.0))
                    if p_nuc < 1.0:
                        for j in range(0, logits_c.shape[0], 2048):
                            flm_utils.top_k_top_p_filtering(
                                logits_c[j:j + 2048], top_p=p_nuc)
                    commit_tok[new_c] = torch.multinomial(
                        F.softmax(logits_c, dim=-1), 1).squeeze(-1)
                    committed = committed | new_c

            # step 4: integration step on active positions only
            if spherical:
                # geodesic euler: v = Σ_k p_k log_x(e_k); per-position step
                # size dt_geo = (σ_t - σ_s)/σ_t covers the right fraction of
                # the remaining angle to the predicted clean embedding
                eps_g = self.augmentation.slerp_eps
                E = sphere_normalize(
                    self.backbone.sphere_embed.weight.detach())  # (V, d)
                vel = sphere_velocity_exact(z, E, pred_probs, eps=eps_g)
                sigma_s = compute_noise_levels_at_time(
                    t_next, ins_times.clamp(max=1.0))
                if anchor_mode == 'clean' and anchor_mask is not None:
                    sigma_s = torch.where(
                        anchor_mask, torch.zeros_like(sigma_s), sigma_s)
                dt_geo = ((noise_levels - sigma_s)
                          / noise_levels.clamp(min=eps_g)).clamp(0.0, 1.0)
                z_new = sphere_normalize(
                    exp_map(z, dt_geo.unsqueeze(-1) * vel, eps=eps_g))
            elif self.mixing_interp is None:
                v = (pred_probs - z) / (1.0 - t_curr.view(-1, 1, 1) + 1e-5)
                z_new = z + dt.view(-1, 1, 1) * v
            else:
                # flow-map one-step composition X_{curr,next} (== the linear
                # velocity euler above, generalized per position)
                ins_c = ins_times.clamp(max=1.0)
                lc = self._local_bl1(t_curr, ins_c)
                ln = self._local_bl1(t_next, ins_c)
                G = self.mixing_interp.Gamma(lc, ln).to(z.dtype)
                De = self.mixing_interp.Delta(lc, ln).to(z.dtype)
                z_new = G * z + De * pred_probs
            z = torch.where(active.unsqueeze(-1), z_new, z)  # preserve pad
            # clean-anchor: re-pin anchors to the clean token after the step
            if anchor_mode == 'clean' and anchor_mask is not None:
                if spherical:
                    anchor_clean = self.backbone.get_sphere_embeddings(
                        anchor_grid.clamp(min=0)).to(z.dtype)
                else:
                    anchor_clean = F.one_hot(
                        anchor_grid.clamp(min=0), V).to(z.dtype)
                z = torch.where(
                    anchor_mask.unsqueeze(-1), anchor_clean, z)
            z = _pin(z)

        # insertion-timing diagnostics: per-step active-count trajectory over the
        # t-grid (WHEN insertions happen) + insertion-time quantiles. same keys as
        # the student sampler so the val logger / sample_eval surface them.
        _final_active = (ins_times < 2.0)
        _fl = _final_active.long().sum(1).float()
        _it = ins_times.clamp(max=1.0)[_final_active]
        if _it.numel() == 0:
            _it = ins_times.new_zeros(1)
        _iq = torch.quantile(_it.float(), _it.new_tensor([0.1, 0.5, 0.9]))
        _traj = [round(x, 1) for x in _traj_active]
        _inserted = [round(_traj_active[0], 1)] + [
            round(_traj_active[j] - _traj_active[j - 1], 1)
            for j in range(1, len(_traj_active))]
        self._last_ins_diag = {
            'traj': _traj,
            't_grid': [round(x, 4) for x in _traj_t],
            'inserted_mean': _inserted,
            'final_len_mean': _fl.mean().item(),
            'final_len_std': _fl.std(unbiased=False).item(),
            'final_len_frac_full': (_fl >= L).float().mean().item(),
            'inserted_batch_std': 0.0,
            'commit_frac': (committed.sum() / _final_active.sum().clamp(min=1)).item(),
            'ins_time_q10': _iq[0].item(),
            'ins_time_q50': _iq[1].item(),
            'ins_time_q90': _iq[2].item(),
        }

        # variable-length output: argmax on active region, pad at
        # never-inserted positions; pad logit masked so it can't be content
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, 'eos_token_id', None) or 0
        # optional float64 decode + optional gumbel-max sampling with
        # temperature; both default off → deterministic argmax
        sampling_cfg = getattr(self.config, 'sampling', None)
        use_float64 = bool(getattr(sampling_cfg, 'use_float64', False))
        use_gumbel = bool(getattr(sampling_cfg, 'use_gumbel_argmax', False))
        temperature = float(getattr(sampling_cfg, 'temperature', 1.0))

        # spherical: decode from the final predicted log-probs (pad already
        # suppressed by _process_model_output) instead of argmaxing z
        if spherical:
            logits = (final_log_pred.to(torch.float64)
                      if use_float64 else final_log_pred).clone()
            logits[..., pad_id] = float('-inf')
            if use_gumbel:
                p_nucleus = float(getattr(sampling_cfg, 'p_nucleus', 1.0))
                if p_nucleus < 1.0:
                    for j in range(0, logits.shape[0], 16):
                        flm_utils.top_k_top_p_filtering(
                            logits[j:j + 16], top_p=p_nucleus)
                u = torch.rand_like(logits).clamp_(min=1e-12, max=1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                tokens = (logits / max(temperature, 1e-8)
                          + gumbel).argmax(dim=-1)
            else:
                tokens = logits.argmax(dim=-1)
            if anchor_mode == 'clean' and anchor_mask is not None:
                tokens = torch.where(
                    anchor_mask, anchor_grid.clamp(min=0), tokens)
            tokens = torch.where(
                active, tokens, torch.full_like(tokens, pad_id))
            return tokens

        z_masked = (z.to(torch.float64) if use_float64 else z).clone()
        if use_gumbel:
            # z holds probabilities; gumbel-max needs log-probs
            logits = z_masked.clamp_min(1e-30).log()
            logits[..., pad_id] = float('-inf')
            p_nucleus = float(getattr(sampling_cfg, 'p_nucleus', 1.0))
            if p_nucleus < 1.0:
                # chunk along batch dim to bound the int64 sort indices
                for i in range(0, logits.shape[0], 16):
                    flm_utils.top_k_top_p_filtering(
                        logits[i:i + 16], top_p=p_nucleus)
            u = torch.rand_like(logits).clamp_(min=1e-12, max=1.0 - 1e-12)
            gumbel = -torch.log(-torch.log(u))
            tokens = (logits / max(temperature, 1e-8) + gumbel).argmax(dim=-1)
        else:
            z_masked[..., pad_id] = float('-inf')
            tokens = z_masked.argmax(dim=-1)
        tokens = torch.where(
            active, tokens, torch.full_like(tokens, pad_id))
        # per-position diagnostics: token-aligned insertion times (2.0 = pad
        # sentinel) for the [cls]-vs-insertion-time analysis in sample_eval
        self._last_sample_tokens = tokens.detach().cpu()
        self._last_sample_ins_times = ins_times.detach().float().cpu()
        return tokens


#  efm: flow map language model (student -- one-step distillation)

class EFM(ExpandingLanguageModel):
    """flow map language model with psd/lsd self-distillation.

    learns a flow map D_{s,t}(x_s) from time s -> t with per-position noise
    and one-hot targets. loss L = (1-alpha)*L_diag + alpha*L_offdiag, where
    L_diag = -(target * log D_{t,t}).sum(-1) and L_offdiag is the psd/lsd
    consistency loss.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.teacher_model = None
        self._validate_configuration()

    def _validate_configuration(self):
        assert getattr(self.config.algo, 'double_temb', True), \
            "EFM requires double_temb=True"
        assert isinstance(self.config.algo.diagonal_fraction, float), \
            "diagonal_fraction must be a float"
        assert 0 <= self.config.algo.diagonal_fraction <= 1
        assert self.config.algo.distillation_method in ["PSD", "LSD", "ESD"], \
            "distillation_method must be PSD, LSD, or ESD"
        if getattr(self.config.algo, 'gradient_surgery', False):
            assert self.config.algo.distillation_method == "PSD", \
                "gradient_surgery is only supported with PSD"

    def setup(self, stage: str):
        if self.teacher_model is None:
            self._initialize_teacher()
        if stage == 'fit' and not self._is_resuming:
            if getattr(self.config.algo, 'initialize_student_from_teacher', False):
                print(">>> initializing student from teacher...")
                self._initialize_student_from_teacher()
        elif self._is_resuming:
            print(">>> skipping student init (resuming from checkpoint)")

    def _initialize_teacher(self):
        path = getattr(self.config.algo, 'teacher_path', '')
        if not path:
            print("no teacher model specified")
            return
        print(f"loading teacher model from: {path}")
        self.teacher_model = self._load_teacher_model(path)

    def _load_teacher_model(self, path):
        """load frozen teacher (eflow checkpoint) for distillation."""
        saved = self.config.algo.double_temb
        self.config.algo.double_temb = False
        teacher = ExpandingDiT(self.config, vocab_size=self.vocab_size)
        self.config.algo.double_temb = saved

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state_dict = checkpoint.get('state_dict', checkpoint)
        clean_sd = collections.OrderedDict()
        teacher_ins_sd = collections.OrderedDict()
        teacher_len_sd = collections.OrderedDict()
        for k, v in state_dict.items():
            k = k.replace('backbone.', '').replace('._orig_mod.', '')
            if k.startswith('teacher'):
                continue
            if k.startswith('insertion_head.'):
                teacher_ins_sd[k[len('insertion_head.'):]] = v
                continue
            if k.startswith('length_head.'):
                teacher_len_sd[k[len('length_head.'):]] = v
                continue
            clean_sd[k] = v
        teacher.load_state_dict(clean_sd, strict=False)
        teacher = teacher.to(self.device).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        self._teacher_insertion_head_sd = teacher_ins_sd
        self._teacher_length_head_sd = teacher_len_sd
        return teacher

    def _initialize_student_from_teacher(self):
        if self.teacher_model is None:
            return
        with torch.no_grad():
            student_sd = self.backbone.state_dict()
            for name, param in self.teacher_model.state_dict().items():
                if name in student_sd:
                    student_sd[name].copy_(param)
            if self.backbone.sigma_map_prime is not None:
                for name, param in self.backbone.sigma_map_prime.named_parameters():
                    if 'mlp.2' in name:
                        param.zero_()
            ins_sd = getattr(self, '_teacher_insertion_head_sd', None)
            if ins_sd and self.insertion_head is not None:
                head_sd = self.insertion_head.state_dict()
                copied, missing = 0, []
                for name, param in ins_sd.items():
                    if name in head_sd and head_sd[name].shape == param.shape:
                        head_sd[name].copy_(param)
                        copied += 1
                    else:
                        missing.append(name)
                print(f">>> copied {copied} insertion-head tensors from "
                      f"teacher" + (f" (skipped {len(missing)})"
                                     if missing else ""))
            len_sd = getattr(self, '_teacher_length_head_sd', None)
            if len_sd and self.length_head is not None:
                self.length_head.load_state_dict(len_sd)
                print(f">>> copied {len(len_sd)} length-head tensors from teacher")

    def teacher_forward(self, x_t, tau, noise_levels):
        """frozen teacher forward (single time conditioning).

        the frozen flm teacher was trained in the warped tau convention; when
        the student runs with time_reparam off (its labels are physical t),
        convert back to the teacher's tau so its conditioning stays faithful.
        """
        # flm teachers use the warped tau; a eflow teacher trained without
        # time_reparam takes physical t like the student (teacher_time_reparam=false)
        if not self.use_time_reparam and bool(getattr(
                self.config.algo, 'teacher_time_reparam', True)):
            tau = flm_utils.gamma_to_alpha(tau, self.lut_g2a)
        sigma = self._process_sigma(
            tau.unsqueeze(-1) if tau.ndim == 1 else tau)
        with torch.no_grad():
            with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.float32):
                model_output = self.teacher_model(x_t, sigma, noise_levels)
        return self._process_model_output(model_output)

    # -- batch splitting --

    def _get_split_indices(self, n, accum_step, ratios):
        """split batch into diagonal / off-diagonal / boundary groups."""
        assert sum(ratios) <= 1.0 + 1e-6

        batch_dim = n
        if accum_step is not None:
            n_total = self.config.loader.global_batch_size
            total_chunks = (self.trainer.num_nodes * self.trainer.num_devices
                          * self.trainer.accumulate_grad_batches)
            chunk_idx = (self.trainer.node_rank
                        * self.trainer.num_devices
                        * self.trainer.accumulate_grad_batches
                        + self.trainer.local_rank
                        * self.trainer.accumulate_grad_batches
                        + accum_step)
        else:
            n_total = n
            total_chunks = 1
            chunk_idx = 0

        num_categories = len(ratios) + 1
        global_counts = [0] * num_categories
        net_ratio, prev_num = 0, 0
        for i, ratio in enumerate(ratios):
            net_ratio += ratio
            num_a = int(n_total * net_ratio)
            global_counts[i] = num_a - prev_num
            prev_num = num_a
        global_counts[-1] = n_total - prev_num

        local_counts = []
        for cnt in global_counts:
            base, rem = divmod(cnt, total_chunks)
            local_counts.append(base + (1 if chunk_idx < rem else 0))

        local_size = sum(local_counts)
        local_assignments = torch.empty(
            local_size, device=self.device, dtype=torch.long)
        offset = 0
        for i, cnt in enumerate(local_counts):
            local_assignments[offset:offset + cnt] = i
            offset += cnt

        seed = self.global_step * total_chunks + chunk_idx
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        perm = torch.randperm(local_size, device=self.device, generator=g)
        local_assignments = local_assignments[perm][:batch_dim]

        return [(local_assignments == i).nonzero(as_tuple=True)[0]
                for i in range(num_categories)]

    # -- loss --

    def _posterior_refresh_rate(self):
        refresh = self.config.sampling.get('posterior_refresh', None)
        if refresh is None:
            if not self.config.sampling.get('stochastic_endpoint_transport', False):
                return None
            return 1.0
        refresh = float(refresh)
        if not 0 < refresh <= 1:
            raise ValueError("Posterior refresh must be in (0, 1].")
        if refresh < 1 and self.config.algo.get('max_growth_intervals', 0) != 1:
            raise ValueError("Partial posterior refresh requires one growth interval.")
        return refresh

    def _posterior_refresh_target(self, target, refresh):
        """Match the prediction horizon to the noise retained in the next state."""
        if refresh == 1:
            return torch.ones_like(target)
        sigma = (1.0 - self.mixing_interp.beta(target)) * (1.0 - refresh ** 2) ** 0.5
        adjusted = self._local_from_sigma(sigma)
        return torch.where(target >= 1., target, torch.maximum(target, adjusted))

    def _posterior_refresh_conditioning_time(self, target, refresh):
        if self.config.algo.get("condition_reset_on_destination", False):
            if refresh != 1:
                raise ValueError("Destination conditioning requires full Gaussian reset.")
            return target
        return self._posterior_refresh_target(target, refresh)

    def _sampling_time_grid(self, num_steps):
        """Share the growth and denoising intervals between training and sampling."""
        schedule = self.augmentation.insertion_schedule
        growth_fraction = self.config.sampling.get('efm_growth_grid_fraction')
        if self.config.algo.get('fmlm_content_clock', False):
            if growth_fraction is not None:
                raise ValueError("An adaptive EFM growth grid is incompatible with the FMLM content clock.")
            source = torch.linspace(0., 1., num_steps + 1, device=self.device)
            signal = flm_utils.alpha_to_gamma(source, self.lut_a2g)
            grid = self._local_from_sigma(1. - signal)
            grid[0], grid[-1] = 0., 1.
            if grid[1] < schedule.insert_end or not (grid.diff() > 0).all():
                raise ValueError("Use a growth cutoff below the first FMLM content knot.")
            return grid
        if growth_fraction is None:
            growth_cap = int(self.config.algo.get("max_growth_intervals", 0))
            if growth_cap < 0:
                raise ValueError("The growth-interval cap must be nonnegative.")
            growth_steps = min(growth_cap, num_steps - 1) if growth_cap else num_steps - 1
        else:
            if not 0.0 < growth_fraction < 1.0:
                raise ValueError("The EFM growth grid fraction must lie between zero and one.")
            growth_steps = min(num_steps - 1, max(1, round(num_steps * growth_fraction)))
        cdf = torch.linspace(0.0, 1.0, growth_steps + 1, device=self.device)
        fitted_grid = growth_steps == 2 and self.config.algo.get("insertion_schedule") == "early_beta"
        if growth_steps == 2 and not fitted_grid:
            first_mass = float(self.config.algo.get("first_of_two_growth_mass", 0.5))
            if not 0 < first_mass < 1:
                raise ValueError("The first of two growth intervals must have a mass in (0, 1).")
            cdf[1] = first_mass
        if fitted_grid:
            # Keep the time grid fixed so the fitted CDF determines the split.
            insertion = torch.linspace(0., schedule.insert_end, 3, device=self.device)
        else:
            insertion = schedule.inv(cdf)
        tail_steps = num_steps - growth_steps
        insert_end = float(getattr(schedule, "insert_end", 1.0))
        tail_endpoints = torch.linspace(insert_end, 1.0, tail_steps + 1, device=self.device)
        return torch.cat((insertion, tail_endpoints[1:]))

    def _sampling_tau_grid(self, num_steps):
        # Use the same insertion-CDF and denoising knots as the native sampler.
        # The no-tail and one-interval cases use uniform tau instead.
        schedule = self.augmentation.insertion_schedule
        insert_end = float(getattr(schedule, 'insert_end', 1.0))
        if insert_end < 1.0 and num_steps > 1:
            return self._t_to_tau(self._sampling_time_grid(num_steps))
        return torch.linspace(0.0, 1.0, num_steps + 1, device=self.device)

    def loss(self, x0, current_accumulation_step=None, train_mode=False):
        """EFM loss with diagonal and off-diagonal consistency."""
        B, L = x0.shape

        tau_diag = self._sample_t_interval(
            B, current_accumulation_step,
            t_min=self.t_min, t_max=self.t_max)

        offdiag_sampling = getattr(
            self.config.algo, 'offdiagonal_sampling', 'uniform_diff')
        if offdiag_sampling == "uniform_st":
            tau_s_offdiag, tau_t_offdiag = self._sample_multi_t_interval(
                B, current_accumulation_step, 2)
        elif offdiag_sampling == "grid":
            # (s,t) pairs matched to the euler sampling grids: draw a step
            # count S per sample, build the sampler's tau grid for S, and
            # train on a random adjacent interval — the integrated head then
            # sees exactly the intervals it is asked for at sampling instead
            # of uniform pairs (whose near-empty states pair overwhelmingly
            # with large-count targets and teach it to front-load)
            step_list = [int(s) for s in getattr(
                self.config.algo, 'grid_interval_steps', [1, 2, 4, 8])]
            choice = torch.randint(
                len(step_list), (B,), device=self.device)
            tau_s_offdiag = torch.empty(B, device=self.device)
            tau_t_offdiag = torch.empty(B, device=self.device)
            for gi, S in enumerate(step_list):
                m = choice == gi
                n = int(m.sum())
                if n == 0:
                    continue
                grid = self._sampling_tau_grid(S)
                k = torch.randint(
                    grid.numel() - 1, (n,), device=self.device)
                tau_s_offdiag[m] = grid[k]
                tau_t_offdiag[m] = grid[k + 1]
        else:  # uniform_diff
            tau_d_offdiag = self._sample_t_interval(
                B, current_accumulation_step)
            tau_s_offdiag = self._sample_t_interval(
                B, current_accumulation_step)
            tau_s_offdiag = tau_s_offdiag * (1 - tau_d_offdiag)
            tau_t_offdiag = tau_s_offdiag + tau_d_offdiag

        boundary_prob = getattr(self.config.algo, 'boundary_prob', 32)
        diag_frac = self.config.algo.diagonal_fraction

        idx_diag, idx_offdiag_bndry, idx_offdiag = self._get_split_indices(
            B, current_accumulation_step,
            ratios=(diag_frac,
                    (1.0 - diag_frac) * (1.0 / boundary_prob)))

        # assign (tau_s, tau_t) per sample
        tau_s = torch.zeros(B, device=self.device)
        tau_t = torch.zeros(B, device=self.device)
        tau_s[idx_diag] = tau_diag[idx_diag]
        tau_s[idx_offdiag_bndry] = 0.0
        tau_s[idx_offdiag] = tau_s_offdiag[idx_offdiag]
        tau_t[idx_diag] = tau_diag[idx_diag]
        tau_t[idx_offdiag_bndry] = 1.0
        tau_t[idx_offdiag] = tau_t_offdiag[idx_offdiag]
        tau_s = tau_s.clamp(0.0, 1.0)
        tau_t = tau_t.clamp(0.0, 1.0)

        idx_offdiag = torch.cat([idx_offdiag, idx_offdiag_bndry])
        has_diag = idx_diag.numel() > 0
        has_offdiag = idx_offdiag.numel() > 0

        # midpoint for psd
        set_midpoint = getattr(self.config.algo, 'set_midpoint', 'midpoint')
        if set_midpoint == 'midpoint':
            tau_u = 0.5 * (tau_s + tau_t)
        else:
            tau_u = tau_s + torch.rand_like(tau_s) * (tau_t - tau_s)

        # convert to continuous time
        s = self._tau_to_t(tau_s)
        u = self._tau_to_t(tau_u)
        t = self._tau_to_t(tau_t)

        # corrupt at time s. with integrated-count supervision, pass
        # t_target=t so the augmentation yields per-gap activation counts
        # over (s, t] for off-diagonal samples; diagonal samples get an
        # all-zero target and fall back to rate-mode. 'distribution' and
        # 'conditioned_count' consume the same integrated counts
        t_target_for_aug = (
            t if (self.learned_insertion
                  and self.insertion_head_mode in (
                      'integrated', 'distribution', 'conditioned_count'))
            else None)
        aug_state = self.corrupt_augmented(x0, s, t_target=t_target_for_aug)
        x_s = aug_state.x_t
        noise_levels_s = aug_state.noise_levels
        target_data = aug_state.target
        insertion_times = aug_state.insertion_times

        # Clean-context conditioning: pin a bernoulli subset of
        # active positions to sigma=0 one-hot context (in every forward
        # input) and drop them from the loss. off-diagonal intermediate
        # states are re-pinned below. no-op when clean_context_fraction <= 0.
        clean_mask = self._sample_clean_context(
            aug_state.active_mask, aug_state.anchor_mask)
        x_s, noise_levels_s = self._apply_clean_context(
            x_s, noise_levels_s, target_data, clean_mask)
        loss_mask = (aug_state.active_mask if clean_mask is None
                     else (aug_state.active_mask & ~clean_mask))

        # Use log probabilities for temperature scaling to avoid inflating the vocabulary tail.
        teacher_temp = float(getattr(
            self.config.algo, 'teacher_temperature', 1.0))
        if self.teacher_model is not None and has_diag:
            teacher_logp = self.teacher_forward(
                x_s[idx_diag], tau_s[idx_diag],
                noise_levels_s[idx_diag])
            if teacher_temp != 1.0:
                on_diagonal_target = F.softmax(
                    teacher_logp / teacher_temp, dim=-1)
            else:
                on_diagonal_target = teacher_logp.exp()
        else:
            on_diagonal_target = target_data[idx_diag]
        on_diagonal_target = stopgrad(on_diagonal_target)

        # optional: zero anchor-token ([cls]) mass at non-anchor positions in
        # the distill targets and renormalize. the data marginal there is ~0,
        # so any such mass is teacher/bootstrap noise that teaches the
        # student the [cls] filler mode. off unless
        # algo.mask_anchor_tokens_in_target is set.
        _mat_ids = (getattr(self.augmentation, 'anchor_token_ids', []) or []
                    if getattr(self.config.algo,
                               'mask_anchor_tokens_in_target', False) else [])

        def _mask_anchor_target(target, idx):
            if not _mat_ids:
                return target
            am = aug_state.anchor_mask
            tail = (~am[idx] if am is not None else
                    torch.ones(target.shape[:2], dtype=torch.bool,
                               device=target.device))
            target = target.clone()
            for tid in _mat_ids:
                target[..., tid] = target[..., tid].masked_fill(tail, 0.0)
            return target / target.sum(-1, keepdim=True).clamp_min(1e-8)

        on_diagonal_target = _mask_anchor_target(on_diagonal_target, idx_diag)

        # adaptive kl loss weighting (eqs 44-46): rescale each forward-ce term
        # by the detached simplex-mismatch weight w = (||q-p||^2 + c)^-r. off by
        # default -- no-op unless algo.adaptive_kl_weighting is set
        adaptive_kl = getattr(self.config.algo, 'adaptive_kl_weighting', False)
        akl_c = float(getattr(self.config.algo, 'adaptive_kl_c', 1e-6))
        akl_r = float(getattr(self.config.algo, 'adaptive_kl_r', 0.5))

        def _apply_akl(ce, log_q, target):
            if not adaptive_kl:
                return ce
            return adaptive_kl_weight(log_q.exp(), target, akl_c, akl_r) * ce

        # psd distillation
        if self.config.algo.distillation_method == "PSD":
            # student prediction D_{s,t}. hidden needed for the insertion head
            # OR the content prior.
            if self.learned_insertion or self.insert_content_head is not None:
                log_D_st, hidden_st, tc_st = self.forward(
                    x_s, tau_s, noise_levels_s, tau_t, return_hidden=True)
                if self.learned_insertion:
                    insertion_loss = self._compute_insertion_loss(
                        hidden_st, tc_st,
                        aug_state.gap_counts, aug_state.lengths, s,
                        t_target=t,
                        integrated_gap_counts=aug_state.integrated_gap_counts)
                else:
                    insertion_loss = torch.tensor(0.0, device=self.device)
                if self.length_head is not None:
                    # Supervise the length head with the uncorrupted sequence length.
                    length_loss = self._length_loss(
                        hidden_st, tc_st, aug_state.active_mask, x0)
                    insertion_loss = insertion_loss \
                        + self.length_loss_weight * length_loss
                    if train_mode:
                        self.log('train/length_loss', length_loss,
                                 sync_dist=True)
                if self.insert_content_head is not None:
                    insertion_loss = insertion_loss \
                        + self.insert_prior_loss_weight \
                        * self._content_prior_loss(hidden_st, tc_st, aug_state)
            else:
                log_D_st = self.forward(x_s, tau_s, noise_levels_s, tau_t)
                insertion_loss = torch.tensor(0.0, device=self.device)

            _fwd = (self.forward_with_ema
                    if getattr(self.config.algo,
                              'use_ema_for_psd_target', False)
                    else self.forward)

            if has_offdiag:
                with torch.no_grad():
                    x_s_od = x_s[idx_offdiag]
                    s_od = s[idx_offdiag].view(-1, 1, 1)
                    u_od = u[idx_offdiag].view(-1, 1, 1)
                    t_od = t[idx_offdiag].view(-1, 1, 1)
                    tau_s_od = tau_s[idx_offdiag]
                    tau_u_od = tau_u[idx_offdiag]
                    tau_t_od = tau_t[idx_offdiag]
                    nl_s_od = noise_levels_s[idx_offdiag]
                    ins_od = insertion_times[idx_offdiag]

                    # first half: D_{s,u}
                    D_su = _fwd(x_s_od, tau_s_od, nl_s_od, tau_u_od).exp()
                    # flow map composition: X_{s,u} = Gamma*x_s + Delta*D_su
                    if self.mixing_interp is None:
                        X_su = (((1 - u_od) / (1 - s_od + 1e-8)) * x_s_od
                                + ((u_od - s_od) / (1 - s_od + 1e-8)) * D_su)
                    else:
                        ls = self._local_bl1(s[idx_offdiag], ins_od)
                        lu = self._local_bl1(u[idx_offdiag], ins_od)
                        G = self.mixing_interp.Gamma(ls, lu).to(x_s_od.dtype)
                        De = self.mixing_interp.Delta(ls, lu).to(x_s_od.dtype)
                        X_su = G * x_s_od + De * D_su
                    # noise levels at time u
                    nl_u_od = compute_noise_levels_at_time(
                        u[idx_offdiag], ins_od, mixing_interp=self.mixing_interp)
                    # keep clean-context positions clean through the
                    # composition (they're masked from the loss but feed
                    # context to the other positions via attention)
                    if clean_mask is not None:
                        clean_od = clean_mask[idx_offdiag]
                        X_su = torch.where(
                            clean_od.unsqueeze(-1), x_s_od, X_su)
                        nl_u_od = torch.where(
                            clean_od, torch.zeros_like(nl_u_od), nl_u_od)
                    # second half: D_{u,t}
                    D_ut = _fwd(X_su, tau_u_od, nl_u_od, tau_t_od).exp()

                    # compose: target = lambda*D_{s,u} + (1-lambda)*D_{u,t}
                    if self.mixing_interp is None:
                        lambda_sut = ((1 - t_od) * (u_od - s_od)
                                      / ((1 - u_od) * (t_od - s_od) + 1e-8))
                    else:
                        lt = self._local_bl1(t[idx_offdiag], ins_od)
                        lambda_sut = self.mixing_interp.omega_psd(
                            ls, lu, lt).to(D_su.dtype)
                    offdiag_target = stopgrad(
                        lambda_sut * D_su + (1 - lambda_sut) * D_ut)

                offdiag_target = _mask_anchor_target(
                    offdiag_target, idx_offdiag)
                offdiag_loss = -(offdiag_target
                                * log_D_st[idx_offdiag]).sum(dim=-1)
                offdiag_loss = _apply_akl(
                    offdiag_loss, log_D_st[idx_offdiag], offdiag_target)
            else:
                offdiag_loss = x_s.new_empty((0, L))

            if has_diag:
                diag_loss = -(on_diagonal_target
                             * log_D_st[idx_diag]).sum(dim=-1)
                diag_loss = _apply_akl(
                    diag_loss, log_D_st[idx_diag], on_diagonal_target)
            else:
                diag_loss = x_s.new_empty((0, L))

            if getattr(self.config.algo,
                      'rescale_offdiag_loss_psd', False) and has_offdiag:
                if self.mixing_interp is None:
                    rescale_w = ((t_od - s_od)
                                 / (1 - s_od + 1e-8)).view(-1, 1).pow(2)
                else:
                    rescale_w = self.mixing_interp.Delta(
                        ls, lt).to(offdiag_loss.dtype).squeeze(-1).pow(2)
                offdiag_loss = offdiag_loss * rescale_w

        elif self.config.algo.distillation_method == "LSD":
            # The correction scales a global-time derivative and requires a linear interpolant.
            assert self.mixing_interp is None, (
                "distillation_method='LSD' does not support "
                "mixing_schedule != 'linear'.")
            # lsd: local self-distillation via jvp
            use_jvp_attn = True
            insertion_loss = torch.tensor(0.0, device=self.device)

            if has_diag:
                if self.learned_insertion:
                    log_D_st_diag, hidden_d, tc_d = self.forward(
                        x_s[idx_diag], tau_s[idx_diag],
                        noise_levels_s[idx_diag], tau_t[idx_diag],
                        use_jvp_attn=False, return_hidden=True)
                    # lsd computes the insertion loss only on diagonal
                    # samples, where t == s and the integrated target
                    # collapses to zero (rate-mode fallback), so passing
                    # the integrated tensor here is safe
                    int_gc = aug_state.integrated_gap_counts
                    insertion_loss = self._compute_insertion_loss(
                        hidden_d, tc_d,
                        aug_state.gap_counts[idx_diag],
                        aug_state.lengths[idx_diag],
                        s[idx_diag],
                        t_target=t[idx_diag],
                        integrated_gap_counts=(
                            int_gc[idx_diag] if int_gc is not None
                            else None))
                else:
                    log_D_st_diag = self.forward(
                        x_s[idx_diag], tau_s[idx_diag],
                        noise_levels_s[idx_diag], tau_t[idx_diag],
                        use_jvp_attn=False)
                diag_loss = -(on_diagonal_target * log_D_st_diag).sum(-1)
                diag_loss = _apply_akl(
                    diag_loss, log_D_st_diag, on_diagonal_target)
            else:
                diag_loss = x_s.new_empty((0, L))

            if has_offdiag:
                x_s_od = x_s[idx_offdiag]
                s_od = s[idx_offdiag].view(-1, 1, 1)
                t_od = t[idx_offdiag].view(-1, 1, 1)
                tau_s_od = tau_s[idx_offdiag]
                tau_t_od = tau_t[idx_offdiag]
                nl_s_od = noise_levels_s[idx_offdiag]
                ins_od = insertion_times[idx_offdiag]

                with torch.enable_grad():
                    def forward_t(tau_t_val):
                        return self.forward(
                            x_s_od, tau_s_od, nl_s_od, tau_t_val,
                            use_jvp_attn=use_jvp_attn)
                    tangent_t = torch.ones_like(tau_t_od)
                    log_D_st_od, grad_tau_t = torch.func.jvp(
                        forward_t, (tau_t_od,), (tangent_t,))
                    grad_tau_t = stopgrad(grad_tau_t)

                d_tau_by_d_t = self._d_tau_by_d_t(t_od)
                grad_t = grad_tau_t * d_tau_by_d_t

                with torch.no_grad():
                    D_st = log_D_st_od.exp()
                    partial_t_D_st = D_st * grad_t
                    X_st = (((1 - t_od) / (1 - s_od + 1e-8)) * x_s_od
                            + ((t_od - s_od) / (1 - s_od + 1e-8)) * D_st)

                    nl_t_od = compute_noise_levels_at_time(
                        t[idx_offdiag], ins_od)
                    if clean_mask is not None:
                        clean_od = clean_mask[idx_offdiag]
                        X_st = torch.where(
                            clean_od.unsqueeze(-1), x_s_od, X_st)
                        nl_t_od = torch.where(
                            clean_od, torch.zeros_like(nl_t_od), nl_t_od)

                    if (self.teacher_model is not None
                            and getattr(self.config.algo,
                                       'use_teacher_for_D_t_lsd', False)):
                        D_t = self.teacher_forward(
                            X_st, tau_t_od, nl_t_od).exp()
                    else:
                        D_t = self.forward(
                            X_st, tau_t_od, nl_t_od, tau_t_od,
                            use_jvp_attn=False).exp()

                    offdiag_target = stopgrad(
                        D_t - (t_od - s_od)
                        * ((1 - t_od) / (1 - s_od + 1e-8))
                        * partial_t_D_st)

                    try:
                        from entmax import entmax_bisect
                        temp = torch.tensor(
                            getattr(self.config.algo, 'entmax_temp_lsd', 2.0),
                            dtype=torch.float32).to(self.device)
                        offdiag_target = entmax_bisect(
                            offdiag_target, temp, dim=-1)
                    except ImportError:
                        offdiag_target = F.softmax(offdiag_target, dim=-1)

                offdiag_loss = -(offdiag_target * log_D_st_od).sum(-1)
                offdiag_loss = _apply_akl(
                    offdiag_loss, log_D_st_od, offdiag_target)
            else:
                offdiag_loss = x_s.new_empty((0, L))

        elif self.config.algo.distillation_method == "ESD":
            # non-linear mixing not yet derived for the esd eq-43 target
            assert self.mixing_interp is None, (
                "distillation_method='ESD' does not support "
                "mixing_schedule != 'linear'.")
            # Log probabilities can replace logits because the softmax and centered derivative cancel row-wise shifts.
            use_jvp_attn = True
            insertion_loss = torch.tensor(0.0, device=self.device)

            # diagonal: target is the denoiser at s (same as lsd/psd); the
            # insertion head is supervised here on diagonal samples only.
            if has_diag:
                if self.learned_insertion:
                    log_D_st_diag, hidden_d, tc_d = self.forward(
                        x_s[idx_diag], tau_s[idx_diag],
                        noise_levels_s[idx_diag], tau_t[idx_diag],
                        use_jvp_attn=False, return_hidden=True)
                    int_gc = aug_state.integrated_gap_counts
                    insertion_loss = self._compute_insertion_loss(
                        hidden_d, tc_d,
                        aug_state.gap_counts[idx_diag],
                        aug_state.lengths[idx_diag],
                        s[idx_diag],
                        t_target=t[idx_diag],
                        integrated_gap_counts=(
                            int_gc[idx_diag] if int_gc is not None
                            else None))
                else:
                    log_D_st_diag = self.forward(
                        x_s[idx_diag], tau_s[idx_diag],
                        noise_levels_s[idx_diag], tau_t[idx_diag],
                        use_jvp_attn=False)
                diag_loss = -(on_diagonal_target * log_D_st_diag).sum(-1)
                diag_loss = _apply_akl(
                    diag_loss, log_D_st_diag, on_diagonal_target)
            else:
                diag_loss = x_s.new_empty((0, L))

            if has_offdiag:
                x_s_od = x_s[idx_offdiag]
                s_od = s[idx_offdiag].view(-1, 1, 1)
                t_od = t[idx_offdiag].view(-1, 1, 1)
                tau_s_od = tau_s[idx_offdiag]
                tau_t_od = tau_t[idx_offdiag]
                nl_s_od = noise_levels_s[idx_offdiag]

                # jvp wrt the SOURCE time tau_s -> D_s z_{s,t}. log_D_st_od
                # carries gradient (student ce term); its s-derivative is
                # detached for the self-distillation target.
                with torch.enable_grad():
                    def forward_s(tau_s_val):
                        return self.forward(
                            x_s_od, tau_s_val, nl_s_od, tau_t_od,
                            use_jvp_attn=use_jvp_attn)
                    tangent_s = torch.ones_like(tau_s_od)
                    log_D_st_od, grad_tau_s = torch.func.jvp(
                        forward_s, (tau_s_od,), (tangent_s,))
                    grad_tau_s = stopgrad(grad_tau_s)

                d_tau_by_d_s = self._d_tau_by_d_t(s_od)
                Ds_z = grad_tau_s * d_tau_by_d_s

                _fwd = (self.forward_with_ema
                        if getattr(self.config.algo,
                                  'use_ema_for_psd_target', False)
                        else self.forward)

                with torch.no_grad():
                    psi = log_D_st_od.exp()
                    # eq 41: delta = D_s z - <psi, D_s z>·1
                    delta = Ds_z - (psi * Ds_z).sum(-1, keepdim=True)
                    # diagonal logits z_{s,s} (denoiser at s on x_s)
                    z_ss = _fwd(x_s_od, tau_s_od, nl_s_od, tau_s_od,
                                use_jvp_attn=False)
                    # eq 42 numerator: (1-t)·1 - (1-s)(t-s)·delta, clamped >0
                    # for the log (the rearrangement that avoids the ill-
                    # conditioned kappa^{-1} ratio near t->1).
                    inner = ((1 - t_od)
                             - (1 - s_od) * (t_od - s_od) * delta)
                    inner = inner.clamp_min(1e-8)
                    offdiag_target = stopgrad(
                        F.softmax(z_ss - inner.log(), dim=-1))

                offdiag_loss = -(offdiag_target * log_D_st_od).sum(-1)
                offdiag_loss = _apply_akl(
                    offdiag_loss, log_D_st_od, offdiag_target)
            else:
                offdiag_loss = x_s.new_empty((0, L))

        else:
            raise ValueError(
                f"unknown distillation method: "
                f"{self.config.algo.distillation_method}")

        # combine losses
        loss = torch.zeros(B, L, device=self.device)

        # log unconditionally (outside the has_* guards): the diag/offdiag split
        # can differ across ranks, so a conditional sync_dist log would reduce
        # different metric keys per rank -> mismatched nccl collective -> hang.
        z = torch.zeros((), device=self.device)
        if has_diag:
            loss[idx_diag] = diag_loss
        if has_offdiag:
            loss[idx_offdiag] = offdiag_loss
        self.log('train/diag_loss', diag_loss.mean() if has_diag else z,
                 prog_bar=True, sync_dist=True)
        self.log('train/offdiag_loss', offdiag_loss.mean() if has_offdiag else z,
                 prog_bar=True, sync_dist=True)

        if getattr(self.config.algo, 'learnable_loss_weighting', False):
            # esd weights on both (s,t); psd/others on s only
            esd = self.config.algo.distillation_method == 'ESD'
            loss = self._apply_edm_weighting(
                loss, tau_s, tau_t if esd else None)

        if self.gradient_surgery:
            rows = torch.zeros(B, dtype=torch.bool, device=self.device)
            rows[idx_offdiag] = True
            self._gs_offdiag_rows = rows

        return loss, loss_mask, insertion_loss

    # -- sampling --

    def _refine_predict(self, x_state, noise_levels, active_mask=None):
        # boundary flow map D_{0,1}: one-step clean readout given the mixed
        # clean-context / noise state
        tau0 = torch.zeros(x_state.shape[0], device=self.device)
        tau1 = torch.ones(x_state.shape[0], device=self.device)
        return self.forward(x_state, tau0, noise_levels, tau1,
                            active_mask=active_mask)

    def _sampling_insertion_noise(self, noise):
        return noise

    def _sample_integrated_binomial(self, means, counts, source, target):
        remaining = (self.num_tokens - counts).clamp(min=0).float()
        probs = (means / remaining.clamp(min=1.0).view(-1, 1)).clamp(0.0, 1.0)
        return torch.distributions.Binomial(
            total_count=remaining.view(-1, 1), probs=probs).sample().long()

    def _sample_shared_propensity_counts(self, means, counts, source, target, propensity, power):
        schedule = self.augmentation.insertion_schedule
        source_mass = schedule.at(source.float()).clamp(0., 1.).pow(power)
        target_mass = schedule.at(target.float()).clamp(0., 1.).pow(power)
        # Each unused slot may arrive with mass p * A(t), or stay unused.
        # Condition on its survival to the start of this interval.
        interval = propensity * (target_mass - source_mass).clamp_min(0.)
        survival = (1. - propensity * source_mass).clamp_min(torch.finfo(propensity.dtype).tiny)
        prob = (interval / survival).clamp(0., 1.)
        inserted = torch.binomial((self.num_tokens - counts).float(), prob).long()
        valid = torch.arange(means.shape[-1], device=means.device) <= counts[:, None]
        weights = means.clamp_min(torch.finfo(means.dtype).tiny).masked_fill(~valid, 0.)
        return _allocate_gap_counts(weights, inserted)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5, *, _terminal_state_only=False):
        """flexmdm-style growing-sequence flow-map sampler.

        the trajectory starts fully padded (K=0) and grows to length
        K_final ≤ L via per-step gap insertions; existing latents shift to
        make room and evolve under the flow-map step D_{s,t}. positions in
        [K_final, L) are emitted as pad; pad latents stay at σ=1 + pure noise
        and are preserved between steps.
        """
        if self._refinement_enabled() and not getattr(
                self, '_in_refine_draft', False):
            return self._refine_from_draft(
                num_samples, num_steps=num_steps, eps=eps)
        if num_steps is None:
            num_steps = self.config.sampling.steps
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]
        refresh = self._posterior_refresh_rate()
        gamma = refresh if refresh is not None else getattr(self.config.sampling, 'gamma', 0.0)
        local_noise = refresh is not None or (
            self.config.sampling.get('per_position_stochastic', False) and gamma > 0
        )
        if local_noise and not self.mixing_schedule.startswith('argmax'):
            raise ValueError("Per-position stochastic transport requires complementary argmax mixing.")
        gamma_decay = self.config.sampling.get('experimental_transport_gamma_decay', 0.0)
        if refresh is not None and gamma_decay:
            raise ValueError("Matched posterior refresh requires a constant noise fraction.")
        noise_retained = torch.sqrt(torch.tensor(1.0 - gamma ** 2))

        B = num_samples
        V = self.vocab_size
        L = self.num_tokens
        device = self.device
        schedule = self.augmentation.insertion_schedule

        pos_arange = torch.arange(L, device=device).unsqueeze(0)
        batch_idx = (torch.arange(B, device=device)
                     .unsqueeze(1).expand(B, L))
        # A split grid assigns intervals to growth before the cutoff and pure
        # denoising after it. The growth cap or optional fraction controls this
        # allocation. A one-interval run combines growth and denoising.
        insert_end = float(getattr(schedule, 'insert_end', 1.0))
        legacy_grid = bool(getattr(
            self.config.sampling, 'legacy_uniform_grid', False))
        insert_substeps = int(getattr(
            self.config.sampling, 'insert_substeps', 0) or 0)
        # Apply insertion substeps to one-step sampling unless explicitly forced.
        force_sub = bool(getattr(
            self.config.sampling, 'force_insert_substeps', False))
        custom_grid = self.config.sampling.get('experimental_transport_grid', None)
        if self.config.sampling.get('efm_growth_grid_fraction') is not None and (
            legacy_grid or custom_grid is not None or insert_end >= 1.
            or (insert_substeps > 0 and (num_steps == 1 or force_sub))
            or (refresh is not None and refresh < 1.)
        ):
            raise ValueError("An adaptive EFM growth grid requires the native split grid and a denoising tail.")
        t_grid = None
        if custom_grid is not None:
            tau_vals = torch.as_tensor(list(custom_grid), dtype=torch.float32, device=device)
            if (tau_vals.shape != (num_steps + 1,) or tau_vals[0] != 0
                    or tau_vals[-1] != 1 or not torch.all(tau_vals.diff() > 0)):
                raise ValueError("The experimental transport grid must increase from 0 to 1.")
        elif (not legacy_grid) and insert_substeps > 0 \
                and (num_steps == 1 or force_sub):
            # Space growth substeps by CDF mass. Add a denoising tail when the cutoff is below 1.
            ie = float(getattr(schedule, 'insert_end', 1.0))
            ins_cdf = torch.linspace(0.0, 1.0, insert_substeps + 1, device=device)
            t_ins = schedule.inv(ins_cdf)  # equal-cdf nodes over [0, insert_end]
            if ie < 1.0:
                t_den = torch.linspace(ie, 1.0, num_steps + 1, device=device)
                t_grid = torch.cat([t_ins[:-1], t_den])  # thin inserts, jump tail
            else:
                t_grid = t_ins  # insertion spans [0,1]; the nodes are the steps
            tau_vals = self._t_to_tau(t_grid)
        elif (not legacy_grid) and insert_end < 1.0 and num_steps > 1:
            t_grid = self._sampling_time_grid(num_steps)
            tau_vals = self._t_to_tau(t_grid)
        else:
            tau_vals = torch.linspace(0.0, 1.0, num_steps + 1, device=device)

        # actual step count from the grid (may exceed num_steps when insertion
        # substeps are prepended); the loop and final-readout key off this.
        n_steps = tau_vals.numel() - 1

        # pad latents: pure gaussian noise, σ=1, ins_time=2.0 (sentinel)
        z = self._sampling_insertion_noise(
            torch.randn((B, L, V), device=device, dtype=self.dtype))
        ins_times = torch.full((B, L), 2.0, device=device)

        # special-token anchoring (mirrors eflow): seed anchors at 0..A-1
        # with τ=0 (always-active); 'clean' also pins them to one-hot
        anchor_mode = getattr(self.augmentation, 'anchor_mode', 'none')
        anchor_token_ids = getattr(
            self.augmentation, 'anchor_token_ids', []) or []
        use_anchoring = (anchor_mode != 'none'
                         and len(anchor_token_ids) > 0)
        anchor_mask: Optional[torch.Tensor] = None
        anchor_grid: Optional[torch.Tensor] = None
        if use_anchoring:
            A = len(anchor_token_ids)
            ins_times[:, :A] = 0.0
            anchor_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
            anchor_mask[:, :A] = True
            if anchor_mode == 'clean':
                anchor_grid = torch.full(
                    (B, L), -1, dtype=torch.long, device=device)
                for i_a, tok_id in enumerate(anchor_token_ids):
                    z[:, i_a, :] = 0.0
                    z[:, i_a, int(tok_id)] = 1.0
                    anchor_grid[:, i_a] = int(tok_id)

        # during warmup the learned head is untrained and predicts ~0 gap
        # rates -> empty (all-pad) samples; fall back to the schedule-driven
        # deterministic insertion plan until global_step reaches the warmup.
        warmup = int(getattr(
            self.config.algo, 'insertion_head_warmup_steps', 0))
        head_ready = warmup <= 0 or self.global_step >= warmup
        use_insertion_head = (self.learned_insertion
                              and self.insertion_head is not None
                              and head_ready)

        # fixed-length sanity mode: all L positions active from t=0, no
        # insertion. drives the expanding flow forward fmlm-style so the same weights
        # can be compared apples-to-apples against the growing sampler
        fixed_length = bool(getattr(
            self.config.sampling, 'fixed_length', False))
        if fixed_length:
            ins_times = torch.zeros_like(ins_times)
            use_insertion_head = False
            ins_plan = torch.zeros(B, L, device=device)
        elif not use_insertion_head:
            eps_t = 1e-6
            u = torch.rand(B, L, device=device)
            ins_plan = schedule.inv(u)
            ins_plan = eps_t + (1 - 2 * eps_t) * ins_plan
            ins_plan, _ = ins_plan.sort(dim=1)

        # insertion diagnostics: active count after each step (post-insertion)
        init_active = (ins_times < 2.0).long().sum(1)
        step_active_counts = []

        t_denoise_min = float(getattr(
            self.config.sampling, 't_denoise_min', 0.0))
        # cached previous-step context hiddens for the learned insertion prior
        # (no-op when learned_insert_prior is off; stays None otherwise)
        prev_hidden = None
        prev_t_cond = None
        # same length flags as the teacher sampler (see EFlow.generate_samples)
        direct_counts = (
            self.insertion_head_mode == 'integrated'
            and (self.length_head is None or self.config.algo.get('scale_integrated_gap_means', False))
        )
        length_draw = self.config.sampling.get('length_draw', 'mean')
        initial_length = length_draw == 'initial'
        propensity_shape = self.config.sampling.get('shared_insertion_propensity')
        propensity = None
        if propensity_shape is not None:
            if (not direct_counts or not use_insertion_head or use_anchoring or initial_length
                    or self.insertion_interval_law != 'binomial'
                    or self.config.algo.get('shared_gap_rate_spread', 0.)):
                raise ValueError('Shared insertion propensity requires direct binomial growth without anchors or another count law.')
            shape = torch.as_tensor(list(propensity_shape), device=device, dtype=torch.float32)
            if shape.shape != (2,) or not torch.isfinite(shape).all() or (shape <= 0).any():
                raise ValueError('Shared insertion propensity requires two positive finite beta shapes.')
            propensity_power = float(self.config.sampling.get('shared_insertion_time_power', 1.))
            if not 0 < propensity_power < float('inf'):
                raise ValueError('The insertion CDF power must be positive and finite.')
            propensity = torch.distributions.Beta(shape[0], shape[1]).sample((B,))
        length_budget = None
        if initial_length:
            if not (self.insertion_head_mode == 'integrated' and self.length_head is not None
                    and use_insertion_head and not use_anchoring):
                raise ValueError('An initial learned length requires active integrated growth, a length head, and no anchors.')
            weights = self.length_head.initial_logits().squeeze(0).float().softmax(-1)
            length_budget = torch.multinomial(weights, B, replacement=True) + 1
            growth_times = t_grid if t_grid is not None else self._tau_to_t(tau_vals)
            growth_cdf = schedule.at(growth_times.float())
            growth_cdf[0], growth_cdf[-1] = 0., 1.
            growth_cdf = torch.where(growth_times >= insert_end, 1., growth_cdf)
            # At the first saturated endpoint every remaining token is inserted.
            survival = 1. - growth_cdf[:-1]
            growth_prob = (growth_cdf.diff() / survival.clamp_min(torch.finfo(survival.dtype).tiny)
                           ).clamp(0., 1.)
        gap_multipliers = (
            self._gap_rate_multipliers(z) if direct_counts and length_budget is None else None
        )
        gap_rate = None
        if gap_multipliers is not None:
            draw = torch.randint(gap_multipliers.numel(), (B,), device=device)
            gap_rate = gap_multipliers[draw, None]
        joint_insert = bool(getattr(self.config.sampling, 'joint_insert', False))
        u_len = (torch.rand(B, device=device)
                 if length_draw == 'quantile' and not direct_counts else None)
        skip_tail_insertion = (
            self.config.sampling.get('skip_tail_insertion_forward', False)
            and use_insertion_head
            and (direct_counts or initial_length or (self.length_head is not None and joint_insert))
            and self.insert_content_head is None
        )
        if skip_tail_insertion:
            # For a native insertion grid, use its original times to identify
            # the saturated tail. The tau round trip can move the cutoff below
            # itself, and comparing .tolist() values promotes them to doubles.
            insertion_times = t_grid[:-1] if t_grid is not None else self._tau_to_t(tau_vals[:-1])
            tail_steps = (insertion_times >= insert_end).tolist()
        else:
            tail_steps = [False] * n_steps
        compact_tail = (
            self.config.sampling.get('compact_active_transport_state', False)
            and self.config.sampling.get('expose_content_active_mask', False)
            and skip_tail_insertion and all(tail_steps[1:]) and not use_anchoring
            and not self.config.sampling.get('use_gumbel_argmax', False)
        )

        def transport_noise(state):
            if state.shape[1] == L:
                return torch.randn_like(state)
            # Use the original random stream so compaction can be checked
            # sample for sample against uncompacted transport.
            full = torch.randn((B, L, V), device=device, dtype=state.dtype)
            return full[:, :state.shape[1]]

        fast_empty_growth = (
            self.config.sampling.get('skip_empty_growth_backbone', False)
            and use_insertion_head and self.length_head is not None
            and joint_insert and self.insert_content_head is None
            and self.insertion_head_mode == 'distribution' and not use_anchoring
            and not self.training
        )
        align_growth_conditioning = self.config.sampling.get('align_growth_conditioning', False)
        step_gammas = ((gamma * (1 - self._tau_to_t(tau_vals[:-1])).pow(gamma_decay)).tolist()
                       if gamma_decay else [gamma] * n_steps)
        for i in range(n_steps):
            tau_curr = tau_vals[i].expand(B)
            tau_next = tau_vals[i + 1].expand(B)
            t_curr = self._tau_to_t(tau_curr)
            t_next = self._tau_to_t(tau_next)

            sigma_target = 1.0 - t_next
            step_gamma = step_gammas[i]
            step_retained = ((1.0 - step_gamma ** 2) ** .5 if gamma_decay else noise_retained)
            sigma_tilde = sigma_target if local_noise else sigma_target * step_retained
            t_tilde = 1.0 - sigma_tilde
            tau_tilde = self._t_to_tau(t_tilde)

            # denoise-source clip: on the FIRST step only, raise the denoise
            # source time to t_denoise_min so the denoiser never conditions on
            # the full-length ~pure-noise (sigma=1) input it rarely saw in
            # training. insertion still uses the true t_curr; only the denoise
            # forward + flow-map treat the source as t_src (clamped < t_tilde).
            t_src = t_curr
            if i == 0 and t_denoise_min > 0.0:
                t_src = torch.minimum(
                    torch.clamp(t_curr, min=t_denoise_min), t_tilde - 1e-4)
            tau_src = self._t_to_tau(t_src)

            # step 1a: trailing-gap insertion (no insertion head). use
            # t_next, not t_curr: with t_curr, target_K at step 0 is 0 so
            # num_steps=1 inserts nothing; t_next reaches target_K=L
            if not use_insertion_head:
                target_K = (ins_plan <= t_next.unsqueeze(1)).long().sum(1)
                cur_K = (ins_times < 2.0).long().sum(1)
                new_slot = (
                    (pos_arange.expand(B, L) >= cur_K.unsqueeze(1))
                    & (pos_arange.expand(B, L) < target_K.unsqueeze(1)))
                if new_slot.any():
                    fresh = self._sampling_insertion_noise(
                        torch.randn((B, L, V), device=device, dtype=self.dtype))
                    z = torch.where(new_slot.unsqueeze(-1), fresh, z)
                    # learned insertion prior: seed new trailing slots from the
                    # previous step's left context (no-op when off / first step)
                    z = self._seed_insert_prior(
                        z, new_slot, cur_K, prev_hidden, prev_t_cond)
                    ins_times = torch.where(
                        new_slot,
                        t_curr.unsqueeze(1).expand_as(ins_times),
                        ins_times)

            dt = (t_next - t_curr).float()

            # Apply insertions before denoising.
            if tail_steps[i]:
                # A saturated insertion CDF makes the joint draw identically zero.
                # Keep its RNG draw and the usual padding redraw for seeded replay.
                zeros = torch.zeros_like(t_curr, dtype=torch.float32)
                torch.binomial(zeros, zeros)
                padding_noise = self._sampling_insertion_noise(transport_noise(z))
                z = torch.where((ins_times < 2.0).unsqueeze(-1), z, padding_noise)
                del padding_noise
            elif use_insertion_head:
                active_pre = ins_times < 2.0
                nl_pre = compute_noise_levels_at_time(
                    t_curr, ins_times.clamp(max=1.0),
                    mixing_interp=self.mixing_interp if align_growth_conditioning else None)
                noise_levels_pre = torch.where(
                    active_pre, nl_pre,
                    torch.ones_like(ins_times, dtype=self.dtype))
                if anchor_mode == 'clean' and anchor_mask is not None:
                    noise_levels_pre = torch.where(
                        anchor_mask, torch.zeros_like(noise_levels_pre),
                        noise_levels_pre)
                empty_growth = fast_empty_growth and i == 0
                if empty_growth:
                    # The length head pools zero hidden states and only gap 0 exists.
                    sigma_s = self._process_sigma(tau_curr.unsqueeze(-1))
                    sigma_t = self._process_sigma(tau_tilde.unsqueeze(-1))
                    local = (self._local_from_sigma(noise_levels_pre)
                             if self.backbone.per_position_adaln else None)
                    t_cond = self.backbone.time_condition(sigma_s, noise_levels_pre, sigma_t, local)
                    hidden = z.new_zeros((B, L, self.length_head.norm.normalized_shape[0]))
                else:
                    growth_kwargs = {'active_mask': active_pre} if align_growth_conditioning else {}
                    growth_target = tau_next if align_growth_conditioning else tau_tilde
                    _, hidden, t_cond = self.forward(
                        z, tau_curr, noise_levels_pre, growth_target,
                        return_hidden=True, **growth_kwargs)

                # The length head sets the insertion budget. The gap head predicts placement.
                if self.length_head is not None and not direct_counts and not initial_length:
                    n_active_pre = active_pre.sum(1)
                    if empty_growth:
                        pi = torch.zeros((B, L + 1), device=device, dtype=torch.float32)
                        pi[:, 0] = 1.
                    else:
                        place = self.insertion_head(
                            hidden, t_cond, return_logits=True).float()
                        gv = (torch.arange(L + 1, device=device).view(1, -1)
                              <= n_active_pre.view(-1, 1))
                        pi = F.softmax(place.masked_fill(~gv, float('-inf')), dim=-1)
                    len_logits = self.length_head(hidden, t_cond, active_pre)
                    if length_draw == 'quantile':
                        cdf = F.softmax(len_logits.float(), dim=-1).cumsum(-1)
                        e_len = ((cdf < u_len.view(-1, 1)).sum(-1) + 1).float()
                    else:
                        e_len = self.length_head.expected_length(len_logits)
                    e_len = torch.maximum(
                        e_len.clamp(max=float(L)), n_active_pre.float())
                    a_curr = schedule.at(
                        t_curr.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    a_next = schedule.at(
                        t_next.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    p_ins = ((a_next - a_curr).clamp(min=0.0)
                             / (1.0 - a_curr).clamp(min=1e-6)).clamp(0.0, 1.0)
                    remaining = (e_len.round() - n_active_pre.float()
                                 ).clamp(min=0.0)
                    if joint_insert:
                        k = torch.distributions.Binomial(
                            total_count=remaining, probs=p_ins).sample().long()
                        ext = _allocate_gap_counts(pi, k)
                    else:
                        probs = (p_ins.view(-1, 1) * pi).clamp(0.0, 1.0)
                        ext = torch.distributions.Binomial(
                            total_count=remaining.view(-1, 1),
                            probs=probs).sample().long()
                    poisson_mean = None
                elif self.insertion_head_mode == 'distribution':
                    logits = self.insertion_head(
                        hidden, t_cond, return_logits=True).float()
                    n_active_pre = active_pre.sum(1)
                    gap_arange_full = torch.arange(
                        L + 1, device=device).view(1, -1)
                    valid_pre = gap_arange_full <= n_active_pre.view(-1, 1)
                    logits = logits.masked_fill(
                        ~valid_pre, float('-inf'))
                    pi = F.softmax(logits, dim=-1)
                    a_curr = schedule.at(
                        t_curr.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    a_next = schedule.at(
                        t_next.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    if self.insertion_interval_law == 'binomial':
                        # exact conditional interval law: each of the
                        # (L−n_active) not-yet-inserted tokens appears in this
                        # jump with prob p=Δa/(1−a_curr) and lands in gap g with
                        # prob π_g, so per-gap ext~binomial(L−n, p·π_g). mean is
                        # (L−n)·Δa/(1−a)·π_g and self-caps as n_active→L.
                        p_ins = ((a_next - a_curr).clamp(min=0.0)
                                 / (1.0 - a_curr).clamp(min=1e-6)).clamp(0.0, 1.0)
                        remaining = (L - n_active_pre).clamp(min=0).float()
                        probs = (p_ins.view(-1, 1) * pi).clamp(0.0, 1.0)
                        ext = torch.distributions.Binomial(
                            total_count=remaining.view(-1, 1),
                            probs=probs).sample().long()
                        poisson_mean = None
                    else:
                        m_step = (a_next - a_curr).clamp(min=0.0) * float(L)
                        poisson_mean = m_step.view(-1, 1) * pi
                elif self.insertion_head_mode == 'conditioned_count':
                    a_curr = schedule.at(
                        t_curr.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    a_next = schedule.at(
                        t_next.float().clamp(min=1e-6, max=1.0 - 1e-6))
                    m_step = (a_next - a_curr).clamp(min=0.0) * float(L)
                    expected_gaps = self.insertion_head(
                        hidden, t_cond, m_value=m_step).float()
                    if self.insertion_interval_law == 'binomial':
                        # μ_g is the conditional per-gap mean; realize it as a
                        # binomial over the remaining budget so counts self-cap.
                        remaining = (L - active_pre.sum(1)).clamp(min=0).float()
                        probs = (expected_gaps
                                 / remaining.clamp(min=1.0).view(-1, 1)
                                 ).clamp(0.0, 1.0)
                        ext = torch.distributions.Binomial(
                            total_count=remaining.view(-1, 1),
                            probs=probs).sample().long()
                        poisson_mean = None
                    else:
                        poisson_mean = expected_gaps
                elif self.insertion_head_mode == 'integrated':
                    # head predicts the integrated count μ_g over the jump,
                    # consumed as the poisson mean (or realized as a binomial
                    # over the remaining budget under the binomial interval law)
                    counts = active_pre.sum(1)
                    if length_budget is not None:
                        # Predict relative gap weights and use the schedule for
                        # the number of tokens arriving in this interval.
                        remaining = (length_budget - counts).float()
                        inserted = torch.binomial(remaining, growth_prob[i].expand_as(remaining)).long()
                        valid = torch.arange(L + 1, device=device) <= counts[:, None]
                        # A scaled interval mean can be zero at a rounded grid
                        # endpoint. The unscaled head has the same relative weights.
                        logits = self.insertion_head(hidden, t_cond, return_logits=True).float()
                        weights = F.softplus(logits).clamp_min(torch.finfo(logits.dtype).tiny)
                        weights = weights.masked_fill(~valid, 0.)
                        ext = _allocate_gap_counts(weights, inserted)
                        poisson_mean = None
                    else:
                        expected_gaps = self._integrated_gap_means(
                            hidden, t_cond, counts, t_curr, t_next)
                        if gap_rate is not None:
                            expected_gaps = expected_gaps * gap_rate
                        if propensity is not None:
                            ext = self._sample_shared_propensity_counts(
                                expected_gaps, counts, t_curr, t_next, propensity, propensity_power)
                            poisson_mean = None
                        elif self.insertion_interval_law == 'binomial':
                            ext = self._sample_integrated_binomial(
                                expected_gaps, counts, t_curr, t_next)
                            poisson_mean = None
                        else:
                            poisson_mean = expected_gaps
                else:
                    # rate-mode: head outputs λ_g, poisson(λ · rate_scale · dt)
                    expected_gaps = self.insertion_head(
                        hidden, t_cond).float()
                    rate_scale = self._clamp_rate_scale(
                        schedule.rate_scale_factor(
                            t_curr.clamp(min=1e-6, max=1.0 - 1e-6)).float())
                    poisson_mean = (expected_gaps
                                    * rate_scale.view(-1, 1)
                                    * dt.view(-1, 1))
                if poisson_mean is not None:
                    ext = torch.poisson(poisson_mean).long()
                n_active = active_pre.sum(1)
                gap_arange = torch.arange(
                    L + 1, device=device).view(1, -1)
                gap_valid = gap_arange <= n_active.view(-1, 1)
                ext = ext * gap_valid.long()
                # row-cap (matches graphs): drop only excess insertions
                # per gap on overflow rather than zeroing the whole row,
                # so the 1-step path's diverging rate at t→0 doesn't nuke
                # every insertion into all-pad output
                budget = (L - n_active).clamp(min=0).view(-1, 1)
                cumsum_before = ext.cumsum(dim=1) - ext
                allowed_per_gap = (budget - cumsum_before).clamp(min=0)
                ext = torch.minimum(ext, allowed_per_gap)

                # step 1c: shift-and-insert into expanded buffer
                ext_ex = ext.cumsum(dim=1)
                new_len = (n_active + ext.sum(dim=1)).clamp(max=L)
                new_active = pos_arange.expand(B, -1) < new_len.unsqueeze(1)
                new_pos_orig = (pos_arange.expand(B, -1)
                                + ext_ex[:, :L])

                new_z = self._sampling_insertion_noise(torch.randn_like(z))
                new_ins_times = torch.full_like(ins_times, 2.0)

                flat_b = batch_idx[active_pre]
                flat_old_p = pos_arange.expand(B, -1)[active_pre]
                flat_new_p = new_pos_orig[active_pre]
                new_z[flat_b, flat_new_p] = z[flat_b, flat_old_p]
                new_ins_times[flat_b, flat_new_p] = ins_times[
                    flat_b, flat_old_p]

                # shift anchor metadata along with the active set
                if anchor_mask is not None:
                    new_anchor_mask = torch.zeros_like(anchor_mask)
                    new_anchor_mask[flat_b, flat_new_p] = anchor_mask[
                        flat_b, flat_old_p]
                    anchor_mask = new_anchor_mask
                if anchor_grid is not None:
                    new_anchor_grid = torch.full_like(anchor_grid, -1)
                    new_anchor_grid[flat_b, flat_new_p] = anchor_grid[
                        flat_b, flat_old_p]
                    anchor_grid = new_anchor_grid

                shifted_old = torch.zeros_like(new_active)
                shifted_old[flat_b, flat_new_p] = True
                newly_inserted = new_active & ~shifted_old
                new_ins_times = torch.where(
                    newly_inserted,
                    t_curr.unsqueeze(1).expand_as(new_ins_times),
                    new_ins_times)

                z = new_z
                del new_z
                ins_times = new_ins_times

                # learned insertion prior: seed the newly inserted gap slots from
                # their left neighbour's next-token prediction. shift the previous
                # step's hiddens (and per-position t_cond) through the SAME insert
                # mapping so they align with the post-insertion buffer. no-op when
                # the prior is off / first step.
                if self.insert_content_head is not None \
                        and prev_hidden is not None:
                    new_prev_h = torch.zeros_like(prev_hidden)
                    new_prev_h[flat_b, flat_new_p] = prev_hidden[
                        flat_b, flat_old_p]
                    tc = prev_t_cond
                    if tc is not None and tc.ndim == 3:
                        new_tc = torch.zeros_like(tc)
                        new_tc[flat_b, flat_new_p] = tc[flat_b, flat_old_p]
                        tc = new_tc
                    z = self._seed_insert_prior_shift(
                        z, newly_inserted, shifted_old, new_prev_h, tc)

            # step 2: active mask & per-position σ on post-insertion state
            if compact_tail and i == 0:
                width = max(1, int((ins_times < 2.0).sum(dim=1).max()))
                if width < L:
                    z = z[:, :width].contiguous()
                    ins_times = ins_times[:, :width].contiguous()
            active = ins_times < 2.0
            step_active_counts.append(active.long().sum(1))
            nl_active = compute_noise_levels_at_time(
                t_src, ins_times.clamp(max=1.0),
                mixing_interp=self.mixing_interp)
            noise_levels = torch.where(
                active, nl_active,
                torch.ones_like(ins_times, dtype=self.dtype))
            if anchor_mode == 'clean' and anchor_mask is not None:
                noise_levels = torch.where(
                    anchor_mask, torch.zeros_like(noise_levels),
                    noise_levels)

            # step 3: flow map forward on post-insertion state. cache the pre-
            # output hiddens for the learned insertion prior's next-step seed.
            content_kwargs = (
                {"active_mask": active}
                if self.config.sampling.get('expose_content_active_mask', False) else {}
            )
            # Prediction can look beyond the next latent knot when that
            # latent is re-noised after converting the prediction to signal.
            tau_content_target = tau_tilde
            if refresh is not None:
                tau_content_target = self._t_to_tau(self._posterior_refresh_conditioning_time(t_next, refresh))
            if _terminal_state_only and i == n_steps - 1:
                # Distillation can use the state produced by the insertion
                # head and previous transport calls before the final readout.
                return z, noise_levels, active, ins_times, t_src, t_next, tau_content_target
            if self.insert_content_head is not None:
                log_D, prev_hidden, prev_t_cond = self.forward(
                    z, tau_src, noise_levels, tau_content_target, return_hidden=True,
                    **content_kwargs)
            else:
                log_D = self.forward(
                    z, tau_src, noise_levels, tau_content_target, **content_kwargs)
            D_st = log_D.exp()
            del log_D

            # step 4: final-step argmax (active only; pad untouched)
            if i == n_steps - 1:
                # noise removal: re-read x0 with active positions forced to
                # sigma->0 (target tau is already ~1 on the last step), so
                # under-denoised positions (intermediate-sigma or just
                # inserted) give their clean guess instead of collapsing to
                # the '*' intermediate-noise attractor
                if getattr(self.config.sampling, 'noise_removal',
                           None) not in (None, 'none', False):
                    nr_levels = torch.where(
                        active, torch.zeros_like(noise_levels),
                        torch.ones_like(noise_levels))
                    D_st = self.forward(
                        z, tau_src, nr_levels, tau_tilde, **content_kwargs).exp()
                z = torch.where(active.unsqueeze(-1), D_st, z)
                if anchor_mode == 'clean' and anchor_mask is not None:
                    one_hot_anchor = F.one_hot(
                        anchor_grid.clamp(min=0), V).to(z.dtype)
                    z = torch.where(
                        anchor_mask.unsqueeze(-1), one_hot_anchor, z)
                break

            # step 4: flow map step on active positions only (t_src = clipped
            # source on step 0, else t_curr)
            if self.mixing_interp is None:
                weight_z = ((1.0 - t_tilde.view(-1, 1, 1))
                           / (1.0 - t_src.view(-1, 1, 1)))
                weight_D = ((t_tilde.view(-1, 1, 1) - t_src.view(-1, 1, 1))
                           / (1.0 - t_src.view(-1, 1, 1)))
            else:
                ins_c = ins_times.clamp(max=1.0)
                lc = self._local_bl1(t_src, ins_c)
                ltil = self._local_bl1(t_tilde, ins_c)
                weight_z = self.mixing_interp.Gamma(lc, ltil).to(z.dtype)
                if local_noise:
                    # Retain the target signal while restoring the desired
                    # residual variance at each token's insertion-relative time.
                    weight_z = weight_z * step_retained
                    weight_D = (self.mixing_interp.beta(ltil)
                                - weight_z * self.mixing_interp.beta(lc)).to(z.dtype)
                else:
                    weight_D = self.mixing_interp.Delta(lc, ltil).to(z.dtype)
            z_new = weight_z * z
            denoise = weight_D * D_st
            del D_st
            if denoise.dtype == z_new.dtype:
                z_new.add_(denoise)
            else:
                z_new = z_new + denoise
            del denoise

            if step_gamma > 0:
                if local_noise:
                    noise_std = (step_gamma * self.augmentation.noise_scale
                                 * self.mixing_interp.alpha(ltil)).to(z.dtype)
                else:
                    noise_std = step_gamma * sigma_target.view(-1, 1, 1)
                noise = noise_std * transport_noise(z)
                if noise.dtype == z_new.dtype:
                    z_new.add_(noise)
                else:
                    z_new = z_new + noise
                del noise

            if z_new.dtype == z.dtype:
                torch.where(active.unsqueeze(-1), z_new, z, out=z)
            else:
                z = torch.where(active.unsqueeze(-1), z_new, z)
            del z_new
            if anchor_mode == 'clean' and anchor_mask is not None:
                one_hot_anchor = F.one_hot(
                    anchor_grid.clamp(min=0), V).to(z.dtype)
                z = torch.where(
                    anchor_mask.unsqueeze(-1), one_hot_anchor, z)

        # insertion diagnostics: per-step inserted counts, final length, and
        # when (in t) tokens entered. stashed for the val logger to surface.
        counts = torch.stack(step_active_counts, dim=0).float()  # (S, B)
        inserted = counts.clone()
        inserted[0] = counts[0] - init_active.float()
        if counts.shape[0] > 1:
            inserted[1:] = counts[1:] - counts[:-1]
        final_len = counts[-1]
        ins_t = ins_times.clamp(max=1.0)[active]
        if ins_t.numel() == 0:
            ins_t = ins_times.new_zeros(1)
        ins_q = torch.quantile(
            ins_t.float(), ins_t.new_tensor([0.1, 0.5, 0.9]))
        self._last_ins_diag = {
            'traj': counts.mean(dim=1).tolist(),
            'inserted_mean': inserted.mean(dim=1).tolist(),
            'inserted_batch_std':
                inserted.std(dim=1, unbiased=False).mean().item(),
            'final_len_mean': final_len.mean().item(),
            'final_len_std': final_len.std(unbiased=False).item(),
            'final_len_frac_full': (final_len >= L).float().mean().item(),
            'ins_time_q10': ins_q[0].item(),
            'ins_time_q50': ins_q[1].item(),
            'ins_time_q90': ins_q[2].item(),
        }

        # variable-length output: argmax on active region, pad at
        # never-inserted positions; pad logit masked so it can't be content
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, 'eos_token_id', None) or 0
        # optional float64 decode + optional gumbel-max sampling with
        # temperature; both default off → deterministic argmax
        sampling_cfg = getattr(self.config, 'sampling', None)
        use_float64 = bool(getattr(sampling_cfg, 'use_float64', False))
        use_gumbel = bool(getattr(sampling_cfg, 'use_gumbel_argmax', False))
        temperature = float(getattr(sampling_cfg, 'temperature', 1.0))
        # optional constrained decode: ban anchor tokens ([cls]) at non-anchor
        # positions. the data marginal there is ~0, so readout mass on them is
        # filler collapse, not content. off unless
        # sampling.ban_anchor_tokens_at_tail is set.
        ban_ids = (getattr(self.augmentation, 'anchor_token_ids', []) or []
                   if bool(getattr(sampling_cfg,
                                   'ban_anchor_tokens_at_tail', False))
                   else [])
        if ban_ids:
            ban_tail = (~anchor_mask if anchor_mask is not None
                        else torch.ones_like(active))
        z_masked = (z.to(torch.float64) if use_float64 else z).clone()
        if use_gumbel:
            # z holds probabilities; gumbel-max needs log-probs
            logits = z_masked.clamp_min(1e-30).log()
            logits[..., pad_id] = float('-inf')
            for tid in ban_ids:
                logits[..., tid] = logits[..., tid].masked_fill(
                    ban_tail, float('-inf'))
            p_nucleus = float(getattr(sampling_cfg, 'p_nucleus', 1.0))
            if p_nucleus < 1.0:
                # chunk along batch dim to bound the int64 sort indices
                for i in range(0, logits.shape[0], 16):
                    flm_utils.top_k_top_p_filtering(
                        logits[i:i + 16], top_p=p_nucleus)
            u = torch.rand_like(logits).clamp_(min=1e-12, max=1.0 - 1e-12)
            gumbel = -torch.log(-torch.log(u))
            tokens = (logits / max(temperature, 1e-8) + gumbel).argmax(dim=-1)
        else:
            z_masked[..., pad_id] = float('-inf')
            for tid in ban_ids:
                z_masked[..., tid] = z_masked[..., tid].masked_fill(
                    ban_tail, float('-inf'))
            tokens = z_masked.argmax(dim=-1)
        tokens = torch.where(
            active, tokens, torch.full_like(tokens, pad_id))
        if tokens.shape[1] < L:
            tokens = F.pad(tokens, (0, L - tokens.shape[1]), value=pad_id)
            ins_times = F.pad(ins_times, (0, L - ins_times.shape[1]), value=2.0)
        # per-position diagnostics: token-aligned insertion times (2.0 = pad
        # sentinel) for the [cls]-vs-insertion-time analysis in sample_eval
        self._last_sample_tokens = tokens.detach().cpu()
        self._last_sample_ins_times = ins_times.detach().float().cpu()
        return tokens

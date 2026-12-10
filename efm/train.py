"""Train the existing insertion-aligned EFM against a frozen native EFlow."""
import logging
import os
from unittest.mock import patch

import hydra
import torch
from omegaconf import OmegaConf

from eflow.algo import EFlow
from efm import distill_paired
from eflow.checkpoint import CHECKPOINT_GLOBALS
from eflow.initialization import copy_backbone
from .transport import ReleasedTargetStudent


PairedStudent = distill_paired.InsertionAlignedStudent


class EFlowTeacherStudent(ReleasedTargetStudent):
    def _paired_teacher_compatibility_keys(self):
        return ("mixing_schedule", "argmax_quadratic_eps", "per_position_adaln")

    def _initialize_student_from_teacher(self):
        PairedStudent._initialize_student_from_teacher(self)
        if path := self.config.algo.get("eflow_comparison_fmlm_init"):
            copy_backbone(self, path)
            if self.ema is not None:
                with torch.no_grad():
                    for shadow, param in zip(self.ema.shadow_params, self._get_parameters(), strict=True):
                        shadow.copy_(param)

    @torch.no_grad()
    def on_train_start(self):
        super().on_train_start()
        if self.config.training.get("reset_resumed_learning_rate", False):
            scheduler = self.lr_schedulers()
            if not self._is_resuming or not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
                raise ValueError("Changing the resumed learning rate requires a checkpoint with a LambdaLR scheduler.")
            scale = self.lr / scheduler.base_lrs[0]
            scheduler.base_lrs = [rate * scale for rate in scheduler.base_lrs]
            for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.base_lrs, strict=True):
                group["initial_lr"] = base_lr
                group["lr"] *= scale
            scheduler._last_lr = [group["lr"] for group in scheduler.optimizer.param_groups]
            logging.getLogger(__name__).info("Resumed at learning rate %g.", scheduler.get_last_lr()[0])
        if path := self.config.algo.get("eflow_alternate_teacher"):
            backbone, prior_scale = self._load_teacher_model(path, alternate=True)
            # The alternate is frozen and only needed while constructing targets.
            object.__setattr__(self, "_alternate_teacher", backbone)
            self._alternate_teacher_prior_scale = prior_scale
            self._alternate_teacher_every = int(self.config.algo.get("eflow_alternate_teacher_every", 2))
            if self._alternate_teacher_every < 2:
                raise ValueError("The alternate teacher period must be at least two.")
            logging.getLogger(__name__).info("Loaded alternate frozen EFlow teacher %s", path)
        if not self.config.algo.get("eflow_warmstart_denoiser", False) or self.global_step != 0:
            return
        if not self.config.training.get("finetune_from_ema", False) or self.ema is None:
            raise ValueError("EFlow denoiser warm-start requires a student EMA checkpoint.")
        fraction = float(self.config.algo.get("eflow_warmstart_denoiser_fraction", 1.))
        if not 0 < fraction <= 1:
            raise ValueError("EFlow denoiser warm-start fraction must be in (0, 1].")
        teacher = dict(self.teacher_model.named_parameters())
        shadows = {id(parameter): shadow for parameter, shadow in
                   zip(self._get_parameters(), self.ema.shadow_params, strict=True)}
        copied = 0
        for name, parameter in self.backbone.named_parameters():
            if name.startswith("sigma_map_prime.") or name not in teacher:
                continue
            source = teacher[name]
            if source.shape != parameter.shape:
                raise ValueError(f"EFlow warm-start shape mismatch at {name}.")
            if fraction == 1.:
                parameter.copy_(source)
            else:
                parameter.lerp_(source, fraction)
            shadows[id(parameter)].copy_(parameter)
            copied += 1
        if copied < 120:
            raise ValueError(f"Transferred only {copied} EFlow denoiser tensors.")
        logging.getLogger(__name__).info("Warm-started %d denoiser tensors with EFlow weight %g", copied, fraction)

    def configure_optimizers(self):
        configured = super().configure_optimizers()
        if not self.config.algo.get("eflow_conditioning_finetune", False):
            return configured

        conditioning = []
        frozen = []
        for name, parameter in self.backbone.named_parameters():
            parts = name.split(".")
            if any(part in {"sigma_map", "sigma_map_prime", "adaLN_modulation"} for part in parts):
                conditioning.append(parameter)
            else:
                frozen.append(parameter)
        if not conditioning:
            raise ValueError("Conditioning fine-tuning requires existing time embeddings and AdaLN.")

        self._frozen_conditioning_backbone = tuple(frozen)
        logging.getLogger(__name__).info(
            "Fine-tuning %d conditioning parameters and the insertion head",
            sum(parameter.numel() for parameter in conditioning),
        )
        return configured

    def on_before_optimizer_step(self, optimizer):
        # Lightning executes the closure's backward before invoking this hook.
        # Preserve requires_grad flags so EMA keeps its checkpoint ordering.
        for parameter in getattr(self, "_frozen_conditioning_backbone", ()):
            parameter.grad = None
        super().on_before_optimizer_step(optimizer)

    def _distillation_token_loss(self, reference, prediction, active, interval_steps, target):
        loss = super()._distillation_token_loss(reference, prediction, active, interval_steps, target)
        boost = float(self.config.algo.get("eflow_short_readout_disagreement", 0.))
        if not self.training or not boost:
            return loss
        short_intervals = (interval_steps > 0) & (interval_steps <= 2)
        if not self.config.algo.get("eflow_weight_all_short_intervals", False):
            short_intervals = short_intervals & (target == 1)
        selected = active & short_intervals[:, None]
        with torch.no_grad():
            teacher_mass, teacher_token = reference.max(dim=-1, keepdim=True)
            student_mass = prediction.detach().gather(-1, teacher_token).exp()
            deficit = (teacher_mass - student_mass).clamp_min(0)
            if self.config.algo.get("eflow_scale_disagreement_by_teacher_confidence", False):
                # Keep a posterior's weight from depending linearly on its peak mass.
                deficit = deficit / teacher_mass.clamp_min(1e-8).sqrt()
            deficit = deficit.squeeze(-1)
            weights = 1 + boost * deficit
            if self.config.algo.get("eflow_balance_short_readout_documents", False):
                weights = weights / (weights * selected).sum(dim=-1, keepdim=True).clamp_min(1)
            normalization = selected.sum().clamp_min(1) / (weights * selected).sum().clamp_min(1)
        return loss * torch.where(selected, weights * normalization, 1.)

    def _semigroup_content_prediction(self, latents, tau_s, sigma, tau_t, active):
        if not self.config.algo.get("eflow_short_semigroup_ema_target", False):
            return super()._semigroup_content_prediction(latents, tau_s, sigma, tau_t, active)
        parameter_ids = (id(p) for p in self._get_parameters() if p.requires_grad)
        averages = dict(zip(parameter_ids, self.ema.shadow_params, strict=True))
        weights = {f"backbone.{name}": averages[id(param)]
                   for name, param in self.backbone.named_parameters() if param.requires_grad}
        # Evaluate the training target without overwriting live optimizer parameters.
        def predict(x, source, noise, target, mask):
            return torch.func.functional_call(
                self, weights, (x, source, noise, target), {"active_mask": mask},
            )
        return self._content_prediction(latents, tau_s, sigma, tau_t, active, predict=predict)

    def _validate_configuration(self):
        super()._validate_configuration()
        algo = self.config.algo
        if algo.get("eflow_short_semigroup_ema_target", False) and (
            not self.config.training.ema or not (
                algo.get("short_student_semigroup_weight", 0.)
                or algo.get("one_interval_student_semigroup_weight", 0.)
            )
        ):
            raise ValueError("Short-interval EMA targets require student semigroup training and EMA weights.")
        teacher_weight = float(self.config.algo.get("eflow_alternate_teacher_target_weight", 0.))
        if not 0 <= teacher_weight <= 1:
            raise ValueError("Alternate teacher target weight must be in [0, 1].")
        if teacher_weight and (not self.config.algo.get("eflow_alternate_teacher")
                               or self.config.algo.get("eflow_teacher_crop_mix", 0.)):
            raise ValueError("Mixed teacher targets require two checkpoints and no crop mixture.")
        weight = float(self.config.algo.get("eflow_generated_terminal_weight", 0.))
        if not 0 <= weight <= 1:
            raise ValueError("Generated terminal training weight must be in [0, 1].")
        if weight and (
            self.config.algo.get("gradient_surgery", False)
            or self._posterior_refresh_rate() != 1.
            or not self.config.sampling.get("expose_content_active_mask", False)
            or self._refinement_enabled()
        ):
            raise ValueError("Generated terminal distillation requires the direct Gaussian-reset sampler.")

    def _loss(self, x0, valid_tokens, current_accumulation_step=None, train_mode=False):
        result = super()._loss(x0, valid_tokens, current_accumulation_step, train_mode)
        weight = float(self.config.algo.get("eflow_generated_terminal_weight", 0.))
        if not train_mode or not weight:
            return result

        budgets = self.config.algo.grid_interval_steps
        budget = int(budgets[self.global_step % len(budgets)])
        latents, sigma, active, clocks, source, endpoint, tau_target = self.generate_samples(
            min(2, x0.shape[0]), num_steps=budget, _terminal_state_only=True,
        )
        with torch.no_grad():
            target = self._tau_to_t(tau_target)
            rows = (source < target).nonzero(as_tuple=True)[0]
            reference = self._teacher_targets(
                latents, sigma, active, clocks, source, target, rows, interval_end=endpoint,
            )
        prediction = self._content_prediction(
            latents, self._t_to_tau(source), sigma, tau_target, active,
        )
        active_count = active.sum()
        generated_loss = (-(reference * prediction).sum(-1) * active).sum() / active_count.clamp_min(1)
        data_loss = result.nlls / result.num_tokens.clamp_min(1)
        mixed = torch.lerp(data_loss, generated_loss, (active_count > 0).to(data_loss.dtype) * weight)
        result.loss = result.loss + mixed - data_loss
        self.log("train/generated_terminal_loss", generated_loss.detach(), sync_dist=True)
        self.log("train/generated_terminal_tokens", active_count.float(), sync_dist=True)
        return result

    def _load_teacher_model(self, path, *, alternate=False):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        config = checkpoint["hyper_parameters"]["config"]
        if (config.algo.name not in ("eflow", "bflm") or config.algo.mixing_schedule != "linear"
                or config.algo.time_reparam or not config.algo.per_position_adaln):
            raise ValueError("Expected a linear native EFlow with the physical global clock.")
        if config.model.length != self.num_tokens or config.algo.pad_token != self.tokenizer.pad_token_id:
            raise ValueError("Teacher and student must share the canvas width and pad token.")
        if config.data.tokenizer_name_or_path != self.config.data.tokenizer_name_or_path:
            raise ValueError("Teacher and student must use the same tokenizer.")
        OmegaConf.set_struct(config, False)
        config.training.ema = 0.
        teacher = EFlow(config, tokenizer=self.tokenizer)
        # Frozen donor weights come from state_dict. EMA replaces only the
        # trainable parameters tracked by the donor checkpoint.
        state = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
                 for k, v in checkpoint["state_dict"].items()}
        missing, _ = teacher.load_state_dict(state, strict=False)
        if any(k.startswith("backbone.") for k in missing):
            raise ValueError(f"Missing backbone tensors in EFlow checkpoint: {missing}")
        trained = (p for p in teacher._get_parameters() if p.requires_grad)
        with torch.no_grad():
            for param, shadow in zip(trained, checkpoint["ema"]["shadow_params"], strict=True):
                if param.shape != shadow.shape:
                    raise ValueError("EFlow checkpoint EMA parameter shape mismatch.")
                param.copy_(shadow)
        backbone = teacher.backbone.to(self.device).eval().requires_grad_(False)
        if alternate:
            return backbone, float(config.algo.noise_scale)
        self._teacher_insertion_head_sd = teacher.insertion_head.state_dict()
        self._teacher_length_head_sd = None
        if (self.config.algo.get("initialize_student_from_teacher")
                and (donor := self.config.algo.get("eflow_comparison_growth_init"))):
            # Preserve the original student heads in the teacher-only ablation.
            # The paired loader also returns a backbone, which is unused here.
            PairedStudent._load_teacher_model(self, donor)
        self._teacher_prior_scale = float(config.algo.noise_scale)
        logging.getLogger(__name__).info("Loaded native EFlow teacher %s", path)
        return backbone

    def _use_alternate_teacher(self):
        forced = getattr(self, "_force_alternate_teacher", None)
        if forced is not None:
            return forced
        return (self.training and hasattr(self, "_alternate_teacher")
                and self.global_step % self._alternate_teacher_every == self._alternate_teacher_every - 1)

    def _selected_teacher_prior_scale(self):
        if self._use_alternate_teacher():
            return self._alternate_teacher_prior_scale
        return self._teacher_prior_scale

    def _native_teacher_progress(self, clean):
        noise = (1. - clean) * (self.augmentation.noise_scale / self._selected_teacher_prior_scale())
        return clean / (clean + noise).clamp_min(1e-6)

    def _teacher_substep_tau(self, source_tau, target_tau, fraction):
        if not self.config.algo.get("eflow_teacher_native_grid", False):
            return PairedStudent._teacher_substep_tau(self, source_tau, target_tau, fraction)
        start = self._native_teacher_progress(self.mixing_interp.beta(self._tau_to_t(source_tau)))
        end = self._native_teacher_progress(self.mixing_interp.beta(self._tau_to_t(target_tau)))
        native = torch.lerp(start, end, fraction)
        scaled = native * (self.augmentation.noise_scale / self._selected_teacher_prior_scale())
        clean = scaled / (scaled + 1. - native).clamp_min(1e-6)
        return self._t_to_tau(self._local_from_sigma(1. - clean))

    def _teacher_posterior(self, latents, tau, sigma, active):
        crop = self.config.algo.get("eflow_teacher_crop_active", False)
        if not crop and not getattr(self, "_crop_teacher_target", False):
            return PairedStudent._teacher_posterior(self, latents, tau, sigma, active)
        # The paired EFM state compacts its active positions into a prefix.
        # Restore the original shape after the exact-width teacher forward.
        width = latents.shape[1]
        rows = []
        for row, count in enumerate(active.sum(dim=-1).clamp_min(1).tolist()):
            batch = slice(row, row + 1)
            output = self.teacher_forward(latents[batch, :count], tau[batch], sigma[batch, :count])
            output = torch.nn.functional.pad(output, (0, 0, 0, width - count))
            rows.append(output)
        return torch.cat(rows).softmax(dim=-1, dtype=torch.float32)

    @torch.no_grad()
    def _teacher_targets(self, *args, **kwargs):
        teacher_weight = float(self.config.algo.get("eflow_alternate_teacher_target_weight", 0.))
        if self.training and teacher_weight:
            # Keep each teacher and its clock fixed for a complete rollout.
            self._force_alternate_teacher = False
            try:
                target = PairedStudent._teacher_targets(self, *args, **kwargs)
                self._force_alternate_teacher = True
                target.lerp_(PairedStudent._teacher_targets(self, *args, **kwargs), teacher_weight)
            finally:
                del self._force_alternate_teacher
        else:
            target = PairedStudent._teacher_targets(self, *args, **kwargs)
        crop_mix = float(self.config.algo.get("eflow_teacher_crop_mix", 0.))
        if crop_mix:
            # Mix complete rollout targets from two views of the same frozen
            # EFlow. The chosen view stays fixed throughout each rollout.
            self._crop_teacher_target = True
            try:
                cropped = PairedStudent._teacher_targets(self, *args, **kwargs)
            finally:
                del self._crop_teacher_target
            target.lerp_(cropped, crop_mix)
        temperature = float(self.config.algo.get("eflow_teacher_target_temperature", 1.))
        if temperature == 1.:
            return target
        # Temper the final distillation target, after the frozen teacher rollout.
        target = target.pow(1. / temperature)
        return target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.no_grad()
    def teacher_forward(self, x_t, tau, noise_levels):
        # The same noisy state can be written in the teacher's linear
        # interpolant by rescaling it and preserving its per-token SNR.
        clean = 1. - noise_levels
        noise = noise_levels * (self.augmentation.noise_scale / self._selected_teacher_prior_scale())
        scale = (clean + noise).clamp_min(1e-6)
        local = clean / scale
        physical_time = self._process_sigma(self._tau_to_t(tau))
        if self.config.algo.get("eflow_match_teacher_clock", False):
            # A token present at t=0 defines the global progress. Map its
            # signal/noise ratio with the same function as the local clocks.
            physical_time = self._native_teacher_progress(self.mixing_interp.beta(physical_time))
        teacher = self._alternate_teacher if self._use_alternate_teacher() else self.teacher_model
        teacher.eval()
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            logits = teacher((x_t / scale.unsqueeze(-1)).float(),
                             physical_time.float(), (1. - local).float(), pp_time=local.float())
        return self._process_model_output(logits)


@hydra.main(version_base=None, config_path="../configs",
            config_name="config")
def main(config):
    distill_paired.main.__wrapped__(config)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.environ.setdefault("POST_INSERT_STUDENT_GPU_FRACTION", "0.44")
    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS), patch.object(
        distill_paired, "InsertionAlignedStudent", EFlowTeacherStudent
    ):
        main()

"""per-position local time interpolant for expanding flow sequence generation.

each position i has insertion time τ_i ~ schedule; at global time t it has
local time t_local_i = max(0, (t - τ_i) / (1 - τ_i)), noise level
σ_i = 1 - t_local_i, state x_i(t) = (1 - t_local_i)*z_i + t_local_i*onehot,
and target always onehot(x1_i). positions with τ_i > t hold pure noise and
are masked from the loss. all τ_i = 0 recovers standard flm.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

from eflow.utils import sphere_normalize, slerp

from .schedule import (
    Schedule, LinearSchedule, CosineSchedule, GeometricSchedule,
    PolynomialSchedule,
)


class InsertEndSchedule(Schedule):
    """wraps a base schedule so all insertion mass lands in [0, insert_end].

    a_eff(t) = a_base(min(t/insert_end, 1)): the full cdf is reparam'd onto
    [0, insert_end], so a_eff(insert_end)=1 and stays 1 after. insertion times
    τ = inv(U) ∈ [0, insert_end], and the interval [insert_end, 1] is pure
    denoising (rate 0, no insertions). a_eff stays continuous and well-defined
    over the full t∈[0,1] in training. insert_end=1 recovers the base exactly.
    """

    def __init__(self, base: Schedule, insert_end: float):
        if not (0.0 < insert_end <= 1.0):
            raise ValueError(f"insert_end must be in (0, 1], got {insert_end}")
        self.base = base
        self.insert_end = float(insert_end)

    def at(self, t: Tensor) -> Tensor:
        return self.base.at((t / self.insert_end).clamp(max=1.0))

    def derivative_at(self, t: Tensor) -> Tensor:
        s = (t / self.insert_end).clamp(min=0.0, max=1.0)
        d = self.base.derivative_at(s) / self.insert_end
        return torch.where(t < self.insert_end, d, torch.zeros_like(d))

    def rate_scale_factor(self, t: Tensor) -> Tensor:
        # no insertion rate past insert_end; clamp s off the divergent boundary
        s = (t / self.insert_end).clamp(min=0.0, max=1.0 - 1e-6)
        rs = self.base.rate_scale_factor(s) / self.insert_end
        return torch.where(t < self.insert_end, rs, torch.zeros_like(rs))

    def inv(self, alpha: Tensor) -> Tensor:
        return (self.insert_end * self.base.inv(alpha)).clamp(
            max=self.insert_end)


class PiecewiseLinearSchedule(Schedule):
    """A CDF with configurable insertion mass in the first half of its support."""

    def __init__(self, midpoint_mass: float):
        if not 0 < midpoint_mass < 1:
            raise ValueError("The midpoint insertion mass must be in (0, 1).")
        self.midpoint_mass = midpoint_mass

    def at(self, t: Tensor) -> Tensor:
        mass = self.midpoint_mass
        return torch.where(t <= 0.5, 2 * mass * t, 1 - 2 * (1 - mass) * (1 - t))

    def derivative_at(self, t: Tensor) -> Tensor:
        mass = self.midpoint_mass
        return torch.where(t <= 0.5, 2 * mass, 2 * (1 - mass))

    def inv(self, alpha: Tensor) -> Tensor:
        mass = self.midpoint_mass
        return torch.where(alpha <= mass, alpha / (2 * mass), 1 - (1 - alpha) / (2 * (1 - mass)))


class EarlyBetaSchedule(Schedule):
    """Beta(2, shape) arrival times mixed with a uniform tail."""

    def __init__(self, shape: float, uniform_mass: float):
        if not math.isfinite(shape) or shape <= 2 or not 0 < uniform_mass < 1:
            raise ValueError("An early beta schedule requires shape > 2 and uniform mass in (0, 1).")
        self.shape = shape
        self.uniform_mass = uniform_mass

    def at(self, t: Tensor) -> Tensor:
        beta_cdf = 1 - (1 - t).pow(self.shape) * (1 + self.shape * t)
        return (1 - self.uniform_mass) * beta_cdf + self.uniform_mass * t

    def derivative_at(self, t: Tensor) -> Tensor:
        beta_pdf = self.shape * (self.shape + 1) * t * (1 - t).pow(self.shape - 1)
        return (1 - self.uniform_mass) * beta_pdf + self.uniform_mass

    def inv(self, alpha: Tensor) -> Tensor:
        lower = torch.zeros_like(alpha)
        upper = torch.ones_like(alpha)
        for _ in range(24):
            midpoint = (lower + upper) * 0.5
            before = self.at(midpoint) < alpha
            lower = torch.where(before, midpoint, lower)
            upper = torch.where(before, upper, midpoint)
        result = (lower + upper) * 0.5
        return torch.where((alpha == 0) | (alpha == 1), alpha, result)


def build_insertion_schedule(
    schedule_type: str = "cosine", insert_end: float = 1.0, **kwargs
) -> Schedule:
    """create an insertion schedule from config.

    for polynomial with exp < 1 the cdf a(t) = t^exp rises fast near t=0, so
    insertion times concentrate at small t and most positions are active by
    mid-trajectory (helps avoid token-marginal collapse). reference τ_i
    medians: linear 0.50, cosine 0.667, polynomial 0.5 → 0.25, 0.25 → 0.0625.

    insert_end < 1 bounds all insertions to [0, insert_end] (see
    InsertEndSchedule), leaving [insert_end, 1] for pure denoising.
    """
    schedule_type = schedule_type.lower()
    if schedule_type == "linear":
        base = LinearSchedule()
    elif schedule_type == "piecewise_linear":
        base = PiecewiseLinearSchedule(kwargs.get("midpoint_mass", 0.5))
    elif schedule_type == "early_beta":
        base = EarlyBetaSchedule(kwargs["beta_shape"], kwargs["uniform_mass"])
    elif schedule_type == "cosine":
        base = CosineSchedule()
    elif schedule_type == "geometric":
        base = GeometricSchedule(
            kwargs.get("min_val", 1e-4), kwargs.get("max_val", 1.0)
        )
    elif schedule_type == "polynomial":
        base = PolynomialSchedule(exp=kwargs.get("exp", 0.5))
    else:
        raise ValueError(f"unknown insertion schedule: {schedule_type}")
    if insert_end < 1.0:
        return InsertEndSchedule(base, insert_end)
    return base


@dataclass
class AugmentedState:
    """result of the per-position interpolant at global time t.

    all tensors keep the original length L (no stride expansion).
    x_t: (B, L, V) continuous; active positions interpolate noise<->one-hot,
    inactive hold pure noise. target: (B, L, V) one-hot of x1. active_mask:
    (B, L) τ_i <= t (loss only here). real_mask: (B, L) non-pad positions.
    local_times: (B, L) in [0,1] (inactive 0). noise_levels: (B, L)
    σ_i = 1 - t_local_i (inactive 1). insertion_times: (B, L) τ_i. lengths:
    (B,) active count. gap_counts: (B, L+1) per-gap inactive-real counts.
    integrated_gap_counts: (B, L+1) per-gap activations over (t, t_target];
    only set when t_target is given, else None. anchor_mask: (B, L) True at
    anchored token positions (survives compaction), None when disabled.
    """

    x_t: Tensor
    target: Tensor
    active_mask: Tensor
    real_mask: Tensor
    local_times: Tensor
    noise_levels: Tensor
    insertion_times: Tensor
    lengths: Tensor
    gap_counts: Tensor
    integrated_gap_counts: Optional[Tensor] = None
    anchor_mask: Optional[Tensor] = None
    # learned insertion prior target: next_gap_token[i] is the clean token at
    # original position i+1 and next_gap_mask[i] is True iff position i is
    # present AND i+1 is a not-yet-inserted (absent) real token -- i.e. i is the
    # left neighbour of a token about to fill the gap on its right. compacted
    # with the present positions, so it aligns to the model hiddens.
    next_gap_token: Optional[Tensor] = None
    next_gap_mask: Optional[Tensor] = None
    original_positions: Optional[Tensor] = None

    def expand_for_denoising(self, target_time: Tensor):
        """Expose tokens arriving by target_time, keeping them at pure noise."""
        active = self.real_mask & (self.insertion_times <= target_time[:, None])
        width = active.shape[1]
        positions = self.original_positions
        if positions is None:
            positions = torch.arange(width, device=active.device).expand_as(active)
        order = (positions + width * (~active).long()).argsort(dim=1)
        anchor = self.anchor_mask
        return (
            self.x_t.gather(1, order.unsqueeze(-1).expand_as(self.x_t)),
            self.target.gather(1, order.unsqueeze(-1).expand_as(self.target)),
            self.noise_levels.gather(1, order),
            active.gather(1, order),
            None if anchor is None else anchor.gather(1, order),
        )


def compute_local_times_at_time(
    t: Tensor, insertion_times: Tensor, eps: float = 1e-6
) -> Tensor:
    """per-position raw (geometric) local time at an arbitrary global time t.

    t: (B,). insertion_times: (B, L) τ_i. returns (B, L) t_local_i in [0,1]
    (inactive positions with τ_i > t give 0). this is the linear-schedule
    local time; the mixing coefficient beta is applied on top by the caller.
    """
    t_exp = t[:, None]  # (B, 1)
    denom = (1.0 - insertion_times).clamp(min=eps)
    local_times = ((t_exp - insertion_times) / denom).clamp(0.0, 1.0)
    is_present = t_exp >= insertion_times
    return local_times * is_present.float()


def compute_noise_levels_at_time(
    t: Tensor, insertion_times: Tensor, eps: float = 1e-6, mixing_interp=None
) -> Tensor:
    """per-position noise levels at an arbitrary global time t.

    needed for psd/lsd off-diagonal loss, computing σ at intermediate times
    given insertion_times sampled at corruption time s.
    t: (B,). insertion_times: (B, L) τ_i. returns (B, L) σ_i = 1 - beta_i,
    where beta is the mixing coefficient (identity for the linear default, so
    σ_i = 1 - t_local_i, unchanged).
    """
    local_times = compute_local_times_at_time(t, insertion_times, eps)
    if mixing_interp is not None:
        local_times = mixing_interp.beta(local_times).to(local_times.dtype)
    return 1.0 - local_times


class PerPositionInterpolant:
    """per-position local time interpolant for expanding flow.

    at global time t for a clean sequence x1: sample τ_i = schedule.inv(U_i);
    positions with τ_i <= t are active with local_time = (t-τ_i)/(1-τ_i),
    x_i = (1-local)*z_i + local*onehot, σ_i = 1-local. inactive positions
    (τ_i > t) hold pure noise (σ=1), attend but are masked from the loss.
    target is always one-hot. all τ_i = 0 (or t = 1) is exactly flm.

    anchor_token_ids: ids to keep always-active (empty disables).
    anchor_mode: 'none' (default); 'present' pins τ_i=0 but follows the
    noise schedule; 'clean' pins one-hot (local=1, σ=0) for the whole
    trajectory as fixed boundary tokens.
    """

    def __init__(
        self,
        insertion_schedule: Schedule,
        vocab_size: int,
        pad_token: int = -1,
        noise_scale: float = 1.0,
        compact: bool = True,
        anchor_token_ids: Optional[list] = None,
        anchor_mode: str = 'none',
        interpolant_type: str = 'linear',
        slerp_eps: float = 1e-6,
        insertion_order_mode: str = 'random',
        importance_scores: Optional[Tensor] = None,
        importance_descending: bool = True,
        ar_noise: float = 0.0,
        mixing_interp=None,
        fixed_length_fraction: float = 0.0,
        tau_rescale_min: float = 1.0,
    ):
        self.insertion_schedule = insertion_schedule
        # fraction of samples trained fixed-length (all τ≈0, no insertion = fmlm
        # corruption), mixed into insertion training to keep the denoiser marginal
        # broad. 0.0 = pure insertion (unchanged).
        self.fixed_length_fraction = float(fixed_length_fraction)
        # off-schedule states: per-sample τ -> c·τ with c ~ U(tau_rescale_min, 1),
        # so the active count K at time t no longer determines the final length
        # N via K = N·a(t). without this the insertion head can minimize its loss
        # by inverting the schedule (predict K·(1-a)/a instead of reading the
        # content), which is unstable at sampling: K grows multiplicatively and
        # runs to the buffer. 1.0 = off (unchanged).
        self.tau_rescale_min = float(tau_rescale_min)
        # optional non-linear mixing coefficient (spline.Interpolant). None ->
        # linear straight-line lerp (default, unchanged behavior).
        self.mixing_interp = mixing_interp
        self.vocab_size = vocab_size
        self.pad_token = pad_token
        self.noise_scale = noise_scale
        self.compact = compact
        # couple per-token insertion order to a prior over the sampled τ
        # multiset (the multiset itself is preserved, so schedule / gap-count
        # dynamics are unchanged — only which token gets which τ changes).
        #   'random'     (default) keeps the i.i.d. schedule order.
        #   'importance' gives the most important token the smallest τ
        #                (inserted first, denoised longest). importance_scores
        #                is a (vocab_size,) tensor; higher = more important.
        #                descending=False flips it (easy/frequent-first).
        #   'positional' gives leftmost real tokens the smallest τ, so the
        #                active set at any t is (near) a left-to-right prefix.
        #                this concentrates the per-gap insertion target into
        #                the frontier gap => near-autoregressive. ar_noise>0
        #                perturbs the position ranking (0 = strict l2r, large
        #                = recovers 'random').
        if insertion_order_mode not in ('random', 'importance', 'positional'):
            raise ValueError(
                f"insertion_order_mode must be 'random'|'importance'|"
                f"'positional', got {insertion_order_mode!r}")
        self.insertion_order_mode = insertion_order_mode
        self.importance_scores = importance_scores
        self.importance_descending = importance_descending
        self.ar_noise = ar_noise
        if insertion_order_mode == 'importance' and importance_scores is None:
            raise ValueError(
                "insertion_order_mode='importance' needs importance_scores")
        # 'linear' (V-dim one-hot lerp, default) or 'spherical' (d-dim
        # unit-sphere slerp; needs embed_fn at sample_interpolant time)
        if interpolant_type not in ('linear', 'spherical'):
            raise ValueError(
                f"interpolant_type must be 'linear'|'spherical', "
                f"got {interpolant_type!r}")
        self.interpolant_type = interpolant_type
        self.slerp_eps = slerp_eps
        if anchor_mode not in ('none', 'present', 'clean'):
            raise ValueError(
                f"anchor_mode must be 'none'|'present'|'clean', "
                f"got {anchor_mode!r}")
        self.anchor_mode = anchor_mode
        self.anchor_token_ids: list = (
            list(anchor_token_ids) if anchor_token_ids else [])
        if self.anchor_mode != 'none' and not self.anchor_token_ids:
            # anchoring requested with no tokens to anchor — behave as 'none'
            self.anchor_mode = 'none'

    def sample_interpolant(
        self, t: Tensor, x1: Tensor,
        t_target: Optional[Tensor] = None,
        embed_fn: Optional[Callable[[Tensor], Tensor]] = None,
    ) -> AugmentedState:
        """sample the per-position interpolant at global time t.

        t: (B,) in [0, 1]. x1: (B, L) clean token indices. t_target: optional
        (B,) second time ≥ t; when given, also computes integrated_gap_counts
        (per-gap activations over (t, t_target]). embed_fn: required when
        interpolant_type='spherical' — maps (B, L) token ids -> (B, L, d) unit
        sphere embeddings (the clean slerp endpoint).
        """
        B, L = x1.shape
        V = self.vocab_size
        device = x1.device
        eps = 1e-6

        # 1. sample insertion times from schedule cdf^{-1}(U)
        insertion_times = self.insertion_schedule.sample(
            (B, L), device=device)
        insertion_times = eps + (1 - 2 * eps) * insertion_times

        # 1a. (version A) reorder τ by token importance, preserving the
        # per-sequence multiset so the schedule / gap-count dynamics are
        # unchanged — only which token gets which τ changes. most important
        # token gets the smallest τ; pads demoted so they take the latest τ's.
        if self.insertion_order_mode == 'importance':
            scores = self.importance_scores.to(
                device=device, dtype=torch.float32)[x1]  # (B, L)
            if not self.importance_descending:
                scores = -scores
            scores = scores.masked_fill(
                x1 == self.pad_token, float('-inf'))
            sorted_tau, _ = insertion_times.sort(dim=1)          # ascending
            order = scores.argsort(dim=1, descending=True)       # important 1st
            new_tau = torch.empty_like(insertion_times)
            new_tau.scatter_(1, order, sorted_tau)
            insertion_times = new_tau

        # 1a'. (near-AR) reassign τ by position so leftmost real tokens get the
        # smallest τ (inserted first). the active set at any t is then a
        # left-to-right prefix, putting all inactive-real mass in the frontier
        # gap and training the insertion head to append at the growing edge.
        # ar_noise>0 jitters the position rank: 0 = strict l2r, large recovers
        # the i.i.d. 'random' order. pads demoted to the latest τ's.
        elif self.insertion_order_mode == 'positional':
            pos = torch.arange(
                L, device=device, dtype=torch.float32).expand(B, L).clone()
            if self.ar_noise > 0:
                pos = pos + self.ar_noise * torch.randn_like(pos)
            pos = pos.masked_fill(x1 == self.pad_token, float('inf'))
            sorted_tau, _ = insertion_times.sort(dim=1)          # ascending
            order = pos.argsort(dim=1, descending=False)         # leftmost 1st
            new_tau = torch.empty_like(insertion_times)
            new_tau.scatter_(1, order, sorted_tau)
            insertion_times = new_tau

        # 1a'''. off-schedule states: shrink τ by a per-sample c ~ U(c_min, 1) so
        # the state carries more active tokens than the schedule implies. the
        # gap_counts target below is still the true remaining count, so the head
        # must read the content instead of inverting K = N·a(t).
        if self.tau_rescale_min < 1.0:
            c = (self.tau_rescale_min
                 + (1.0 - self.tau_rescale_min)
                 * torch.rand(B, 1, device=device))
            insertion_times = insertion_times * c

        # 1a''. fixed-length mixing (#3): for a per-sample bernoulli fraction,
        # set every τ≈0 so all real positions are present from t≈0 and nothing is
        # inserted -- exactly the fmlm corruption. this feeds the broad joint-
        # denoising signal into insertion training so the marginal stays diverse.
        # gap_counts collapse to 0 on these samples, so the insertion head simply
        # learns "insert nothing" there (consistent, they're already full).
        if self.fixed_length_fraction > 0.0:
            fixed_len = (torch.rand(B, 1, device=device)
                         < self.fixed_length_fraction)
            insertion_times = torch.where(
                fixed_len,
                torch.full_like(insertion_times, eps),
                insertion_times)

        # 1b. anchor special tokens: force τ_i = 0 so they're always active.
        # 'clean' mode additionally pins local_time = 1 below
        anchor_mask: Optional[Tensor] = None
        if self.anchor_mode != 'none':
            anchor_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
            for tok_id in self.anchor_token_ids:
                anchor_mask = anchor_mask | x1.eq(int(tok_id))
            if anchor_mask.any():
                insertion_times = torch.where(
                    anchor_mask,
                    torch.zeros_like(insertion_times),
                    insertion_times,
                )
            else:
                anchor_mask = None  # nothing to anchor in this batch

        # 2. active positions present at time t; pad positions stay noise
        # and are masked from the loss
        is_real = (
            x1.ne(self.pad_token) if self.pad_token >= 0
            else torch.ones(B, L, dtype=torch.bool, device=device)
        )
        t_exp = t[:, None]  # (B, 1)
        is_present = is_real & (t_exp >= insertion_times)  # (B, L)

        # 3. per-position local times and noise levels
        denom = (1.0 - insertion_times).clamp(min=eps)
        local_times = ((t_exp - insertion_times) / denom).clamp(0.0, 1.0)
        local_times = local_times * is_present.float()  # inactive -> 0

        # 3b. clean-anchor: pin anchor positions to one-hot for the full
        # trajectory (local_time = 1); 'present' mode skips this
        if self.anchor_mode == 'clean' and anchor_mask is not None:
            local_times = torch.where(
                anchor_mask, torch.ones_like(local_times), local_times)

        # mixing coefficient: beta(local) remaps the straight-line local time
        # onto the schedule (identity for linear, so local_mix == local_times).
        # x_t and noise_levels use local_mix; the raw local_times are returned
        # unchanged as the t-space coordinate the loss re-derives coeffs from.
        if self.mixing_interp is not None:
            local_mix = self.mixing_interp.beta(local_times).to(
                local_times.dtype)
        else:
            local_mix = local_times

        noise_levels = 1.0 - local_mix  # inactive -> 1 (pure noise)

        # 4. build interpolated state. target is always one-hot (the CE loss
        # is geometry-independent); x_t lives in V-dim (linear) or on the
        # d-dim unit sphere (spherical). clamp to [0, V-1]: an out-of-vocab pad
        # id (e.g. gpt2 pad=50257 with V=50257) must not index past the one-hot
        # width. pad positions are inactive (local_mix=0 -> x_t is pure noise)
        # and masked from the loss, so the clamped value is never read.
        x1_safe = x1.clamp(min=0, max=V - 1)
        one_hot = torch.zeros((B, L, V), device=device, dtype=torch.float32)
        one_hot.scatter_(-1, x1_safe.unsqueeze(-1), 1.0)
        if self.interpolant_type == 'spherical':
            if embed_fn is None:
                raise ValueError(
                    'spherical interpolant requires embed_fn')
            # slerp alpha = noise_levels (1-local): σ=0 -> clean, σ=1 -> noise
            e_clean = embed_fn(x1_safe)                    # (B, L, d)
            e_noisy = sphere_normalize(
                torch.randn_like(e_clean))                 # (B, L, d)
            x_t = slerp(e_clean, e_noisy, noise_levels, eps=self.slerp_eps)
        else:
            z = self.noise_scale * torch.randn(B, L, V, device=device)
            t_local_exp = local_mix.unsqueeze(-1)  # (B, L, 1)
            x_t = (1.0 - t_local_exp) * z + t_local_exp * one_hot

        # 4b. per-gap inactive-real counts in original coords (before
        # compaction): gap_idx[p] = #active positions strictly before p,
        # binned to get flexmdm-style per-gap deletion counts
        mask_inactive_real = is_real & ~is_present  # (B, L)
        gap_idx = (torch.cumsum(is_present.long(), dim=1)
                   - is_present.long())  # (B, L), values in [0, K_b]
        gap_counts = torch.zeros(B, L + 1, dtype=torch.long, device=device)
        gap_counts.scatter_add_(1, gap_idx, mask_inactive_real.long())

        # 4b'. content-prior target (original coords, pre-compaction): present
        # position i predicts the token at i+1 iff i+1 is a not-yet-inserted
        # (absent) real token. this is next-token conditioned on the next
        # position being absent -- exactly the sampling seed's regime (the
        # neighbour hidden was computed while that token did not yet exist), so
        # it is leakage-free. compacted below with the present positions.
        pad_col = torch.full((B, 1), self.pad_token, dtype=x1.dtype,
                             device=device)
        next_gap_token = torch.cat([x1[:, 1:], pad_col], dim=1)  # (B, L)
        false_col = torch.zeros(B, 1, dtype=torch.bool, device=device)
        inactive_next = torch.cat(
            [mask_inactive_real[:, 1:], false_col], dim=1)       # (B, L)
        next_gap_mask = is_present & inactive_next               # (B, L)

        # 4c. optional integrated per-gap count over (t, t_target], same gap
        # binning; computed before compaction so gap_idx stays valid
        integrated_gap_counts: Optional[Tensor] = None
        if t_target is not None:
            t_target_exp = t_target[:, None]
            mask_in_interval = (
                mask_inactive_real & (insertion_times <= t_target_exp))
            integrated_gap_counts = torch.zeros(
                B, L + 1, dtype=torch.long, device=device)
            integrated_gap_counts.scatter_add_(
                1, gap_idx, mask_in_interval.long())

        # 5. optional compaction: move active positions to the front so
        # 0..K-1 are active and K..L-1 inactive (cleaner signal, matches
        # contiguous left-to-right sampling)
        if self.compact:
            sort_key = (~is_present).long()  # 0 active, 1 inactive
            sort_idx = sort_key.argsort(dim=1, stable=True)
            idx_3d = sort_idx.unsqueeze(-1).expand(-1, -1, V)
            # x_t may be V-dim (linear) or d-dim (spherical)
            xt_idx_3d = sort_idx.unsqueeze(-1).expand(-1, -1, x_t.shape[-1])

            x_t = x_t.gather(1, xt_idx_3d)
            one_hot = one_hot.gather(1, idx_3d)
            is_present = is_present.gather(1, sort_idx)
            is_real = is_real.gather(1, sort_idx)
            local_times = local_times.gather(1, sort_idx)
            noise_levels = noise_levels.gather(1, sort_idx)
            insertion_times = insertion_times.gather(1, sort_idx)
            next_gap_token = next_gap_token.gather(1, sort_idx)
            next_gap_mask = next_gap_mask.gather(1, sort_idx)
            if anchor_mask is not None:
                anchor_mask = anchor_mask.gather(1, sort_idx)

        # 6. lengths
        lengths = is_present.long().sum(dim=1)

        return AugmentedState(
            x_t=x_t,
            target=one_hot,  # always one-hot
            active_mask=is_present,
            real_mask=is_real,
            local_times=local_times,
            noise_levels=noise_levels,
            insertion_times=insertion_times,
            lengths=lengths,
            gap_counts=gap_counts,
            integrated_gap_counts=integrated_gap_counts,
            anchor_mask=anchor_mask,
            next_gap_token=next_gap_token,
            next_gap_mask=next_gap_mask,
            original_positions=sort_idx if self.compact else None,
        )

    def extract_tokens(self, x_aug: Tensor) -> Tensor:
        """extract discrete tokens via argmax: (B, L, V) -> (B, L)."""
        return x_aug.argmax(dim=-1)

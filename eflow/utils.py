"""expanding language model utilities: helpers for training, evaluation and data loading.

wraps/extends flm utilities for the branching augmented setting.
"""

import os
import sys
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from flm import utils as flm_utils


# -- time / schedule helpers --

def cosine_schedule(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """noise schedule: αbar(t) = cos((t + s) / (1 + s) * π/2)^2."""
    return torch.cos(((t + s) / (1.0 + s)) * (math.pi / 2.0)).pow(2)


def linear_schedule(t: torch.Tensor) -> torch.Tensor:
    """linear noise schedule: αbar(t) = 1 - t."""
    return 1.0 - t


def build_tau_grid(num_steps: int, device: torch.device) -> torch.Tensor:
    """evenly-spaced tau grid [0, 1] inclusive."""
    return torch.linspace(0.0, 1.0, num_steps + 1, device=device)


# -- spherical interpolant helpers --

def sphere_normalize(x: torch.Tensor) -> torch.Tensor:
    """project onto the unit hypersphere along the last dim."""
    return F.normalize(x, dim=-1)


def slerp(
    clean: torch.Tensor, noisy: torch.Tensor,
    alpha: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """per-position geodesic interpolation on the unit sphere.

    alpha = 0 -> clean, alpha = 1 -> noisy. clean/noisy: (B, L, d) unit
    vectors. alpha: (B, L) or broadcastable to (B, L, 1). matches s-flm's
    slerp but broadcasts a per-position (not per-batch) interpolation time.
    """
    if alpha.ndim == clean.ndim - 1:
        alpha = alpha.unsqueeze(-1)  # (B, L) -> (B, L, 1)
    cos_omega = (noisy * clean).sum(dim=-1, keepdim=True)
    cos_omega = cos_omega.clamp(-1 + eps, 1 - eps)
    omega = torch.acos(cos_omega)
    sin_omega = omega.sin().clamp(min=eps)
    coeff_clean = ((1 - alpha) * omega).sin() / sin_omega
    coeff_noisy = (alpha * omega).sin() / sin_omega
    return coeff_clean * clean + coeff_noisy * noisy


def log_map(x: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    """tangent vector at x pointing toward target (sphere log map)."""
    cos_omega = (x * target).sum(dim=-1, keepdim=True)
    cos_omega = cos_omega.clamp(-1 + eps, 1 - eps)
    omega = torch.acos(cos_omega)
    scale = omega / omega.sin().clamp(min=eps)
    return scale * (target - x * cos_omega)


def exp_map(x: torch.Tensor, delta: torch.Tensor, eps: float = 1e-6):
    """move from x along tangent vector delta, staying on the sphere."""
    delta_norm = delta.norm(dim=-1, keepdim=True).clamp(min=eps)
    return (x * torch.cos(delta_norm)
            + (delta / delta_norm) * torch.sin(delta_norm))


def sphere_velocity_exact(
    x: torch.Tensor, E: torch.Tensor, p: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """expected log-map velocity v = Σ_k p_k · log_x(e_k) on the sphere.

    x: (B, L, d) current sphere points. E: (V, d) unit token embeddings.
    p: (B, L, V) predicted token probabilities. ported from s-flm's exact
    velocity (sfm_compute_velocity).
    """
    cos_omega = torch.einsum('bld,vd->blv', x, E).clamp(-1 + eps, 1 - eps)
    omega = torch.acos(cos_omega)
    scale = omega / omega.sin().clamp(min=eps)
    p_scale = p * scale  # (B, L, V)
    term1 = torch.einsum('blv,vd->bld', p_scale, E)
    term2 = x * (p_scale * cos_omega).sum(dim=-1, keepdim=True)
    return term1 - term2


# -- augmentation utilities --

def expand_mask_to_augmented(
    mask: torch.Tensor, expansion_factor: int
) -> torch.Tensor:
    """expand per-token mask (B, L) to (B, L * expansion_factor)."""
    return mask.repeat_interleave(expansion_factor, dim=1)


def anchor_positions(seq_len: int, expansion_factor: int) -> torch.Tensor:
    """indices of anchor positions in the augmented sequence."""
    return torch.arange(seq_len) * expansion_factor


def branch_positions(
    seq_len: int, expansion_factor: int
) -> torch.Tensor:
    """indices of branch positions in the augmented sequence."""
    aug_len = seq_len * expansion_factor
    all_pos = torch.arange(aug_len)
    anchors = anchor_positions(seq_len, expansion_factor)
    mask = torch.ones(aug_len, dtype=torch.bool)
    mask[anchors] = False
    return all_pos[mask]


# -- token extraction from augmented probabilities --

def extract_anchor_logits(
    logits: torch.Tensor, seq_len: int, expansion_factor: int
) -> torch.Tensor:
    """logits at anchor positions: (B, L_aug, V) -> (B, L, V)."""
    idx = anchor_positions(seq_len, expansion_factor).to(logits.device)
    return logits[:, idx, :]


def extract_branch_logits(
    logits: torch.Tensor, seq_len: int, expansion_factor: int
) -> torch.Tensor:
    """logits at branch positions: (B, L_aug, V) -> (B, L*(ef-1), V)."""
    idx = branch_positions(seq_len, expansion_factor).to(logits.device)
    return logits[:, idx, :]


# -- evaluation --

@torch.no_grad()
def compute_perplexity_augmented(
    model,
    x0: torch.Tensor,
    num_steps: int = 50,
) -> float:
    """elbo-based perplexity estimate in augmented space.

    monte carlo estimate of NLL ≈ (1/T) Σ_i -(target*log f).sum(-1) over a
    uniform time grid; perplexity = exp(NLL).
    """
    B, L = x0.shape
    device = x0.device
    total_nll = 0.0

    tau_grid = build_tau_grid(num_steps, device)[1:]  # skip t=0
    for tau in tau_grid:
        t = model._tau_to_t(tau.expand(B))
        x_t, target = model.corrupt_augmented(x0, t)
        log_f = model.forward(x_t, tau.expand(B))
        nll = -(target * log_f).sum(dim=-1)
        # only count anchor positions for perplexity
        anchor_idx = anchor_positions(L, model.augmentation.expansion_factor)
        anchor_idx = anchor_idx.to(device)
        anchor_nll = nll[:, anchor_idx].mean()
        total_nll += anchor_nll.item()

    avg_nll = total_nll / num_steps
    return math.exp(avg_nll)


# -- logging --

def log_augmentation_info(augmentation, logger=None):
    """log augmentation config for debugging."""
    info = {
        'num_branches': augmentation.num_branches,
        'expansion_factor': augmentation.expansion_factor,
        'latent_noise': augmentation.latent_noise,
        'branch_target': augmentation.branch_target,
    }
    if logger is not None:
        logger.log_hyperparams(info)
    return info


# -- data loading wrapper --

def get_dataloaders(config, tokenizer):
    """wrap flm's dataloader factory (same integer-token data format)."""
    from flm.dataloader import get_dataloaders as flm_get_dataloaders
    return flm_get_dataloaders(config, tokenizer=tokenizer)

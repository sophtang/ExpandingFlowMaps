"""
EFlow and EFM for molecular graph generation.

Per-node local time:
  - Each node i has insertion time τ_i from schedule CDF^{-1}(U_i)
  - At global time t:
      active_i = (τ_i <= t) & node_mask_i
      local_time_i = ((t - τ_i) / (1 - τ_i)).clamp(0,1)
      noise_level σ_i = 1 - local_time_i
  - Node corruption: Gumbel-Softmax on atom type simplex
  - Edge corruption: Gumbel-Softmax on bond type simplex
  - Compaction: active nodes moved to positions 0..K-1 (FlexMDM-style)

Training:
  - GraphFlowMatching:  Standard flow matching (teacher, endpoint reconstruction CE)
  - EFMGraph: Flow map via PSD self-distillation (student, few-step gen)

Sampling:
  - Contiguous left-to-right node activation (matching compacted training)
  - Multi-step Euler / stochastic flow map
  - One-step D_{0→1} flow map (student)
"""

import collections
import math
import os
import re
import warnings
from dataclasses import dataclass
from typing import Optional

import hydra
import lightning as L
import numpy as np
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchmetrics import MeanMetric

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

from graphs.defog.transformer_model import GraphTransformer, timestep_embedding
from graphs.defog.utils import PlaceHolder as _DeFoG_PlaceHolder
from eflow.augmentation import build_insertion_schedule
from flm import utils as flm_utils
from flm.models.ema import ExponentialMovingAverage
from torch.nn import LayerNorm

from adaptive_kl import adaptive_kl_weight


# Bond / atom dictionaries for RDKit conversion

bond_dict = [
    None,
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_VALENCY = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}


# PlaceHolder (lightweight, DeFoG-compatible)

class PlaceHolder:
    """Minimal container for (X, E, y) graph data."""

    def __init__(self, X, E, y):
        self.X = X
        self.E = E
        self.y = y

    def type_as(self, x: Tensor):
        self.X = self.X.type_as(x)
        self.E = self.E.type_as(x)
        self.y = self.y.type_as(x)
        return self

    def mask(self, node_mask, collapse=False):
        x_mask = node_mask.unsqueeze(-1)
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        if collapse:
            self.X = torch.argmax(self.X, dim=-1)
            self.E = torch.argmax(self.E, dim=-1)
            self.X[node_mask == 0] = -1
            self.E[(e_mask1 * e_mask2).squeeze(-1) == 0] = -1
        else:
            self.X = self.X * x_mask
            self.E = self.E * e_mask1 * e_mask2
        return self


# RRWP + Cycle features (same as DMFM)

class RRWPFeatures:
    """Relative Random Walk Probabilities (B, n, n, k)."""

    def __init__(self, k: int = 12, normalize: bool = True):
        self.k = k
        self.normalize = normalize

    def __call__(self, E_adj: Tensor, k: int | None = None) -> Tensor:
        k = k or self.k
        bs, n, _ = E_adj.shape
        if self.normalize:
            degree = torch.zeros(bs, n, n, device=E_adj.device)
            row_sum = E_adj.sum(dim=-1).float()
            to_fill = 1.0 / row_sum.clamp(min=1e-12)
            to_fill[row_sum == 0] = 0
            degree = torch.diagonal_scatter(degree, to_fill, dim1=1, dim2=2)
            E_adj = degree @ E_adj

        eye = torch.eye(n, device=E_adj.device).unsqueeze(0).expand(bs, -1, -1)
        rrwp_list = [eye]
        for _ in range(k - 1):
            rrwp_list.append(rrwp_list[-1] @ E_adj)
        return torch.stack(rrwp_list, dim=-1)


class NodeCycleFeatures:
    """Cycle counts (k=3,4,5 per node; k=3,4,5,6 per graph)."""

    def __call__(self, adj: Tensor):
        k1 = adj.float()
        d = adj.sum(dim=-1)
        k2 = k1 @ adj
        k3 = k2 @ adj
        k4 = k3 @ adj
        k5 = k4 @ adj
        k6 = k5 @ adj

        diag3 = torch.diagonal(k3, dim1=-2, dim2=-1)
        k3x = (diag3 / 2).unsqueeze(-1)
        k3y = (diag3.sum(-1) / 6).unsqueeze(-1)

        diag4 = torch.diagonal(k4, dim1=-2, dim2=-1)
        c4 = diag4 - d * (d - 1) - (adj @ d.unsqueeze(-1)).squeeze(-1)
        k4x = (c4 / 2).unsqueeze(-1)
        k4y = (c4.sum(-1) / 8).unsqueeze(-1)

        diag5 = torch.diagonal(k5, dim1=-2, dim2=-1)
        tri = diag3
        c5 = diag5 - 2 * tri * d - (adj @ tri.unsqueeze(-1)).squeeze(-1) + tri
        k5x = (c5 / 2).unsqueeze(-1)
        k5y = (c5.sum(-1) / 10).unsqueeze(-1)

        def btrace(M):
            return torch.diagonal(M, dim1=-2, dim2=-1).sum(-1)

        t1 = btrace(k6)
        t2 = btrace(k3 ** 2)
        t3 = (adj * k2.pow(2)).sum(dim=[-2, -1])
        d2 = torch.diagonal(k2, dim1=-2, dim2=-1)
        d4 = torch.diagonal(k4, dim1=-2, dim2=-1)
        t4 = (d2 * d4).sum(-1)
        t5 = btrace(k4)
        t6 = btrace(k3)
        t7 = d2.pow(3).sum(-1)
        t8 = k3.sum(dim=[-2, -1])
        t9 = d2.pow(2).sum(-1)
        t10 = btrace(k2)
        k6y = ((t1 - 3*t2 + 9*t3 - 6*t4 + 6*t5 - 4*t6
                + 4*t7 + 3*t8 - 12*t9 + 4*t10) / 12).unsqueeze(-1)

        x_cycles = torch.cat([k3x, k4x, k5x], dim=-1)
        y_cycles = torch.cat([k3y, k4y, k5y, k6y], dim=-1)
        x_cycles = (x_cycles / 10).clamp(max=1)
        y_cycles = (y_cycles / 10).clamp(max=1)
        return x_cycles, y_cycles


# Gumbel-Softmax utilities

def gumbel_noise(shape, device, eps=1e-10):
    u = torch.rand(shape, device=device).clamp(min=eps, max=1 - eps)
    return -torch.log(-torch.log(u))


def temperature_schedule(t, max_temp=10.0, decay=1.0):
    return max_temp * torch.exp(-decay * t)


def stopgrad(x):
    return x.detach()


def _sample_insertion_times_from_schedule(shape, device, schedule):
    """Sample per-node insertion times from a FlexMDM Schedule.

    Replaces the old string-based local sampler so we can use the same
    schedule object (with rate_scale_factor) at training and sampling.
    """
    tau = schedule.sample(shape, device=device)
    eps = 1e-6
    return tau.clamp(eps, 1 - eps)


def compute_graph_noise_levels_at_time(t, insertion_times, node_mask,
                                       eps=1e-6):
    """Compute per-node noise levels at arbitrary global time t.

    Args:
        t: (B,) global time
        insertion_times: (B, n) per-node insertion times
        node_mask: (B, n) bool

    Returns:
        noise_levels: (B, n) per-node sigma_i = 1 - local_time_i
        active_mask: (B, n) bool
    """
    t_exp = t[:, None]
    denom = (1.0 - insertion_times).clamp(min=eps)
    local_times = ((t_exp - insertion_times) / denom).clamp(0.0, 1.0)
    active = node_mask & (t_exp >= insertion_times)
    local_times = local_times * active.float()
    noise_levels = 1.0 - local_times
    return noise_levels, active


def _warp_time_grid(num_steps, device, warp="uniform", sigma_min=1e-3):
    """euler sampler time grid over [0, 1] with num_steps+1 points.

    'uniform' = linspace. 'geometric' spaces points geometrically in
    sigma=1-t (t_i = 1 - sigma_min**(i/N)), so the flow-update coefficient
    dt/(1-t) stays ~constant instead of blowing up as t->1. that gives
    late-inserted coordinates (born near insert_end) enough denoising steps
    in the singular tail. same point count as uniform, so the sampler loop is
    unchanged; sigma_min sets how close the last step lands to t=1.
    """
    if warp == "geometric":
        i = torch.arange(num_steps + 1, device=device, dtype=torch.float32)
        return 1.0 - sigma_min ** (i / num_steps)
    return torch.linspace(0.0, 1.0, num_steps + 1, device=device)


def _target_guide(pred, omega):
    """DeFoG-style target guidance for the continuous flow (sampling only).

    sharpens a per-category prediction toward its own argmax by fraction omega
    before it is used as the euler flow target -- the continuous analogue of
    DeFoG's R_tg rate, which injects omega-scaled transition mass into the
    predicted clean category so the trajectory commits to it decisively instead
    of lingering in blurry simplex states that argmax badly. omega=0 is a no-op;
    omega=1 targets the hard argmax. convex combo, so it stays on the simplex.
    """
    if omega <= 0.0:
        return pred
    hard = F.one_hot(pred.argmax(-1), pred.shape[-1]).to(pred.dtype)
    return (1.0 - omega) * pred + omega * hard


# Augmented state dataclass

@dataclass
class GraphAugmentedState:
    """Result of per-node linear interpolant at global time t."""
    X_s: Tensor               # (B, n, Cx) corrupted node features
    E_s: Tensor               # (B, n, n, Ce) corrupted edge features
    target_X: Tensor           # (B, n, Cx) one-hot node targets
    target_E: Tensor           # (B, n, n, Ce) one-hot edge targets
    active_node_mask: Tensor   # (B, n) bool -- nodes being generated
    active_edge_mask: Tensor   # (B, n, n) bool -- edges between active nodes
    node_noise_levels: Tensor  # (B, n) sigma_i = 1 - local_time_i
    insertion_times: Tensor    # (B, n) per-node insertion times
    node_local_times: Tensor   # (B, n) per-node local times
    node_mask: Tensor          # (B, n) bool -- real nodes (possibly compacted)
    gap_counts: Tensor         # (B, n+1) per-gap count of inactive-real
                                # nodes (FlexMDM-style, original ordering)
    lengths: Tensor            # (B,) number of active nodes per sample
    interval_gap_counts: Optional[Tensor] = None
    # (B, n+1) per-gap count of nodes inserted in (t, t_target] -- the
    # realized two-time interval count mu_i(s,t) of the off-diagonal
    # insertion loss. None unless t_target is passed to the interpolant.


# Per-Node Gumbel-Softmax Interpolant (with compaction)

class GraphPerNodeInterpolant:
    """Per-node insertion with Gumbel-Softmax corruption.

    Each node i has insertion time tau_i from schedule CDF^{-1}(U_i).
    At global time t:
      - active_i = (tau_i <= t) & node_mask_i
      - local_time_i = ((t - tau_i) / (1 - tau_i)).clamp(0,1)
      - temp_i = max_temp * exp(-decay * local_time_i)
      - For active: X_s[i] = softmax((X1_oh[i] + gumbel) / temp_i)
      - For inactive: X_s[i] = uniform(V)
      - Edge (i,j) is active if both i,j are active

    With compact=True, active nodes are moved to positions 0..K-1
    via stable argsort (FlexMDM-style), matching contiguous activation
    during sampling.
    """

    def __init__(self, insertion_schedule, num_node_classes,
                 num_edge_classes, compact=True, noise_scale=1.0,
                 fixed_length_fraction=0.0):
        # ``insertion_schedule`` is a FlexMDM Schedule object, not a
        # string — it provides .sample / .inv / .rate_scale_factor.
        self.insertion_schedule = insertion_schedule
        self.num_node_classes = num_node_classes
        self.num_edge_classes = num_edge_classes
        self.compact = compact
        # Latents live in R^V and are denoised toward categorical one-hots.
        self.noise_scale = noise_scale
        # fixed-length mixing: for a per-sample bernoulli fraction, set every
        # tau~0 so all real nodes are present from t~0 and nothing is inserted
        # (the pure-denoise corruption). keeps the denoiser marginal broad.
        self.fixed_length_fraction = float(fixed_length_fraction)

    def sample_interpolant(self, t, X, E, node_mask, t_target=None):
        """Per-node linear interpolation corruption at global time t.

        Args:
            t: (B,) global time
            X: (B, n) integer node types
            E: (B, n, n) integer edge types
            node_mask: (B, n) bool
            t_target: (B,) optional second time > t. When given, also return
                the realized two-time interval count mu_i(t, t_target): the
                per-gap number of nodes whose insertion time falls in
                (t, t_target]. Used by the off-diagonal insertion loss.

        Returns:
            GraphAugmentedState
        """
        B, n = X.shape
        device = X.device
        eps = 1e-6
        Cx = self.num_node_classes
        Ce = self.num_edge_classes

        X1_oh = F.one_hot(X, Cx).float()
        E1_oh = F.one_hot(E, Ce).float()

        # Sample per-node insertion times from FlexMDM schedule.
        insertion_times = _sample_insertion_times_from_schedule(
            (B, n), device, self.insertion_schedule)
        # Non-real nodes never activate
        insertion_times = torch.where(
            node_mask, insertion_times,
            torch.full_like(insertion_times, 2.0))

        # fixed-length mixing: for a per-sample bernoulli fraction, force all
        # real nodes to tau~eps (present from t~0, no insertion). gap_counts
        # collapse to 0 there, so the head learns "insert nothing" (consistent
        # -- they're already full). feeds the broad joint-denoise signal.
        if self.fixed_length_fraction > 0.0:
            fixed_len = (torch.rand(B, 1, device=device)
                         < self.fixed_length_fraction)
            insertion_times = torch.where(
                fixed_len & node_mask,
                torch.full_like(insertion_times, eps),
                insertion_times)

        # Active nodes at time t
        t_exp = t[:, None]
        active_nodes = node_mask & (t_exp >= insertion_times)

        # Before compaction, bin inactive nodes by the number of active nodes to their left.
        mask_inactive_real = node_mask & ~active_nodes
        gap_idx = (torch.cumsum(active_nodes.long(), dim=1)
                   - active_nodes.long())
        gap_counts = torch.zeros(B, n + 1, dtype=torch.long, device=device)
        gap_counts.scatter_add_(1, gap_idx, mask_inactive_real.long())
        lengths = active_nodes.long().sum(dim=1)

        # Two-time interval count mu_i(t, t_target): nodes not yet active at
        # t but inserted by t_target, binned into the SAME gaps (defined by
        # the active set at t). Computed pre-compaction, like gap_counts.
        interval_gap_counts = None
        if t_target is not None:
            inserted_by_target = (mask_inactive_real
                                  & (insertion_times <= t_target[:, None]))
            interval_gap_counts = torch.zeros(
                B, n + 1, dtype=torch.long, device=device)
            interval_gap_counts.scatter_add_(
                1, gap_idx, inserted_by_target.long())

        # Per-node local times and noise levels
        denom = (1.0 - insertion_times).clamp(min=eps)
        local_times = ((t_exp - insertion_times) / denom).clamp(0.0, 1.0)
        local_times = local_times * active_nodes.float()
        noise_levels = 1.0 - local_times

        # Node corruption: Gaussian-latent linear interpolant
        # X_s = local_t * onehot(x1) + (1 - local_t) * z, where z is
        # Gaussian noise.
        # Inactive positions (local_t = 0) hold pure noise z.
        z_X = self.noise_scale * torch.randn_like(X1_oh)
        lt_x = local_times.unsqueeze(-1)  # (B, n, 1)
        X_s = lt_x * X1_oh + (1.0 - lt_x) * z_X
        # Padding (non-real) positions zeroed for transformer mask.
        X_s = X_s * node_mask.unsqueeze(-1).float()

        # Active edges (both endpoints active, excluding diagonal)
        active_edges = active_nodes.unsqueeze(2) & active_nodes.unsqueeze(1)
        diag = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
        active_edges = active_edges & ~diag

        # Per-edge local time (min of endpoint local times)
        edge_local = torch.min(
            local_times.unsqueeze(2), local_times.unsqueeze(1))

        # Edge corruption: symmetric Gaussian-latent interpolant
        # Sample z_E and symmetrize so E_s remains symmetric across
        # the linear interpolation.
        z_E = self.noise_scale * torch.randn_like(E1_oh)
        z_E = (z_E + z_E.transpose(1, 2)) / 2
        lt_e = edge_local.unsqueeze(-1)  # (B, n, n, 1)
        E_s = lt_e * E1_oh + (1.0 - lt_e) * z_E
        E_s = (E_s + E_s.transpose(1, 2)) / 2
        E_s = E_s * (~diag).unsqueeze(-1).float()

        # Masked targets
        e_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).unsqueeze(-1).float()
        X1_oh = X1_oh * node_mask.unsqueeze(-1).float()
        E1_oh = E1_oh * e_mask

        # Compaction: move active nodes to positions 0..K-1
        node_mask_out = node_mask
        if self.compact:
            sort_key = (~active_nodes).long()  # 0=active, 1=inactive
            sort_idx = sort_key.argsort(dim=1, stable=True)

            # Reorder node tensors (dim=1)
            idx_x = sort_idx.unsqueeze(-1).expand(-1, -1, Cx)
            X_s = X_s.gather(1, idx_x)
            X1_oh = X1_oh.gather(1, idx_x)

            # Reorder edge tensors (dim=1 rows, then dim=2 cols)
            row_idx = sort_idx.unsqueeze(2).unsqueeze(3).expand(
                -1, -1, n, Ce)
            col_idx = sort_idx.unsqueeze(1).unsqueeze(3).expand(
                -1, n, -1, Ce)
            E_s = E_s.gather(1, row_idx).gather(2, col_idx)
            E1_oh = E1_oh.gather(1, row_idx).gather(2, col_idx)

            # Reorder 1D node tensors
            active_nodes = active_nodes.gather(1, sort_idx)
            noise_levels = noise_levels.gather(1, sort_idx)
            insertion_times = insertion_times.gather(1, sort_idx)
            local_times = local_times.gather(1, sort_idx)
            node_mask_out = node_mask.gather(1, sort_idx)

            # Reorder 2D edge mask
            row_idx2 = sort_idx.unsqueeze(2).expand(-1, -1, n)
            col_idx2 = sort_idx.unsqueeze(1).expand(-1, n, -1)
            active_edges = active_edges.gather(
                1, row_idx2).gather(2, col_idx2)

            # Re-symmetrize after compaction gather
            diag_c = torch.eye(
                n, device=device, dtype=torch.bool).unsqueeze(0)
            E_s = (E_s + E_s.transpose(1, 2)) / 2
            E_s = E_s * (~diag_c).unsqueeze(-1).float()
            E1_oh = (E1_oh + E1_oh.transpose(1, 2)) / 2
            E1_oh = E1_oh * (~diag_c).unsqueeze(-1).float()

            # Re-apply masks with compacted layout
            x_mask_c = node_mask_out.unsqueeze(-1).float()
            e_mask_c = (node_mask_out.unsqueeze(2)
                        * node_mask_out.unsqueeze(1)).unsqueeze(-1).float()
            X_s = X_s * x_mask_c
            E_s = E_s * e_mask_c
            X1_oh = X1_oh * x_mask_c
            E1_oh = E1_oh * e_mask_c

        return GraphAugmentedState(
            X_s=X_s, E_s=E_s,
            target_X=X1_oh, target_E=E1_oh,
            active_node_mask=active_nodes,
            active_edge_mask=active_edges,
            node_noise_levels=noise_levels,
            insertion_times=insertion_times,
            node_local_times=local_times,
            node_mask=node_mask_out,
            gap_counts=gap_counts,
            lengths=lengths,
            interval_gap_counts=interval_gap_counts,
        )


# GraphInsertionHead — learned per-node insertion prediction

class GraphInsertionHead(nn.Module):
    """Predicts FlexMDM per-gap expected insertion counts (B, n+1).

    Hidden i predicts the expected count in the gap immediately before node i.
    A separate time-conditioned scalar predicts the trailing gap.
    During sampling: ``len_rate = expected_gaps * rate_scale_factor(t)``
    and ``ext ~ Poisson(len_rate * dt)`` gives per-gap insertion counts.
    """

    def __init__(self, dx: int, time_dim: int = 256,
                 init_gap_rate: float | None = None):
        super().__init__()
        # Sinusoidal time embedding (FlexMDM-style: rich frequency
        # decomposition + 2-layer MLP). Replaces the prior raw-scalar
        # path that collapsed the head to a t-independent constant.
        self.freq_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, dx),
            nn.SiLU(),
            nn.Linear(dx, 2 * dx),
        )
        self.norm = LayerNorm(dx)
        self.mlp = nn.Sequential(
            nn.Linear(dx, dx),
            nn.GELU(),
            nn.Linear(dx, 1),
        )
        # Trailing gap (after the last active node): predicted from
        # time alone, as in the language model's insertion head.
        self.trailing = nn.Sequential(
            nn.Linear(time_dim, dx),
            nn.SiLU(),
            nn.Linear(dx, 1),
        )
        # bias every gap toward a constant prior rate: zero the final
        # projection so each gap starts at softplus(b0)=init_gap_rate instead
        # of positional noise the sparse-target elbo then collapses to ~0.
        if init_gap_rate is not None:
            b0 = math.log(math.expm1(float(init_gap_rate)))  # inv-softplus
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.constant_(self.mlp[-1].bias, b0)
            nn.init.zeros_(self.trailing[-1].weight)
            nn.init.constant_(self.trailing[-1].bias, b0)

    @staticmethod
    def _sinusoidal_embedding(t: torch.Tensor, dim: int,
                              max_period: float = 10000.0) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32,
                           device=t.device) / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, hidden_X: torch.Tensor,
                t: torch.Tensor,
                return_logits: bool = False) -> torch.Tensor:
        """Predict per-gap expected insertion counts.

        Args:
            hidden_X: (B, n, dx) hidden node features from transformer
            t: (B,) global time
            return_logits: skip the softplus and return raw values, for
                'distribution' mode where the head is softmaxed over gaps
                instead.

        Returns:
            (B, n+1) softplus-positive expected counts per gap.
        """
        h = hidden_X.float()
        B, n, _ = h.shape
        t_freq = self._sinusoidal_embedding(t, self.freq_dim)  # (B, time_dim)
        t_emb = self.time_mlp(t_freq)                          # (B, 2*dx)
        shift, scale = t_emb[:, None].chunk(2, dim=2)
        h = self.norm(h) * (1 + scale) + shift
        gap_left = self.mlp(h).squeeze(-1)                     # (B, n)
        trailing = self.trailing(t_freq)                       # (B, 1)
        rates = torch.cat([gap_left, trailing], dim=1)         # (B, n+1)
        if return_logits:
            return rates.to(hidden_X.dtype)
        return F.softplus(rates).to(hidden_X.dtype)


# Shared graph model

class GraphModel(L.LightningModule):
    """Shared graph augmentation, loss aggregation, and contiguous sampling.

    Subclasses implement loss() and generate_samples().
    """

    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters(ignore=[])
        self.config = config

        ac = config.algo
        mc = config.model

        # Dataset info
        self.num_atom_types = ac.num_atom_types
        self.num_edge_types = ac.num_edge_types
        self.num_node_classes = self.num_atom_types + 1   # +1 "no-atom"
        self.num_edge_classes = self.num_edge_types       # 0 = "no-bond"
        self.max_n_nodes = ac.max_n_nodes
        self.atom_decoder = list(ac.atom_decoder)

        # Node-count distribution
        nd = torch.tensor(list(ac.node_dist), dtype=torch.float)
        self.register_buffer("node_dist", nd)

        # Extra features
        self.rrwp = RRWPFeatures(k=mc.rrwp_steps)
        self.cycle_features = NodeCycleFeatures()

        # Per-node insertion schedule (FlexMDM Schedule object)
        ins_sched = getattr(ac, "insertion_schedule", "cosine")
        self.use_insertion = ins_sched.lower() != "none"
        self.insertion_schedule_type = ins_sched

        if self.use_insertion:
            self.insertion_schedule = build_insertion_schedule(
                schedule_type=ins_sched,
                insert_end=getattr(ac, "insert_end", 1.0),
                min_val=getattr(ac, "schedule_min", 1e-4),
                max_val=getattr(ac, "schedule_max", 1.0),
                exp=getattr(ac, "schedule_exp", 0.5),
            )
        else:
            self.insertion_schedule = None

        # Per-node interpolant params
        self.max_temp = ac.max_temp
        self.decay = ac.decay
        self.flow_temp = ac.flow_temp
        self.label_smoothing = getattr(ac, "label_smoothing", 0.0)
        self.lambda_E = ac.lambda_E
        # Gaussian-latent prior std. Latents live in
        # R^V (R^Cx for nodes, R^Ce for edges) and are denoised toward
        # the categorical onehot via a flow ODE.
        self.noise_scale = float(getattr(ac, "noise_scale", 1.0))

        # Per-node interpolant with compaction
        if self.use_insertion:
            self.per_node_interpolant = GraphPerNodeInterpolant(
                insertion_schedule=self.insertion_schedule,
                num_node_classes=self.num_node_classes,
                num_edge_classes=self.num_edge_classes,
                compact=getattr(ac, "compact_augmentation", True),
                noise_scale=self.noise_scale,
                fixed_length_fraction=getattr(
                    ac, "fixed_length_fraction", 0.0),
            )
        else:
            self.per_node_interpolant = None

        # GraphTransformer backbone
        extra_x = 1 if self.use_insertion else 0
        extra_e = 1 if self.use_insertion else 0
        input_dims = {
            "X": self.num_node_classes + mc.rrwp_steps + 3 + extra_x,
            "E": self.num_edge_classes + mc.rrwp_steps + extra_e,
            "y": 1 + 4 + 1,   # n_norm + y_cycles + time_cond
        }
        output_dims = {"X": self.num_node_classes,
                       "E": self.num_edge_classes, "y": 0}
        hidden_dims = {
            "dx": mc.dx, "de": mc.de, "dy": mc.dy,
            "n_head": mc.n_heads,
            "dim_ffX": mc.dim_ffX, "dim_ffE": mc.dim_ffE,
            "dim_ffy": getattr(mc, "dim_ffy", 128),
        }
        hidden_mlp_dims = {
            "X": getattr(mc, "mlp_X", 256),
            "E": getattr(mc, "mlp_E", 128),
            "y": getattr(mc, "mlp_y", 128),
        }

        self.model = GraphTransformer(
            n_layers=mc.n_layers,
            input_dims=input_dims,
            hidden_mlp_dims=hidden_mlp_dims,
            hidden_dims=hidden_dims,
            output_dims=output_dims,
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
        )

        # EMA
        if config.training.ema > 0:
            self.ema = ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)
        else:
            self.ema = None

        # Learned node insertion head (must be before EMA)
        self.learned_insertion = getattr(ac, "learned_insertion", False)
        self.insertion_loss_weight = getattr(
            ac, "insertion_loss_weight", 1.0)
        # when true, detach trunk features before the insertion head so its
        # loss can't reshape the fold-relevant hidden states (head learns
        # placement from frozen-quality features)
        self.stop_insertion_head_gradient = getattr(
            ac, "stop_insertion_head_gradient", False)
        # upweight the rare nonzero-count gaps in the insertion elbo so the sea
        # of zero targets can't drag the head's rate to ~0 everywhere.
        self.insertion_loss_pos_weight = float(getattr(
            ac, "insertion_loss_pos_weight", 1.0))
        # Scale the remaining count by the conditional CDF increment for the off-diagonal loss.
        self.two_time_insertion = getattr(ac, "two_time_insertion", False)
        self.insertion_offdiag_weight = float(getattr(
            ac, "insertion_offdiag_weight", 1.0))
        # Supervise the sum alongside the per-gap mean.
        self.insertion_total_weight = float(getattr(
            ac, "insertion_total_weight", 0.0))
        # Clamp diagonal loss weights near the insertion hazard singularity.
        self.insertion_weight_clamp = float(getattr(
            ac, "insertion_weight_clamp", 0.0))
        # The rate and integrated heads predict counts. The distribution head predicts gap probabilities.
        self.insertion_head_mode = str(getattr(
            ac, "insertion_head_mode", "rate"))
        assert self.insertion_head_mode in (
            "rate", "integrated", "distribution"), \
            f"unknown insertion_head_mode {self.insertion_head_mode}"
        if self.learned_insertion and self.use_insertion:
            self.insertion_head = GraphInsertionHead(
                dx=mc.dx,
                init_gap_rate=getattr(ac, "insertion_head_init_rate", None))
        else:
            self.insertion_head = None

        # Re-create EMA with insertion head params included
        if self.insertion_head is not None and config.training.ema > 0:
            self.ema = ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)

        # Time reparameterization LUTs
        K_lut = max(self.num_node_classes, self.num_edge_classes)
        self.lut_a2g, self.lut_g2a = flm_utils.build_luts(K=K_lut)

        # Training params
        self.lr = config.optim.lr
        self.t_min = getattr(ac, "t_min", 0.0)
        self.t_max = getattr(ac, "t_max", 1.0)
        self.antithetic_sampling = config.training.antithetic_sampling
        self.sampling_eps = getattr(config.training, "sampling_eps", 1e-3)

        # Checkpoint resumption
        self._is_resuming = False
        self._pending_ema_state = None

        # Training SMILES (for novelty/FCD)
        self.train_smiles: list[str] = []

    def _get_parameters(self):
        params = list(self.model.parameters())
        if getattr(self, 'insertion_head', None) is not None:
            params += list(self.insertion_head.parameters())
        return params

    # Time reparameterization

    def _tau_to_t(self, tau):
        return flm_utils.alpha_to_gamma(tau, self.lut_a2g)

    def _t_to_tau(self, t):
        return flm_utils.gamma_to_alpha(t, self.lut_g2a)

    def _sample_t(self, n, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        _eps = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps = (_eps / n + offset) % 1
            _eps = _eps[torch.randperm(n, device=self.device)]
        return (t_max - t_min) * _eps + t_min

    def _sample_multi_t(self, n, num_per_sample, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        _eps = torch.rand(n * num_per_sample, device=self.device)
        if self.antithetic_sampling:
            total = n * num_per_sample
            offset = torch.arange(total, device=self.device) / total
            _eps = (_eps / total + offset) % 1
            _eps = _eps[torch.randperm(total, device=self.device)]
        t_all = (t_max - t_min) * _eps + t_min
        t_all = t_all.view(n, num_per_sample)
        t_sorted, _ = torch.sort(t_all, dim=-1)
        return [t_sorted[:, i] for i in range(num_per_sample)]

    # Extra features

    def compute_extra_features(self, X_t, E_t, node_mask,
                                node_noise_levels=None):
        """RRWP + cycle features from the current noisy graph state.

        E_t is now a Gaussian-mixed latent (lives in R^Ce, not the
        simplex), so we softmax-project it before computing adjacency
        so RRWP / cycle counts operate on a valid edge probability.
        """
        adj = E_t.softmax(dim=-1)[..., 1:].sum(dim=-1).float()
        rrwp_feat = self.rrwp(adj)
        diag_idx = torch.arange(rrwp_feat.shape[1], device=rrwp_feat.device)
        rrwp_node = rrwp_feat[:, diag_idx, diag_idx, :]
        rrwp_edge = rrwp_feat

        x_cycles, y_cycles = self.cycle_features(
            adj * node_mask.unsqueeze(1) * node_mask.unsqueeze(2))
        x_cycles = x_cycles * node_mask.unsqueeze(-1)

        n_norm = (node_mask.sum(dim=1, keepdim=True).float()
                  / self.max_n_nodes)
        extra_X = torch.cat([rrwp_node, x_cycles], dim=-1)
        extra_E = rrwp_edge
        extra_y = torch.cat([n_norm, y_cycles], dim=-1)

        if self.use_insertion and node_noise_levels is not None:
            extra_X = torch.cat(
                [extra_X, node_noise_levels.unsqueeze(-1)], dim=-1)
            edge_nl = torch.max(
                node_noise_levels.unsqueeze(2),
                node_noise_levels.unsqueeze(1)).unsqueeze(-1)
            extra_E = torch.cat([extra_E, edge_nl], dim=-1)

        return extra_X, extra_E, extra_y

    # Network forward

    def forward_net(self, X_state, E_state, s, t, node_mask,
                    node_noise_levels=None, return_hidden=False):
        """Run GraphTransformer.  Returns (X_logits, E_logits).

        When return_hidden=True, also return hidden node features
        before the output MLP (for InsertionHead).
        """
        extra_X, extra_E, extra_y = self.compute_extra_features(
            X_state, E_state, node_mask, node_noise_levels)
        X_in = torch.cat([X_state, extra_X], dim=-1).float()
        E_in = torch.cat([E_state, extra_E], dim=-1).float()
        t_cond = ((s + t) / 2.0).unsqueeze(-1)
        y_in = torch.cat([extra_y, t_cond], dim=-1).float()

        if return_hidden:
            # Manual forward to capture hidden states before output MLP
            model = self.model
            diag_mask = torch.eye(X_in.shape[1])
            diag_mask = ~diag_mask.type_as(E_in).bool()
            diag_mask = diag_mask.unsqueeze(0).unsqueeze(-1).expand(
                X_in.shape[0], -1, -1, -1)
            X_to_out = X_in[..., :model.out_dim_X]
            E_to_out = E_in[..., :model.out_dim_E]
            new_E = model.mlp_in_E(E_in)
            new_E = (new_E + new_E.transpose(1, 2)) / 2
            time_emb = timestep_embedding(y_in[:, -1].unsqueeze(-1), 64)
            y_full = torch.hstack([y_in, time_emb])
            after_in = _DeFoG_PlaceHolder(
                X=model.mlp_in_X(X_in), E=new_E,
                y=model.mlp_in_y(y_full)).mask(node_mask)
            hX, hE, hy = after_in.X, after_in.E, after_in.y
            for layer in model.tf_layers:
                hX, hE, hy = layer(hX, hE, hy, node_mask)
            hidden_X = hX  # (B, n, dx) — pre-output hidden states
            X_out = model.mlp_out_X(hX) + X_to_out
            E_out = (model.mlp_out_E(hE) + E_to_out) * diag_mask
            E_out = 0.5 * (E_out + E_out.transpose(1, 2))
            result = _DeFoG_PlaceHolder(
                X=X_out, E=E_out, y=torch.zeros_like(hy[:, :0])).mask(
                node_mask)
            return result.X, result.E, hidden_X

        out = self.model(X_in, E_in, y_in, node_mask)
        return out.X, out.E

    def forward_net_ema(self, *args, **kwargs):
        """Forward through model with EMA weights."""
        assert self.ema is not None
        self.ema.store(self._get_parameters())
        self.ema.copy_to(self._get_parameters())
        try:
            with torch.no_grad():
                self.model.eval()
                out = self.forward_net(*args, **kwargs)
            return out
        finally:
            self.ema.restore(self._get_parameters())
            self.model.train()

    # Temperature helpers

    def temperature(self, t):
        return temperature_schedule(t, self.max_temp, self.decay)

    # Linear interpolant (non-insertion mode)

    def interpolate_zs(self, X1_oh, E1_oh, s, node_mask):
        """Corrupt clean one-hot (X1, E1) to noisy (X_s, E_s) at time s.

        Gaussian-latent linear interpolant:
            X_s = s * onehot + (1 - s) * z_X,  z_X ~ N(0, noise_scale^2)
        Edge noise is symmetrized so E_s stays symmetric.
        """
        s_x = s.view(-1, 1, 1)
        s_e = s.view(-1, 1, 1, 1)

        z_X = self.noise_scale * torch.randn_like(X1_oh)
        z_E = self.noise_scale * torch.randn_like(E1_oh)
        z_E = (z_E + z_E.transpose(1, 2)) / 2

        X_s = s_x * X1_oh + (1.0 - s_x) * z_X
        E_s = s_e * E1_oh + (1.0 - s_e) * z_E

        x_mask = node_mask.unsqueeze(-1).float()
        e_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(1)
        X_s = X_s * x_mask
        E_s = E_s * e_mask
        E_s = (E_s + E_s.transpose(1, 2)) / 2
        return X_s, E_s

    # Stochastic flow map Φ_θ

    def stochastic_flow_map(self, X_s, E_s, s, t, node_mask,
                            node_noise_levels=None):
        """Deterministic flow map step from s to t.

        Predicts clean target via network, then Euler step:
        X_t = X_s + (t-s)/(1-s) * (X_pred - X_s).
        """
        X_logits, E_logits = self.forward_net(
            X_s, E_s, s, t, node_mask, node_noise_levels)
        X_pred = X_logits.softmax(-1)
        E_pred = E_logits.softmax(-1)

        dt_x = ((t - s) / (1.0 - s + 1e-8)).view(-1, 1, 1)
        dt_e = ((t - s) / (1.0 - s + 1e-8)).view(-1, 1, 1, 1)
        X_t = X_s + dt_x * (X_pred - X_s)
        E_t = E_s + dt_e * (E_pred - E_s)

        x_mask = node_mask.unsqueeze(-1).float()
        e_mask = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                  ).unsqueeze(-1).float()
        X_t = X_t * x_mask
        E_t = E_t * e_mask
        E_t = (E_t + E_t.transpose(1, 2)) / 2
        return X_t, E_t

    # Corruption

    def corrupt_augmented(self, X, E, node_mask, t, t_target=None):
        """Corrupt data at time t using per-node interpolant."""
        assert self.per_node_interpolant is not None, \
            "Per-node interpolant required. Set insertion_schedule != 'none'."
        return self.per_node_interpolant.sample_interpolant(
            t, X, E, node_mask, t_target=t_target)

    # Data conversion (PyG sparse → dense)

    def _to_dense(self, batch):
        from torch_geometric.utils import (
            to_dense_batch, to_dense_adj, remove_self_loops)
        X, node_mask = to_dense_batch(x=batch.x, batch=batch.batch)
        edge_index, edge_attr = remove_self_loops(
            batch.edge_index, batch.edge_attr)
        n_max = X.size(1)
        E = to_dense_adj(
            edge_index=edge_index, batch=batch.batch,
            edge_attr=edge_attr, max_num_nodes=n_max)
        if E.shape[-1] > 0:
            no_edge = (E.sum(dim=3) == 0)
            first = E[:, :, :, 0]
            first[no_edge] = 1
            E[:, :, :, 0] = first
        diag = torch.eye(n_max, dtype=torch.bool,
                         device=E.device).unsqueeze(0).expand(
                             E.shape[0], -1, -1)
        E[diag] = 0
        X_int = X.argmax(dim=-1)
        E_int = E.argmax(dim=-1)
        return PlaceHolder(X=X_int, E=E_int, y=None), node_mask

    # Training and validation steps

    def training_step(self, batch, batch_idx):
        dense, node_mask = self._to_dense(batch)
        X, E = dense.X, dense.E
        node_mask = node_mask.to(X.device)
        loss = self._loss(X, E, node_mask, train_mode=True)
        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        dense, node_mask = self._to_dense(batch)
        X, E = dense.X, dense.E
        node_mask = node_mask.to(X.device)
        loss = self._loss(X, E, node_mask)
        self.log("val/loss", loss, prog_bar=True,
                 on_step=False, on_epoch=True, sync_dist=True)

    def _loss(self, X, E, node_mask, train_mode=False):
        """Wrapper: calls loss(), averages with active masks.

        Active masks suffice because compaction keeps only real nodes and edges active.
        """
        loss_X, loss_E, node_active, edge_active, ins_loss = self.loss(
            X, E, node_mask, train_mode)
        node_nll = ((loss_X * node_active.float()).sum()
                    / node_active.float().sum().clamp(min=1))
        edge_nll = ((loss_E * edge_active.float()).sum()
                    / edge_active.float().sum().clamp(min=1))
        total = node_nll + self.lambda_E * edge_nll
        total = total + self.insertion_loss_weight * ins_loss

        if self.learned_insertion and train_mode:
            self.log("train/insertion_loss", ins_loss,
                     prog_bar=True, sync_dist=True)

        return total

    @torch.no_grad()
    def _gap_poisson_and_scatter(self, X, E, active, ins_times,
                                  hidden_X, t_curr, dt,
                                  diag_mask_3d, n_max, n_target=None):
        """FlexMDM-style per-gap Poisson insertion + 2D scatter.

        Scatter node rows and edge (row, col) pairs into the post-insertion layout.

        Args:
            X: (B, n_max, Cx) current node simplex
            E: (B, n_max, n_max, Ce) current edge simplex
            active: (B, n_max) bool — current active set
            ins_times: (B, n_max) per-node insertion times
            hidden_X: (B, n_max, dx) pre-output hidden states
            t_curr, dt: (B,) current time + step length
            diag_mask_3d: (1, n_max, n_max, 1) ~eye for E masking
            n_max: int buffer cap
            n_target: (B,) per-sample target node count. Required by
                'distribution' mode, which takes the total from the schedule
                (M = n_target * delta_a) instead of from the head.

        Returns:
            new_X, new_E, new_active, new_ins_times
        """
        device = X.device

        # interval law: 'poisson' (instantaneous many-step draw) or 'binomial'
        # (self-capping conditional over the remaining budget). sampling-only.
        interval_law = getattr(
            self.config.sampling, "insertion_interval_law", "poisson")
        eps_r = 1e-6
        sched = self.insertion_schedule
        n_active_pre = active.sum(1)                           # (B,)

        # 'distribution': schedule owns the total, head owns placement
        if self.insertion_head_mode == "distribution":
            if n_target is None:
                raise ValueError(
                    "insertion_head_mode='distribution' needs n_target")
            logits = self.insertion_head(
                hidden_X, t_curr, return_logits=True).float()
            gap_arange_f = torch.arange(
                n_max + 1, device=device).view(1, -1)
            valid_pre = gap_arange_f <= n_active_pre.view(-1, 1)
            logits = logits.masked_fill(~valid_pre, float("-inf"))
            pi = F.softmax(logits, dim=-1)                     # (B, n_max+1)
            a_s = sched.at(
                t_curr.clamp(min=eps_r, max=1.0 - eps_r)).float().reshape(-1)
            a_t = sched.at((t_curr + dt).clamp(
                min=eps_r, max=1.0 - eps_r)).float().reshape(-1)
            nt = n_target.float().reshape(-1)
            # remaining reads the ACTUAL current count, so if the sampler
            # falls behind the marginal it stays large and insertion keeps
            # going -- the feedback the rate-mode head has no path to.
            remaining = (nt - n_active_pre.float()).clamp(min=0).view(-1, 1)
            if interval_law in ("binomial", "binomial_2t"):
                p_ins = ((a_t - a_s).clamp(min=0.0)
                         / (1.0 - a_s).clamp(min=eps_r)).clamp(0.0, 1.0)
                probs = (p_ins.view(-1, 1) * pi).clamp(0.0, 1.0)
                ext = torch.distributions.Binomial(
                    total_count=remaining, probs=probs).sample().long()
            else:
                m_step = ((a_t - a_s).clamp(min=0.0) * nt).view(-1, 1)
                ext = torch.poisson(m_step * pi).long()
            ext = ext * valid_pre.long()

        # 'integrated': head predicts the interval count mu_g directly
        elif self.insertion_head_mode == "integrated":
            expected_gaps = self.insertion_head(
                hidden_X, t_curr).float()                      # (B, n_max+1)
            remaining = (n_max - n_active_pre).clamp(
                min=0).float().view(-1, 1)
            if interval_law in ("binomial", "binomial_2t"):
                probs = (expected_gaps
                         / remaining.clamp(min=1.0)).clamp(0.0, 1.0)
                ext = torch.distributions.Binomial(
                    total_count=remaining, probs=probs).sample().long()
            else:
                ext = torch.poisson(expected_gaps).long()

        else:
            ext = self._rate_mode_ext(
                hidden_X, t_curr, dt, active, n_max, interval_law)

        # Gaps beyond n_active+1 don't exist in the current active set.
        n_active = active.sum(1)                               # (B,)
        gap_arange = torch.arange(
            n_max + 1, device=device).view(1, -1)
        gap_valid = gap_arange <= n_active.view(-1, 1)
        ext = ext * gap_valid.long()
        return self._apply_ext_and_scatter(
            X, E, active, ins_times, ext, t_curr, diag_mask_3d, n_max)

    @torch.no_grad()
    def _rate_mode_ext(self, hidden_X, t_curr, dt, active, n_max,
                       interval_law):
        """Legacy 'rate' mode per-gap counts (unchanged behaviour)."""
        expected_gaps = self.insertion_head(
            hidden_X, t_curr).float()                          # (B, n_max+1)
        # Match training clamp at _compute_insertion_loss: cosine
        # rate_scale = (π/2)·tan(πt/2) diverges at t=1, polynomial
        # exp<1 diverges at t=0. Without this, late-trajectory rates
        # blow up and produce a num_steps-dependent bias that
        # collapses generation to 1–2 nodes.
        rate_scale = self.insertion_schedule.rate_scale_factor(
            t_curr.clamp(min=1e-6, max=1.0 - 1e-6)).float()    # (B,)
        len_rate = expected_gaps * rate_scale.view(-1, 1)
        poisson_mean = len_rate * dt.view(-1, 1)               # (B, n_max+1)
        if interval_law == "binomial_2t":
            # Use the conditional CDF increment for a binomial count over the remaining node budget.
            eps_r = 1e-6
            sched = self.insertion_schedule
            a_s = sched.at(
                t_curr.clamp(min=eps_r, max=1.0 - eps_r)).float().reshape(-1)
            a_t = sched.at((t_curr + dt).clamp(
                min=eps_r, max=1.0 - eps_r)).float().reshape(-1)
            rho = ((a_t - a_s) / (1.0 - a_s).clamp(min=eps_r)).clamp(0.0, 1.0)
            mean_gaps = expected_gaps * rho.view(-1, 1)
            remaining = (n_max - active.sum(1)).clamp(
                min=0).float().view(-1, 1)
            probs = (mean_gaps / remaining.clamp(min=1.0)).clamp(0.0, 1.0)
            ext = torch.distributions.Binomial(
                total_count=remaining, probs=probs).sample().long()
        elif interval_law == "binomial":
            n_active_b = active.sum(1)
            remaining = (n_max - n_active_b).clamp(min=0).float().view(-1, 1)
            probs = (poisson_mean / remaining.clamp(min=1.0)).clamp(0.0, 1.0)
            ext = torch.distributions.Binomial(
                total_count=remaining, probs=probs).sample().long()
        else:
            ext = torch.poisson(poisson_mean).long()           # (B, n_max+1)
        return ext

    @torch.no_grad()
    def _apply_ext_and_scatter(self, X, E, active, ins_times, ext,
                               t_curr, diag_mask_3d, n_max):
        """Cap per-gap counts to the buffer and scatter nodes + edges."""
        B = X.shape[0]
        Cx = X.shape[-1]
        Ce = E.shape[-1]
        device = X.device
        n_active = active.sum(1)                               # (B,)
        # Keep insertions in gap order until the row reaches capacity.
        budget = (n_max - n_active).clamp(min=0).view(-1, 1)   # (B, 1)
        # cumsum_before[b, g] = total insertions in gaps 0..g-1.
        # max ext at gap g = budget - cumsum_before, clamped >= 0.
        cumsum_before = ext.cumsum(dim=1) - ext                # (B, n_max+1)
        allowed_per_gap = (budget - cumsum_before).clamp(min=0)
        ext = torch.minimum(ext, allowed_per_gap)

        # Compute per-position shifts
        pos_arange = torch.arange(n_max, device=device).unsqueeze(0)
        ext_ex = ext.cumsum(dim=1)                             # (B, n_max+1)
        new_len = (n_active + ext.sum(dim=1)).clamp(max=n_max)
        new_active = pos_arange.expand(B, -1) < new_len.unsqueeze(1)
        # Old position p shifts to p + ext_ex[p].
        new_pos_orig = pos_arange.expand(B, -1) + ext_ex[:, :n_max]

        # Initialize new tensors with fresh Gaussian latents
        # New slots enter the flow ODE and denoise toward the predicted one-hot.
        new_X = self.noise_scale * torch.randn_like(X)
        new_E = self.noise_scale * torch.randn_like(E)
        new_E = (new_E + new_E.transpose(1, 2)) / 2
        new_ins_times = torch.where(
            new_active,
            t_curr.unsqueeze(-1).expand(-1, n_max),
            torch.full_like(ins_times, 2.0))

        # Scatter old active node features (1D over nodes)
        batch_idx_2d = (torch.arange(B, device=device)
                         .unsqueeze(1).expand(B, n_max))
        flat_b = batch_idx_2d[active]
        flat_old_p = pos_arange.expand(B, -1)[active]
        flat_new_p = new_pos_orig[active]
        new_X[flat_b, flat_new_p] = X[flat_b, flat_old_p]
        # Old nodes keep their original ins_times; new slots already
        # hold t_curr from the where(...) above.
        new_ins_times[flat_b, flat_new_p] = ins_times[
            flat_b, flat_old_p]

        # Scatter old active edge features (2D over node pairs)
        active_edge_old = active.unsqueeze(2) & active.unsqueeze(1)
        batch_idx_3d = batch_idx_2d.unsqueeze(2).expand(B, n_max, n_max)
        row_old_3d = pos_arange.unsqueeze(2).expand(B, n_max, n_max)
        col_old_3d = pos_arange.unsqueeze(1).expand(B, n_max, n_max)
        row_new_3d = new_pos_orig.unsqueeze(2).expand(B, n_max, n_max)
        col_new_3d = new_pos_orig.unsqueeze(1).expand(B, n_max, n_max)
        flat_b_e = batch_idx_3d[active_edge_old]
        flat_row_old = row_old_3d[active_edge_old]
        flat_col_old = col_old_3d[active_edge_old]
        flat_row_new = row_new_3d[active_edge_old]
        flat_col_new = col_new_3d[active_edge_old]
        new_E[flat_b_e, flat_row_new, flat_col_new] = E[
            flat_b_e, flat_row_old, flat_col_old]

        # Mask new nodes/edges; symmetrize E and zero diagonal.
        x_mask_new = new_active.unsqueeze(-1).float()
        e_mask_new = (new_active.unsqueeze(2)
                      & new_active.unsqueeze(1)).unsqueeze(-1).float()
        new_X = new_X * x_mask_new
        new_E = new_E * e_mask_new
        new_E = (new_E + new_E.transpose(1, 2)) / 2
        new_E = new_E * (~diag_mask_3d).float()

        return new_X, new_E, new_active, new_ins_times

    def _compute_insertion_loss(self, hidden_X, t, aug_state):
        """FlexMDM-style ELBO insertion loss on per-gap counts.

        Bregman ELBO:
            elbo(k, λ) = λ - k + k * (log k - log λ)
        weighted by ``insertion_schedule.rate_scale_factor(t)``.

        Normalized by valid-gap count rather than ``B * (n+1)``. With
        QM9-style buffers (n_max=9) and most graphs producing only a
        handful of valid gaps, ``B * (n+1)`` divides through invalid
        zeros and dilutes the per-valid-gap signal — pushing the head
        to predict ~0 everywhere. Dividing by ``gap_valid.sum()`` gives
        a true per-valid-gap average that's invariant to mean graph
        size.
        """
        if self.insertion_head is None:
            return torch.tensor(0.0, device=hidden_X.device)
        if self.stop_insertion_head_gradient:
            hidden_X = hidden_X.detach()
        expected_gaps = self.insertion_head(hidden_X, t).float()  # (B, n+1)
        target = aug_state.gap_counts.float()                     # (B, n+1)
        B, np1 = expected_gaps.shape
        gap_arange = torch.arange(np1, device=hidden_X.device).view(1, -1)
        gap_valid = (gap_arange <= aug_state.lengths.view(-1, 1)).float()
        eps = 1e-6
        x_safe = target.clamp(min=eps)
        y_safe = expected_gaps.clamp(min=eps)
        elbo = y_safe - x_safe + x_safe * (
            torch.log(x_safe) - torch.log(y_safe))
        # Clamp t off the boundaries so divergent rate_scale at 0/1
        # doesn't turn 0×inf into NaN.
        t_safe = t.clamp(min=eps, max=1.0 - eps)
        insert_weight = self.insertion_schedule.rate_scale_factor(
            t_safe).view(-1, 1).to(elbo.dtype)
        if self.insertion_weight_clamp > 0:
            insert_weight = insert_weight.clamp(
                max=self.insertion_weight_clamp)
        # upweight nonzero-count gaps against the zero-target sea.
        pos_w = torch.where(
            target > 0,
            elbo.new_tensor(self.insertion_loss_pos_weight),
            elbo.new_tensor(1.0))
        denom = gap_valid.sum().clamp(min=1.0)
        return (pos_w * insert_weight * elbo * gap_valid).sum() / denom

    def _compute_insertion_total_loss(self, hidden_X, t, aug_state):
        """Total-count insertion term -- regress sum_g I_g on remaining count.

        The diagonal and off-diagonal terms are both normalized by
        ``gap_valid.sum()``, which makes them invariant to graph size. But the
        sampler consumes the SUM: total rate = (n_active+1) gaps x per-gap
        rate, so it grows with n_active and nothing forces the per-gap rate to
        decay as the graph fills -- a positive feedback loop that saturates the
        n_max buffer. This regresses the sum the sampler actually consumes.

        Unweighted and without pos_weight: the summed target is dense (it is
        the remaining node count, not a sparse per-gap count), so neither the
        rate_scale reweighting nor the positive-class upweighting applies.
        """
        if self.insertion_head is None:
            return torch.tensor(0.0, device=hidden_X.device)
        if self.stop_insertion_head_gradient:
            hidden_X = hidden_X.detach()
        expected_gaps = self.insertion_head(hidden_X, t).float()   # (B, n+1)
        target = aug_state.gap_counts.float()                      # (B, n+1)
        np1 = expected_gaps.shape[1]
        gap_arange = torch.arange(np1, device=hidden_X.device).view(1, -1)
        gap_valid = (gap_arange <= aug_state.lengths.view(-1, 1)).float()
        eps = 1e-6
        pred = (expected_gaps * gap_valid).sum(1).clamp(min=eps)   # (B,)
        tgt = (target * gap_valid).sum(1).clamp(min=eps)           # (B,)
        elbo = pred - tgt + tgt * (torch.log(tgt) - torch.log(pred))
        return elbo.mean()

    def _compute_insertion_loss_offdiag(self, hidden_X, s, t_target,
                                        aug_state):
        """Off-diagonal (two-time) insertion loss -- paper eq (274) term 2.

        The head predicts the per-gap remaining count I_s. Given x_s, each
        still-missing node lands in (s, t] independently with probability
        rho_{s,t} = (a_t - a_s)/(1 - a_s), so the interval expectation
        factorizes exactly as I_{s,t} = rho_{s,t} * I_s. We regress that
        product against the realized interval count mu_i(s,t) with the same
        Poisson-NLL/Bregman phi used on the diagonal.

        Unlike the diagonal term this is NOT weighted by rate_scale_factor:
        that weight diverges at the schedule boundaries and is what pushes
        the head to fit only the near-t=0 burst. The unweighted interval
        term supervises exactly the quantity the binomial sampler consumes.
        """
        if self.insertion_head is None:
            return torch.tensor(0.0, device=hidden_X.device)
        if aug_state.interval_gap_counts is None:
            return torch.tensor(0.0, device=hidden_X.device)
        if self.stop_insertion_head_gradient:
            hidden_X = hidden_X.detach()
        eps = 1e-6
        target = aug_state.interval_gap_counts.float()             # (B, n+1)
        np1 = target.shape[1]
        gap_arange = torch.arange(np1, device=hidden_X.device).view(1, -1)
        gap_valid_b = gap_arange <= aug_state.lengths.view(-1, 1)
        gap_valid = gap_valid_b.float()
        denom = gap_valid.sum().clamp(min=1.0)

        # 'distribution': head predicts only WHERE. mu_g = M*pi_g, so the
        # poisson nll reduces to the weighted ce -sum_g k_g*log(pi_g) -- the
        # total M cancels out of the gradient entirely and is supplied by the
        # schedule at sampling time instead.
        if self.insertion_head_mode == "distribution":
            logits = self.insertion_head(
                hidden_X, s, return_logits=True).float()
            logits = logits.masked_fill(~gap_valid_b, float("-inf"))
            log_pi = F.log_softmax(logits, dim=-1)
            log_pi = torch.where(gap_valid_b, log_pi,
                                 torch.zeros_like(log_pi))
            ce = -(target * log_pi)
            return (ce * gap_valid).sum() / denom

        expected_gaps = self.insertion_head(hidden_X, s).float()   # (B, n+1)
        if self.insertion_head_mode == "integrated":
            # head predicts the interval count mu_g directly -- no rho factor
            # and no rate_scale linearization; this is exactly what the
            # sampler consumes, so training and sampling agree by construction
            pred = expected_gaps.clamp(min=eps)
        else:
            sched = self.insertion_schedule
            a_s = sched.at(s.clamp(min=eps, max=1.0 - eps)).float().reshape(-1)
            a_t = sched.at(
                t_target.clamp(min=eps, max=1.0 - eps)).float().reshape(-1)
            rho = ((a_t - a_s) / (1.0 - a_s).clamp(min=eps)).clamp(0.0, 1.0)
            pred = (expected_gaps * rho.view(-1, 1)).clamp(min=eps)

        x_safe = target.clamp(min=eps)
        elbo = pred - x_safe + x_safe * (
            torch.log(x_safe) - torch.log(pred))
        pos_w = torch.where(
            target > 0,
            elbo.new_tensor(self.insertion_loss_pos_weight),
            elbo.new_tensor(1.0))
        return (pos_w * elbo * gap_valid).sum() / denom

    def loss(self, X, E, node_mask, train_mode=False):
        """Override in subclasses.

        Returns:
            loss_X: (B, n) per-node loss
            loss_E: (B, n, n) per-edge loss
            active_node_mask: (B, n) bool
            active_edge_mask: (B, n, n) bool
            insertion_loss: scalar
        """
        raise NotImplementedError

    # Sampling

    def sample_n_nodes(self, batch_size, device):
        return torch.multinomial(
            self.node_dist.unsqueeze(0).expand(batch_size, -1),
            num_samples=1, replacement=True).squeeze(-1)

    def _argmax_node_types(self, X):
        """Argmax node types, suppressing the +1 'no-atom' class.

        'no-atom' (index num_atom_types) is never a positive training target
        for active nodes, so leaving it in lets a node decode to a spurious
        atom (_build_molecule falls it back to carbon) -> invalid molecule.
        sampling.suppress_no_atom_logit gates masking before argmax.
        """
        if getattr(self.config.sampling, "suppress_no_atom_logit", True):
            X = X.clone()
            X[..., self.num_atom_types] = float("-inf")
        return X.argmax(dim=-1)

    def generate_samples(self, batch_size, num_steps=None):
        """Override in subclasses."""
        raise NotImplementedError

    def sample_batch(self, batch_size, sampling_steps=128, **kwargs):
        """Wrapper for compatibility with evaluation callback."""
        return self.generate_samples(batch_size, num_steps=sampling_steps)

    # Molecule evaluation

    def evaluate_molecules(self, molecules, train_smiles=None,
                            ref_smiles=None, compute_fcd=True):
        """Validity, relaxed validity, uniqueness, novelty, FCD.

        ``train_smiles``: used for novelty.
        ``ref_smiles``  : reference SMILES for FCD (DeFoG uses the
                          val/test split). If ``None``, falls back to
                          ``train_smiles[:10000]`` for back-compat.
        ``compute_fcd`` : set False to skip the FCD computation entirely
                          (in-training eval path bypasses it: the CPU
                          fallback against ZINC's 25k-mol reference
                          stalls each eval cycle for ~30 min).
        """
        valid_smiles, relaxed_valid_smiles = [], []

        for atom_types, edge_types in molecules:
            mol = self._build_molecule(atom_types, edge_types)
            smi = self._mol2smiles(mol)
            if smi is not None:
                try:
                    frags = Chem.rdmolops.GetMolFrags(
                        mol, asMols=True, sanitizeFrags=True)
                    largest = max(frags, default=mol,
                                  key=lambda m: m.GetNumAtoms())
                    s = Chem.MolToSmiles(largest)
                    if s:
                        valid_smiles.append(s)
                except Exception:
                    pass
            mol_r = self._build_molecule_relaxed(atom_types, edge_types)
            smi_r = self._mol2smiles(mol_r)
            if smi_r is not None:
                try:
                    frags = Chem.rdmolops.GetMolFrags(
                        mol_r, asMols=True, sanitizeFrags=True)
                    largest = max(frags, default=mol_r,
                                  key=lambda m: m.GetNumAtoms())
                    s = Chem.MolToSmiles(largest)
                    if s:
                        relaxed_valid_smiles.append(s)
                except Exception:
                    pass

        n_total = len(molecules)
        n_valid = len(valid_smiles)
        n_relaxed = len(relaxed_valid_smiles)
        validity = n_valid / max(n_total, 1)
        relaxed_validity = n_relaxed / max(n_total, 1)
        unique = list(set(valid_smiles))
        uniqueness = len(unique) / max(n_valid, 1)

        novelty = float("nan")
        if train_smiles and unique:
            ts = set(train_smiles)
            novelty = sum(1 for s in unique if s not in ts) / len(unique)

        # FCD: match DeFoG exactly — `fcd.get_fcd(generated, reference)`
        # using the val/test split as the reference. Drop None entries
        # (sanitization failures) before the call, mirroring
        # DeFoG/src/metrics/molecular_metrics.py::compute_fcd.
        fcd_ref = ref_smiles if ref_smiles is not None else (
            list(train_smiles)[:10000] if train_smiles else None)
        fcd_score = float("nan")
        if compute_fcd and fcd_ref and len(valid_smiles) >= 10:
            gen = [s for s in valid_smiles if s is not None]
            try:
                import fcd
                # Sampling 10k molecules immediately before this leaves the
                # CUDA context fragmented; loading ChemNet on top routinely
                # fails with `CUDNN_STATUS_NOT_INITIALIZED`. Free the cache
                # first, then if CUDA still won't init, retry on CPU.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        fcd_score = fcd.get_fcd(gen, list(fcd_ref))
                    except RuntimeError as e:
                        msg = str(e).lower()
                        if 'cudnn' in msg or 'cuda' in msg or 'out of memory' in msg:
                            print(
                                f"FCD on CUDA failed ({e}); retrying on CPU"
                            )
                            fcd_score = fcd.get_fcd(
                                gen, list(fcd_ref), device='cpu'
                            )
                        else:
                            raise
            except Exception as e:
                print(f"FCD computation failed: {e}")

        return {
            "validity": validity,
            "relaxed_validity": relaxed_validity,
            "uniqueness": uniqueness,
            "novelty": novelty,
            "fcd": fcd_score,
            "n_valid": n_valid,
            "n_relaxed_valid": n_relaxed,
            "n_unique": len(unique),
            "n_total": n_total,
            "valid_smiles": valid_smiles,
            "relaxed_valid_smiles": relaxed_valid_smiles,
        }

    def _build_molecule(self, atom_types, edge_types):
        mol = Chem.RWMol()
        for atom in atom_types:
            a_idx = atom.item()
            if a_idx < len(self.atom_decoder):
                a = Chem.Atom(self.atom_decoder[a_idx])
            else:
                a = Chem.Atom("C")
            mol.AddAtom(a)
        et = torch.triu(edge_types.clone(), diagonal=1)
        et[et >= 5] = 0
        bonds = torch.nonzero(et)
        for bond in bonds:
            i, j = bond[0].item(), bond[1].item()
            bt = et[i, j].item()
            if bt > 0 and bond_dict[bt] is not None:
                mol.AddBond(i, j, bond_dict[bt])
                try:
                    Chem.SanitizeMol(
                        mol,
                        sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
                except ValueError:
                    pass
        return mol

    def _build_molecule_relaxed(self, atom_types, edge_types):
        mol = Chem.RWMol()
        for atom in atom_types:
            a_idx = atom.item()
            if a_idx < len(self.atom_decoder):
                a = Chem.Atom(self.atom_decoder[a_idx])
            else:
                a = Chem.Atom("C")
            mol.AddAtom(a)
        et = torch.triu(edge_types.clone(), diagonal=1)
        et[et >= 5] = 0
        bonds = torch.nonzero(et)
        for bond in bonds:
            i, j = bond[0].item(), bond[1].item()
            bt = et[i, j].item()
            if bt > 0 and bond_dict[bt] is not None:
                mol.AddBond(i, j, bond_dict[bt])
                flag, atomid_valence = self._check_valency(mol)
                if flag:
                    continue
                if atomid_valence is not None and len(atomid_valence) == 2:
                    idx, v = atomid_valence
                    an = mol.GetAtomWithIdx(idx).GetAtomicNum()
                    if (an in (7, 8, 16)
                            and (v - ATOM_VALENCY.get(an, 999)) == 1):
                        mol.GetAtomWithIdx(idx).SetFormalCharge(1)
        return mol

    @staticmethod
    def _check_valency(mol):
        try:
            Chem.SanitizeMol(
                mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            return True, None
        except ValueError as e:
            e_str = str(e)
            p = e_str.find("#")
            e_sub = e_str[p:]
            atomid_valence = list(map(int, re.findall(r"\d+", e_sub)))
            return False, atomid_valence

    @staticmethod
    def _mol2smiles(mol):
        try:
            Chem.SanitizeMol(mol)
        except ValueError:
            return None
        return Chem.MolToSmiles(mol)

    # EMA / eval mode

    def _eval_mode(self):
        if self.ema:
            self.ema.store(self._get_parameters())
            self.ema.copy_to(self._get_parameters())
        self.model.eval()

    def _train_mode(self):
        if self.ema:
            self.ema.restore(self._get_parameters())
        self.model.train()

    # Optimizer

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self._get_parameters(),
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.config.optim.weight_decay,
            amsgrad=True,
        )
        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_before_optimizer_step(self, optimizer):
        if self.ema:
            self.ema.update(self._get_parameters())

    # Checkpointing

    def on_load_checkpoint(self, checkpoint):
        self._is_resuming = True
        if self.ema:
            self._pending_ema_state = checkpoint.get("ema", None)

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint["ema"] = self.ema.state_dict()
        checkpoint["state_dict"] = collections.OrderedDict(
            (k, v) for k, v in checkpoint["state_dict"].items()
            if not k.startswith("teacher"))

    def on_train_start(self):
        # load BEFORE moving to device: load_state_dict replaces the shadow
        # tensors with the checkpoint's (CPU) ones, so moving first left them
        # on CPU and the first ema.update() died with a device mismatch.
        if self._pending_ema_state is not None:
            self.ema.load_state_dict(self._pending_ema_state)
            self._pending_ema_state = None
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)


# GraphFlowMatching: Standard flow matching (teacher)

class GraphFlowMatching(GraphModel):
    """Endpoint reconstruction CE -- the teacher model.

    Uses soft cross-entropy: -(target * log_softmax(logits)).sum(-1).
    """

    def loss(self, X, E, node_mask, train_mode=False):
        B, n = X.shape
        # Use uniform t directly (no alpha-to-gamma warping) so
        # training covers all noise levels / node counts evenly.
        t = self._sample_t(B)

        if self.use_insertion:
            # Two-time supervision: draw a second time t_target ~ U(t, 1] so
            # the interpolant also reports the realized interval count
            # mu_i(t, t_target) for the off-diagonal insertion term.
            use_2t = (self.two_time_insertion
                      and self.insertion_head is not None)
            t_target = t + (1.0 - t) * torch.rand_like(t) if use_2t else None
            # Per-node insertion augmentation (with compaction)
            aug = self.corrupt_augmented(
                X, E, node_mask, t, t_target=t_target)

            if self.insertion_head is not None:
                X_logits, E_logits, hidden_X = self.forward_net(
                    aug.X_s, aug.E_s, t, t, aug.node_mask,
                    aug.node_noise_levels, return_hidden=True)
                ins_loss = self._compute_insertion_loss(
                    hidden_X, t, aug)
                if use_2t:
                    ins_loss = ins_loss + (
                        self.insertion_offdiag_weight
                        * self._compute_insertion_loss_offdiag(
                            hidden_X, t, t_target, aug))
                # 'distribution' head outputs placement logits, not counts, so
                # a total-count term on them is meaningless (the total comes
                # from the schedule at sampling time).
                if (self.insertion_total_weight > 0
                        and self.insertion_head_mode != "distribution"):
                    ins_loss = ins_loss + (
                        self.insertion_total_weight
                        * self._compute_insertion_total_loss(hidden_X, t, aug))
            else:
                X_logits, E_logits = self.forward_net(
                    aug.X_s, aug.E_s, t, t, aug.node_mask,
                    aug.node_noise_levels)
                ins_loss = torch.tensor(0.0, device=X.device)

            # Soft cross-entropy
            log_X_st = X_logits.log_softmax(-1)
            log_E_st = E_logits.log_softmax(-1)
            loss_X = -(aug.target_X * log_X_st).sum(-1)   # (B, n)
            loss_E = -(aug.target_E * log_E_st).sum(-1)   # (B, n, n)
            # adaptive kl loss weighting (eqs 44-46): rescale each forward-ce
            # term by the detached simplex-mismatch weight w=(||q-p||^2+c)^-r,
            # matching the student loss. off by default; enabling up-weights
            # hard (high-mismatch) positions so the learned insertion head gets
            # a stronger per-gap signal on zinc.
            ac = self.config.algo
            if getattr(ac, "adaptive_kl_weighting", False):
                akl_c = float(getattr(ac, "adaptive_kl_c", 1e-6))
                akl_r = float(getattr(ac, "adaptive_kl_r", 0.5))
                loss_X = adaptive_kl_weight(
                    log_X_st.exp(), aug.target_X, akl_c, akl_r) * loss_X
                loss_E = adaptive_kl_weight(
                    log_E_st.exp(), aug.target_E, akl_c, akl_r) * loss_E
            return (loss_X, loss_E,
                    aug.active_node_mask, aug.active_edge_mask, ins_loss)
        else:
            # Legacy: global linear interpolation (no per-node insertion)
            X1_oh = F.one_hot(X, self.num_node_classes).float()
            E1_oh = F.one_hot(E, self.num_edge_classes).float()
            x_mask = node_mask.unsqueeze(-1).float()
            e_mask = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                      ).unsqueeze(-1).float()
            X1_oh = X1_oh * x_mask
            E1_oh = E1_oh * e_mask
            X_s, E_s = self.interpolate_zs(X1_oh, E1_oh, t, node_mask)
            X_logits, E_logits = self.forward_net(
                X_s, E_s, t, t, node_mask)
            xm = node_mask
            em = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1))
            diag = torch.eye(
                n, device=em.device, dtype=torch.bool).unsqueeze(0)
            em = em & ~diag
            loss_X = F.cross_entropy(
                X_logits.transpose(-1, -2), X,
                label_smoothing=self.label_smoothing,
                reduction="none")
            loss_E = F.cross_entropy(
                E_logits.permute(0, 3, 1, 2), E,
                label_smoothing=self.label_smoothing,
                reduction="none")
            return (loss_X, loss_E, xm, em,
                    torch.tensor(0.0, device=X.device))

    @torch.no_grad()
    def generate_samples(self, batch_size, num_steps=None, eps=1e-5):
        """Euler ODE for graph generation.

        Three sampling modes:
          - learned_insertion + insertion_head: head predicts per-node
            activation; activations applied BEFORE the denoiser step
            so the velocity field covers newly-activated nodes too.
          - use_insertion (no head): legacy pre-sampled per-node
            insertion times, sorted for contiguous left-to-right
            activation.
          - not use_insertion: all nodes active from the start.
        """
        if num_steps is None:
            num_steps = getattr(self.config.sampling, "steps", 128)
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]

        B = batch_size
        Cx = self.num_node_classes
        Ce = self.num_edge_classes
        device = self.device

        use_insertion_head = (self.learned_insertion
                              and self.insertion_head is not None
                              and self.use_insertion)
        n_target = None

        # Buffer-cap selection:
        #   - FlexMDM mode: cap = self.max_n_nodes; length grows from
        #     the head's per-gap Poisson predictions.
        #   - Legacy mode: pre-sample n_nodes from the training
        #     distribution so the active set matches the data.
        if use_insertion_head:
            n_max = int(self.max_n_nodes)
            n_nodes = None
            if n_max == 0:
                return []
            node_mask = torch.ones(B, n_max, device=device, dtype=torch.bool)
        else:
            n_nodes = self.sample_n_nodes(B, device)
            n_max = n_nodes.max().item()
            if n_max == 0:
                return []
            node_arange = torch.arange(n_max, device=device).unsqueeze(0)
            node_mask = (node_arange < n_nodes.unsqueeze(1))

        # Start from Gaussian latents (the
        # state lives in R^Cx / R^Ce and is denoised toward the
        # categorical onehot via the flow ODE).
        noise_scale = self.noise_scale
        X = noise_scale * torch.randn(B, n_max, Cx, device=device)
        E = noise_scale * torch.randn(B, n_max, n_max, Ce, device=device)
        E = (E + E.transpose(1, 2)) / 2
        x_mask_f = node_mask.unsqueeze(-1).float()
        e_mask_f = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                    ).unsqueeze(-1).float()
        X = X * x_mask_f
        E = E * e_mask_f
        diag = torch.eye(n_max, device=device,
                         dtype=torch.bool).unsqueeze(0).unsqueeze(-1)
        E = E * (~diag).float()

        if use_insertion_head:
            # InsertionHead drives activation dynamically.
            active = torch.zeros(B, n_max, device=device, dtype=torch.bool)
            ins_times = torch.full((B, n_max), 2.0, device=device)
            # 'distribution' mode takes the TOTAL from the schedule, so it
            # needs a per-sample target count even in head mode.
            if self.insertion_head_mode == "distribution":
                n_target = self.sample_n_nodes(B, device).clamp(max=n_max)
        elif self.use_insertion:
            # Legacy: pre-sample insertion times from schedule
            # distribution (sorted for contiguous activation).
            ins_times = torch.full((B, n_max), 2.0, device=device)
            for b_idx in range(B):
                nn = n_nodes[b_idx].item()
                if nn > 0:
                    t_ins = _sample_insertion_times_from_schedule(
                        (nn,), device, self.insertion_schedule)
                    t_ins_sorted, _ = torch.sort(t_ins)
                    ins_times[b_idx, :nn] = t_ins_sorted
            active = torch.zeros(B, n_max, device=device, dtype=torch.bool)
        else:
            ins_times = None
            active = node_mask.clone()

        # Time grid: uniform by default; 'geometric' concentrates steps near
        # t=1 to tame the 1/(1-t) flow coefficient for late-inserted nodes.
        sc = self.config.sampling
        t_grid = _warp_time_grid(
            num_steps, device,
            warp=getattr(sc, "time_warp", "uniform"),
            sigma_min=float(getattr(sc, "warp_sigma_min", 1e-3)))

        for i in range(num_steps):
            t_curr = t_grid[i].expand(B)
            t_next = t_grid[i + 1].expand(B)
            dt = t_next - t_curr

            # FlexMDM gap-Poisson insertion BEFORE the denoiser
            # Cost: one extra forward pass per step for hidden states.
            if use_insertion_head and i != num_steps - 1:
                noise_levels_pre = torch.ones(B, n_max, device=device)
                if active.any():
                    nl_pre, _ = compute_graph_noise_levels_at_time(
                        t_curr, ins_times.clamp(max=1.0), active)
                    noise_levels_pre = torch.where(
                        active, nl_pre, noise_levels_pre)
                # Forward on the CURRENT active set to extract hidden.
                fwd_mask_pre = (active if active.any()
                                else node_mask.new_zeros(active.shape))
                # Use the node mask for empty rows to avoid an all-masked attention softmax.
                fwd_mask_pre = active.clone()
                no_act_pb = ~fwd_mask_pre.any(dim=1)
                if no_act_pb.any():
                    fwd_mask_pre[no_act_pb] = node_mask[no_act_pb]
                _, _, hidden_X = self.forward_net(
                    X, E, t_curr, t_curr, fwd_mask_pre,
                    noise_levels_pre, return_hidden=True)

                X, E, active, ins_times = self._gap_poisson_and_scatter(
                    X, E, active, ins_times, hidden_X,
                    t_curr, dt, diag, n_max, n_target=n_target)
            elif not use_insertion_head and self.use_insertion:
                # Legacy pre-sampled-time activation.
                if i == num_steps - 1:
                    active = node_mask
                else:
                    active = (ins_times <= t_curr.unsqueeze(1)) & node_mask
            # (not use_insertion case: active stays = node_mask)

            # Noise levels (post-insertion)
            if self.use_insertion:
                noise_levels = torch.ones(B, n_max, device=device)
                if active.any():
                    nl, _ = compute_graph_noise_levels_at_time(
                        t_curr, ins_times.clamp(max=1.0), active)
                    noise_levels = torch.where(active, nl, noise_levels)
            else:
                noise_levels = None

            # Skip the denoiser when the entire batch has no active nodes.
            if self.use_insertion and not active.any():
                if i == num_steps - 1:
                    break
                continue

            fwd_mask = active if self.use_insertion else node_mask
            # Per-batch safety: for batches with no active node, fall
            # back to node_mask so attention has ≥1 valid position.
            # The Euler/scatter logic ignores these batches (active
            # stays False, final_lens=0 → empty molecule, skipped).
            if self.use_insertion:
                no_act_pb = ~fwd_mask.any(dim=1)
                if no_act_pb.any():
                    fwd_mask = fwd_mask.clone()
                    fwd_mask[no_act_pb] = node_mask[no_act_pb]
            X_logits, E_logits = self.forward_net(
                X, E, t_curr, t_curr, fwd_mask, noise_levels)

            if i == num_steps - 1:
                X = X_logits.softmax(-1)
                E = E_logits.softmax(-1)
                break

            # Euler step over all active positions
            # target guidance (default-off): sharpen the flow target toward its
            # argmax by omega, DeFoG-R_tg analogue for the continuous sampler.
            omega = float(getattr(sc, "target_guidance", 0.0))
            X_pred = _target_guide(X_logits.softmax(-1), omega)
            E_pred = _target_guide(E_logits.softmax(-1), omega)
            v_X = (X_pred - X) / (1.0 - t_curr.view(-1, 1, 1) + 1e-5)
            v_E = (E_pred - E) / (
                1.0 - t_curr.view(-1, 1, 1, 1) + 1e-5)
            X_new = X + dt.view(-1, 1, 1) * v_X
            E_new = E + dt.view(-1, 1, 1, 1) * v_E

            if self.use_insertion:
                # Active: Euler update; Inactive: fresh Gaussian noise
                # Inactive slots stay at the prior.
                active_x = active.unsqueeze(-1)
                active_e = (active.unsqueeze(2)
                            & active.unsqueeze(1)).unsqueeze(-1)
                fresh_X = noise_scale * torch.randn_like(X)
                fresh_E = noise_scale * torch.randn_like(E)
                fresh_E = (fresh_E + fresh_E.transpose(1, 2)) / 2
                X = torch.where(active_x, X_new, fresh_X)
                E = torch.where(active_e, E_new, fresh_E)
            else:
                X = X_new
                E = E_new

            # Re-mask and symmetrize
            X = X * x_mask_f
            E = E * e_mask_f
            E = (E + E.transpose(1, 2)) / 2
            E = E * (~diag).float()

        # Convert to discrete
        X_int = self._argmax_node_types(X)
        E_int = E.argmax(dim=-1)
        E_int = torch.triu(E_int, diagonal=1)
        E_int = E_int + E_int.transpose(1, 2)

        # Final lengths: in FlexMDM mode the head determines length;
        # in legacy mode it's the pre-sampled n_nodes.
        if use_insertion_head:
            final_lens = active.sum(dim=1).cpu().tolist()
        else:
            final_lens = n_nodes.cpu().tolist()

        molecules = []
        for i in range(B):
            nn = int(final_lens[i])
            if nn == 0:
                continue
            molecules.append(
                (X_int[i, :nn].cpu(), E_int[i, :nn, :nn].cpu()))
        return molecules


# EFMGraph: Flow map via PSD self-distillation (student)

class EFMGraph(GraphModel):
    """Flow map D_{s,t} via Path Self-Distillation on graphs.

    Diagonal:     CE between student D_{s,s} and teacher/data target.
    Off-diagonal: PSD -- build target by composing D_{s,u} o D_{u,t}.
    """

    def __init__(self, config):
        super().__init__(config)
        self.teacher_model = None

    def setup(self, stage: str):
        if self.teacher_model is None:
            self._initialize_teacher()
        if stage == "fit" and not self._is_resuming:
            if getattr(self.config.algo,
                       "initialize_student_from_teacher", False):
                print(">>> Initializing student from teacher checkpoint")
                self._init_student_from_teacher()

    def _initialize_teacher(self):
        path = getattr(self.config.algo, "teacher_path", "")
        if not path:
            print("No teacher model -- using data targets for diagonal")
            return
        print(f"Loading teacher: {path}")
        self.teacher_model = self._load_teacher(path)

    def _load_teacher(self, path):
        mc = self.config.model
        extra_x = 1 if self.use_insertion else 0
        extra_e = 1 if self.use_insertion else 0
        input_dims = {
            "X": self.num_node_classes + mc.rrwp_steps + 3 + extra_x,
            "E": self.num_edge_classes + mc.rrwp_steps + extra_e,
            "y": 1 + 4 + 1,
        }
        output_dims = {"X": self.num_node_classes,
                       "E": self.num_edge_classes, "y": 0}
        hidden_dims = {
            "dx": mc.dx, "de": mc.de, "dy": mc.dy,
            "n_head": mc.n_heads,
            "dim_ffX": mc.dim_ffX, "dim_ffE": mc.dim_ffE,
            "dim_ffy": getattr(mc, "dim_ffy", 128),
        }
        hidden_mlp_dims = {
            "X": getattr(mc, "mlp_X", 256),
            "E": getattr(mc, "mlp_E", 128),
            "y": getattr(mc, "mlp_y", 128),
        }
        teacher = GraphTransformer(
            n_layers=mc.n_layers,
            input_dims=input_dims,
            hidden_mlp_dims=hidden_mlp_dims,
            hidden_dims=hidden_dims,
            output_dims=output_dims,
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
        )
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        clean = collections.OrderedDict()
        teacher_ins_sd = collections.OrderedDict()
        for k, v in sd.items():
            k = k.replace("model.", "").replace("._orig_mod.", "")
            if k.startswith("teacher"):
                continue
            if k.startswith("insertion_head."):
                teacher_ins_sd[k[len("insertion_head."):]] = v
                continue
            clean[k] = v
        teacher.load_state_dict(clean, strict=False)
        teacher = teacher.to(self.device).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        self._teacher_insertion_head_sd = teacher_ins_sd
        return teacher

    def _init_student_from_teacher(self):
        if self.teacher_model is None:
            return
        with torch.no_grad():
            sd = self.model.state_dict()
            for name, param in self.teacher_model.state_dict().items():
                if name in sd:
                    sd[name].copy_(param)
            ins_sd = getattr(self, "_teacher_insertion_head_sd", None)
            if ins_sd and self.insertion_head is not None:
                head_sd = self.insertion_head.state_dict()
                copied, missing = 0, []
                for name, param in ins_sd.items():
                    if name in head_sd and head_sd[name].shape == param.shape:
                        head_sd[name].copy_(param)
                        copied += 1
                    else:
                        missing.append(name)
                print(f">>> Copied {copied} insertion-head tensors from "
                      f"teacher" + (f" (skipped {len(missing)})"
                                     if missing else ""))

    def teacher_forward(self, X_state, E_state, s, node_mask,
                        node_noise_levels=None):
        """Frozen teacher: forward_net with s = t."""
        extra_X, extra_E, extra_y = self.compute_extra_features(
            X_state, E_state, node_mask, node_noise_levels)
        X_in = torch.cat([X_state, extra_X], dim=-1).float()
        E_in = torch.cat([E_state, extra_E], dim=-1).float()
        t_cond = s.unsqueeze(-1)
        y_in = torch.cat([extra_y, t_cond], dim=-1).float()
        with torch.no_grad():
            out = self.teacher_model(X_in, E_in, y_in, node_mask)
        return out.X.softmax(-1), out.E.softmax(-1)

    # Loss: diagonal + PSD off-diagonal

    def loss(self, X, E, node_mask, train_mode=False):
        B, n = X.shape
        ac = self.config.algo
        diag_frac = getattr(ac, "diagonal_fraction", 0.75)

        # Sample times
        tau_diag = self._sample_t(B)
        tau_s_od, tau_t_od = self._sample_multi_t(B, 2)

        n_diag = max(1, int(B * diag_frac))
        idx_d = torch.arange(n_diag, device=self.device)
        idx_o = torch.arange(n_diag, B, device=self.device)
        has_diag = idx_d.numel() > 0
        has_offdiag = idx_o.numel() > 0

        tau_s = torch.zeros(B, device=self.device)
        tau_t = torch.zeros(B, device=self.device)
        tau_s[idx_d] = tau_diag[idx_d]
        tau_t[idx_d] = tau_diag[idx_d]
        if has_offdiag:
            tau_s[idx_o] = tau_s_od[idx_o]
            tau_t[idx_o] = tau_t_od[idx_o]
            # Use a positive source time near the one-step boundary so nodes can be active.
            bprob = float(getattr(ac, "boundary_prob", 0) or 0)
            if bprob > 0:
                s_max = float(getattr(ac, "boundary_s_max", 0.05))
                is_corner = (torch.rand(idx_o.numel(), device=self.device)
                             < (1.0 / bprob))
                corner_idx = idx_o[is_corner]
                tau_s[corner_idx] = s_max * torch.rand(
                    corner_idx.numel(), device=self.device)
                tau_t[corner_idx] = 1.0
        tau_s = tau_s.clamp(0, 1)
        tau_t = tau_t.clamp(0, 1)
        tau_u = 0.5 * (tau_s + tau_t)

        # Use uniform t directly (no alpha-to-gamma warping) for
        # even coverage of all noise levels / node counts.
        s = tau_s
        u = tau_u
        t = tau_t

        # Corrupt at time s
        if self.use_insertion:
            aug = self.corrupt_augmented(X, E, node_mask, s)
            X_s, E_s = aug.X_s, aug.E_s
            noise_levels_s = aug.node_noise_levels
            insertion_times = aug.insertion_times
            xm = aug.active_node_mask
            em = aug.active_edge_mask
            nm_compact = aug.node_mask
            target_X_data = aug.target_X
            target_E_data = aug.target_E
        else:
            X1_oh = F.one_hot(X, self.num_node_classes).float()
            E1_oh = F.one_hot(E, self.num_edge_classes).float()
            x_mask_f = node_mask.unsqueeze(-1).float()
            e_mask_f = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                        ).unsqueeze(-1).float()
            X1_oh = X1_oh * x_mask_f
            E1_oh = E1_oh * e_mask_f
            X_s, E_s = self.interpolate_zs(X1_oh, E1_oh, s, node_mask)
            noise_levels_s = None
            insertion_times = None
            xm = node_mask
            diag_eye = torch.eye(
                n, device=self.device, dtype=torch.bool).unsqueeze(0)
            em = (node_mask.unsqueeze(2)
                  & node_mask.unsqueeze(1)) & ~diag_eye
            nm_compact = node_mask
            target_X_data = X1_oh
            target_E_data = E1_oh

        # Diagonal target
        if self.teacher_model is not None and has_diag:
            nl_d = (noise_levels_s[idx_d]
                    if noise_levels_s is not None else None)
            tgt_X_d, tgt_E_d = self.teacher_forward(
                X_s[idx_d], E_s[idx_d], s[idx_d],
                nm_compact[idx_d], nl_d)
        else:
            tgt_X_d = target_X_data[idx_d]
            tgt_E_d = target_E_data[idx_d]
        tgt_X_d = stopgrad(tgt_X_d)
        tgt_E_d = stopgrad(tgt_E_d)

        # adaptive kl loss weighting (eqs 44-46): rescale each forward-ce term
        # (nodes and edges, each its own simplex) by the detached
        # simplex-mismatch weight w = (||q-p||^2 + c)^-r. off by default
        adaptive_kl = getattr(ac, 'adaptive_kl_weighting', False)
        akl_c = float(getattr(ac, 'adaptive_kl_c', 1e-6))
        akl_r = float(getattr(ac, 'adaptive_kl_r', 0.5))

        def _apply_akl(ce, log_q, target):
            if not adaptive_kl:
                return ce
            return adaptive_kl_weight(log_q.exp(), target, akl_c, akl_r) * ce

        # Student prediction D_{s,t} for FULL batch
        if self.insertion_head is not None and self.use_insertion:
            X_logits, E_logits, hidden_X = self.forward_net(
                X_s, E_s, s, tau_t, nm_compact, noise_levels_s,
                return_hidden=True)
            ins_loss = self._compute_insertion_loss(
                hidden_X, s, aug)
        else:
            X_logits, E_logits = self.forward_net(
                X_s, E_s, s, tau_t, nm_compact, noise_levels_s)
            ins_loss = torch.tensor(0.0, device=self.device)
        log_X_st = X_logits.log_softmax(-1)
        log_E_st = E_logits.log_softmax(-1)

        # Diagonal loss
        if has_diag:
            diag_loss_X = -(tgt_X_d * log_X_st[idx_d]).sum(-1)
            diag_loss_E = -(tgt_E_d * log_E_st[idx_d]).sum(-1)
            diag_loss_X = _apply_akl(diag_loss_X, log_X_st[idx_d], tgt_X_d)
            diag_loss_E = _apply_akl(diag_loss_E, log_E_st[idx_d], tgt_E_d)
        else:
            diag_loss_X = X_s.new_zeros(0, n)
            diag_loss_E = X_s.new_zeros(0, n, n)

        # Off-diagonal PSD loss
        if has_offdiag:
            _fwd = (self.forward_net_ema
                    if getattr(ac, "use_ema_for_psd_target", False)
                    else self.forward_net)
            psd_eps = 1e-8
            with torch.no_grad():
                X_s_od = X_s[idx_o]
                E_s_od = E_s[idx_o]
                nm_od = nm_compact[idx_o]
                s_od = s[idx_o]
                u_od = u[idx_o]
                t_od = t[idx_o]
                tau_s_o = tau_s[idx_o]
                tau_u_o = tau_u[idx_o]
                tau_t_o = tau_t[idx_o]
                nl_s_od = (noise_levels_s[idx_o]
                           if noise_levels_s is not None else None)
                ins_od = (insertion_times[idx_o]
                          if insertion_times is not None else None)

                # D_{s,u}
                Xlo_su, Elo_su = _fwd(
                    X_s_od, E_s_od, s_od, tau_u_o, nm_od, nl_s_od)
                D_su_X = Xlo_su.softmax(-1)
                D_su_E = Elo_su.softmax(-1)

                # ODE step to midpoint u
                s3 = s_od.view(-1, 1, 1)
                u3 = u_od.view(-1, 1, 1)
                frac1_x = (1 - u3) / (1 - s3 + psd_eps)
                frac2_x = (u3 - s3) / (1 - s3 + psd_eps)
                X_u = frac1_x * X_s_od + frac2_x * D_su_X

                s4 = s_od.view(-1, 1, 1, 1)
                u4 = u_od.view(-1, 1, 1, 1)
                t4 = t_od.view(-1, 1, 1, 1)
                frac1_e = (1 - u4) / (1 - s4 + psd_eps)
                frac2_e = (u4 - s4) / (1 - s4 + psd_eps)
                E_u = frac1_e * E_s_od + frac2_e * D_su_E

                # Re-mask & symmetrize
                xm_od = nm_od.unsqueeze(-1).float()
                em_od = (nm_od.unsqueeze(2) * nm_od.unsqueeze(1)
                         ).unsqueeze(-1).float()
                X_u = X_u * xm_od
                E_u = E_u * em_od
                E_u = (E_u + E_u.transpose(1, 2)) / 2

                # Noise levels at midpoint u
                if self.use_insertion and ins_od is not None:
                    nl_u_od, _ = compute_graph_noise_levels_at_time(
                        u[idx_o], ins_od, nm_od)
                else:
                    nl_u_od = None

                # D_{u,t}
                Xlo_ut, Elo_ut = _fwd(
                    X_u, E_u, u_od, tau_t_o, nm_od, nl_u_od)
                D_ut_X = Xlo_ut.softmax(-1)
                D_ut_E = Elo_ut.softmax(-1)

                # PSD lambda
                t3 = t_od.view(-1, 1, 1)
                lam_x = ((1 - t3) * (u3 - s3)
                         / ((1 - u3) * (t3 - s3) + psd_eps))
                lam_e = ((1 - t4) * (u4 - s4)
                         / ((1 - u4) * (t4 - s4) + psd_eps))

                tgt_X_o = stopgrad(
                    lam_x * D_su_X + (1 - lam_x) * D_ut_X)
                tgt_E_o = stopgrad(
                    lam_e * D_su_E + (1 - lam_e) * D_ut_E)

            offdiag_loss_X = -(tgt_X_o * log_X_st[idx_o]).sum(-1)
            offdiag_loss_E = -(tgt_E_o * log_E_st[idx_o]).sum(-1)
            offdiag_loss_X = _apply_akl(offdiag_loss_X, log_X_st[idx_o], tgt_X_o)
            offdiag_loss_E = _apply_akl(offdiag_loss_E, log_E_st[idx_o], tgt_E_o)
        else:
            offdiag_loss_X = X_s.new_zeros(0, n)
            offdiag_loss_E = X_s.new_zeros(0, n, n)

        # Combine
        loss_X = torch.zeros(B, n, device=self.device)
        loss_E = torch.zeros(B, n, n, device=self.device)
        if has_diag:
            loss_X[idx_d] = diag_loss_X
            loss_E[idx_d] = diag_loss_E
        if has_offdiag:
            loss_X[idx_o] = offdiag_loss_X
            loss_E[idx_o] = offdiag_loss_E

        # Log sub-losses for monitoring (training only)
        if train_mode:
            if has_diag:
                d_x = (diag_loss_X * xm[idx_d].float()).sum() / (
                    xm[idx_d].float().sum().clamp(1))
                d_e = (diag_loss_E * em[idx_d].float()).sum() / (
                    em[idx_d].float().sum().clamp(1))
                self.log("train/diag_loss",
                         d_x + self.lambda_E * d_e,
                         prog_bar=True, sync_dist=True)
            if has_offdiag:
                o_x = (offdiag_loss_X * xm[idx_o].float()).sum() / (
                    xm[idx_o].float().sum().clamp(1))
                o_e = (offdiag_loss_E * em[idx_o].float()).sum() / (
                    em[idx_o].float().sum().clamp(1))
                self.log("train/offdiag_loss",
                         o_x + self.lambda_E * o_e,
                         prog_bar=True, sync_dist=True)

        return loss_X, loss_E, xm, em, ins_loss

    # Sampling

    @torch.inference_mode()
    def generate_samples(self, batch_size, num_steps=None):
        """Flow map D_{s,t} for graphs.

        Insertion modes:
          - learned_insertion + insertion_head: head predicts per-node
            activation; activations applied BEFORE the flow-map step
            so D_{s,t} covers newly-activated nodes too.
          - use_insertion (no head): legacy pre-sampled per-node
            insertion times, sorted for contiguous activation.
        """
        if num_steps is None:
            num_steps = getattr(self.config.sampling, "steps", 1)
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]

        # few-step sampler knobs (default off = legacy). insert_substeps>0
        # grows the graph over thin in-marginal bands instead of one thick
        # sigma=1 band; t_denoise_min relabels the first step's denoise
        # source off pure noise. see configs/config.yaml sampling block.
        sc = self.config.sampling
        legacy_grid = bool(getattr(sc, "legacy_uniform_grid", False))
        insert_substeps = int(getattr(sc, "insert_substeps", 0) or 0)
        force_sub = bool(getattr(sc, "force_insert_substeps", False))
        t_denoise_min = float(getattr(sc, "t_denoise_min", 0.0))
        # final-step noise removal: re-read x0 with active nodes forced to
        # sigma->0 so under-denoised (just-inserted) nodes give their clean
        # guess instead of the intermediate-noise attractor. helps few-step.
        noise_removal = getattr(sc, "noise_removal", None) not in (
            None, "none", False)
        schedule = self.insertion_schedule
        insert_end = (float(getattr(schedule, "insert_end", 1.0))
                      if schedule is not None else 1.0)
        use_substeps_grid = (self.use_insertion and not legacy_grid
                             and insert_substeps > 0
                             and (num_steps == 1 or force_sub))

        if num_steps == 1 and not use_substeps_grid:
            return self._sample_one_step(batch_size)

        B = batch_size
        Cx = self.num_node_classes
        Ce = self.num_edge_classes
        device = self.device
        gamma = getattr(self.config.sampling, "gamma", 0.0)

        use_insertion_head = (self.learned_insertion
                              and self.insertion_head is not None
                              and self.use_insertion)
        n_target = None

        if use_insertion_head:
            n_max = int(self.max_n_nodes)
            n_nodes = None
            if n_max == 0:
                return []
            node_mask = torch.ones(B, n_max, device=device, dtype=torch.bool)
        else:
            n_nodes = self.sample_n_nodes(B, device)
            n_max = n_nodes.max().item()
            if n_max == 0:
                return []
            node_arange = torch.arange(n_max, device=device).unsqueeze(0)
            node_mask = (node_arange < n_nodes.unsqueeze(1))

        # Gaussian-latent prior.
        noise_scale = self.noise_scale
        X = noise_scale * torch.randn(B, n_max, Cx, device=device)
        E = noise_scale * torch.randn(B, n_max, n_max, Ce, device=device)
        E = (E + E.transpose(1, 2)) / 2
        x_mask_f = node_mask.unsqueeze(-1).float()
        e_mask_f = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                    ).unsqueeze(-1).float()
        X = X * x_mask_f
        E = E * e_mask_f
        diag = torch.eye(n_max, device=device,
                         dtype=torch.bool).unsqueeze(0).unsqueeze(-1)
        E = E * (~diag).float()

        if use_insertion_head:
            # InsertionHead drives activation dynamically.
            active = torch.zeros(B, n_max, device=device, dtype=torch.bool)
            ins_times = torch.full((B, n_max), 2.0, device=device)
            # 'distribution' mode takes the TOTAL from the schedule, so it
            # needs a per-sample target count even in head mode.
            if self.insertion_head_mode == "distribution":
                n_target = self.sample_n_nodes(B, device).clamp(max=n_max)
        elif self.use_insertion:
            # Legacy pre-sampled times (sorted for contiguous activation).
            ins_times = torch.full((B, n_max), 2.0, device=device)
            for b_idx in range(B):
                nn = n_nodes[b_idx].item()
                if nn > 0:
                    t_ins = _sample_insertion_times_from_schedule(
                        (nn,), device, self.insertion_schedule)
                    t_ins_sorted, _ = torch.sort(t_ins)
                    ins_times[b_idx, :nn] = t_ins_sorted
            active = torch.zeros(B, n_max, device=device, dtype=torch.bool)
        else:
            ins_times = None
            active = node_mask.clone()

        # Time grid. Default: uniform (no alpha-to-gamma warping). With
        # insert_substeps or insert_end<1, decouple insertion from denoise:
        # place insertion nodes at equal insertion-cdf mass over
        # [0, insert_end] (schedule.inv of a uniform cdf grid, matching how
        # tau is drawn in training) so every forward stays in-marginal.
        if use_substeps_grid:
            ins_cdf = torch.linspace(
                0.0, 1.0, insert_substeps + 1, device=device)
            t_ins = schedule.inv(ins_cdf)
            if insert_end < 1.0:
                t_den = torch.linspace(
                    insert_end, 1.0, num_steps + 1, device=device)
                t_grid = torch.cat([t_ins[:-1], t_den])
            else:
                t_grid = t_ins
            decoupled = True
        elif (self.use_insertion and not legacy_grid
              and insert_end < 1.0 and num_steps > 1):
            cdf = torch.linspace(0.0, 1.0, num_steps, device=device)
            t_ins = schedule.inv(cdf)
            t_grid = torch.cat([t_ins, torch.ones(1, device=device)])
            decoupled = True
        else:
            t_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
            decoupled = False
        n_steps = t_grid.numel() - 1

        for i in range(n_steps):
            t_curr = t_grid[i].expand(B)
            t_next = t_grid[i + 1].expand(B)
            dt = t_next - t_curr

            sigma_target = 1.0 - t_next
            sigma_tilde = sigma_target * torch.sqrt(
                torch.tensor(1.0 - gamma ** 2))
            t_tilde = 1.0 - sigma_tilde

            # denoise-source clip (t_denoise_min): on the first step only,
            # raise the denoise source time so the denoiser never conditions
            # on the full-length ~pure-noise (sigma=1) state training rarely
            # produces. insertion still uses the true t_curr.
            t_src = t_curr
            if i == 0 and t_denoise_min > 0.0:
                t_src = torch.minimum(
                    torch.clamp(t_curr, min=t_denoise_min), t_tilde - 1e-4)

            # FlexMDM gap-Poisson insertion BEFORE the denoiser
            # Cost: one extra forward pass per step for hidden states.
            # decoupled grids insert while t_curr < insert_end (past that the
            # schedule rate is 0); the legacy uniform grid keeps insertion off
            # only the final readout step.
            do_insert = use_insertion_head and (
                (float(t_grid[i]) < insert_end - 1e-9) if decoupled
                else (i != n_steps - 1))
            if do_insert:
                noise_levels_pre = torch.ones(B, n_max, device=device)
                if active.any():
                    nl_pre, _ = compute_graph_noise_levels_at_time(
                        t_curr, ins_times.clamp(max=1.0), active)
                    noise_levels_pre = torch.where(
                        active, nl_pre, noise_levels_pre)
                # Per-batch: any element with no active node falls
                # back to node_mask so attention has ≥1 valid position
                # (avoids DeFoG masked_softmax NaN).
                fwd_mask_pre = active.clone()
                no_act_pb = ~fwd_mask_pre.any(dim=1)
                if no_act_pb.any():
                    fwd_mask_pre[no_act_pb] = node_mask[no_act_pb]
                _, _, hidden_X = self.forward_net(
                    X, E, t_curr, t_tilde, fwd_mask_pre,
                    noise_levels_pre, return_hidden=True)

                X, E, active, ins_times = self._gap_poisson_and_scatter(
                    X, E, active, ins_times, hidden_X,
                    t_curr, dt, diag, n_max, n_target=n_target)
            elif not use_insertion_head and self.use_insertion:
                if i == n_steps - 1:
                    active = node_mask
                else:
                    active = (ins_times <= t_curr.unsqueeze(1)) & node_mask
            # (not use_insertion case: active stays = node_mask)

            # Noise levels (post-insertion) at the denoise source time
            if self.use_insertion:
                noise_levels = torch.ones(B, n_max, device=device)
                if active.any():
                    nl, _ = compute_graph_noise_levels_at_time(
                        t_src, ins_times.clamp(max=1.0), active)
                    noise_levels = torch.where(active, nl, noise_levels)
            else:
                noise_levels = None

            # Forward D_{s,t} on (expanded) post-insertion state
            # Skip if no batch has any active node — DeFoG's
            # masked_softmax NaNs on an all-False row.
            if self.use_insertion and not active.any():
                if i == n_steps - 1:
                    break
                continue

            fwd_mask = active if self.use_insertion else node_mask
            if self.use_insertion:
                no_act_pb = ~fwd_mask.any(dim=1)
                if no_act_pb.any():
                    fwd_mask = fwd_mask.clone()
                    fwd_mask[no_act_pb] = node_mask[no_act_pb]
            X_logits, E_logits = self.forward_net(
                X, E, t_src, t_tilde, fwd_mask, noise_levels)
            D_X = X_logits.softmax(-1)
            D_E = E_logits.softmax(-1)

            if i == n_steps - 1:
                if self.use_insertion and noise_removal and active.any():
                    nr = torch.where(
                        active, torch.zeros_like(noise_levels),
                        torch.ones_like(noise_levels))
                    Xl, El = self.forward_net(
                        X, E, t_src, t_tilde, fwd_mask, nr)
                    D_X, D_E = Xl.softmax(-1), El.softmax(-1)
                X, E = D_X, D_E
                break

            # Flow map step over all active positions (from t_src)
            psd_eps = 1e-8
            w_z_x = ((1.0 - t_tilde.view(-1, 1, 1))
                     / (1.0 - t_src.view(-1, 1, 1) + psd_eps))
            w_D_x = ((t_tilde.view(-1, 1, 1) - t_src.view(-1, 1, 1))
                     / (1.0 - t_src.view(-1, 1, 1) + psd_eps))
            X_new = w_z_x * X + w_D_x * D_X

            w_z_e = ((1.0 - t_tilde.view(-1, 1, 1, 1))
                     / (1.0 - t_src.view(-1, 1, 1, 1) + psd_eps))
            w_D_e = ((t_tilde.view(-1, 1, 1, 1)
                      - t_src.view(-1, 1, 1, 1))
                     / (1.0 - t_src.view(-1, 1, 1, 1) + psd_eps))
            E_new = w_z_e * E + w_D_e * D_E

            if self.use_insertion:
                # Active: flow-map update; Inactive: fresh Gaussian
                # noise from the prior.
                active_x = active.unsqueeze(-1)
                active_e = (active.unsqueeze(2)
                            & active.unsqueeze(1)).unsqueeze(-1)
                fresh_X = noise_scale * torch.randn_like(X)
                fresh_E = noise_scale * torch.randn_like(E)
                fresh_E = (fresh_E + fresh_E.transpose(1, 2)) / 2
                X = torch.where(active_x, X_new, fresh_X)
                E = torch.where(active_e, E_new, fresh_E)
            else:
                X = X_new
                E = E_new

            X = X * x_mask_f
            E = E * e_mask_f
            E = (E + E.transpose(1, 2)) / 2
            E = E * (~diag).float()

        X_int = self._argmax_node_types(X)
        E_int = E.argmax(dim=-1)
        E_int = torch.triu(E_int, diagonal=1)
        E_int = E_int + E_int.transpose(1, 2)

        # Final lengths: in FlexMDM mode the head determines length;
        # in legacy mode it's the pre-sampled n_nodes.
        if use_insertion_head:
            final_lens = active.sum(dim=1).cpu().tolist()
        else:
            final_lens = n_nodes.cpu().tolist()

        molecules = []
        for i in range(B):
            nn = int(final_lens[i])
            if nn == 0:
                continue
            molecules.append(
                (X_int[i, :nn].cpu(), E_int[i, :nn, :nn].cpu()))
        return molecules

    def _sample_one_step(self, batch_size):
        """One-step generation: D_{0→1} directly.

        When the FlexMDM insertion head is available, run it once at
        t=0 with dt=1 to grow the active set BEFORE the denoiser. This
        keeps the denoiser's input on the training distribution
        (active subset with per-node noise levels), instead of feeding
        all buffer positions as active with noise_level=1 — a
        configuration the FlexMDM corruption never produces at s=0.
        """
        device = self.device
        B = batch_size
        Cx = self.num_node_classes
        Ce = self.num_edge_classes
        noise_scale = self.noise_scale

        use_insertion_head = (self.learned_insertion
                              and self.insertion_head is not None
                              and self.use_insertion)
        n_target = None

        if use_insertion_head:
            n_max = int(self.max_n_nodes)
            if n_max == 0:
                return []
            node_mask = torch.ones(
                B, n_max, device=device, dtype=torch.bool)
            n_nodes = None
        else:
            n_nodes = self.sample_n_nodes(B, device)
            n_max = n_nodes.max().item()
            if n_max == 0:
                return []
            arange = torch.arange(n_max, device=device).unsqueeze(0)
            node_mask = (arange < n_nodes.unsqueeze(1))

        # Gaussian-latent prior.
        X = noise_scale * torch.randn(B, n_max, Cx, device=device)
        E = noise_scale * torch.randn(B, n_max, n_max, Ce, device=device)
        E = (E + E.transpose(1, 2)) / 2
        x_mask = node_mask.unsqueeze(-1).float()
        e_mask = (node_mask.unsqueeze(2) * node_mask.unsqueeze(1)
                  ).unsqueeze(-1).float()
        X = X * x_mask
        E = E * e_mask
        diag_m = torch.eye(n_max, device=device,
                           dtype=torch.bool).unsqueeze(0).unsqueeze(-1)
        E = E * (~diag_m).float()

        s = torch.zeros(B, device=device)
        t = torch.ones(B, device=device)

        if use_insertion_head:
            active = torch.zeros(
                B, n_max, device=device, dtype=torch.bool)
            ins_times = torch.full((B, n_max), 2.0, device=device)
            if self.insertion_head_mode == "distribution":
                n_target = self.sample_n_nodes(B, device).clamp(max=n_max)
            t_curr = torch.zeros(B, device=device)
            dt = torch.ones(B, device=device)

            # Empty-active fallback: feed node_mask so attention has
            # ≥1 valid position (DeFoG masked_softmax NaNs on all-False).
            noise_levels_pre = torch.ones(B, n_max, device=device)
            _, _, hidden_X = self.forward_net(
                X, E, t_curr, t_curr, node_mask,
                noise_levels_pre, return_hidden=True)

            X, E, active, ins_times = self._gap_poisson_and_scatter(
                X, E, active, ins_times, hidden_X,
                t_curr, dt, diag_m, n_max, n_target=n_target)

            if not active.any():
                return []

            fwd_mask = active.clone()
            no_act_pb = ~fwd_mask.any(dim=1)
            if no_act_pb.any():
                fwd_mask[no_act_pb] = node_mask[no_act_pb]

            # Freshly-inserted positions have ins_time≈0, so at s=0 their
            # noise_level = 1 (full noise) — the OOD state training never
            # produces. t_denoise_min>0 relabels the source off pure noise:
            # tell active nodes they're at sigma(t_denoise_min) instead.
            t_denoise_min = float(getattr(
                self.config.sampling, "t_denoise_min", 0.0))
            if t_denoise_min > 0.0:
                s = torch.full((B,), t_denoise_min, device=device)
                nl, _ = compute_graph_noise_levels_at_time(
                    s, ins_times.clamp(max=1.0), active)
                noise_levels = torch.where(active, nl, torch.ones_like(nl))
            else:
                noise_levels = torch.ones(B, n_max, device=device)

            # final-step noise removal: re-read x0 with active nodes at
            # sigma->0 so under-denoised just-inserted nodes give clean guesses.
            noise_removal = getattr(
                self.config.sampling, "noise_removal", None) not in (
                    None, "none", False)
            if noise_removal and active.any():
                nr = torch.where(
                    active, torch.zeros_like(noise_levels),
                    torch.ones_like(noise_levels))
                X_logits, E_logits = self.forward_net(
                    X, E, s, t, fwd_mask, nr)
            else:
                X_logits, E_logits = self.forward_net(
                    X, E, s, t, fwd_mask, noise_levels)
        else:
            nl = (torch.ones(B, n_max, device=device) * node_mask.float()
                  if self.use_insertion else None)
            X_logits, E_logits = self.forward_net(
                X, E, s, t, node_mask, nl)

        X_int = self._argmax_node_types(X_logits)
        E_int = E_logits.argmax(-1)
        E_int = torch.triu(E_int, diagonal=1)
        E_int = E_int + E_int.transpose(1, 2)

        if use_insertion_head:
            final_lens = active.sum(dim=1).cpu().tolist()
        else:
            final_lens = n_nodes.cpu().tolist()

        molecules = []
        for i in range(B):
            nn = int(final_lens[i])
            if nn == 0:
                continue
            molecules.append(
                (X_int[i, :nn].cpu(), E_int[i, :nn, :nn].cpu()))
        return molecules

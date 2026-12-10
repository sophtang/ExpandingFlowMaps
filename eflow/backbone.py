"""expanding flow backbone: dit with per-position noise level embeddings."""

import math
import os
import typing

import einops
import flash_attn
import flash_attn.layers.rotary
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from flm.models import dit as flm_dit

# re-export flm components
Rotary = flm_dit.Rotary
TimestepEmbedder = flm_dit.TimestepEmbedder
EmbeddingLayer = flm_dit.EmbeddingLayer
DDiTBlock = flm_dit.DDiTBlock
DDiTFinalLayer = flm_dit.DDiTFinalLayer
LayerNorm = flm_dit.LayerNorm
apply_rotary_pos_emb = flm_dit.apply_rotary_pos_emb

from eflow.weight import LossWeightingNetwork
modulate_fused = flm_dit.modulate_fused
bias_dropout_add_scale_fused_train = flm_dit.bias_dropout_add_scale_fused_train
bias_dropout_add_scale_fused_inference = flm_dit.bias_dropout_add_scale_fused_inference


env_val = os.getenv('DIT_USE_COMPILE', '0').lower()
USE_COMPILE = env_val in ['1', 'true', 'yes', 'on']

if USE_COMPILE:
    torch_compile_deco = torch.compile(
        model=None, mode=None, dynamic=False,
        options={"max_autotune": True, "triton.cudagraphs": False})
else:
    torch_compile_deco = lambda x: x


class PerPositionTimeEmbedder(nn.Module):
    """embed per-position noise levels sigma_i: (B, L) -> (B, L, hidden_size)."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """sinusoidal embedding for arbitrary-shaped float input -> (*t.shape, dim)."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        t_flat = t.reshape(-1).float()
        args = t_flat[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.reshape(*t.shape, dim)

    def forward(self, sigma):
        """sigma: (B, L) -> (B, L, hidden_size)."""
        freq = self.timestep_embedding(sigma, self.frequency_embedding_size)
        return self.mlp(freq)


def jump_kernel_elbo(x_true, y_pred, eps=1e-6):
    """poisson jump-kernel elbo (bregman divergence), element-wise."""
    x_safe = torch.clamp(x_true.float(), min=eps)
    y_safe = torch.clamp(y_pred.float(), min=eps)
    return y_safe - x_safe + x_safe * (torch.log(x_safe) - torch.log(y_safe))


class ScalarLengthHead(nn.Module):
    """per-position scalar head predicting expected insertion count."""

    def __init__(self, d_model: int, max_val: int,
                 cond_dim: int | None = None):
        super().__init__()
        self.has_cond = cond_dim is not None
        if self.has_cond:
            self.adaLN = nn.Linear(cond_dim, 2 * d_model, bias=True)
            nn.init.zeros_(self.adaLN.weight)
            nn.init.zeros_(self.adaLN.bias)
        self.norm = LayerNorm(d_model)
        self.proj1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(d_model, 1)
        self.softplus = nn.Softplus()
        self.max_val = max_val

    def forward(self, x: torch.Tensor,
                c: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, D), c: (B, D_c) -> (B, L) non-negative counts."""
        x_fp32 = x.float()
        if self.has_cond and c is not None:
            c_fp32 = c.float()
            # c is (B, D_c) global (broadcast over L) or (B, L, D_c) per-position
            mod = self.adaLN(c_fp32)
            if mod.ndim == 2:
                mod = mod[:, None]
            shift, scale = mod.chunk(2, dim=-1)
            x_fp32 = modulate_fused(self.norm(x_fp32), shift, scale)
        else:
            x_fp32 = self.norm(x_fp32)
        s = self.proj2(self.act(self.proj1(x_fp32)))
        out = self.softplus(s).squeeze(-1) * self.max_val
        return out.to(x.dtype)


class InsertionHead(nn.Module):
    """per-gap expected insertion counts (flexmdm-style), output (B, L+1).

    gap g (0 <= g < L) is the gap before xt position g; gap L is the
    trailing gap. hidden i predicts gap i via mlp; a separate
    learnable/cond-conditioned scalar predicts the trailing gap.
    """

    def __init__(self, d_model: int, cond_dim: int | None = None,
                 use_m_conditioning: bool = False,
                 init_gap_rate: float | None = None):
        super().__init__()
        self.has_cond = cond_dim is not None
        if self.has_cond:
            # no zero-init: head has no skip path from cond, so zero-init
            # kills the time signal and collapses to a t-independent constant
            self.adaLN = nn.Linear(cond_dim, 2 * d_model, bias=True)
            self.trailing = nn.Linear(cond_dim, 1)
        else:
            self.trailing = nn.Parameter(torch.zeros(1))
        self.norm = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # optional M(s,t) input for 'conditioned_count' mode: embed the
        # schedule-derived total expected insertions into the cond vector
        if use_m_conditioning and self.has_cond:
            self.m_embed = TimestepEmbedder(cond_dim)
        else:
            self.m_embed = None

        # bias the per-gap output toward a constant prior rate (#2): zero the
        # final projection so every gap starts at softplus(b0)=init_gap_rate
        # instead of position-dependent noise that the sparse-target elbo then
        # collapses to ~0. for 'distribution' mode the constant cancels under
        # softmax -> a uniform placement prior (still removes positional bias).
        if init_gap_rate is not None:
            b0 = math.log(math.expm1(float(init_gap_rate)))  # inv-softplus
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.constant_(self.mlp[-1].bias, b0)
            if self.has_cond:
                nn.init.zeros_(self.trailing.weight)
                nn.init.constant_(self.trailing.bias, b0)
            else:
                nn.init.constant_(self.trailing, b0)

    def forward(self, x: torch.Tensor,
                c: torch.Tensor | None = None,
                m_value: torch.Tensor | None = None,
                return_logits: bool = False) -> torch.Tensor:
        """predict per-gap insertion counts -> (B, L+1).

        m_value: (B,) optional total expected insertions, only used with
        use_m_conditioning. return_logits: skip softplus, return raw values.
        """
        x_fp32 = x.float()
        B = x_fp32.shape[0]
        if self.has_cond and c is not None:
            c_fp32 = c.float()
            if self.m_embed is not None and m_value is not None:
                c_fp32 = c_fp32 + self.m_embed(m_value.float())
            # c is (B, D_c) global (broadcast over L) or (B, L, D_c) per-position
            mod = self.adaLN(c_fp32)
            if mod.ndim == 2:
                mod = mod[:, None]
            shift, scale = mod.chunk(2, dim=-1)
            x_fp32 = modulate_fused(self.norm(x_fp32), shift, scale)
            # trailing gap = one scalar/sample: collapse a per-position cond to
            # (B, D_c) so self.trailing -> (B, 1). global cond passes through.
            c_trail = c_fp32.mean(dim=1) if c_fp32.ndim == 3 else c_fp32
            trailing = self.trailing(c_trail)  # (B, 1)
        else:
            x_fp32 = self.norm(x_fp32)
            trailing = self.trailing.view(1, 1).expand(B, 1)
        # hidden i predicts the gap before position i
        gap_left = self.mlp(x_fp32).squeeze(-1)  # (B, L)
        rates = torch.cat([gap_left, trailing], dim=1)  # (B, L+1)
        if return_logits:
            return rates.to(x.dtype)
        rates = F.softplus(rates)
        return rates.to(x.dtype)


class LengthHead(nn.Module):
    """per-sequence target-length belief -> E[L_target], for self-limiting
    insertion (option B / FlexMDM-style length control).

    the per-gap InsertionHead predicts local counts with no global length anchor,
    so at sampling it over-inserts to the buffer (positive feedback). this head
    pools the active pre-output hiddens (+ time cond) and predicts a posterior
    over the sequence's TOTAL length; E[L_target] = softmax(logits) @ bin_centers.
    the sampler drives the insertion count from (E[L_target] - L_current), which
    -> 0 as the sequence fills (negative feedback -> stops at the target length).
    trained by cross-entropy against the true total length.
    """

    def __init__(self, d_model: int, cond_dim: int | None, max_length: int):
        super().__init__()
        self.max_length = int(max_length)
        self.has_cond = cond_dim is not None
        if self.has_cond:
            self.adaLN = nn.Linear(cond_dim, 2 * d_model, bias=True)
        # standard 2D LayerNorm: this head pools to (B, d), unlike the flm
        # LayerNorm which hardcodes a (B, L, d) weight broadcast.
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.max_length),  # one logit per possible length
        )
        # bin centers = 1..max_length (length L uses index L-1)
        self.register_buffer(
            'bin_centers',
            torch.arange(1, self.max_length + 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor,
                c: torch.Tensor | None = None,
                active_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, d) pre-output hiddens. returns length logits (B, max_length)."""
        x_fp32 = x.float()
        if active_mask is not None:
            m = active_mask.float().unsqueeze(-1)               # (B, L, 1)
            pooled = (x_fp32 * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            pooled = x_fp32.mean(1)                             # (B, d)
        pooled = self.norm(pooled)
        if self.has_cond and c is not None:
            c_fp32 = c.float().mean(1) if c.ndim == 3 else c.float()
            shift, scale = self.adaLN(c_fp32).chunk(2, dim=-1)
            pooled = pooled * (1 + scale) + shift
        return self.mlp(pooled)                                 # (B, max_length)

    def expected_length(self, logits: torch.Tensor) -> torch.Tensor:
        """E[L_target] under the softmax posterior. (B,)"""
        p = F.softmax(logits.float(), dim=-1)
        return (p * self.bin_centers).sum(-1)

    def initial_logits(self) -> torch.Tensor:
        """Predict total length at the empty source independently of the time grid."""
        empty = self.norm.weight.new_zeros((1, 1, self.norm.normalized_shape[0]))
        return self(empty)


class InsertionContentHead(nn.Module):
    """per-position context prior over the vocab: (B, L, d) -> (B, L, V).

    mirrors InsertionHead's adaLN(c) -> norm -> mlp readout on the shared
    pre-output hidden states, but emits vocab_size channels: mu_V[:, i] is a
    soft-token prior for a position seeded at the gap read out from hidden i.
    used to initialise freshly inserted flow positions at mu_V + noise instead
    of pure gaussian noise. the final projection is zero-initialised so mu_V=0
    at init (== the pure-noise source), keeping an flm warm-start faithful; the
    ce(mu_V, x1) aux loss grows it from there.
    """

    def __init__(self, d_model: int, vocab_size: int,
                 cond_dim: int | None = None):
        super().__init__()
        self.has_cond = cond_dim is not None
        if self.has_cond:
            self.adaLN = nn.Linear(cond_dim, 2 * d_model, bias=True)
        self.norm = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor,
                c: torch.Tensor | None = None) -> torch.Tensor:
        x_fp32 = x.float()
        if self.has_cond and c is not None:
            c_fp32 = c.float()
            mod = self.adaLN(c_fp32)
            if mod.ndim == 2:
                mod = mod[:, None]
            shift, scale = mod.chunk(2, dim=-1)
            x_fp32 = modulate_fused(self.norm(x_fp32), shift, scale)
        else:
            x_fp32 = self.norm(x_fp32)
        return self.mlp(x_fp32).to(x.dtype)  # (B, L, V)


class ExpandingDiT(nn.Module):
    """dit backbone with per-position noise level embeddings.

    each position i has noise level sigma_i added to token features; global
    time tau_s (and optional tau_t) conditions via adaLN as in standard dit.
    """

    def __init__(self, config, vocab_size: int):
        super().__init__()
        if isinstance(config, dict):
            config = omegaconf.OmegaConf.create(config)

        self.config = config
        self.vocab_size = vocab_size

        dim = config.model.hidden_size
        cond_dim = config.model.cond_dim
        n_heads = config.model.n_heads
        n_blocks = config.model.n_blocks
        dropout = config.model.dropout

        # interpolant geometry: 'linear' (V-dim one-hot, default) or
        # 'spherical' (d-dim unit-sphere embeddings, s-flm style)
        self.interpolant_type = getattr(
            config.algo, 'interpolant', 'linear')
        if self.interpolant_type == 'spherical':
            # token dictionary on the hypersphere; produces the clean
            # endpoint for slerp and the geometric anchors at sampling.
            # x_t is already a d-dim sphere point, fed straight to the blocks
            self.sphere_embed = nn.Embedding(vocab_size, dim)
            sphere_init = getattr(config.algo, 'sphere_init', 'ngpt')
            if sphere_init == 'random':
                nn.init.normal_(self.sphere_embed.weight, std=0.02)
            elif sphere_init == 'ngpt':
                nn.init.normal_(
                    self.sphere_embed.weight, std=1.0 / math.sqrt(dim))
            else:
                raise ValueError(sphere_init)
            self.vocab_embed = None
        else:
            # handles both discrete indices and continuous vectors
            self.vocab_embed = EmbeddingLayer(dim, vocab_size)
            self.sphere_embed = None

        self.noise_embed = PerPositionTimeEmbedder(dim)
        # zero-init the output projection so per-position noise starts as a
        # no-op; keeps an flm warm-start faithful (same trick as active_embed)
        nn.init.zeros_(self.noise_embed.mlp[-1].weight)
        nn.init.zeros_(self.noise_embed.mlp[-1].bias)

        # (B) per-position adaLN: instead of the additive per-position NOISE embed,
        # drive the adaLN conditioning PER-POSITION from the per-position TIME via
        # the same sigma_map/sigma_map_prime embedders flm uses globally -- so each
        # position "acts like flm's global time", making flm distillation consistent.
        # off by default (keeps the additive-noise path (A) intact for A/B).
        self.per_position_adaln = bool(getattr(
            config.algo, 'per_position_adaln', False))
        self.active_only_attention = config.algo.get('active_only_attention', False)

        # optional active/inactive embedding: disambiguates the σ≈1 boundary
        # where inactive (pure noise) and freshly-inserted slots collide
        if getattr(config.algo, 'use_active_embed', False):
            self.active_embed = nn.Embedding(2, dim)
            nn.init.zeros_(self.active_embed.weight)
        else:
            self.active_embed = None

        # global time conditioning: sigma_map for tau_s, sigma_map_prime for tau_t
        self.sigma_map = TimestepEmbedder(cond_dim)

        double_temb = getattr(config.algo, 'double_temb', True)
        if double_temb:
            self.sigma_map_prime = TimestepEmbedder(cond_dim)
            # zero-init so tau_t conditioning starts neutral (no-op at init)
            nn.init.zeros_(self.sigma_map_prime.mlp[-1].weight)
            nn.init.zeros_(self.sigma_map_prime.mlp[-1].bias)
        else:
            self.sigma_map_prime = None

        self.rotary_emb = Rotary(dim // n_heads)

        if getattr(config.algo, 'learnable_loss_weighting', False):
            # edm uncertainty weighting net (karras edm2). single- vs (s,t)
            # conditioning is decided at the call site: psd feeds a constant
            # second time (-> f(s)), esd feeds the real t (-> f(s,t)).
            self.learnable_loss_weighting = LossWeightingNetwork()
        else:
            self.learnable_loss_weighting = None

        self.blocks = nn.ModuleList([
            DDiTBlock(
                dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                adaLN=True, dropout=dropout)
            for _ in range(n_blocks)
        ])

        self.output_layer = DDiTFinalLayer(
            hidden_size=dim, out_channels=vocab_size,
            cond_dim=cond_dim, adaLN=True)

    def get_sphere_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """clean unit-sphere embeddings for token ids: (B, L) -> (B, L, d)."""
        return F.normalize(self.sphere_embed(token_ids), dim=-1)

    def renormalize_weights(self):
        """project the sphere embedding table back onto the unit sphere."""
        if self.sphere_embed is not None:
            self.sphere_embed.weight.data = F.normalize(
                self.sphere_embed.weight.data, dim=-1)

    def time_condition(self, sigma, noise_levels, sigma_prime=None, pp_time=None):
        """Build AdaLN conditioning independently of the token states."""
        if self.per_position_adaln:
            bsz, length = noise_levels.shape
            local = pp_time if pp_time is not None else 1.0 - noise_levels
            t_emb = self.sigma_map(local.reshape(-1)).reshape(bsz, length, -1)
        else:
            t_emb = self.sigma_map(sigma)
        if sigma_prime is not None:
            target_map = self.sigma_map_prime if self.sigma_map_prime is not None else self.sigma_map
            target = target_map(sigma_prime)
            t_emb = t_emb + (target.unsqueeze(1) if self.per_position_adaln else target)
        return F.silu(t_emb)

    @torch_compile_deco
    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        noise_levels: torch.Tensor,
        sigma_prime: torch.Tensor = None,
        use_jvp_attn: bool = False,
        return_hidden: bool = False,
        active_mask: torch.Tensor = None,
        pp_time: torch.Tensor = None,
        features_only: bool = False,
    ) -> torch.Tensor:
        """forward pass through the expanding flow dit.

        x: (B, L, V) continuous / (B, L) discrete (linear), or (B, L, d)
        sphere points (spherical). sigma: (B,) tau_s.
        noise_levels: (B, L) sigma_i. sigma_prime: (B,) optional tau_t.
        active_mask: (B, L) mask, only used when active_embed is enabled.
        pp_time: (B, L) per-position time for (B) per_position_adaln (the true
        per-position local time, un-warped by the mixing beta). when None the
        (B) path falls back to 1 - sigma_i (exact only for linear mixing).
        returns logits (B, L, V), or (logits, hidden, t_cond) if return_hidden.
        """
        # token embedding + per-position noise embedding
        if self.sphere_embed is not None:
            # spherical mode: x is already a (B, L, d) sphere point
            h = x
        else:
            h = self.vocab_embed(x)                  # (B, L, D)
        if not self.per_position_adaln:
            # (A) additive per-position NOISE embedding
            h = h + self.noise_embed(noise_levels)    # (B, L, D)
        if self.active_embed is not None and active_mask is not None:
            h = h + self.active_embed(active_mask.long())  # (B, L, D)

        t_cond = self.time_condition(sigma, noise_levels, sigma_prime, pp_time)

        rotary_cos_sin = self.rotary_emb(h)
        attention_mask = None
        if self.active_only_attention and active_mask is not None:
            if use_jvp_attn:
                raise ValueError("Active-only attention requires the FlashAttention path.")
            lengths = active_mask.sum(1, dtype=torch.int32)
            nonempty = lengths[lengths > 0]
            offsets = torch.nn.functional.pad(nonempty.cumsum(0, dtype=torch.int32), (1, 0))
            attention_mask = (active_mask, offsets, int(lengths.max()))

        # transformer blocks in bf16
        with torch.amp.autocast(device_type=h.device.type, dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(
                    h, rotary_cos_sin, c=t_cond,
                    use_jvp_attn=use_jvp_attn, active_attention=attention_mask)
            hidden = h  # pre-output-layer hidden states
            if features_only:
                return hidden, t_cond
            h = self.output_layer(h, c=t_cond)

        if return_hidden:
            return h, hidden, t_cond
        return h  # (B, L, V)

"""GPU-native cubic spline and argmax-schedule utilities."""

import torch
import torch.nn as nn
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import log_ndtr
from scipy.interpolate import CubicSpline


class TorchCubicSpline(nn.Module):
    """GPU-native cubic spline built from SciPy CubicSpline coefficients.

    Stores the knot positions and polynomial coefficients as GPU buffers
    so evaluation is entirely on-device with no CPU round-trip.  Supports
    both value and first-derivative evaluation, and is fully differentiable
    via PyTorch autograd (both forward- and reverse-mode).

    Parameters
    ----------
    scipy_spline : scipy.interpolate.CubicSpline
        A fitted SciPy CubicSpline object.
    """

    def __init__(self, scipy_spline):
        super().__init__()
        import numpy as np

        # knots: shape (n,) — the x-breakpoints
        x = np.ascontiguousarray(scipy_spline.x, dtype=np.float64)
        # coefficients: shape (4, n-1) — [a, b, c, d] per interval
        c = np.ascontiguousarray(scipy_spline.c, dtype=np.float64)

        self.register_buffer("_x", torch.from_numpy(x))
        self.register_buffer("_c", torch.from_numpy(c))

    def forward(self, t: torch.Tensor, nu: int = 0) -> torch.Tensor:
        """Evaluate the spline (nu=0) or its first derivative (nu=1).

        Parameters
        ----------
        t : Tensor
            Query points, any shape.  Values outside the knot range are
            clamped to the boundary intervals.
        nu : int
            0 for value, 1 for first derivative.
        """
        orig_dtype = t.dtype
        t = t.to(self._x.dtype)

        # Find interval index: searchsorted gives the insertion point,
        # subtract 1 to get the left knot, clamp to valid range.
        idx = torch.searchsorted(self._x, t, right=True) - 1
        idx = idx.clamp(0, self._c.shape[1] - 1)

        # Local coordinate within interval
        dt = t - self._x[idx]

        a = self._c[0][idx]
        b = self._c[1][idx]
        c = self._c[2][idx]
        d = self._c[3][idx]

        if nu == 0:
            # Horner: ((a*dt + b)*dt + c)*dt + d
            out = ((a * dt + b) * dt + c) * dt + d
        elif nu == 1:
            # Derivative: (3a*dt + 2b)*dt + c
            out = (3.0 * a * dt + 2.0 * b) * dt + c
        else:
            raise ValueError(f"Only nu=0 and nu=1 supported, got {nu}")

        return out.to(orig_dtype)


def build_argmax_schedule(K: int, n_points: int = 10000):
    """Build a cubic spline for the argmax-probability time schedule.

    Given vocab size *K*, numerically integrates the probability that
    argmax of a Gaussian-corrupted K-dim one-hot vector recovers the
    correct category, via Gauss-Hermite quadrature.  Returns a spline
    mapping prob_level -> data_weight (argmax recovery probability to
    the continuous data-mixing coefficient in the interpolant).

    Parameters
    ----------
    K : int
        Vocabulary size.
    n_points : int
        Number of grid points for the numerical integration.

    Returns
    -------
    CubicSpline
        Maps prob_level (argmax probability, 0..1) to data_weight
        (data coefficient in the interpolant, 0..1).
    """

    # Gauss-Hermite nodes/weights, converted to N(0,1) measure
    n_gh = 100
    xh, wh = hermgauss(n_gh)
    wh = wh / np.sqrt(np.pi)
    nodes = np.sqrt(2.0) * xh

    # Evaluate recovery probability on a uniform grid of data weights
    data_weight = np.linspace(0.0, 1.0, n_points)
    noise_scale = np.maximum(1.0 - data_weight, 1e-12)
    mean_shift = data_weight / noise_scale

    # Vectorised GH integration: shape (n_points, n_gh)
    log_cdf = log_ndtr(nodes[None, :] + mean_shift[:, None])
    prob_correct = np.sum(wh * np.exp((K - 1) * log_cdf), axis=-1)

    # Rescale so prob=0 at random chance (1/K) and prob=1 at perfect recovery
    prob_level = (K / (K - 1.0)) * (prob_correct - 1.0 / K)
    prob_level += (data_weight - 1.0) * 1e-10             # monotonicity nudge
    prob_level = np.clip(prob_level, 0.0, 1.0)

    # Inverse spline: prob_level -> data_weight  (needs strictly increasing x)
    order = np.argsort(prob_level)
    prob_uniq, first = np.unique(prob_level[order], return_index=True)
    return CubicSpline(prob_uniq, data_weight[order][first])

"""Stochastic interpolant schedules and derived coefficients."""

import logging
import math

import torch
from dataclasses import dataclass
from typing import Callable

# TorchCubicSpline and build_argmax_schedule are defined above in this module

logger = logging.getLogger(__name__)

_EPS = 1e-8  # numerical safety for divisions


def quadratic_patch(beta_base_fn, dbeta_base_fn, eps, right_eps=None):
    """Match the base value and slope at each join and pin the endpoints."""
    right_eps = eps if right_eps is None else right_eps
    if eps <= 0.0 or right_eps <= 0.0 or eps + right_eps >= 1.0:
        raise ValueError("Quadratic endpoint patches must have positive, disjoint widths.")
    b_eps = beta_base_fn(eps)
    db_eps = dbeta_base_fn(eps)
    a_L = (db_eps * eps - b_eps) / eps**2
    b_L = (2 * b_eps - db_eps * eps) / eps

    right_join = 1 - right_eps
    b_1me = beta_base_fn(right_join)
    db_1me = dbeta_base_fn(right_join)
    c2_R = (1 - b_1me - db_1me * right_eps) / right_eps**2
    c1_R = db_1me + 2 * c2_R * right_eps

    def beta_patched(t_arr):
        out = beta_base_fn(t_arr)
        if isinstance(out, torch.Tensor):
            left = a_L * t_arr**2 + b_L * t_arr
            u = t_arr - 1
            right = 1 + c1_R * u + c2_R * u**2
            out = torch.where(t_arr < eps, left, out)
            out = torch.where(t_arr > right_join, right, out)
            return out

        out = out.copy()
        mask_L = t_arr < eps
        tl = t_arr[mask_L]
        out[mask_L] = a_L * tl**2 + b_L * tl
        mask_R = t_arr > right_join
        tr = t_arr[mask_R]
        u = tr - 1
        out[mask_R] = 1 + c1_R * u + c2_R * u**2
        return out

    def dbeta_patched(t_arr):
        out = dbeta_base_fn(t_arr)
        if isinstance(out, torch.Tensor):
            left = 2 * a_L * t_arr + b_L
            u = t_arr - 1
            right = c1_R + 2 * c2_R * u
            out = torch.where(t_arr < eps, left, out)
            out = torch.where(t_arr > right_join, right, out)
            return out

        out = out.copy()
        mask_L = t_arr < eps
        tl = t_arr[mask_L]
        out[mask_L] = 2 * a_L * tl + b_L
        mask_R = t_arr > right_join
        tr = t_arr[mask_R]
        u = tr - 1
        out[mask_R] = c1_R + 2 * c2_R * u
        return out

    return beta_patched, dbeta_patched, {"f'(0)": b_L, "g'(1)": c1_R}


@dataclass
class Interpolant:
    """Stochastic interpolant I_t(x0, x1) = alpha(t)*x0 + beta(t)*x1.

    In block-sampling mode all flow math operates on generation tokens only
    (B, G, V), so no masking is needed — x0 is pure noise and x1 is the
    target one-hot for the generation positions.
    """

    alpha: Callable[[torch.Tensor], torch.Tensor]
    beta: Callable[[torch.Tensor], torch.Tensor]
    dalpha_dt: Callable[[torch.Tensor], torch.Tensor]
    dbeta_dt: Callable[[torch.Tensor], torch.Tensor]
    _spline: TorchCubicSpline | None = None

    def to(self, device):
        """Move spline buffers to *device* (no-op if no spline)."""
        if self._spline is not None:
            self._spline = self._spline.to(device)
        return self

    def __call__(self, x0, x1, t):
        """t: (B,1) or scalar. Returns interpolated state (B, G, V)."""
        if torch.is_floating_point(x1):
            return self.alpha(t) * x0 + self.beta(t) * x1
        else:
            # Use scatter to avoid materializing the full (B, G, V) one-hot when x1 is integer class indices.
            xt = self.alpha(t) * x0
            if x1.ndim == x0.ndim - 1:
                x1 = x1[..., None]
            xt.scatter_add_(-1, x1, self.beta(t) * torch.ones_like(x1, dtype=x0.dtype))
            return xt

    # -- Scalar schedule coefficients (return (B,)-shaped tensors) ---------------

    def ell(self, t):
        """ell_t = dalpha/dt / alpha(t)."""
        return self.dalpha_dt(t) / self.alpha(t).clamp(min=_EPS)

    def lam(self, t):
        """lambda_t = dbeta/dt - beta_t * ell_t.

        Must be positive for all supported schedules (linear, cosine, argmax).
        This is required for the mean denoiser weight w_{s,t} to be a
        probability density (Appendix B, eq. 97).
        """
        val = self.dbeta_dt(t) - self.beta(t) * self.ell(t)
        if isinstance(val, torch.Tensor):
            assert (val > -_EPS).all(), (
                f"lam(t) must be non-negative for the schedule to be valid, "
                f"got min={val.min().item():.6f}"
            )
        return val

    def Gamma(self, s, t):
        """Gamma_{s,t} = alpha(t) / alpha(s)."""
        return self.alpha(t) / self.alpha(s).clamp(min=_EPS)

    def Delta(self, s, t):
        """Delta_{s,t} = beta(t) - Gamma_{s,t} * beta(s)."""
        return self.beta(t) - self.Gamma(s, t) * self.beta(s)

    def C(self, s, t):
        """C_{s,t} = Delta_{s,t} / lambda_t  (Lagrangian coefficient).

        Expanded to avoid cancellation in Delta:
            C = (beta_t * alpha_s - beta_s * alpha_t) / (alpha_s * lam_t)
        For linear this simplifies to (t-s)(1-t)/(1-s).
        """
        a_s = self.alpha(s)
        numer = self.beta(t) * a_s - self.beta(s) * self.alpha(t)
        denom = a_s * self.lam(t)
        return numer / denom.clamp(min=_EPS)

    def kappa_inv(self, s, t):
        """kappa^{-1}_{s,t} = Delta_{s,t} / (Gamma_{s,t} * lambda_s).

        Expanded to avoid cancellation in Delta:
            kappa_inv = (beta_t * alpha_s - beta_s * alpha_t) / (alpha_t * lam_s)
        For linear this simplifies to (t-s)(1-s)/(1-t).
        """
        numer = self.beta(t) * self.alpha(s) - self.beta(s) * self.alpha(t)
        denom = self.alpha(t) * self.lam(s)
        return numer / denom.clamp(min=_EPS)

    def omega_psd(self, s, u, t):
        """Numerically stable PSD weight omega_{s,u,t} for the semigroup target.

        Instead of computing Delta(s,u)/Delta(s,t) — which both suffer from
        beta(t) - Gamma*beta(s) cancellation when t-s is small — we compute the
        ratio directly via cross-products that share the same alpha(s) factor:

            Delta_{s,u} / Delta_{s,t}
              = (beta_u * alpha_s - beta_s * alpha_u)
                / (beta_t * alpha_s - beta_s * alpha_t)

        For linear this equals (u-s)/(t-s); for cosine sin(pi(u-s)/2)/sin(pi(t-s)/2).
        Both numerator and denominator are differences of similarly-sized numbers
        (not multiplied/divided by the small 1-s factor first).
        """
        a_s = self.alpha(s)
        b_s = self.beta(s)
        numer = self.beta(u) * a_s - b_s * self.alpha(u)   # alpha_s * Delta_{s,u}
        denom = self.beta(t) * a_s - b_s * self.alpha(t)   # alpha_s * Delta_{s,t}
        return self.Gamma(u, t) * numer / denom.clamp(min=_EPS)

    # -- Derivatives of Gamma, Delta w.r.t. second argument (for DPSD drift) ----

    def dGamma_dt(self, s, t):
        """d/dt Gamma_{s,t} = dalpha(t) / alpha(s)."""
        return self.dalpha_dt(t) / self.alpha(s).clamp(min=_EPS)

    def dDelta_dt(self, s, t):
        """d/dt Delta_{s,t} = dbeta(t) - dGamma_dt(s,t) * beta(s)."""
        return self.dbeta_dt(t) - self.dGamma_dt(s, t) * self.beta(s)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_interpolant(config) -> Interpolant:
    if config.interp_type == "linear":
        return Interpolant(
            alpha=lambda t: 1.0 - t,
            beta=lambda t: t,
            dalpha_dt=lambda t: -1.0,
            dbeta_dt=lambda t: 1.0,
        )
    elif config.interp_type == "cosine":
        return Interpolant(
            alpha=lambda t: torch.cos(math.pi * t / 2.0),
            beta=lambda t: torch.sin(math.pi * t / 2.0),
            dalpha_dt=lambda t: -math.pi / 2.0 * torch.sin(math.pi * t / 2.0),
            dbeta_dt=lambda t: math.pi / 2.0 * torch.cos(math.pi * t / 2.0),
        )
    elif "argmax" in config.interp_type:
        if not hasattr(config, "vocab_size"):
            raise ValueError(
                "interp_type='argmax' requires config.vocab_size to be set. "
                "This is normally set automatically from the dataset."
            )
        K = config.vocab_size
        logger.info("Building argmax schedule spline for K=%d ...", K)
        scipy_spline = build_argmax_schedule(K)
        logger.info("Argmax schedule spline ready.")

        # Build GPU-native spline from SciPy coefficients
        spline = TorchCubicSpline(scipy_spline)

        def _beta(t, nu=0):
            """Evaluate beta(t) or its derivative on GPU via cubic spline.

            beta(t) is the continuous mixing coefficient (data weight)
            whose argmax probability equals t.
              t=0 -> beta=0 (pure noise)
              t=1 -> beta=1 (clean data)
            """
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t, device=spline._x.device, dtype=spline._x.dtype)
            out = spline(t, nu=nu)
            if nu == 0:
                out = out.clamp(0.0, 1.0)
            return out

        # beta(t) = data mixing coefficient  (0 -> 1)
        # alpha(t) = 1 - beta(t): noise coefficient  (1 -> 0)
        #
        # dalpha/dt = -beta'(t)
        # dbeta/dt  =  beta'(t)
        if config.interp_type == "argmax":
            return Interpolant(
                alpha=lambda t: 1.0 - _beta(t),
                beta=lambda t: _beta(t),
                dalpha_dt=lambda t: -_beta(t, nu=1),
                dbeta_dt=lambda t: _beta(t, nu=1),
                _spline=spline,
            )
        elif config.interp_type == "argmax_linear":
            w = config.interp_mixing_alpha
            return Interpolant(
                alpha=lambda t: 1.0 - (w * _beta(t) + (1.0 - w) * t),
                beta=lambda t: w * _beta(t) + (1.0 - w) * t,
                dalpha_dt=lambda t: -(w * _beta(t, nu=1) + (1.0 - w)),
                dbeta_dt=lambda t: w * _beta(t, nu=1) + (1.0 - w),
                _spline=spline,
            )
        elif config.interp_type == "argmax_quadratic":
            eps = config.argmax_quadratic_eps
            beta_patched, dbeta_patched, _ = quadratic_patch(
                _beta, lambda t: _beta(t, nu=1), eps,
                right_eps=getattr(config, "argmax_quadratic_right_eps", None))
            return Interpolant(
                alpha=lambda t: 1.0 - beta_patched(t),
                beta=lambda t: beta_patched(t),
                dalpha_dt=lambda t: -dbeta_patched(t),
                dbeta_dt=lambda t: dbeta_patched(t),
                _spline=spline,
            )
    raise ValueError(f"Unknown interp_type: {config.interp_type}")

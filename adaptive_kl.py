"""adaptive kl loss weighting (shared across expanding flow experiments).

implements the detached loss weighting from the paper (eqs. 44-46): for a
student categorical prediction q(x) and a teacher target p(x) on the simplex,
the simplex mismatch is delta = q - p and the weight is

    w = sg[(||delta||_2^2 + c)^(-r)],   c = 1e-6, r = 0.5.

because the gradient of the forward kl D_KL(p||q) w.r.t. the student logits is
exactly delta = q - p, the same holds for the forward cross-entropy
-(p * log q).sum(-1) (the two differ only by the detached entropy of p). so
multiplying the existing per-position ce by the detached w reproduces the
weighted objective L_wKL = E[w * D_KL(p||q)] up to that constant, without
changing the optimum -- it only rescales the student logit gradient.
"""

import torch


def adaptive_kl_weight(q, p, c=1e-6, r=0.5):
    """detached per-position weight w = sg[(||q - p||_2^2 + c)^(-r)] (eq. 45).

    q, p: (..., K) categorical simplex tensors (student probs / teacher target).
    the trailing class dim K is reduced, so the returned weight has shape
    q.shape[:-1] and broadcasts against the per-position cross-entropy.
    """
    delta_sq = (q - p).pow(2).sum(dim=-1)
    return (delta_sq + c).pow(-r).detach()


def weighted_kl_ce(log_q, p, c=1e-6, r=0.5):
    """forward-kl distillation ce weighted by the simplex-mismatch weight.

    log_q: (..., K) student log-probs. p: (..., K) teacher target (detached).
    returns (weighted_ce, weight), both shape log_q.shape[:-1]. weighting the
    ce -(p * log_q).sum(-1) by w matches eq. (46) for the logit gradient.
    """
    ce = -(p * log_q).sum(dim=-1)
    weight = adaptive_kl_weight(log_q.exp(), p, c=c, r=r)
    return weight * ce, weight

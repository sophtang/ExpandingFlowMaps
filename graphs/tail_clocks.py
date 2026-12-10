"""Continuous confidence-based token clocks for the denoising tail."""

import torch

NOISE_BAND = 0.1
RATE_STRENGTH = 0.35


def clock_rates(sigma, log_probs, active, random):
    bands = (sigma / NOISE_BAND).floor().long().masked_fill(~active, -1)
    confidence = log_probs.float().amax(-1)
    same_band = bands[:, :, None].eq(bands[:, None, :])
    scores = confidence[:, :, None]
    other = confidence[:, None, :]
    rank = ((other < scores) & same_band).sum(-1)
    ties = ((other == scores) & same_band).sum(-1)
    quantile = (rank + 0.5 * ties) / same_band.sum(-1)
    rates = 1 + RATE_STRENGTH * (2 * quantile - 1)
    if random is not None:
        order = torch.rand(sigma.shape, device=sigma.device, generator=random).argsort(dim=1)
        src = order.gather(1, bands.gather(1, order).argsort(dim=1, stable=True))
        dst = bands.argsort(dim=1, stable=True)
        rates = rates.scatter(1, dst, rates.gather(1, src))
    return rates.masked_fill(~active, 1)

"""Insertion-time CDFs, densities, and inverse-CDF sampling."""
import math

import torch


class Schedule:
    def rate_scale_factor(self, t):
        return self.derivative_at(t) / (1 - self.at(t))

    def sample(self, shape, device):
        return self.inv(torch.rand(shape, device=device))

    def sample_truncated(self, threshold, shape, device):
        cdf = self.at(threshold)
        uniform = torch.rand(shape, device=device)
        return self.inv(uniform * (1 - cdf) + cdf)


class LinearSchedule(Schedule):
    def at(self, t):
        return t

    def derivative_at(self, t):
        return torch.ones_like(t)

    def inv(self, mass):
        return mass


class CosineSchedule(Schedule):
    def at(self, t):
        return 1 - torch.cos((math.pi / 2) * t)

    def derivative_at(self, t):
        return (math.pi / 2) * torch.sin((math.pi / 2) * t)

    def rate_scale_factor(self, t):
        return (math.pi / 2) * torch.tan((math.pi / 2) * t)

    def inv(self, mass):
        return (2 / math.pi) * torch.acos(1 - mass.clamp(0, 1))


class GeometricSchedule(Schedule, torch.nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.register_buffer("min", torch.tensor([min_val]))
        self.register_buffer("max", torch.tensor([max_val]))

    def at(self, t):
        start = self.min.to(t.device)
        end = self.max.to(t.device)
        return torch.exp(-(start ** (1 - t)) * end ** t)

    def derivative_at(self, t):
        start = self.min.to(t.device)
        end = self.max.to(t.device)
        return self.at(t) * start ** (1 - t) * end ** t * (start.log() - end.log())

    def inv(self, mass):
        start = self.min.to(mass.device).log()
        end = self.max.to(mass.device).log()
        return (torch.log(-torch.log(mass)) - start) / (end - start)


class PolynomialSchedule(Schedule):
    def __init__(self, exp):
        self.exp = exp

    def at(self, t):
        return t ** self.exp

    def derivative_at(self, t):
        return self.exp * t ** (self.exp - 1)

    def inv(self, mass):
        return mass ** (1 / self.exp)

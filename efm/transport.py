"""Content prediction on compact variable-length transport states."""
import torch
from torch.nn.functional import pad

from . import distill_paired


class ReleasedTargetStudent(distill_paired.InsertionAlignedStudent):
    def _paired_teacher_compatibility_keys(self):
        keys = super()._paired_teacher_compatibility_keys()
        if self.config.algo.get("released_teacher_weight") == 1:
            # The local EFlow supplies initialization only in this experiment.
            # The released FMLM targets convert latents to its own scale below.
            return tuple(key for key in keys if key not in {"noise_scale", "insert_end", "insertion_schedule"})
        return keys

    def _validate_configuration(self):
        super()._validate_configuration()
        fraction = float(self.config.algo.get("released_on_policy_refresh_fraction", 0))
        if not 0 <= fraction <= 1:
            raise ValueError("On-policy refresh fraction must be between zero and one.")
        if fraction:
            refresh = self._posterior_refresh_rate()
            if (refresh is None or self.config.algo.get("max_growth_intervals") != 1
                    or not self.config.algo.get("released_exact_active_width", False)
                    or self.config.algo.get("early_growth_offdiagonal_weight", 0)
                    or (refresh < 1 and not self.config.algo.get("fmlm_content_clock", False))):
                raise ValueError("On-policy Gaussian transport requires the exact-width one-growth grid.")

    def _content_state(self, ids, noise, arrivals, source, target, visible):
        latents, sigma, active, clocks = super()._content_state(
            ids, noise, arrivals, source, target, visible,
        )
        fraction = float(self.config.algo.get("released_on_policy_refresh_fraction", 0))
        if not self.training or fraction == 0:
            return latents, sigma, active, clocks

        selected = (source > 0) & (source < target) & (torch.rand_like(source) < fraction)
        refresh = self._posterior_refresh_rate()
        retained = (1 - refresh ** 2) ** .5
        grids = [self._tau_to_t(self._sampling_tau_grid(steps))
                 for steps in self.config.algo.grid_interval_steps]
        with torch.no_grad():
            for row in selected.nonzero(as_tuple=True)[0].tolist():
                for grid in grids:
                    match = ((grid[:-1] == source[row]) & (grid[1:] == target[row])).nonzero()
                    if match.numel():
                        knots = grid[:int(match[0, 0]) + 1]
                        break
                else:
                    raise ValueError("The sampled interval is outside the on-policy grid.")

                order = visible[row].nonzero(as_tuple=True)[0]
                if not len(order):
                    continue
                width = len(order)
                state = noise[row:row + 1, order]
                prefix = active[row:row + 1, :width]
                for previous, next_knot in zip(knots[:-1], knots[1:], strict=True):
                    noise_level = self.mixing_interp.alpha(previous).expand(1, width).to(state.dtype)
                    tau_s = self._t_to_tau(previous[None])
                    horizon = self._posterior_refresh_target(next_knot[None], refresh)
                    logp = self.forward(state, tau_s, noise_level, self._t_to_tau(horizon),
                                        active_mask=prefix)
                    signal = self.mixing_interp.beta(next_knot)
                    residual = self.mixing_interp.alpha(next_knot)
                    fresh = self._sampling_insertion_noise(torch.randn_like(state))
                    if refresh == 1:
                        state = signal.to(state.dtype) * logp.exp() + residual.to(state.dtype) * fresh
                    else:
                        # All active positions arrived at zero, so their local clocks agree.
                        carry = self.mixing_interp.Gamma(previous, next_knot) * retained
                        update = signal - carry * self.mixing_interp.beta(previous)
                        state = (carry.to(state.dtype) * state + update.to(state.dtype) * logp.exp()
                                 + (refresh * residual).to(state.dtype) * fresh)
                latents[row, :width] = state[0]
        return latents, sigma, active, clocks

    def _content_prediction(self, latents, tau_s, sigma, tau_t, active, *, predict=None):
        if predict is None:
            predict = super()._content_prediction
        if not self.config.sampling.get("compact_active_transport_state", False):
            return predict(latents, tau_s, sigma, tau_t, active)

        # Match the native sampler's batch width after growth. The inactive
        # positions restored here carry zero weight in the paired token loss.
        if self.config.algo.get("released_exact_active_width", False):
            outputs = []
            for index, width in enumerate(active.sum(1).clamp_min(1).tolist()):
                row = slice(index, index + 1)
                logp = predict(
                    latents[row, :width].contiguous(), tau_s[row], sigma[row, :width],
                    tau_t[row], active[row, :width],
                )
                outputs.append(pad(logp, (0, 0, 0, latents.shape[1] - width)))
            return torch.cat(outputs)
        width = max(1, int(active.sum(1).max()))
        logp = predict(
            latents[:, :width].contiguous(), tau_s, sigma[:, :width], tau_t, active[:, :width],
        )
        return pad(logp, (0, 0, 0, latents.shape[1] - width))

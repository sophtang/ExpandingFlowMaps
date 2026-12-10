"""Distill insertion-aligned student intervals from a frozen LM1B teacher."""

import math
import os

import hydra
import lightning as L
import torch
import torch.nn.functional as F

from eflow.augmentation import compute_noise_levels_at_time
from eflow.train import _generate_samples, _print_config, _train, flm_dataloader, flm_utils
from efm.distill import PairedTeacherStudent


def _document_entropy_shortfall(log_prob, gold, active, margin=0.):
    """Measure argmax entropy and use a soft histogram for its gradient."""
    batch, _, vocab = log_prob.shape
    active_weight = active.float()
    counts = log_prob.new_zeros((batch, vocab), dtype=torch.float32)
    generated = counts.scatter_add(1, log_prob.argmax(-1), active_weight)
    observed = counts.scatter_add(1, gold, active_weight)

    soft = (F.softmax(log_prob.float() / 0.25, dim=-1) * active_weight[..., None]).sum(1)
    generated = generated + (soft - soft.detach())
    lengths = active_weight.sum(dim=1, keepdim=True).clamp_min(1)

    def entropy(histogram):
        probability = histogram / lengths
        return -(probability * probability.clamp_min(1e-6).log()).sum(dim=1)

    return (entropy(observed) + margin - entropy(generated)).clamp_min(0).square()


def _native_boundary_targets(reference, gold, active, boundary_ids, weight):
    """Retain relative content probabilities and supervise native markers."""
    is_boundary = active & (gold[..., None] == boundary_ids).any(-1)
    target = reference.clone()
    target.index_fill_(-1, boundary_ids, 0)
    lexical_mass = target.sum(dim=-1, keepdim=True)
    target.div_(lexical_mass.clamp_min(torch.finfo(target.dtype).tiny))
    target.masked_fill_(is_boundary[..., None], 0)
    target.scatter_add_(-1, gold[..., None], is_boundary[..., None].to(target.dtype))
    can_supervise = (lexical_mass > 0) | is_boundary[..., None]
    return reference.lerp(target, can_supervise.to(target.dtype) * weight)


class InsertionAlignedStudent(PairedTeacherStudent):
    def _validate_configuration(self):
        super()._validate_configuration()
        algo, sampling = self.config.algo, self.config.sampling
        if (algo.distillation_method != "PSD" or algo.offdiagonal_sampling != "grid"
                or not self.mixing_interp
                or self.insertion_head_mode not in ("distribution", "integrated")
                or (self.insertion_head_mode == "distribution" and self.length_head is None)
                or self.augmentation.anchor_mode != "none"
                or not 0 < algo.insert_end < 1 or self.config.data.wrap):
            raise ValueError("Use grid PSD, nonlinear mixing, and unpacked data with integrated counts or learned length and placement.")
        if (sampling.noise_removal != "none" or sampling.gamma != 0
                or sampling.get("t_denoise_min", 0) != 0 or sampling.legacy_uniform_grid
                or sampling.get("insert_substeps", 0) or sampling.fixed_length):
            raise ValueError("Use the aligned grid, actual readout noise, and no denoising-time clip.")
        if self.augmentation.pad_token != self.tokenizer.pad_token_id:
            raise ValueError("The dataset and augmentation pad IDs must agree.")
        spread = float(algo.get("shared_gap_rate_spread", 0.0))
        if not math.isfinite(spread) or not 0 <= spread <= 1:
            raise ValueError("Shared gap rate spread must be in [0, 1].")
        if spread and (self.insertion_head_mode != "integrated"
                       or self.insertion_interval_law != "binomial"
                       or not algo.get("scale_integrated_gap_means", False)
                       or self.insertion_loss_pos_weight != 1):
            raise ValueError("Shared gap rates require direct binomial insertion with unweighted count targets.")
        late_growth_weight = float(algo.get("late_growth_count_loss_weight", 1.0))
        if not math.isfinite(late_growth_weight) or late_growth_weight < 1:
            raise ValueError("Late-growth count loss weight must be finite and at least one.")
        if late_growth_weight != 1 and (
            self.insertion_head_mode != "integrated" or spread or self.insertion_loss_pos_weight != 1
        ):
            raise ValueError("Late-growth weighting requires direct, unweighted per-gap count targets.")
        weights = algo.get("grid_interval_weights")
        if weights is not None and (
            len(weights) != len(algo.grid_interval_steps)
            or not all(math.isfinite(w) and w >= 0 for w in weights)
            or sum(weights) <= 0
        ):
            raise ValueError("Supply one finite, nonnegative weight per student grid.")
        for name in ("first_interval_training_fraction", "terminal_interval_training_fraction",
                     "terminal_rollin_fraction", "progressive_reset_rollin_fraction",
                     "native_boundary_weight"):
            if not 0 <= float(algo.get(name, 0.0)) <= 1:
                raise ValueError(f"{name} must be between zero and one.")
        if (float(algo.get("first_interval_training_fraction", 0.0))
                + float(algo.get("terminal_interval_training_fraction", 0.0)) > 1):
            raise ValueError("First and terminal interval fractions must sum to at most one.")
        if float(algo.get("terminal_rollin_fraction", 0.0)) and (
                self.insertion_head_mode != "integrated"
                or sampling.get("posterior_refresh") is not None
                or sampling.get("stochastic_endpoint_transport", False)):
            raise ValueError("Terminal roll-in requires direct counts and deterministic transport.")
        if float(algo.get("progressive_reset_rollin_fraction", 0.0)) and (
                self.insertion_head_mode != "integrated"
                or not sampling.get("stochastic_endpoint_transport", False)
                or self._posterior_refresh_rate() != 1
                or 4 not in algo.grid_interval_steps):
            raise ValueError("Progressive reset roll-in requires direct counts, full reset, and the four-interval grid.")
        if algo.get("rollin_insertion_head", False) and not float(algo.get("progressive_reset_rollin_fraction", 0.0)):
            raise ValueError("Insertion-head roll-in requires progressive reset roll-in.")
        if algo.get("progressive_reset_rollin_two_interval", False) and (
            not float(algo.get("progressive_reset_rollin_fraction", 0.0)) or 2 not in algo.grid_interval_steps
        ):
            raise ValueError("Two-interval roll-in requires progressive reset training on the two-interval grid.")
        if algo.get("condition_reset_on_destination", False) and self._posterior_refresh_rate() != 1:
            raise ValueError("Destination conditioning requires full Gaussian reset.")
        if float(algo.get("native_boundary_weight", 0.0)):
            boundary_ids = (self.tokenizer.bos_token_id, self.tokenizer.eos_token_id)
            if any(index is None or index == self.tokenizer.pad_token_id for index in boundary_ids):
                raise ValueError("Native boundary supervision needs non-padding BOS and EOS tokens.")
        if int(algo.get("teacher_rollout_steps", 2)) < 2:
            raise ValueError("Use at least two frozen-teacher substeps per student interval.")
        semigroup_weight = float(algo.get("short_student_semigroup_weight", 0.0))
        if not 0 <= semigroup_weight <= 1:
            raise ValueError("Short-interval student semigroup weight must be between zero and one.")
        one_interval_weight = float(algo.get("one_interval_student_semigroup_weight", semigroup_weight))
        if not 0 <= one_interval_weight <= 1:
            raise ValueError("One-interval student semigroup weight must be between zero and one.")
        has_semigroup = bool(semigroup_weight or one_interval_weight)
        if algo.get("short_student_semigroup_random_split", False) and not has_semigroup:
            raise ValueError("Random short-interval splits require student semigroup targets.")
        if algo.get("short_student_semigroup_continuous_arrivals", False) and (
            not has_semigroup or algo.get("early_growth_offdiagonal_weight", 0.)
        ):
            raise ValueError("Continuous semigroup arrivals require short student targets on the progressive grid.")
        gold_diagonal_weight = float(algo.get("gold_diagonal_weight", 0.0))
        if not 0 <= gold_diagonal_weight <= 1:
            raise ValueError("Gold diagonal loss weight must be between zero and one.")
        gold_diagonal_min_signal = float(algo.get("gold_diagonal_min_signal", 0.0))
        if not 0 <= gold_diagonal_min_signal <= 1:
            raise ValueError("Gold diagonal minimum signal must be between zero and one.")
        if gold_diagonal_min_signal and not gold_diagonal_weight:
            raise ValueError("Gold diagonal minimum signal requires a positive diagonal loss weight.")
        if not 0 <= float(algo.get("gold_terminal_weight", 0.0)) <= 1:
            raise ValueError("Gold terminal loss weight must be between zero and one.")
        if not 0 <= float(algo.get("teacher_terminal_readout_weight", 0.0)) <= 1:
            raise ValueError("Teacher terminal readout weight must be between zero and one.")
        entropy_weight = float(algo.get("document_entropy_weight", 0.0))
        if not math.isfinite(entropy_weight) or entropy_weight < 0:
            raise ValueError("Document entropy weight must be finite and nonnegative.")
        few_step_entropy_weight = float(algo.get("few_step_readout_entropy_weight", 0.0))
        if not math.isfinite(few_step_entropy_weight) or few_step_entropy_weight < 0:
            raise ValueError("Few-step readout entropy weight must be finite and nonnegative.")
        two_step_entropy_margin = float(algo.get("two_interval_readout_entropy_margin", 0.))
        if not math.isfinite(two_step_entropy_margin) or two_step_entropy_margin < 0:
            raise ValueError("Two-interval readout entropy margin must be finite and nonnegative.")
        one_step_entropy_weight = float(algo.get("one_interval_readout_entropy_weight", few_step_entropy_weight))
        if not math.isfinite(one_step_entropy_weight) or one_step_entropy_weight < 0:
            raise ValueError("One-interval readout entropy weight must be finite and nonnegative.")
        terminal_token_weight = float(algo.get("terminal_token_loss_weight", 1.0))
        if not math.isfinite(terminal_token_weight) or terminal_token_weight < 1:
            raise ValueError("Terminal token loss weight must be finite and at least one.")
        if not 0 <= float(algo.get("early_growth_offdiagonal_weight", 0.0)) <= 1:
            raise ValueError("Early-growth off-diagonal weight must be between zero and one.")
        if self.config.training.get("finetune_from_ema", False) and (
            not self.config.training.finetune_path or self.ema is None
        ):
            raise ValueError("EMA initialization requires a fine-tune checkpoint and student EMA.")
        if self.config.training.get("poster_backbone_path") and (
                not self.config.training.get("finetune_from_ema", False)
                or not algo.get("content_signal_clock", False)
                or not sampling.get("stochastic_endpoint_transport", False)):
            raise ValueError("Poster backbone transfer requires an EMA warm-start with reset transport and signal clocks.")

    @torch.no_grad()
    def _initialize_poster_backbone(self, path):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        source = checkpoint["hyper_parameters"]["config"]
        if (not source.algo.get("fmlm_content_clock", False)
                or not source.sampling.get("stochastic_endpoint_transport", False)
                or source.data.train != self.config.data.train
                or source.model.length != self.config.model.length
                or source.algo.pad_token != self.config.algo.pad_token):
            raise ValueError("The poster backbone must match the corpus, tokenizer, width, and transport convention.")
        weights = {name.removeprefix("_orig_mod.").replace("._orig_mod.", "."): value
                   for name, value in checkpoint["state_dict"].items()}
        parameters = list(self.backbone.named_parameters())
        count = len(parameters)
        shadows = checkpoint["ema"]["shadow_params"][:count]
        for (name, parameter), average, ema in zip(
            parameters, shadows, self.ema.shadow_params[:count], strict=True,
        ):
            key = "backbone." + name.removeprefix("_orig_mod.").replace("._orig_mod.", ".")
            if weights[key].shape != parameter.shape or not (average.shape == ema.shape == parameter.shape):
                raise ValueError(f"Poster EMA backbone shape mismatch at {name}.")
            parameter.copy_(average)
            ema.copy_(average)
        print(f"Initialized {count} denoiser tensors from poster EMA {path}.", flush=True)

    def on_train_start(self):
        initialize = self.config.training.get("finetune_from_ema", False) and self.global_step == 0
        if initialize and self._pending_ema_state is None:
            raise ValueError("The warm-start checkpoint is missing student EMA weights.")
        super().on_train_start()
        if initialize:
            self.ema.copy_to(self._get_parameters())
            self.ema.decay = self.config.training.ema
            self.ema.num_updates = 0
            print("Initialized trainable student weights from the previous student EMA.", flush=True)
            if path := self.config.training.get("poster_backbone_path"):
                self._initialize_poster_backbone(path)

    def _sampling_insertion_noise(self, noise):
        return noise.mul_(self.augmentation.noise_scale)

    def _state(self, ids, noise, arrivals, time, active):
        order = active.to(torch.int8).argsort(dim=1, descending=True, stable=True)
        visible = active.gather(1, order)
        clocks = arrivals.gather(1, order).masked_fill(~visible, 2.0)
        sigma = compute_noise_levels_at_time(time, clocks, mixing_interp=self.mixing_interp)
        latents = noise.gather(1, order.unsqueeze(-1).expand_as(noise))
        latents = latents * sigma.unsqueeze(-1)
        latents.scatter_add_(
            2, ids.gather(1, order).unsqueeze(-1),
            (1.0 - sigma).to(latents.dtype).unsqueeze(-1),
        )
        return latents, sigma, visible, clocks

    def _intervals(self, ids, diag_rows, offdiag_rows, *, prepare_rollin=False, reset_rollin=False):
        count, _ = ids.shape
        diag_steps = int(self.config.algo.paired_diagonal_steps)
        insertion_fraction = float(self.config.algo.paired_insertion_fraction)
        schedule = self.augmentation.insertion_schedule
        n_insert = min(diag_steps - 1, max(1, round(diag_steps * insertion_fraction)))
        cdf = torch.linspace(0, 1, n_insert + 1, device=self.device)
        tail = torch.linspace(schedule.insert_end, 1, diag_steps - n_insert + 1, device=self.device)
        diagonal_grid = torch.cat((schedule.inv(cdf)[:-1], tail))

        resolutions = [int(n) for n in self.config.algo.grid_interval_steps]
        weights = self.config.algo.get("grid_interval_weights")
        if weights is not None and offdiag_rows.numel():
            probabilities = torch.as_tensor(list(weights), device=self.device, dtype=torch.float32)
            assignment = torch.multinomial(probabilities, len(offdiag_rows), replacement=True)
        else:
            assignment = torch.randint(len(resolutions), (len(offdiag_rows),), device=self.device)
        groups = [(diag_rows, diagonal_grid, True, False)]
        early_weight = float(self.config.algo.get("early_growth_offdiagonal_weight", 0.0))
        early = (torch.rand(len(offdiag_rows), device=self.device) < early_weight
                 if early_weight else torch.zeros_like(offdiag_rows, dtype=torch.bool))
        for index, steps in enumerate(resolutions):
            selected = assignment == index
            progressive = self._tau_to_t(self._sampling_tau_grid(steps))
            groups.append((offdiag_rows[selected & ~early], progressive, False, False))
            if early_weight:
                uniform = self._tau_to_t(torch.linspace(0, 1, steps + 1, device=self.device))
                groups.append((offdiag_rows[selected & early], uniform, False, True))
        source = torch.empty(count, device=self.device)
        target = torch.empty_like(source)
        interval_steps = torch.zeros(count, dtype=torch.long, device=self.device)
        arrival = torch.empty(ids.shape, device=self.device)
        rollin = (torch.full((count, 4), -1.0, device=self.device)
                  if prepare_rollin else None)
        real = ids.ne(self.augmentation.pad_token)
        raw_arrival = schedule.sample(ids.shape, device=self.device)
        first_fraction = float(self.config.algo.get("first_interval_training_fraction", 0.0))
        terminal_fraction = float(self.config.algo.get("terminal_interval_training_fraction", 0.0))
        for rows, grid, diagonal, early_growth in groups:
            if not rows.numel():
                continue
            node = torch.randint(len(grid) - 1, (rows.numel(),), device=self.device)
            if not diagonal and (first_fraction or terminal_fraction):
                endpoint = torch.rand(rows.numel(), device=self.device)
                node.masked_fill_(endpoint < first_fraction, 0)
                if terminal_fraction:
                    terminal = (endpoint >= first_fraction) & (endpoint < first_fraction + terminal_fraction)
                    node.masked_fill_(terminal, len(grid) - 2)
            source[rows] = grid[node]
            target[rows] = grid[node] if diagonal else grid[node + 1]
            if not diagonal:
                interval_steps[rows] = len(grid) - 1
            if rollin is not None and not diagonal and not early_growth:
                if reset_rollin:
                    if len(grid) == 5:
                        rollin[rows[node > 0]] = grid[:-1]
                    elif len(grid) == 3 and self.config.algo.get("progressive_reset_rollin_two_interval", False):
                        rollin[rows[node > 0]] = torch.cat((grid[:1], grid[1].expand(3)))
                else:
                    cutoff = torch.searchsorted(grid, grid.new_tensor(schedule.insert_end))
                    eligible = (node == len(grid) - 2) & (node - cutoff >= 3)
                    terminal_nodes = node[eligible]
                    offsets = torch.arange(4, device=grid.device)
                    knots = cutoff + (terminal_nodes[:, None] - cutoff) * offsets // 3
                    rollin[rows[eligible]] = grid[knots]
            if early_growth:
                arrival[rows] = grid[0]
            else:
                slot = torch.searchsorted(grid[1:].contiguous(), raw_arrival[rows].contiguous())
                arrival[rows] = grid[slot]
        arrival = arrival.masked_fill(~real, 2.0)
        before = arrival < source[:, None]
        new = arrival.eq(source[:, None])
        return source, target, arrival, before, new, interval_steps, rollin, raw_arrival

    @torch.no_grad()
    def _transport_terminal_rollin(self, ids, noise, arrivals, visible, knots):
        # The insertion window has ended. These three jumps transport the
        # same packed active set, so the student can produce its own late state.
        state, sigma, active, clocks = self._state(ids, noise, arrivals, knots[:, 0], visible)
        device_type = state.device.type
        with torch.autocast(device_type, enabled=torch.is_autocast_enabled(device_type),
                            cache_enabled=False):
            for start, end in zip(knots[:, :-1].unbind(1), knots[:, 1:].unbind(1), strict=True):
                prediction = self._content_prediction(
                    state, self._t_to_tau(start), sigma, self._t_to_tau(end), active,
                ).exp()
                local = self._local_bl1(start, clocks)
                next_local = self._local_bl1(end, clocks)
                carry = self.mixing_interp.Gamma(local, next_local).to(state.dtype)
                update = self.mixing_interp.Delta(local, next_local).to(state.dtype)
                state = torch.where(active.unsqueeze(-1), carry * state + update * prediction, state)
                sigma = compute_noise_levels_at_time(end, clocks, mixing_interp=self.mixing_interp)
        return state

    @torch.no_grad()
    def _transport_progressive_reset(self, noise, arrivals, source, knots):
        # Keep a gold-position buffer internally so previously generated latents
        # can survive compaction when new positions enter at later grid knots.
        buffer = noise.clone()
        device_type = buffer.device.type
        with torch.autocast(device_type, enabled=torch.is_autocast_enabled(device_type),
                            cache_enabled=False):
            for start, end in zip(knots[:, :-1].unbind(1), knots[:, 1:].unbind(1), strict=True):
                advancing = start < source
                if not advancing.any():
                    break
                rows = advancing.nonzero(as_tuple=True)[0]
                active = arrivals[rows] <= start[rows, None]
                order = active.to(torch.int8).argsort(dim=1, descending=True, stable=True)
                active = active.gather(1, order)
                clocks = arrivals[rows].gather(1, order).masked_fill(~active, 2.0)
                state = buffer[rows].gather(1, order.unsqueeze(-1).expand(-1, -1, buffer.shape[-1]))
                sigma = compute_noise_levels_at_time(
                    start[rows], clocks, mixing_interp=self.mixing_interp,
                )
                log_prob = self._content_prediction(
                    state, self._t_to_tau(start[rows]), sigma,
                    self._t_to_tau(self._posterior_refresh_conditioning_time(end[rows], 1)), active,
                )
                local = self._local_bl1(end[rows], clocks)
                fresh = self._sampling_insertion_noise(torch.randn_like(state))
                advanced = self.mixing_interp.beta(local) * log_prob.exp() + self.mixing_interp.alpha(local) * fresh
                row, slot = active.nonzero(as_tuple=True)
                buffer[rows[row], order[row, slot]] = advanced[row, slot].to(buffer.dtype)
        return buffer

    def _teacher_substep_tau(self, source_tau, target_tau, fraction):
        return torch.lerp(source_tau, target_tau, fraction)

    def _teacher_posterior(self, latents, tau, sigma, active):
        return self.teacher_forward(latents, tau, sigma).softmax(dim=-1, dtype=torch.float32)

    def _semigroup_content_prediction(self, latents, tau_s, sigma, tau_t, active):
        return self._content_prediction(latents, tau_s, sigma, tau_t, active)

    def _semigroup_substep_probabilities(self, latents, tau_s, sigma, tau_t, active):
        if not self.config.algo.get("short_student_semigroup_continuous_arrivals", False):
            return self._semigroup_content_prediction(latents, tau_s, sigma, tau_t, active).float().exp()
        # The exact-width forward expects active positions to form a prefix.
        order = active.to(torch.int8).argsort(dim=1, descending=True, stable=True)
        indices = order.unsqueeze(-1).expand_as(latents)
        logp = self._semigroup_content_prediction(
            latents.gather(1, indices), tau_s, sigma.gather(1, order), tau_t, active.gather(1, order),
        )
        probabilities = logp.float().exp()
        restored = torch.empty_like(probabilities).scatter_(
            1, order.unsqueeze(-1).expand_as(probabilities), probabilities,
        )
        return restored.masked_fill(~active.unsqueeze(-1), 0.)

    @torch.no_grad()
    def _student_semigroup_target(self, latents, sigma, active, clocks, source, target, *, split_twice=False):
        """Compose student maps on the already expanded canvas using local clocks."""
        tau_s, tau_t = self._t_to_tau(source), self._t_to_tau(target)
        continuous_arrivals = self.config.algo.get("short_student_semigroup_continuous_arrivals", False)
        if self.config.algo.get("short_student_semigroup_random_split", False):
            fraction = torch.empty_like(tau_s).uniform_(.25, .75)
            tau_u = torch.lerp(tau_s, tau_t, fraction)
        else:
            tau_u = (tau_s + tau_t) * .5
        if continuous_arrivals:
            growth_end = target.clamp_max(self.augmentation.insertion_schedule.insert_end)
            has_pending = (active & clocks.gt(source[:, None])).any(dim=1)
            growth_split = self._t_to_tau(torch.lerp(source, growth_end, .5))
            tau_u = torch.where(has_pending & (source < growth_end), growth_split, tau_u)
        mid = self._tau_to_t(tau_u)
        first_active = active & clocks.le(mid[:, None]) if continuous_arrivals else active
        local_s = self._local_bl1(source, clocks)
        local_u = self._local_bl1(mid, clocks)
        local_t = self._local_bl1(target, clocks)
        if split_twice:
            first = self._student_semigroup_target(latents, sigma, first_active, clocks, source, mid)
        else:
            first = self._semigroup_substep_probabilities(latents, tau_s, sigma, tau_u, first_active)
        if continuous_arrivals:
            first = first.masked_fill(~first_active.unsqueeze(-1), 0.)
        advanced = self.mixing_interp.Gamma(local_s, local_u) * latents
        advanced = advanced + self.mixing_interp.Delta(local_s, local_u) * first
        advanced = torch.where(first_active.unsqueeze(-1), advanced.to(latents.dtype), latents)
        mid_sigma = compute_noise_levels_at_time(mid, clocks, mixing_interp=self.mixing_interp)
        if split_twice:
            second = self._student_semigroup_target(advanced, mid_sigma, active, clocks, mid, target)
        else:
            second = self._semigroup_substep_probabilities(advanced, tau_u, mid_sigma, tau_t, active)
        carry_weight = self.mixing_interp.omega_psd(local_s, local_u, local_t).clamp(0., 1.)
        return torch.lerp(second, first, carry_weight)

    @torch.no_grad()
    def _teacher_targets(self, latents, sigma, active, arrivals, source, target, offdiag,
                         *, clean_ids=None, interval_steps=None, interval_end=None, semigroup_arrivals=None):
        teacher = self._teacher_posterior(latents, self._t_to_tau(source), sigma, active)
        if offdiag.numel() == 0:
            return teacher
        semigroup_weight = float(self.config.algo.get("short_student_semigroup_weight", 0.0))
        one_interval_weight = float(self.config.algo.get("one_interval_student_semigroup_weight", semigroup_weight))
        semigroup_target = None
        if self.training and (semigroup_weight or one_interval_weight) and interval_steps is not None:
            steps_by_row = interval_steps[offdiag]
            weights = torch.zeros_like(steps_by_row, dtype=teacher.dtype)
            weights.masked_fill_(steps_by_row == 1, one_interval_weight)
            weights.masked_fill_(steps_by_row == 2, semigroup_weight)
            uses_student = weights > 0
            rows = offdiag[uses_student]
            if rows.numel():
                clocks = arrivals if semigroup_arrivals is None else semigroup_arrivals
                semigroup_target = self._student_semigroup_target(
                    latents[rows], sigma[rows], active[rows], clocks[rows], source[rows], target[rows],
                    split_twice=self.config.algo.get("short_student_semigroup_four_hops", False),
                )
                full_student = weights[uses_student] == 1
                teacher[rows[full_student]] = semigroup_target[full_student]
                rows = rows[~full_student]
                semigroup_target = semigroup_target[~full_student]
                blend_weights = weights[(weights > 0) & (weights < 1)]
                offdiag = offdiag[weights < 1]
                if not offdiag.numel():
                    return teacher
        # The sampler grows at the left endpoint. All teacher substeps
        # transport that same active set, including the newly inserted tokens.
        steps = int(self.config.algo.get("teacher_rollout_steps", 2))
        tau_s = self._t_to_tau(source[offdiag])
        tau_t = self._t_to_tau(target[offdiag])
        clocks = arrivals[offdiag]
        interval_active = active[offdiag]
        keep = interval_active.unsqueeze(-1)
        end_local = self._local_bl1(target[offdiag], clocks)
        local = self._local_bl1(source[offdiag], clocks)
        latents = latents[offdiag]
        source_posterior = teacher[offdiag]
        posterior = source_posterior
        mixture = torch.zeros_like(posterior)
        mass = torch.zeros_like(local)
        midpoint_rollout = self.config.algo.get("teacher_midpoint_rollout", False)
        for interval in range(steps):
            if interval + 1 == steps:
                next_local = end_local
            else:
                next_tau = self._teacher_substep_tau(tau_s, tau_t, (interval + 1) / steps)
                next_time = self._tau_to_t(next_tau)
                next_local = self._local_bl1(next_time, clocks)
            update_posterior = posterior
            if midpoint_rollout:
                mid_tau = self._teacher_substep_tau(tau_s, tau_t, (interval + .5) / steps)
                mid_time = self._tau_to_t(mid_tau)
                mid_local = self._local_bl1(mid_time, clocks)
                mid_latents = torch.where(
                    keep, self.mixing_interp.Gamma(local, mid_local) * latents
                    + self.mixing_interp.Delta(local, mid_local) * posterior, latents,
                )
                mid_sigma = compute_noise_levels_at_time(mid_time, clocks, mixing_interp=self.mixing_interp)
                update_posterior = self._teacher_posterior(mid_latents, mid_tau, mid_sigma, interval_active)
            delta = self.mixing_interp.Delta(local, next_local)
            # Propagate each Euler increment to the end of the coarse step.
            weight = delta
            if interval + 1 < steps:
                weight = weight * self.mixing_interp.Gamma(next_local, end_local)
            mixture.addcmul_(update_posterior, weight)
            mass += weight
            if interval + 1 < steps:
                gamma = self.mixing_interp.Gamma(local, next_local)
                latents = torch.where(keep, gamma * latents + delta * update_posterior, latents)
                sigma = compute_noise_levels_at_time(
                    next_time, clocks, mixing_interp=self.mixing_interp
                )
                posterior = self._teacher_posterior(latents, next_tau, sigma, interval_active)
                local = next_local
        interval_target = mixture / mass.clamp_min(1e-12)
        terminal_weight = float(self.config.algo.get("teacher_terminal_readout_weight", 0.0))
        if terminal_weight:
            # Late terminal calls can read out the teacher posterior directly
            # on the supplied state. Keep rollout targets for earlier calls.
            terminal = self._late_terminal_intervals(source[offdiag], target[offdiag])
            interval_target = torch.where(
                terminal[:, None, None], torch.lerp(interval_target, source_posterior, terminal_weight),
                interval_target,
            )
        teacher[offdiag] = torch.where(keep & (mass > 0), interval_target, source_posterior)
        if semigroup_target is not None and rows.numel():
            teacher[rows] = torch.lerp(teacher[rows], semigroup_target, blend_weights[:, None, None])
        return teacher

    def _late_terminal_intervals(self, source, target):
        return (source >= self.augmentation.insertion_schedule.insert_end) & (target == 1)

    def _content_state(self, ids, noise, arrivals, source, target, visible):
        return self._state(ids, noise, arrivals, source, visible)

    def _content_prediction(self, latents, tau_s, sigma, tau_t, active):
        return self.forward(latents, tau_s, sigma, tau_t, active_mask=active)

    def _distillation_token_loss(self, reference, prediction, active, interval_steps, target):
        return -(reference * prediction).sum(-1)

    def _weight_terminal_tokens(self, token_loss, active, source, target, weight):
        terminal = self._late_terminal_intervals(source, target)
        offdiag = source < target
        offdiag_active = active & offdiag[:, None]
        weights = 1 + (weight - 1) * terminal[:, None].float()
        # Keep the total off-diagonal weight fixed while redistributing it.
        normalization = offdiag_active.sum().clamp_min(1) / (
            offdiag_active * weights
        ).sum().clamp_min(1)
        return torch.where(offdiag[:, None], token_loss * weights * normalization, token_loss)

    def loss(self, x0, current_accumulation_step=None, train_mode=False, *, diagonal_mask=None):
        if diagonal_mask is None:
            diag, offdiag = self._get_split_indices(
                len(x0), current_accumulation_step, (self.config.algo.diagonal_fraction,)
            )
        else:
            if diagonal_mask.shape != (len(x0),) or diagonal_mask.dtype != torch.bool:
                raise ValueError("Supply one boolean diagonal assignment per sample.")
            diagonal_mask = diagonal_mask.to(x0.device)
            diag = diagonal_mask.nonzero(as_tuple=True)[0]
            offdiag = (~diagonal_mask).nonzero(as_tuple=True)[0]
        reset_fraction = float(self.config.algo.get("progressive_reset_rollin_fraction", 0.0))
        rollin_fraction = float(self.config.algo.get("terminal_rollin_fraction", 0.0))
        rollin_fraction = (reset_fraction or rollin_fraction) if train_mode else 0.0
        source, target, arrival, before, new, interval_steps, rollin, raw_arrival = self._intervals(
            x0, diag, offdiag, prepare_rollin=rollin_fraction > 0, reset_rollin=reset_fraction > 0,
        )
        tau_s, tau_t = self._t_to_tau(source), self._t_to_tau(target)
        noise = self._sampling_insertion_noise(
            torch.randn((*x0.shape, self.vocab_size), device=self.device, dtype=self.dtype)
        )

        latents, sigma, active, _ = self._state(x0, noise, arrival, source, before)
        rolled = None
        rollin_insertion_head = self.config.algo.get("rollin_insertion_head", False)
        if rollin is not None and rollin_insertion_head:
            selected = (rollin[:, 0] >= 0) & (torch.rand_like(source) < rollin_fraction)
            rows = selected.nonzero(as_tuple=True)[0]
            if rows.numel():
                rolled = self._transport_progressive_reset(
                    noise[rows], arrival[rows], source[rows], rollin[rows],
                )
                # The insertion head sees the state just before this interval's
                # new tokens enter. Keep the rollout in gold order for both views.
                prefix = before[rows].to(torch.int8).argsort(dim=1, descending=True, stable=True)
                latents.index_copy_(
                    0, rows, rolled.gather(1, prefix.unsqueeze(-1).expand_as(rolled)).to(latents.dtype),
                )
        hidden, cond = self.forward(
            latents, tau_s, sigma, tau_t, return_hidden=True, active_mask=active
        )[1:]
        gaps = before.long().cumsum(1) - before.long()
        width = (x0.shape[0], x0.shape[1] + 1)
        counts = x0.new_zeros(width).scatter_add_(1, gaps, new.long())
        lengths = active.sum(1)
        if self.insertion_head_mode == "integrated":
            missing = ~before & x0.ne(self.augmentation.pad_token)
            outstanding = x0.new_zeros(width).scatter_add_(1, gaps, missing.long())
            late_growth_weight = float(self.config.algo.get("late_growth_count_loss_weight", 1.0))
            count_loss_weight = None
            if late_growth_weight != 1:
                cutoff = self.augmentation.insertion_schedule.insert_end
                # Reweight the same realized counts only for jumps that start
                # with existing tokens and still fall in the insertion window.
                late_growth = (source > 1e-6) & (target > source + 1e-6) & (target <= cutoff + 1e-6)
                count_loss_weight = 1 + (late_growth_weight - 1) * late_growth.float()
            gap_loss = self._compute_insertion_loss(
                hidden, cond, outstanding, lengths, source, t_target=target,
                integrated_gap_counts=counts, count_loss_weight=count_loss_weight,
            )
            length_loss = gap_loss.new_zeros(())
        else:
            length_loss = self._length_loss(hidden, cond, active, x0)
            placement = self.insertion_head(hidden, cond, return_logits=True).float()
            valid = torch.arange(placement.shape[1], device=self.device) <= lengths[:, None]
            log_placement = F.log_softmax(placement.masked_fill(~valid, -torch.inf), dim=-1)
            gap_loss = -(log_placement.masked_fill(~valid, 0) * counts).sum() / counts.sum().clamp_min(1)

        visible = before | new
        order = visible.to(torch.int8).argsort(dim=1, descending=True, stable=True)
        latents, sigma, active, clocks = self._content_state(x0, noise, arrival, source, target, visible)
        if rollin is not None:
            if not rollin_insertion_head:
                selected = (rollin[:, 0] >= 0) & (torch.rand_like(source) < rollin_fraction)
                rows = selected.nonzero(as_tuple=True)[0]
            if rows.numel():
                if reset_fraction:
                    if rolled is None:
                        rolled = self._transport_progressive_reset(
                            noise[rows], arrival[rows], source[rows], rollin[rows],
                        )
                    on_policy = rolled.gather(1, order[rows].unsqueeze(-1).expand_as(rolled))
                else:
                    on_policy = self._transport_terminal_rollin(
                        x0[rows], noise[rows], arrival[rows], visible[rows], rollin[rows],
                    )
                latents.index_copy_(0, rows, on_policy.to(latents.dtype))
                del on_policy, rolled
            metric = "train/progressive_reset_rollin_share" if reset_fraction else "train/terminal_rollin_share"
            self.log(metric, selected.float().mean(), sync_dist=True)
        # Align clean token IDs with the same stable compaction as the latents.
        gold = x0.gather(1, order)
        content_target = target
        tau_content_target = tau_t
        semigroup_arrivals = None
        if train_mode and self.config.algo.get("short_student_semigroup_continuous_arrivals", False):
            # Use unsnapped pending arrivals only inside the composed target.
            # The coarse student still denoises the usual left-expanded canvas.
            continuous = torch.where(new, raw_arrival, arrival)
            semigroup_arrivals = continuous.gather(1, order).masked_fill(~active, 2.)
        sampling = self.config.sampling
        if sampling.get("posterior_refresh") is not None or sampling.get("stochastic_endpoint_transport", False):
            refresh = self._posterior_refresh_rate()
            refreshed_target = self._posterior_refresh_target(target, refresh)
            content_target = torch.where(source < target, refreshed_target, target)
            conditioning_time = self._posterior_refresh_conditioning_time(target, refresh)
            tau_content_target = self._t_to_tau(torch.where(source < target, conditioning_time, target))
        reference = self._teacher_targets(
            latents, sigma, active, clocks, source, content_target, offdiag, clean_ids=gold,
            interval_steps=interval_steps, interval_end=target, semigroup_arrivals=semigroup_arrivals,
        )
        boundary_weight = float(self.config.algo.get("native_boundary_weight", 0.0))
        if boundary_weight:
            markers = sorted({self.tokenizer.bos_token_id, self.tokenizer.eos_token_id})
            boundary_ids = gold.new_tensor(markers)
            reference = _native_boundary_targets(reference, gold, active, boundary_ids, boundary_weight)
        prediction = self._content_prediction(latents, tau_s, sigma, tau_content_target, active)
        token_loss = self._distillation_token_loss(reference, prediction, active, interval_steps, target)
        self._gs_offdiag_rows = source < target
        gold_diagonal_weight = float(self.config.algo.get("gold_diagonal_weight", 0.0))
        gold_terminal_weight = float(self.config.algo.get("gold_terminal_weight", 0.0))
        if gold_diagonal_weight or gold_terminal_weight:
            gold_loss = -prediction.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
            gold_loss = gold_loss.masked_fill(~active, 0.)
            diagonal = ~self._gs_offdiag_rows
            terminal = self._gs_offdiag_rows & self._late_terminal_intervals(source, target)
            diagonal_weight = diagonal[:, None].float() * gold_diagonal_weight
            min_signal = float(self.config.algo.get("gold_diagonal_min_signal", 0.0))
            if min_signal:
                diagonal_weight = diagonal_weight * ((1. - sigma) >= min_signal)
            gold_weight = diagonal_weight + terminal[:, None].float() * gold_terminal_weight
            token_loss = torch.lerp(token_loss, gold_loss, gold_weight)
        terminal_token_weight = float(self.config.algo.get("terminal_token_loss_weight", 1.0))
        if terminal_token_weight != 1:
            token_loss = self._weight_terminal_tokens(
                token_loss, active, source, target, terminal_token_weight,
            )
        entropy_weight = float(self.config.algo.get("document_entropy_weight", 0.0))
        if entropy_weight:
            rows = offdiag
            shortfall = _document_entropy_shortfall(prediction[rows], gold[rows], active[rows])
            penalty = shortfall.new_zeros(len(x0)).scatter(0, rows, shortfall)
            token_loss = token_loss + entropy_weight * penalty[:, None]
            if train_mode:
                self.log("train/document_entropy_shortfall",
                         shortfall.detach().sum() / max(1, len(rows)), sync_dist=True)
        few_step_entropy_weight = float(self.config.algo.get("few_step_readout_entropy_weight", 0.0))
        one_step_entropy_weight = float(self.config.algo.get(
            "one_interval_readout_entropy_weight", few_step_entropy_weight,
        ))
        if train_mode and (few_step_entropy_weight or one_step_entropy_weight):
            readout = (interval_steps > 0) & (interval_steps <= 2) & (target == 1)
            rows = readout.nonzero(as_tuple=True)[0]
            two_step_margin = float(self.config.algo.get("two_interval_readout_entropy_margin", 0.))
            margin = (interval_steps[rows] == 2).float() * two_step_margin if two_step_margin else 0.
            shortfall = _document_entropy_shortfall(prediction[rows], gold[rows], active[rows], margin)
            penalty = shortfall.new_zeros(len(x0)).scatter(0, rows, shortfall)
            weight = torch.where(interval_steps == 1, one_step_entropy_weight, few_step_entropy_weight)
            token_loss = token_loss + (weight * penalty)[:, None]
            self.log("train/few_step_readout_entropy_shortfall",
                     shortfall.detach().sum() / max(1, len(rows)), sync_dist=True)
        if train_mode:
            initial = active & (source == 0)[:, None]
            self.log("train/initial_content_tokens", initial.sum().float(), sync_dist=True)
            self.log("train/length_loss", length_loss, sync_dist=True)
            self.log("train/gap_loss", gap_loss, sync_dist=True)
        return token_loss, active, gap_loss + self.length_loss_weight * length_loss


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config):
    if config.algo.name != "efm" or not config.algo.teacher_path:
        raise ValueError("Select algo=efm and supply the paired teacher checkpoint.")
    if os.environ.get("POST_INSERT_STUDENT_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["POST_INSERT_STUDENT_GPU_FRACTION"]))
    L.seed_everything(config.seed)
    _print_config(config, resolve=True, save_cfg=True)
    tokenizer = flm_dataloader.get_tokenizer(config)
    logger = flm_utils.get_logger(__name__)
    if config.mode == "train":
        _train(InsertionAlignedStudent, config, logger, tokenizer)
    elif config.mode == "sample_eval":
        _generate_samples(InsertionAlignedStudent, config, logger, tokenizer)
    else:
        raise ValueError("Use mode=train or mode=sample_eval.")


"""Grid-aligned atom and edge supervision for a EFlow graph teacher."""

import torch
import torch.nn.functional as F

from graphs.algo import GraphFlowMatching, _target_guide, _warp_time_grid, compute_graph_noise_levels_at_time
from graphs.common import (
    allocate, exact_targets, gap_counts, grid_for, interval_hazard, log_group,
    pack, training_interval,
)


def make_denoiser(config):
    experiment = config.get("experiment")
    if experiment is not None and experiment.get("structure_bond_prior"):
        return EFlowGraph(config)
    return GraphFlowMatching(config)


def propose_final_counts(prior, current, alpha):
    """Draw a final count conditional on the observed prefix of Bernoulli arrivals."""
    sizes = torch.arange(prior.numel(), device=prior.device)[None, :]
    have = current[:, None]
    missing = (sizes - have).clamp_min(0).float()
    # The alpha**have factor cancels across all candidate final sizes.
    log_remaining = torch.log1p(-alpha[:, None].clamp(max=1 - 1e-7))
    log_likelihood = (torch.lgamma(sizes.float() + 1)
                      - torch.lgamma(missing + 1) + missing * log_remaining)
    logits = (prior.float().log() + log_likelihood).masked_fill(sizes < have, -torch.inf)
    return torch.multinomial(logits.softmax(-1), 1).squeeze(1)


class EFlowGraph(GraphFlowMatching):
    def __init__(self, config):
        super().__init__(config)
        self.experiment = config.experiment
        prior = torch.tensor(self.experiment.get("structure_bond_prior", []), dtype=torch.float32)
        if prior.numel() and (prior.shape != (self.num_edge_classes,) or not torch.isfinite(prior).all()
                              or (prior <= 0).any() or self.noise_scale <= 0):
            raise ValueError("Provide one finite positive structural prior weight per edge class.")
        self.register_buffer("structure_bond_log_prior", prior.log(), persistent=False)
        if self.experiment.arm != "original" and self.insertion_head is None:
            raise ValueError("Set algo.learned_insertion=true for the grid experiment.")
        if self.experiment.arm != "original":
            self._grid(self.experiment.steps)

    def _grid(self, steps):
        return grid_for(self.insertion_schedule, steps, float(self.config.algo.insert_end),
                        self.experiment.insertion_fraction, self.device)

    def forward_net(self, *args, **kwargs):
        if getattr(self, "_counting_original", False):
            self.last_backbone_calls += 1
        return super().forward_net(*args, **kwargs)

    def compute_extra_features(self, X_t, E_t, node_mask, node_noise_levels=None):
        if self.structure_bond_log_prior.numel() and node_noise_levels is not None:
            sigma = torch.maximum(node_noise_levels[:, :, None], node_noise_levels[:, None, :]).float()
            # Each off-diagonal latent averages two independent Gaussian draws.
            variance = self.noise_scale ** 2 / 2
            precision = (1 - sigma) / (variance * sigma.clamp_min(0.05).square())
            E_t = E_t.float() * precision[..., None] + self.structure_bond_log_prior
            diagonal = torch.eye(E_t.shape[1], device=E_t.device, dtype=torch.bool)
            absent = ~(node_mask[:, :, None] & node_mask[:, None, :]) | diagonal
            E_t = E_t.masked_fill(absent[..., None], -torch.inf)
            E_t[..., 0].masked_fill_(absent, 0)
        return super().compute_extra_features(X_t, E_t, node_mask, node_noise_levels)

    def _forward_active(self, x, e, time, birth, active, return_hidden=False, target_time=None,
                        denoiser=None, native_features=False, noise_levels=None):
        if noise_levels is None:
            noise_levels, _ = compute_graph_noise_levels_at_time(time, birth, active)
        pairs = active[:, :, None] & active[:, None, :]
        diagonal = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        # RRWP reads edge probabilities before the transformer applies its mask.
        e_state = e
        if not native_features:
            absent = ~pairs & ~diagonal
            e_state = e.masked_fill(absent[..., None], -100)
            e_state[..., 0] = e[..., 0].masked_fill(absent, 0)
        mask = active.clone()
        # A fixed dummy node keeps attention finite for an empty graph.
        mask[:, 0] |= ~active.any(1)
        network = self if denoiser is None else denoiser
        x_state = x if native_features else x * active[..., None]
        return network.forward_net(x_state, e_state, time,
                                   time if target_time is None else target_time, mask,
                                   noise_levels, return_hidden=return_hidden)

    def _gap_predictions(self, hidden, time, active):
        distribution = self.insertion_head_mode == "distribution"
        values = self.insertion_head(hidden, time, return_logits=distribution).float()
        valid = torch.arange(values.shape[1], device=values.device) <= active.sum(1)[:, None]
        return values, valid

    @torch.no_grad()
    def _rollout_training_state(self, state_x, state_e, time, following, birth, active):
        """Advance existing coordinates and retain prior noise for the next arrivals."""
        rows = torch.arange(time.shape[0], device=time.device)[:, None]
        order = pack(active)
        pairs = (rows[:, :, None], order[:, :, None], order[:, None, :])
        logits_x, logits_e = self._forward_active(
            state_x[rows, order], state_e[pairs], time, birth.gather(1, order), active.gather(1, order))
        inverse = order.argsort(dim=1)
        inverse_pairs = (rows[:, :, None], inverse[:, :, None], inverse[:, None, :])
        x_target = logits_x[rows, inverse].softmax(-1).to(state_x.dtype)
        e_target = logits_e[inverse_pairs].softmax(-1).to(state_e.dtype)
        fraction = (following - time) / (1 - time)
        old_edges = active[:, :, None] & active[:, None, :]
        state_x = torch.lerp(state_x, x_target, (fraction[:, None] * active)[..., None])
        state_e = torch.lerp(
            state_e, e_target, (fraction[:, None, None] * old_edges)[..., None])
        diagonal = torch.eye(active.shape[1], dtype=torch.bool, device=time.device)
        return state_x, state_e.masked_fill(diagonal[..., None], 0)

    def _bond_count_loss(self, logits, targets, edges, atom_count, complete):
        """Match the expected counts of each bond type in fully grown graphs."""
        probabilities = logits.float().softmax(-1)[..., 1:]
        observed = F.one_hot(targets, self.num_edge_classes)[..., 1:]
        predicted_counts = (probabilities * edges[..., None]).sum(dim=(1, 2))
        observed_counts = (observed * edges[..., None]).sum(dim=(1, 2))
        per_atom_error = (predicted_counts - observed_counts) / atom_count[:, None].clamp_min(1)
        error = F.smooth_l1_loss(per_atom_error, torch.zeros_like(per_atom_error), reduction="none")
        return (error.sum(-1) * complete).sum() / complete.sum().clamp_min(1)

    def loss(self, x, e, real, train_mode=False):
        paired_every = int(self.experiment.get("paired_every", 1))
        if self.experiment.arm != "post_insert" or (train_mode and self.global_step % paired_every):
            return super().loss(x, e, real, train_mode)
        padding = int(self.max_n_nodes) - x.shape[1]
        if padding < 0:
            raise ValueError("A training graph exceeds algo.max_n_nodes.")
        x = F.pad(x, (0, padding))
        e = F.pad(e, (0, padding, 0, padding))
        real = F.pad(real, (0, padding), value=False)
        grid, n_insert = self._grid(self.experiment.steps)
        time, following, birth, before, new = training_interval(
            real, self.insertion_schedule, grid, n_insert)
        active = before | new
        truth_x = F.one_hot(x, self.num_node_classes).float()
        truth_e = F.one_hot(e, self.num_edge_classes).float()
        noise_x = self.noise_scale * torch.randn_like(truth_x)
        noise_e = self.noise_scale * torch.randn_like(truth_e)
        noise_e = (noise_e + noise_e.transpose(1, 2)) / 2
        sigma, _ = compute_graph_noise_levels_at_time(time, birth, active)
        edge_sigma = torch.maximum(sigma[:, :, None], sigma[:, None, :])
        state_x = torch.lerp(truth_x, noise_x, sigma[..., None])
        state_e = torch.lerp(truth_e, noise_e, edge_sigma[..., None])

        rows = torch.arange(x.shape[0], device=x.device)[:, None]
        before_order = pack(before)
        _, _, hidden = self._forward_active(
            state_x[rows, before_order], state_e[rows[:, :, None], before_order[:, :, None],
                                                before_order[:, None, :]], time,
            birth.gather(1, before_order), before.gather(1, before_order), return_hidden=True)
        if self.stop_insertion_head_gradient:
            hidden = hidden.detach()
        values, valid = self._gap_predictions(hidden, time, before)
        counts = gap_counts(before, new).float()
        if self.insertion_head_mode == "distribution":
            log_probs = values.masked_fill(~valid, -torch.inf).log_softmax(-1)
            growth_loss = -(counts * log_probs.masked_fill(~valid, 0)).sum()
            growth_loss = growth_loss / counts.sum().clamp_min(1)
        else:
            if self.insertion_head_mode != "integrated":
                values = values * interval_hazard(self.insertion_schedule, time, following)[:, None]
            valid = valid & (time[:, None] < self.config.algo.insert_end)
            growth_loss = ((values - counts * values.clamp_min(1e-6).log()) * valid).sum()
            growth_loss = growth_loss / valid.sum().clamp_min(1)

        rollout_every = self.experiment.get("rollout_every", 0)
        if train_mode and rollout_every and self.global_step // paired_every % rollout_every == 0:
            # There is no denoiser call at time one in the generation loop.
            next_time = torch.where(following < 1, following, time)
            state_x, state_e = self._rollout_training_state(state_x, state_e, time, next_time, birth, active)
            new = real & (birth == next_time[:, None])
            active = active | new
            time = next_time

        order = pack(active)
        pair_index = (rows[:, :, None], order[:, :, None], order[:, None, :])
        packed = active.gather(1, order)
        new = new.gather(1, order)
        logits_x, logits_e = self._forward_active(
            state_x[rows, order], state_e[pair_index], time, birth.gather(1, order), packed)
        loss_x = F.cross_entropy(logits_x.transpose(1, 2), x.gather(1, order), reduction="none")
        target_e = e[pair_index]
        loss_e = F.cross_entropy(logits_e.permute(0, 3, 1, 2), target_e, reduction="none")
        edges = torch.triu(packed[:, :, None] & packed[:, None, :], diagonal=1)
        new_edges = edges & (new[:, :, None] | new[:, None, :])
        new_bonds = new_edges & (target_e != 0)
        phase = "train" if train_mode else "val"
        log_group(self, phase, "new_atom_ce", loss_x, new)
        log_group(self, phase, "old_atom_ce", loss_x, packed & ~new)
        log_group(self, phase, "new_bond_ce", loss_e, new_bonds)
        log_group(self, phase, "new_no_bond_ce", loss_e, new_edges & (target_e == 0))
        log_group(self, phase, "old_edge_ce", loss_e, edges & ~new_edges)
        weight = self.experiment.new_weight
        bond_weight = self.experiment.get("new_bond_weight", 1.0) if train_mode else 1.0
        edge_weights = (1 + (weight - 1) * new_edges) * (1 + (bond_weight - 1) * new_bonds)
        bond_class_weights = self.experiment.get("bond_class_weights", [])
        if train_mode and bond_class_weights:
            edge_weights = edge_weights * loss_e.new_tensor(list(bond_class_weights))[target_e]
        loss_x = loss_x * (1 + (weight - 1) * new)
        loss_e = loss_e * edge_weights
        # The base loss divides by the active count, so normalize the weights here.
        loss_x = loss_x * packed.sum() / (packed.sum() + (weight - 1) * new.sum()).clamp_min(1)
        loss_e = loss_e * edges.sum() / (edge_weights * edges).sum().clamp_min(1)
        bond_count_weight = self.experiment.get("bond_count_weight", 0.0)
        if train_mode and bond_count_weight:
            atom_count = packed.sum(1)
            complete = (atom_count == real.sum(1)) & (atom_count > 1)
            count_loss = self._bond_count_loss(logits_e, target_e, edges, atom_count, complete)
            self.log("train/bond_count_loss", count_loss, on_step=True, sync_dist=True)
            # Broadcasting the scalar adds it once after the base class averages over edges.
            loss_e = loss_e + bond_count_weight * count_loss
        return loss_x, loss_e, packed, edges, growth_loss

    @torch.no_grad()
    def generate_samples(self, batch_size, num_steps=None, eps=1e-5, *,
                         target_sizes=None, growth_model=None, return_trace=False, return_endpoint=False,
                         size_prior=None, denoiser=None, denoiser_native_features=False,
                         skip_initial_growth_forward=False, tail_power=1.0, target_guidance=0.0,
                         growth_cdf_power=1.0, append_growth=False, append_native_arrivals=False,
                         snap_arrival_birth=False, native_arrival_solver="euler"):
        steps = self.experiment.steps if num_steps is None else num_steps
        if skip_initial_growth_forward and size_prior is None:
            raise ValueError("Skipping the empty-graph forward requires a training size prior.")
        if append_growth and (size_prior is None or skip_initial_growth_forward):
            raise ValueError("Appending nodes requires a training size prior and bypasses all gap forwards.")
        arrival_model = self if denoiser is None else denoiser
        if append_native_arrivals and (not append_growth or not arrival_model.use_insertion
                                      or tail_power != 1 or growth_cdf_power != 1):
            raise ValueError("Native arrivals require append growth on an insertion model's original grid.")
        if snap_arrival_birth and not append_native_arrivals:
            raise ValueError("Birth snapping requires native arrivals.")
        if native_arrival_solver not in ("euler", "adams-bashforth"):
            raise ValueError("Use euler or adams-bashforth for native arrivals.")
        use_multistep = native_arrival_solver == "adams-bashforth"
        if use_multistep and not append_native_arrivals:
            raise ValueError("The multistep solver requires native append arrivals.")
        if not 0 < tail_power < float("inf"):
            raise ValueError("The denoising tail power must be positive.")
        if not 0 <= target_guidance <= 1:
            raise ValueError("Target guidance must be in [0, 1].")
        if not 0 < growth_cdf_power < float("inf"):
            raise ValueError("The growth CDF power must be positive and finite.")
        if size_prior is not None:
            if target_sizes is not None or self.experiment.arm == "original":
                raise ValueError("The conditional size prior requires free growth on the aligned grid.")
            if (size_prior.shape != (int(self.max_n_nodes) + 1,)
                    or not torch.isfinite(size_prior).all() or (size_prior < 0).any()
                    or size_prior[0] != 0 or size_prior.sum() <= 0):
                raise ValueError("Supply a finite nonnegative size histogram with support in 1..capacity.")
            size_prior = size_prior.to(self.device)
        if self.experiment.arm == "original" and (
                return_trace or return_endpoint or denoiser is not None
                or denoiser_native_features or tail_power != 1 or target_guidance != 0
                or growth_cdf_power != 1):
            raise ValueError("Endpoint recording and sampler overrides require the aligned sampler.")
        if self.experiment.arm == "original" and target_sizes is None and growth_model is None:
            self.last_sizes = None
            self.last_backbone_calls = 0
            self._counting_original = True
            try:
                return super().generate_samples(batch_size, steps, eps)
            finally:
                self._counting_original = False
        growth = self if growth_model is None else growth_model
        arrival_schedule = growth.insertion_schedule
        if append_native_arrivals:
            sampling = arrival_model.config.sampling
            grid = _warp_time_grid(steps + 1, self.device, warp=sampling.get("time_warp", "uniform"),
                                   sigma_min=sampling.get("warp_sigma_min", 1e-3))[1:]
            n_insert = steps
            arrival_schedule = arrival_model.insertion_schedule
        else:
            grid, n_insert = self._grid(steps)
        if growth_cdf_power != 1:
            cdf = torch.arange(n_insert, device=self.device) / n_insert
            grid[:n_insert] = growth.insertion_schedule.inv(cdf.pow(growth_cdf_power))
        if tail_power != 1:
            cutoff = grid[n_insert]
            u = torch.linspace(0, 1, steps - n_insert + 1, device=self.device)
            grid[n_insert:] = 1 - (1 - cutoff) * (1 - u).pow(tail_power)
        capacity = int(self.max_n_nodes)
        if target_sizes is not None:
            target_sizes = exact_targets(target_sizes, batch_size, capacity, self.device)
        elif size_prior is None and growth.insertion_head_mode == "distribution":
            target_sizes = growth.sample_n_nodes(batch_size, self.device).clamp(1, capacity)
        x = self.noise_scale * torch.randn(batch_size, capacity, self.num_node_classes,
                                           device=self.device)
        e = self.noise_scale * torch.randn(batch_size, capacity, capacity, self.num_edge_classes,
                                           device=self.device)
        e = (e + e.transpose(1, 2)) / 2
        diagonal = torch.eye(capacity, dtype=torch.bool, device=self.device)[None, :, :, None]
        e = e.masked_fill(diagonal, 0)
        active = torch.zeros(x.shape[:2], dtype=torch.bool, device=self.device)
        birth = x.new_full(active.shape, 2)
        if return_trace:
            prior_x, prior_e = x, e
            midpoint_step = n_insert
            if append_native_arrivals:
                midpoint = torch.isclose(grid[:-1], grid.new_tensor(0.5)).nonzero().flatten()
                if midpoint.numel() != 1:
                    raise ValueError("A native distillation trajectory needs a forward at time 0.5.")
                midpoint_step = int(midpoint.item())
        previous_velocity = None
        for i in range(steps):
            time = grid[i].expand(batch_size)
            following = grid[i + 1].expand(batch_size)
            if i < n_insert:
                skip_growth = append_growth or (skip_initial_growth_forward and i == 0)
                if not skip_growth:
                    _, _, hidden = growth._forward_active(x, e, time, birth, active, return_hidden=True)
                    values, valid = growth._gap_predictions(hidden, time, active)
                arrival_start, arrival_end = time, following
                if append_native_arrivals:
                    arrival_start = grid[i - 1].expand(batch_size) if i else torch.zeros_like(time)
                    arrival_end = following if i == steps - 1 else time
                hazard = interval_hazard(arrival_schedule, arrival_start, arrival_end)
                proposed = target_sizes
                active_count = active.sum(1)
                if size_prior is not None:
                    proposed = propose_final_counts(
                        size_prior, active_count, arrival_schedule.at(arrival_start))
                if proposed is not None:
                    remaining = (proposed - active_count).float()
                    if i == n_insert - 1:
                        hazard = torch.ones_like(hazard)
                    total = torch.binomial(remaining, hazard)
                    if skip_growth:
                        ext = torch.zeros(batch_size, capacity + 1, dtype=torch.long, device=self.device)
                        ext.scatter_(1, active_count[:, None], total.long()[:, None])
                    else:
                        weights = (values.masked_fill(~valid, -torch.inf).softmax(-1)
                                   if growth.insertion_head_mode == "distribution"
                                   else values.clamp_min(1e-8) * valid)
                        ext = allocate(total, weights)
                else:
                    if growth.insertion_head_mode != "integrated":
                        values = values * hazard[:, None]
                    ext = torch.poisson(values * valid).long()
                previous = active
                x, e, active, birth = self._apply_ext_and_scatter(
                    x, e, active, birth, ext, time, diagonal, capacity)
                if append_native_arrivals:
                    # Only new nodes have a birth marker equal to this grid time.
                    uniform = torch.rand_like(birth)
                    # Keep arrival counts and random draws paired with the continuous-birth sampler.
                    if not snap_arrival_birth:
                        new = active & (birth == time[:, None])
                        lower = arrival_schedule.at(arrival_start)[:, None]
                        upper = arrival_schedule.at(arrival_end)[:, None]
                        quantiles = uniform.masked_fill(~new, 1).sort(dim=1).values
                        ordered = quantiles.gather(1, (new.cumsum(1) - 1).clamp_min(0))
                        cdf = torch.lerp(lower, upper, ordered)
                        born = arrival_schedule.inv(cdf).clamp(1e-6, 1 - 1e-6)
                        birth = torch.where(new, born, birth)
                if return_trace:
                    budget = capacity - previous.sum(1, keepdim=True)
                    ext = torch.minimum(ext, (budget - ext.cumsum(1) + ext).clamp_min(0))
                    shifts = ext.cumsum(1)[:, :-1]
                    pos = torch.arange(capacity, device=self.device)
                    prior_x, prior_e = self._scatter_survivor_values(
                        x, e, prior_x, prior_e, previous, pos + shifts)
                    if i > midpoint_step:
                        # Nodes and incident edges born after the midpoint had prior noise there.
                        mid_x, mid_e = self._scatter_survivor_values(
                            prior_x, prior_e, mid_x, mid_e, previous, pos + shifts)
            if return_trace and i == midpoint_step:
                mid_x, mid_e = x, e
            logits_x, logits_e = self._forward_active(
                x, e, time, birth, active, denoiser=denoiser,
                native_features=denoiser_native_features)
            if i != steps - 1:
                remaining_time = (1 - time).clamp_min(eps)
                dt = following - time
                factor = dt / remaining_time
                target_x = _target_guide(logits_x.softmax(-1), target_guidance)
                target_e = _target_guide(logits_e.softmax(-1), target_guidance)
                if use_multistep:
                    velocity_x = (target_x - x) / remaining_time[:, None, None]
                    velocity_e = (target_e - e) / remaining_time[:, None, None, None]
                x = torch.lerp(x, target_x, factor[:, None, None])
                e = torch.lerp(e, target_e, factor[:, None, None, None])
                if use_multistep:
                    if previous_velocity is not None:
                        last_x, last_e, last_active, last_dt = previous_velocity
                        correction = dt.square() / (2 * last_dt)
                        # Appends preserve the old prefix. Only those coordinates have history.
                        old_pairs = last_active[:, :, None] & last_active[:, None, :]
                        x = x + correction[:, None, None] * (velocity_x - last_x) * last_active[..., None]
                        e = e + correction[:, None, None, None] * (velocity_e - last_e) * old_pairs[..., None]
                    previous_velocity = velocity_x, velocity_e, active, dt
                e = e.masked_fill(diagonal, 0)
        if return_trace:
            return {
                "mask": active, "prior_x": prior_x, "prior_e": prior_e,
                "mid_x": mid_x, "mid_e": mid_e,
                "target_x": logits_x.float().softmax(-1),
                "target_e": logits_e.float().softmax(-1),
            }
        self.last_sizes = active.sum(1).tolist()
        self.last_backbone_calls = steps + (0 if append_growth else n_insert - int(skip_initial_growth_forward))
        if return_endpoint:
            return self._argmax_node_types(logits_x), logits_e, active
        atoms = self._argmax_node_types(logits_x).cpu()
        bonds = torch.triu(logits_e.argmax(-1), diagonal=1)
        bonds = (bonds + bonds.transpose(1, 2)).cpu()
        return [(atom[:n], bond[:n, :n]) for atom, bond, n in
                zip(atoms, bonds, self.last_sizes) if n]

    @staticmethod
    def _scatter_survivor_values(x, e, old_x, old_e, previous, dest):
        """Copy surviving node and edge values into their post-insertion slots."""
        result_x, result_e = x.clone(), e.clone()
        rows, slots = previous.nonzero(as_tuple=True)
        result_x[rows, dest[rows, slots]] = old_x[rows, slots]
        rows, left, right = (previous[:, :, None] & previous[:, None, :]).nonzero(as_tuple=True)
        result_e[rows, dest[rows, left], dest[rows, right]] = old_e[rows, left, right]
        return result_x, result_e

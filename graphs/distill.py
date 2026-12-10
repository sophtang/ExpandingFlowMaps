"""Distill a paired graph teacher to one or two graph-backbone calls."""

import argparse
import hashlib
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict

from graphs import train as base
from graphs.algo import compute_graph_noise_levels_at_time
from graphs.common import allocate, load_split_smiles, load_weights, save_results, size_metrics
from graphs.model import EFlowGraph, make_denoiser, propose_final_counts
from graphs.tail_clocks import clock_rates


class BudgetStudent(EFlowGraph):
    def jump(self, x, e, active, start, end):
        time = x.new_full((x.shape[0],), start)
        target = x.new_full((x.shape[0],), end)
        birth = torch.where(active, 0.0, 2.0)
        return self._forward_active(x, e, time, birth, active, target_time=target)

    @torch.no_grad()
    def sample_budget(self, size_counts, rows, calls, *, return_endpoint=False,
                      terminal_fraction=None, edge_temperature=1.0, terminal_atom_fraction=None,
                      first_growth_fraction=None, midpoint=0.5, retained_logits=0.0,
                      tail_denoiser=None, tail_native_features=False, tail_power=1.0,
                      refinement_student=None, tail_start_call=3, tail_solver="euler",
                      one_call_source_time=0.0, first_source_time=0.0, confidence_tail_clock=False):
        if not 0 <= one_call_source_time < 1 or (one_call_source_time and calls != 1):
            raise ValueError("A custom source time in [0, 1) requires a one-call student.")
        if not 0 < midpoint < 1 or (midpoint != 0.5 and (calls < 2 or terminal_fraction is None)):
            raise ValueError("A custom midpoint requires a partial terminal move and at least two calls.")
        if first_growth_fraction is not None and (
                calls < 2 or terminal_fraction is None or not 0 < first_growth_fraction < 1):
            raise ValueError("Staged growth requires a partial terminal move and at least two calls.")
        if not 0 <= first_source_time < midpoint or (first_source_time and first_growth_fraction is None):
            raise ValueError("A custom first source time requires staged growth and precedes the midpoint.")
        if calls < 1 or (calls > 2 and first_growth_fraction is None):
            raise ValueError("Use one or two calls, or staged growth with a longer budget.")
        if tail_denoiser is not None and first_growth_fraction is None:
            raise ValueError("An archived tail denoiser requires staged growth.")
        if tail_start_call not in (2, 3) or (tail_start_call == 2 and tail_denoiser is None):
            raise ValueError("Starting the tail at call two requires an archived denoiser.")
        if tail_solver not in ("euler", "midpoint") or (
                tail_solver == "midpoint" and (tail_start_call != 2 or calls < 4 or calls % 2)):
            raise ValueError("The midpoint solver requires an archived tail at call two and an even budget of at least four.")
        if confidence_tail_clock and (first_growth_fraction is None or tail_denoiser is None
                                      or tail_solver != "euler" or calls <= tail_start_call):
            raise ValueError("Confidence clocks require a staged Euler denoising tail with an update.")
        if refinement_student is not None and first_growth_fraction is None:
            raise ValueError("A separate refinement student requires staged growth.")
        if not 0 < tail_power < float("inf") or (tail_power != 1 and first_growth_fraction is None):
            raise ValueError("A nonuniform denoising grid requires staged growth and a positive power.")
        if not 0 <= retained_logits <= 1 or (retained_logits and first_growth_fraction is None):
            raise ValueError("Retained logits require staged growth and a weight in [0, 1].")
        sizes = torch.multinomial(size_counts.float(), rows, replacement=True)
        if first_growth_fraction is not None:
            sizes = torch.binomial(sizes.float(), torch.full_like(sizes, first_growth_fraction,
                                                                 dtype=torch.float)).long()
        n = self.max_n_nodes
        active = torch.arange(n, device=self.device)[None, :] < sizes[:, None]
        x = self.noise_scale * torch.randn(rows, n, self.num_node_classes, device=self.device)
        e = self.noise_scale * torch.randn(rows, n, n, self.num_edge_classes, device=self.device)
        e = (e + e.transpose(1, 2)) / 2
        diagonal = torch.eye(n, dtype=torch.bool, device=self.device)
        e = e.masked_fill(diagonal[..., None], 0)
        if calls == 1:
            x, e = self.jump(x, e, active, one_call_source_time, 1.0)
        elif first_growth_fraction is not None:
            x, e, active = self._sample_staged(
                x, e, active, diagonal, size_counts, calls, first_growth_fraction,
                terminal_fraction, edge_temperature, terminal_atom_fraction, midpoint, retained_logits,
                tail_denoiser, tail_native_features, tail_power, refinement_student, tail_start_call,
                tail_solver, first_source_time, confidence_tail_clock)
        else:
            if terminal_fraction is None:
                x, e = self.jump(x, e, active, 0.0, 0.5)
            else:
                pred_x, pred_e = self.jump(x, e, active, 0.0, 1.0)
                atom_fraction = terminal_fraction if terminal_atom_fraction is None else terminal_atom_fraction
                x = torch.lerp(x, pred_x.softmax(-1), atom_fraction)
                e = torch.lerp(e, (pred_e / edge_temperature).softmax(-1), terminal_fraction)
            e = e.masked_fill(diagonal[..., None], 0)
            x, e = self.jump(x, e, active, midpoint, 1.0)
        if return_endpoint:
            return self._argmax_node_types(x), e, active
        x = self._argmax_node_types(x).cpu()
        e = torch.triu(e.argmax(-1), diagonal=1)
        e = (e + e.transpose(1, 2)).cpu()
        sizes = active.sum(1).tolist()
        return [(a[:n], b[:n, :n]) for a, b, n in zip(x, e, sizes) if n], sizes

    def _sample_staged(self, x, e, active, diagonal, prior, calls, first_growth_fraction,
                       edge_fraction, edge_temperature, atom_fraction, midpoint_time, retained_logits,
                       tail_denoiser, tail_native_features, tail_power, refinement_student, tail_start_call,
                       tail_solver, first_source_time, confidence_tail_clock):
        start = x.new_full((x.shape[0],), first_source_time)
        midpoint = x.new_full(start.shape, midpoint_time)
        terminal = torch.ones_like(start)
        birth = torch.where(active, 0.0, 2.0)
        pred_x, pred_e, hidden = self._forward_active(
            x, e, start, birth, active, return_hidden=True, target_time=terminal)
        atom_fraction = edge_fraction if atom_fraction is None else atom_fraction
        x = torch.lerp(x, pred_x.softmax(-1), atom_fraction)
        e = torch.lerp(e, (pred_e / edge_temperature).softmax(-1), edge_fraction)

        current = active.sum(1)
        sizes = propose_final_counts(prior, current, torch.full_like(start, first_growth_fraction))
        values, valid = self._gap_predictions(hidden, midpoint, active)
        weights = (values.masked_fill(~valid, -torch.inf).softmax(-1)
                   if self.insertion_head_mode == "distribution" else values.clamp_min(1e-8) * valid)
        ext = allocate(sizes - current, weights)
        previous = active
        x, e, active, birth = self._apply_ext_and_scatter(
            x, e, active, birth, ext, midpoint, diagonal[None, ..., None], self.max_n_nodes)
        grid = self._tail_grid(midpoint_time, calls, tail_power, x.device)
        if tail_solver == "midpoint":
            x, e = self._midpoint_tail(x, e, active, birth, diagonal, grid[:-1:2],
                                       tail_denoiser, tail_native_features)
        else:
            sigma = None
            for i, (current, following) in enumerate(zip(grid[:-1], grid[1:])):
                use_tail = i + 2 >= tail_start_call and tail_denoiser is not None
                if confidence_tail_clock and use_tail and sigma is None:
                    sigma, _ = compute_graph_noise_levels_at_time(current.expand_as(start), birth, active)
                logits_x, logits_e = self._forward_active(
                    x, e, current.expand_as(start), birth, active,
                    target_time=None if use_tail else terminal,
                    denoiser=tail_denoiser if use_tail else refinement_student,
                    native_features=use_tail and tail_native_features, noise_levels=sigma)
                if i < calls - 2:
                    fraction = (following - current) / (1 - current)
                    atom_step = edge_step = fraction
                    if sigma is not None:
                        rates = clock_rates(sigma, logits_x.log_softmax(-1), active, random=None)
                        ratio = (1 - fraction).pow(rates).masked_fill(~active, 1)
                        next_sigma = sigma * ratio
                        # Training uses the noisier atom's clock for each bond.
                        edge_sigma = torch.maximum(sigma[:, :, None], sigma[:, None, :])
                        next_edge_sigma = torch.maximum(next_sigma[:, :, None], next_sigma[:, None, :])
                        atom_step = (1 - ratio)[..., None]
                        edge_step = (1 - next_edge_sigma / edge_sigma)[..., None]
                        sigma = next_sigma
                    x = torch.lerp(x, logits_x.softmax(-1), atom_step)
                    e = torch.lerp(e, logits_e.softmax(-1), edge_step)
                    e = e.masked_fill(diagonal[..., None], 0)
            x, e = logits_x, logits_e
        if retained_logits:
            destination = torch.arange(self.max_n_nodes, device=active.device) + ext.cumsum(1)[:, :-1]
            prior_x, prior_e = self._scatter_survivor_values(
                torch.zeros_like(x), torch.zeros_like(e), pred_x, pred_e, previous, destination)
            x = x + retained_logits * prior_x
            e = e + retained_logits * prior_e
        return x, e, active

    @staticmethod
    def _tail_grid(midpoint, calls, power, device):
        if power == 1:
            return torch.linspace(midpoint, 1.0, calls, device=device)
        remaining = torch.linspace(1, 0, calls, device=device)
        grid = 1 - (1 - midpoint) * remaining.pow(power)
        grid[0] = midpoint
        if not torch.all(grid[1:] > grid[:-1]):
            raise ValueError("Tail steps must remain distinct at the chosen budget and power.")
        return grid

    def _midpoint_tail(self, x, e, active, birth, diagonal, grid, denoiser, native_features):
        def predict(x, e, time):
            return self._forward_active(x, e, time.expand(x.shape[0]), birth, active,
                                        denoiser=denoiser, native_features=native_features)

        for start, end in zip(grid[:-1], grid[1:]):
            middle = (start + end) / 2
            x0, e0 = predict(x, e, start)
            fraction = (middle - start) / (1 - start)
            mid_x = torch.lerp(x, x0.softmax(-1), fraction)
            mid_e = torch.lerp(e, e0.softmax(-1), fraction).masked_fill(diagonal[..., None], 0)
            xm, em = predict(mid_x, mid_e, middle)
            step = (end - start) / (1 - middle)
            x = x + step * (xm.softmax(-1) - mid_x)
            e = (e + step * (em.softmax(-1) - mid_e)).masked_fill(diagonal[..., None], 0)
        return predict(x, e, grid[-1])


@torch.no_grad()
def collect(teacher, count, batch, size_prior=None, denoiser=None, native_features=False,
            append_growth=False, append_native_arrivals=False, *, native_arrival_solver="euler"):
    data = {}
    for offset in range(0, count, batch):
        record = teacher.generate_samples(
            min(count - offset, batch), return_trace=True, size_prior=size_prior,
            denoiser=denoiser, denoiser_native_features=native_features, append_growth=append_growth,
            append_native_arrivals=append_native_arrivals, native_arrival_solver=native_arrival_solver)
        for key, value in record.items():
            data.setdefault(key, []).append(value.cpu())
    return {key: torch.cat(value) for key, value in data.items()}


def collect_cached(path, teacher, count, batch, prior, denoiser, args):
    options = (args.teacher_native_features, args.teacher_append_growth, args.teacher_native_arrivals)
    solver = args.teacher_native_arrival_solver
    if path is None:
        return collect(teacher, count, batch, prior, denoiser, *options, native_arrival_solver=solver)

    def digest(checkpoint):
        if checkpoint is None:
            return None
        with Path(checkpoint).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    device = teacher.device
    cuda = device.type == "cuda"
    signature = {
        "version": 1, "teacher": digest(args.teacher), "denoiser": digest(args.teacher_denoiser),
        "count": count, "batch": batch, "steps": args.teacher_steps, "seed": torch.initial_seed(),
        "prior": None if prior is None else prior.tolist(), "options": options,
        "backend": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if cuda else str(device),
    }
    if solver != "euler":
        signature["native_arrival_solver"] = solver
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if cached["signature"] != signature:
            raise ValueError(f"Trajectory cache {path} was generated with different teacher settings.")
        torch.set_rng_state(cached["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(cached["cuda_rng"], device)
        print(f"Loaded {count} teacher trajectories from {path}", flush=True)
        return cached["data"]

    data = collect(teacher, count, batch, prior, denoiser, *options, native_arrival_solver=solver)
    cached = {"signature": signature, "data": data, "cpu_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(cached, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {count} teacher trajectories to {path}", flush=True)
    return data


def terminal_training_step(student, record, edge_fraction, prefix_fraction, *, atom_fraction, midpoint,
                           first_student=None, first_source_time=0.0):
    """Build the same two-call input used at inference, with teacher-aligned slots."""
    active = record["mask"]
    prefix = active & (torch.rand(active.shape, device=active.device) < prefix_fraction)
    prior_x, prior_e = record["prior_x"], record["prior_e"]
    first_edges = prefix[:, :, None] & prefix[:, None, :]
    with torch.no_grad():
        first = student if first_student is None else first_student
        pred_x, pred_e = first.jump(prior_x, prior_e, prefix, first_source_time, 1.)
        x = torch.where(prefix[..., None], torch.lerp(prior_x, pred_x.softmax(-1), atom_fraction), prior_x)
        e = torch.where(first_edges[..., None],
                        torch.lerp(prior_e, pred_e.softmax(-1), edge_fraction), prior_e)
        diagonal = torch.eye(active.shape[1], device=active.device, dtype=torch.bool)
        e = e.masked_fill(diagonal[..., None], 0)
    time = prior_x.new_full((active.shape[0],), midpoint)
    birth = torch.where(prefix, 0.0, torch.where(active, midpoint, 2.0))
    return student._forward_active(x, e, time, birth, active, target_time=torch.ones_like(time))


@torch.no_grad()
def repair_teacher_targets(data, teacher, train, batch, readout, bias):
    """Apply the benchmark decoder to terminal bonds without changing rollout inputs."""
    # The endpoint evaluator imports BudgetStudent to evaluate the trained models.
    from graphs.endpoint_ablation import bond_count_caps, bond_count_prior, decode_edge_view

    masks = data["mask"]
    if not masks.any(dim=1).all():
        raise ValueError("Teacher bond repair requires a nonempty graph in each trajectory.")
    targets = data["target_e"].clone()
    caps = floors = None
    if readout == "connected_cycle_prune":
        caps = bond_count_caps(bond_count_prior(train), 0.75)
    elif readout == "connected_cycle_closure":
        floors = bond_count_caps(bond_count_prior(train), 0.5)
    elif readout == "connected_two_aromatic_heterocycles":
        floors = bond_count_caps(bond_count_prior(train), 0.25)
    changed_bonds = 0
    for start in range(0, len(masks), batch):
        block = slice(start, start + batch)
        atoms = teacher._argmax_node_types(data["target_x"][block])
        scores = targets[block].float().clamp_min(torch.finfo(torch.float32).tiny).log()
        scores[..., 1:] += bias
        views, _ = decode_edge_view(
            teacher, atoms, scores, masks[block], (readout,), cycle_caps=caps, cycle_floors=floors)
        for offset, (_, bonds) in enumerate(views[readout]):
            n = len(bonds)
            old = targets[start + offset, :n, :n]
            changed = bonds != old.argmax(-1)
            labels = F.one_hot(bonds, num_classes=old.shape[-1]).to(old.dtype)
            old.copy_(torch.where(changed[..., None], labels, old))
            changed_bonds += int(torch.triu(changed, diagonal=1).sum())
    return {**data, "target_e": targets}, changed_bonds


def valence_loss(edge_logits, targets, upper_edges, active, bond_orders):
    """Match the teacher's expected total bond order at each active atom."""
    residual = (edge_logits.float().softmax(-1) - targets.float()) @ bond_orders
    residual = residual * upper_edges
    per_atom = residual.sum(-1) + residual.sum(-2)
    errors = torch.nn.functional.smooth_l1_loss(
        per_atom, torch.zeros_like(per_atom), reduction="none")
    return (errors * active).sum() / active.sum().clamp_min(1)


def fit(student, data, updates, batch, *, terminal_rollout=None, staged_fraction=1.0,
        rollout_atom_fraction=0.45, rollout_midpoint=0.5, valence_weight=0.0,
        one_call_source_time=None, rollout_first_student=None, rollout_first_source_time=0.0):
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
    if valence_weight:
        # No-bond, single, double, triple, and optional aromatic.
        classes = student.num_edge_classes
        if classes not in (4, 5):
            raise ValueError("Valence supervision requires the molecular bond vocabulary.")
        bond_orders = torch.tensor([0., 1., 2., 3., 1.5][:classes], device=student.device)
    for i in range(updates):
        idx = torch.randint(len(data["mask"]), (batch,))
        d = {k: v[idx].to(student.device) for k, v in data.items()}
        active = d["mask"]
        edges = torch.triu(active[:, :, None] & active[:, None, :], diagonal=1)
        if rollout_first_student is not None:
            mode = 2
        else:
            mode = i % 3 if one_call_source_time is None else 0
        if mode == 0:
            source_time = 0.0 if one_call_source_time is None else one_call_source_time
            x, e = student.jump(d["prior_x"], d["prior_e"], active, source_time, 1.)
        elif mode == 1:
            x, e = student.jump(d["prior_x"], d["prior_e"], active, 0., 0.5)
        elif terminal_rollout is not None:
            prefix_fraction = staged_fraction if rollout_first_student is not None or i % 2 else 1.0
            x, e = terminal_training_step(
                student, d, terminal_rollout, prefix_fraction, atom_fraction=rollout_atom_fraction,
                midpoint=rollout_midpoint, first_student=rollout_first_student,
                first_source_time=rollout_first_source_time)
        else:
            mid_x, mid_e = d["mid_x"], d["mid_e"]
            if i % 2 == 1:
                with torch.no_grad():
                    mid_x, mid_e = student.jump(d["prior_x"], d["prior_e"], active, 0., 0.5)
                    diagonal = torch.eye(active.shape[1], device=active.device, dtype=torch.bool)
                    mid_e = mid_e.masked_fill(diagonal[..., None], 0)
            x, e = student.jump(mid_x, mid_e, active, 0.5, 1.)
        if mode == 1:
            loss_x = (x - d["mid_x"]).square().mean(-1)
            loss_e = (e - d["mid_e"]).square().mean(-1)
        else:
            loss_x = -(x.log_softmax(-1) * d["target_x"]).sum(-1)
            loss_e = -(e.log_softmax(-1) * d["target_e"]).sum(-1)
        loss = ((loss_x * active).sum() / active.sum().clamp_min(1)
                + student.lambda_E * (loss_e * edges).sum() / edges.sum().clamp_min(1))
        if valence_weight and mode != 1:
            loss = loss + valence_weight * valence_loss(e, d["target_e"], edges, active, bond_orders)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        if i == 0 or (i + 1) % 250 == 0:
            print(f"update {i + 1} mode={mode} loss={loss.item():.5f}", flush=True)
    student.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Override the QM9 dataset path in the checkpoint.")
    parser.add_argument("--teacher-samples", type=int, default=8192)
    parser.add_argument("--teacher-steps", type=int, default=64)
    parser.add_argument("--trajectory-cache", type=Path,
                        help="Save or reuse the same teacher trajectories across distillation runs.")
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-fcd", action="store_true")
    parser.add_argument("--train-size-prior", action="store_true")
    parser.add_argument("--init-student", type=Path, help="Initialize from a previous distilled student.")
    parser.add_argument("--teacher-denoiser", type=Path,
                        help="Use an archived checkpoint for the trajectory denoising passes.")
    parser.add_argument("--teacher-native-features", action="store_true")
    parser.add_argument("--teacher-append-growth", action="store_true",
                        help="Use the training prior and append teacher growth without gap forwards.")
    parser.add_argument("--teacher-native-arrivals", action="store_true",
                        help="Use the active denoiser's continuous arrival clock in rollout targets.")
    parser.add_argument("--teacher-native-arrival-solver", choices=("euler", "adams-bashforth"),
                        default="euler", help="Integrator for native arrival teacher trajectories.")
    parser.add_argument("--teacher-bond-readout",
                        choices=("connected_bond_downgrade", "connected_cycle_prune", "connected_cycle_closure",
                                 "connected_two_aromatic_heterocycles"),
                        help="Repair teacher endpoint bond targets before distilling them.")
    parser.add_argument("--teacher-bond-bias", type=float, default=0.0,
                        help="Add this bias to teacher bond scores before repair.")
    parser.add_argument("--terminal-rollout", type=float,
                        help="Train the second call on a partial first terminal prediction.")
    parser.add_argument("--rollout-first-student", type=Path,
                        help="Train only the second call using predictions from a frozen first student.")
    parser.add_argument("--rollout-atom-fraction", type=float, default=0.45,
                        help="Fraction of the first prediction used to update atom states.")
    parser.add_argument("--rollout-midpoint", type=float, default=0.5,
                        help="Time of the second forward on staged terminal updates.")
    parser.add_argument("--staged-fraction", type=float, default=1.0,
                        help="Retain this fraction of nodes in half of the terminal training prefixes.")
    parser.add_argument("--valence-weight", type=float, default=0.0,
                        help="Match teacher expected bond order totals at terminal predictions.")
    parser.add_argument("--one-call-source-time", type=float,
                        help="Train only the direct terminal jump, from this inference source time.")
    parser.add_argument("--reference-split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    if min(args.teacher_samples, args.samples, args.batch, args.updates) < 1 or args.teacher_steps < 2:
        parser.error("Use positive budgets and at least two teacher steps.")
    if not math.isfinite(args.valence_weight) or args.valence_weight < 0:
        parser.error("The valence weight must be finite and nonnegative.")
    if not math.isfinite(args.teacher_bond_bias) or (args.teacher_bond_bias and not args.teacher_bond_readout):
        parser.error("A nonzero finite teacher bond bias requires a teacher bond readout.")
    if args.terminal_rollout is not None and not 0 < args.terminal_rollout < 1:
        parser.error("The partial terminal update must be in (0, 1).")
    if not (0 < args.rollout_atom_fraction < 1 and 0 < args.rollout_midpoint < 1):
        parser.error("The rollout atom fraction and midpoint must be in (0, 1).")
    if args.terminal_rollout is None and (args.rollout_atom_fraction != 0.45 or args.rollout_midpoint != 0.5):
        parser.error("Custom terminal conditioning requires a terminal rollout.")
    if not 0 < args.staged_fraction <= 1 or (args.staged_fraction != 1 and args.terminal_rollout is None):
        parser.error("Staging requires a terminal rollout and a fraction in (0, 1].")
    if args.teacher_native_features and args.teacher_denoiser is None:
        parser.error("Specify the archived denoiser when using its native features.")
    if args.teacher_append_growth and not args.train_size_prior:
        parser.error("Append-growth trajectories require the training size prior.")
    if args.teacher_native_arrivals and not args.teacher_append_growth:
        parser.error("Native arrivals require append-growth trajectories.")
    if args.teacher_native_arrival_solver != "euler" and not args.teacher_native_arrivals:
        parser.error("The teacher arrival integrator requires native arrivals.")
    if args.one_call_source_time is not None:
        if not 0 <= args.one_call_source_time < 1 or args.terminal_rollout is not None:
            parser.error("One-call training needs a source time in [0, 1) and no terminal rollout.")
        if not (args.train_size_prior and args.teacher_append_growth):
            parser.error("One-call training requires append growth with the training size prior.")
    if args.rollout_first_student and (args.terminal_rollout is None or args.staged_fraction == 1
                                       or not args.train_size_prior):
        parser.error("A frozen first student requires a terminal rollout, staged growth and the training size prior.")
    first_student = None
    first_source_time = 0.0
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    teacher_checkpoint = torch.load(args.teacher, map_location="cpu", weights_only=False)
    cfg = teacher_checkpoint["hyper_parameters"]["config"]
    del teacher_checkpoint
    if cfg.algo.name not in ("eflow", "bflm_graph"):
        parser.error("Distillation requires an EFlow graph teacher.")
    cfg.algo.name = "eflow"
    if cfg.algo.insert_end != 0.5 and not args.teacher_native_arrivals:
        parser.error("A teacher cutoff different from 0.5 requires native-arrival midpoint rollouts.")
    cfg.experiment.arm = "post_insert"
    cfg.experiment.steps = args.teacher_steps
    if args.teacher_append_growth:
        cfg.experiment.insertion_fraction = 0.5
    cfg.experiment.output = str(args.out / "evaluation.json")
    dc = cfg.data
    if args.data_root is not None:
        with open_dict(dc):
            dc.data_root = str(args.data_root.resolve())
            dc.pop("smiles_path", None)
    train, val, test = base.load_graph_datasets(
        dc.data_root, remove_h=dc.remove_h, aromatic=dc.aromatic,
        train_file=dc.get("train_file"), val_file=dc.get("val_file"),
        test_file=dc.get("test_file"), dataset_name=dc.name)
    prior = None
    if args.train_size_prior:
        sizes = train.slices["x"].diff()
        sizes = sizes[(sizes > 0) & (sizes <= cfg.algo.max_n_nodes)]
        prior = torch.bincount(sizes, minlength=cfg.algo.max_n_nodes + 1)
    reference_data = val if args.reference_split == "val" else test
    teacher = load_weights(EFlowGraph(cfg), args.teacher).to(args.device).eval()
    denoiser = None
    if args.teacher_denoiser is not None:
        denoiser_cfg = torch.load(
            args.teacher_denoiser, map_location="cpu", weights_only=False)["hyper_parameters"]["config"]
        denoiser = load_weights(make_denoiser(denoiser_cfg), args.teacher_denoiser).to(args.device).eval()
        signature = ("max_n_nodes", "num_node_classes", "num_edge_classes",
                     "atom_decoder", "noise_scale", "use_insertion")
        if any(getattr(teacher, key) != getattr(denoiser, key) for key in signature):
            parser.error("The teacher and archived denoiser use incompatible graph representations.")
    student = BudgetStudent(cfg).to(args.device)
    initial = teacher.state_dict() if args.init_student is None else torch.load(
        args.init_student, map_location="cpu", weights_only=False)["state_dict"]
    student.load_state_dict(initial, strict=True)
    del initial
    if args.rollout_first_student:
        saved_first = torch.load(args.rollout_first_student, map_location="cpu", weights_only=False)
        first_source_time = saved_first.get("one_call_source_time")
        if first_source_time is None or not 0 <= first_source_time < args.rollout_midpoint:
            parser.error("The first student must have a one-call source time below the rollout midpoint.")
        first_cfg = OmegaConf.create(saved_first["config"])
        with torch.random.fork_rng(devices=[]):
            first_student = BudgetStudent(first_cfg)
        fields = ("max_n_nodes", "num_node_classes", "num_edge_classes", "atom_decoder", "noise_scale")
        if any(getattr(first_student, key) != getattr(student, key) for key in fields):
            parser.error("The first student and refiner need compatible graph representations.")
        first_student.load_state_dict(saved_first["state_dict"], strict=True)
        first_student.eval().requires_grad_(False)
        del saved_first
    args.out.mkdir(parents=True, exist_ok=True)
    data = collect_cached(args.trajectory_cache, teacher, args.teacher_samples, args.batch,
                          prior, denoiser, args)
    counts = torch.bincount(data["mask"].sum(1), minlength=student.max_n_nodes + 1)
    print(f"Captured {args.teacher_samples} teacher trajectories; counts={counts.tolist()}", flush=True)
    teacher_bond_repair = None
    if args.teacher_bond_readout:
        data, edits = repair_teacher_targets(data, teacher, train, args.batch,
                                             args.teacher_bond_readout, args.teacher_bond_bias)
        teacher_bond_repair = dict(readout=args.teacher_bond_readout, bias=args.teacher_bond_bias,
                                   changed_bonds=edits)
        print(f"Repaired teacher endpoint targets: {edits} changed bonds.", flush=True)
    del teacher, denoiser
    if first_student is not None:
        first_student.to(args.device)
    fit(student, data, args.updates, args.batch,
        terminal_rollout=args.terminal_rollout, staged_fraction=args.staged_fraction,
        rollout_atom_fraction=args.rollout_atom_fraction, rollout_midpoint=args.rollout_midpoint,
        valence_weight=args.valence_weight, one_call_source_time=args.one_call_source_time,
        rollout_first_student=first_student, rollout_first_source_time=first_source_time)
    one_call_only = args.one_call_source_time is not None
    sample_counts = prior if one_call_only or first_student is not None else counts
    rollout_first_path = str(args.rollout_first_student) if args.rollout_first_student else None
    torch.save({"state_dict": student.state_dict(), "size_counts": sample_counts,
                "teacher": args.teacher, "updates": args.updates,
                "init_student": str(args.init_student) if args.init_student else None,
                "teacher_denoiser": str(args.teacher_denoiser) if args.teacher_denoiser else None,
                "teacher_native_features": args.teacher_native_features,
                "teacher_append_growth": args.teacher_append_growth,
                "teacher_native_arrivals": args.teacher_native_arrivals,
                "teacher_native_arrival_solver": args.teacher_native_arrival_solver,
                "teacher_bond_repair": teacher_bond_repair,
                "terminal_rollout": args.terminal_rollout, "staged_fraction": args.staged_fraction,
                "rollout_first_student": rollout_first_path,
                "rollout_atom_fraction": args.rollout_atom_fraction, "rollout_midpoint": args.rollout_midpoint,
                "valence_weight": args.valence_weight,
                "one_call_source_time": args.one_call_source_time,
                "teacher_samples": args.teacher_samples, "teacher_steps": args.teacher_steps,
                "config": OmegaConf.to_container(cfg, resolve=False)}, args.out / "student.pt")
    train_smiles = base.load_train_smiles(dc.data_root, dc.remove_h, smiles_path=dc.get("smiles_path"))
    reference = None if args.skip_fcd else load_split_smiles(
        dc.data_root, args.reference_split, dc.remove_h)
    test_sizes = reference_data.slices["x"].diff().tolist()
    results = {"teacher": args.teacher, "updates": args.updates,
               "teacher_node_count_histogram": counts.tolist(), "samples": args.samples,
               "dataset": dc.name, "reference_split": args.reference_split,
               "teacher_denoiser": str(args.teacher_denoiser) if args.teacher_denoiser else None,
               "teacher_native_features": args.teacher_native_features,
               "teacher_append_growth": args.teacher_append_growth,
               "teacher_native_arrivals": args.teacher_native_arrivals,
               "teacher_native_arrival_solver": args.teacher_native_arrival_solver,
               "teacher_bond_repair": teacher_bond_repair,
               "training_size_prior": prior.tolist() if prior is not None else None,
               "valence_weight": args.valence_weight,
               "one_call_source_time": args.one_call_source_time,
               "teacher_samples": args.teacher_samples, "teacher_steps": args.teacher_steps,
               "rollout_first_student": rollout_first_path}
    budgets = (2,) if first_student is not None else ((1,) if one_call_only else (1, 2))
    sampler = student if first_student is None else first_student
    sample_options = dict(one_call_source_time=args.one_call_source_time or 0.0)
    if first_student is not None:
        sample_options.update(
            terminal_fraction=args.terminal_rollout, terminal_atom_fraction=args.rollout_atom_fraction,
            first_growth_fraction=args.staged_fraction, midpoint=args.rollout_midpoint,
            first_source_time=first_source_time, refinement_student=student)
    for calls in budgets:
        torch.manual_seed(42)
        molecules, sizes = [], []
        for offset in range(0, args.samples, args.batch):
            samples, n = sampler.sample_budget(
                sample_counts.to(student.device), min(args.samples - offset, args.batch), calls,
                **sample_options)
            molecules.extend(samples)
            sizes.extend(n)
        scores = student.evaluate_molecules(molecules, train_smiles, reference, not args.skip_fcd)
        scores.pop("valid_smiles")
        scores.pop("relaxed_valid_smiles")
        scores["validity"] = scores["n_valid"] / args.samples
        scores["n_total"] = args.samples
        scores["size"] = size_metrics(sizes, test_sizes, student.max_n_nodes)
        scores["backbone_calls"] = calls
        results[f"{calls}_nfe"] = scores
    save_results(cfg, results)


if __name__ == "__main__":
    main()

"""Evaluate a saved molecular EFM with its native sampler and count backbone forwards."""

import argparse
from copy import deepcopy
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from graphs.algo import EFMGraph, compute_graph_noise_levels_at_time
from graphs.train import load_graph_datasets, load_train_smiles
from graphs.common import allocate, json_metrics, load_efm_checkpoint, load_split_smiles, size_metrics
from graphs.model import propose_final_counts


class CountedEFM(EFMGraph):
    capture_endpoint = False

    def forward_net(self, *args, **kwargs):
        self.backbone_calls += 1
        result = super().forward_net(*args, **kwargs)
        if self.capture_endpoint and len(result) == 2:
            self.endpoint = (*result, args[4])
        return result

    def generate_from_prior(self, batch_size, source_time):
        def condition(x, e, source, target, active, noise_levels, **kwargs):
            source = torch.full_like(source, source_time)
            birth = torch.zeros_like(active, dtype=source.dtype)
            sigma, _ = compute_graph_noise_levels_at_time(source, birth, active)
            return forward(x, e, source, target, active, sigma * active, **kwargs)

        forward = self.forward_net
        with patch.object(self, "forward_net", condition):
            return self.generate_samples(batch_size, num_steps=1)


    @torch.inference_mode()
    def generate_staged(self, batch_size, prior, calls, transport_prefix=False, *,
                        midpoint=None, retention=0.98, tail_power=1.0):
        """Grow a sampled prefix, then integrate flow maps to the endpoint."""
        prior = prior.to(self.device)
        initial_sizes = self.sample_n_nodes(batch_size, self.device).float()
        prefix = torch.binomial(initial_sizes, torch.full_like(initial_sizes, retention)).long()
        capacity = self.max_n_nodes
        slots = torch.arange(capacity, device=self.device)
        active = slots[None, :] < prefix[:, None]
        first_mask = active | ((slots[None, :] == 0) & (prefix[:, None] == 0))
        diagonal = torch.eye(capacity, dtype=torch.bool, device=self.device)[None, ..., None]
        x = self.noise_scale * torch.randn(batch_size, capacity, self.num_node_classes, device=self.device)
        e = self.noise_scale * torch.randn(
            batch_size, capacity, capacity, self.num_edge_classes, device=self.device)
        x = x * active[..., None]
        e = ((e + e.transpose(1, 2)) / 2).masked_fill(diagonal, 0)
        e = e * (active[:, :, None] & active[:, None, :])[..., None]
        source = x.new_full((batch_size,), 0.0 if transport_prefix else 0.1)
        if midpoint is None:
            midpoint = 0.5
        middle = torch.full_like(source, midpoint)
        target = torch.ones_like(source)
        birth = torch.where(active, 0.0, 2.0)
        sigma, _ = compute_graph_noise_levels_at_time(source, birth, active)
        prefix_target = middle if transport_prefix else target
        x_pred, e_pred, hidden = self.forward_net(
            x, e, source, prefix_target, first_mask, sigma, return_hidden=True)
        if transport_prefix:
            x = torch.lerp(x, x_pred.softmax(-1), middle[:, None, None])
            e = torch.lerp(e, e_pred.softmax(-1), middle[:, None, None, None])
        else:
            x = torch.lerp(x, x_pred.softmax(-1), 0.6)
            e = torch.lerp(e, e_pred.softmax(-1), 0.65)
        sizes = propose_final_counts(prior, prefix, torch.full_like(source, retention))
        valid_gaps = torch.arange(capacity + 1, device=self.device) <= prefix[:, None]
        gap_logits = self.insertion_head(hidden, middle, return_logits=True).float()
        probabilities = gap_logits.masked_fill(~valid_gaps, -torch.inf).softmax(-1)
        insertions = allocate(sizes - prefix, probabilities)
        x, e, active, birth = self._apply_ext_and_scatter(
            x, e, active, birth, insertions, middle, diagonal, capacity)
        grid = torch.linspace(0, 1, calls, device=self.device)
        if tail_power != 1:
            grid = 1 - (1 - grid).pow(tail_power)
            if not torch.all(grid[1:] > grid[:-1]):
                raise ValueError("Tail steps must remain distinct at the chosen budget and power.")
        for index, (left, right) in enumerate(zip(grid[:-1], grid[1:])):
            current = torch.lerp(middle, target, left)
            following = torch.lerp(middle, target, right)
            sigma, _ = compute_graph_noise_levels_at_time(current, birth, active)
            x_pred, e_pred = self.forward_net(x, e, current, following, active, sigma)
            if index == calls - 2:
                x, e = x_pred, e_pred
                break
            fraction = (following - current) / (1 - current)
            x = torch.lerp(x, x_pred.softmax(-1), fraction[:, None, None])
            e = torch.lerp(e, e_pred.softmax(-1), fraction[:, None, None, None])
            x = x * active[..., None]
            e = e.masked_fill(diagonal | ~(active[:, :, None] & active[:, None, :])[..., None], 0)
        atoms = self._argmax_node_types(x).cpu()
        raw = torch.triu(e.argmax(-1), diagonal=1)
        bonds = (raw + raw.transpose(1, 2)).cpu()
        return [(a[:n], b[:n, :n]) for a, b, n in zip(atoms, bonds, sizes.tolist())]


def evaluate(args):
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["hyper_parameters"]["config"]
    if cfg.algo.name not in ("efm", "bfmlm_graph") or cfg.data.name != "qm9":
        raise ValueError("Expected a QM9 EFM checkpoint.")
    model = CountedEFM(cfg)
    model.capture_endpoint = args.repair_bonds
    if args.exact_calls and not model.use_insertion:
        raise ValueError("Exact calibrated calls require an insertion-trained checkpoint.")
    if args.staged_growth and (model.insertion_head is None or model.insertion_head_mode != "distribution"):
        raise ValueError("Staged growth requires a trained distribution-mode insertion head.")
    del checkpoint
    step = load_efm_checkpoint(model, args.checkpoint, args.device)
    data = cfg.data
    cfm = args.cfm_data_root is not None
    split = "val" if cfm else "test"
    reference_root = str(args.cfm_data_root.resolve()) if cfm else data.data_root
    train, val, test = load_graph_datasets(
        reference_root, remove_h=data.remove_h, aromatic=False if cfm else data.aromatic,
        train_file=data.get("train_file"), val_file=data.get("val_file"),
        test_file=data.get("test_file"), dataset_name=data.name)
    dataset = val if cfm else test
    train_smiles = load_train_smiles(
        reference_root, data.remove_h, smiles_path=None if cfm else data.get("smiles_path"))
    reference = None if args.skip_fcd else load_split_smiles(
        reference_root, split, data.remove_h)
    reference_sizes = dataset.slices["x"].diff().tolist()
    cycle_floors = None
    if args.bond_repair_readout in (
        "connected_three_aromatic_heterocycles",
        "connected_aromatic_ring_completion",
    ):
        from graphs.endpoint_ablation import bond_count_caps, bond_count_prior

        cycle_floors = bond_count_caps(bond_count_prior(train), 0.5)
    benchmark_score = cfm_scorer(reference) if args.cfm_data_root is not None else None
    output = {"checkpoint": str(args.checkpoint), "teacher": cfg.algo.teacher_path,
              "training_updates": step, "training_data_root": data.data_root,
              "dataset": data.name, "samples": args.samples, "seed": args.seed,
              "requested_steps": args.steps, "complete": False, "samplers": {}}
    if args.cfm_data_root is not None:
        output.update(reference_data_root=reference_root, reference_split=split)
    if args.prior_source_time is not None:
        output["prior_source_time"] = args.prior_source_time
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(json_metrics(output), indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)

    if args.staged_growth:
        output.update(staged_growth=True, transport_prefix=args.transport_prefix)
        if args.staged_midpoint is not None:
            output["staged_midpoint"] = args.staged_midpoint
        if args.staged_retention != 0.98:
            output["staged_retention"] = args.staged_retention
        if args.staged_tail_power != 1:
            output["staged_tail_power"] = args.staged_tail_power
    if cycle_floors is not None:
        output["cycle_closure_quantile"] = 0.5
    original_sampling = deepcopy(cfg.sampling)
    for sampler in args.samplers:
        cfg.sampling = deepcopy(original_sampling)
        if sampler in ("no_substeps", "train_prior", "fixed_cap"):
            cfg.sampling.insert_substeps = 0
            cfg.sampling.force_insert_substeps = False
        if args.exact_calls:
            cfg.sampling.noise_removal = False
        print(f"Sampling mode: {sampler}", flush=True)
        sampling = OmegaConf.to_container(cfg.sampling, resolve=True)
        metrics = {}
        output["samplers"][sampler] = {"sampling": sampling, "metrics": metrics}
        if sampler in ("train_prior", "fixed_cap"):
            counts = train.slices["x"].diff()
            counts = counts[(counts > 0) & (counts <= model.max_n_nodes)]
            prior = torch.bincount(counts, minlength=model.max_n_nodes + 1).float()
            if sampler == "fixed_cap":
                prior.zero_()
                prior[-1] = 1

            def draw_sizes(rows, device):
                return torch.multinomial(prior.to(device), rows, replacement=True)

            sampling["training_size_counts"] = prior.long().tolist() if sampler == "train_prior" else None
            sampling["size_prior_counts"] = prior.long().tolist()
            with patch.object(model, "learned_insertion", False), patch.object(model, "sample_n_nodes", draw_sizes):
                sample_curve(model, args, train_smiles, reference, reference_sizes, benchmark_score,
                             metrics, publish, prior=prior, cycle_floors=cycle_floors)
        else:
            sample_curve(model, args, train_smiles, reference, reference_sizes, benchmark_score, metrics, publish)
    output["complete"] = True
    publish()


def cfm_scorer(reference):
    import numpy as np
    from fcd.fcd import get_predictions, load_ref_model
    from fcd.utils import calculate_frechet_distance, canonical

    model = load_ref_model()

    def moments(smiles):
        canonicalized = [value for raw in smiles if (value := canonical(raw)) is not None]
        if len(canonicalized) < 2:
            return None
        activations = get_predictions(model, canonicalized, device="cpu")
        cov = np.cov(activations, rowvar=False)
        return activations.mean(0), cov + np.eye(cov.shape[0]) * 1e-6

    target = moments(reference)
    if target is None:
        raise ValueError("The CFM reference needs at least two valid molecules.")

    def score(smiles):
        generated = moments(sorted(set(smiles)))
        return None if generated is None else float(calculate_frechet_distance(*generated, *target))

    return score


def repair_endpoint(model, native, readout, cycle_floors):
    from graphs.endpoint_ablation import decode_views

    x, edges, active = model.endpoint
    endpoint = model._argmax_node_types(x), edges, active
    decoded, _ = decode_views(model, endpoint, ("argmax", readout), (0.0,), cycle_floors=cycle_floors)
    raw = decoded["argmax"]
    if len(raw) != len(native) or any(
        not (torch.equal(atoms, native_atoms) and torch.equal(bonds, native_bonds))
        for (atoms, bonds), (native_atoms, native_bonds) in zip(raw, native)
    ):
        raise RuntimeError("The captured endpoint differs from the native sampler output.")
    return decoded[readout]


def score_molecules(model, molecules, args, train_smiles, reference, reference_sizes, benchmark_score):
    scores = model.evaluate_molecules(molecules, train_smiles, reference,
                                      compute_fcd=not args.skip_fcd and benchmark_score is None)
    valid_smiles = scores.pop("valid_smiles")
    scores.pop("relaxed_valid_smiles")
    if benchmark_score is not None:
        from rdkit import Chem

        scores["cfm_fcd"] = benchmark_score(valid_smiles)
        valid_sizes = [Chem.MolFromSmiles(smiles).GetNumAtoms() for smiles in valid_smiles]
        scores["valid_molecule_size"] = (
            size_metrics(valid_sizes, reference_sizes, model.max_n_nodes) if valid_sizes else None
        )
    scores.update(
        validity=scores["n_valid"] / args.samples,
        relaxed_validity=scores["n_relaxed_valid"] / args.samples,
        n_total=args.samples,
    )
    return scores


def sample_curve(model, args, train_smiles, reference, reference_sizes, benchmark_score, results, publish, *, prior=None, cycle_floors=None):
    for budget in args.steps:
        # The calibrated insertion sampler skips its initial empty interval.
        direct = args.prior_source_time is not None
        native = not (direct or args.staged_growth)
        steps = budget + int(args.exact_calls and native)
        torch.manual_seed(args.seed)
        molecules, repaired, counts = [], [], []
        elapsed = time.monotonic()
        for offset in range(0, args.samples, args.batch):
            current = min(args.samples - offset, args.batch)
            model.backbone_calls = 0
            if direct:
                batch = model.generate_from_prior(current, args.prior_source_time)
            elif args.staged_growth:
                batch = model.generate_staged(
                    current, prior, budget, args.transport_prefix, midpoint=args.staged_midpoint,
                    retention=args.staged_retention, tail_power=args.staged_tail_power)
            else:
                batch = model.generate_samples(current, num_steps=steps)
            molecules.extend(batch)
            calls = model.backbone_calls
            if args.exact_calls and calls != budget:
                raise RuntimeError(f"Expected {budget} backbone calls, measured {calls} at sample {offset}.")
            counts.append((calls, current))
            if args.repair_bonds:
                repaired.extend(repair_endpoint(model, batch, args.bond_repair_readout, cycle_floors))
        scores = score_molecules(model, molecules, args, train_smiles, reference, reference_sizes, benchmark_score)
        if args.repair_bonds:
            scores[args.bond_repair_readout] = score_molecules(
                model, repaired, args, train_smiles, reference, reference_sizes, benchmark_score)
        sizes = [len(nodes) for nodes, _ in molecules] + [0] * (args.samples - len(molecules))
        scores.update(
            backbone_nfe=sum(n * rows for n, rows in counts) / args.samples,
            backbone_nfe_range=[min(n for n, _ in counts), max(n for n, _ in counts)],
            size=size_metrics(sizes, reference_sizes, model.max_n_nodes),
        )
        if args.exact_calls:
            scores["nominal_steps"] = steps
        results[str(budget)] = scores
        publish()
        print(f"{steps} nominal steps: {scores['backbone_nfe']:.2f} NFE, "
              f"validity={scores['validity']:.4f}, FCD={scores.get('cfm_fcd', scores['fcd'])}, "
              f"elapsed={time.monotonic() - elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--samplers", nargs="+", choices=["saved", "no_substeps", "train_prior", "fixed_cap"],
                        default=["saved", "no_substeps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-fcd", action="store_true")
    parser.add_argument("--cfm-data-root", type=Path,
                        help="Evaluate against the prepared CFM validation split with CFM FCD.")
    parser.add_argument("--exact-calls", action="store_true",
                        help="Interpret steps as measured forwards for the calibrated insertion sampler.")
    parser.add_argument("--repair-bonds", action="store_true",
                        help="Also score the validity-preserving connected decoder on the same logits.")
    parser.add_argument("--prior-source-time", type=float,
                        help="Use a single prior-to-endpoint call with all sampled nodes born at time zero.")
    parser.add_argument("--bond-repair-readout",
                        choices=("connected_bond_downgrade", "connected_three_aromatic_heterocycles",
                                 "connected_aromatic_ring_completion"),
                        default="connected_bond_downgrade",
                        help="Select a connected decoder for the optional repaired scores.")
    parser.add_argument("--staged-growth", "--staged-two-call", action="store_true",
                        help="Start with a sampled prefix, add nodes after the first call, then denoise.")
    parser.add_argument("--transport-prefix", action="store_true",
                        help="Use a zero-to-midpoint flow map before inserting the remaining nodes.")
    parser.add_argument("--staged-midpoint", type=float,
                        help="Set the time of the insertion stage during staged growth.")
    parser.add_argument("--staged-retention", type=float, default=0.98,
                        help="Probability an atom from the sampled prior appears before insertion.")
    parser.add_argument("--staged-tail-power", type=float, default=1.0,
                        help="Warp the time grid after insertion. Values above one place more calls near the endpoint.")
    args = parser.parse_args()
    if not 0 < args.staged_retention < 1 or (args.staged_retention != 0.98 and not args.staged_growth):
        parser.error("Set a custom retention strictly between 0 and 1 for staged growth.")
    if (not math.isfinite(args.staged_tail_power) or args.staged_tail_power <= 0
            or (args.staged_tail_power != 1 and not args.staged_growth)):
        parser.error("A custom tail power requires staged growth and a positive finite value.")
    if args.staged_midpoint is not None and (
            not args.staged_growth or not 0 < args.staged_midpoint < 1):
        parser.error("A staged midpoint requires staged growth and a time strictly between 0 and 1.")
    if args.transport_prefix and not args.staged_growth:
        parser.error("Prefix transport requires staged growth.")
    if args.staged_growth and (not args.exact_calls or min(args.steps) < 2):
        parser.error("Staged growth requires an exact budget of at least two calls.")
    if args.prior_source_time is not None and (
            not 0 <= args.prior_source_time < 1 or not args.exact_calls or args.steps != [1]):
        parser.error("Prior conditioning requires exact 1-NFE evaluation and a source time in [0, 1).")
    if args.repair_bonds and not args.exact_calls:
        parser.error("Bond repair requires the calibrated exact-call sampler.")
    if args.bond_repair_readout != "connected_bond_downgrade" and not args.repair_bonds:
        parser.error("Select --repair-bonds to use a custom repaired readout.")
    if args.exact_calls and args.samplers != ["train_prior"]:
        parser.error("Exact calls require the train_prior sampler.")
    if args.cfm_data_root is not None and args.skip_fcd:
        parser.error("The CFM benchmark requires FCD scoring.")
    if min(args.samples, args.batch, *args.steps) < 1:
        parser.error("Use positive batch, sample and step counts.")
    evaluate(args)


if __name__ == "__main__":
    main()

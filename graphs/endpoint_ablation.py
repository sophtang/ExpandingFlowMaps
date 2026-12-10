"""Compare graph readouts on the same free-growth endpoint logits."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings

from graphs.algo import ATOM_VALENCY, GraphFlowMatching
from graphs.train import load_graph_datasets, load_train_smiles
from graphs.common import json_metrics, load_split_smiles, load_weights, register_experiments, size_metrics
from graphs.distill import BudgetStudent
from graphs.model import EFlowGraph, make_denoiser


def cap_decode(atoms, scores, valence, connect, target_bonds=None):
    """Keep high-confidence bonds that fit valence, optionally joining components."""
    n = len(atoms)
    remaining = valence[atoms].copy()
    parent = np.arange(n)

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    bonds = np.zeros((n, n), dtype=np.int64)
    left, right = np.triu_indices(n, 1)
    margin = scores[left, right, 1:4] - scores[left, right, :1]
    priority = np.argsort(-np.max(margin, axis=1), kind="stable")
    present = 0
    if connect:
        for edge in priority:
            i, j = left[edge], right[edge]
            ri, rj = root(i), root(j)
            if ri != rj and remaining[i] and remaining[j]:
                bonds[i, j] = bonds[j, i] = 1
                remaining[i] -= 1
                remaining[j] -= 1
                parent[ri] = rj
                present += 1

    if target_bonds is not None:
        for edge in priority:
            if present >= target_bonds:
                break
            i, j = left[edge], right[edge]
            if not bonds[i, j] and remaining[i] and remaining[j]:
                bonds[i, j] = bonds[j, i] = 1
                remaining[i] -= 1
                remaining[j] -= 1
                present += 1

    for index in np.argsort(-margin.reshape(-1), kind="stable"):
        edge, order = divmod(index, 3)
        if margin[edge, order] <= 0:
            break
        i, j = left[edge], right[edge]
        if target_bonds is not None and not bonds[i, j]:
            continue
        order += 1
        extra = order - bonds[i, j]
        if 0 < extra <= min(remaining[i], remaining[j]):
            bonds[i, j] = bonds[j, i] = order
            remaining[i] -= extra
            remaining[j] -= extra
    return torch.from_numpy(bonds)


def bond_count_prior(graphs):
    if getattr(graphs, "slices", None) is not None:
        left, right = graphs._data.edge_index
        edge_offsets = graphs.slices["edge_index"]
        edge_prefix = torch.nn.functional.pad((left < right).cumsum(0), (1, 0))
        bond_counts = edge_prefix[edge_offsets].diff()
        sizes = graphs.slices["x"].diff()
        selection = torch.as_tensor(list(graphs.indices()), dtype=torch.long)
        observations = zip(sizes[selection].tolist(), bond_counts[selection].tolist())
    else:
        observations = ((int(graph.num_nodes), int((graph.edge_index[0] < graph.edge_index[1]).sum()))
                        for graph in graphs)
    counts = {}
    for size, bonds in observations:
        counts.setdefault(size, Counter())[bonds] += 1
    return {
        size: (list(row), np.asarray(list(row.values()), dtype=float) / sum(row.values()))
        for size, row in counts.items()
    }


def bond_count_caps(prior, quantile):
    caps = {}
    for size, (counts, probabilities) in prior.items():
        order = np.argsort(counts)
        index = np.searchsorted(np.cumsum(probabilities[order]), quantile)
        caps[size] = counts[order[min(index, len(order) - 1)]]
    return caps


def atom_pair_bond_adjustment(graphs, atom_types, edge_types, *, presence=False):
    """Estimate a smoothed bond-type log ratio conditioned on the endpoint elements."""
    data = graphs._data
    atoms = data.x.argmax(-1)
    shifts = torch.repeat_interleave(graphs.slices["x"][:-1], graphs.slices["edge_index"].diff())
    left, right = data.edge_index + shifts
    classes = data.edge_attr.argmax(-1)
    node_counts = graphs.slices["x"].diff()
    selection = torch.as_tensor(list(graphs.indices()), dtype=torch.long)
    selected = torch.zeros(len(node_counts), dtype=torch.bool)
    selected[selection] = True
    included_edges = torch.repeat_interleave(selected, graphs.slices["edge_index"].diff())
    flat = ((atoms[left] * atom_types + atoms[right]) * edge_types + classes)[included_edges]
    counts = torch.bincount(flat, minlength=atom_types * atom_types * edge_types)
    counts = counts.reshape(atom_types, atom_types, edge_types)[..., 1:].float()
    counts = (counts + counts.transpose(0, 1)) / 2
    if presence:
        graph_ids = torch.repeat_interleave(torch.arange(len(node_counts)), node_counts)
        per_graph = torch.bincount(graph_ids * atom_types + atoms, minlength=len(node_counts) * atom_types)
        per_graph = per_graph.reshape(len(node_counts), atom_types)[selection]
        opportunities = per_graph.T @ per_graph - per_graph.sum(0).diag()
        present = counts.sum(-1)
        prior = present.sum() / opportunities.sum()
        probability = (present + 20 * prior) / (opportunities + 20)
        adjustment = (probability.logit() - prior.logit()).clamp(-3, 3)
        adjustment = adjustment[..., None].expand(-1, -1, edge_types - 1)
    else:
        baseline = counts.sum((0, 1)) + 1
        baseline /= baseline.sum()
        probability = counts + 20 * baseline
        probability /= probability.sum(-1, keepdim=True)
        adjustment = (probability.log() - baseline.log()).clamp(-3, 3)
    # The decoder maps the spare node class to carbon.
    fallback = torch.cat((torch.arange(atom_types), torch.zeros(1, dtype=torch.long)))
    adjustment = adjustment[fallback[:, None], fallback[None, :]]
    return torch.nn.functional.pad(adjustment, (1, 0))


def join_valid_fragments(mol, bonds, scores):
    """Join sanitized fragments at hydrogen-bearing sites without replacing their bonds."""
    fragments = Chem.GetMolFrags(mol)
    groups = np.empty(len(bonds), dtype=np.int64)
    for index, fragment in enumerate(fragments):
        groups[list(fragment)] = index
    available = np.array([atom.GetTotalNumHs() for atom in mol.GetAtoms()])
    joined = bonds.clone()
    left, right = np.triu_indices(len(bonds), 1)
    margin = scores[left, right, 1] - scores[left, right, 0]
    remaining = len(fragments) - 1
    for index in np.argsort(-margin, kind="stable"):
        i, j = left[index], right[index]
        if groups[i] == groups[j] or not (available[i] and available[j]):
            continue
        joined[i, j] = joined[j, i] = 1
        available[i] -= 1
        available[j] -= 1
        groups[groups == groups[j]] = groups[i]
        remaining -= 1
        if not remaining:
            return joined
    return None


def prune_invalid_valences(model, atoms, bonds, scores, *, allow_downgrade=False):
    """Reduce invalid valences with the smallest loss in bond score."""
    repaired = bonds.clone()
    for _ in range(2):
        mol = model._build_molecule(atoms, repaired)
        if model._mol2smiles(mol) is not None:
            return mol, repaired
        problem_atoms = {
            issue.GetAtomIdx() for issue in Chem.DetectChemistryProblems(mol)
            if issue.GetType() == "AtomValenceException"
        }
        if not problem_atoms:
            return None
        for i in sorted(problem_atoms):
            neighbors = repaired[i].nonzero().flatten().tolist()
            if not neighbors:
                continue
            candidates = []
            for j in neighbors:
                current = int(repaired[i, j])
                # Aromatic bonds may become single bonds if that reduces valence.
                orders = range(2 if current == 4 else current) if allow_downgrade else (0,)
                candidates.extend((scores[i, j, current] - scores[i, j, order], j, order)
                                  for order in orders)
            _, j, order = min(candidates)
            repaired[i, j] = repaired[j, i] = order
    mol = model._build_molecule(atoms, repaired)
    return (mol, repaired) if model._mol2smiles(mol) is not None else None


def repair_nonring_aromatic_bonds(mol, bonds):
    """Keep aromatic rings and downgrade aromatic bonds outside rings."""
    Chem.GetSymmSSSR(mol)
    repaired = bonds.clone()
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bonds[i, j] == 4 and not bond.IsInRing():
            repaired[i, j] = repaired[j, i] = 1
    return repaired


def prune_excess_cycles(model, atoms, bonds, scores, bond_cap):
    """Remove low-margin non-aromatic ring bonds while preserving connectivity."""
    excess = int(torch.triu(bonds != 0, diagonal=1).sum()) - bond_cap
    if excess <= 0:
        return bonds
    mol = model._build_molecule(atoms, bonds)
    if model._mol2smiles(mol) is None or len(Chem.GetMolFrags(mol)) != 1:
        return bonds
    bonds = bonds.clone()
    for _ in range(excess):
        candidates = []
        for bond in mol.GetBonds():
            i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            if bond.IsInRing() and not bond.GetIsAromatic() and bonds[i, j] == 1:
                candidates.append((scores[i, j, 1] - scores[i, j, 0], i, j))
        for _, i, j in sorted(candidates):
            bonds[i, j] = bonds[j, i] = 0
            trial = model._build_molecule(atoms, bonds)
            if model._mol2smiles(trial) is not None:
                mol = trial
                break
            bonds[i, j] = bonds[j, i] = 1
        else:
            break
    return bonds


def close_missing_cycles(model, atoms, bonds, scores, bond_floor):
    """Add scored single bonds that close 5–7 membered rings at hydrogen-bearing sites."""
    missing = bond_floor - int(torch.triu(bonds != 0, diagonal=1).sum())
    if missing <= 0:
        return bonds
    mol = model._build_molecule(atoms, bonds)
    if model._mol2smiles(mol) is None or len(Chem.GetMolFrags(mol)) != 1:
        return bonds

    closed = bonds.clone()
    left, right = np.triu_indices(len(bonds), 1)
    margin = scores[left, right, 1] - scores[left, right, 0]
    priority = np.argsort(-margin, kind="stable")
    for _ in range(missing):
        available = np.array([atom.GetTotalNumHs() for atom in mol.GetAtoms()])
        distance = Chem.GetDistanceMatrix(mol, force=True)
        candidates = (
            (left[index], right[index])
            for index in priority
            if available[left[index]] and available[right[index]]
            and 4 <= distance[left[index], right[index]] <= 6
        )
        for i, j in candidates:
            trial = Chem.RWMol(mol)
            trial.AddBond(int(i), int(j), Chem.BondType.SINGLE)
            if model._mol2smiles(trial) is not None:
                closed[i, j] = closed[j, i] = 1
                mol = trial
                break
        else:
            break
    return closed


def aromatize_ring(model, atoms, bonds, scores, elements=(6,), *, skip_aromatic=False):
    """Recover one aromatic ring using alternating single and double bonds."""
    mol = model._build_molecule(atoms, bonds)
    if model._mol2smiles(mol) is None:
        return bonds
    candidates = []
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) != 6 or any(mol.GetAtomWithIdx(i).GetAtomicNum() not in elements for i in ring):
            continue
        edges = tuple(zip(ring, ring[1:] + ring[:1]))
        if skip_aromatic and all(mol.GetBondBetweenAtoms(i, j).GetIsAromatic() for i, j in edges):
            continue
        if not all(int(bonds[i, j]) in (1, 2) for i, j in edges):
            continue
        candidates.extend(aromatic_bond_edits(bonds, scores, edges))
    return apply_aromatic_bond_edit(model, atoms, bonds, candidates)


def aromatic_bond_edits(bonds, scores, edges):
    for orders in ((1, 2) * 3, (2, 1) * 3):
        margin = sum(scores[i, j, order] - scores[i, j, int(bonds[i, j])]
                     for (i, j), order in zip(edges, orders))
        yield margin, edges, orders


def apply_aromatic_bond_edit(model, atoms, bonds, candidates):
    for _, edges, orders in sorted(candidates, reverse=True):
        trial = bonds.clone()
        for (i, j), order in zip(edges, orders):
            trial[i, j] = trial[j, i] = order
        aromatic = model._build_molecule(atoms, trial)
        if (model._mol2smiles(aromatic) is not None
                and all(aromatic.GetBondBetweenAtoms(i, j).GetIsAromatic() for i, j in edges)):
            return trial
    return bonds


def close_aromatic_path(model, atoms, bonds, scores, bond_floor, *, max_closures=1, elements=(6,),
                        aromatize_existing=False):
    """Prefer scored aromatic ring closures before filling the remaining bond count."""
    closed = bonds
    for _ in range(max_closures):
        mol = model._build_molecule(atoms, closed)
        if model._mol2smiles(mol) is None or len(Chem.GetMolFrags(mol)) != 1:
            return closed
        if mol.GetNumBonds() >= bond_floor:
            break

        sites = [atom.GetIdx() for atom in mol.GetAtoms()
                 if atom.GetAtomicNum() in elements and atom.GetTotalNumHs()]
        distance = Chem.GetDistanceMatrix(mol)
        candidates = []
        for offset, i in enumerate(sites):
            for j in sites[offset + 1:]:
                if distance[i, j] != 5:
                    continue
                path = Chem.GetShortestPath(mol, i, j)
                if any(mol.GetAtomWithIdx(k).GetAtomicNum() not in elements for k in path):
                    continue
                edges = tuple(zip(path, path[1:]))
                if not all(int(closed[u, v]) in (1, 2) for u, v in edges):
                    continue
                candidates.extend(aromatic_bond_edits(closed, scores, (*edges, (j, i))))
        updated = apply_aromatic_bond_edit(model, atoms, closed, candidates)
        if updated is closed:
            break
        closed = updated

    filled = close_missing_cycles(model, atoms, closed, scores, bond_floor)
    if aromatize_existing or closed is bonds:
        return aromatize_ring(model, atoms, filled, scores, elements, skip_aromatic=aromatize_existing)
    return filled


def decode_views(model, endpoint, readouts, bond_biases, bond_prior=None, rng=None,
                 edge_noise=(0.0,), pair_adjustment=None, pair_weights=(0.0,),
                 cycle_caps=None, cycle_floors=None, *, presence_adjustment=None, presence_weights=(0.0,),
                 sample_cycle_floors=False):
    atom, endpoint_edge, active = (x.detach().cpu() for x in endpoint)
    targets = None
    if bond_prior is not None:
        targets = []
        for size in active.sum(1).tolist():
            nearest = size if size in bond_prior else min(bond_prior, key=lambda n: abs(n - size))
            counts, probabilities = bond_prior[nearest]
            targets.append(max(size - 1, int(rng.choice(counts, p=probabilities))))
    results = {}
    noise = None
    if any(edge_noise):
        noise = torch.from_numpy(rng.gumbel(size=tuple(endpoint_edge.shape))).to(endpoint_edge.dtype)
    pair_indices = (atom[:, :, None], atom[:, None, :])
    bond_types = pair_adjustment[pair_indices] if pair_adjustment is not None else None
    bond_presence = presence_adjustment[pair_indices] if presence_adjustment is not None else None
    for temperature in edge_noise:
        perturbed = endpoint_edge if not temperature else endpoint_edge + temperature * noise
        for bias in bond_biases:
            edge = perturbed
            if bias:
                edge = perturbed.clone()
                edge[..., 1:] += bias
            for weight, presence_weight in product(pair_weights, presence_weights):
                adjusted = edge if not weight else edge + weight * bond_types
                if presence_weight:
                    adjusted = adjusted + presence_weight * bond_presence
                decoded, counts = decode_edge_view(
                    model, atom, adjusted, active, readouts, targets, cycle_caps, cycle_floors,
                    sample_cycle_floors=sample_cycle_floors)
                for readout, graphs in decoded.items():
                    name = readout if bias == 0 else f"{readout}_bond_bias_{bias:g}"
                    if temperature:
                        name += f"_edge_noise_{temperature:g}"
                    if weight:
                        name += f"_pair_weight_{weight:g}"
                    if presence_weight:
                        name += f"_pair_presence_{presence_weight:g}"
                    results[name] = graphs
    return results, counts


def decode_edge_view(model, atom, edge, active, readouts, targets=None, cycle_caps=None, cycle_floors=None,
                     *, sample_cycle_floors=False):
    counts = active.sum(1).tolist()
    raw = torch.triu(edge.argmax(-1), diagonal=1)
    raw = raw + raw.transpose(1, 2)
    elements = [Chem.Atom(symbol).GetAtomicNum() for symbol in model.atom_decoder]
    valence = np.array([ATOM_VALENCY[number] for number in elements] + [4])
    extended_valence = valence.copy()
    for idx, number in enumerate(elements):
        if number in (15, 16):
            extended_valence[idx] = max(Chem.GetPeriodicTable().GetValenceList(number))
    cycle_readouts = {
        "connected_cycle_prune": (cycle_caps, prune_excess_cycles),
        "connected_cycle_closure": (cycle_floors, close_missing_cycles),
        "connected_aromatic_path": (cycle_floors, close_aromatic_path),
        "connected_two_aromatic_paths": (cycle_floors, partial(close_aromatic_path, max_closures=2)),
        "connected_aromatic_heterocycle": (cycle_floors, partial(close_aromatic_path, elements=(6, 7))),
        "connected_two_aromatic_heterocycles": (
            cycle_floors, partial(close_aromatic_path, max_closures=2, elements=(6, 7))),
        "connected_three_aromatic_heterocycles": (
            cycle_floors, partial(close_aromatic_path, max_closures=3, elements=(6, 7))),
        "connected_aromatic_ring_completion": (
            cycle_floors, partial(close_aromatic_path, max_closures=3, elements=(6, 7),
                                  aromatize_existing=True)),
    }
    aromatic_closure = "connected_aromatic_closure" in readouts
    derived = (*cycle_readouts, "connected_aromatic_closure")
    decode_readouts = list(dict.fromkeys(
        "connected_bond_downgrade" if name in derived else name for name in readouts))
    cycle_adjustments = {name: cycle_readouts[name] for name in cycle_readouts if name in readouts}
    if aromatic_closure:
        cycle_adjustments["connected_aromatic_closure"] = cycle_readouts["connected_cycle_closure"]
    result = {name: [] for name in (*decode_readouts, *cycle_adjustments)}
    for row, (atom_ids, bond_ids, scores, n) in enumerate(zip(atom, raw, edge.numpy(), counts)):
        if not n:
            continue
        atom_ids, bond_ids, scores = atom_ids[:n], bond_ids[:n, :n], scores[:n, :n]
        decoded = (atom_ids, bond_ids)
        mol = model._build_molecule(*decoded)
        valid = model._mol2smiles(mol) is not None
        connected = valid and len(Chem.GetMolFrags(mol)) == 1
        for name in decode_readouts:
            if name == "connected_bond_prior":
                bonds = cap_decode(atom_ids.numpy(), scores, valence, True, targets[row])
                result[name].append((atom_ids, bonds))
            elif name == "argmax" or connected or (name == "valence" and valid):
                result[name].append(decoded)
            else:
                if name in ("connected_aromatic_preserve", "connected_aromatic_prune",
                            "connected_bond_downgrade", "connected_aromatic_ring_repair"):
                    repaired = (mol, bond_ids) if valid else None
                    if repaired is None and name != "connected_aromatic_preserve":
                        repair_bonds = (repair_nonring_aromatic_bonds(mol, bond_ids)
                                        if name == "connected_aromatic_ring_repair" else bond_ids)
                        repaired = prune_invalid_valences(
                            model, atom_ids, repair_bonds, scores,
                            allow_downgrade=name != "connected_aromatic_prune")
                    if repaired is not None:
                        repaired_mol, repaired_bonds = repaired
                        joined = (repaired_bonds if len(Chem.GetMolFrags(repaired_mol)) == 1
                                  else join_valid_fragments(repaired_mol, repaired_bonds, scores))
                        if joined is not None and model._mol2smiles(model._build_molecule(atom_ids, joined)) is not None:
                            result[name].append((atom_ids, joined))
                            continue
                repair_scores = scores
                aromatic = name.startswith("connected_aromatic") or (
                    name == "connected_bond_downgrade" and model.num_edge_classes == 5)
                if aromatic:
                    repair_scores = scores[..., :4].copy()
                    # Retain aromatic confidence in a Kekulé bond representation.
                    aromatic_scores = scores[..., 4:5] + np.log([2.0 / 3, 1.0 / 3])
                    repair_scores[..., 1:3] = np.logaddexp(repair_scores[..., 1:3], aromatic_scores)
                capacity = extended_valence if (aromatic and name != "connected_aromatic") else valence
                bonds = cap_decode(atom_ids.numpy(), repair_scores, capacity, name != "valence")
                result[name].append((atom_ids, bonds))
        for name, (thresholds, adjust) in cycle_adjustments.items():
            _, bonds = result["connected_bond_downgrade"][-1]
            if sample_cycle_floors and name != "connected_cycle_prune":
                threshold = targets[row]
            else:
                nearest = n if n in thresholds else min(thresholds, key=lambda size: abs(n - size))
                threshold = thresholds[nearest]
            bonds = adjust(model, atom_ids, bonds, scores, max(n - 1, threshold))
            if name == "connected_aromatic_closure":
                bonds = aromatize_ring(model, atom_ids, bonds, scores)
            result[name].append((atom_ids, bonds))
    return {name: result[name] for name in readouts}, counts


def model_for(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    denoiser = None
    refinement = None
    if args.native_teacher:
        cfg = checkpoint["hyper_parameters"]["config"]
        model = load_weights(GraphFlowMatching(cfg), args.checkpoint,
                             use_ema=not args.raw_weights).to(args.device).eval()
        if model.learned_insertion:
            raise ValueError("The native control requires a scheduled-insertion teacher.")

        def sample(rows, budget, calibrated_counts, *_):
            # Scheduled insertion starts with an empty graph and skips the t=0 forward.
            sampling_steps = budget + int(model.use_insertion)
            if calibrated_counts is None:
                model.generate_samples(rows, num_steps=sampling_steps)
            else:
                def sample_training_sizes(batch_size, device):
                    return torch.multinomial(calibrated_counts.to(device).float(), batch_size, replacement=True)

                with patch.object(model, "sample_n_nodes", sample_training_sizes):
                    model.generate_samples(rows, num_steps=sampling_steps)
            if native_endpoint is None:
                raise RuntimeError("The native sampler did not execute a terminal forward.")
            return native_endpoint
    elif args.student:
        if "config" in checkpoint:
            cfg = OmegaConf.create(checkpoint["config"])
        else:
            overrides = ["+experiment=post_insert", "algo.insert_end=0.5"]
            with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parent / "configs")):
                cfg = compose(config_name="config", overrides=overrides)
        model = BudgetStudent(cfg).to(args.device).eval()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        counts = checkpoint["size_counts"].to(args.device)
        if args.refinement_student:
            saved = torch.load(args.refinement_student, map_location="cpu", weights_only=False)
            refinement_cfg = OmegaConf.create(saved["config"]) if saved.get("config") is not None else cfg
            refinement = BudgetStudent(refinement_cfg)
            graph_fields = ("max_n_nodes", "num_node_classes", "num_edge_classes", "atom_decoder", "noise_scale")
            if any(getattr(model, key) != getattr(refinement, key) for key in graph_fields):
                raise ValueError("The first-call and refinement students use incompatible graph representations.")
            refinement.load_state_dict(saved["state_dict"], strict=True)
            refinement.to(args.device).eval()

        def sample(rows, budget, calibrated_counts, terminal_fraction, edge_temperature, atom_fraction):
            return model.sample_budget(
                counts if calibrated_counts is None else calibrated_counts,
                                rows, budget, return_endpoint=True, terminal_fraction=terminal_fraction,
                                edge_temperature=edge_temperature, terminal_atom_fraction=atom_fraction,
                                first_growth_fraction=args.student_first_growth_fraction,
                                midpoint=args.student_midpoint, retained_logits=args.retained_student_logits,
                                tail_denoiser=denoiser, tail_native_features=args.denoiser_native_features,
                                tail_power=args.tail_power, refinement_student=refinement,
                                tail_start_call=args.tail_start_call, tail_solver=args.tail_solver,
                                one_call_source_time=args.one_call_source_time,
                                first_source_time=args.student_first_source_time,
                                confidence_tail_clock=args.confidence_tail_clock)
    else:
        cfg = checkpoint["hyper_parameters"]["config"]
        if cfg.get("experiment") is None:
            # Archived learned-insertion teachers predate the post-insertion runner.
            with open_dict(cfg):
                cfg.experiment = {"steps": 64, "arm": "post_insert",
                                  "insertion_fraction": args.insertion_fraction}
        cfg.experiment.arm = "post_insert"
        cfg.experiment.insertion_fraction = args.insertion_fraction
        if args.append_insert_end is not None:
            cfg.algo.insert_end = args.append_insert_end
        if args.append_schedule is not None:
            cfg.algo.insertion_schedule = args.append_schedule
        if args.arrival_grid_sigma_min is not None:
            with open_dict(cfg.sampling):
                cfg.sampling.time_warp = "geometric"
                cfg.sampling.warp_sigma_min = args.arrival_grid_sigma_min
        model = load_weights(EFlowGraph(cfg), args.checkpoint,
                             use_ema=not args.raw_weights).to(args.device).eval()

        def sample(rows, budget, calibrated_counts, terminal_fraction, edge_temperature, atom_fraction):
            return model.generate_samples(rows, budget, return_endpoint=True,
                                          size_prior=calibrated_counts, denoiser=denoiser,
                                          denoiser_native_features=args.denoiser_native_features,
                                          skip_initial_growth_forward=args.skip_initial_growth_forward,
                                          tail_power=args.tail_power,
                                          target_guidance=args.target_guidance,
                                          growth_cdf_power=args.growth_cdf_power,
                                          append_growth=args.append_growth,
                                          append_native_arrivals=args.append_native_arrivals,
                                          snap_arrival_birth=args.snap_arrival_birth,
                                          native_arrival_solver=args.native_arrival_solver)
    if args.denoiser_checkpoint:
        saved = torch.load(args.denoiser_checkpoint, map_location="cpu", weights_only=False)
        denoiser_cfg = saved["hyper_parameters"]["config"]
        del saved
        denoiser = load_weights(make_denoiser(denoiser_cfg), args.denoiser_checkpoint).to(args.device).eval()
        signature = ("num_node_classes", "num_edge_classes", "atom_decoder", "noise_scale", "use_insertion")
        if any(getattr(denoiser, key) != getattr(model, key) for key in signature):
            raise ValueError("Growth and denoiser graphs use incompatible vocabularies or noise paths.")

    native_endpoint = None

    def measured_sample(*sample_args):
        nonlocal native_endpoint
        native_endpoint = None
        calls = 0

        def count_forward(forward):
            def forward_and_count(*args, **kwargs):
                nonlocal calls, native_endpoint
                calls += 1
                result = forward(*args, **kwargs)
                if args_for_native:
                    atoms, bonds = result
                    # The native sampler reads probabilities, so use the logits
                    # for the constrained decoder and the same class argmax.
                    active = args[4]
                    native_endpoint = model._argmax_node_types(atoms.softmax(-1)), bonds, active
                return result
            return forward_and_count

        args_for_native = args.native_teacher
        # Growth forwards can bypass GraphTransformer.forward to return hidden features.
        with ExitStack() as stack:
            for network in (model, denoiser, refinement):
                if network is None:
                    continue
                stack.enter_context(patch.object(
                    network, "forward_net", count_forward(network.forward_net)))
            endpoint = sample(*sample_args)
        return endpoint, calls

    return model, cfg, measured_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Override the QM9 dataset path in the checkpoint.")
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--raw-weights", action="store_true",
                        help="Use the teacher checkpoint's training weights instead of its EMA.")
    parser.add_argument("--native-teacher", action="store_true",
                        help="Evaluate an archived scheduled-insertion teacher with its native sampler.")
    parser.add_argument("--refinement-student",
                        help="Use a separate student checkpoint after the first staged forward.")
    parser.add_argument("--readouts", nargs="+",
                        choices=("argmax", "valence", "connected_valence", "connected_bond_prior",
                                 "connected_aromatic", "connected_aromatic_extended",
                                 "connected_aromatic_preserve", "connected_aromatic_prune",
                                 "connected_bond_downgrade", "connected_aromatic_ring_repair",
                                 "connected_cycle_prune", "connected_cycle_closure", "connected_aromatic_closure",
                                 "connected_aromatic_path", "connected_two_aromatic_paths",
                                 "connected_aromatic_heterocycle", "connected_two_aromatic_heterocycles",
                                 "connected_three_aromatic_heterocycles", "connected_aromatic_ring_completion"),
                        default=["argmax", "valence", "connected_valence"])
    parser.add_argument("--cycle-prune-quantile", type=float, default=0.75,
                        help="Training bond-count quantile by atom count for connected_cycle_prune.")
    parser.add_argument("--sample-cycle-floors", action="store_true",
                        help="Draw each closure target from training bond counts at the generated size.")
    parser.add_argument("--cycle-closure-quantile", type=float, default=0.5,
                        help="Training bond-count quantile by atom count for connected_cycle_closure.")
    parser.add_argument("--student-size-source", choices=("teacher", "train"), default="teacher")
    parser.add_argument("--teacher-size-source", choices=("model", "train_posterior"), default="model")
    parser.add_argument("--denoiser-checkpoint")
    parser.add_argument("--tail-start-call", type=int, choices=(2, 3), default=3,
                        help="First staged student call replaced by the archived denoiser.")
    parser.add_argument("--tail-solver", choices=("euler", "midpoint"), default="euler")
    parser.add_argument("--confidence-tail-clock", action="store_true",
                        help="Advance confident atoms faster within each noise band during staged Euler denoising.")
    parser.add_argument("--denoiser-native-features", action="store_true")
    parser.add_argument("--bond-biases", nargs="+", type=float, default=[0.0])
    parser.add_argument("--edge-readout-noise", nargs="+", type=float, default=[0.0],
                        help="Apply the given scales of Gumbel noise to endpoint bond logits.")
    parser.add_argument("--atom-pair-presence-weights", nargs="+", type=float, default=[0.0],
                        help="Add training log-odds adjustments for bond presence by element pair.")
    parser.add_argument("--atom-pair-bond-weights", nargs="+", type=float, default=[0.0],
                        help="Adjust endpoint bond order using training-set element pairs.")
    parser.add_argument("--terminal-fractions", nargs="+", type=float, default=[],
                        help="For the two-call student, also test partial terminal moves.")
    parser.add_argument("--edge-temperatures", nargs="+", type=float, default=[1.0])
    parser.add_argument("--terminal-atom-fractions", nargs="+", type=float,
                        help="Override the atom update fraction independently of the edge update.")
    parser.add_argument("--student-first-growth-fraction", type=float,
                        help="Reveal a prefix before the first call and grow using its gap features.")
    parser.add_argument("--one-call-source-time", type=float, default=0.0,
                        help="Condition a one-call student on this source time.")
    parser.add_argument("--student-first-source-time", type=float, default=0.0,
                        help="Condition the first terminal prediction of a staged student on this time.")
    parser.add_argument("--student-midpoint", type=float, default=0.5,
                        help="Condition the second terminal readout on this intermediate time.")
    parser.add_argument("--retained-student-logits", type=float, default=0.0,
                        help="Retain a fraction of first-call logits on nodes and edges that survive staging.")
    parser.add_argument("--only-terminal", action="store_true")
    parser.add_argument("--exact-calls", action="store_true",
                        help="Interpret teacher steps as a total backbone-call budget.")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fcd-device",
                        help="Device for ChemNet scoring. Defaults to the generation device.")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--insertion-fraction", type=float, default=0.75)
    parser.add_argument("--growth-intervals", type=int)
    parser.add_argument("--growth-cdf-power", type=float, default=1.0,
                        help="Use powers below one to concentrate arrivals in earlier growth intervals.")
    parser.add_argument("--skip-initial-growth-forward", action="store_true")
    parser.add_argument("--append-growth", action="store_true",
                        help="Use conditional counts and append nodes without a separate gap forward.")
    parser.add_argument("--append-native-arrivals", action="store_true",
                        help="Sample continuous arrivals online on the active denoiser's time grid.")
    parser.add_argument("--native-arrival-solver", choices=("euler", "adams-bashforth"), default="euler")
    parser.add_argument("--snap-arrival-birth", action="store_true",
                        help="Condition fresh latents on the current forward time as their birth time.")
    parser.add_argument("--append-insert-end", type=float,
                        help="Override the append-growth insertion cutoff at inference.")
    parser.add_argument("--append-schedule", choices=("cosine", "polynomial"),
                        help="Override the append-growth arrival schedule at inference.")
    parser.add_argument("--arrival-grid-sigma-min", type=float,
                        help="Set the final noise level of a geometric native-arrival time grid.")
    parser.add_argument("--tail-power", type=float, default=1.0)
    parser.add_argument("--target-guidance", type=float, default=0.0,
                        help="Mix intermediate teacher probabilities with their mode.")
    parser.add_argument("--reference-split", choices=("val", "test"), default="val")
    parser.add_argument("--alternate-reference", type=Path,
                        help="Also score FCD and size against an aligned held-out SMILES and sizes manifest.")
    parser.add_argument("--training-size-manifest", type=Path,
                        help="Use an alternate training histogram for the selected calibrated size prior.")
    parser.add_argument("--cfm-fcd", action="store_true",
                        help="Also score FCD on unique valid largest-fragment SMILES, as in CFM.")
    parser.add_argument("--skip-fcd", action="store_true")
    args = parser.parse_args()
    if args.native_teacher and (args.student or args.denoiser_checkpoint or not args.exact_calls
                                or args.append_growth
                                or args.skip_initial_growth_forward or args.growth_intervals is not None
                                or args.growth_cdf_power != 1 or args.target_guidance or args.tail_power != 1):
        parser.error("The native control requires exact calls and the checkpoint's native schedule.")
    if (args.alternate_reference or args.cfm_fcd) and args.skip_fcd:
        parser.error("An alternate reference or CFM score requires FCD evaluation.")
    staged_student = args.student_first_growth_fraction is not None
    if args.refinement_student and not (args.student and staged_student):
        parser.error("A separate refinement student requires staged student growth.")
    if min(args.samples, args.batch, *args.steps) < 1 or (
            args.student and not staged_student and any(step not in (1, 2) for step in args.steps)):
        parser.error("Use positive budgets. A student needs staged growth for budgets above two.")
    if args.exact_calls and not (args.student or args.native_teacher):
        minimum = 2 if args.append_growth or args.skip_initial_growth_forward else 3
        if min(args.steps) < minimum:
            parser.error(f"The selected teacher sampler requires at least {minimum} total backbone calls.")
    if args.terminal_fractions and (not args.student or (not staged_student and 2 not in args.steps)
                                     or any(not 0 < x < 1 for x in args.terminal_fractions)):
        parser.error("Terminal fractions require a student with at least two calls and values in (0, 1).")
    if any(not np.isfinite(t) or t <= 0 for t in args.edge_temperatures):
        parser.error("Edge temperatures must be positive and finite.")
    if args.edge_temperatures != [1.0] and not args.terminal_fractions:
        parser.error("Edge temperatures apply to terminal first moves.")
    if args.terminal_atom_fractions is not None and (
            not args.terminal_fractions or any(not 0 <= f <= 1 for f in args.terminal_atom_fractions)):
        parser.error("Atom fractions require a terminal first move and values in [0, 1].")
    if args.only_terminal and not args.terminal_fractions:
        parser.error("Specify at least one terminal fraction.")
    if staged_student and (not args.student or not args.only_terminal or min(args.steps) < 2
                           or not 0 < args.student_first_growth_fraction < 1):
        parser.error("Staged student growth requires --only-terminal, at least two calls and a fraction in (0, 1).")
    if not 0 <= args.one_call_source_time < 1 or (
            args.one_call_source_time and (not args.student or any(step != 1 for step in args.steps))):
        parser.error("A custom source time in [0, 1) requires a one-call student.")
    if not 0 <= args.student_first_source_time < args.student_midpoint or (
            args.student_first_source_time and not staged_student):
        parser.error("A custom first source time requires staged growth and precedes the midpoint.")
    if not 0 < args.student_midpoint < 1 or (args.student_midpoint != 0.5 and not args.only_terminal):
        parser.error("A custom student midpoint requires --only-terminal and a time in (0, 1).")
    if not 0 <= args.retained_student_logits <= 1 or (
            args.retained_student_logits and args.student_first_growth_fraction is None):
        parser.error("Retained logits require staged student growth and a weight in [0, 1].")
    if not all(np.isfinite(args.bond_biases)):
        parser.error("Bond biases must be finite.")
    if not 0 < args.cycle_closure_quantile <= 1:
        parser.error("The cycle-closure quantile must be in (0, 1].")
    if not 0 < args.cycle_prune_quantile <= 1:
        parser.error("The cycle-pruning quantile must be in (0, 1].")
    if any(not np.isfinite(x) or x < 0 for x in args.edge_readout_noise):
        parser.error("Endpoint edge noise must be nonnegative and finite.")
    if any(not np.isfinite(x) or x < 0 for x in (*args.atom_pair_bond_weights, *args.atom_pair_presence_weights)):
        parser.error("Bond-order adjustment weights must be nonnegative and finite.")
    if not np.isfinite(args.tail_power) or args.tail_power <= 0:
        parser.error("The tail power must be positive and finite.")
    if not 0 <= args.target_guidance <= 1:
        parser.error("Target guidance must be in [0, 1].")
    if not np.isfinite(args.growth_cdf_power) or args.growth_cdf_power <= 0:
        parser.error("The growth CDF power must be positive and finite.")
    if args.skip_initial_growth_forward and args.teacher_size_source != "train_posterior":
        parser.error("Skipping the first growth forward requires the training size prior.")
    if args.append_growth and (args.student or args.teacher_size_source != "train_posterior"
                               or args.skip_initial_growth_forward):
        parser.error("Appending growth requires a calibrated teacher and replaces all gap forwards.")
    if ((args.append_insert_end is not None or args.append_schedule) and not args.append_growth
            or args.append_insert_end is not None and not 0 < args.append_insert_end < 1):
        parser.error("Arrival schedule overrides require append growth and a cutoff in (0, 1).")
    if args.append_native_arrivals and (
            not args.append_growth or not args.exact_calls
            or args.growth_intervals is not None or args.tail_power != 1 or args.growth_cdf_power != 1):
        parser.error("Native arrivals require exact-call append growth on the denoiser's time grid.")
    if args.native_arrival_solver != "euler" and not args.append_native_arrivals:
        parser.error("The multistep solver requires native append arrivals.")
    if args.snap_arrival_birth and not args.append_native_arrivals:
        parser.error("Birth snapping requires native arrivals.")
    if (args.append_native_arrivals and args.denoiser_checkpoint
            and (args.append_insert_end is not None or args.append_schedule is not None)):
        parser.error("With native arrivals, schedule overrides require the sampling teacher as denoiser.")
    if args.arrival_grid_sigma_min is not None and (
            not args.append_native_arrivals or args.denoiser_checkpoint or args.native_teacher
            or not 0 < args.arrival_grid_sigma_min < 1):
        parser.error("A geometric arrival grid requires the sampling teacher and a final noise level in (0, 1).")
    if args.growth_intervals is not None and (args.growth_intervals < 1 or not args.exact_calls):
        parser.error("Specify positive growth intervals with an exact call budget.")
    if args.tail_start_call == 2 and (not args.student or not args.denoiser_checkpoint):
        parser.error("Starting the tail at call two requires an archived student denoiser.")
    if args.tail_solver == "midpoint" and (
            not staged_student or args.tail_start_call != 2 or any(n < 4 or n % 2 for n in args.steps)):
        parser.error("The midpoint solver requires an archived tail at call two and even budgets of at least four.")
    if args.confidence_tail_clock and (
            not staged_student or not args.denoiser_checkpoint or args.tail_solver != "euler"
            or min(args.steps) <= args.tail_start_call):
        parser.error("Confidence clocks require a staged Euler denoising tail with an update.")
    if args.student and (args.denoiser_checkpoint or args.denoiser_native_features) and (
            not staged_student or max(args.steps) < args.tail_start_call):
        parser.error("An archived student tail requires staged growth and a budget that reaches the tail.")
    if args.student and args.tail_power != 1 and not staged_student:
        parser.error("A nonuniform student tail requires staged growth.")
    if args.student and (args.skip_initial_growth_forward
                         or args.growth_intervals is not None or args.target_guidance != 0
                         or args.growth_cdf_power != 1):
        parser.error("Denoising and growth sampler overrides apply to the teacher.")
    if args.student and args.raw_weights:
        parser.error("Raw weights apply only to teacher checkpoints.")
    torch.manual_seed(args.seed)
    register_experiments()
    model, cfg, sample = model_for(args)
    aromatic_repairs = ("connected_aromatic", "connected_aromatic_extended",
                        "connected_aromatic_preserve", "connected_aromatic_prune", "connected_aromatic_ring_repair")
    if any(name in aromatic_repairs for name in args.readouts) and model.num_edge_classes != 5:
        parser.error("Aromatic repair requires the five-class bond vocabulary.")
    ds = cfg.data
    if args.data_root is not None:
        with open_dict(ds):
            ds.data_root = str(args.data_root.resolve())
            ds.pop("smiles_path", None)
    train, val, test = load_graph_datasets(ds.data_root, remove_h=ds.remove_h,
                                       aromatic=ds.aromatic, train_file=ds.get("train_file"),
                                       val_file=ds.get("val_file"), test_file=ds.get("test_file"),
                                       dataset_name=ds.name)
    calibrated_counts = None
    if ((args.student_size_source == "train" and not args.student)
            or (args.teacher_size_source == "train_posterior" and args.student)):
        parser.error("Select the size calibration for the model being evaluated.")
    if args.student_size_source == "train" or args.teacher_size_source == "train_posterior":
        train_sizes = train.slices["x"].diff()
        train_sizes = train_sizes[(train_sizes > 0) & (train_sizes <= model.max_n_nodes)]
        calibrated_counts = torch.bincount(train_sizes, minlength=model.max_n_nodes + 1)
    if args.training_size_manifest:
        prior = json.loads(args.training_size_manifest.read_text())
        values = prior["counts"]
        if (calibrated_counts is None or prior["dataset"] != ds.name or prior["split"] != "train"
                or len(values) != model.max_n_nodes + 1 or values[0] != 0
                or any(type(value) is not int or value < 0 for value in values) or not sum(values)):
            parser.error("The training manifest must provide valid counts for the model's calibrated size prior.")
        calibrated_counts = torch.tensor(values, dtype=torch.long)
    reference_data = val if args.reference_split == "val" else test
    use_bond_prior = "connected_bond_prior" in args.readouts
    use_cycle_cap = "connected_cycle_prune" in args.readouts
    cycle_floor_readouts = {
        "connected_cycle_closure", "connected_aromatic_closure", "connected_aromatic_path",
        "connected_two_aromatic_paths", "connected_aromatic_heterocycle", "connected_two_aromatic_heterocycles",
        "connected_three_aromatic_heterocycles", "connected_aromatic_ring_completion",
    }
    use_cycle_floor = bool(cycle_floor_readouts.intersection(args.readouts))
    if args.sample_cycle_floors and not use_cycle_floor:
        parser.error("--sample-cycle-floors requires a ring-closure readout.")
    bond_prior = bond_count_prior(train) if use_bond_prior or use_cycle_cap or use_cycle_floor else None
    cycle_caps = bond_count_caps(bond_prior, args.cycle_prune_quantile) if use_cycle_cap else None
    cycle_floors = None
    if use_cycle_floor and not args.sample_cycle_floors:
        cycle_floors = bond_count_caps(bond_prior, args.cycle_closure_quantile)
    pair_adjustment = None
    if any(args.atom_pair_bond_weights):
        pair_adjustment = atom_pair_bond_adjustment(train, model.num_atom_types, model.num_edge_classes)
    presence_adjustment = None
    if any(args.atom_pair_presence_weights):
        presence_adjustment = atom_pair_bond_adjustment(
            train, model.num_atom_types, model.num_edge_classes, presence=True)
    sizes = reference_data.slices["x"].diff().tolist()
    reference = None if args.skip_fcd else load_split_smiles(
        ds.data_root, args.reference_split, ds.remove_h)
    alternate = None
    if args.alternate_reference:
        alternate = json.loads(args.alternate_reference.read_text())
        if (alternate["dataset"] != ds.name or alternate["split"] != args.reference_split
                or len(alternate["smiles"]) != len(alternate["sizes"]) or len(alternate["sizes"]) < 10):
            parser.error("The alternate reference must match the dataset and split and pair SMILES with sizes.")
    train_smiles = load_train_smiles(ds.data_root, ds.remove_h, smiles_path=ds.get("smiles_path"))
    if reference is not None:
        from fcd.fcd import get_predictions, load_ref_model
        from fcd.utils import calculate_frechet_distance, canonical
        fcd_device = args.fcd_device or args.device

        def cfm_activations(smiles, cached_moments=None):
            canonicalized = [value for item in smiles if (value := canonical(item)) is not None]
            if len(canonicalized) < 2:
                return None
            if cached_moments is not None and canonicalized == smiles:
                mean, covariance = cached_moments
            else:
                activations = get_predictions(fcd_model, canonicalized, device=fcd_device)
                mean, covariance = activations.mean(0), np.cov(activations, rowvar=False)
            return mean, covariance + np.eye(covariance.shape[0]) * 1e-6

        fcd_model = load_ref_model()
        acts = get_predictions(fcd_model, reference, device=fcd_device)
        ref_mean, ref_cov = acts.mean(0), np.cov(acts, rowvar=False)
        if args.cfm_fcd:
            cfm_reference = cfm_activations(reference, (ref_mean, ref_cov))
            if cfm_reference is None:
                parser.error("The CFM FCD reference needs at least two valid SMILES.")
        if alternate is not None:
            acts = get_predictions(fcd_model, alternate["smiles"], device=fcd_device)
            alt_mean, alt_cov = acts.mean(0), np.cov(acts, rowvar=False)
    results = {"checkpoint": args.checkpoint, "samples": args.samples, "batch_size": args.batch,
               "seed": args.seed, "cfm_fcd": args.cfm_fcd,
               "teacher_use_ema": None if args.student else not args.raw_weights,
               "dataset": ds.name, "reference_split": args.reference_split,
               "native_teacher": args.native_teacher,
               "alternate_reference": str(args.alternate_reference) if alternate is not None else None,
               "training_size_manifest": str(args.training_size_manifest) if args.training_size_manifest else None,
               "budget_axis": "backbone_calls" if args.student or args.exact_calls else "steps",
               "student_size_source": args.student_size_source if args.student else None,
               "refinement_student": args.refinement_student,
               "student_first_growth_fraction": args.student_first_growth_fraction,
               "one_call_source_time": args.one_call_source_time if args.student else None,
               "student_midpoint": args.student_midpoint if args.student else None,
               "student_first_source_time": args.student_first_source_time if staged_student else None,
               "retained_student_logits": args.retained_student_logits if args.student else None,
               "teacher_size_source": (None if args.student else "train_marginal"
                                       if args.native_teacher and calibrated_counts is not None
                                       else args.teacher_size_source),
               "train_size_counts": calibrated_counts.tolist() if calibrated_counts is not None else None,
               "denoiser_checkpoint": args.denoiser_checkpoint,
               "denoiser_native_features": args.denoiser_native_features,
               "bond_biases": args.bond_biases,
               "edge_readout_noise": args.edge_readout_noise,
               "atom_pair_bond_weights": args.atom_pair_bond_weights,
               "atom_pair_presence_weights": args.atom_pair_presence_weights,
               "tail_power": args.tail_power,
               "tail_start_call": args.tail_start_call if args.student else None,
               "tail_solver": args.tail_solver if args.student else None,
               "target_guidance": args.target_guidance,
               "growth_cdf_power": args.growth_cdf_power,
               "skip_initial_growth_forward": args.skip_initial_growth_forward,
               "append_growth": args.append_growth,
               "append_native_arrivals": args.append_native_arrivals,
               "snap_arrival_birth": args.snap_arrival_birth,
               "native_arrival_solver": args.native_arrival_solver,
               "append_insert_end": args.append_insert_end,
               "append_schedule": args.append_schedule,
               "arrival_grid_sigma_min": args.arrival_grid_sigma_min,
               "budgets": {}}
    if args.confidence_tail_clock:
        results["confidence_tail_clock"] = True
    if cycle_caps is not None:
        results["cycle_prune_quantile"] = args.cycle_prune_quantile
    if args.sample_cycle_floors:
        results["sample_cycle_floors"] = True
    elif cycle_floors is not None:
        results["cycle_closure_quantile"] = args.cycle_closure_quantile
    experiment = cfg.get("experiment")
    structure_prior = experiment.get("structure_bond_prior") if experiment is not None else None
    if structure_prior:
        results["structure_bond_prior"] = list(structure_prior)
    if calibrated_counts is not None:
        calibrated_counts = calibrated_counts.to(args.device)
    cases = [] if args.only_terminal else [(budget, None, 1.0, None) for budget in args.steps]
    terminal_budgets = args.steps if staged_student else [2]
    cases.extend((budget, fraction, temperature, atom_fraction) for budget in terminal_budgets
                 for fraction in args.terminal_fractions
                 for temperature in args.edge_temperatures
                 for atom_fraction in args.terminal_atom_fractions or [None])
    for budget, terminal_fraction, edge_temperature, atom_fraction in cases:
        steps = budget
        if args.exact_calls and not (args.student or args.native_teacher or args.append_native_arrivals):
            if args.append_growth:
                growth = args.growth_intervals or min(steps - 1, max(1, round(steps * args.insertion_fraction)))
            else:
                total_intervals = budget + int(args.skip_initial_growth_forward)
                desired = round(total_intervals * args.insertion_fraction / (1 + args.insertion_fraction))
                growth = (min(max(1, desired), (total_intervals - 1) // 2)
                          if args.growth_intervals is None else args.growth_intervals)
                steps = total_intervals - growth
            if growth >= steps:
                parser.error("Leave at least one denoising-only interval.")
            model.experiment.insertion_fraction = growth / steps
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        counts = []
        batch_calls = set()
        views = {}
        for offset in range(0, args.samples, args.batch):
            endpoint, calls = sample(min(args.samples - offset, args.batch), steps,
                                     calibrated_counts, terminal_fraction, edge_temperature, atom_fraction)
            if (args.student or args.exact_calls) and calls != budget:
                raise RuntimeError(f"Requested {budget} calls, measured {calls} in batch at offset {offset}.")
            batch_calls.add(calls)
            decoded, n = decode_views(
                model, endpoint, args.readouts, args.bond_biases,
                bond_prior if use_bond_prior or args.sample_cycle_floors else None,
                rng, args.edge_readout_noise, pair_adjustment, args.atom_pair_bond_weights, cycle_caps, cycle_floors,
                presence_adjustment=presence_adjustment, presence_weights=args.atom_pair_presence_weights,
                sample_cycle_floors=args.sample_cycle_floors)
            counts.extend(n)
            for name, view in decoded.items():
                views.setdefault(name, []).extend(view)
        if len(batch_calls) != 1:
            raise RuntimeError(f"Backbone calls differ across batches: {sorted(batch_calls)}.")
        calls = batch_calls.pop()
        sampling_steps = steps + int(args.native_teacher and model.use_insertion)
        row = {"backbone_calls": calls, "steps": sampling_steps, "terminal_fraction": terminal_fraction,
               "edge_temperature": edge_temperature, "terminal_atom_fraction": atom_fraction,
               "generated_size": size_metrics(counts, sizes, model.max_n_nodes),
               "readouts": {}}
        if alternate is not None:
            row["alternate_generated_size"] = size_metrics(counts, alternate["sizes"], model.max_n_nodes)
        for name, molecules in views.items():
            scores = model.evaluate_molecules(molecules, train_smiles, compute_fcd=False)
            valid_smiles = scores.pop("valid_smiles")
            if reference is not None and len(valid_smiles) >= 10:
                acts = get_predictions(fcd_model, valid_smiles, device=fcd_device)
                mean, cov = acts.mean(0), np.cov(acts, rowvar=False)
                scores["fcd"] = calculate_frechet_distance(
                    mean, cov, ref_mean, ref_cov)
                if alternate is not None:
                    scores["alternate_fcd"] = calculate_frechet_distance(mean, cov, alt_mean, alt_cov)
            if args.cfm_fcd:
                cfm_generated = cfm_activations(sorted(set(valid_smiles)))
                scores["cfm_fcd"] = (None if cfm_generated is None else calculate_frechet_distance(
                    *cfm_generated, *cfm_reference))
            scores.pop("relaxed_valid_smiles")
            connected, largest, cycle_rank, aromatic_rings = 0, [], [], []
            for atoms, edges in molecules:
                mol = model._build_molecule(atoms, edges)
                if model._mol2smiles(mol) is None:
                    continue
                fragments = Chem.GetMolFrags(mol)
                connected += len(fragments) == 1
                largest.append(max(map(len, fragments)))
                cycle_rank.append(mol.GetNumBonds() - mol.GetNumAtoms() + len(fragments))
                aromatic_rings.append(CalcNumAromaticRings(mol))
            scores["validity"] = scores["n_valid"] / args.samples
            scores["connected_validity"] = connected / args.samples
            scores["valid_unique_fraction"] = scores["n_unique"] / args.samples
            scores["valid_largest_component_size"] = size_metrics(
                largest, sizes, model.max_n_nodes) if largest else None
            scores["mean_valid_cycle_rank"] = float(np.mean(cycle_rank)) if cycle_rank else None
            scores["mean_valid_aromatic_rings"] = float(np.mean(aromatic_rings)) if aromatic_rings else None
            row["readouts"][name] = scores
            print(steps, calls, terminal_fraction, name, scores["validity"], scores["fcd"], flush=True)
        key = str(budget) if terminal_fraction is None else f"{budget}_terminal_{terminal_fraction:g}"
        if edge_temperature != 1:
            key += f"_edge_temp_{edge_temperature:g}"
        if atom_fraction is not None:
            key += f"_atom_fraction_{atom_fraction:g}"
        results["budgets"][key] = row
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(json_metrics(results), indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)


if __name__ == "__main__":
    main()

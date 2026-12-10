"""Shared grid, count sampling and checkpoint utilities for discrete experiments."""

import math
from pathlib import Path

import numpy as np
import torch


def grid_for(schedule, steps, insert_end, insertion_fraction, device):
    if steps < 2 or not 0 < insert_end < 1 or not 0 < insertion_fraction < 1:
        raise ValueError("Use at least two steps and insertion fractions and end times in (0, 1).")
    n_insert = max(1, min(steps - 1, round(steps * insertion_fraction)))
    growth = schedule.inv(torch.linspace(0, 1, n_insert + 1, device=device))
    tail = torch.linspace(insert_end, 1, steps - n_insert + 1, device=device)
    return torch.cat((growth[:-1], tail)), n_insert


def training_interval(real, schedule, grid, n_insert):
    birth = schedule.sample(real.shape, device=real.device)
    slot = torch.searchsorted(grid[1:n_insert + 1].contiguous(), birth, right=True)
    slot = slot.clamp(max=n_insert - 1)
    interval = torch.randint(grid.numel() - 1, (real.shape[0],), device=real.device)
    before = real & (slot < interval[:, None])
    new = real & (slot == interval[:, None])
    return grid[interval], grid[interval + 1], grid[slot], before, new


def gap_counts(before, selected):
    prefix = before.long().cumsum(1) - before.long()
    counts = prefix.new_zeros((prefix.shape[0], prefix.shape[1] + 1))
    return counts.scatter_add_(1, prefix, selected.long())


def pack(active):
    return (~active).long().argsort(dim=1, stable=True)


def interval_hazard(schedule, time, next_time):
    current = schedule.at(time)
    following = schedule.at(next_time)
    return ((following - current) / (1 - current).clamp_min(1e-6)).clamp(0, 1)


def allocate(total, weights):
    """Allocate a fixed total across gaps with one categorical distribution."""
    total = total.long()
    result = torch.zeros_like(weights, dtype=torch.long)
    draws = int(total.max())
    if draws:
        chosen = torch.multinomial(weights, draws, replacement=True)
        keep = torch.arange(draws, device=weights.device) < total[:, None]
        result.scatter_add_(1, chosen, keep.long())
    return result


def exact_targets(value, batch, capacity, device):
    sizes = torch.as_tensor(value, device=device)
    if (sizes.shape != (batch,) or (sizes != sizes.long()).any()
            or ((sizes < 1) | (sizes > capacity)).any()):
        raise ValueError(f"Provide {batch} integer target sizes in [1, {capacity}].")
    return sizes.long()


def log_group(model, phase, name, values, mask):
    if model._trainer is None:
        return
    sums = torch.stack(((values.detach() * mask).sum(), mask.sum().float()))
    if model.trainer.world_size > 1:
        sums = model.all_gather(sums).reshape(-1, 2).sum(0)
    model.log(f"{phase}/{name}", sums[0] / sums[1].clamp_min(1),
              batch_size=mask.shape[0])


def load_weights(model, path, use_ema=True):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if missing or unexpected:
        raise ValueError(f"Checkpoint parameter mismatch: missing={missing}, unexpected={unexpected}")
    if use_ema and model.ema is not None and checkpoint.get("ema") is not None:
        model.ema.load_state_dict(checkpoint["ema"])
        model.ema.copy_to(model._get_parameters())
    if model.ema is not None:
        model.ema.shadow_params = [p.detach().clone() for p in model._get_parameters()]
        model.ema.num_updates = 0
    return model


def size_metrics(generated, reference, capacity):
    from scipy.stats import ks_2samp, wasserstein_distance

    return {
        "mean": sum(generated) / len(generated),
        "ks": float(ks_2samp(generated, reference).statistic),
        "wasserstein": float(wasserstein_distance(generated, reference)),
        "empty_fraction": generated.count(0) / len(generated),
        "cap_fraction": generated.count(capacity) / len(generated),
    }


def json_metrics(value):
    """Convert unavailable metrics to JSON null."""
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, (float, int)) and not math.isfinite(value):
        return None
    return value


def register_experiments():
    from hydra.core.config_store import ConfigStore

    for arm in ("original", "aligned", "post_insert"):
        ConfigStore.instance().store(group="experiment", name=arm, node={
            "arm": arm, "steps": 64, "insert_end": 0.5, "insertion_fraction": 0.75,
            "new_weight": 1.0, "new_bond_weight": 1.0, "paired_every": 1, "rollout_every": 0,
            "structure_bond_prior": [], "bond_class_weights": [], "bond_count_weight": 0.0,
            "init_checkpoint": "", "checkpoint": "",
            "growth_checkpoint": "", "use_ema": True, "samples": 1000,
            "batch_size": 64, "fcd": True, "reference_split": "test",
            "eval_exact_size": True, "output": "evaluation.json",
        })


def validate_experiment(config):
    experiment = config.experiment
    if experiment.steps < 1 or experiment.new_weight <= 0:
        raise ValueError("Use a positive number of steps and a positive new-element weight.")
    new_bond_weight = experiment.get("new_bond_weight", 1.0)
    if not math.isfinite(new_bond_weight) or new_bond_weight <= 0:
        raise ValueError("Use a finite, positive new-bond weight.")
    bond_class_weights = experiment.get("bond_class_weights", [])
    if bond_class_weights and (experiment.arm != "post_insert"
                               or len(bond_class_weights) != config.algo.num_edge_types
                               or any(not math.isfinite(w) or w <= 0 for w in bond_class_weights)):
        raise ValueError("Provide one finite, positive weight per bond class for post-insertion training.")
    bond_count_weight = experiment.get("bond_count_weight", 0.0)
    if (not math.isfinite(bond_count_weight) or bond_count_weight < 0
            or (bond_count_weight and experiment.arm != "post_insert")):
        raise ValueError("Use a finite, nonnegative bond count weight on the post-insertion arm.")
    if experiment.get("paired_every", 1) < 1:
        raise ValueError("Use a positive paired-supervision update period.")
    rollout_every = experiment.get("rollout_every", 0)
    if rollout_every < 0 or (rollout_every and experiment.arm != "post_insert"):
        raise ValueError("Set a nonnegative rollout period on the post-insertion arm.")
    if experiment.samples < 1 or experiment.batch_size < 1:
        raise ValueError("Use a positive evaluation sample and batch size.")
    if experiment.reference_split not in ("val", "test"):
        raise ValueError("Select val or test as the evaluation reference split.")


def save_results(config, results):
    import json

    out = Path(config.experiment.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_metrics(results), indent=2, allow_nan=False) + "\n")
    print(f"Saved {out}")


def load_split_smiles(data_root, split, remove_h):
    """Load the canonical SMILES stored alongside the processed split."""
    fname = f"{split}_smiles_{'no_h' if remove_h else 'h'}.npy"
    path = Path(data_root) / fname
    if path.is_file():
        print(f"  Loaded cached {split} SMILES from {path}")
        return np.load(path, allow_pickle=True).tolist()

    raise FileNotFoundError(f"Missing reference SMILES at {path}. Run the QM9 data preparation module.")


def load_efm_checkpoint(model, ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys: {len(missing)} (showing first 5: {missing[:5]})")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)} (showing first 5: {unexpected[:5]})")

    model.to(device)
    if model.ema is not None and "ema" in ckpt:
        model.ema.move_shadow_params_to_device(device)
        model.ema.load_state_dict(ckpt["ema"])
        # Copy EMA weights onto the live params (eval mode).
        model.ema.copy_to(model._get_parameters())
        print("  Applied EMA weights")
    elif model.ema is not None:
        print("  WARNING: model has EMA but checkpoint missing 'ema' key — using raw weights")
    model.eval()
    return ckpt.get("global_step", None)

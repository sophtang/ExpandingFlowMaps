"""Train or evaluate EFlow on molecular graphs."""

import hydra
import lightning as L
import torch
from rdkit import Chem

from graphs import train as base
from graphs.common import (
    load_split_smiles, load_weights, register_experiments, save_results, size_metrics, validate_experiment,
)
from graphs.model import EFlowGraph

register_experiments()


class ResumeSafeProgressBar(L.pytorch.callbacks.RichProgressBar):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Lightning can resume inside an epoch without dispatching its start hook.
        if self.is_enabled and self.train_progress_bar_id is None:
            self.on_train_epoch_start(trainer, pl_module)
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


@torch.no_grad()
def evaluate(config):
    exp, data = config.experiment, config.data
    if not exp.checkpoint:
        raise ValueError("Set experiment.checkpoint for evaluation.")
    device = "cuda" if torch.cuda.is_available() and config.trainer.accelerator != "cpu" else "cpu"
    model = load_weights(EFlowGraph(config), hydra.utils.to_absolute_path(exp.checkpoint),
                         exp.use_ema).to(device).eval()
    growth = None
    if exp.growth_checkpoint:
        if exp.arm == "original":
            raise ValueError("Use an aligned arm for a checkpoint crossover.")
        growth = load_weights(EFlowGraph(config),
                              hydra.utils.to_absolute_path(exp.growth_checkpoint),
                              exp.use_ema).to(device).eval()
    _, val_dataset, test_dataset = base.load_graph_datasets(
        data.data_root, remove_h=data.remove_h, aromatic=data.aromatic,
        train_file=data.get("train_file"), val_file=data.get("val_file"),
        test_file=data.get("test_file"), dataset_name=data.name)
    dataset = val_dataset if exp.reference_split == "val" else test_dataset
    train_smiles = base.load_train_smiles(data.data_root, data.remove_h,
                                          smiles_path=data.get("smiles_path"))
    ref_smiles = (load_split_smiles(data.data_root, exp.reference_split, data.remove_h) if exp.fcd else None)
    sizes = [int(item.num_nodes) for item in dataset]
    eligible = [size for size in sizes if 0 < size <= model.max_n_nodes]
    if not eligible:
        raise ValueError("The held-out split contains no graph within the configured capacity.")
    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(len(eligible), generator=generator).tolist()
    held_out = [eligible[indices[i % len(indices)]] for i in range(exp.samples)]

    results = {"steps": int(exp.steps), "checkpoint": exp.checkpoint,
               "growth_checkpoint": exp.growth_checkpoint or None,
               "reference_split": exp.reference_split,
               "excluded_exact_reference": len(sizes) - len(eligible)}
    for mode in ("free_growth", "exact_size"):
        if mode == "exact_size" and (exp.arm == "original" or not exp.eval_exact_size):
            continue
        torch.manual_seed(config.seed)
        molecules, generated, calls = [], [], []
        for offset in range(0, exp.samples, exp.batch_size):
            count = min(exp.batch_size, exp.samples - offset)
            target = held_out[offset:offset + count] if mode == "exact_size" else None
            batch = model.generate_samples(count, exp.steps, target_sizes=target,
                                           growth_model=growth)
            molecules.extend(batch)
            sizes_batch = model.last_sizes
            if sizes_batch is None:
                sizes_batch = [len(nodes) for nodes, _ in batch] + [0] * (count - len(batch))
            generated.extend(sizes_batch)
            calls.append((model.last_backbone_calls, count))
        scores = model.evaluate_molecules(molecules, train_smiles, ref_smiles, exp.fcd)
        scores.pop("valid_smiles")
        scores.pop("relaxed_valid_smiles")
        valid_connected = 0
        for nodes, edges in molecules:
            mol = model._build_molecule(nodes, edges)
            if model._mol2smiles(mol) is not None and len(Chem.GetMolFrags(mol)) == 1:
                valid_connected += 1
        scores.update(
            n_total=exp.samples, validity=scores["n_valid"] / exp.samples,
            valid_unique_fraction=scores["n_unique"] / exp.samples,
            relaxed_validity=scores["n_relaxed_valid"] / exp.samples,
            strict_connected_validity=valid_connected / exp.samples,
            size=size_metrics(generated, held_out if mode == "exact_size" else sizes,
                              model.max_n_nodes),
            backbone_calls=sum(call * n for call, n in calls) / exp.samples,
        )
        if mode == "exact_size":
            scores["exact_size_fraction"] = sum(a == b for a, b in zip(generated, held_out)) / exp.samples
        results[mode] = scores
    save_results(config, results)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config):
    validate_experiment(config)
    if config.algo.name != "eflow":
        raise ValueError("Use the EFlow graph teacher.")
    L.seed_everything(config.seed)
    if config.mode == "sample_eval":
        evaluate(config)
        return
    if config.mode != "train":
        raise ValueError("Select mode=train or mode=sample_eval.")

    def build(cfg):
        model = EFlowGraph(cfg)
        if cfg.experiment.init_checkpoint:
            if cfg.checkpointing.resume_from_ckpt:
                raise ValueError("Select a warm start or a full resume.")
            load_weights(model, hydra.utils.to_absolute_path(cfg.experiment.init_checkpoint),
                         cfg.experiment.use_ema)
        return model

    base.train_model(config, base.flm_utils.get_logger(__name__), build, ResumeSafeProgressBar())


if __name__ == "__main__":
    main()

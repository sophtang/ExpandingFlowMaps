"""Shared data loading and Lightning training for EFlow and EFM on QM9."""

import math
import os
import time
import uuid

import hydra
import lightning as L
import numpy as np
import omegaconf
import rich.syntax
import rich.tree
import torch

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

from flm import utils as flm_utils

from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader as PyGDataLoader


# Data loading (QM9 via DeFoG)

def load_graph_datasets(data_root: str, remove_h: bool = True,
                        aromatic: bool = True,
                        train_file: str | None = None,
                        val_file: str | None = None,
                        test_file: str | None = None,
                        dataset_name: str | None = None):
    """Load the preprocessed train, validation and test graphs."""
    if dataset_name not in (None, "qm9"):
        raise ValueError("This graph release expects QM9 data.")
    suffix = "no_h" if remove_h else "h"
    splits = {
        "train": train_file or f"proc_tr_{suffix}.pt",
        "val":   val_file   or f"proc_val_{suffix}.pt",
        "test":  test_file  or f"proc_test_{suffix}.pt",
    }
    datasets = []
    for stage, fname in splits.items():
        path = os.path.join(data_root, "processed", fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Processed graph file not found: {path}")
        data, slices = torch.load(path, weights_only=False)
        ds = InMemoryDataset.__new__(InMemoryDataset)
        # Minimal init so PyG DataLoader works
        ds._indices = None
        ds._data_list = None
        ds.transform = None
        ds.data, ds.slices = data, slices
        datasets.append(ds)
    return datasets[0], datasets[1], datasets[2]


# Back-compat alias.
load_qm9_datasets = load_graph_datasets


def load_train_smiles(data_root: str, remove_h: bool = True,
                      smiles_path: str | None = None) -> list[str]:
    """Load pre-computed training SMILES for FCD / novelty.

    Looks at ``smiles_path`` if provided (full path), else falls back to
    ``${data_root}/train_smiles_{no_h,h}.npy``.
    """
    if smiles_path:
        path = smiles_path
    else:
        fname = "train_smiles_no_h.npy" if remove_h else "train_smiles_h.npy"
        path = os.path.join(data_root, fname)
    if os.path.exists(path):
        return np.load(path, allow_pickle=True).tolist()
    return []


# Evaluation callback

_TEACHER_EVAL_STEPS = [128, 256, 500]
_STUDENT_EVAL_STEPS = [1, 2, 4, 8, 16, 32, 64, 128]


class GraphMolEvalCallback(L.Callback):
    """Periodically generate molecules and evaluate validity / uniqueness /
    novelty / FCD at multiple sampling-step counts."""

    def __init__(
        self,
        train_smiles: list[str],
        every_n_steps: int = 5000,
        num_samples: int = 10000,
        gen_batch_size: int = 512,
        eval_steps: list[int] | None = None,
        is_student: bool = False,
        ckpt_dirpath: str | None = None,
    ):
        super().__init__()
        self.train_smiles = train_smiles
        self.every_n_steps = every_n_steps
        self.num_samples = num_samples
        self.gen_batch_size = gen_batch_size
        # best-validity checkpoint (single rolling file). kept here rather
        # than as a monitored ModelCheckpoint: validity is only logged on the
        # eval cadence, so a monitor= callback raises once the val loop has
        # run at a step where the key is absent.
        self.ckpt_dirpath = ckpt_dirpath
        self.best_validity = -1.0
        if eval_steps is not None:
            self.eval_steps = list(eval_steps)
        else:
            self.eval_steps = (
                _STUDENT_EVAL_STEPS if is_student else _TEACHER_EVAL_STEPS)

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.every_n_steps != 0:
            return

        pl_module._eval_mode()
        print(f"\n{'='*60}")
        print(f"[Step {step}] Graph molecule evaluation")
        print(f"  Generating {self.num_samples} molecules per step count")
        print(f"  Step counts: {self.eval_steps}")
        print(f"{'='*60}")

        ref_validity = None
        for n_steps in self.eval_steps:
            all_molecules = []
            remaining = self.num_samples
            while remaining > 0:
                bs = min(remaining, self.gen_batch_size)
                mols = pl_module.sample_batch(
                    batch_size=bs, sampling_steps=n_steps)
                all_molecules.extend(mols)
                remaining -= bs

            all_molecules = all_molecules[:self.num_samples]
            metrics = pl_module.evaluate_molecules(
                all_molecules,
                train_smiles=(self.train_smiles
                              if self.train_smiles else None),
                compute_fcd=False,
            )

            if n_steps == max(self.eval_steps):
                ref_validity = float(metrics["validity"])

            prefix = f"mol/{n_steps}step"
            for k in ("validity", "relaxed_validity", "uniqueness",
                      "novelty", "fcd"):
                val = metrics.get(k, float("nan"))
                if isinstance(val, (int, float)):
                    pl_module.log(f"{prefix}/{k}", float(val),
                                  prog_bar=(k in ("relaxed_validity",
                                                   "uniqueness", "fcd")
                                            and n_steps == self.eval_steps[0]),
                                  logger=True)

            parts = [
                f"  {n_steps:4d} steps: "
                f"validity={metrics['validity']:.4f} "
                f"({metrics['n_valid']}/{metrics['n_total']}), "
                f"rlx={metrics['relaxed_validity']:.4f} "
                f"({metrics['n_relaxed_valid']}/{metrics['n_total']}), "
                f"unique={metrics['uniqueness']:.4f}",
            ]
            if "novelty" in metrics:
                parts.append(f"novelty={metrics['novelty']:.4f}")
            if "fcd" in metrics:
                parts.append(f"FCD={metrics['fcd']:.4f}")
            print(", ".join(parts))

            # Print raw generated SMILES (before validity check)
            raw_smiles = (metrics.get("relaxed_valid_smiles", [])
                          + metrics.get("valid_smiles", []))
            raw_examples = raw_smiles[:10]
            if raw_examples:
                print(f"    Raw generated ({len(raw_examples)}):")
                for j, smi in enumerate(raw_examples):
                    from rdkit import Chem
                    mol = Chem.MolFromSmiles(smi)
                    tag = "VALID" if mol is not None else "INVALID"
                    print(f"      [{j}] ({tag}) {smi}")

            # Print example valid SMILES
            examples = metrics.get("valid_smiles", [])
            if examples:
                print(f"    Valid examples: {examples[:5]}")

        pl_module._train_mode()

        # save after _train_mode(): _eval_mode() copies EMA weights into the
        # live params, so saving before the restore would write EMA weights
        # into the raw slots and disagree with every other checkpoint.
        if (self.ckpt_dirpath is not None and ref_validity is not None
                and ref_validity > self.best_validity):
            self.best_validity = ref_validity
            path = os.path.join(self.ckpt_dirpath, "best-validity.ckpt")
            trainer.save_checkpoint(path)
            print(f"  ↑ best validity {ref_validity:.4f} "
                  f"@{max(self.eval_steps)} steps → {path}")
        print()


# Helpers

@L.pytorch.utilities.rank_zero_only
def _print_config(config, resolve=True):
    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)
    for field in config.keys():
        branch = tree.add(field, style=style, guide_style=style)
        section = config.get(field)
        if isinstance(section, omegaconf.DictConfig):
            try:
                content = omegaconf.OmegaConf.to_yaml(section, resolve=resolve)
            except Exception:
                content = omegaconf.OmegaConf.to_yaml(section, resolve=False)
        else:
            content = str(section)
        branch.add(rich.syntax.Syntax(content, "yaml"))
    rich.print(tree)


# Training

def train_model(config, logger, build_model, progress_bar):
    logger.info("Starting %s graph training.", config.algo.name)

    # Resolve save_dir
    if "checkpointing" in config:
        try:
            _ = config.checkpointing.save_dir
        except Exception:
            omegaconf.OmegaConf.update(
                config, "checkpointing.save_dir", os.getcwd(), force_add=True)

    dc = config.data
    print(f"Loading graph dataset: {getattr(dc, 'name', '?')} ...")
    train_ds, val_ds, test_ds = load_graph_datasets(
        dc.data_root, remove_h=dc.remove_h, aromatic=dc.aromatic,
        train_file=getattr(dc, "train_file", None),
        val_file=getattr(dc, "val_file", None),
        test_file=getattr(dc, "test_file", None),
        dataset_name=getattr(dc, "name", None))
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Keep workers alive across epochs to avoid forking after CUDA initialization.
    _persist = config.loader.num_workers > 0
    train_loader = PyGDataLoader(
        train_ds, batch_size=config.loader.batch_size, shuffle=True,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        persistent_workers=_persist)
    val_loader = PyGDataLoader(
        val_ds, batch_size=config.loader.batch_size, shuffle=False,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        persistent_workers=_persist)

    train_smiles = load_train_smiles(
        dc.data_root, dc.remove_h,
        smiles_path=getattr(dc, "smiles_path", None))
    if train_smiles:
        print(f"  Loaded {len(train_smiles)} training SMILES for FCD/novelty")
    else:
        print("  No pre-computed training SMILES found")

    model = build_model(config)
    model.train_smiles = train_smiles

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {n_params:.1f}M parameters")

    wandb_logger = None
    if config.get("wandb", None) is not None:
        wid = config.wandb.get("id")
        if not wid or len(str(wid)) > 16:
            wid = str(uuid.uuid4().hex[:8])
        config.wandb.id = wid
        if config.wandb.get("name"):
            config.wandb.name = f"{config.wandb.name}_{wid}"
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            **config.wandb,
        )

    is_student = (config.algo.name == "efm")
    ckpt_dirpath = os.path.join(config.checkpointing.save_dir, "checkpoints")
    if hasattr(config.checkpointing, 'dirpath'):
        ckpt_dirpath = config.checkpointing.dirpath
    callbacks = [
        L.pytorch.callbacks.ModelCheckpoint(
            dirpath=ckpt_dirpath,
            filename="step{step:06d}-vloss{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
            auto_insert_metric_name=False,
            every_n_train_steps=config.eval.eval_every_n_steps,
        ),
        GraphMolEvalCallback(
            train_smiles=train_smiles,
            every_n_steps=config.eval.eval_every_n_steps,
            num_samples=config.eval.num_gen_samples,
            gen_batch_size=config.eval.gen_batch_size,
            eval_steps=list(config.sampling.eval_steps),
            is_student=is_student,
            ckpt_dirpath=ckpt_dirpath,
        ),
        L.pytorch.callbacks.LearningRateMonitor(logging_interval="step"),
        progress_bar,
    ]

    ckpt_path = None
    if (config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path
            and flm_utils.fsspec_exists(
                config.checkpointing.resume_ckpt_path)):
        ckpt_path = config.checkpointing.resume_ckpt_path

    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger,
    )

    print(f"\n{'='*60}")
    print(f"  {config.algo.name} on QM9")
    print(f"  Model:       {n_params:.1f}M params")
    print(f"  Atom types:  {config.algo.num_atom_types}")
    print(f"  Edge types:  {config.algo.num_edge_types}")
    print(f"  Max nodes:   {config.algo.max_n_nodes}")
    print(f"  Batch size:  {config.loader.batch_size}")
    print(f"  LR:          {config.optim.lr}")
    print(f"  Eval every:  {config.eval.eval_every_n_steps}")
    print(f"  Eval steps:  {list(config.sampling.eval_steps)}")
    print(f"{'='*60}\n")

    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
    print("Training complete.")

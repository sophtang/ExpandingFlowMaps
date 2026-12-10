"""Convert the released CFM QM9 split to the EFlow graph loader format."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch.nn.functional import one_hot
from torch_geometric.data import Data, InMemoryDataset

ELEMENTS = (6, 7, 8, 9)
BOND_LABELS = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
FILENAMES = {"train": "proc_tr_no_h.pt", "val": "proc_val_no_h.pt", "test": "proc_test_no_h.pt"}


def convert(original, index):
    if original is None:
        return None
    atoms = [atom.GetAtomicNum() for atom in original.GetAtoms() if atom.GetAtomicNum() != 1]
    if not 1 < len(atoms) <= 9:
        return None

    # The released loader strips hydrogen node rows and reads the original
    # edge labels from the resulting top-left block.
    mol = Chem.RWMol()
    for atom in atoms:
        mol.AddAtom(Chem.Atom(atom))
    edges, labels = [], []
    for bond in original.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if max(begin, end) < len(atoms):
            mol.AddBond(begin, end, bond.GetBondType())
            edges.extend(((begin, end), (end, begin)))
            labels.extend((BOND_LABELS[bond.GetBondType()],) * 2)
    if Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None

    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    smiles = Chem.MolToSmiles(max(fragments, key=lambda fragment: fragment.GetNumAtoms()))
    nodes = torch.tensor([ELEMENTS.index(atom) for atom in atoms])
    graph = Data(
        x=one_hot(nodes, len(ELEMENTS)).float(),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_attr=one_hot(torch.tensor(labels, dtype=torch.long), 4).float(),
        y=torch.empty(1, 0),
        idx=index,
    )
    return graph, smiles


def prepare(raw, output, seed):
    RDLogger.DisableLog("rdApp.error")
    torch.set_num_threads(2)
    exclusions = (raw / "uncharacterized.txt").read_text().split("\n")[9:-2]
    skipped = {int(line.split()[0]) - 1 for line in exclusions}
    with (raw / "gdb9.sdf.csv").open() as source:
        eligible = [index for index, _ in enumerate(csv.DictReader(source)) if index not in skipped]
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed)).tolist()
    ids = [eligible[rank] for rank in order]
    supplier = Chem.SDMolSupplier(str(raw / "gdb9.sdf"), removeHs=False, sanitize=False)
    processed = output / "processed"
    processed.mkdir(parents=True)
    manifest = {}
    for split, examples in (("train", ids[:100000]), ("val", ids[100000:120000]), ("test", ids[120000:])):
        print(f"Converting {len(examples)} QM9 graphs from the released {split} partition", flush=True)
        entries = []
        for index in examples:
            result = convert(supplier[index], index)
            if result is not None:
                entries.append(result)
        graphs, smiles = zip(*entries)
        torch.save(InMemoryDataset.collate(graphs), processed / FILENAMES[split])
        np.save(output / f"{split}_smiles_no_h.npy", np.asarray(smiles))
        sizes = np.bincount([graph.num_nodes for graph in graphs], minlength=10)
        manifest[split] = {"count": len(graphs), "sizes": sizes.tolist()}
        del entries, graphs, smiles
    (output / "manifest.json").write_text(json.dumps({"seed": seed, **manifest}, indent=2) + "\n")
    print({split: row["count"] for split, row in manifest.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.raw, args.out, args.seed)

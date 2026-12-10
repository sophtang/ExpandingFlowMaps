"""Replay the camera-ready QM9 graph rows on the CFM validation split."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys


def replay(args):
    args.out.mkdir(parents=True, exist_ok=True)
    common = ["--device", args.device, "--samples", str(args.samples), "--batch", str(args.batch)]
    table = {}

    for calls in args.steps:
        seeds = (2091, 2113) if calls <= 10 else (2091,)
        runs = []
        for seed in seeds:
            output = args.out / f"qm9-{calls}nfe-seed{seed}.json"
            if calls <= 2:
                module = "graphs.efm_eval"
                checkpoint = args.efm_16000 if calls == 1 else args.efm_14000
                options = ["--cfm-data-root", str(args.data_root), "--samplers", "train_prior",
                           "--exact-calls"]
                options += ["--prior-source-time", ".1"] if calls == 1 else ["--staged-growth"]
                key = str(calls)
            else:
                module = "graphs.endpoint_ablation"
                options = ["--data-root", str(args.data_root), "--reference-split", "val",
                           "--cfm-fcd", "--fcd-device", "cpu", "--readouts", "argmax", "--exact-calls"]
                if calls <= 10:
                    checkpoint = args.prefix_student
                    options += ["--student", "--student-size-source", "train",
                                "--denoiser-checkpoint", str(args.eflow), "--tail-start-call", "2",
                                "--only-terminal", "--terminal-fractions", ".55",
                                "--terminal-atom-fractions", ".6", "--student-first-growth-fraction", ".98",
                                "--student-midpoint", ".6", "--student-first-source-time", ".1"]
                    key = f"{calls}_terminal_0.55_atom_fraction_0.6"
                else:
                    checkpoint = args.eflow
                    options += ["--teacher-size-source", "train_posterior", "--append-growth",
                                "--append-native-arrivals", "--native-arrival-solver", "adams-bashforth"]
                    key = str(calls)

            subprocess.run([sys.executable, "-m", module, *common, *options,
                            "--checkpoint", str(checkpoint), "--steps", str(calls),
                            "--seed", str(seed), "--out", str(output)], check=True)
            report = json.loads(output.read_text())
            if calls <= 2:
                scores = report["samplers"]["train_prior"]["metrics"][key]
                if scores["backbone_nfe_range"] != [calls, calls]:
                    raise ValueError(f"Unexpected measured NFE in {output}.")
            else:
                budget = report["budgets"][key]
                if budget["backbone_calls"] != calls:
                    raise ValueError(f"Unexpected measured NFE in {output}.")
                scores = budget["readouts"]["argmax"]
            runs.append({"seed": seed, **{name: scores[name] for name in
                                         ("validity", "uniqueness", "cfm_fcd")}})
        table[calls] = {"seeds": runs, "mean": {
            name: mean(run[name] for run in runs) if all(run[name] is not None for run in runs) else None
            for name in ("validity", "uniqueness", "cfm_fcd")
        }}
    summary = args.out / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(table, indent=2) + "\n")
    temporary.replace(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--efm-16000", type=Path)
    parser.add_argument("--efm-14000", type=Path)
    parser.add_argument("--prefix-student", type=Path)
    parser.add_argument("--eflow", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, choices=(1, 2, 4, 10, 50, 100),
                        default=[1, 2, 4, 10, 50, 100])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("outputs/qm9-camera-ready"))
    args = parser.parse_args()
    if min(args.samples, args.batch) < 1:
        parser.error("Use positive sample and batch sizes.")
    if not args.data_root.is_dir():
        parser.error("The QM9 data root must be a directory.")
    for flag, needed in (
        ("efm_16000", {1}), ("efm_14000", {2}), ("prefix_student", {4, 10}),
        ("eflow", {4, 10, 50, 100}),
    ):
        if needed.intersection(args.steps):
            path = getattr(args, flag)
            if path is None or not path.is_file():
                parser.error(f"--{flag.replace('_', '-')} must point to the checkpoint for the selected budgets.")
    replay(args)


if __name__ == "__main__":
    main()

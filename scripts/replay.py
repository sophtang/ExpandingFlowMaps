"""Replay both seeds for the language results tables."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

CALLS = (64, 128, 256, 512, 1024)
INTERVALS = (1, 2, 4)
SEEDS = (2, 3)
EXTENSION_UPDATES = 500
LENGTH_PROPENSITY = {
    "lm1b": (3.4010001104897762, 10.892916376989955),
    "owt": (3.369223390588185, 2.0815868490389895),
}
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("lm1b", "owt"))
    parser.add_argument("--method", nargs="+", choices=("eflow", "efm", "flm", "fmlm"),
                        default=("eflow", "efm"))
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--blocks", type=int, help="Number of packed sequences to score per seed and budget.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strip-cls", action="store_true",
                        help="Strip native CLS markers to reproduce the archived scoring protocol.")
    parser.add_argument("--training-checkpoint-dir", type=Path,
                        help="Directory containing the archived EFM initialization.")
    parser.add_argument("--milestones", action="store_true", help="Also evaluate the EFM initialization at zero additional updates.")
    parser.add_argument("--length-propensity", action="store_true",
                        help="Also evaluate the released EFM with the fitted shared length propensity.")
    args = parser.parse_args()
    if args.blocks is not None and args.blocks <= 0:
        parser.error("--blocks must be positive.")
    if args.length_propensity and "efm" not in args.method:
        parser.error("--length-propensity requires the efm method.")
    run_name = "replay" if args.blocks is None else f"replay-{args.blocks}"
    if args.strip_cls:
        run_name += "-stripped-cls"
    output = (args.output or ROOT / "outputs" / run_name).resolve() / args.corpus
    block_flags = [] if args.blocks is None else ["--blocks", str(args.blocks)]
    cls_flags = ["--strip-cls"] if args.strip_cls else []
    checkpoints = args.checkpoint_dir.resolve()
    training_checkpoints = (args.training_checkpoint_dir or checkpoints).resolve()
    initialization = training_checkpoints / f"{args.corpus}_efm_start.ckpt"
    if args.milestones and "efm" in args.method and not initialization.is_file():
        parser.error(f"Missing {initialization}. Supply its directory with --training-checkpoint-dir.")
    env = os.environ.copy()
    env.setdefault("EFLOW_EVAL_MEMORY_FRACTION", ".28")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "4")

    def run(module, kind, name, checkpoint, seed, steps, flags=()):
        if not checkpoint.is_file():
            parser.error(f"Missing {checkpoint}")
        subprocess.run([sys.executable, "-u", "-m", module, kind, str(checkpoint),
                        str(output / f"{name}-seed{seed}.json"), "--seed", str(seed),
                        "--steps", *map(str, steps), *block_flags, *cls_flags, *flags], check=True, cwd=ROOT, env=env)

    for method in args.method:
        checkpoint = checkpoints / f"{args.corpus}_{method}.ckpt"
        for seed in SEEDS:
            if method == "eflow":
                for budget in CALLS:
                    growth = (budget + 1) // 3
                    intervals = budget - growth
                    run("scripts.evaluate", "teacher", f"eflow-{budget}", checkpoint, seed, [intervals],
                        ["--conditional-hazard", "--growth-grid-fraction", str(growth / intervals),
                         "--measure-growth", "--resume"])
            elif method == "efm":
                flags = ["--match-training-width", "--measure-growth", "--resume"]
                run("scripts.evaluate", "student", f"efm-{EXTENSION_UPDATES}", checkpoint, seed, INTERVALS, flags)
                if args.length_propensity:
                    propensity_flags = ["--shared-insertion-propensity", *map(str, LENGTH_PROPENSITY[args.corpus])]
                    run("scripts.evaluate", "student", f"efm-{EXTENSION_UPDATES}-propensity",
                        checkpoint, seed, INTERVALS, flags + propensity_flags)
                if args.milestones:
                    run("scripts.evaluate", "student", "efm-0", initialization, seed, INTERVALS, flags)
            else:
                steps = CALLS if method == "flm" else INTERVALS
                run("scripts.evaluate_baseline", method, method, checkpoint, seed, steps)


if __name__ == "__main__":
    main()

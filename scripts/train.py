"""Launch the archived EFlow and EFM training recipes."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("lm1b", "owt"))
    parser.add_argument("stage", choices=("base", "eflow", "efm"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--training-checkpoint-dir", type=Path,
                        help="Directory with archived initialization and full-state resume checkpoints.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-start-checkpoint", type=Path, help="Resume point for the base stage.")
    parser.add_argument("--base-checkpoint", type=Path, help="Base weights to calibrate.")
    parser.add_argument("--student-checkpoint", type=Path, help="EFM optimizer and EMA resume checkpoint.")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Additional Hydra overrides, applied after the recipe.")
    args = parser.parse_intermixed_args()
    root = args.checkpoint_dir.resolve()
    training_root = (args.training_checkpoint_dir or root).resolve()
    corpus, stage = args.corpus, args.stage
    output = (args.output or ROOT / "outputs" / "extended" / corpus / stage).resolve()
    base_start = training_root / ("lm1b_eflow_start.ckpt" if corpus == "lm1b" else "owt_eflow_retry.ckpt")
    files = {
        "base": {"resume": args.base_start_checkpoint or base_start},
        "eflow": {"base": args.base_checkpoint or training_root / f"{corpus}_eflow_base.ckpt"},
        "efm": {
            "teacher": args.teacher_checkpoint or root / f"{corpus}_eflow.ckpt",
            "resume": args.student_checkpoint or training_root / f"{corpus}_efm_start.ckpt",
            "finetune": training_root / f"{corpus}_efm_finetune.ckpt",
        },
    }[stage]
    paths = {key: path.resolve() for key, path in files.items()}
    paths.update(data=args.data_dir.resolve(), output=output)
    recipe = ROOT / "configs" / "recipes" / corpus / f"{stage}.txt"
    overrides = []
    for line in recipe.read_text().splitlines():
        key, value = line.split("=", 1)
        if "{" in value:
            value = json.dumps(value.format_map(paths))
        overrides.append(f"{key}={value}")
    module = "efm.train" if stage == "efm" else "eflow.train_native"
    command = [sys.executable, "-u", "-m", module, *overrides, *args.overrides]
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    env.setdefault("EFLOW_TRAIN_MEMORY_FRACTION", "0.60")
    env.setdefault("POST_INSERT_STUDENT_GPU_FRACTION", "0.52")
    if stage == "base" and corpus == "owt":
        env.setdefault("EFLOW_OFFLOAD_ACTIVATIONS", "1")
    if args.dry_run:
        print(shlex.join(command))
        return
    for path in files.values():
        if not path.is_file():
            parser.error(f"Missing initialization checkpoint {path}")
    output.mkdir(parents=True, exist_ok=True)
    record = output / "command.json"
    if record.exists() and json.loads(record.read_text()) != command:
        parser.error(f"{output} already contains a different command. Choose a fresh --output.")
    record.write_text(json.dumps(command, indent=2) + "\n")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

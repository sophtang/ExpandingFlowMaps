"""Summarize paired EFM replays with shared length propensity off and on."""

import argparse
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean

from .replay import EXTENSION_UPDATES, INTERVALS, LENGTH_PROPENSITY, ROOT, SEEDS


def length_cdf(histogram):
    count = sum(histogram)
    return [total / count for total in accumulate(histogram)]


def metrics(row, reference_cdf):
    growth = row["growth"]
    generated_cdf = length_cdf(growth["length_histogram"])
    distance = sum(abs(x - y) for x, y in zip(generated_cdf, reference_cdf, strict=True))
    score = row["release_score"]
    return score["ppl"], score["entropy"], growth["final_length_mean"], growth["final_length_std"], distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Replay output directory containing lm1b/ and owt/.")
    args = parser.parse_args()
    references = json.loads((ROOT / "configs/heldout_length_histograms.json").read_text())
    table = [
        "| Dataset | Steps | Gen-PPL off → on | Entropy off → on | Native length mean ± SD off → on | Length W1 off → on |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for corpus, label in (("lm1b", "LM1B"), ("owt", "OpenWebText")):
        reference_cdf = length_cdf(references[corpus]["length_histogram"])
        directory = args.directory / corpus
        prefix = f"efm-{EXTENSION_UPDATES}"
        off, on = [], []
        for seed in SEEDS:
            try:
                before = json.loads((directory / f"{prefix}-seed{seed}.json").read_text())
                after = json.loads((directory / f"{prefix}-propensity-seed{seed}.json").read_text())
            except FileNotFoundError as error:
                parser.error(f"Missing replay report {error.filename}.")
            for key in ("seed", "stage", "gamma", "protocol", "growth_sampler", "matched_training_width"):
                if before[key] != after[key]:
                    parser.error(f"{label} seed {seed}: replay settings differ for {key}.")
            if (before.get("shared_insertion_propensity") is not None
                    or after.get("shared_insertion_propensity") != list(LENGTH_PROPENSITY[corpus])
                    or after.get("shared_insertion_time_power") != 1.0):
                parser.error(f"{label} seed {seed}: unexpected shared length propensity settings.")
            if any(str(steps) not in report["settings"] for report in (before, after) for steps in INTERVALS):
                parser.error(f"{label} seed {seed}: replay reports must include all three step budgets.")
            off.append(before["settings"])
            on.append(after["settings"])

        for steps in INTERVALS:
            a, b = [
                tuple(map(mean, zip(*(metrics(report[str(steps)], reference_cdf) for report in condition))))
                for condition in (off, on)
            ]
            table.append(
                f"| {label} | {steps} | {a[0]:.2f} → {b[0]:.2f} | {a[1]:.3f} → {b[1]:.3f} | "
                f"{a[2]:.1f} ± {a[3]:.1f} → {b[2]:.1f} ± {b[3]:.1f} | {a[4]:.2f} → {b[4]:.2f} |"
            )
    print("\n".join(table))


if __name__ == "__main__":
    main()

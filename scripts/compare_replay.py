"""Compare scores and diagnostics in replay JSONs with the release references."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def actual_metrics(setting):
    row = setting.get("same_packing", setting).copy()
    if "growth" in row:
        growth = row["growth"]
        row["native_length_mean"] = growth["final_length_mean"]
        row["at_length_cap"] = growth["length_histogram"][-1] / growth["source_samples"]
        row["multi_interval_fraction"] = growth["multi_interval_fraction"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Replay output directory containing lm1b/ and owt/.")
    parser.add_argument("--rtol", type=float, default=0.0, help="Optional relative numeric tolerance.")
    parser.add_argument("--allow-partial", action="store_true", help="Check only files and budgets present.")
    parser.add_argument("--strip-cls", action="store_true", help="Check the archived LM1B protocol that strips native CLS.")
    parser.add_argument("--milestones", action="store_true", help="Also require the zero-update EFM replays.")
    args = parser.parse_args()
    reference = json.loads((ROOT / "configs/reference_metrics.json").read_text())
    if args.strip_cls:
        reference["lm1b"] = json.loads((ROOT / "configs/reference_metrics_stripped_cls.json").read_text())
    checked = 0
    errors = []
    for corpus, items in reference.items():
        for run, budgets in items.items():
            if run.startswith("efm-0-") and not args.milestones:
                continue
            path = args.directory / corpus / f"{run}.json"
            if not path.is_file():
                if not args.allow_partial:
                    errors.append(f"Missing {path}")
                continue
            report = json.loads(path.read_text())
            strip_cls = report.get("protocol", {}).get("strip_cls", report.get("strip_cls", True))
            if strip_cls != (args.strip_cls or corpus == "owt"):
                errors.append(f"{path}: CLS handling differs from the reference.")
                continue
            actual = report["settings"]
            for budget, expected in budgets.items():
                if budget not in actual:
                    if not args.allow_partial:
                        errors.append(f"{path}: missing budget {budget}")
                    continue
                row = actual_metrics(actual[budget])
                for key, value in expected.items():
                    fields = value.items() if isinstance(value, dict) else ((key, value),)
                    observed = row.get(key, {})
                    if not isinstance(value, dict):
                        observed = {key: observed}
                    for metric, target in fields:
                        result = observed.get(metric)
                        tolerance = args.rtol if isinstance(target, float) else 0.0
                        if not isinstance(result, (int, float)) or not math.isclose(
                            result, target, rel_tol=tolerance
                        ):
                            errors.append(f"{path} budget {budget} {metric}: {result} vs {target}")
                checked += 1
    if not checked and not errors:
        errors.append("No replay rows found.")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Matched {checked} reference score rows and their diagnostics.")


if __name__ == "__main__":
    main()

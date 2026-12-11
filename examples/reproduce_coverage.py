"""Reproduce the coverage comparison from saved data."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmarks.collect_coverage import compare
from benchmarks.compare_cpu_features import sha256
from examples.reproduce_results import compare as compare_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reference = json.loads((args.directory / "comparison.json").read_text())
    manifest = json.loads((args.directory / "collection.json").read_text())
    data = args.directory / "development.csv"
    if manifest["status"] != "complete" or sha256(data) != reference["data_sha256"]:
        raise ValueError("Incomplete collection or data hash mismatch")
    for name, model in reference["models"].items():
        if sha256(args.directory / f"{name}_model.json") != model["sha256"]:
            raise ValueError(f"Saved model hash mismatch: {name}")
    stamp = datetime.now(timezone.utc).strftime("reproduce_coverage_%Y%m%d_%H%M%S_%f")
    output = Path("artifacts") / stamp
    output.mkdir(parents=True, exist_ok=False)
    actual = compare(output, data)
    for name in ("training_decisions", "validation_decisions"):
        compare_metrics(actual[name], reference[name], name)
    for name, expected in reference["models"].items():
        compare_metrics(actual["models"][name]["settings"], expected["settings"], f"{name}.settings")
        for scope in ("original_settings", "all_settings"):
            compare_metrics(actual["models"][name][scope], expected[scope], f"{name}.{scope}")
    print("Saved coverage results: matched")
    print("Prediction timing: varies per run")
    print(f"Results: {output / 'comparison.json'}")


if __name__ == "__main__":
    main()

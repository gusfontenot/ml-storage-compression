"""Compare training seeds on one saved development dataset."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from benchmarks.compare_cpu_features import prediction_errors
from compression_ml.selector import (
    FEATURES, PILOT_FEATURES, choose, evaluate, load_data,
    predict, split_workloads, train,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 7, 99])
    parser.add_argument("--holdout-workload", default="mix_3072")
    parser.add_argument("--budget-us", type=float, default=2000)
    timestamp = datetime.now(timezone.utc).strftime("seeds_%Y%m%d_%H%M%S_%f")
    parser.add_argument("--output", type=Path, default=Path("artifacts") / timestamp)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Use distinct seeds between 0 and 4294967295")
    if not 0 < args.budget_us < float("inf"):
        parser.error("Budget must be positive and finite")
    start = time.perf_counter()
    groups = load_data(args.data)
    training, validation, workload = split_workloads(groups, args.holdout_workload)
    feature_sets = {"pilot": PILOT_FEATURES}
    if set(FEATURES) <= training[0]["none"].keys():
        feature_sets["full"] = FEATURES
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "data": str(args.data),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path("compression_ml/selector.py"))
        },
        "seeds": args.seeds,
        "reference_seed": args.seeds[0],
        "budget_us": args.budget_us,
        "validation_workload": workload,
        "training_workloads": sorted({g["none"]["workload_id"] for g in training}),
        "training_decisions": len(training),
        "validation_decisions": len(validation),
        "scope": "Training seeds only. Fixed data and split; offline replay, not new live writes.",
        "results": {},
    }
    for name, features in feature_sets.items():
        runs = []
        reference = None
        for seed in args.seeds:
            model = train(training, features, seed=seed)
            predictions = [predict(model, g["none"]) for g in validation]
            choices = [choose(p, args.budget_us) for p in predictions]
            if reference is None:
                reference = choices
            metrics = evaluate(validation, {name: model}, args.budget_us)[name]
            metrics.pop("mean_prediction_us")
            model_path = args.output / f"{name}_seed_{seed}.json"
            model_path.write_text(json.dumps(model, indent=2) + "\n")
            runs.append({
                "seed": seed,
                "settings": model["settings"],
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "choices_changed_from_reference": sum(a != b for a, b in zip(choices, reference)),
                "choices": choices,
                "prediction_error": prediction_errors(model, validation),
                "replay": metrics,
            })
            print(f"{name} | seed: {seed} | changed choices: {runs[-1]['choices_changed_from_reference']}"
                  f"/{len(validation)} | savings: {metrics['storage_savings_fraction']:.2%}"
                  f" | budget misses: {metrics['budget_miss_fraction']:.2%}")
        report["results"][name] = runs
    report["elapsed_seconds"] = time.perf_counter() - start
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Scope: {report['scope']}")
    print(f"Seconds: {report['elapsed_seconds']:.2f}")
    print(f"Results: {args.output / 'results.json'}")


if __name__ == "__main__":
    main()

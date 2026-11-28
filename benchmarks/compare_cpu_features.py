"""Compare matched pilot and runtime-CPU trees on the development workloads."""

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean, median
import subprocess

from benchmarks import collect_pilot as pilot
from compression_ml.selector import (
    CODECS, FEATURES, PILOT_FEATURES, RUNTIME_FEATURES, TARGETS,
    evaluate, load_data, predict, split_workloads, train,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks/collect_measurements.py"
BUDGET_US = 2000
ROUNDS = 4
FEATURE_SETS = {"pilot": PILOT_FEATURES, "full": FEATURES}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def collect_development(output):
    groups = defaultdict(list)
    inputs = {}
    rng = random.Random(42)
    for workload, random_bytes in pilot.EXPANDED_WORKLOADS:
        if workload == pilot.TEST_WORKLOAD:
            continue
        source = output / f"{workload}.bin"
        pilot.make_input(source, random_bytes, rng)
        inputs[workload] = sha256(source)
        for quota in pilot.QUOTAS:
            for repeat in range(ROUNDS):
                destination = output / f"{workload}_q{quota}_r{repeat}_all"
                options = ["--runtime-cpu", "--seed", str(42 + repeat)]
                if repeat % 2:
                    options.append("--cpu-contention")
                rows = pilot.collect_trial(
                    BENCHMARK, source, workload, quota, "all", destination, extra_options=options,
                )
                for raw in rows:
                    if float(raw["cpu_window_us"]) < pilot.PERIOD_US:
                        raise ValueError("Incomplete pre-decision CPU interval")
                    row = {name: raw[name] for name in (*pilot.FIELDS, *RUNTIME_FEATURES)}
                    row["decision_id"] = f"q{quota}_r{repeat}_c{raw['chunk_index']}"
                    groups[workload, row["decision_id"]].append(row)
    data = output / "development.csv"
    pilot.write_csv(
        data, groups, len(inputs) * len(pilot.QUOTAS) * ROUNDS * pilot.CHUNKS,
        feature_names=FEATURES,
    )
    return data, inputs


def prediction_errors(model, groups):
    predictions = [predict(model, group["none"]) for group in groups]
    result = {}
    for codec in CODECS:
        result[codec] = {}
        for target in TARGETS:
            errors = [
                abs(prediction[codec][target] - group[codec][target])
                for prediction, group in zip(predictions, groups)
            ]
            result[codec][target] = {"mae": mean(errors), "median_absolute_error": median(errors)}
    return result


def summarize_live(rows):
    latencies = sorted(float(row["decision_write_latency_us"]) for row in rows)
    original = sum(int(row["chunk_bytes"]) for row in rows)
    stored = sum(int(row["stored_bytes"]) for row in rows)
    misses = sum(latency > BUDGET_US for latency in latencies)
    counts = Counter(row["codec"] for row in rows)
    return {
        "writes": len(rows),
        "verified_writes": sum(row["verified"] == "True" for row in rows),
        "storage_savings_fraction": 1 - stored / original,
        "median_decision_write_latency_us": median(latencies),
        "p95_decision_write_latency_us": latencies[math.ceil(.95 * len(rows)) - 1],
        "budget_misses": misses,
        "budget_miss_fraction": misses / len(rows),
        "decision_throughput_mib_s": original * 1e6 / (sum(latencies) * 2**20),
        "mean_prediction_us": mean(float(row["prediction_us"]) for row in rows),
        "mean_feature_collection_us": mean(float(row["feature_collection_us"]) for row in rows),
        "codec_counts": {codec: counts[codec] for codec in CODECS},
    }


def live_validation(output, workload, model_paths):
    source = output / f"{workload}.bin"
    policies = (*CODECS, *FEATURE_SETS)
    report = {}
    for index, quota in enumerate(pilot.QUOTAS):
        results = {policy: {"normal": [], "contended": []} for policy in policies}
        for repeat in range(ROUNDS):
            offset = (index * ROUNDS + repeat) % len(policies)
            for policy in policies[offset:] + policies[:offset]:
                options = ["--cpu-contention"] if repeat % 2 else []
                condition = "contended" if options else "normal"
                if policy in model_paths:
                    options.extend(("--model", str(model_paths[policy]), "--budget-us", str(BUDGET_US)))
                rows = pilot.collect_trial(
                    BENCHMARK, source, workload, quota, "ml" if policy in model_paths else policy,
                    output / f"live_{policy}_q{quota}_r{repeat}", extra_options=options,
                )
                results[policy][condition].extend(rows)
        report[f"q{quota}"] = {
            policy: {
                **{condition: summarize_live(rows) for condition, rows in strata.items()},
                "all": summarize_live(strata["normal"] + strata["contended"]),
            }
            for policy, strata in results.items()
        }
    return report


def run(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (BENCHMARK, BENCHMARK.with_name("cpu_state.py"),
                         BENCHMARK.with_name("collect_pilot.py"), Path(__file__).resolve(),
                         ROOT / "compression_ml/selector.py")
        },
        "platform": platform.platform(),
        "scikit_learn": version("scikit-learn"),
        "budget_us": BUDGET_US,
        "period_us": pilot.PERIOD_US,
        "quotas_percent": list(pilot.QUOTAS),
        "chunk_bytes": pilot.CHUNK_BYTES,
        "rounds": ROUNDS,
        "contended_rounds_zero_based": [repeat for repeat in range(ROUNDS) if repeat % 2],
        "validation_workload": pilot.VALIDATION_WORKLOAD,
        "excluded_workload": pilot.TEST_WORKLOAD,
        "feature_sets": FEATURE_SETS,
    }
    write_json(output / "manifest.json", manifest)
    data, inputs = collect_development(output)
    groups = load_data(data, "full")
    training, validation, workload = split_workloads(groups, pilot.VALIDATION_WORKLOAD)
    data_hash = sha256(data)
    training_workloads = sorted({group["none"]["workload_id"] for group in training})
    report = {
        **manifest,
        "input_sha256": inputs,
        "data_sha256": data_hash,
        "training_workloads": training_workloads,
        "training_decisions": len(training),
        "validation_decisions": len(validation),
        "runtime_value_counts": {
            split: {feature: len({group["none"][feature] for group in rows})
                    for feature in RUNTIME_FEATURES}
            for split, rows in (("training", training), ("validation", validation))
        },
        "models": {},
        "replay_note": (
            "Codec trials share the snapshot before the first randomized trial in each group. "
            "CPU state can drift between trials. Replay labels cover compression through fsync."
        ),
    }
    models = {}
    model_paths = {}
    for name, features in FEATURE_SETS.items():
        model = train(training, features)
        model["training"] = {"training_workloads": training_workloads, "data_sha256": data_hash}
        models[name] = model
        path = output / f"{name}_model.json"
        write_json(path, model)
        model_paths[name] = path
        report["models"][name] = {
            "sha256": sha256(path), "settings": model["settings"],
            "validation_prediction_error": prediction_errors(model, validation),
        }
    report["validation_replay"] = evaluate(
        validation, {**dict.fromkeys(CODECS), **models}, BUDGET_US,
    )
    write_json(output / "validation.json", report)
    report["validation_live"] = live_validation(output, workload, model_paths)
    write_json(output / "results.json", report)
    print(output / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)

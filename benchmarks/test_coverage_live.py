"""Benchmark saved coverage models against fixed codecs on mix_3072."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import random
from statistics import mean
import time

from benchmarks import collect_pilot as pilot
from benchmarks.collect_coverage import save
from benchmarks.compare_cpu_features import sha256, summarize_live
from compression_ml.selector import CODECS, load_model

ROOT = Path(__file__).resolve().parents[1]
POLICIES = (*CODECS, "original_pilot", "original_full", "expanded_pilot", "expanded_full")


def prepare_inputs(output, settings):
    rng = random.Random(settings["seed"])
    workload = settings["validation_workload"]
    for name, random_bytes in settings["workloads"].items():
        source = output / f"{name}_{pilot.CHUNK_BYTES}.bin"
        pilot.make_input(source, random_bytes, rng)
        if sha256(source) != settings["input_sha256"][source.name]:
            raise ValueError(f"Input hash mismatch: {name}")
    source = output / f"{workload}_{pilot.CHUNK_BYTES}.bin"
    inputs = {}
    for size in settings["chunk_sizes"]:
        dest = output / f"{workload}_{size}.bin"
        if dest != source:
            dest.write_bytes(source.read_bytes()[:size * pilot.CHUNKS])
        if sha256(dest) != settings["input_sha256"][dest.name]:
            raise ValueError(f"Input hash mismatch: {dest.name}")
        inputs[size] = dest
    return inputs


def summary(rows):
    return {
        **summarize_live(rows),
        "mean_decision_write_latency_us": mean(float(row["decision_write_latency_us"]) for row in rows),
    }


def run(directory, output):
    started = time.perf_counter()
    directory, output = directory.resolve(), output.resolve()
    settings = json.loads((directory / "collection.json").read_text())
    comparison = json.loads((directory / "comparison.json").read_text())
    if settings["status"] != "complete" or comparison["budget_us"] != 2000:
        raise ValueError("Expected a complete coverage collection and a 2 ms budget")
    if sha256(directory / "development.csv") != comparison["data_sha256"]:
        raise ValueError("Training data hash mismatch")
    models = {}
    for name in POLICIES[len(CODECS):]:
        path = directory / f"{name}_model.json"
        if sha256(path) != comparison["models"][name]["sha256"]:
            raise ValueError(f"Model hash mismatch: {name}")
        model = load_model(path)
        if settings["validation_workload"] in model["training"]["training_workloads"]:
            raise ValueError("Validation workload was used for training")
        models[name] = path
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "incomplete", "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "training_directory": str(directory),
        "data_sha256": comparison["data_sha256"], "budget_us": 2000,
        "models": {name: sha256(path) for name, path in models.items()},
        "settings": {key: settings[key] for key in (
            "chunk_sizes", "quotas_percent", "periods_us", "rounds", "validation_workload")},
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            Path(__file__).resolve(), ROOT / "benchmarks/collect_measurements.py",
            ROOT / "benchmarks/collect_pilot.py", ROOT / "benchmarks/cpu_state.py",
            ROOT / "compression_ml/selector.py")},
        "completed_trials": 0,
        "order": "Configuration/round blocks shuffled with seed 42; policies shuffled within each block",
    }
    save(output / "manifest.json", manifest)
    inputs = prepare_inputs(output, settings)
    blocks = list(product(settings["chunk_sizes"], settings["quotas_percent"],
                          settings["periods_us"], range(settings["rounds"])))
    rng = random.Random(42)
    rng.shuffle(blocks)
    manifest["planned_trials"] = len(blocks) * len(POLICIES)
    all_rows = []
    by_setting = defaultdict(lambda: defaultdict(list))
    for size, quota, period, repeat in blocks:
        policies = list(POLICIES)
        rng.shuffle(policies)
        for policy in policies:
            name = f"{policy}_b{size}_q{quota}_p{period}_r{repeat}"
            options = ["--seed", str(42 + repeat)]
            if repeat % 2:
                options.append("--cpu-contention")
            if policy in models:
                options.extend(("--model", str(models[policy]), "--budget-us", "2000"))
            with (output / f"{name}.log").open("x") as log:
                rows = pilot.collect_trial(
                    ROOT / "benchmarks/collect_measurements.py", inputs[size],
                    settings["validation_workload"], quota, "ml" if policy in models else policy,
                    output / name, extra_options=options, chunk_bytes=size, period_us=period,
                    log_stream=log,
                )
            for row in rows:
                row.update(evaluation_policy=policy, evaluation_round=repeat,
                           condition="contended" if repeat % 2 else "normal")
            all_rows.extend(rows)
            by_setting[f"b{size}_q{quota}_p{period}"][policy].extend(rows)
            manifest["completed_trials"] += 1
            save(output / "manifest.json", manifest)
            if manifest["completed_trials"] % 16 == 0:
                print(f"Trials: {manifest['completed_trials']}/{manifest['planned_trials']}"
                      f" | seconds: {time.perf_counter() - started:.0f}", flush=True)
    scopes = {
        "all_settings": all_rows,
        "original_settings": [r for r in all_rows if int(r["chunk_bytes"]) == pilot.CHUNK_BYTES
                              and float(r["quota_fraction"]) in (.25, .5)
                              and int(r["period_us"]) == pilot.PERIOD_US],
        **{f"chunk_{size}": [r for r in all_rows if int(r["chunk_bytes"]) == size]
           for size in settings["chunk_sizes"]},
        **{condition: [r for r in all_rows if r["condition"] == condition]
           for condition in ("normal", "contended")},
    }
    report = {
        "manifest": manifest,
        "writes": len(all_rows),
        "verified_writes": sum(r["verified"] == "True" for r in all_rows),
        "scope": "Live held-out validation; no retraining during this benchmark. Policies run sequentially.",
        "results": {scope: {policy: summary([r for r in rows if r["evaluation_policy"] == policy])
                            for policy in POLICIES} for scope, rows in scopes.items()},
        "by_setting": {setting: {policy: summary(rows) for policy, rows in policies.items()}
                       for setting, policies in by_setting.items()},
    }
    expected = manifest["planned_trials"] * pilot.CHUNKS
    if report["writes"] != expected or report["verified_writes"] != expected:
        raise ValueError("Incomplete live writes")
    with (output / "live.csv").open("x", newline="") as stream:
        fields = sorted({key for row in all_rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    manifest.update(status="complete", elapsed_seconds=time.perf_counter() - started)
    save(output / "manifest.json", manifest)
    save(output / "results.json", report)
    print(f"Verified writes: {report['verified_writes']}/{expected}", flush=True)
    print(f"Results: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/training_coverage_01"))
    stamp = datetime.now(timezone.utc).strftime("coverage_live_%Y%m%d_%H%M%S_%f")
    parser.add_argument("--output", type=Path, default=Path("artifacts") / stamp)
    args = parser.parse_args()
    run(args.directory, args.output)

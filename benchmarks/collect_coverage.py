"""Collect broader training data and compare coverage on held-out workloads."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import random
import subprocess
import time

from benchmarks import collect_pilot as pilot
from benchmarks.compare_cpu_features import prediction_errors, sha256
from compression_ml.selector import FEATURES, PILOT_FEATURES, evaluate, load_data, split_workloads, train

ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZES = (64 * 1024, 256 * 1024, 1024 * 1024)
QUOTAS = (25, 50, 100)
PERIODS = (20_000, 100_000)
ROUNDS = 4


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def original_settings(group):
    row = group["none"]
    return (row["chunk_bytes"] == pilot.CHUNK_BYTES
            and row["quota_fraction"] in (.25, .5)
            and row["period_us"] == pilot.PERIOD_US)


def compare(output, data):
    training, validation, _ = split_workloads(load_data(data, "full"), pilot.VALIDATION_WORKLOAD)
    restricted = [group for group in training if original_settings(group)]
    matched = [group for group in validation if original_settings(group)]
    if not restricted or not matched:
        raise ValueError("Missing original settings for the coverage comparison")
    report = {
        "data_sha256": sha256(data),
        "training_decisions": {"original": len(restricted), "expanded": len(training)},
        "validation_decisions": {"original": len(matched), "expanded": len(validation)},
        "budget_us": 2000,
        "note": "Offline replay. Both training sets use fresh measurements. Workload mix_3072 is excluded from all training. Sequential codec labels can reflect different CPU states.",
        "models": {},
    }
    for coverage, rows in (("original", restricted), ("expanded", training)):
        for name, features in (("pilot", PILOT_FEATURES), ("full", FEATURES)):
            label = f"{coverage}_{name}"
            model = train(rows, features)
            model["training"] = {
                "data_sha256": report["data_sha256"], "coverage": coverage,
                "training_workloads": sorted({g["none"]["workload_id"] for g in rows}),
                "training_decisions": len(rows),
            }
            path = output / f"{label}_model.json"
            save(path, model)
            scopes = {}
            for scope, testing in (("original_settings", matched), ("all_settings", validation)):
                scopes[scope] = {
                    "prediction_error": prediction_errors(model, testing),
                    "replay": evaluate(testing, {label: model}, 2000)[label],
                }
            report["models"][label] = {"sha256": sha256(path), "settings": model["settings"], **scopes}
    save(output / "comparison.json", report)
    return report


def collect(output):
    started = time.perf_counter()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workloads = [(w, n) for w, n in pilot.EXPANDED_WORKLOADS if w != pilot.TEST_WORKLOAD]
    benchmark = ROOT / "benchmarks/collect_measurements.py"
    settings = {
        "status": "incomplete", "started_utc": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "platform": platform.platform(), "seed": 42, "rounds": ROUNDS,
        "chunk_sizes": CHUNK_SIZES, "quotas_percent": QUOTAS, "periods_us": PERIODS,
        "chunks_per_trial": pilot.CHUNKS, "workloads": dict(workloads),
        "validation_workload": pilot.VALIDATION_WORKLOAD, "excluded_workload": pilot.TEST_WORKLOAD,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__).resolve(), benchmark, benchmark.with_name("cpu_state.py"),
            benchmark.with_name("collect_pilot.py"), ROOT / "compression_ml/selector.py")},
        "input_sha256": {}, "completed_trials": 0,
        "order": "All workload/size/quota/period/round combinations shuffled with seed 42",
    }
    manifest = output / "collection.json"
    save(manifest, settings)
    rng = random.Random(42)
    for workload, random_bytes in workloads:
        source = output / f"{workload}_{pilot.CHUNK_BYTES}.bin"
        pilot.make_input(source, random_bytes, rng)
        for size in CHUNK_SIZES:
            dest = output / f"{workload}_{size}.bin"
            if dest != source:
                dest.write_bytes(source.read_bytes()[:pilot.CHUNKS * size])
            if dest.stat().st_size != pilot.CHUNKS * size:
                raise ValueError("Input size mismatch")
            settings["input_sha256"][dest.name] = sha256(dest)
    jobs = list(product([w for w, _ in workloads], CHUNK_SIZES, QUOTAS, PERIODS, range(ROUNDS)))
    random.Random(42).shuffle(jobs)
    settings["planned_trials"] = len(jobs)
    save(manifest, settings)
    groups = defaultdict(list)
    for index, (workload, size, quota, period, repeat) in enumerate(jobs):
        name = f"{workload}_b{size}_q{quota}_p{period}_r{repeat}"
        options = ["--runtime-cpu", "--seed", str(42 + repeat)]
        if repeat % 2:
            options.append("--cpu-contention")
        with (output / f"{name}.log").open("x") as log:
            rows = pilot.collect_trial(
                benchmark, output / f"{workload}_{size}.bin", workload, quota, "all",
                output / name, extra_options=options, chunk_bytes=size, period_us=period,
                log_stream=log,
            )
        for raw in rows:
            if float(raw["cpu_window_us"]) < period:
                raise ValueError("Incomplete CPU history")
            row = {key: raw[key] for key in ("workload_id", "decision_id", "codec", *FEATURES, *pilot.TARGETS)}
            row["decision_id"] = f"b{size}_q{quota}_p{period}_r{repeat}_c{raw['chunk_index']}"
            groups[workload, row["decision_id"]].append(row)
        settings["completed_trials"] = index + 1
        save(manifest, settings)
        if (index + 1) % 16 == 0 or index + 1 == len(jobs):
            print(f"Trials: {index + 1}/{len(jobs)} | seconds: {time.perf_counter() - started:.0f}", flush=True)
    data = output / "development.csv"
    pilot.write_csv(data, groups, len(jobs) * pilot.CHUNKS, feature_names=FEATURES)
    compare(output, data)
    settings.update(status="complete", rows=len(groups) * len(pilot.CODECS),
                    data_sha256=sha256(data), elapsed_seconds=time.perf_counter() - started)
    save(manifest, settings)
    print(f"Results: {output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stamp = datetime.now(timezone.utc).strftime("coverage_%Y%m%d_%H%M%S_%f")
    parser.add_argument("--output", type=Path, default=Path("artifacts") / stamp)
    collect(parser.parse_args().output)

"""Calibrate on NapierOne validation data or compare policies on held-out test data."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from benchmarks.collect_measurements import CODECS, positive_int
from benchmarks.compare_cpu_features import summarize_live
from benchmarks.prepare_napierone import SPLITS, sha256, split_for, write_json

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "collect_measurements.py"
# Source revisions with identical benchmark measurements.
EQUIVALENT_BENCHMARK_HASHES = {
    "392628b216214e8a96f83ce41575a544186e10e824757ebbeea66b4649b3ff72",
    "3279b6504ddabe7df9958b9633dfdf148536f55c1a668b4dcf1e1f111894e26a",
    "09a3393007406d111aed4082a8e13686fc80ae4e3f2155d38d72b7e142fd6a5e",
}
CHUNK_BYTES = 2**20
QUOTA = 25
PERIOD_US = 100_000
BUDGET_US = 2000
POLICIES = (*CODECS, "ml")
MIN_SECONDS = 60
TARGET_SECONDS = 75
SETTINGS = {
    "chunk_bytes": CHUNK_BYTES, "quota_percent": QUOTA, "period_us": PERIOD_US,
    "budget_us": BUDGET_US, "feature_set": "full", "seed": 42,
}


def benchmark_matches(recorded_hash):
    current_hash = sha256(BENCHMARK)
    return current_hash == recorded_hash or (
        current_hash in EQUIVALENT_BENCHMARK_HASHES
        and recorded_hash in EQUIVALENT_BENCHMARK_HASHES
    )


def load_dataset(data):
    manifest = data / "manifest.json"
    records = json.loads(manifest.read_text())["splits"]
    seen = set()
    for name in SPLITS:
        record = records[name]
        offset = 0
        for member in record["members"]:
            digest = member["sha256"]
            if digest in seen or split_for(digest) != name or member["offset"] != offset:
                raise ValueError(f"Invalid split or repeated member in {name}")
            seen.add(digest)
            offset += member["bytes"]
        source = data / record["file"]
        if offset != record["bytes"] or source.stat().st_size != offset:
            raise ValueError(f"Unexpected size for {source}")
        if sha256(source) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {source}")
    return records


def benchmark(source, split, policy, output, repeats=1, model=None):
    command = [
        "systemd-run", "--user", "--wait", "--pipe", "--collect", "--expand-environment=no",
        "-p", f"CPUQuota={QUOTA}%", "-p", f"CPUQuotaPeriodSec={PERIOD_US}us",
        sys.executable, str(BENCHMARK), str(source),
        "--codec", policy, "--chunk-bytes", str(CHUNK_BYTES), "--repeats", str(repeats),
        "--seed", str(SETTINGS["seed"]), "--workload-id", f"napierone_{split}",
        "--require-cgroup", "--output", str(output),
    ]
    if policy == "all":
        command.append("--runtime-cpu")
    if model is not None:
        command.extend(("--model", str(model), "--budget-us", str(BUDGET_US)))
    subprocess.run(command, check=True, cwd=ROOT)

    meta = json.loads((output / "metadata.json").read_text())
    size = source.stat().st_size
    chunks = math.ceil(size / CHUNK_BYTES)
    steps = len(CODECS) if policy == "all" else 1
    expected_rows = chunks * repeats * steps
    limits = meta["cgroup"]["limits"]
    if (
        meta["status"] != "complete" or meta["trials"] != expected_rows
        or meta["input_bytes"] != size or meta["repeats"] != repeats
        or limits["quota_us"] != PERIOD_US * QUOTA // 100 or limits["period_us"] != PERIOD_US
    ):
        raise ValueError(f"Incomplete benchmark or unexpected settings in {output}")

    with (output / "baseline.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_rows:
        raise ValueError(f"Unexpected number of rows in {output}")
    for index, row in enumerate(rows):
        repeat, chunk = divmod(index // steps, chunks)
        if (
            row["verified"] != "True" or row["policy"] != policy
            or row["workload_id"] != f"napierone_{split}"
            or int(row["repeat"]) != repeat or int(row["chunk_index"]) != chunk
            or int(row["chunk_bytes"]) != min(CHUNK_BYTES, size - chunk * CHUNK_BYTES)
        ):
            raise ValueError(f"Unexpected or unverified chunk in {output}")
    return {
        **summarize_live(rows), "processed_bytes": size * repeats * steps,
        "elapsed_seconds": meta["run_elapsed_seconds"],
        "throughput_mib_s": meta["run_throughput_mib_s"],
    }


def develop(data, records, output):
    for split in ("train", "validation"):
        benchmark(data / records[split]["file"], split, "all", output / split)
    model_dir = output / "model"
    subprocess.run([
        sys.executable, "-m", "compression_ml.selector", str(output / "train" / "baseline.csv"),
        "--test-data", str(output / "validation" / "baseline.csv"), "--role", "validation",
        "--feature-set", SETTINGS["feature_set"],
        "--budget-us", str(BUDGET_US), "--output", str(model_dir),
        "--log", str(output / "model_runs.csv"),
    ], check=True, cwd=ROOT)
    return model_dir / "model.json"


def compare(data, records, split, output, repeats, model):
    output.mkdir()
    source = data / records[split]["file"]
    return {
        policy: benchmark(source, split, policy, output / policy, repeats,
                          model if policy == "ml" else None)
        for policy in POLICIES
    }


def run(args):
    data = args.dataset.resolve()
    output = args.output.resolve()
    records = load_dataset(data)
    if args.stage == "run":
        calibration = json.loads(args.calibration.read_text())
        if (calibration["status"] != "calibrated" or calibration["settings"] != SETTINGS
                or set(calibration["policies"]) != set(POLICIES)
                or not benchmark_matches(calibration["benchmark_sha256"])):
            raise ValueError("Calibration must cover the same policies and benchmark settings")
        fastest = max(row["throughput_mib_s"] for row in calibration["policies"].values())
        planned_bytes = math.ceil(TARGET_SECONDS * fastest * 2**20)
        repeats = args.repeats or math.ceil(planned_bytes / records["test"]["bytes"])
    elif args.calibration is not None or args.repeats is not None:
        raise ValueError("Calibration and repeat options apply to the final run")

    output.mkdir(parents=True, exist_ok=False)
    model = develop(data, records, output)
    report = {
        "settings": SETTINGS, "dataset_manifest_sha256": sha256(data / "manifest.json"),
        "benchmark_sha256": sha256(BENCHMARK), "model_sha256": sha256(model),
    }
    if args.stage == "pilot":
        policies = compare(data, records, "validation", output / "pilot", 1, model)
        throughput = max(row["throughput_mib_s"] for row in policies.values())
        write_json(output / "summary.json", {
            **report, "status": "calibrated", "policies": policies,
            "estimated_bytes_for_60_seconds": math.ceil(MIN_SECONDS * throughput * 2**20),
            "planned_bytes_at_75_seconds": math.ceil(TARGET_SECONDS * throughput * 2**20),
        })
        return

    report.update({
        "calibration_sha256": sha256(args.calibration), "minimum_seconds": MIN_SECONDS,
        "planned_bytes_per_policy": planned_bytes, "test_bytes_per_pass": records["test"]["bytes"],
    })
    attempt = 0
    while True:
        attempt += 1
        destination = output / f"attempt_{attempt:02}"
        policies = compare(data, records, "test", destination, repeats, model)
        shortest = min(row["elapsed_seconds"] for row in policies.values())
        result = {**report, "attempt": attempt, "repeats": repeats,
                  "policies": policies, "status": "complete" if shortest >= MIN_SECONDS else "too_short"}
        write_json(destination / "summary.json", result)
        if shortest >= MIN_SECONDS:
            write_json(output / "summary.json", result)
            return
        repeats = max(repeats + 1, math.ceil(repeats * TARGET_SECONDS / shortest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "run"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--repeats", type=positive_int, help="Initial common repeat count")
    args = parser.parse_args()
    if args.stage == "run" and args.calibration is None:
        parser.error("run requires --calibration")
    run(args)

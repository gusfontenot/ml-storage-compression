# Collecting pilot measurements on the VM

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
import hashlib
import math
from pathlib import Path
import random
import subprocess
import sys

# experiment settings for pilot metrics
CODECS = ("none", "lz4", "zstd")
QUOTAS = (25, 50)
PERIOD_US = 100_000
CHUNK_BYTES = 1024 * 1024
CHUNKS = 8
ROUNDS = 2

# initial workloads with differing amounts of random data
WORKLOADS = (("repetitive", 0), ("mixed", 2048), ("random", 4096))

# for testing a wider range of compressibility
EXPANDED_WORKLOADS = (
    ("repetitive", 0), ("mix_512", 512), ("mix_1024", 1024),
    ("mix_1536", 1536), ("mixed", 2048), ("mix_2560", 2560),
    ("mix_3072", 3072), ("mix_3584", 3584), ("random", 4096),
)

# workloads set aside for validation and testing
VALIDATION_WORKLOAD = "mix_3072"
TEST_WORKLOAD = "mix_1536"

# input features and prediction targets for the pilot
FEATURES = ("chunk_bytes", "sample_entropy", "quota_fraction", "period_us")
TARGETS = ("stored_bytes", "write_latency_us")
FIELDS = ("workload_id", "decision_id", "codec", *FEATURES, *TARGETS)

# generate the synthetic input data with varied random and repetitive bytes
def make_input(path, random_bytes_per_block, rng):
    pattern = b"ABCDE123"
    repeated = 4096 - random_bytes_per_block

    with path.open("xb") as stream:
        # generating enough blocks for specified number of chunks
        for _ in range(CHUNKS * CHUNK_BYTES // 4096):
            stream.write(pattern * (repeated // len(pattern)))

            if random_bytes_per_block:
                stream.write(rng.randbytes(random_bytes_per_block))

# run benchmark under specified cpu quota
def collect_trial(benchmark, source, workload, quota, codec, destination, *,
                  extra_options=(), chunk_bytes=None, period_us=None, log_stream=None):
    chunk_bytes = CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    period_us = PERIOD_US if period_us is None else period_us
    # using systemd-run to apply cpu quota and period through cgroups v2
    subprocess.run([
        "systemd-run", "--user", "--wait", "--pipe", "--collect",
        "--expand-environment=no",
        "-p", f"CPUQuota={quota}%",
        "-p", f"CPUQuotaPeriodSec={period_us}us",
        sys.executable, str(benchmark), str(source),
        "--codec", codec, "--chunk-bytes", str(chunk_bytes),
        "--repeats", "1", "--workload-id", workload, "--require-cgroup",
        "--output", str(destination), *extra_options,
    ], check=True, stdout=log_stream, stderr=subprocess.STDOUT if log_stream else None)

    # checking the benchmark completed with correct number of trials
    metadata = json.loads((destination / "metadata.json").read_text())
    expected_codecs = CODECS if codec in ("all", "ml") else (codec,)
    expected_count = CHUNKS * (len(CODECS) if codec == "all" else 1)

    if metadata["status"] != "complete" or metadata["trials"] != expected_count:
        raise ValueError(f"Incomplete benchmark: {destination}")

    # reding the measurements collected during benchmark
    with (destination / "baseline.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    # verify all expected chunks are present and no duplicate trials
    indices = {int(row["chunk_index"]) for row in rows}
    pairs = {(int(row["chunk_index"]), row["codec"]) for row in rows}

    if len(rows) != expected_count or len(pairs) != expected_count or indices != set(range(CHUNKS)):
        raise ValueError(f"Unexpected chunks: {destination}")

    # verify results, chunk size, and cpu settings per trial
    for row in rows:
        if (
            row["workload_id"] != workload
            or row["codec"] not in expected_codecs
            or row["verified"] != "True"
            or row["cgroup_available"] != "True"
            or int(row["chunk_bytes"]) != chunk_bytes
            or int(row["quota_us"]) != period_us * quota // 100
            or float(row["quota_fraction"]) != quota / 100
            or int(row["period_us"]) != period_us
        ):
            raise ValueError(f"Unexpected result or CPU settings: {destination}")

    return rows

# validating and organizing the measurements into a csv for model training
def write_csv(path, groups, expected=None, *, feature_names=FEATURES):
    fields = ("workload_id", "decision_id", "codec", *feature_names, *TARGETS)

    if expected is None:
        expected = len(WORKLOADS) * len(QUOTAS) * ROUNDS * CHUNKS
    if len(groups) != expected:
        raise ValueError(f"Expected {expected} groups, got {len(groups)}")

    # each decsion group should have metrics for all three codecs
    for key, rows in groups.items():
        if len(rows) != len(CODECS) or {row["codec"] for row in rows} != set(CODECS):
            raise ValueError(f"Incomplete codec group: {key}")

        # make sure each codec was evaluated with same input features
        features = {tuple(float(row[name]) for name in feature_names) for row in rows}

        if len(features) != 1:
            raise ValueError(f"Mismatched inputs: {key}")

        # check for invalid measurements vefore including them in dataset
        for row in rows:
            numbers = [float(row[name]) for name in (*feature_names, *TARGETS)]

            if any(not math.isfinite(value) or value < 0 for value in numbers):
                raise ValueError(f"Invalid measurement: {key}")

            if float(row["sample_entropy"]) > 8 or float(row["write_latency_us"]) <= 0:
                raise ValueError(f"Invalid entropy or latency: {key}")

    # write validated measurements 
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key in sorted(groups):
            writer.writerows(sorted(groups[key], key=lambda row: row["codec"]))

# collect dataset by running benchmark across workloads and quotas
def collect(args):
    benchmark = Path(__file__).resolve().with_name("collect_measurements.py")

    if not benchmark.is_file():
        raise ValueError("Missing collect_measurements.py")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # determine set of workloads to use
    workloads = EXPANDED_WORKLOADS if args.expanded else WORKLOADS
    rounds = args.rounds

    if rounds is None:
        rounds = 5 if args.expanded else ROUNDS

    if rounds < 1:
        raise ValueError("Rounds must be positive")

    prefix = "expanded" if args.expanded else "joel_pilot"
    out = args.output or Path.cwd() / "artifacts" / f"{prefix}_{timestamp}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(42)
    groups = defaultdict(list)

    # keep track of experiment settings
    settings = {
        "status": "incomplete", "seed": 42, "rounds": rounds,
        "workloads": dict(workloads), "quotas": list(QUOTAS),
        "period_us": PERIOD_US, "chunk_bytes": CHUNK_BYTES, "chunks": CHUNKS,
        "validation_workload": VALIDATION_WORKLOAD if args.expanded else None,
        "test_workload": TEST_WORKLOAD if args.expanded else None,
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {},
    }

    manifest = out / "collection.json"

    # saving the settings before starting experiments
    manifest.write_text(json.dumps(settings, indent=2) + "\n")

    # generate each workload and benchmark if under cpu quotas
    for workload, random_bytes in workloads:
        source = out / f"{workload}.bin"
        make_input(source, random_bytes, rng)

        # save hash of generated workload for reproducibility
        settings["input_sha256"][workload] = hashlib.sha256(source.read_bytes()).hexdigest()

        for quota_index, quota in enumerate(QUOTAS):
            for repeat in range(rounds):
                # rotate codec order
                offset = (repeat + quota_index) % len(CODECS)
                order = CODECS[offset:] + CODECS[:offset]

                # run each compression method separatley under cpu quota
                for codec in order:
                    run = out / f"{workload}_q{quota}_r{repeat}_{codec}"
                    for raw in collect_trial(benchmark, source, workload, quota, codec, run):
                        row = {name: raw[name] for name in FIELDS}
                        row["decision_id"] = f"q{quota}_r{repeat}_c{raw['chunk_index']}"
                        groups[(workload, row["decision_id"])].append(row)

    # combine collected measurments into a single dataset
    csv_path = out / "joel_pilot.csv"
    per_workload = len(QUOTAS) * rounds * CHUNKS
    write_csv(csv_path, groups, len(workloads) * per_workload)

    # separate final test workload from dev dataset
    if args.expanded:
        development = {key: rows for key, rows in groups.items() if key[0] != TEST_WORKLOAD}
        testing = {key: rows for key, rows in groups.items() if key[0] == TEST_WORKLOAD}
        write_csv(out / "development.csv", development, (len(workloads) - 1) * per_workload)
        write_csv(out / "test.csv", testing, per_workload)
        print(f"Development: {out / 'development.csv'}")
        print(f"Final test: {out / 'test.csv'}")

    # update manifest after all measurements have been collected
    settings["status"] = "complete"
    settings["rows"] = len(groups) * len(CODECS)
    manifest.write_text(json.dumps(settings, indent=2) + "\n")

    print(f"\nCSV: {csv_path}")
    print(f"Decisions: {len(groups)} | Rows: {len(groups) * len(CODECS)}")

# command line options for collecting pilot measruements
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Nine workload levels")
    parser.add_argument("--rounds", type=int, help="Repeats: pilot 2, expanded 5")
    parser.add_argument("--output", type=Path, help="New output directory")
    collect(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Pilot failed: {error}")

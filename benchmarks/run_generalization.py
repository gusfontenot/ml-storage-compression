"""Run frozen and mixed-training comparisons on the independent corpora."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import shutil
from statistics import mean
import subprocess
import sys

from benchmarks.prepare_napierone import sha256, write_json
from benchmarks.run_napierone import (
    BUDGET_US, CODECS, MIN_SECONDS, POLICIES, ROOT, SETTINGS, benchmark, benchmark_matches,
)
from compression_ml.selector import load_model, predict

ROUNDS = 3
TARGET_SECONDS = 70
SILESIA_TRAIN_PASSES = 4


def read_json(path):
    return json.loads(path.read_text())


def rows(folder):
    with (folder / "baseline.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_for(dataset, name, napier_summary):
    record = read_json(dataset / "manifest.json")
    source = dataset / "workload.bin"
    if (record["name"] != name or record["napier_manifest_sha256"] != napier_summary["dataset_manifest_sha256"]
            or sha256(source) != record["sha256"] or source.stat().st_size != record["bytes"]):
        raise ValueError(f"Unexpected source or overlap manifest: {dataset}")
    return source


def prediction_accuracy(model, ml_rows, fixed):
    """Use live ML features and compare against matched independent fixed runs."""
    paired = {codec: {row["decision_id"]: row for row in fixed[codec]} for codec in CODECS}
    error = {codec: [0.0, 0.0] for codec in CODECS}
    chosen = [0.0, 0.0]
    decisions = set()
    for row in ml_rows:
        decision = row["decision_id"]
        if decision in decisions:
            raise ValueError(f"Duplicate decision: {decision}")
        decisions.add(decision)
        forecasts = predict(model, row)
        for codec in CODECS:
            actual = paired[codec][decision]
            if any(row[key] != actual[key] for key in ("sample_entropy", "chunk_bytes")):
                raise ValueError(f"Policy inputs differ at {decision}")
            accumulate(error[codec], forecasts[codec], actual)
        accumulate(chosen, forecasts[row["codec"]], row)
    if any(set(records) != decisions for records in paired.values()):
        raise ValueError("Unequal decision sets for accuracy")
    return {
        "decisions": len(decisions),
        "matched_fixed": {codec: mae(totals, len(decisions)) for codec, totals in error.items()},
        "chosen_live": mae(chosen, len(decisions)),
        "outside_training_range_fraction": mean(row["outside_training_range"] == "True" for row in ml_rows),
    }


def accumulate(total, forecast, actual):
    total[0] += abs(forecast["stored_bytes"] - int(actual["stored_bytes"]))
    total[1] += abs(forecast["write_latency_us"] - float(actual["write_latency_us"]))


def mae(total, count):
    return {"stored_kib_mae": total[0] / count / 1024, "write_ms_mae": total[1] / count / 1000}


def collect_round(source, name, output, planned, models, order, retry_order=None):
    attempt = 0
    while True:
        attempt += 1
        folder = output / f"attempt_{attempt:02}"
        folder.mkdir(parents=True)
        metrics = {}
        for policy in order:
            model = models.get(policy)
            metrics[policy] = benchmark(source, name, "ml" if model else policy,
                                        folder / policy, planned, model)
            # Abandon a short block before running policies that would need to be repeated.
            if metrics[policy]["elapsed_seconds"] < MIN_SECONDS:
                break
        shortest = min(item["elapsed_seconds"] for item in metrics.values())
        passed = shortest >= MIN_SECONDS and len(metrics) == len(order)
        record = {"status": "complete" if passed else "too_short", "repeats": planned,
                  "directory": str(folder.relative_to(output.parent)), "policies": metrics}
        write_json(folder / "round.json", record)
        if passed:
            return record
        if retry_order is not None:
            order = retry_order
        planned = max(planned + 1, math.ceil(planned * TARGET_SECONDS / shortest))


def frozen(args, napier_summary):
    model_file = args.napier_run / "model" / "model.json"
    source = source_for(args.dataset, args.name, napier_summary)
    model = load_model(model_file)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    pilot = output / "calibration"
    pilot.mkdir()
    sample = pilot / "sample.bin"
    with source.open("rb") as src, sample.open("xb") as out:
        out.write(src.read(128 * 2**20))
    speeds = {
        policy: benchmark(sample, f"{args.name}_sample", policy, pilot / policy,
                          model=model_file if policy == "ml" else None)["throughput_mib_s"]
        for policy in POLICIES
    }
    # A short, cache-warm sample can overestimate sustained storage throughput.
    reference_speed = max(row["throughput_mib_s"] for row in napier_summary["policies"].values())
    initial_speed = min(max(speeds.values()), reference_speed)
    planned = math.ceil(TARGET_SECONDS * initial_speed * 2**20 / source.stat().st_size)
    rounds = []
    rng = random.Random(42)
    for index in range(1, ROUNDS + 1):
        order = rng.sample(POLICIES, len(POLICIES))
        record = collect_round(
            source, args.name, output / f"round_{index:02}", planned, {"ml": model_file}, order,
        )
        folder = output / record["directory"]
        record["order"] = order
        record["accuracy"] = prediction_accuracy(
            model, rows(folder / "ml"), {codec: rows(folder / codec) for codec in CODECS},
        )
        write_json(output / f"round_{index:02}.json", record)
        rounds.append(record)
        planned = record["repeats"]
    write_json(output / "summary.json", {
        "corpus": args.name, "settings": SETTINGS, "model_sha256": sha256(model_file),
        "data_manifest_sha256": sha256(args.dataset / "manifest.json"),
        "workload_sha256": sha256(source), "calibration_mib_s": speeds,
        "initial_sizing_mib_s": initial_speed, "rounds": rounds,
    })


def fit_mixed(args, napier_summary, output):
    napier_model = load_model(args.napier_run / "model" / "model.json")
    base = args.napier_run / "train" / "baseline.csv"
    validation = args.napier_run / "validation" / "baseline.csv"
    saved_evaluation = read_json(args.napier_run / "model" / "evaluation.json")
    if (sha256(base) != napier_model["training"]["data_sha256"]
            or sha256(validation) != saved_evaluation["test_data_sha256"]):
        raise ValueError("NapierOne training or validation labels changed")
    silesia = source_for(args.silesia, "silesia", napier_summary)
    labels = output / "silesia_train"
    benchmark(silesia, "silesia_train", "all", labels, SILESIA_TRAIN_PASSES)
    combined = output / "training.csv"
    with base.open("rb") as first, (labels / "baseline.csv").open("rb") as second:
        if first.readline() != second.readline():
            raise ValueError("Incompatible training schema")
        first.seek(0)
        with combined.open("xb") as stream:
            shutil.copyfileobj(first, stream)
            shutil.copyfileobj(second, stream)
    model_dir = output / "model"
    settings = napier_model["settings"]
    if settings["seed"] != SETTINGS["seed"]:
        raise ValueError("Unexpected seed in the frozen model")
    subprocess.run([
        sys.executable, "-m", "compression_ml.selector", str(combined),
        "--test-data", str(validation), "--role", "validation", "--feature-set", "full",
        "--budget-us", str(BUDGET_US), "--max-depth", str(settings["max_depth"]),
        "--min-samples-leaf", str(settings["min_samples_leaf"]), "--output", str(model_dir),
        "--log", str(output / "model_runs.csv"),
    ], check=True, cwd=ROOT)
    return model_dir / "model.json"


def mixed(args, napier_summary):
    source = source_for(args.dataset, "enron", napier_summary)
    enron = read_json(args.dataset / "manifest.json")
    frozen_enron = read_json(args.enron_frozen / "summary.json")
    if (enron["silesia_manifest_sha256"] != sha256(args.silesia / "manifest.json")
            or frozen_enron["data_manifest_sha256"] != sha256(args.dataset / "manifest.json")
            or frozen_enron["corpus"] != "enron" or frozen_enron["settings"] != SETTINGS
            or len(frozen_enron["rounds"]) != ROUNDS
            or frozen_enron["model_sha256"] != napier_summary["model_sha256"]):
        raise ValueError("Frozen Enron results or disjointness audit do not match")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    model_file = fit_mixed(args, napier_summary, output)
    model = load_model(model_file)
    rounds = []
    for index, frozen_round in enumerate(frozen_enron["rounds"], 1):
        planned = frozen_round["repeats"]
        current = collect_round(
            source, "enron", output / f"round_{index:02}", planned,
            {"ml": model_file, "frozen_ml": args.napier_run / "model" / "model.json"}, ["ml"],
            retry_order=[*CODECS, "frozen_ml", "ml"],
        )
        directory = output / current["directory"]
        reference = args.enron_frozen / frozen_round["directory"]
        if current["repeats"] != planned:
            current["resized_comparators"] = {
                policy: current["policies"].pop(policy) for policy in (*CODECS, "frozen_ml")
            }
            reference = directory
        current["accuracy"] = prediction_accuracy(
            model, rows(directory / "ml"), {codec: rows(reference / codec) for codec in CODECS},
        )
        write_json(output / f"round_{index:02}.json", current)
        rounds.append(current)
    write_json(output / "summary.json", {
        "corpus": "enron", "settings": SETTINGS, "model_sha256": sha256(model_file),
        "data_manifest_sha256": sha256(args.dataset / "manifest.json"),
        "silesia_training_passes": SILESIA_TRAIN_PASSES,
        "frozen_enron_summary_sha256": sha256(args.enron_frozen / "summary.json"), "rounds": rounds,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frozen", "mixed"))
    parser.add_argument("--name", choices=("silesia", "enron"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--napier-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--silesia", type=Path)
    parser.add_argument("--enron-frozen", type=Path)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    prior = read_json(args.napier_run / "summary.json")
    if (
        prior["settings"] != SETTINGS or not benchmark_matches(prior["benchmark_sha256"])
        or sha256(args.napier_run / "model" / "model.json") != prior["model_sha256"]
    ):
        parser.error("NapierOne model, benchmark code or settings differ from the saved run")
    if args.stage == "mixed":
        if args.name != "enron" or not args.silesia or not args.enron_frozen:
            parser.error("mixed training requires the Enron holdout, --silesia and --enron-frozen")
        mixed(args, prior)
    else:
        frozen(args, prior)

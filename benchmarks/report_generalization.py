"""Summarize the corpus experiments and re-score the saved NapierOne test."""

import argparse
from pathlib import Path
from statistics import mean

from benchmarks.prepare_napierone import sha256, write_json
from benchmarks.run_generalization import prediction_accuracy, read_json, rows
from benchmarks.run_napierone import CODECS
from compression_ml.selector import load_model

LIVE = (
    "elapsed_seconds", "throughput_mib_s", "storage_savings_fraction", "budget_miss_fraction",
    "median_decision_write_latency_us", "p95_decision_write_latency_us",
    "mean_feature_collection_us", "mean_prediction_us",
)


def average_accuracy(results):
    def average(entries):
        return {key: mean(entry[key] for entry in entries) for key in entries[0]}

    return {
        "matched_fixed": {
            codec: average([result["matched_fixed"][codec] for result in results]) for codec in CODECS
        },
        "chosen_live": average([result["chosen_live"] for result in results]),
        "outside_training_range_fraction": mean(r["outside_training_range_fraction"] for r in results),
    }


def summarize(rounds):
    live = {}
    for policy in rounds[0]["policies"]:
        runs = [round_["policies"][policy] for round_ in rounds]
        counts = {codec: sum(run["codec_counts"][codec] for run in runs) for codec in CODECS}
        times = [run["elapsed_seconds"] for run in runs]
        throughput = [run["throughput_mib_s"] for run in runs]
        live[policy] = {
            **{key: mean(run[key] for run in runs) for key in LIVE},
            "elapsed_range_seconds": [min(times), max(times)],
            "throughput_range_mib_s": [min(throughput), max(throughput)],
            "bytes_per_round": [run["processed_bytes"] for run in runs],
            "verified_writes": sum(run["verified_writes"] for run in runs),
            "writes": sum(run["writes"] for run in runs),
            "codec_fractions": {codec: count / sum(counts.values()) for codec, count in counts.items()},
        }
    return {"repetitions": len(rounds), "policies": live,
            "accuracy": average_accuracy([round_["accuracy"] for round_ in rounds])}


def report(napier, silesia, enron, mixed):
    prior = read_json(napier / "summary.json")
    model_path = napier / "model" / "model.json"
    if sha256(model_path) != prior["model_sha256"]:
        raise ValueError("Saved NapierOne model hash mismatch")
    source = napier / f"attempt_{prior['attempt']:02}"
    prior["accuracy"] = prediction_accuracy(
        load_model(model_path), rows(source / "ml"), {codec: rows(source / codec) for codec in CODECS},
    )
    return {
        "napierone_frozen": summarize([prior]),
        "silesia_frozen": summarize(read_json(silesia / "summary.json")["rounds"]),
        "enron_frozen": summarize(read_json(enron / "summary.json")["rounds"]),
        "enron_mixed": summarize(read_json(mixed / "summary.json")["rounds"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("napier", "silesia", "enron", "mixed", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, report(args.napier, args.silesia, args.enron, args.mixed))

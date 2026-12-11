"""Coverage collection and matched validation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import collect_coverage as coverage
from benchmarks import collect_pilot as pilot
from compression_ml.selector import load_data


class CoverageTests(unittest.TestCase):
    def test_collection_matrix_and_training_split(self):
        seen = []

        def trial(benchmark, source, workload, quota, codec, destination, **options):
            size, period = options["chunk_bytes"], options["period_us"]
            self.assertEqual(source.stat().st_size, size)
            contention = "--cpu-contention" in options["extra_options"]
            seen.append((size, quota, period, contention))
            return [{
                "workload_id": workload, "decision_id": "r0_c0", "codec": codec,
                "chunk_index": 0, "chunk_bytes": size, "sample_entropy": 7,
                "quota_fraction": quota / 100, "period_us": period,
                "cpu_utilization": .5, "recent_throttle_fraction": float(contention),
                "cpu_window_us": period, "stored_bytes": size,
                "write_latency_us": 100,
            } for codec in pilot.CODECS]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with (
                patch.object(pilot, "CHUNKS", 1),
                patch.object(pilot, "CHUNK_BYTES", 8192),
                patch.object(pilot, "EXPANDED_WORKLOADS", (("random", 4096), ("mix_3072", 3072))),
                patch.object(pilot, "collect_trial", side_effect=trial),
                patch.object(coverage, "CHUNK_SIZES", (4096, 8192)),
                patch.object(coverage, "QUOTAS", (25, 100)),
                patch.object(coverage, "PERIODS", (20000, 100000)),
                patch.object(coverage, "ROUNDS", 2),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                coverage.collect(output)
            collection = json.loads((output / "collection.json").read_text())
            self.assertEqual(collection["status"], "complete")
            self.assertEqual(collection["completed_trials"], 32)
            self.assertEqual(collection["rows"], 96)
            self.assertEqual(len(set(seen)), 16)
            self.assertEqual(len(load_data(output / "development.csv", "full")), 32)
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(report["training_decisions"], {"original": 2, "expanded": 16})
            self.assertEqual(report["validation_decisions"], {"original": 2, "expanded": 16})
            for name in report["models"]:
                model = json.loads((output / f"{name}_model.json").read_text())
                self.assertEqual(model["training"]["training_workloads"], ["random"])
                self.assertEqual(model["settings"]["max_depth"], 5)


if __name__ == "__main__":
    unittest.main()

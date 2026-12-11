"""Balanced live comparisons of saved coverage models."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import test_coverage_live as live


class LiveCoverageTests(unittest.TestCase):
    def test_saved_models_and_balanced_live_summary(self):
        dataset = Path(__file__).resolve().parents[1] / "data/training_coverage_01"

        def trial(benchmark, source, workload, quota, codec, destination, **options):
            args = options["extra_options"]
            self.assertEqual(codec == "ml", "--model" in args)
            latency = 3000 if "--cpu-contention" in args else 1000
            size = options["chunk_bytes"]
            return [{
                "chunk_index": i, "chunk_bytes": size, "codec": "none" if codec == "ml" else codec,
                "stored_bytes": size, "verified": "True", "quota_fraction": quota / 100,
                "period_us": options["period_us"], "decision_write_latency_us": latency,
                "prediction_us": 10 if codec == "ml" else 0, "feature_collection_us": 100,
            } for i in range(8)]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "live"
            with (
                patch.object(live, "prepare_inputs", return_value={s: Path("unused") for s in (65536, 262144, 1048576)}),
                patch.object(live.pilot, "collect_trial", side_effect=trial),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                live.run(dataset, output)
            report = json.loads((output / "results.json").read_text())
            self.assertEqual(report["manifest"]["status"], "complete")
            self.assertEqual(report["manifest"]["completed_trials"], 504)
            self.assertEqual(report["verified_writes"], 4032)
            self.assertEqual(len(report["manifest"]["models"]), 4)
            for policy in live.POLICIES:
                self.assertEqual(report["results"]["all_settings"][policy]["writes"], 576)
                self.assertEqual(report["results"]["original_settings"][policy]["writes"], 64)
                self.assertEqual(report["results"]["normal"][policy]["budget_misses"], 0)
                self.assertEqual(report["results"]["contended"][policy]["budget_miss_fraction"], 1)
            self.assertTrue((output / "live.csv").is_file())


if __name__ == "__main__":
    unittest.main()

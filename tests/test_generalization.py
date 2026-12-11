"""Test overlap checks, metric pairing and the sustained-round threshold."""

import hashlib
from io import BytesIO
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import prepare_generalization as prepare, run_generalization as run


class GeneralizationTests(unittest.TestCase):
    def test_silesia_rejects_overlap_inside_nested_tar(self):
        nested = BytesIO()
        with tarfile.open(fileobj=nested, mode="w") as archive:
            entry = tarfile.TarInfo("member")
            payload = b"training payload"
            entry.size = len(payload)
            archive.addfile(entry, BytesIO(payload))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "silesia.zip"
            with ZipFile(path, "w") as bundle:
                bundle.writestr("samba", nested.getvalue())
                bundle.writestr("reymont", b"independent")
            packed = BytesIO()
            members, skipped, _ = prepare.scan_silesia(
                path, {hashlib.sha256(payload).hexdigest()}, packed,
            )
            self.assertEqual((members, skipped, packed.getvalue()), (1, 1, b"independent"))

    def test_prediction_accuracy_uses_matched_and_chosen_targets(self):
        shared = {"decision_id": "r0_c0", "sample_entropy": "4", "chunk_bytes": "1024"}
        live = [{**shared, "codec": "lz4", "stored_bytes": "512", "write_latency_us": "3000",
                 "outside_training_range": "True"}]
        fixed = {codec: [{**shared, "stored_bytes": "1024", "write_latency_us": "5000"}]
                 for codec in run.CODECS}
        forecast = {codec: {"stored_bytes": 512, "write_latency_us": 3000} for codec in run.CODECS}
        with patch.object(run, "predict", return_value=forecast):
            accuracy = run.prediction_accuracy({}, live, fixed)
            self.assertEqual(accuracy["chosen_live"], {"stored_kib_mae": 0.0, "write_ms_mae": 0.0})
            self.assertEqual(accuracy["matched_fixed"]["lz4"],
                             {"stored_kib_mae": 0.5, "write_ms_mae": 2.0})
            fixed["lz4"][0]["sample_entropy"] = "5"
            with self.assertRaisesRegex(ValueError, "Policy inputs differ"):
                run.prediction_accuracy({}, live, fixed)

    def test_short_round_restarts_with_common_workload(self):
        calls = []

        def benchmark(source, name, policy, output, repeats, model):
            calls.append((policy, repeats))
            return {"elapsed_seconds": 50 if repeats == 2 else 70}

        with TemporaryDirectory() as directory, patch.object(run, "benchmark", side_effect=benchmark):
            root = Path(directory)
            result = run.collect_round(root / "data", "enron", root / "round_01",
                                       2, {}, ("none", "lz4"))
            self.assertEqual(result["status"], "complete")
            self.assertEqual(calls, [("none", 2), ("none", 3), ("lz4", 3)])
            self.assertEqual(run.read_json(root / "round_01" / "attempt_01" / "round.json")["status"],
                             "too_short")

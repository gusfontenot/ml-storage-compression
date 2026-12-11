"""Check that NapierOne splits and duration retries preserve comparability."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import prepare_napierone as dataset, run_napierone as runner


class NapierOneTests(unittest.TestCase):
    def test_splits_are_reproducible_and_exclude_duplicate_payloads(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            archives = {}
            for kind in ("TXT", "PDF"):
                path = cache / f"{kind}.zip"
                with ZipFile(path, "w") as archive:
                    archive.writestr(f"duplicate.{kind.lower()}", b"shared payload")
                    archive.writestr("ignored.exe", b"unexpected format")
                    for index in range(40):
                        archive.writestr(f"{index}.{kind.lower()}", f"{kind} {index}".encode())
                archives[f"{kind}/{kind}"] = dataset.sha256(path)
            with patch.dict(dataset.PROFILES, {"fixture": archives}):
                dataset.prepare("fixture", cache, root / "first")
                dataset.prepare("fixture", cache, root / "second")

            self.assertEqual(
                (root / "first" / "manifest.json").read_bytes(),
                (root / "second" / "manifest.json").read_bytes(),
            )
            records = runner.load_dataset(root / "first")
            self.assertEqual(sum(len(record["members"]) for record in records.values()), 81)
            for record in records.values():
                stream = (root / "first" / record["file"]).read_bytes()
                for member in record["members"]:
                    start = member["offset"]
                    end = start + member["bytes"]
                    self.assertEqual(hashlib.sha256(stream[start:end]).hexdigest(),
                                     member["sha256"])

    def test_shortest_policy_controls_common_repeat_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root / "calibration.json"
            dataset.write_json(calibration, {
                "status": "calibrated", "settings": runner.SETTINGS,
                "benchmark_sha256": dataset.sha256(runner.BENCHMARK),
                "policies": {policy: {"throughput_mib_s": 1} for policy in runner.POLICIES},
            })
            (root / "manifest.json").touch()
            model = root / "model.json"
            model.touch()
            output = root / "output"
            args = Namespace(
                stage="run", dataset=root, output=output, calibration=calibration, repeats=None,
            )
            repeats_seen = []

            def compare(data, records, split, attempt, repeats, model_path):
                self.assertEqual(split, "test")
                self.assertFalse((output / "summary.json").exists())
                attempt.mkdir()
                repeats_seen.append(repeats)
                return {
                    policy: {"elapsed_seconds": 50 if repeats == 2 and policy == "lz4" else 80}
                    for policy in runner.POLICIES
                }

            with (
                patch.object(runner, "load_dataset", return_value={"test": {"bytes": 40 * 2**20}}),
                patch.object(runner, "develop", return_value=model),
                patch.object(runner, "compare", side_effect=compare),
            ):
                runner.run(args)
            self.assertEqual(repeats_seen, [2, 3])
            first = json.loads((output / "attempt_01" / "summary.json").read_text())
            final = json.loads((output / "summary.json").read_text())
            self.assertEqual(first["status"], "too_short")
            self.assertEqual((final["status"], final["repeats"]), ("complete", 3))

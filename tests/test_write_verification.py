"""Tests for synchronized writes and data integrity."""

from argparse import Namespace
import contextlib
import csv
import io
import json
import tempfile
import unittest
import time
from pathlib import Path
from unittest.mock import patch

import zstandard

from benchmarks import collect_measurements as benchmark
from compression_ml.selector import CODECS


class WriteVerificationTests(unittest.TestCase):

    def setUp(self):
        self.data = b"compression verification test" * 4096
        self.compressor = zstandard.ZstdCompressor(level=3)
        self.decompressor = zstandard.ZstdDecompressor()

    def measure(self, codec, destination):
        return benchmark.measure(
            self.data,
            codec,
            destination,
            self.compressor,
            self.decompressor,
            None,
        )

    def test_write_sync_called_for_each_codec(self):
        # Confirm that each compression method synchronizes its output.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for codec in CODECS:
                with self.subTest(codec=codec):
                    destination = root / f"{codec}.bin"

                    with patch.object(
                        benchmark.os,
                        "fsync",
                        wraps=benchmark.os.fsync,
                    ) as sync:
                        metrics = self.measure(codec, destination)

                    sync.assert_called_once()
                    self.assertTrue(metrics["verified"])
                    self.assertTrue(destination.exists())
                    self.assertEqual(
                        metrics["stored_bytes"],
                        destination.stat().st_size,
                    )

    def test_corrupted_output_fails_verification(self):
        # Simulate incorrect data being returned during readback.
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "corrupted.bin"

            with patch.object(
                Path,
                "read_bytes",
                return_value=b"corrupted data",
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "Verification failed"
                ):
                    self.measure("none", destination)

    def test_sync_failure_is_rejected(self):
        # A failed synchronization must not produce successful metrics.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for codec in CODECS:
                with self.subTest(codec=codec):
                    destination = root / f"{codec}.bin"

                    with patch.object(
                        benchmark.os,
                        "fsync",
                        side_effect=OSError("Synchronization failed"),
                    ):
                        with self.assertRaisesRegex(
                            OSError, "Synchronization failed"
                        ):
                            self.measure(codec, destination)

    def test_sync_time_included_in_latency(self):
        # Add a known delay to fsync and check the measured latency.
        original_fsync = benchmark.os.fsync
        delay_seconds = 0.025

        def delayed_sync(descriptor):
            time.sleep(delay_seconds)
            original_fsync(descriptor)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for codec in CODECS:
                with self.subTest(codec=codec):
                    destination = root / f"{codec}.bin"

                    with patch.object(
                        benchmark.os,
                        "fsync",
                        side_effect=delayed_sync,
                    ):
                        metrics = self.measure(codec, destination)

                    self.assertGreaterEqual(
                        metrics["write_sync_us"],
                        delay_seconds * 1e6,
                    )
                    self.assertGreaterEqual(
                        metrics["write_latency_us"],
                        metrics["write_sync_us"],
                    )

    def test_compressed_output_mismatch(self):
        # Use valid compressed data that does not match the input.
        wrong_data = b"incorrect original data"

        encoded = {
            "lz4": benchmark.lz4.frame.compress(wrong_data),
            "zstd": self.compressor.compress(wrong_data),
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for codec, payload in encoded.items():
                with self.subTest(codec=codec):
                    destination = root / f"{codec}.bin"

                    with patch.object(
                        Path, "read_bytes", return_value=payload
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "Verification failed"
                        ):
                            self.measure(codec, destination)

    def test_sync_failure_marks_run_failed(self):
        # Confirm that synchronization errors invalidate the run.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.bin"
            source.write_bytes(self.data)

            args = Namespace(
                input=source,
                codec="none",
                model=None,
                budget_us=None,
                require_cgroup=False,
                output=root / "results",
                seed=42,
                chunk_bytes=1048576,
                repeats=1,
                workload_id="test",
            )

            with (
                patch.object(
                    benchmark, "detect_cgroup",
                    return_value=(None, "test")
                ),
                patch.object(
                    benchmark.os, "fsync",
                    side_effect=OSError("Synchronization failed")
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(
                    OSError, "Synchronization failed"
                ):
                    benchmark.run(args)

            metadata = json.loads(
                (args.output / "metadata.json").read_text()
            )

            self.assertEqual(metadata["status"], "failed")
            self.assertIn(
                "Synchronization failed", metadata["error"]
            )

            with (args.output / "baseline.csv").open() as stream:
                rows = list(csv.DictReader(stream))

            self.assertEqual(len(rows), 0)

    def test_multichunk_workload_and_throughput(self):
        # Process multiple chunks, including a partial final chunk.
        chunk_size = 1048576
        data = b"A" * (4 * chunk_size + 123)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.bin"
            source.write_bytes(data)

            for codec in CODECS:
                with self.subTest(codec=codec):
                    args = Namespace(
                        input=source,
                        codec=codec,
                        model=None,
                        budget_us=None,
                        require_cgroup=False,
                        output=root / codec,
                        seed=42,
                        chunk_bytes=chunk_size,
                        repeats=2,
                        workload_id="test",
                    )

                    with (
                        patch.object(
                            benchmark, "detect_cgroup",
                            return_value=(None, "test")
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        benchmark.run(args)

                    metadata = json.loads(
                        (args.output / "metadata.json").read_text()
                    )

                    with (
                        args.output / "baseline.csv"
                    ).open() as stream:
                        rows = list(csv.DictReader(stream))

                    self.assertEqual(metadata["status"], "complete")
                    self.assertEqual(len(rows), 10)
                    self.assertEqual(metadata["trials"], 10)

                    self.assertTrue(
                        all(r["verified"] == "True" for r in rows)
                    )

                    self.assertEqual(
                        sum(int(r["chunk_bytes"]) for r in rows),
                        len(data) * args.repeats,
                    )

                    partial_chunks = [
                        r for r in rows
                        if int(r["chunk_bytes"]) == 123
                    ]
                    self.assertEqual(len(partial_chunks), 2)

                    elapsed = metadata["run_elapsed_seconds"]
                    self.assertGreater(elapsed, 0)

                    expected_throughput = (
                        len(data) * args.repeats / 2**20 / elapsed
                    )

                    self.assertAlmostEqual(
                        metadata["run_throughput_mib_s"],
                        expected_throughput,
                    )

                    self.assertLessEqual(
                        metadata["run_throughput_mib_s"],
                        metadata["decision_throughput_mib_s"],
                    )

if __name__ == "__main__":
    unittest.main()

"""Tests for pre-decision CPU observations and full-model inference."""

from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import collect_measurements as benchmark
from benchmarks.cpu_state import CPUHistory, cpu_features
from compression_ml.selector import FEATURES
from tests.test_benchmark import constant_model, make_monitor


class CPUStateTests(unittest.TestCase):
    def test_cpu_features_use_interval_and_quota(self):
        counters = {"usage_usec": 12500, "nr_periods": 2, "nr_throttled": 1}
        self.assertEqual(cpu_features(100000, counters, .25), {
            "cpu_utilization": .5, "recent_throttle_fraction": .5, "cpu_window_us": 100000,
        })
        idle = dict.fromkeys(counters, 0)
        self.assertEqual(cpu_features(100000, idle, .25)["recent_throttle_fraction"], 0)
        self.assertEqual(cpu_features(100000, {**counters, "usage_usec": 30000}, .25)["cpu_utilization"], 1)

    def test_history_uses_a_complete_window(self):
        with TemporaryDirectory() as directory:
            monitor = make_monitor(Path(directory), 25000)
            history = CPUHistory(monitor)
            old = monitor.snapshot()
            newer = {**old, "usage_usec": 5000}
            current = {**old, "usage_usec": 12500, "nr_periods": 1, "nr_throttled": 1}
            history.samples.extend(((0, old), (80_000_000, newer)))
            with patch.object(history, "snapshot", return_value=(100_000_000, current)):
                self.assertEqual(history.context()["cpu_utilization"], .5)
                history.samples.popleft()
                with self.assertRaisesRegex(ValueError, "No complete"):
                    history.context()

    def test_live_full_model_decides_before_post_write_cpu_counters(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.bin"
            source.write_bytes(b"test" * 100)
            monitor = make_monitor(root, 25000)
            model = constant_model("lz4")
            model["features"] = list(FEATURES)
            model_path = root / "model.json"
            model_path.write_text(json.dumps(model))
            args = Namespace(input=source, codec="ml", model=model_path, budget_us=2000,
                             require_cgroup=True, output=root / "results", seed=42,
                             chunk_bytes=1000, repeats=1, workload_id="test")
            fsync = benchmark.os.fsync

            def sync_and_update_cpu(descriptor):
                fsync(descriptor)
                cpu_stat = monitor.directory / "cpu.stat"
                cpu_stat.write_text(cpu_stat.read_text().replace("usage_usec 0", "usage_usec 900"))

            with (
                patch.object(benchmark, "detect_cgroup", return_value=(monitor, None)),
                patch.object(benchmark.os, "fsync", side_effect=sync_and_update_cpu),
                patch.object(benchmark, "predict", wraps=benchmark.predict) as prediction,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                benchmark.run(args)
            context = prediction.call_args.args[1]
            self.assertEqual(context["cpu_utilization"], 0)
            self.assertEqual(context["recent_throttle_fraction"], 0)
            self.assertGreaterEqual(context["cpu_window_us"], 100000)
            with (args.output / "baseline.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["codec"], "lz4")
            self.assertEqual(row["verified"], "True")
            self.assertEqual(row["cgroup_usage_usec"], "900")

"""Sample recent cgroup activity before each compression decision."""

from collections import deque
from contextlib import ExitStack, contextmanager
import subprocess
import sys
from threading import Event, Thread
import time


def cpu_features(elapsed_us, counters, quota_fraction):
    """Convert interval counters into fractions of the CPU budget and periods."""
    if elapsed_us <= 0 or quota_fraction <= 0:
        raise ValueError("CPU features require positive elapsed time and quota")
    periods = counters["nr_periods"]
    throttled = counters["nr_throttled"]
    if throttled > periods:
        raise ValueError("More throttled periods than counted periods")
    return {
        # A window crossing a quota boundary can contain more than one allotment.
        "cpu_utilization": min(1.0, counters["usage_usec"] / (elapsed_us * quota_fraction)),
        "recent_throttle_fraction": throttled / periods if periods else 0.0,
        "cpu_window_us": elapsed_us,
    }


class CPUHistory:
    def __init__(self, monitor):
        self.monitor = monitor
        self.period_us = monitor.initial_limits["period_us"]
        self.samples = deque(maxlen=16)
        self.stop = Event()
        self.error = None
        self.thread = Thread(target=self.sample, daemon=True)

    def snapshot(self):
        counters = self.monitor.snapshot()
        return time.perf_counter_ns(), counters

    def __enter__(self):
        self.samples.append(self.snapshot())
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def sample(self):
        try:
            while not self.stop.wait(self.period_us / 4e6):
                self.samples.append(self.snapshot())
        except (OSError, ValueError) as error:
            self.error = error

    def context(self):
        if self.error is not None:
            raise ValueError("CPU history sampling failed") from self.error
        previous = self.samples.copy()
        end, counters = self.snapshot()
        for start, older in reversed(previous):
            elapsed = (end - start) / 1000
            if elapsed >= self.period_us:
                return cpu_features(
                    elapsed, self.monitor.delta(older, counters),
                    self.monitor.initial_limits["quota_fraction"],
                )
        raise ValueError("No complete pre-decision CPU window")


@contextmanager
def observe_cpu(monitor, sample, contend):
    with ExitStack() as stack:
        if contend:
            # The peer inherits the exact same CPU quota as the benchmark.
            worker = stack.enter_context(subprocess.Popen([sys.executable, "-c", "while True: pass"]))
            stack.callback(worker.terminate)
        history = stack.enter_context(CPUHistory(monitor)) if sample else None
        if sample or contend:
            time.sleep(monitor.initial_limits["period_us"] / 1e6)
        yield history

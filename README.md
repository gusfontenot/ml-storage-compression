# ML storage compression

Compare no compression, LZ4, Zstandard, and an ML selector that chooses a codec for each chunk.

## Quick start

From the repository root, set up the Python 3.12 environment once and run the full experiment suite.

python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
bash scripts/run_experiments.sh all

Live runs require Linux with cgroups v2 and a working systemd user session. On WSL, enable systemd first. The full suite downloads several gigabytes and can take over an hour.

## Run one group

| Command | What it runs |
|---|---|
| `bash scripts/run_experiments.sh checks` | Demo, unit tests, and saved-results checks. Runs without systemd. |
| `bash scripts/run_experiments.sh synthetic` | Live pilot, CPU-feature and training-coverage comparisons, seed checks, and sustained write verification. |
| `bash scripts/run_experiments.sh real-world` | NapierOne, Silesia, and Enron, including mixed training. |

The runner prints the new results directory under `artifacts/`. Use `bash scripts/run_experiments.sh --help` to choose an output directory or run NapierOne and the external comparisons separately.

For individual commands and benchmark settings, see the [reproduction guide](docs/REPRODUCE.md), [NapierOne guide](docs/NAPIERONE.md), and [Silesia and Enron guide](docs/GENERALIZATION.md).

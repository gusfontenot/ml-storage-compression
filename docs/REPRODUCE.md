# Reproduce the experiments

Follow this guide to set up the project, reproduce the synthetic and real-world
benchmarks, or [verify the saved validation results](#check-the-saved-validation-results).

## Set up once

Run commands from the repository root. You need Git, Python 3.12, and venv
support. If you already have the repo and a working `.venv`, skip setup.

```bash
git clone https://github.com/gusfontenot/ml-storage-compression.git
cd ml-storage-compression
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

On Ubuntu, install missing prerequisites with
`sudo apt install git python3-venv`.

## Compare the pilot with the runtime CPU model

This is a live benchmark. Run it on Linux with a working systemd user session
and a cgroup v2 CPU controller. On WSL, enable systemd in the Ubuntu distro.

```bash
.venv/bin/python -m benchmarks.compare_cpu_features --output artifacts/cpu_features_01
```

- The command collects data, trains both models, and compares them with fixed
  codecs on held-out `mix_3072`. It uses 25% and 50% CPU quotas and a 2 ms budget.
- Open `artifacts/cpu_features_01/results.json` for the results. The same folder
  contains both models and the raw benchmark CSVs.
- Choose a new output folder each time. Live timings vary by machine and run.

See the [recorded CPU-feature results](../experiments/README.md#06--test-recent-cpu-activity-as-a-model-input).

## Check training seeds

After collecting the CPU-feature data above, run:

```bash
.venv/bin/python -m examples.compare_seeds artifacts/cpu_features_01/development.csv
```

- Trains both models with seeds 42, 0, 1, 7, and 99 on the same data and workload split.
- Saves models, prediction errors, codec choices, and replay results in a new `artifacts/seeds_*` folder.
- Takes a few seconds. This checks training seeds; it does not repeat live writes or generate new input data.
- The normal training command also accepts `--seed`; its default remains 42.

## Collect broader training coverage

```bash
.venv/bin/python -m benchmarks.collect_coverage --output artifacts/coverage_01
```

- Uses the same Linux/systemd setup as the CPU-feature comparison.
- Tests 64 KiB, 256 KiB, and 1 MiB chunks; 25%, 50%, and 100% quotas; and 20 ms and 100 ms periods.
- Collects four rounds per setting, with CPU contention in two rounds. Shuffles configuration order with seed 42.
- Produces 13,824 measurements across eight workloads. Holds out all `mix_3072` decisions and excludes `mix_1536`.
- Trains four models with the same tree settings: pilot and full models on the original configuration subset, then pilot and full models on all configurations.
- `comparison.json` compares both training coverages on the same validation examples. `original_settings` uses the earlier chunk size, quotas, and period; `all_settings` includes the wider range.
- Results are offline replay. Raw CSVs include timing phases and readback checks. Live timings vary by machine.
- Use a fresh output folder. Collection takes several minutes.

Check the saved coverage results without collecting new data:

```bash
.venv/bin/python -m examples.reproduce_coverage data/training_coverage_01
```

Expect `Saved coverage results: matched`. This retrains all four models on the saved data and checks both validation comparisons. Prediction timing can vary.

Run the saved coverage models live:

```bash
.venv/bin/python -m benchmarks.test_coverage_live --output artifacts/coverage_live_01
```

- Loads the four saved models in `data/training_coverage_01` and verifies their hashes. Does not retrain them.
- Regenerates and checks the held-out inputs against the collection hashes.
- Compares all four models with no compression, LZ4, and Zstd across the 18 size/quota/period settings, with normal and contended rounds.
- Runs 4,032 writes. Saves `live.csv`, `manifest.json`, and `results.json`, including results for the original settings and each chunk size.
- Uses the same Linux/systemd setup. Choose a fresh output folder; live timings vary.

## Check the saved validation results

This check uses the CSV already in the repo and runs without CPU quotas.

```bash
.venv/bin/python -m examples.reproduce_results
```

Expect `Saved results: matched`. The check writes a new
`artifacts/reproduce_*` folder.

## Repeat the original pilot runs

These live commands use the same Linux and CPU quota setup as the CPU-feature
comparison.

### Check the pilot live

```bash
.venv/bin/python -m examples.reproduce_live
```

Expect 128 verified writes across four policies and both quotas. Look for a new
`artifacts/live_*` folder.

### Collect fresh data and retrain the pilot

Run these commands in order. Collection should produce 2,160 codec measurements
and mark `collection.json` as complete. Training uses `development.csv` and
holds out `mix_3072` for validation with a 1 ms budget. Keep `test.csv` reserved
for final testing.

```bash
.venv/bin/python benchmarks/collect_pilot.py --expanded --output artifacts/repeat_01

.venv/bin/python -m compression_ml.selector artifacts/repeat_01/development.csv \
  --feature-set pilot --holdout-workload mix_3072 --role validation \
  --budget-us 1000 --output artifacts/repeat_model_01 \
  --log artifacts/repeat_model_01/runs.csv
```

Use fresh output folders for another run and update both commands to match.
See the [pilot guide](PILOT.md) to benchmark a saved model live.

## Run the sustained NapierOne benchmark

See the [NapierOne guide](NAPIERONE.md) to prepare the public real-world subset,
calibrate throughput, and run each policy for at least 60 seconds on held-out data.

See the [external corpus guide](GENERALIZATION.md) to test the saved model on
Silesia and Enron and repeat the mixed-training holdout comparison.

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

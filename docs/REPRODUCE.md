# Reproduce the experiments

Use [the CPU-feature comparison](#compare-the-pilot-with-the-runtime-cpu-model)
to repeat the new experiment. Use [the saved-results check](#check-the-saved-validation-results)
to verify the earlier results without collecting new measurements.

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

Use a checkout that includes the CPU-feature changes. To run them from the
feature branch, fetch it with `git fetch origin` and switch with
`git switch runtime-cpu-model-comparison`.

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

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

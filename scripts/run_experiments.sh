#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_experiments.sh <group> [output-directory]

  checks          Run the demo, unit tests, and saved-results checks.
  synthetic       Run the live synthetic benchmark suite.
  napierone       Prepare NapierOne and run its pilot and sustained comparison.
  generalization  Run Silesia, Enron, and mixed training using NapierOne output.
  real-world      Run NapierOne followed by Silesia and Enron.
  all             Run checks, synthetic benchmarks, and real-world benchmarks.

Use the same output directory for napierone and generalization when running
them separately. By default, the runner creates a directory under artifacts/.
EOF
}

group=${1:---help}
case "$group" in
  -h|--help) usage; exit 0 ;;
  checks|synthetic|napierone|generalization|real-world|all) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then
  usage >&2
  exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  printf 'Set up .venv first. See README.md.\n' >&2
  exit 1
fi
if [[ "$group" == generalization && $# -lt 2 ]]; then
  printf 'Pass the output directory from the napierone run.\n' >&2
  exit 2
fi
if (( $# == 2 )); then
  mkdir -p -- "$2"
  output=$(cd -- "$2" && pwd)
else
  mkdir -p "$root/artifacts"
  output=$(mktemp -d "$root/artifacts/reproduction.XXXXXX")
fi

cd -- "$root"
printf 'Experiment output: %s\n' "$output"

checks() {
  mkdir -- "$output/demo"
  "$python" - "$output/demo/input.csv" <<'PY'
from pathlib import Path
import sys

from examples.make_demo_data import generate

generate(Path(sys.argv[1]))
PY
  "$python" -m compression_ml.selector "$output/demo/input.csv" \
    --budget-us 1000 --output "$output/demo/model" --log "$output/demo/runs.csv"
  "$python" -m unittest discover -s tests
  "$python" -m examples.reproduce_results
  "$python" -m examples.reproduce_coverage data/training_coverage_01
}

synthetic() {
  "$python" -m examples.reproduce_live
  "$python" -m benchmarks.collect_pilot --expanded --output "$output/synthetic_data"
  "$python" -m compression_ml.selector "$output/synthetic_data/development.csv" \
    --feature-set pilot --holdout-workload mix_3072 --role validation \
    --budget-us 1000 --output "$output/synthetic_model" --log "$output/synthetic_runs.csv"

  local quota policy
  local -a options
  for quota in 25 50; do
    for policy in none lz4 zstd ml; do
      options=()
      if [[ "$policy" == ml ]]; then
        options=(--model "$output/synthetic_model/model.json" --budget-us 2000)
      fi
      systemd-run --user --wait --pipe --collect \
        -p "CPUQuota=${quota}%" -p CPUQuotaPeriodSec=100ms \
        "$python" "$root/benchmarks/collect_measurements.py" \
        "$output/synthetic_data/mix_1536.bin" --codec "$policy" "${options[@]}" \
        --chunk-bytes 1048576 --repeats 5 --workload-id mix_1536 --require-cgroup \
        --output "$output/synthetic_test_q${quota}_${policy}"
    done
  done

  "$python" -m benchmarks.compare_cpu_features --output "$output/cpu_features"
  "$python" -m examples.compare_seeds "$output/cpu_features/development.csv" \
    --output "$output/seeds"
  "$python" -m benchmarks.collect_coverage --output "$output/coverage"
  "$python" -m benchmarks.test_coverage_live --directory "$output/coverage" \
    --output "$output/coverage_live"
  sustained_write_check
}

sustained_write_check() {
  "$python" - "$output/sustained.bin" <<'PY'
from pathlib import Path
from random import Random
import sys

rng = Random(42)
zeros = bytes(2**20)
with Path(sys.argv[1]).open("xb") as stream:
    for _ in range(128):
        stream.write(zeros)
        stream.write(rng.randbytes(len(zeros)))
PY
  systemd-run --user --wait --pipe --collect \
    -p CPUQuota=25% -p CPUQuotaPeriodSec=100ms \
    "$python" "$root/benchmarks/collect_measurements.py" "$output/sustained.bin" \
    --codec ml --model "$output/cpu_features/full_model.json" \
    --budget-us 2000 --chunk-bytes 1048576 --repeats 140 --require-cgroup \
    --output "$output/sustained"
}

napierone() {
  "$python" -m benchmarks.prepare_napierone pilot --output "$output/napierone_pilot_data"
  "$python" -m benchmarks.run_napierone pilot \
    --dataset "$output/napierone_pilot_data" --output "$output/napierone_pilot"
  "$python" -m benchmarks.prepare_napierone scale --output "$output/napierone_data"
  "$python" -m benchmarks.run_napierone run \
    --dataset "$output/napierone_data" --calibration "$output/napierone_pilot/summary.json" \
    --output "$output/napierone"
}

download() {
  if [[ -f "$2" ]]; then
    return
  fi
  local partial
  partial=$(mktemp "$2.XXXXXX")
  if curl --fail --location "$1" --output "$partial"; then
    mv -- "$partial" "$2"
  else
    rm -- "$partial"
    return 1
  fi
}

generalization() {
  if [[ ! -f "$output/napierone/summary.json" ]]; then
    printf 'Run napierone with this output directory first: %s\n' "$output" >&2
    return 1
  fi
  local cache="$root/artifacts/generalization_downloads"
  mkdir -p "$cache"
  download 'https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip' "$cache/silesia.zip"
  download 'https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz' \
    "$cache/enron_mail_20150507.tar.gz"

  "$python" -m benchmarks.prepare_generalization silesia \
    --archive "$cache/silesia.zip" --napier-data "$output/napierone_data" \
    --output "$output/silesia_data"
  "$python" -m benchmarks.prepare_generalization enron \
    --archive "$cache/enron_mail_20150507.tar.gz" --napier-data "$output/napierone_data" \
    --silesia "$output/silesia_data" --output "$output/enron_data"
  "$python" -m benchmarks.run_generalization frozen --name silesia \
    --dataset "$output/silesia_data" --napier-run "$output/napierone" --output "$output/silesia"
  "$python" -m benchmarks.run_generalization frozen --name enron \
    --dataset "$output/enron_data" --napier-run "$output/napierone" --output "$output/enron"
  "$python" -m benchmarks.run_generalization mixed --name enron \
    --dataset "$output/enron_data" --napier-run "$output/napierone" \
    --silesia "$output/silesia_data" --enron-frozen "$output/enron" --output "$output/mixed"
  "$python" -m benchmarks.report_generalization \
    --napier "$output/napierone" --silesia "$output/silesia" --enron "$output/enron" \
    --mixed "$output/mixed" --output "$output/generalization_report.json"
}

case "$group" in
  checks) checks ;;
  synthetic) synthetic ;;
  napierone) napierone ;;
  generalization) generalization ;;
  real-world) napierone; generalization ;;
  all) checks; synthetic; napierone; generalization ;;
esac

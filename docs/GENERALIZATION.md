# Silesia and Enron benchmarks

After [NapierOne](NAPIERONE.md), use the same output directory:

```bash
bash scripts/run_experiments.sh generalization artifacts/real_world_01
```

The runner tests the saved NapierOne model on Silesia and Enron, then trains a
second model on NapierOne and Silesia and evaluates it on held-out Enron. The
comparison is saved to `artifacts/real_world_01/generalization_report.json`.

Fixed LZ4 was faster than the original selector on both external datasets, with
similar storage savings. Mixed training raised throughput on Enron by 21% and
reduced tail latency, while savings fell from 54.73% to 42.55%.

<details>
<summary>Datasets and benchmark settings</summary>

The inputs contain 211.94 MB from Silesia's 12-file corpus and 1.42 GB from
517,401 CMU Enron messages. The run preserves message bytes and archive order.
SHA-256 checks found zero matching files or aligned chunks across the corpora
checked, including regular files inside Silesia's Mozilla and Samba tar streams.
These checks detect exact duplicates in the inspected material.
[Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) and [CMU Enron Email Dataset](https://www.cs.cmu.edu/~enron/)

The benchmarks use 1 MiB chunks, a 25% CPU quota, a 100 ms period, and a 2 ms
latency budget. Each external comparison uses three rounds of at least 60
seconds per policy, with equal bytes within a round. Mixed training adds four
passes of Silesia codec measurements, keeps the original NapierOne validation
data and tree settings, and reserves Enron for testing. It reuses the fixed
Enron baselines where byte counts match.

Throughput includes the entire workload, including readback and cleanup.
Median and p95 latency run from feature collection through the synchronized
write. Prediction error is reported as mean absolute error. The chosen-codec
comparison uses actual outcomes from the same model run. Matched fixed-codec
comparisons use the same chunks measured in separate runs.

</details>

<details>
<summary>Full policy results and prediction accuracy</summary>

## Frozen-model results

The runs used the same WSL2 environment, Python 3.12.3, LZ4 4.4.5, and
Zstandard 0.25.0 as the earlier NapierOne comparison. The 24 qualifying
external runs took 65.14–229.30 seconds and verified all 162,592 writes.
Silesia used 4.87 GB per policy in each of the first two rounds and 7.21 GB
in the third. Enron used 8.53 GB per policy in all three rounds.

| Corpus | Policy | Savings | Whole-workload MiB/s | Median decision latency (ms) | p95 decision latency (ms) |
|---|---|---:|---:|---:|---:|
| NapierOne | No compression | 0.00% | 69.04 | 11.86 | 18.75 |
| NapierOne | LZ4 | 34.78% | 56.89 | 10.74 | 33.82 |
| NapierOne | Zstd | 44.78% | 40.28 | 13.03 | 66.33 |
| NapierOne | Frozen selector | 25.93% | 63.31 | 11.33 | 20.69 |
| Silesia | No compression | 0.00% | 68.65 | 13.85 | 18.66 |
| Silesia | LZ4 | 52.30% | 52.13 | 9.38 | 51.03 |
| Silesia | Zstd | 68.22% | 33.56 | 9.79 | 75.66 |
| Silesia | Frozen selector | 52.84% | 45.47 | 9.54 | 66.06 |
| Enron | No compression | 0.00% | 84.80 | 10.17 | 17.50 |
| Enron | LZ4 | 54.89% | 49.72 | 8.55 | 56.42 |
| Enron | Zstd | 75.44% | 36.25 | 8.60 | 73.78 |
| Enron | Frozen selector | 54.73% | 47.96 | 7.90 | 63.69 |

The savings, throughput, median, and p95 figures are means of the qualifying
rounds. The external corpora were more compressible than the NapierOne test
mix for both fixed codecs. On Silesia the selector gave up throughput and
tail latency for 0.54 percentage points more savings than LZ4. On Enron the
selector gave up throughput, tail latency, and 0.16 percentage points of
savings relative to LZ4. Every frozen external write exceeded the 2 ms budget.

## Prediction accuracy and codec selection

| Test corpus and model | Chosen size MAE (KiB) | Chosen write-latency MAE (ms) | No compression | LZ4 | Zstd |
|---|---:|---:|---:|---:|---:|
| NapierOne, frozen | 65.35 | 4.34 | 37.9% | 56.2% | 5.9% |
| Silesia, frozen | 196.51 | 9.92 | 16.9% | 49.9% | 33.1% |
| Enron, frozen | 226.63 | 8.09 | 5.0% | 82.9% | 12.1% |
| Enron, mixed | 156.34 | 6.18 | 25.9% | 65.9% | 8.2% |

On Enron, the matched fixed-run stored-size MAE fell from 221.42 to 194.59
KiB for LZ4 and from 127.24 to 95.85 KiB for Zstd after mixed training.
Matched write-latency MAE fell from 5.95 to 5.16 ms for no compression,
rose from 8.14 to 8.27 ms for LZ4, and rose from 13.30 to 14.14 ms for Zstd.
The chosen-codec errors also reflect which codecs each model selected.
The matched fixed-run timing comparisons use measurements from separate
processes.

## Mixed training on the Enron holdout

The mixed model fitted 5,109 decisions from NapierOne and Silesia and used
the original NapierOne validation set. Each of the three Enron runs
processed 8.53 GB and took 134.03–149.14 seconds. The verified count across
all 27 external runs was 187,000 writes.

| Enron selector | Savings | Mean MiB/s | MiB/s range | Median decision latency (ms) | p95 decision latency (ms) |
|---|---:|---:|---:|---:|---:|
| Frozen | 54.73% | 47.96 | 46.44–50.82 | 7.90 | 63.69 |
| Mixed | 42.55% | 57.96 | 54.53–60.67 | 8.55 | 48.80 |

Mixed training improved chosen-codec prediction error, whole-workload
throughput, and p95 latency on Enron. It increased median latency and chose
no compression more often, reducing storage savings by 12.2 percentage
points. Every mixed-model write exceeded the 2 ms budget. The same frozen
Enron baselines apply to both models because their byte counts matched.

</details>

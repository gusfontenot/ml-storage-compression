# Benchmark results

## Synthetic tests

- On the held-out `mix_1536` workload, the selector chose LZ4 for every chunk on both test machines and matched fixed LZ4's 61.96% storage savings.
- Adding recent CPU activity improved some latency predictions. In one WSL2 comparison, LZ4's prediction error fell by 19.2%, while fixed LZ4 had lower median decision latency than the full selector at both quotas.
- Broader training reduced the full selector's mean live decision latency from 8.14 to 7.44 ms and increased savings from 11.09% to 12.17%. Fixed LZ4 averaged 6.58 ms and saved 24.45%.
- The sustained synthetic check processed 35 GiB in 122.68 seconds and verified all 35,840 writes.

[Experiment log](../experiments/README.md) · [Training coverage results](../experiments/training_coverage_01.txt) · [Sustained write check](https://github.com/gusfontenot/ml-storage-compression/blob/3ed9cc1/docs/WRITE_VERIFICATION.md#sustained-workload-validation)

## Real-world tests

| Test workload and selector | Selector savings | Selector throughput (MiB/s) | Fixed LZ4 savings | Fixed LZ4 throughput (MiB/s) |
|---|---:|---:|---:|---:|
| NapierOne, original | 25.93% | 63.31 | 34.78% | 56.89 |
| Silesia, original | 52.84% | 45.47 | 52.30% | 52.13 |
| Enron, original | 54.73% | 47.96 | 54.89% | 49.72 |
| Enron, mixed training | 42.55% | 57.96 | 54.89% | 49.72 |

Zstd saved the most space on all three datasets and had the lowest whole-workload throughput. Adding Silesia to training cut the selector's size prediction error on held-out Enron by 31% and increased throughput by 21%. It also used no compression more often, and savings fell by 12.2 percentage points.

[NapierOne results](NAPIERONE.md) · [Silesia and Enron results](GENERALIZATION.md)

## Earlier pilot results

The expanded pilot collected 2,160 codec measurements across nine synthetic workloads on Ubuntu WSL2. The model trained on 560 decisions from seven workloads and validated on 80 decisions from a separate workload. This comparison used 1 MiB chunks, 25% and 50% CPU quotas, and a 100 ms period.

| Policy | Validation savings | Mean write time (ms) |
|---|---:|---:|
| No compression | 0.0% | 12.74 |
| LZ4 | 24.5% | 11.13 |
| Zstd | 24.9% | 16.49 |
| ML selector, offline replay | 24.9% | 16.49 |

The selector chose Zstd for all 80 validation decisions. After retraining, mean absolute size error fell from 256,542 to 131,032 bytes for LZ4 and from 260,818 to 133,962 bytes for Zstd. Write time covers compression through synchronization. Offline replay excludes live selector overhead. The original model also passed all 128 readback checks in a separate live test.

[Validation details](../models/local_v2_validation/evaluation.json) · [Live pilot check](../experiments/local_live_01.json) · [Run history](../experiments/runs.csv)

# Experiments

This log follows the selector from the first pilot through the two-machine
benchmark and the experiment with recent CPU activity.

## 01 — Train the pilot on VM data

- Collected 288 codec measurements across three generated workloads.
- Trained on the random and repetitive workloads and held out the mixed workload.
- Used chunk size, sample entropy, CPU quota, and CPU period as model inputs.
- We scored the pilot's choices using saved measurements (offline replay). It chose no compression for all 32 decisions and missed the 1 ms budget on 8.
- Saved the [pilot model](../models/pilot/model.json) and [evaluation](../models/pilot/evaluation.json).

## 02 — Check the pilot live on Ubuntu

- Ran no compression, LZ4, Zstandard, and the pilot on `local_mixed` at 25% and 50% CPU quotas.
- We read back all 128 writes and verified their contents. All 128 exceeded the provisional 1 ms budget.
- Saved the [live run summary](local_live_01.json).

## 03 — Collect more training data on Ubuntu

- Expanded from three workload levels to nine, from repetitive to random.
- Collected 2,160 codec measurements using 1 MiB chunks, eight chunks per workload, and five passes at each quota. The quotas were 25% and 50% with a 100 ms period.
- Set aside `mix_3072` for validation and `mix_1536` for the final test.
- Saved the [development data](../data/local_ubuntu_expanded_01/development.csv), [final test data](../data/local_ubuntu_expanded_01/test.csv), and [collection settings](../data/local_ubuntu_expanded_01/collection.json).

## 04 — Retrain and validate the selector

- Kept the pilot's four inputs and trained a new tree model on 560 decisions from seven workloads. Validated on all 80 `mix_3072` decisions.
- Compared with the original VM-trained pilot on the same validation data. LZ4's mean size prediction error fell from 256,542 to 131,032 bytes. Zstandard's fell from 260,818 to 133,962 bytes.
- In offline replay, the retrained selector chose Zstandard for all 80 decisions and saved 24.9%. Fixed LZ4 was faster, and all 80 ML writes exceeded the 1 ms budget.
- Saved the [retrained model](../models/local_v2_validation/model.json) and [validation report](../models/local_v2_validation/evaluation.json).

## 05 — Benchmark the retrained model on both machines

- Ran the live `mix_1536` benchmark on Gus's VM and Joel's Ubuntu WSL setup. The commit (`b978922`), input, and retrained model matched across machines.
- Tested no compression, LZ4, Zstandard, and ML. Each policy wrote 40 chunks at each quota (25% and 50%). The CPU period was 100 ms, and the budget was 2 ms.
- Used 1 MiB chunks and five passes. We calculated p95 from the 38th of 40 sorted decision times.
- The model chose LZ4 on all 80 ML writes on each machine and matched fixed LZ4's 61.96% storage savings.
- On Gus's VM, ML missed the 2 ms target on 4 of 80 writes and fixed LZ4 missed it on 0 of 80. On Joel's Ubuntu rerun, both policies missed all 80. All writes passed readback.
- The Ubuntu rerun had lower median latency across all eight tests. The local file `artifacts/ubuntu_final_fewer_apps_20261124_144612/comparison_all_runs.csv` compares both Ubuntu runs with the VM.

## 06 — Test recent CPU activity as a model input

- Trained two trees with the same settings and 448 training decisions. We validated both on the same 64 held-out `mix_3072` decisions and kept `mix_1536` out of this experiment.
- The full model adds two inputs before choosing a codec. CPU utilization shows how much of the recent CPU allowance the group used, capped at 100%. Recent throttling shows how often Linux made the group wait, measured as a share of counted CPU periods. Each sample covers at least one CPU period.
- Ran live tests at 25% and 50% quotas with a 100 ms period and a 2 ms budget. A CPU peer shared the quota in half the rounds.
- LZ4's mean absolute latency prediction error fell from 9.28 to 7.56 ms (18.5% lower).
- The full model compressed 7 of 64 live chunks. It saved 3.83% at the 25% quota and 1.54% at 50%. The pilot left all 64 chunks uncompressed.
- Typical writes took longer with the full model. Median decision latency rose from 5.74 to 7.77 ms at the 25% quota and from 4.39 to 4.97 ms at 50%.
- Both models missed the 2 ms budget on every write. All 320 live writes across the five policies passed readback.
- The run's `results.json` records prediction errors, codec counts, storage savings, latency, and model hashes.

## 07 — Expand training coverage

- Collected 13,824 verified measurements on Ubuntu WSL2. Used 64 KiB, 256 KiB, and 1 MiB chunks; 25%, 50%, and 100% quotas; and 20 ms and 100 ms periods.
- Shuffled configuration order. Used four rounds, with CPU contention in two rounds. Collection took about five minutes.
- Kept tree depth 5, minimum leaf size 2, and seed 42. Compared original coverage (448 training decisions) with expanded coverage (4,032 training decisions) using fresh measurements from the same collection.
- Held out all of `mix_3072`: 64 validation decisions at the original settings and 576 across all settings. Excluded `mix_1536`.
- On the original settings, the full model's mean replayed write time fell from 15.35 to 13.59 ms (11.4% lower). Storage savings were similar: 11.49% before and 11.46% after. Both missed 2 ms on every replayed write.
- Across all settings, the full model's timing prediction MAE fell by 46.7% for no compression, 53.8% for LZ4, and 64.4% for Zstd.
- Better predictions did not consistently improve selection: across all settings, full-model mean replayed write time increased from 7.57 to 8.37 ms, and budget misses increased from 83.9% to 84.9%.
- These are offline replay comparisons, not live benchmarks of the retrained models. Codec labels were measured sequentially and may reflect different CPU states. This does not isolate WSL2 as the cause of write latency.
- Saved the [data and settings](../data/training_coverage_01/collection.json), [four-model comparison](../data/training_coverage_01/comparison.json), and [simple summary](training_coverage_01.txt).

## 08 — Test the coverage models live

- Loaded the four saved coverage models without retraining. Compared them with no compression, LZ4, and Zstd on held-out `mix_3072`.
- Tested all 18 chunk-size/quota/period settings with four rounds, including two with CPU contention. Shuffled configuration blocks and policy order within each block.
- All 4,032 writes passed readback. Recalculated all 2,304 ML choices from the recorded inputs and saved models; every choice matched. Raw CSV summaries and model hashes also matched.
- Across all settings, the expanded full model's average decision time fell from 8.14 to 7.44 ms (8.6% lower). Storage savings increased from 11.09% to 12.17%. Its median increased from 3.90 to 4.07 ms, while p95 decreased from 21.69 to 19.91 ms.
- Fixed LZ4 saved 24.45% with a 6.58 ms average decision time. The expanded full model missed the 2 ms target on all 576 writes; LZ4 missed it on 575 of 576.
- On the original settings, the expanded full model's average decision time fell from 13.12 to 11.50 ms (12.4% lower), but savings fell from 11.12% to 8.41%. Both full models missed 2 ms on all 64 writes in this subset.
- Coverage gave mixed live improvements and did not beat fixed LZ4. These sequential runs still include system timing variability; one run does not establish a repeatable speedup.
- Saved the [live results](../data/training_coverage_01/live_results.json), [raw combined CSV](../data/training_coverage_01/live.csv), and [verification](../data/training_coverage_01/live_audit.json). Individual run logs remain in `artifacts/coverage_live_pc_20261201_01/`.

## Reproduce the experiments

- See the [reproduction guide](../docs/REPRODUCE.md) for setup and commands for the CPU-feature comparison and earlier pilot runs.
- The [run history](runs.csv) records earlier experiments. Generated models, reports, and raw measurements are saved locally under `artifacts/`.

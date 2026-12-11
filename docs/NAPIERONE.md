# NapierOne benchmark

After [setup](../README.md#quick-start), run this from the repository root:

```bash
bash scripts/run_experiments.sh napierone artifacts/real_world_01
```

The runner downloads and verifies the data, uses a small pilot to size the
workload, trains the selector, and compares it with the fixed codecs on
held-out files. The summary is saved to
`artifacts/real_world_01/napierone/summary.json`. Use the same output directory
for the [Silesia and Enron comparison](GENERALIZATION.md).

The selector processed 9.22 GB and verified all 8,796 writes. It finished about
10% sooner than LZ4, with 25.93% storage savings compared with 34.78% for LZ4.

<details>
<summary>Dataset and benchmark settings</summary>

NapierOne is a mixed-file dataset from Edinburgh Napier University. The
benchmark uses TXT, CSV, PDF, DOCX, BMP, JPG, PNG, MP4, and ZIP files. The scaled
profile downloads 4.91 GB of archives and prepares 8.57 GB across 8,098 unique
files. The training, validation, and test streams are 4.51 GB, 0.99 GB, and
3.07 GB. Dataset preparation verifies SHA-256 checksums, removes exact
duplicates, and assigns files by a seeded hash so the splits remain stable.
The manifest records the source archives, member hashes, sizes, and byte
offsets. Chunks can span file boundaries.
[NapierOne AWS registry entry](https://registry.opendata.aws/napierone/)

The pilot prepared 801 files totaling 417 MB. Each policy processed the same
62.3 MB validation stream. The fastest policy reached 102.8 MiB/s, projecting
6.47 GB for 60 seconds and 8.08 GB for 75 seconds.

The sustained run uses 1 MiB chunks, a 25% CPU quota, a 100 ms period, and a
2 ms latency budget. All four policies process the same test stream for the
same number of passes. The runner increases the pass count for every policy
when a run takes under 60 seconds. Raw CSVs and metadata record each attempt.
[Original sustained workload report](https://github.com/gusfontenot/ml-storage-compression/blob/3ed9cc1/docs/WRITE_VERIFICATION.md#sustained-workload-validation)

</details>

<details>
<summary>Full policy results</summary>

## Recorded results

The first comparison qualified with three passes through the 3,073,479,574-byte
test stream. Each policy processed 9,220,438,722 bytes and passed readback on all
8,796 writes. The raw CSVs agree on chunk order, chunk sizes, and sampled entropy.

| Policy | Elapsed time (s) | Whole-workload throughput (MiB/s) | Storage savings | Writes over 2 ms |
|---|---:|---:|---:|---:|
| No compression | 127.37 | 69.04 | 0.00% | 8,796 |
| LZ4 | 154.56 | 56.89 | 34.78% | 8,790 |
| Zstd | 218.32 | 40.28 | 44.78% | 8,793 |
| Runtime CPU selector | 138.89 | 63.31 | 25.93% | 8,796 |

The selector finished about 10% sooner than LZ4 and saved 8.85 percentage
points less storage. These measurements come from one sequential comparison
using repeated passes over the same held-out files. About 48% of the unique
test bytes are TXT, so the results reflect this file mix and the local system.

</details>

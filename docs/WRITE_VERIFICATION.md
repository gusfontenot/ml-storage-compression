# Write Verification and Sustained Workload Validation

## Write Completion

Each compression method writes its encoded output to a file, flushes the Python file buffer, and calls `os.fsync()` before the write latency timer stops. This ensures that the measured latency includes synchronization as reported by the operating system.

## Data Integrity

Following synchronization, the benchmark reads the output file and decompresses its contents when applicable. The recovered bytes are compared directly against the original input. If verification fails, the benchmark raises an exception and marks the experiment as failed.

Readback and decompression are excluded from individual write latency measurements but are included in the whole-workload execution time.

## Additional Automated Tests

Seven additional automated tests were implemented to verify:

- Write synchronization across all three compression methods.
- Detection of incorrect uncompressed output.
- Detection of incorrect decompressed output.
- Handling of synchronization failures.
- Inclusion of synchronization time in measured latency.
- Failed experiment status following synchronization errors.
- Multiple-chunk processing, partial final chunks, and whole-workload throughput.

All 23 project tests passed.

## Whole-Workload Throughput

An additional throughput metric, `run_throughput_mib_s`, was implemented. This metric divides the cumulative input processed by the total experimental runtime, including input reads, feature collection, model inference, compression, synchronized writes, verification, logging, and per-trial cleanup.

## Sustained Workload Validation

A reproducible 256 MiB synthetic dataset containing alternating compressible and incompressible chunks was processed 140 times using the full ML selector.

The experiment was conducted in an Ubuntu ARM64 virtual machine using Linux cgroups v2.

| Parameter | Result |
|---|---:|
| CPU quota | 25% |
| Enforcement period | 100 ms |
| Chunk size | 1 MiB |
| Latency budget | 2 ms |
| Cumulative input | 35 GiB |
| Cumulative encoded output | 17.908 GiB |
| Total chunk writes | 35,840 |
| Verified chunk writes | 35,840 |
| Verification failures | 0 |
| Runtime | 122.678 seconds |
| Storage savings | 48.835% |
| Whole-workload throughput | 292.147 MiB/s |
| Decision throughput | 533.936 MiB/s |
| Latency budget miss rate | 2.101% |

## Limitations

This experiment was intended to validate sustained operation and write correctness rather than establish comparative compression performance. The workload consisted of repeated synthetic data, and execution occurred within a virtualized environment.

Synchronization establishes OS-reported file synchronization, not independently verified physical storage durability. Encoded chunks are removed following verification, so cumulative encoded output represents the sum of individual encoded chunk sizes rather than a retained compressed dataset.

Additional experiments using larger real-world datasets are required to evaluate selector performance and generalizability.

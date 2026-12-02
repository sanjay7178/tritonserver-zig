# Scheduler GPU benchmarks

On November 11, 2026, the Zig scheduler ran two synthetic dense workloads on
an RTX 4050 Laptop GPU with 6,141 MiB VRAM, NVIDIA driver 595.104.02, CUDA 12,
cuBLAS 12, and ONNX Runtime 1.23.2. The Zig binaries used ReleaseFast. The
[scheduler guide](../../scheduler.md#optional-gpu-experiments) includes the
model definitions and commands to reproduce these runs.

| Workload and raw report | Concurrent clients | Batch limit | Baseline samples/s | Batched samples/s | Ratio | Batched GPU utilization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ONNX dense](onnx-batch8.json) | 16 | 8 | 138.62 | 1,077.39 | 7.77× | 92.97% |
| [ONNX dense](onnx-batch32.json) | 64 | 32 | 148.82 | 3,431.90 | 23.06× | 73.77% |
| [cuBLAS dense](cublas-batch8.json) | 16 | 8 | 158.30 | 1,249.75 | 7.89× | 97.16% |

Each row compares two runs on the same model with one scheduler worker and
one model instance. The baseline dispatched one sample immediately. The batched
run waited up to 5 ms to fill a batch. Each case had three seconds of warmup
and 15 seconds of measurement. Throughput includes the time spent draining final
requests. GPU polling covered the 15-second measurement interval. The
[run summary](summary.json) records the full settings and the exclusion of an
initial timing from a different build.

The baseline ran first in every pair. Clocks and temperature were uncontrolled,
with one reading of 87 °C during the cuBLAS experiment. Desktop graphics shared
the GPU, which averaged [23.3% utilization before the run](desktop-baseline.json).
The batch-32 ONNX run used four times as many clients as the batch-eight run,
so both client concurrency and batch size affect the comparison.

## GPU execution and output checks

The [ONNX verification](cuda-verification.json) disabled CPU fallback and TF32.
Its [kernel trace](gpu-kernel-evidence.json) recorded four MatMul and four ReLU
operations on the CUDA provider during a single-sample initialization check.
The trace durations are separate from the warm throughput runs. The
[cuBLAS reference check](cuda-cublas-check.json) verifies a matrix multiply
against a known output.

The [ONNX](onnx-scheduler-correctness.log) and [cuBLAS](cublas-scheduler-correctness.log)
correctness logs cover a single sample, eight distinct single-sample requests
combined into a batch, and three requests of sizes 1, 3 and 4. They check the
shape and values returned to each caller after the scheduler splits the result.

Generated weights, full profiles and local logs go in
`.zig-cache/gpu-experiment/`. The archived trace omits host paths and process
metadata.

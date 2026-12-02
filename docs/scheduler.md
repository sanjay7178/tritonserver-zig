# Software batching and scheduling

The scheduler sits above the embedded Triton C API. Concurrent callers submit
small requests to a bounded queue; worker threads combine compatible inputs
along the leading batch dimension, send one inference request to Triton, and
split its output into independently owned responses. Coalescing requires a
batching model that returns one output sample for each input sample. Nonbatching
models can use the worker queue with a batch cap of 1 and are dispatched alone.

## Upstream comparison

Admitted models disable native aggregation. Triton handles dispatch and backend
execution after the Zig scheduler submits a batch through the C API.

| Zig symbols | Upstream reference and relationship |
| --- | --- |
| `Scheduler.init`, `WireConfig.scheduling` | Model eligibility and version selection are project policy. Compare `DynamicBatchScheduler::Create` and the model config returned by the [C API][core-api]. |
| `Scheduler.submit`, `State.enter/leave/reserve` | Bounded admission is project policy. Compare `DynamicBatchScheduler::Enqueue` and `PriorityQueue::Enqueue`. |
| `State.append`, `compatible`, `State.dispatch` | Shape/output grouping and oldest-arrival deadlines are project policy. Compare `DynamicBatchScheduler::GetDynamicBatch/BatcherThread` and `RequiredEqualInputs`. |
| `MpscQueue.push/take`, `Wake`, `sync.now` | The CAS stack, list reversal, and Linux eventfd/ppoll wakeups are project code. |
| `State.execute`, `addInputWith` | Zig composes fixed-width CPU inputs in request storage and submits them through the [C API][core-api]. |
| `response.clone/sliceBatch`, `ScheduledInference.wait/deinit`, `Scheduler.shutdown/deinit` | Owned result splitting and shutdown draining are project code. Compare output slicing in [BackendOutputResponder][output-responder] and the native response/release callbacks in the [C API][core-api]. |

The Zig layer exposes its own grouping rules. Native preferred batch sizes,
priority levels, request deadlines, cancellation and response ordering
policies are outside its API. Compare [DynamicBatchScheduler][core-scheduler]
and [scheduler utilities][core-utils] at the pin. The native-batching rejection,
mixed dimensions, output selection, and shutdown tests exercise the boundary.

[core-api]: https://github.com/triton-inference-server/core/blob/eaff04d5d77eb1c32e98c573c90fb78b363c88c0/include/triton/core/tritonserver.h
[core-scheduler]: https://github.com/triton-inference-server/core/blob/eaff04d5d77eb1c32e98c573c90fb78b363c88c0/src/dynamic_batch_scheduler.cc
[core-utils]: https://github.com/triton-inference-server/core/blob/eaff04d5d77eb1c32e98c573c90fb78b363c88c0/src/scheduler_utils.cc
[output-responder]: https://github.com/triton-inference-server/backend/blob/efad1152ed836d336bb04cc4095ffe026e780bb7/src/backend_output_responder.cc

## Run the CPU demonstration

```sh
just scheduler-demo
just scheduler-bench --duration-seconds 1 --warmup-seconds 0
```

The demonstration uses `tests/fixtures/scheduler_models/phase4_fixed`, the
test-only `phase4_batch` backend, and the existing CPU Triton runtime. It submits
16 distinguishable `INT32[1,4]` jobs before collecting their results. Every
`OUT0` must match its caller's input; `BATCH_INFO` reports the backend execution
ID, combined sample count, and number of native requests in that execution.
The demo also checks the scheduler's largest dispatched batch is greater than
one. This verifies actual coalescing rather than merely concurrent native calls.

`phase4_dynamic` accepts variable nonbatch dimensions for compatibility tests;
`phase4_nonbatch` and `phase4_malformed` exercise nonbatching behavior and
malformed output handling. These are test fixtures, not production models.

## API and ownership

```zig
const t = @import("tritonserver_zig");

var scheduler = try t.Scheduler.init(allocator, io, &server, "my_model", 1, .{
    .max_batch_size = 8,
    .max_wait_us = 5_000,
    .worker_count = 2,
    .queue_capacity = 1024,
});
defer scheduler.deinit();

const input = try t.InputTensor.fromSlice(i32, "IN0", &.{ 1, 4 }, &.{ 1, 2, 3, 4 });
var future = try scheduler.submit(allocator, &.{input}, .{ .outputs = &.{"OUT0"} });
defer future.deinit();
var response = try future.wait();
defer response.deinit();
const values = try (try response.output("OUT0")).asSlice(i32);
_ = values;

// Stop accepting work, finish accepted work, and join worker threads.
scheduler.shutdown();
const statistics = scheduler.stats();
_ = statistics;
```

`InputTensor` is a borrowed view. `submit` validates and copies names, shapes
and data before returning. It is safe to reuse the caller's input buffer after
a successful submission. The worker fills the aggregate buffers directly in
the native request's Zig arena. The request retains them through both response
FINAL and request RELEASE_ALL. A submitted handle owns its completion state; call
`deinit` even if `wait` fails. A successful `wait` transfers an independently
owned `InferenceResponse` to the caller. Release that response separately.
`wait` is single-use. A future remains usable after scheduler shutdown or
deinitialization. Deinitializing an unfinished future waits for its accepted
work; it does not cancel that work. Do not copy owning handles and free both
copies.

Keep the `Server` at a stable address and alive until `scheduler.shutdown()`
returns. Do not poll, stop or delete the server concurrently with scheduler
work. Shut down and deinitialize the scheduler before deleting the server.
`Server.on_error` can run concurrently on worker threads and must be thread-safe.
The `io: std.Io` supplied at initialization is also borrowed until shutdown
returns: worker threads pass it to native inference completion. Use a backend
supporting synchronization on native threads, such as `std.Io.Threaded`.

The scheduler always uses `std.heap.c_allocator` for its internal cross-thread
storage. The allocator passed to `submit` is used only by its single waiting
thread when cloning the returned response. Separate allocators per waiter are
valid; an allocator shared by concurrent waiters must be thread-safe. The
allocator passed to scheduler initialization owns the scheduler state and model
snapshot. The benchmark uses `std.heap.c_allocator` throughout. Treat the
scheduler as a shared owner and avoid overlapping `deinit` with caller operations.

The model name and version belong to the scheduler. `max_batch_size = null`
uses the model's configured batch limit. An explicit cap must fit that limit.
Version `-1` selects the highest READY version at initialization and pins it for
the scheduler's lifetime. Poll/reload the repository after shutting it down.
The scheduler validates concrete shapes and fixed-width datatypes against model
metadata. Compatible jobs have matching tensor names, datatypes, nonbatch
dimensions and output selection. Incompatible inputs are not concatenated.
`max_wait_us` bounds how long an incomplete batch waits for compatible work;
a full batch can dispatch immediately. It is a queue batching delay, not an
end-to-end latency deadline or a cancellation timeout.
Zero wait dispatches each submission immediately without collecting a window.

Queue capacity limits accepted queued and executing logical requests; completed
responses retained by callers do not consume that capacity. Submission can fail
immediately when the queue is full or shutdown has begun. Submitted work reports native
inference errors through `wait`. Unsupported configurations and invalid output
shapes fail explicitly rather than yielding partial or misrouted tensors.

The supported scope is fixed-width CPU input/output buffers and ordinary
one-to-one models, with a leading batch dimension for coalescing. GPU models may consume these
host buffers through Triton's backend, but device-resident tensors, ragged
batching, sequence batching, decoupled responses and variable-length `BYTES`
tensors are outside this implementation. Models with native dynamic batching
enabled are rejected, so there is a single batching owner.
Shape tensors, optional inputs, generated batch inputs/outputs and batching
models without inputs are also rejected because ordinary concatenation cannot
preserve their semantics.

## Benchmark comparison

```sh
just scheduler-bench
```

The benchmark builds in ReleaseFast and compares two cases against the same
live server and workload, with the same number of workers and closed-loop
clients:

| Setting | Baseline | Batched default |
| --- | --- | --- |
| Maximum batch samples | 1 | 8 |
| Batch wait | 0 microseconds | 5,000 microseconds |
| Worker threads | 2 | 2 |
| Concurrent clients | 32 | 32 |
| Warmup per case | 2 seconds | 2 seconds |
| Measurement per case | 10 seconds | 10 seconds |

Each client has at most one outstanding request and submits again after its
previous response completes. Both cases use one-sample logical requests. A
shared start gate excludes thread creation from measurement; the elapsed time
includes draining the final in-flight requests. Warmup requests are excluded
from measured counters and latency samples. The baseline runs first; repeated
runs and alternating order in an external harness help assess thermal and
ordering effects for serious performance comparisons.

The benchmark writes JSON to stdout and logs to stderr. Both cases use the Zig
scheduler (`implementation: "zig_scheduler"`, `comparison: "batch1_vs_batched"`).
The report gives completed requests and samples, samples per second, dispatch
count, mean batch size and the ratio of batched to baseline throughput.
End-to-end p50/p95/p99 uses nearest-rank percentiles and includes submission,
copies, queueing, inference and response creation. Mean queue latency covers only enqueue through dispatch
to a worker. All latencies are in microseconds.

A small CPU pass-through model may spend more time copying and waiting for a
batch than it saves in inference. CI checks successful execution and results.
If you compare against native batching, record native compiler and optimization
flags. The fixture scripts compile C++ separately from the ReleaseFast Zig code.

Options use separate arguments:

```text
--model-repository PATH    --backend-directory PATH
--model NAME               --version 1
--duration-seconds 10      --warmup-seconds 2
--concurrency 32           --workers 2
--max-batch-size 8         --max-wait-us 5000
--workload workload.json   --gpu-index 0
```

The default workload is `IN0: INT32[1,4] = [1,2,3,4]`, requesting `OUT0`.
Use a workload file to benchmark another model:

```json
{
  "inputs": [
    {"name": "IN0", "datatype": "FP32", "shape": [1, 4], "data": [1, 2, 3, 4]}
  ],
  "outputs": ["OUT0"]
}
```

Shapes must be fully concrete, positive and include a leading batch dimension
of 1; `data` is a flat row-major JSON array matching the entire tensor shape.
Multiple inputs are supported. Accepted datatype names are `BOOL`, `UINT8`,
`UINT16`, `UINT32`, `UINT64`, `INT8`, `INT16`, `INT32`, `INT64`, `FP16`, `FP32`
and `FP64`; values must fit their datatype. Boolean data uses JSON booleans.
`BYTES` and `BF16` workload encoding are unsupported and fail explicitly.
An empty `outputs` array requests the model's ordinary complete output set.
The file size is limited to 16 MiB. Models and requested output names still
undergo scheduler validation.

## Measure a GPU workload

Use a compatible GPU backend, a batched model repository and a representative
workload. Native `KIND_GPU` models require a GPU-enabled Triton core. Alternatively,
a `KIND_CPU` Python/custom backend can transport host tensors and explicitly run
CUDA internally, as the optional experiments below do. The CPU pass-through
fixture does not exercise a GPU. The build accepts
`-Dtriton-prefix=/path/to/triton/install` to select an external installation.
For example, build and install the executables against that installation, then
run the benchmark:

```sh
zig build -Doptimize=ReleaseFast -Dtriton-prefix=/path/to/triton/install
./zig-out/bin/scheduler-bench \
  --model-repository /path/to/gpu-models \
  --backend-directory /path/to/triton/backends \
  --model my_model --version 1 --workload workload.json \
  --duration-seconds 30 --warmup-seconds 5 --gpu-index 0
```

`--gpu-index` samples the selected device with `nvidia-smi` about every 200 ms.
The report includes the arithmetic mean and sample count. A failed query or a
three-second command timeout ends the run. With sampling disabled, the GPU
fields are null.

GPU utilization measures the fraction of each hardware sampling window during
which a kernel ran anywhere on the device. The windows span roughly one-sixth
of a second to one second, so successive polls may overlap and can include
desktop or other processes. Isolate the device where possible, confirm model
placement with a backend profile, and check outputs against a reference.
[NVIDIA utilization definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization)

For each model, compare samples/s and end-to-end latency at matched worker and
client counts. `observed_gpu_thresholds_met` is true when the throughput ratio
exceeds 1 and mean batched device utilization exceeds 80%. The underlying values show how large the change was.

## Optional GPU experiments

Both workloads generate their own weights and use host tensors with a
`KIND_CPU` backend that runs the computation on the GPU. Each output can be
checked against the input row mean after the scheduler splits the batch.

- The ONNX model uses four MatMul/ReLU layers with shared FP32 8192 × 8192
  weights. Its provider profile records kernel placement.
- The cuBLAS model projects 64 inputs to 4096 values, applies 16 dense layers,
  and reduces to 64 outputs using pedantic FP32 math.

The [RTX 4050 measurements](results/phase4-gpu/README.md) include the run
settings, raw reports, kernel trace and numerical checks.

For the cuBLAS workload, with CUDA development libraries already installed:

```sh
sh tools/experiments/gpu_batch/setup.sh
zig build gpu-verify -Doptimize=ReleaseFast
zig build scheduler-bench -Doptimize=ReleaseFast -- \
  --model-repository .zig-cache/gpu-experiment/cublas-models \
  --backend-directory .zig-cache/gpu-experiment/backends \
  --model gpu_dense_mean --workload .zig-cache/gpu-experiment/cublas-workload.json \
  --workers 1 --concurrency 16 --max-batch-size 8 \
  --warmup-seconds 3 --duration-seconds 15 --gpu-index 0
```

`GPU_EXPERIMENT_HIDDEN` and `GPU_EXPERIMENT_LAYERS` configure the synthetic
cuBLAS workload when the server starts; defaults are 4096 and 16. They change
the workload and must be kept identical within a comparison.

For ONNX, activate a Python 3.12 environment with NumPy and `onnxruntime-gpu`.
The setup installs generator-only ONNX dependencies into the ignored experiment
directory.

```sh
python3 tools/experiments/onnx_gpu/setup.py --install-deps
python3 tools/experiments/onnx_gpu/setup.py --verify-only
zig build gpu-verify -Doptimize=ReleaseFast -- \
  --model-repository .zig-cache/gpu-experiment/models \
  --backend-directory core/build/install/backends --model gpu_mlp --width 8192
zig build scheduler-bench -Doptimize=ReleaseFast -- \
  --model-repository .zig-cache/gpu-experiment/models \
  --backend-directory core/build/install/backends \
  --model gpu_mlp --workload .zig-cache/gpu-experiment/workload.json \
  --workers 1 --concurrency 16 --max-batch-size 8 \
  --warmup-seconds 3 --duration-seconds 15 --gpu-index 0
```

This route also requires the compatible Triton Python backend and Python 3.12
stub already present in the tested installation. Its generated configuration
records package paths and runtime versions. The optional cuBLAS path avoids
Python/ONNX dependencies. Neither path adds direct device-buffer support to the
Zig API or enables native `KIND_GPU` support in the CPU-only Triton core.

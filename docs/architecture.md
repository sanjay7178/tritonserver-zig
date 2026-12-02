# Source organization

The architectural references are NVIDIA Triton's three repositories:

| Upstream boundary | Responsibility | Location here |
| --- | --- | --- |
| [core](https://github.com/triton-inference-server/core#readme) | Reusable inference-server library, model management and public API | `src/core` and public `src/root.zig` |
| [backend](https://github.com/triton-inference-server/backend#readme) | Model execution plugins and backend-author examples/utilities | `src/backend` |
| [server](https://github.com/triton-inference-server/server/tree/main/src) | Standalone executable, command-line options, signal handling and frontends | `src/server` |

```text
src/
  root.zig                         Stable public tritonserver_zig exports
  core/                            Reusable inference-server library (Zig)
    bindings/                      Raw C declarations, errors and enum types
    server.zig                     Lifecycle, health and runtime model index
    model/
      repository.zig               Filesystem discovery and version inventory
      metadata.zig                 Typed metadata/config JSON and owned model lists
    inference/                     Request builder, async callbacks and owned results
    scheduler/                     Atomic ingress, timed batching and bounded workers
    internal/owned_arena.zig        Heap-stable snapshot ownership
  backend/                         Model execution / backend-author boundary
    root.zig                       Public t.backend namespace
    sdk.zig                        Borrowed views, responses and C ABI exports
    library.zig                    std.DynLib symbol inspection and typed vtable
    tensor.zig                     Tagged input/output buffers and CPU copies
    cpu_copy.zig / cuda.zig         Per-instance copy implementations
    examples/zig_passthrough.zig    Zig-native pass-through plugin
    examples/minimal/              Licensed upstream C++ reference plugin
  server/                          Standalone process/CLI (Zig)
    main.zig                       Startup, repository selection and shutdown
    command_line.zig               CLI options, validation and argument tests
    output.zig                     Model/tensor presentation
    inference_demo.zig             CPU inference acceptance demo
    scheduler_demo.zig             Proof of Zig aggregation and output partitioning
    scheduler_bench.zig            CPU/GPU workload comparison and JSON reports
    grpc.zig                       Lifetime of the native gRPC frontend
    signals.zig                    Shutdown requests and handler restoration
  tests/
    unit/                          JSON/metadata and filesystem discovery tests
    integration/                   Real C bindings, lifecycle, models and inference

tests/fixtures/models/             Batched and non-batched CPU model repositories
tools/build/build_demo_backend.sh   Build helper; outputs into ignored .zig-cache
build.zig                          Module, executable, test, smoke and demo graph
core/                              Existing upstream C++ submodule/build dependency
```

## Upstream provenance

The [symbol-level provenance index](upstream-provenance.md) records pinned
repositories, source paths, C API contracts, Zig adaptations, regression tests,
and native build flags. The optional [gRPC frontend](grpc.md) builds NVIDIA's
gRPC implementation against the same Triton core that the Zig server loads.

## Dependency and ownership boundaries

`src/server` consumes the public library through `@import("tritonserver_zig")`.
`src/core` calls the translated C API and does not import CLI parsing, formatting,
signals, or backend implementation source. Its metadata/repository code shares
an internal ownership helper. The backend example compiles independently into a
shared library that Triton loads at runtime through the C backend ABI.

`src/root.zig` exports the public API and imports the library tests from
`src/tests`. CLI argument tests run separately without linking Triton.

## Runtime data flow

1. The CLI scans an existing repository into an owned filesystem inventory.
2. Server initialization copies paths to C strings and creates a Triton server;
   temporary options and strings are released before returning.
3. Triton parses configurations and loads backend plugins. Its runtime model
   index determines readiness and versions, independently of filesystem discovery.
4. Model listing parses C-owned metadata/configuration JSON into a separate
   snapshot arena, then deletes the original messages.
5. Callers deinitialize snapshots and inventories independently. A snapshot can
   outlive the server. Signal handlers set a flag; the main thread performs
   server stop/deletion.

The [inference API](inference.md) copies inputs into request-owned storage,
submits requests to Triton, and waits for both the response completion and
request release callbacks before freeing native callback state.

The [software scheduler](scheduler.md) accepts concurrent submissions into a
bounded queue for one model version. A dispatcher groups compatible requests
until the batch fills or its deadline expires. Workers submit the combined
request through the inference API and split its outputs by caller. Managed
models disable Triton's native dynamic batching. Shutdown closes admission,
drains accepted work, and joins the workers. Callers can still read completed
results after the scheduler is destroyed.

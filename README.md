# Triton Server Zig

Use Zig to run NVIDIA Triton Inference Server in-process, inspect loaded models,
and submit typed inference requests through its C API. The package also provides
a software batching scheduler and an SDK for writing Triton backend plugins in
Zig. The standalone executable can serve Triton clients over gRPC.

See [architecture and ownership](docs/architecture.md) for the source tree and
[upstream provenance](docs/upstream-provenance.md) for the C API contracts and
native dependency versions.

## Requirements

- Zig `0.17.0-dev.1936+5a625d5f3` (the toolchain used for validation).
- Triton's headers in the `core` submodule and a compatible `libtritonserver.so`
  in `core/build/install/lib`. The existing CPU build can be rebuilt with
  `just linker`; that recipe requires the CMake and dependency paths it lists.
- `just` to use the commands below. The recipes set a writable Zig cache and
  use `zig-pkg` for package dependencies; both locations can be overridden with
  `ZIG_GLOBAL_CACHE_DIR` and `ZIG_LOCAL_PKG_DIR`. Zig fetches missing packages
  when network access is available.

## Run and verify

From the project directory:

```sh
just build
just test
just smoke
just demo
just infer-demo
just scheduler-demo
just backend-demo
just scheduler-bench --duration-seconds 1 --warmup-seconds 0
just run
```

`just smoke` (or `just run --once`) starts Triton with an empty repository,
requires `live=true`, explicitly stops the server, checks resource deletion,
and exits successfully. `just run` stays alive until Ctrl-C/SIGINT or SIGTERM;
the signal handler requests shutdown and the main thread performs cleanup.

The CLI creates `.tritonserver-zig-sample-model-repository` if needed.
To choose an existing repository:

```sh
just run --model-repository /path/to/models --list-models \
  --backend-directory /path/to/backends
```

Add `--once` to list and exit after checked shutdown. Startup fails if models
cannot load. `--allow-model-errors --list-models --once` instead allows Triton
to start and prints model failure reasons; an unready server still exits with
an error after cleanup. A custom repository is never created automatically.

This is an embedded C API server with an optional software scheduler.
An optional [native gRPC frontend](docs/grpc.md) serves Triton clients from
the same Zig process.

## CPU model repository demo

`just demo` compiles the existing upstream C++ minimal backend, loads
`tests/fixtures/models`, lists both models, and shuts down. No model download,
Python runtime, or GPU is required. Use `just infer-demo` to send INT32 inputs
and check the returned values.

Expected model information:

| Model | Version | State | Batch limit | Input/output |
| --- | --- | --- | --- | --- |
| batching | 1 | READY | 8 | INT32, shape `[-1, 4]` |
| nonbatching | 1 | READY | 0 | INT32, shape `[4]` |

`IN0` and `OUT0` are the input and output names. Triton's protocol metadata
includes the leading dynamic batch dimension for the batching model.

Demo/integration-test prerequisites are a C++17 compiler, the bundled upstream source
in `src/backend/examples/minimal`, and the existing headers and static backend
utility libraries under `core/build/install`. RapidJSON headers are searched under
`/usr/include` and the Homebrew include directory, or set
`RAPIDJSON_INCLUDE_DIR`. Override `CXX` to select a compiler. The build script
retains upstream source/license notices and writes the shared library under
ignored `.zig-cache/phase2/backends/minimal`. Both `just test` and `just demo`
build this backend; `just build` and `just smoke` do not require it.

`just linker` builds Triton core; it does not install the separate upstream
backend utility headers/libraries used by this demo. For a clean Ubuntu 24.04
setup, [the CI workflow](.github/workflows/ci.yml) includes the full CPU build:
pinned Protobuf, RE2, Triton common and backend sources, plus the checked-out
core revision.

CI builds and tests Debug and ReleaseSafe on Linux CPU runners. It also checks
formatting, shell syntax, server startup, CPU inference, backend loading, and
batching. GPU tests run separately on a compatible host.

## Server and repository API

```zig
const std = @import("std");
const t = @import("tritonserver_zig");

var server = try t.Server.init(allocator, .{
    .model_repository = "/path/to/models",
    .backend_directory = "/path/to/backends",
});
defer server.deinit() catch |err| std.log.err("cleanup: {s}", .{@errorName(err)});

var snapshot = try server.listModels(allocator);
defer snapshot.deinit();
for (snapshot.models) |model| {
    // name, optional version, state, optional reason, optional metadata.
    // READY metadata contains platform, max_batch_size, inputs and outputs.
    // Each tensor has a name, DataType and signed protocol shape.
    _ = model;
}
try server.stop();
try server.deinit();
// snapshot remains valid here, independently of server and C-message lifetimes.
```

- `Server.init` accepts ordinary Zig strings, rejects embedded NULs, checks API
  compatibility, and releases temporary C options/strings after startup.
- `ServerOptions` also accepts `exit_on_error` (default true), `log_info`, and
  an optional synchronous `on_error` callback. The callback receives a borrowed
  message before the C error is consumed; copy it if it must outlive the call.
- `isLive()` and `isReady()` query Triton. `stop()` and `deinit()` are repeat-safe
  on the same owner. Failed deletion retains ownership for a retry; methods
  requiring a deleted server return `ServerClosed`. A stopped server cannot
  restart; health checks follow Triton's `Unavailable` contract.
- `pollRepository()` explicitly refreshes Triton's polling-mode repository.
  There is no automatic filesystem watcher or periodic polling loop.
- `Repository.scan(allocator, io, path)` produces an owned filesystem inventory
  with a resolved path and sorted model names/positive numeric versions. It
  ignores hidden model directories, files and symlinks. Use its `deinit()` to
  release the inventory. Discovery does not imply a model is loaded.
- `listModels(allocator)` uses Triton's runtime index for model state/version
  and parses its metadata/configuration JSON. Triton handles `config.pbtxt`;
  no separate protobuf-text parser is maintained. Unknown JSON fields are
  tolerated, unknown tensor data types fail explicitly, and dynamic dimensions
  remain signed. Unavailable models carry their reason and no metadata.
- `ModelList` owns a heap-stable arena containing all strings and arrays. Its
  data can outlive the server. `Server`, `Repository` and `ModelList` are owning
  values: move them and call `deinit`; do not copy and free both copies.
  Externally synchronize overlapping lifecycle calls from multiple threads.

## C bindings and ownership

```zig
const t = @import("tritonserver_zig");
// t.c exposes the declarations from the upstream tritonserver.h.
try t.check(t.c.TRITONSERVER_ServerIsLive(server, &live));
```

- The pinned Zig toolchain replaces `@cImport` with the `translate-c` package.
  `build.zig` translates the Triton headers through `src/core/bindings/triton.h`,
  which supplies C type aliases and checks backend callback signatures.
- Triton handles remain opaque. Their layout belongs to Triton; use the C API
  to access them and pair each successful `New` with its documented `Delete`.
- `check` consumes a returned C error: null means success, and each non-null
  error is mapped to a Zig error and deleted. Borrowed error messages must be
  read or copied before calling it. The CLI prints C error details first.
- `DataType` and `MemoryType` use the imported C enum representation. Use
  `@backingInt` when passing them to the raw API with this Zig toolchain.
- C strings must be sentinel terminated (`[:0]const u8` for borrowed Zig
  strings). Callbacks must use `callconv(.c)` and preserve the lifetime and
  alignment of any context passed as `?*anyopaque`.
- The bindings module supplies the Triton library search path and runtime
  search path to both consumers and tests. The runtime API major version must
  match the header's major version, with a minor version at least as recent.

## Inference, scheduling, and backend plugins

- The inference API copies request inputs and returns owned output tensors.
  `just infer-demo` exercises synchronous and asynchronous inference with both
  CPU demo models. See [inference API and ownership](docs/inference.md).
- `Scheduler` groups compatible requests, dispatches them on worker threads,
  and returns an independently owned response to each caller. The server must
  outlive its scheduler. See [scheduler configuration and benchmarks](docs/scheduler.md).
- `just backend` builds the Zig pass-through plugin, and `just backend-demo`
  loads it in Triton. To verify CPU, pinned, and device copies on a GPU, run
  `just backend-cuda-test`. See [backend authoring and CUDA requirements](docs/backend.md).

## GPU validation and benchmarks

- The [scheduler experiments](docs/scheduler.md#optional-gpu-experiments)
  compare batching on CUDA/cuBLAS and ONNX Runtime workloads with reference
  outputs and measured GPU utilization.
- The [TensorRT integration tests](tests/fixtures/tensorrt/README.md) check plan
  inference and CUDA Graph replay through the embedded Zig server.
- The [Nix benchmark setup](docs/grpc.md#set-up-the-build-environment-with-nix)
  builds the gRPC frontend for the Python client benchmarks. These compare the
  Zig and stock Triton servers on the same TensorRT plan and YOLOv8n video pipeline.

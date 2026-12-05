# jota-backend-xla: architecture

How the XLA backend works, for developers of jota.
Setup and usage: [README.md](README.md). Remaining work: `../../_arnaud/open-xla/TODO-adapter-xla.md` at the repository root.

## Design

PJRT is XLA's public entry point: a versioned C ABI (`xla/pjrt/c/pjrt_c_api.h`), a table of function pointers returned by `GetPjrtApi()` from a plugin library.
`PJRT_Client_Compile` takes a StableHLO module (MLIR bytecode, text, or a versioned VHLO portable artifact) and a serialized `CompileOptionsProto`; the plugin lowers it to HLO and compiles it, so jota never sees HLO.
The CPU, CUDA, TPU and third-party plugins are all driven by the same C API.

- Bindings (`pjrt` package): hand-written FFM calls, function table looked up by name (`pjrt-api-functions.txt`); every args struct carries its `struct_size`, and every `PJRT_Error` becomes a `PjrtException` with its code and message.
  Host copies of results always ask for a dense row-major `host_layout`, whatever layout the plugin keeps on the device.
  Optional C API extensions (layouts, FFI, streams...) are not used yet.
- Program hand-off: by default a portable artifact at the plugin's `stablehlo_current_version`, as jax sends; the whole graph is one `@main` function (arguments are the graph inputs, one result per output, no tuples), so XLA can fuse it.
- Compile options: a hand-encoded `CompileOptionsProto` (one replica, one partition, device assignment by PJRT device id).
- Native objects (`PjrtBuffer`, `PjrtLoadedExecutable`, `PjrtClient`) are reference-counted (`NativeHandle`): a `close()` from another thread (a `Cleaner`, a cache eviction) destroys the native object only after the calls using it return.
  The client lives as long as the process.
- Executable cache keys: graph key (`TirGraphKey`, structural, so a repeated graph skips the export) → SHA-256 of the encoded program → executable; on disk under `<programRoot(xla)>/executables/<plugin fingerprint>/` (`PJRT_Executable_Serialize` / `DeserializeAndLoad`), the fingerprint (plugin path, size, mtime, C API and platform versions) separating plugin builds.

Alternatives considered: linking XLA's C++ directly (a Bazel build of ~1.7M lines and a C++ shim; the C API is the boundary XLA recommends); sending HLO instead of StableHLO (would need an HLO exporter; StableHLO is XLA's public input and `jota-stablehlo` writes it); driving XLA through Python / jaxlib (kept only as a test oracle); IREE (also consumes StableHLO: a possible second backend on the same export path).

## Execution

`XlaRuntimeProvider` registers the `xla` device type: one `xla:<n>` device per addressable device of the plugin.
`XlaComputeEngine` exports each graph to StableHLO, compiles it once (cached by the SHA-256 of the encoded program, least recently used evicted), copies the inputs to the device, and dispatches the execution without waiting for it (PJRT's asynchronous dispatch).
The host waits for the device only when it reads a result: chained executions on device-resident results do not block the calling thread, and an execution error surfaces when a result depending on it is read (`jota.xla.sync=true` waits for each execution instead, to report errors where they happen).
There is no kernel service: XLA compiles whole graphs.
XLA executables have static shapes: a graph seen with new input shapes or dtypes is a new program, exported and compiled again (dynamic shapes are never emitted).

## Memory

Tensors of an `xla` device are host memory with an optional device copy (`XlaMemory`): an execution result stays on the device as a PJRT buffer, and the next execution that reads the whole memory (same dims, row-major, offset 0) uses that buffer directly.
The host copy is filled on the first host access.
The other way round, a host-only memory uploaded whole for an execution keeps that upload as its device copy (host copy still current), so later executions reading it do not upload it again.
Reads through the domain (element reads, the source of a copy, e.g. `tensor.to(panama)`) keep the device copy; `base()` and writes drop it, since the caller may write.
A view of a device copy with other dims, an offset or strides is computed on the device by a small cached program: a reshape or slice for a row-major contiguous range (a reshape, one row), a gather at `offset + sum(i_k * stride_k)` for a strided view (transpose, stepped or reversed slice, broadcast, overlapping windows); only memory of other devices (or a view without a device copy) is uploaded for the execution.
A strided host view with positive strides is uploaded as is, with `byte_strides`: the plugin makes it dense while copying (XLA's host transpose), instead of a row-major copy by jota first; zero strides (broadcasts) and negative ones still take that copy.

## Caches

The in-memory caches are bounded per device: `jota.xla.cache.size` executables (least recently used evicted) and four times as many graph keys.
The disk cache (one directory per plugin build, one file per program and device, named with the device id and kind, e.g. `-d0-nvidia_h100_80gb_hbm3`, since a GPU executable is built for one GPU model; safe to delete at any time) is bounded by `jota.xla.disk.cache.max` for all plugin builds together: least recently used files go first, checked at start and when the bound may be exceeded.
Executables are reference-counted, so an eviction never destroys one that another thread is running.

## Limitations, in detail

- Eager tensors reach the engine one operation at a time, so each program is a single op and XLA cannot fuse; whole-graph compilation needs lazy / traced tensors (`Tracer.trace`).
- TIR has no matmul node: `matmul` is exported as broadcast + multiply + reduce, which XLA fuses but does not send to its GEMM; mapping it to `stablehlo.dot_general` is open.
- Getting the `TIRGraph` of a traced tensor (the README's step 1) needs the test-only `TracedGraphs` bridge: jota has no public API for it yet.
- Generic code that calls `memory.base()` directly drops the device copy (correct, but a download and a re-upload).
- The TIR export writes only `i1`, `i8`..`i64`, `f16`, `bf16`, `f32`, `f64`, with static shapes; other jota types (block-quantized) are refused before anything reaches the plugin (the `xla` allocator does not hold them, the export throws). A plugin that lacks one of these types (e.g. `f64` on TPU) fails at compile with a `PjrtException`.
- Programs with CHLO ops (hand-written or imported StableHLO, never produced by the TIR export) have no VHLO form: send them with `jota.xla.format=bytecode`.
- One device per execution; no multi-device sharding.
- The PJRT client lives as long as the process (never closed): a plugin cannot be unloaded or reloaded in one JVM. Completion callbacks (`PJRT_Event_OnReady`) are not bound: `execute` is synchronous for jota, and waits happen only on host reads.

## Plugins

Any PJRT plugin with C API major version 0 works; the bindings follow the struct layouts of `pjrt_c_api.h` 0.81 and newer plugins stay compatible (the API is append-only).

- XLA CPU: `xla_plugins/xla_cpu_pjrt/xla_cpu_pjrt.so` from the `xla-cpu-pjrt` wheel on PyPI (unzip the wheel; `tools/fetch-cpu-plugin.sh` pins version and SHA-256), or `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` built from openxla/xla.
- XLA CUDA: `xla_cuda_plugin.so` from the `jax-cuda12-pjrt` / `jax-cuda13-pjrt` wheels (not tried yet).

Plugins are not packaged in jota (the CPU plugin alone is over 100 MB).

The client is created with the options of `jota.xla.client.options` (`PJRT_NamedValue`s; `XlaClientOptions` knows the names and types the XLA CPU and GPU plugins read).
The 0.0.1 wheel does not check option types and aborts the process on a wrong one (`std::bad_variant_access`), so a type given explicitly against a known name's is refused before the plugin.
Results are read row-major whatever the device layout (an explicit host layout); `PjrtBuffer.deviceMinorToMajor()` reports the layout a plugin chose (row-major on the CPU plugins, checked by `PjrtSmokeTest`): on a plugin that picks another one, each read transposes, and asking for row-major results at compile time would avoid it.
To build the CPU plugin from an openxla/xla checkout: use the Bazel release named in its `.bazelversion` (8.8.2 at the time of writing; the toolchain is hermetic, no local clang needed), then `./configure.py --backend=CPU` and `bazel build //xla/pjrt/c:pjrt_c_api_cpu_plugin.so`; the library is under `bazel-bin/xla/pjrt/c/`.
The validation runs used such a build (C API 0.119, StableHLO 1.27.1).

## Tests

`XlaConfigTest` and the plugin-free parts of `XlaRuntimeTest` (protobuf bytes, the probe without a plugin) always run.
With a plugin configured, `PjrtSmokeTest` prints the plugin's attributes and devices, compiles hand-written StableHLO and runs exported jota graphs in all three formats; `XlaRuntimeTest` runs tensor programs on `xla:0` and compares them with panama.
`XlaDifferentialTest` runs traced graphs (elementwise ops, reductions, matmul, softmax, layer norm) on panama and xla over 4096 seeded random inputs per op, in f32, f64, f16 and bf16, and checks a per-op tolerance; it prints the measured maximum differences.
Measured in f32: exact for arithmetic, min / max, abs, sqrt, divide, sin, cos; within 2 ulp for exp, log, rsqrt, tanh, sigmoid, silu; reductions and matmul differ by reassociation only (relative 1e-6 for a sum of 4096).
`PjrtCorpusTest` runs the StableHLO `testdata` programs straight through PJRT (parsed and encoded by jota-stablehlo, without the TIR export) and compares every result with the program's `@expected` values: the samples bundled with jota-stablehlo, or the whole corpus with `-Dstablehlo.repo=/path/to/openxla/stablehlo`.
On the whole corpus (2325 programs, about 30 s) every program reproduces `@expected` in the three formats, except that the 115 programs with CHLO ops are sent as bytecode in the portable run.
That holds for an openxla/xla build (C API 0.119); the pinned `xla-cpu-pjrt` 0.0.1 wheel (StableHLO 1.3.1) gets 5 programs wrong, all gathers that collapse the last operand dimension (`gather_float32_10_10_10_{int32_2,int32_2_2,int32_2_2_1,int32_5,uint32_2}`), in every format: a bug of that plugin, fixed in newer XLA (the newer build passes them, and small gathers of the same form, as the TIR export writes them, pass on both).
The `xla` profile also runs the shared jota-tensor / jota-memory suites on the `xla` device, including the tests the testkit otherwise limits to panama (concat, repeat, repeat_interleave, iota, traced gather, non-contiguous matmul / shift): the profile sets `jota.test.panama-only.devices=xla`.

`tools/fetch-cpu-plugin.sh` downloads the pinned `xla-cpu-pjrt` wheel (version and SHA-256 in the script, Linux x86_64 / aarch64), extracts the library into `~/.cache/jota/` and prints its path; `make -C jota test-xla` runs the `-Pxla` tests with it on the bundled corpus samples (it clears `stablehlo.repo`), as the `xla` CI job does: 0 failures (2026-12-01).

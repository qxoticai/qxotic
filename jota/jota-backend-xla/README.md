# jota-backend-xla

Runs jota tensor programs on [XLA](https://openxla.org/xla), through a [PJRT](https://openxla.org/xla/pjrt) plugin.
A traced jota function is exported to [StableHLO](https://openxla.org/stablehlo) (by `jota-stablehlo`), then compiled and run by the plugin, a native library you provide, called from Java with FFM.
jota ships no native code and needs no Python or Bazel.

Status: early.
On the XLA CPU plugin, the module tests and the shared jota suite on the `xla` device (3213 tests) pass; the CUDA plugin is not tried yet.
How it works, tests and internals: [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup

1. **Java 25**, run with `--enable-native-access=ALL-UNNAMED` (as for every jota native backend).
2. **This module on the classpath**, `com.qxotic:jota-backend-xla` (built from source, like the other jota backends). It registers the `xla` device by itself.
3. **A PJRT plugin library**, not shipped with jota:
   - CPU, Linux x86_64 / aarch64: `tools/fetch-cpu-plugin.sh` downloads the pinned `xla-cpu-pjrt` wheel from PyPI, checks its SHA-256, extracts `xla_cpu_pjrt.so` and prints its path.
     You can also build `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` from openxla/xla (see [ARCHITECTURE.md](ARCHITECTURE.md#plugins)).
   - CUDA: `xla_cuda_plugin.so` from the `jax-cuda12-pjrt` / `jax-cuda13-pjrt` wheels (not tried yet).
     XLA's GPU client takes 75% of the device memory at start; next to jota's own CUDA backend, set `jota.xla.client.options=preallocate=false` (or a smaller `memory_fraction`).
4. **Point jota to it**, any one of:
   ```bash
   java -Djota.xla.plugin=/path/to/xla_cpu_pjrt.so ...      # system property
   export JOTA_XLA_PLUGIN=/path/to/xla_cpu_pjrt.so           # environment variable
   echo 'jota.xla.plugin=~/xla/xla_cpu_pjrt.so' >> ~/jota/jota.properties
   ```
   Without a plugin the `xla` device is unavailable; `Environment.runtimeDiagnostics()` says why.

## Usage

### On the `xla` device

Run a traced function on the `xla` device: the backend exports it, compiles it once (cached in memory and on disk), uploads the inputs and keeps the result on the device until something reads it.

```java
Device xla = DeviceType.fromId("xla").deviceIndex(0);

Tensor x = Tensor.of(new float[] {1, 2, 3, 4, 5, 6}, Shape.of(2, 3));
Tensor w = Tensor.of(new float[] {0.5f, -1, 1, 0, -0.5f, 2}, Shape.of(3, 2));

Tensor y = Environment.with(Environment.withDefaultDevice(xla), () ->
        Tracer.trace(x.to(xla), w.to(xla), (a, b) -> a.matmul(b).add(Tensor.scalar(1f)).tanh()));

MemoryView<Object> view = (MemoryView<Object>) y.materialize();   // runs on XLA
MemoryDomain<Object> domain = Environment.memoryDomainFor(xla);
System.out.println(view.toString(domain.directAccess()));
// [[0.964028, 0.999988],
//  [0.999909,       1.]]
```

Nothing here is XLA-specific beyond the device name: the same code runs on `panama` or any other jota device.
Untraced (eager) operations also work, but each one is then a separate XLA program; `Tracer.trace` is what lets XLA fuse a whole function.
Measured on the CPU plugin (2026-12-01, an 8-op elementwise chain on 1M floats, result read back): 19.3 ms eager, 4.4 ms traced.

### The two steps by hand

**Step 1**: the function as a StableHLO program, which any StableHLO consumer (XLA, IREE, jax) can run, or which can be saved as MLIR text, bytecode or a versioned portable artifact.

```java
Tensor traced = Tracer.trace(x, w, (a, b) -> a.matmul(b).add(Tensor.scalar(1f)).tanh());
TIRGraph graph = TracedGraphs.graphOf(traced);   // test-only bridge today: no public API yet
Program program = TirToStableHlo.export(graph);
System.out.println(MlirPrinter.print(program));
```

```mlir
func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>) -> tensor<2x2xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<2x3xf32>) -> tensor<2x3x1xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [0, 1, 2] : (tensor<2x3x1xf32>) -> tensor<2x3x2xf32>
  %2 = stablehlo.reshape %arg1 : (tensor<3x2xf32>) -> tensor<1x3x2xf32>
  %3 = stablehlo.broadcast_in_dim %2, dims = [0, 1, 2] : (tensor<1x3x2xf32>) -> tensor<2x3x2xf32>
  %4 = stablehlo.multiply %1, %3 : tensor<2x3x2xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %5 = stablehlo.reduce(%4 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<2x3x2xf32>, tensor<f32>) -> tensor<2x2xf32>
  %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %6 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
  %7 = stablehlo.add %5, %6 : tensor<2x2xf32>
  %8 = stablehlo.tanh %7 : tensor<2x2xf32>
  return %8 : tensor<2x2xf32>
}
```

**Step 2**: compile and run it with the plugin (the `pjrt` package).

```java
PjrtApi api = XlaPlugin.load(XlaConfig.fromEnvironment());   // the plugin set by jota.xla.plugin
PjrtClient client = PjrtClient.create(api);
PjrtDevice device = client.devices().get(0);
// a portable artifact at the StableHLO version this plugin reads
byte[] code = XlaPrograms.encode(program, XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));

try (Arena arena = Arena.ofConfined();
     PjrtLoadedExecutable exe = client.compile(code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice());
     PjrtBuffer xb = client.bufferFromHost(arena.allocateFrom(JAVA_FLOAT, 1, 2, 3, 4, 5, 6),
             PjrtBufferType.F32, new long[] {2, 3}, device);
     PjrtBuffer wb = client.bufferFromHost(arena.allocateFrom(JAVA_FLOAT, 0.5f, -1, 1, 0, -0.5f, 2),
             PjrtBufferType.F32, new long[] {3, 2}, device)) {
    try (PjrtBuffer y = exe.execute(List.of(xb, wb)).get(0)) {
        float[] result = y.toHost(arena).toArray(JAVA_FLOAT);   // [0.9640276, 0.9999876, 0.99990916, 1.0]
    }
}
```

### A language model (Qwen3.5 with jinfer)

`jinfer-stablehlo` (experimental, not in the jinfer build) exports a whole Qwen3.5 model as one StableHLO module and runs it with the same `pjrt` classes:

```java
Path gguf = Path.of("Qwen3.5-4B-Q4_K_S.gguf");
try (Arena arena = Arena.ofShared();
     FileChannel channel = FileChannel.open(gguf, StandardOpenOption.READ)) {
    GGUF meta = ModelLoader.readGguf(channel, gguf.toString());
    Qwen35 model = Qwen35.loadModel(channel, meta, arena);   // configuration + tokenizer
    Map<String, MemoryView<MemorySegment>> tensors = ModelLoader.loadTensors(channel, meta, arena);

    // Step 1: the model as StableHLO; needs only the configuration, not the weights.
    // Context of 128 tokens; one entry function per tokens-per-call: 1 (decode) and 16 (prompt chunks)
    ExportedModel exported = Qwen35HloExporter.export(model.configuration(),
            new Qwen35HloExporter.Options(128, 1, 16));

    // Step 2: compile on XLA, upload the weights once, then prompt + greedy decode
    try (HloRunner runner = new XlaHloRunner(exported,
            XlaPlugin.load(XlaConfig.fromEnvironment()), Path.of("xla-executables"))) {
        runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
        float[] logits = runner.forward(model.tokenizer().encodeToArray("The three primary colors are red,"));
        for (int i = 0; i < 24; i++) {
            int next = argmax(logits);   // your own 5-line helper
            System.out.print(model.tokenizer().decode(new int[] {next}));
            logits = runner.forward(next);
        }
    }
}
```

On the XLA CPU plugin (Qwen3.5-4B Q4_K_S, weights dequantized to f32, about 32 GB of RAM): the same top-1 token as jinfer's Java model at all 25 steps, about 2 s to compile, about 1 s per token.
Correct but not fast yet: with f32 weights each token reads 16 GB.
Test: `JINFER_QWEN35_GGUF=/path/to/model.gguf mvn -f jinfer/jinfer-stablehlo/pom.xml test -Dtest=Qwen35HloRealModelTest`.

## Configuration

Each setting is looked up, first match wins, as a system property (`-Djota.xla.plugin=...`), an environment variable (`JOTA_XLA_PLUGIN`: upper case, `_` for `.`), in `./config/jota.properties`, then in `~/jota/jota.properties` (where values may start with `~/`).

| key | meaning | default |
|---|---|---|
| `jota.xla.plugin` | path of the PJRT plugin library | none (backend unavailable) |
| `jota.xla.client.options` | options for the plugin's client, `name=value` separated by `;`, e.g. `preallocate=false;memory_fraction=0.5;visible_devices=0` (GPU) or `cpu_device_count=1` (CPU); types are those of XLA's plugins for known names, `name:type=value` otherwise (`string`, `int64`, `int64list`, `float`, `bool`) | the plugin's defaults |
| `jota.xla.format` | program encoding: `portable` (VHLO artifact for the plugin's StableHLO version), `bytecode` or `text` | `portable` |
| `jota.xla.dump` | directory receiving every program compiled (`<key>.mlir` text and `<key>.bin` as sent) | none |
| `jota.xla.cache.size` | compiled executables kept in memory per device | `256` |
| `jota.xla.disk.cache` | also keep compiled executables on disk, per plugin build | `true` |
| `jota.xla.disk.cache.max` | size bound of the disk cache (`k` / `m` / `g` suffixes); least recently used files go first | `1g` |
| `jota.xla.sync` | wait for each execution, so errors are reported where they happen (debugging) | `false` |
| `jota.xla.verify` | check every exported program with the jota-stablehlo `Verifier` before sending it | `false` |

## Limitations

- Each new input shape or dtype is a new program, exported and compiled again (XLA programs have static shapes).
- Eager operations are compiled one by one, so XLA cannot fuse them: trace with `Tracer.trace`.
- Data types: `bool`, `i8`..`i64`, `f16`, `bf16`, `f32`, `f64`; block-quantized jota types are refused.
- One device per execution: no multi-device sharding.
- Only the CPU plugin has been tried.

## Tests

```bash
make -C jota test-xla                                   # fetches the pinned CPU plugin, runs everything below
mvn -pl jota-backend-xla test -Djota.xla.plugin=/path/to/xla_cpu_pjrt.so       # module tests
mvn -pl jota-backend-xla test -Pxla -Djota.xla.plugin=/path/to/xla_cpu_pjrt.so # + shared jota suite on xla
```

What each test checks: [ARCHITECTURE.md](ARCHITECTURE.md#tests).

<p align="center">
  <a href="https://qxotic.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/qxoticai/assets/main/qxotic/banner.png?v=4">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/qxoticai/assets/main/qxotic/banner-light.png">
      <img alt="Quixotic AI" src="https://raw.githubusercontent.com/qxoticai/assets/main/qxotic/banner-light.png" width="100%">
    </picture>
  </a>
</p>

<p align="center"><strong>AI sovereignty for the JVM</strong></p>

<p align="center">
  <a href="https://central.sonatype.com/namespace/com.qxotic"><img src="https://img.shields.io/maven-central/v/com.qxotic/jinfer-bom?style=flat-square&label=Maven%20Central&color=d1563d&labelColor=211a15" alt="Maven Central"></a>
  <a href="https://pypi.org/project/jinfer/"><img src="https://img.shields.io/pypi/v/jinfer?style=flat-square&label=PyPI&color=d1563d&labelColor=211a15" alt="PyPI"></a>
  <a href="https://openjdk.org/projects/jdk/25/"><img src="https://img.shields.io/badge/Java-25%2B-d1563d?style=flat-square&labelColor=211a15" alt="Java 25+"></a>
  <a href="https://www.graalvm.org/latest/reference-manual/native-image/"><img src="https://img.shields.io/badge/GraalVM-Native_Image-d1563d?style=flat-square&labelColor=211a15" alt="GraalVM Native Image"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-d1563d?style=flat-square&labelColor=211a15" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://qxotic.ai">Website</a> ·
  <a href="docs/jinfer/index.md">Docs</a> ·
  <a href="https://javadoc.io/doc/com.qxotic/jinfer-core">Javadoc</a> ·
  <a href="https://qxotic.ai/#benchmarks">Benchmarks</a> ·
  <a href="RELEASE-NOTES.md">Release Notes</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="https://x.com/qxoticai">X</a> ·
  <a href="https://bsky.app/profile/qxotic.ai">Bluesky</a> ·
  <a href="https://www.linkedin.com/company/quixotic-ai">LinkedIn</a>
</p>

<div align="center">

Quixotic AI provides a complete, open stack for local AI on the JVM.<br>
From tokenizers and model formats to a full multimodal inference engine.

_No Python. No ONNX. No external services. Just_ **AI, in a jar.**

</div>

## Highlights

- **End-to-end JVM execution.** Chat, vision, audio, embeddings, reranking, decisions and speech run in-process with no sidecar server or IPC.
- **Drop-in integrations.** First-class providers for [LangChain4j](jinfer/jinfer-langchain4j/README.md) and [Spring AI](jinfer/jinfer-spring-ai/README.md), an [OpenAI-compatible server](jinfer/jinfer-server), and [C and Python bindings](jinfer/jinfer-native/README.md).
- **Native speed.** Pure Java Vector API fallback with optional hand-tuned CPU and Metal kernels: 2x faster prompt processing than `llama.cpp` on CPU, decode on par ([benchmarks](https://qxotic.ai/#benchmarks)).
- **GraalVM Native Image.** Self-contained binaries with small footprint and millisecond startup.

## The stack

| Module | Role | Summary |
|--------|------|---------|
| [`jinfer`](./jinfer) | Inference engine | Chat, vision, audio, embeddings, reranking, decisions and text-to-speech |
| [`toknroll`](./toknroll) | LLM tokenization | Token-perfect tokenizers, pure Java, zero dependencies |
| [`jam`](./jam) | Quantized matmul | Native kernels for x86, ARM and Apple Silicon, plus Vector API fallback |
| [`jota`](./jota) | Tensor engine | Common tensor API for Java, C, CUDA, HIP, Metal, OpenCL and Mojo |
| [`gguf`](./gguf) | GGUF reader/writer | `llama.cpp` model format, pure Java, zero dependencies |
| [`safetensors`](./safetensors) | Safetensors reader/writer | Hugging Face model format, pure Java, zero dependencies |

## Quick start

### Java

Run a local model directly in your JVM with [LangChain4j](jinfer/jinfer-langchain4j/README.md) or [Spring AI](jinfer/jinfer-spring-ai/README.md):

```java
try (var model = JinferChatModel.builder()
        .model("LiquidAI/LFM2.5-350M-GGUF:Q8_0")
        .build()) {
    System.out.println(model.chat("Explain why 'it works on my machine' is finally a feature."));
}
```

### CLI and OpenAI-compatible server

Requires Java 25+ and [JBang](https://www.jbang.dev/).
The first run downloads the CLI and the model.
JBang keeps the version it resolved first; `jbang --fresh jinfer@qxoticai --version` moves it to the latest release.

```bash
# Interactive chat
jbang jinfer@qxoticai chat -m LiquidAI/LFM2.5-350M-GGUF:Q8_0

# OpenAI-compatible server on http://localhost:54154/v1
jbang jinfer@qxoticai server -m openbmb/MiniCPM5-2B-GGUF:Q4_K_M --context-capacity 16384
```

Then any OpenAI client works against `http://localhost:54154/v1`:

```bash
curl -s http://localhost:54154/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

### Live transcription

<p align="center">
  <a href="jinfer/jinfer-parakeet"><img src="https://cdn.jsdelivr.net/gh/qxoticai/assets@e1fe3eacf469cf2962083a924d6daf260759e926/qxotic/parakeet-live-transcription.gif" alt="Live speech transcription with jinfer-parakeet" width="720"></a>
</p>
<p align="center"><sub>Live transcription with <a href="jinfer/jinfer-parakeet">jinfer-parakeet</a>, running on the JVM.</sub></p>

Pipe your microphone via [ffmpeg](https://ffmpeg.org/) and watch words appear as you speak:

```bash
# Linux
ffmpeg -nostats -loglevel error -f pulse -i default -ar 16000 -ac 1 -f s16le - \
  | jbang jinfer@qxoticai transcribe -m mudler/parakeet-cpp-gguf/tdt-0.6b-v3-q4_k.gguf - --raw-pcm

# macOS
ffmpeg -nostats -loglevel error -f avfoundation -i ":default" -ar 16000 -ac 1 -f s16le - \
  | jbang jinfer@qxoticai transcribe -m mudler/parakeet-cpp-gguf/tdt-0.6b-v3-q4_k.gguf - --raw-pcm
```

<details>
<summary>Windows (DirectShow)</summary>

On Windows, ffmpeg has no default input, so list devices first:

```bat
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
```

Then pass the `(audio)` device name in `audio="..."` from `cmd` or PowerShell 7.4+:

```bat
ffmpeg -nostats -loglevel error -f dshow -i audio="Microphone (Realtek(R) Audio)" -ar 16000 -ac 1 -f s16le - ^
  | jbang jinfer@qxoticai transcribe -m mudler/parakeet-cpp-gguf/tdt-0.6b-v3-q4_k.gguf - --raw-pcm
```

</details>

## Talk

<p align="center">
  <a href="https://www.youtube.com/watch?v=S7x4DxwRnk4"><img src="https://img.youtube.com/vi/S7x4DxwRnk4/maxresdefault.jpg" alt="Watch Quixotic: Pure Java Inference at Native Speed at Devoxx Belgium 2026" width="720"></a>
</p>
<p align="center"><sub><a href="https://www.youtube.com/watch?v=S7x4DxwRnk4">Quixotic: Pure Java Inference at Native Speed</a> - Devoxx Belgium 2026</sub></p>

## Build and test

Requires a JDK 25 and Maven 3.9; cmake and a C compiler to build the native jam kernels.

```bash
make test-fixtures   # once after cloning: tokenizer vocabularies, golden truth, enwik8, Parakeet speech
make test            # the default suite: no models, no network
make ci              # what a pull request runs: formatting, the suite, the corpus tests, the release shape
```

`make help` lists the rest.
The suites that need models or hardware are opt-in; each module's README describes how to run them.
See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

The source code is licensed under the [Apache License 2.0](LICENSE).
The native artifacts, the `jinfer` command and the `libjinfer` and `libtoknroll` libraries in every package they ship in, are built with Oracle GraalVM and carry its runtime under the [GraalVM Free Terms and Conditions](https://www.oracle.com/downloads/licenses/graal-free-license.html): free to use, commercially too, but a product sold for a fee that bundles them is not covered.
See the NOTICE files of [libjinfer](jinfer/jinfer-native/NOTICE) and [libtoknroll](toknroll/toknroll-native/NOTICE).

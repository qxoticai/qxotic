---
sidebar_position: 1
---

# jinfer

**Local LLM inference for the JVM. No server. No Python. No ONNX. Just a jar.**

In-process GGUF inference: chat, streaming, tool calling, structured output, embeddings,
reranking, decisions, speech, multimodal projection, prompt caching, and an OpenAI-compatible server.
Models download from the hub on first use and stay cached.

Vector API kernels provide the portable floor. [jam](/jam) accelerates matmul when a compatible
backend is on the classpath.

## Quick start

With [JBang](https://www.jbang.dev/), run the published CLI without a checkout:

```bash
jbang jinfer@qxoticai chat --model LiquidAI/LFM2.5-350M-GGUF:Q8_0
```

Or build it from a checkout:

```bash
mvn -pl jinfer/jinfer-cli -am package -DskipTests

java --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED \
  -jar jinfer/jinfer-cli/target/jinfer.jar \
  --model LiquidAI/LFM2.5-350M-GGUF:Q8_0 \
  chat
```

Replace `chat` with `instruct "..."` for one-shot generation.
`--context-capacity max` (or `-1`) uses the model's declared maximum; `0` is the default, 4096 or the maximum when smaller.
Other negative values and capacities above the model maximum are rejected.

Use a framework adapter for application code:

- LangChain4j: `com.qxotic:jinfer-langchain4j`, [guide](/jinfer/langchain4j)
- Spring AI: `com.qxotic:jinfer-spring-ai`, [guide](/jinfer/spring-ai)

Single-file demos live in [`jinfer/examples/scripts`](https://github.com/qxoticai/qxotic/tree/main/jinfer/examples/scripts).

## OpenAI-compatible server

```bash
java --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED \
  -jar jinfer/jinfer-cli/target/jinfer.jar \
  --model LiquidAI/LFM2.5-350M-GGUF:Q8_0 \
  server --port 54154
```

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, `/health`, Prometheus `/metrics`. Chat supports streaming, tools, structured output, reasoning, stop strings, deterministic seeds, and multimodal content when the model has a projector.

The model selects the API.
An embedding model (Qwen3-Embedding, LFM2.5-Embedding, EmbeddingGemma 2) serves OpenAI's `POST /v1/embeddings`, with `encoding_format` `float` or `base64`, and `dimensions` where the model is Matryoshka-trained (Qwen3: 32 up to 1024, EmbeddingGemma 2: 128 up to 768).
With its projector attached (`--with media=<mmproj>`), EmbeddingGemma 2 also takes inputs that are arrays of content parts, `text`, `image_url`, `input_audio` and `video_url`, each array embedded as one vector.
A reranker (Qwen3-Reranker, LFM2.5-ColBERT) serves `POST /v1/rerank` in the llama.cpp, Jina and Cohere shape: `query`, `documents`, `top_n`, `return_documents`.
Qwen3-Reranker's `relevance_score` is a probability; LFM2.5-ColBERT's is an unbounded MaxSim sum (about 28 to 30 out of 32), so rank by it and never threshold it.
A speech-to-text model serves `POST /v1/audio/transcriptions`.
A model that speaks (LFM3-Omni with its projector) may also answer chat in speech, in OpenAI's shape: `modalities: ["text", "audio"]` with `audio.format` `wav` or `pcm16`, the reply's `message.audio` carrying the speech and its transcript.
The modalities are allowed, not required: the system prompt steers the choice, and a reply in text alone comes back as plain `content`.
A stream carries `pcm16` chunks and the transcript in `delta.audio`; its words go out once the first speech does, or as `delta.content` if the reply never speaks.
A later turn refers back to a spoken reply by its `audio.id`, and it replays exactly as the model spoke it, for an hour.
`audio.voice` does not steer a chat reply: the model speaks in its own voice.
A language asked for in the system prompt is a request the model may not honour: it can answer in that language, in English, or in text alone.

A decision model (Liquid's d1 and d1-Omni, vLLM Semantic Router's d3) answers yes/no, choice and rating questions about an input with probabilities, in one forward pass and without generating text.
It serves `POST /v1/systemone` in llama.cpp's System One shape: `state` (a text, any other JSON value, or `null` with `files` alone), `files` with images, audio and video as base64 `data:` URIs, and `questions` of type `noul`, `choice` or `score`.
Each question is answered as if asked alone, unless `"joint": true`, vLLM's field, asks for the model's joint reading: d1 and d1-Omni then read the state once for all of the questions, faster, an answer free to shift with the questions beside it; d3 answers each question alone either way.
A `score` is the expected level, the probability-weighted mean of the levels, on every face; `/v1/models` lists only the modalities the loaded model really reads.

Loopback is the default.
Non-loopback binding requires `--api-key`.
Concurrency, body, generation and stalled-write limits have explicit CLI flags.
Run `jinfer server --help` for the full contract.

## Models and capabilities

Architecture dispatch comes from providers on the classpath.

| Family | Capabilities |
|--------|--------------|
| Gemma 4 | chat, vision with an mmproj (E2B, E4B, 12B), E2B conformer audio, MTP |
| EmbeddingGemma 2 | embeddings of text, and of images, audio and video with its mmproj |
| Qwen 3 | embeddings, reranking |
| Qwen 3.5 | chat, vision, MTP, decisions (d3), ternary weights (PrismML Ternary Bonsai 2 and 2.5) |
| Qwen 4 | chat, vision with an mmproj, MTP with an `mtp-*.gguf` |
| LFM 2.5 | chat, embeddings, ColBERT reranking, VL projection |
| LFM3 | chat, vision (LFM3-VL, Omni), audio input and spoken replies (Omni), decisions (d1, d1-Omni) |
| Laguna XS 2.1 | chat |
| Mellum 2 | chat |
| Inkling 2 Mini | chat, vision |
| Ling 3 | chat |
| Llama family | chat (Llama, Ministral, MiniCPM, SmolLM3, Granite) |
| MiniCPM5 MoE | chat |
| Mistral Multimodal Embed (Clipstral) | embeddings of text, images and video (with vision companion) |
| gpt-oss, Nemotron-H | chat |
| Inflect | speech synthesis |
| Kokoro 82M | speech synthesis |
| Parakeet | speech recognition |

GGUF support: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, MXFP4, NVFP4, Q1_0, Q2_0, PQ2_0, PTQ1_0, TQ1_0, TQ2_0.
Split GGUFs (`<name>-00001-of-0000N.gguf` and subsequent parts) load as one model from any shard path.

### Capability → artifact

| Capability | Artifact | Notes |
|------------|----------|-------|
| chat / instruct | `jinfer-<model>` | per-architecture port |
| embeddings | `jinfer-lfm2`, `jinfer-qwen3`, `jinfer-gemma-embedding2`, `jinfer-clipstral` | `EmbeddingModel`; server `/v1/embeddings` |
| reranking | `jinfer-lfm2` (ColBERT), `jinfer-qwen3` | `Reranker`; server `/v1/rerank` |
| vision | `jinfer-gemma4`, `jinfer-inkling2`, `jinfer-lfm2`, `jinfer-lfm3`, `jinfer-qwen35`, `jinfer-qwen4exp` | `--with media=<clip.gguf>` |
| audio input | `jinfer-gemma4`, `jinfer-lfm3` | E2B conformer; LFM3-Omni, 16 kHz |
| speech synthesis | `jinfer-inflect2`, `jinfer-kokoro` | CLI `speak`; Kokoro needs a voice GGUF and eSpeak on `PATH` |
| spoken replies | `jinfer-lfm3` | LFM3-Omni, 24 kHz; `Modality.AUDIO` on a chat request, server `modalities: ["text", "audio"]` |
| speech recognition | `jinfer-parakeet` | mono 16 kHz; CLI `transcribe`, server `/v1/audio/transcriptions` |
| MTP speculation | `jinfer-gemma4`, `jinfer-qwen35`, `jinfer-qwen4exp` | embedded MTP head, or an `mtp-*.gguf` beside the model |
| decisions | `jinfer-decision` over `jinfer-lfm3`, `jinfer-qwen35` | typed questions; CLI `server`, `/v1/systemone` |
| prompt cache | `jinfer-cache` | sessions + checkpoint tree + JKVF |
| hub + downloads | `jinfer-hub` | `owner/repo` in any case, `modelscope.cn/...` |

Add `jinfer-models-all` for every provider, or individual `jinfer-<model>` artifacts. `Models.load` discovers present providers and names the missing artifact when an architecture is unsupported.

### Version catalog (BOM)

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>com.qxotic</groupId>
      <artifactId>jinfer-bom</artifactId>
      <version>0.4.1</version>
      <type>pom</type>
      <scope>import</scope>
    </dependency>
  </dependencies>
</dependencyManagement>
```

After the import, declare jinfer artifacts without versions. The BOM also pins the substrate (`jota`, `jam`, `toknroll`, `gguf`, `safetensors`, `json`).

Attach multimodal projectors by capability, and serve the model:

```bash
java --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED \
  -jar jinfer/jinfer-cli/target/jinfer.jar \
  --model unsloth/gemma-4-E2B-it-GGUF:Q8_0 \
  --with media=unsloth/gemma-4-E2B-it-GGUF/mmproj-F32.gguf \
  server
```

Clients send images as `image_url` content parts and audio as `input_audio` parts in `/v1/chat/completions`, as base64 `data:` URIs.
`chat` and `instruct` send text only, so they refuse `--with media` instead of loading a projector they would never use.

Companion roles (e.g. `media=<clip.gguf>` and `speculation=<mtp.gguf>`) are declared by the architecture port and validated at load.

## Models from a hub

Java framework builders keep remote and local sources explicit: `model(String)` accepts a model
reference, while `modelPath(Path)` accepts a local GGUF file and never touches the network. A
URL is not a model reference: a hub page's URL is refused with the reference to use instead, and any
other is downloaded by you and passed as a path. Companions follow the
same rule: `companion(capability, String)` accepts a model reference and
`companionPath(capability, Path)` accepts a local file.

Model references use one of these forms:

```text
unsloth/gemma-4-E2B-it-GGUF:Q8_0
unsloth/gemma-4-E2B-it-GGUF/mmproj-F32.gguf
unsloth/gemma-4-E2B-it-GGUF@main/mmproj-F32.gguf
hf.co/unsloth/gemma-4-E2B-it-GGUF:Q8_0          the host, written out
modelscope.cn/Qwen/Qwen3-0.6B-GGUF:Q8_0         another source
```

The host is optional and defaults to `hf.co`. Name one to reach another source. A host-less
reference never swallows a local path: an existing file of that name wins, anything spelled like a
path is a path, and `owner/model.gguf` is a path too, since no repository is named after a model
file. Pass local files to `modelPath(...)`.

A reference with no quant uses llama.cpp's `Q4_K_M` default so the same shorthand selects the same
file in both tools. Jinfer's best-supported quant is `Q8_0`, so the examples pin it explicitly.

Downloads are resumable and checksum-verified. Warm resolution makes no request. `JINFER_MODELS` moves the cache, `HF_TOKEN` unlocks gated repos, `JINFER_OFFLINE=1` (or `-Djinfer.offline`) forbids network access.

```bash
java -jar jinfer/jinfer-cli/target/jinfer.jar pull ggml-org/stories15M_MOE:Q8_0
java -jar jinfer/jinfer-cli/target/jinfer.jar list
```

Downloads happen only while a model reference resolves, before anything loads; once a model is loaded, inference never touches the network.
Media codecs decode only caller-provided local files or bytes, and the server refuses remote media URLs.

## Memory safety: confined arenas are refused

`Arena.ofConfined()` is refused for jinfer weights and state: loading a model or creating a state with one throws `IllegalArgumentException`.

Jinfer is multi-threaded by design.
Even when configured to use a single worker, execution may run on a different thread from the arena's owner - for example, a worker in a custom pool or a native pthread.
A confined arena permits access only from its owning Java thread; reducing the worker count or serializing calls does not satisfy that requirement.
Raw-address and native kernels bypass the JDK's confinement checks, so a confined arena would corrupt memory without a `WrongThreadException`.

The check runs once per weight mapping or state construction, never per generated token or kernel call.
It allocates a zero-byte buffer on the calling thread, then checks whether that buffer is accessible from another thread; it does not test concurrent allocation.
The temporary, never-started probe thread is local to the check; no `Thread` is retained in a static field.
Custom allocators may treat zero-byte allocations differently from real buffers, so the probe certifies the arena, not every buffer a custom allocator hands out.

Use `Arenas.newCrossThread()` for the runtime default, or `Arena.ofShared()`, `Arena.ofAuto()` or `Arena.global()`.
Custom state allocators must return cross-thread-accessible memory for **every** allocation.
Keep caller-owned arenas alive until all models, states and operations borrowing them have finished; closing borrowed memory during inference is also unsafe.
A state still permits only one operation at a time.

## Prompt caching

`PromptCache` combines:

- bounded retained conversation states for append-only continuation
- a content-addressed checkpoint tree under a byte budget
- optionally one persisted catalog, read-only or growing

Every restore stops one position short and re-ingests the last token, so logits stay fresh. Misses recompute. Incompatible model identities cannot match.

Framework users need only `retainedSessions(n)`, `promptCache(path)`, and `withCachedPrompt(...)`; see the [LangChain4j](/jinfer/langchain4j#cached-prompts) and [Spring AI](/jinfer/spring-ai#prompt-caching) guides. The CLI exposes `--cache file.jkv` (growing) and `--cache-ro file.jkv` (read-only).

## Copying a context

A state copies into a fresh one over the same weights through the model's `CheckpointCodec`, the one the prompt cache uses:

```java
static <S extends ContextState> S copy(ContextModel<?, ?, S> model, S source) {
    CheckpointCodec<S> codec = model.checkpointCodec().orElseThrow();
    int n = source.position();
    S copy = model.newState(source.contextCapacity(), source.batchCapacity());
    try (Arena checkpoint = Arena.ofShared()) {
        MemorySegment blob = checkpoint.allocate(codec.byteSize(n));
        codec.capture(source, 0, n, blob);
        codec.restore(copy, 0, n, blob);
    }
    copy.resumeAt(n);
    return copy;
}
```

The copy takes the KV rows and any recurrent state, so it continues exactly where the source stands, with its own memory.
Every chat model has a codec; embedders and rerankers need none, since their state keeps nothing between calls.

A copy carries no logits: sample its next token from the source's, or feed it your own tokens.
Best-of-n prefills once and branches at the first token:

```java
model.ingest(source, Batch.prefill(prompt));
int[] firsts = sample(model.logits(source), n);    // your sampler: n draws from one distribution
for (int first : firsts) {
    var branch = copy(model, source);
    model.ingest(branch, Batch.step(first));         // fresh logits from here on
}
```

## The same knob at each face

One engine, five faces: the Java API, the CLI, the OpenAI-compatible server and the two framework providers.
A knob a face inherits keeps that face's name - `max_tokens` is OpenAI's, `maxOutputTokens` LangChain4j's, `maxTokens` Spring AI's `ChatOptions` - and a knob jinfer adds is named the same on every face.
This table is the translation.

| concept | Java API | CLI | server | LangChain4j | Spring AI |
|---|---|---|---|---|---|
| context capacity: the usable context of this model or state, what you set | `contextCapacity` (`ChatEngine`, `PromptCache.Options`) | `--context-capacity`, `-c` | `n_ctx` in `/props` | `contextCapacity` | `contextCapacity`, `spring.ai.jinfer.chat.context-capacity` |
| max context length: what the checkpoint was trained for, the ceiling of the above | `ContextConfiguration.maxContextLength()`; `PromptCache.Options.MAXIMUM_CONTEXT` (-1) selects it | `-c max` or `-c -1` selects it | `n_ctx_train` in `/props` | `contextCapacity(-1)` selects it | same |
| embedding width, Matryoshka models | `outputDimension` on `LoadedEmbedder.embed` and `embedAll` | - | `dimensions` per request | `dimensions` per request; builder `dimensions` for every call | `EmbeddingOptions.dimensions` per call; builder `dimensions`, `spring.ai.jinfer.embedding.dimensions` for every call |
| max output tokens | `Request.maxOutputTokens` | `--max-output-tokens` | `max_tokens`, `max_completion_tokens` | `maxOutputTokens` | `maxTokens` |
| temperature, top-p, top-k, min-p, seed | `Sampling` | `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed` | `temperature`, `top_p`, `top_k`, `min_p`, `seed` | builder, per request `JinferChatRequestParameters` | `JinferChatOptions` |
| thinking | `Request.thinking` | `--think` | `chat_template_kwargs.enable_thinking` | `thinking` | `thinking` |
| reasoning budget | `Request.maxReasoningTokens` | `--max-reasoning-tokens` | `max_reasoning_tokens` | `maxReasoningTokens` | `maxReasoningTokens` |
| grammar (raw GBNF) | `Request.grammar` | - | `grammar` | `JinferChatRequestParameters.grammar` | `JinferChatOptions.grammar` |
| speculation depth | `ChatEngine.speculationDepth` | `--speculation-depth` | `--speculation-depth` at start | `speculationDepth` | `speculationDepth` |
| prompt cache on disk | `PromptCache.Options.withCatalog` | `--cache`, `--cache-ro` | `--cache`, `--cache-ro` at start | `promptCache` | `promptCache` |
| structured output | `Request.grammar` from `Grammar.schemaGbnf` | - | `response_format` | `AiServices` return type, described to the model in one line (`describeSchema`) | `outputSchema`, described by Spring AI's own converters, never by the provider |
| decision questions answered independently | `DecisionModel.decideIndependently`, `Decisions.askIndependently` (`decide` and `ask` take them the model's own way) | - | the default (`"joint": true` for the model's own way) | `independent(true)` | `independent(true)`, `spring.ai.jinfer.decision.independent` |
| decision context capacity | `DecisionModel.newState(capacity)` | `--context-capacity`, `-c` | `--context-capacity` at start (`context_capacity` in `/props`) | `contextCapacity` | `contextCapacity`, `spring.ai.jinfer.decision.context-capacity` |

## Performance and observability

- Vector API kernels run on x86 and ARM. JAM is selected automatically when present.
- Prompt ingestion is batched. Generation uses one serial state per pipeline; build another pipeline on the same loaded weights for parallel inference.
- Threads: `-Djinfer.threads` (default: physical cores) sizes the one pool every kernel and jam backend runs on; there is no other thread knob.
- Prompt cache: `-Djinfer.cache.sessions` (default: 4) is how many conversations stay warm, `-Djinfer.cache.budget` (default: 2g, as `-Xmx` spells sizes) bounds the KV blocks kept, 0 switching the block layer off; the CLI, the server and libjinfer read both, the LangChain4j and Spring AI builders take them as arguments.
- JFR events cover load, queue/prefill/decode/TTFT, cache state, media projection, and MTP. The packaged `jinfer.jfc` enables aggregate events and leaves per-token decode off.
- The server exports request outcomes, phase timings, token counters, and cache/media gauges at `/metrics`.

For JVM runs, `hotspot_compile_commands` holds the current inlining hints for hot Vector API helpers.

## Native image

GraalVM Native Image 25.0.4 or newer:

From the repository root:

```bash
make native
./bin/jinfer --model ./model.gguf chat
```

`PRELOAD_GGUF=model.gguf make native` embeds load metadata/tokenizer data for faster startup. Media decoding uses ffmpeg in the native image, so `java.desktop` is not pulled in.

## Scope

jinfer performs inference. It does not train, fine-tune, or quantize. GPU matmul can come from a JAM backend, but jinfer is not a CUDA/Metal graph runtime.

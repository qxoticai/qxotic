# jinfer-isolated (experimental)

Runs jinfer chat, embedding and reranking models in a supervised **child JVM**, so a native crash while loading or running them (a kernel, a GPU driver, a jota backend) fails the calls in flight instead of killing your JVM.
It is the service level of [`jota-backend-isolated`](../../jota/jota-backend-isolated/README.md): the child loads the model from its path, so weights never cross the process boundary; only requests, streamed deltas, completions, vectors and scores do.

It is part of the jinfer reactor but not deployed and not in `jinfer-bom`, since `jota-backend-isolated` is not published.
It changes no existing jinfer code.

```bash
mvn -pl jinfer/jinfer-isolated -am install -DskipTests   # from the root, once: jota-backend-isolated and the jinfer modules
mvn -pl jinfer/jinfer-isolated verify                     # this module's tests
```

## Use

```java
try (IsolatedChatEngine engine = IsolatedChatEngine.open(LoadSpec.of(Path.of("model.gguf")))) {
    ChatEngine.Completion c = engine.complete(
            ChatEngine.Request.of(List.of(Message.user("hello")), Sampling.GREEDY),
            ChatEngine.ReplySink.of(delta -> System.out.print(delta.text())));
} catch (IsolatedCrashException e) {
    log.warn(e.report().summary());   // exit code, signal, hs_err header, stderr tail
}
```

`IsolatedChatEngine.complete` takes and returns the same `ChatEngine.Request`, `ReplySink` and `Completion` as a local `ChatEngine`:
- deltas and media reach the sink on the calling thread, as locally;
- `ReplySink.cancelled()` is checked on every item and every 50 ms; a cancel stops the generation in the child, which still returns its cancelled `Completion`;
- a sink that throws ends the generation and the call throws that exception;
- an `IllegalArgumentException`, `IllegalStateException` or `UnsupportedOperationException` from the child's engine is rethrown as that type (cause: the `IsolatedRemoteException` with the child's stack trace);
- a reply's `Verbatim` record travels both ways, so the next turn hits the session the child retained.

`LoadSpec` says what to load: the model file, companions (`withCompanion("mmproj", path)`), prompt-cache settings (`withCache`, `withCatalog`), `withSpeculationDepth`, or a custom `EngineFactory` class on the child's classpath (`withFactory`).
Paths are resolved by the child, which runs in the parent's working directory.

`IsolatedChatEngine.open(spec, config, maxRestarts, window)` takes an `IsolationConfig` (JVM options such as `-Xmx`, environment such as `CUDA_VISIBLE_DEVICES`, log directory, heartbeat, call timeout action); `open(spec)` uses the defaults and allows 3 crashes within 5 minutes.
`childConfig(config)` adds what a jinfer child needs: `--add-modules=jdk.incubator.vector` when the parent has it, and the parent's `jinfer.*` and `jota.*` system properties.
Several models can share one child with `new IsolatedChatEngine(supervisor, spec)` (or `IsolatedEmbedder`, `IsolatedReranker`) over a supervisor you own (and on which you may `enableWarmSpare()`); `close()` then unloads the model and leaves the child running.

## Behind LangChain4j and Spring AI

`IsolatedChatEngine` implements `ChatBackend` (in `jinfer-chat`), the interface `ChatEngine` implements too, so the providers take it as is:

```java
var engine = IsolatedChatEngine.open(LoadSpec.of(Path.of("model.gguf")));
try (var model = JinferChatModel.builder().backend(engine).build()) {   // LangChain4j or Spring AI
    String answer = model.chat("Hello");
}
```

What `ChatBackend` adds to `complete`, and how the isolated engine does it:
- `prepare(request)` runs in the child and returns a handle; request errors are thrown there, on the caller's thread. The child keeps the prepared request until `complete(prepared, sink)` or `close()`. A request prepared in a child that has since been restarted is refused ("prepare it again").
- `stream(runnable)` runs on one parent-side thread.
- `definePrompt` and `speculationDepth` are sent to the child and replayed in every restarted child; `freezePrompts` is written by the child.
- `tokenizer()` is built in the parent from the GGUF's metadata, without weights (`EngineFactory.tokenizer`); `thinkingPolicy` and `plansMediaPositions` come with the load, `mediaPositions` and `requireThinkingRenderable(false)` ask the child.

`jinfer-server` takes a `ChatBackend`; what it reads beyond chat (raw `/v1/completions`, the model card's modalities, `/props`, cache metrics) is the second interface `ServingBackend`, which `IsolatedChatEngine` implements too: the facts (modalities, context capacity, trained context, vocabulary, block caching, speculation readiness) come with the load reply, `prepareRaw` is prepared in the child like `prepare`, and `speculationDepth()`, `cacheSample()` and `mediaCacheSample()` are one `servingState` call each (a restarted child's counters start again from zero).
`Server.start(IsolatedChatEngine.open(spec), config)` serves the model from the child.

## Embeddings and reranking

```java
try (IsolatedEmbedder embedder = IsolatedEmbedder.open(LoadSpec.of(Path.of("embed.gguf")));
        IsolatedReranker reranker = IsolatedReranker.open(LoadSpec.of(Path.of("rerank.gguf")))) {
    List<float[]> vectors = embedder.embedAll(List.of(embedder.documentPrefix() + "some text"));
    double[] scores = reranker.score("the query", List.of("doc one", "doc two"));
}
```

Both have the shape `jinfer-server`'s retrieval transport uses: `IsolatedEmbedder` gives `dimension`, `minimumDimension`, `contextCapacity`, `queryPrefix` / `documentPrefix` (the caller frames retrieval texts, as with `LoadedEmbedder`), `modalities`, `embedAll(texts, dimension, sink)` and `embed(parts, dimension, sink)` for one input of text and media; `IsolatedReranker` gives `defaultInstruction`, `hasInstructionSlot` and `score(instruction, query, documents, sink)` (null instruction: the default).
The child loads them with `Models.loadEmbedder` (companion `media`: a projector) and `Models.loadReranker` into an arena freed on unload, over one state of `LoadSpec.contextCapacity()` positions (null: 4096, capped by the model; -1: the model's maximum).

## After a crash

- The call in flight (and any other call to the same child) throws `IsolatedCrashException`.
- The next call restarts the child; a start hook loads the `LoadSpec` again. With a warm spare, the spare has already loaded it.
- What lived in the child's memory is gone: retained sessions, cached prompt blocks, the KV cache. The next request recomputes its prompt; a JKVF catalog on disk (`withCatalog`) still serves its prefixes.
- After `maxRestarts` crashes within the window the supervisor gives up and every call throws `IsolatedException`.

## Wire

Service `llm` in the child (`LlmService`, found by `ServiceLoader`), methods `load(id, kind, spec) -> model info`, `complete(id, request) -> STREAM of deltas and media, then the completion`, `embedAll(id, dimension, texts) -> tokens and vectors`, `embed(id, dimension, parts) -> tokens and vector`, `score(id, instruction, query, documents) -> tokens and scores`, `unload(id)`.
All but `load` and `unload` travel in an `Envelope`: the body inline in the frame, or above `jinfer.isolated.inlineLimitBytes` (1 MiB) in a pooled shared memory file (`/dev/shm` on Linux) the child keeps mapped; `embedAll` also reserves its vectors' bytes in that file when they are above the limit, and the child writes them there.
Payloads are written field by field with `Wire` (`ChatWire`); tool definitions, call arguments and template kwargs travel as JSON text through `JsonCodec`, so integers come back as `Long`.
Roles and channels decode to the shared constants (`Role.USER`, `Channel.CONTENT`...), since callers compare them with `==`.

## Costs and limits

- A child start is a JVM start plus the model load; the per-token cost is one frame (tens of µs), measured as nothing against a 4B model's decode (same time in and out of process).
- A request above `jinfer.isolated.inlineLimitBytes` (1 MiB by default: media, large batches) and a large batch of vectors travel through a pooled shared memory file instead of the message frame (read once per call at the parent, so the setting is taken when the model is opened).
- The child runs one call at a time (`serverThreads` 1): concurrent requests queue there, as they would on one `ChatEngine`'s generation lock.
- Chat completion, embeddings and reranking are served; `ChatEngine`'s `prepare` / `encode` / prompt definition, speech and transcription models are not.
- The `ChatEngine` telemetry (JFR events, cache gauges) is recorded in the child, not in the parent.

## Tests

- `ChatWireTest`: requests (every content and media kind, tools, forced tools, kwargs, stops, `Verbatim`), completions (with and without speculation, cancelled), stream items and load specs round-trip.
- `IsolatedChatEngineTest`, with a weightless test model in a real child (`TestEngineFactory`): streaming on the calling thread, a cancel returning the cancelled completion, a throwing sink, the child killed (SIGKILL) mid-generation then the model reloaded by the next call, a failing load, two engines over one shared child.
- `IsolatedRetrievalTest`, with fake models: an embedder (info, widths, Matryoshka reduction, text and media parts), every body and vector forced through shared memory (limit 0, files reused across calls), a chat request with an image through shared memory, a reranker with the default and a given instruction, an embedder and a reranker in one child killed between calls and both reloaded, a failing load.
- `IsolatedChatEngineIntegrationTest` (tag `integration`, skipped without the model): a real GGUF answers, the second turn is served from the child's session, the child killed mid-generation, the next call reloads and answers from a fresh state.
  `mvn -pl jinfer/jinfer-isolated verify -Dsurefire.excludedGroups= -Dgroups=integration -Djinfer.isolated.test.model=/path/model.gguf` (Qwen3.5 4B Q4_K_S on CPU: 228 s).
- `IsolatedRetrievalIntegrationTest` (tag `integration`, skipped without the models): Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (Q8_0, from `jinfer/scripts/download-models.sh --only Qwen3-Embedding-0.6B-GGUF` / `--only Qwen3-Reranker-0.6B-GGUF`) in a child give the same token count, vectors (cosine > 0.999) and scores (±1e-3) as in process, and the same results again after the child is killed and reloaded (46 s).
- `IsolatedServingTest`: the `ServingBackend` part (facts equal to the same engine in process, raw prompts prepared in the child and their errors, cache readings and speculation depth) and a real `jinfer-server` over the child (`/props`, `/v1/completions`, `/v1/chat/completions`, `/metrics`).
- `IsolatedChatBackendTest`: the `ChatBackend` contract over a child (model info, parent-side tokenizer, prepare then complete, a prepared request closed uncompleted, prepare-time errors, a foreign prepared request, child-checked settings, the streaming thread, settings replayed and prepared requests refused after a restart), and LangChain4j's `JinferChatModel.builder().backend(engine)`: blocking chat, streaming, token counting, refused load settings, the engine closed with the model.

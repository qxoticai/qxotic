<h1 align="center">jinfer</h1>

<p align="center"><strong>AI, in a jar</strong></p>

<div align="center">
  <a href="https://openjdk.org/projects/jdk/25/"><img src="https://img.shields.io/badge/Java-25%2B-007396?logo=java&logoColor=white" alt="Java 25+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg?logo=apache" alt="License: Apache 2.0"></a>
  <a href="https://www.graalvm.org/latest/reference-manual/native-image/"><img src="https://img.shields.io/badge/GraalVM-Native_Image-F29111?labelColor=00758F" alt="GraalVM Native Image"></a>

`jinfer` stands for "**J**VM **Infer**ence": a low-level AI inference engine for the JVM.  
No sidecar process, Docker containers, Python, ONNX or HTTP requests involved.  
AI on the JVM, just a Maven dependency away.

</div>

## Highlights

- **Multimodal support.** Vision, audio, video, embeddings for RAG, text-to-speech, speech-to-text.
- **Decisions.** Yes/no, choice and rating answers with probabilities in one forward pass, from Liquid AI's d1 and vLLM Semantic Router's d3.
- **Supports popular Java AI frameworks.** [LangChain4j](jinfer-langchain4j/README.md) and
  [Spring AI](jinfer-spring-ai/README.md) providers and an [OpenAI-compatible server](./jinfer-server).
- **Top performance.** Efficient prompt caching, speculative decoding, Matryoshka embeddings and optional hand-tuned native kernels from [JAM](../jam), with a performant Vector API fallback.
- **Constrained generation.** Models can only emit tokens that follow the specified schema.
- **First-class support for GraalVM's Native Image.** Self-contained binaries with millisecond startup.

## Supported architectures

| Family | Capabilities | Artifact |
|--------|--------------|----------|
| [Google Gemma 4](https://deepmind.google/models/gemma/gemma-4) | chat, vision, audio, MTP | `jinfer-gemma4` |
| [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) | embeddings of text, images, audio and video, seven tasks | [`jinfer-gemma-embedding2`](jinfer-gemma-embedding2/README.md) |
| [Liquid AI LFM 2.5](https://www.liquid.ai/blog/introducing-lfm2-5-the-next-generation-of-on-device-ai) | chat, vision, embeddings, reranking | `jinfer-lfm2` |
| [Liquid AI LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | chat, vision (LFM3-VL), vision, audio input and spoken replies (LFM3-Omni) | `jinfer-lfm3` |
| [Liquid AI d1](https://huggingface.co/LiquidAI/d1-2B-GGUF) | decisions about text, images and video (d1), and audio (d1-Omni) | `jinfer-lfm3` |
| [OpenAI gpt-oss](https://openai.com/index/introducing-gpt-oss/) | chat | `jinfer-gptoss` |
| [Poolside Laguna XS 2.1](https://poolside.ai/blog/introducing-laguna-xs-2-1) | chat | `jinfer-laguna` |
| [JetBrains Mellum 2](https://blog.jetbrains.com/ai/2026/06/mellum2-goes-open-source-a-fast-model-for-ai-workflows/) | chat | `jinfer-mellum` |
| [Thinking Machines Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | chat, vision | `jinfer-inkling2` |
| [Meta Llama 3+](https://github.com/meta-llama/llama-models) | chat | `jinfer-llama` |
| [IBM Granite 4.1+](https://www.ibm.com/granite) | chat | `jinfer-llama` |
| [Mistral AI Ministral 3](https://mistral.ai/news/mistral-3) | chat | `jinfer-llama` |
| [Mistral AI Multimodal Embed](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) | embeddings of text, images and video | [`jinfer-clipstral`](jinfer-clipstral/README.md) |
| [Hugging Face SmolLM3](https://huggingface.co/blog/smollm3) | chat | `jinfer-llama` |
| [inclusionAI Ling 3](https://github.com/inclusionAI/Ling) | chat | `jinfer-bailingmoe3` |
| [OpenBMB MiniCPM5](https://github.com/OpenBMB/MiniCPM) | chat | `jinfer-llama` |
| [OpenBMB MiniCPM5 MoE](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | chat | `jinfer-minicpm5moe` |
| [Alibaba Qwen 3](https://qwen.ai/blog?id=qwen3) | embeddings, reranking | `jinfer-qwen3` |
| [Alibaba Qwen 3.5+](https://qwen.ai/blog?id=qwen3.5) | chat, vision, MTP | `jinfer-qwen35` |
| [Alibaba Qwen 4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | chat, vision, MTP | `jinfer-qwen4exp` |
| [vLLM Semantic Router d3](https://huggingface.co/ggml-org/vllm-d3-mini-GGUF) | decisions about text and images (d3-edge, d3-lite, d3-nano and d3-mini) | `jinfer-qwen35` |
| [PrismML Ternary Bonsai 2 and 2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | chat, vision, MTP, in 2-bit and ternary weights (`Q2_0`, `PQ2_0`, `PTQ1_0`) | `jinfer-qwen35` |
| [NVIDIA Nemotron-H](https://arxiv.org/abs/2504.03624) | chat | `jinfer-nemotronh` |
| [Owen Song's Inflect](https://github.com/owenawsong/Inflect) | speech synthesis | `jinfer-inflect2` |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | speech synthesis | `jinfer-kokoro` |
| [NVIDIA Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | speech recognition | `jinfer-parakeet` |

A model split with llama.cpp's `llama-gguf-split` loads as one model: name any of its parts, or its quant.

Supported quantizations: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`, `TQ1_0`, `TQ2_0` and the dense `F32`, `F16`, `BF16`.  
Jinfer recommends `Q8_0` for its balance of quality and performance.

## Run the demos

The demos and examples use [JBang](https://www.jbang.dev/).

```bash
cd jinfer/examples/scripts

jbang Chat.java "Invent a tiny language for talking to houseplants."   # streaming text
jbang Json.java "Ada Lovelace, born 1815 in London."                   # schema-perfect JSON
jbang Narrate.java photo.jpg                                           # vision, then speech
jbang Detect.java street.jpg "person, bicycle, traffic light"          # annotated PNG
```

Start with `Chat.java`, which downloads a 1B model. `Detect.java` uses a 12B vision model, so
expect a longer download. The [full gallery](examples/scripts/README.md) also covers semantic
search, reranking, logic puzzles and prompt-cache accounting.

## Use it from Python or C

`jinfer-native` builds jinfer as a shared library with a C API, `libjinfer`, and ships a Python package over it: chat, embeddings, reranking, speech and transcription with no server and no Java visible.
Requests and responses are OpenAI's chat.completions JSON, so `jinfer.OpenAI(ref)` is a drop-in for code written against the OpenAI SDK.
See [jinfer-native](jinfer-native/README.md) and the [docs page](../docs/jinfer/native.md).

```python
import jinfer

model = jinfer.load("LiquidAI/LFM2.5-350M-GGUF:Q8_0")
print(model.chat("What is the capital of France?").text)
```

## Use it from Java

Import the BOM once:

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

Add one API binding and one model family (`jinfer-models-all` for all model architectures):

```xml
<dependency>
  <groupId>com.qxotic</groupId>
  <artifactId>jinfer-langchain4j</artifactId>
</dependency>
<dependency>
  <groupId>com.qxotic</groupId>
  <artifactId>jinfer-lfm2</artifactId>
</dependency>
```

To spawn and use a model:

```java
try (var model = JinferChatModel.builder()
        .model("LiquidAI/LFM2.5-350M-GGUF:Q8_0")
        .build()) {
    System.out.println(model.chat("What is the answer to the ultimate question of life, the universe, and everything?"));
}
```

A model reference is defined as `[provider.com/]owner/repository[@revision][/path][:quant]`, downloaded once from Hugging Face and cached.  
Other providers and hosts are supported, for example `modelscope.cn/Qwen/Qwen3-0.6B-GGUF:Q8_0`.
Use `.modelPath(Path modelPath)` to specify a model file already on disk.
A URL is refused; the error shows the reference to use instead.

Run with `--add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED`, and add
`jam-native` at runtime scope to accelerate matrix multiplications.  
If native libraries cannot be used or loaded, use `jam-vector` instead to accelerate matrix multiplications; it provides pure Java execution, end to end.

## Examples

The snippets below use the [LangChain4j](jinfer-langchain4j) integration. The [Spring AI](jinfer-spring-ai/README.md) integration covers the same features.
For the `AiServices` examples, also add `dev.langchain4j:langchain4j:1.24.0` to your dependencies.

**Streaming.**

```java
interface Assistant { TokenStream chat(String message); }

Assistant assistant = AiServices.create(Assistant.class, model.streaming());

assistant.chat("Tell me a haiku about rivers.")
        .onPartialResponse(System.out::print)
        .onError(Throwable::printStackTrace)
        .start();
```

**Structured output.** The generation is constrained to the schema, so the result cannot come back
malformed:

```java
record Person(String name, int age, String city) {}

interface PersonExtractor { Person extract(String text); }

Person p = AiServices.create(PersonExtractor.class, model)
        .extract("Johann is 42 and lives in Munich."); // Person[name=Johann, age=42, city=Munich]
```

To constrain the output to a specific shape instead of a POJO, pass a [GBNF grammar](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md):

```java
var response = model.chat(ChatRequest.builder()
        .messages(UserMessage.from("Extract the person as JSON: " + text))
        .parameters(JinferChatRequestParameters.builder().grammar(GRAMMAR).build())
        .build());
```

**Tool calling.**

```java
class Weather {
    @Tool("Current weather for a city")
    String weather(@P("city") String city) { return "18C, sunny in " + city; }
}

interface WeatherAssistant { String chat(String message); }

WeatherAssistant assistant = AiServices.builder(WeatherAssistant.class)
        .chatModel(model)
        .tools(new Weather())
        .build();

assistant.chat("What's the weather in Zurich?");   // calls weather("Zurich"), then answers
```

**Vision.** Multimodal models attach their encoder as a companion, following llama.cpp's `mmproj`
convention:

```java
try (var gemma = JinferChatModel.builder()
        .model("unsloth/gemma-4-12b-it-GGUF:Q8_0")
        .companion("media", "unsloth/gemma-4-12b-it-GGUF/mmproj-F32.gguf")
        .build()) {

    var answer = gemma.chat(UserMessage.from(
            ImageContent.from(Path.of("photo.png").toUri()),
            TextContent.from("What is in this picture?")));

    System.out.println(answer.aiMessage().text());
}
```

Media is decoded locally and projected into embeddings. `jinfer` does not fetch media during
inference.

**Embeddings and reranking.** No vector service or reranking endpoint is required.

```java
EmbeddingModel embeddings = JinferEmbeddingModel.builder()
        .model("Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0")
        .build();

ScoringModel reranker = JinferScoringModel.builder()
        .model("mradermacher/Qwen3-Reranker-0.6B-GGUF:Q8_0")
        .build();
```

**Decisions.** A decision model answers yes/no, choice and rating questions about an input with probabilities, in one forward pass and without generating text.
`jinfer-decision` puts typed questions over it:

```java
try (Arena arena = Arenas.newCrossThread()) {
    Path path = ModelStore.standard().resolve("LiquidAI/d1-2B-GGUF:Q8_0");
    DecisionModel model = Models.loadDecisionModel(path, arena);
    Decisions decisions = Decisions.of(model);                   // immutable, share it freely
    try (ContextState state = model.newState(2048)) {            // reused call after call
        Team team = decisions.ask(state, ticket, Question.choice("Which team should handle this?", Team.class))
                .selectedOption();                                // Team.BILLING

        var refund = Question.predicate("Is the customer asking for a refund?");
        var urgency = Question.rating("How urgent is this?", "Can wait", "This week", "Today", "Right now");
        Answers answers = decisions.ask(state, ticket, refund, urgency);
        answers.get(refund).isYes();                              // true
        answers.get(urgency).mean();                              // 2.2
    }
}
```

`ask` takes several questions the way the model was trained to, with no isolation between them guaranteed.
On d1 and d1-Omni it reads the input once for up to 16 questions, several times faster, and an answer can then shift with what is asked beside it and in which order.
`askIndependently` answers every question as if it were asked alone, on every model: use it when an answer must not depend on the others, as in evaluations or cached answers.
A call runs in the caller's state, one call at a time per state: open one state per thread over the same model to run side by side.
d3 is not trained to read questions together, so both give the same answers on it.

The input can hold images, audio and video beside its text, as the same `Content` parts a chat message is made of.
The model reads them through its projector, the `mmproj-*.gguf` file of its repository, loaded as the `media` companion:

```java
ModelStore hub = ModelStore.standard();
DecisionModel model = Models.loadDecisionModel(
        hub.resolve("LiquidAI/d1-2B-GGUF:Q8_0"),
        arena,
        Map.of("media", hub.resolve("LiquidAI/d1-2B-GGUF/mmproj-d1-2B-F16.gguf")));
try (ContextState state = model.newState(0)) {
    List<Content> claim = List.of(
            new Content.Media(ImageCodec.load(Path.of("parcel.jpg"))),
            new Content.Text("Claim #4411: the customer says the parcel arrived damaged."));
    Decisions.of(model).ask(state, claim, Question.predicate("Does the photo show a damaged parcel?")).isYes();
}
```

d1 reads images and video, d1-Omni also listens; d3 reads images.
All three read an input's media before its text, whatever their order in the list.

**Prompt caching.** Prefill a long system prompt once and reload it after a restart:

```java
JinferChatModel support = base.withCachedPrompt(List.of(SystemMessage.from(INSTRUCTIONS)), tools);

support.chat("How do I reset my password?");   // the instructions are already in the KV cache
base.saveCachedPrompts(Path.of("personas.jkv"));
```

**Speculative decoding.** Models that ship a draft head (e.g. Gemma 4, Qwen 3.5, Qwen 4) can draft with it.
It is off by default; a depth turns it on (`--speculation-depth 4` on the command line).
The heads of Gemma 4 and Qwen 4 are separate files, attached as the `speculation` companion:

```java
try (var gemma = JinferChatModel.builder()
        .model("unsloth/gemma-4-E2B-it-GGUF:Q8_0")
        .companion("speculation", "unsloth/gemma-4-E2B-it-GGUF/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf")
        .speculationDepth(4)
        .build()) { ... }
```

This provides a speed-up only when the draft head guesses well, and that depends on the text, not the model.
Measured on Gemma 4 E2B Q8_0 on a 16-core CPU: lists 2.0x, code 1.7x, prose 0.9x; chat prose on a Q4_K_M checkpoint fell to 0.4x.

**Text-to-speech.**

```java
try (var speech = JinferSpeechModel.builder()
        .model("remixerdec/Inflect-Nano-v2-GGUF:Q8_0")
        .companion("lexicon", "remixerdec/Inflect-Nano-v2-GGUF/lexicon.bin")
        .build()) {

    var audio = speech.synthesize("Hello from local Java inference.").audio();

    Files.write(Path.of("hello.wav"), audio.binaryData());
}
```

**Speech-to-text.** Transcription with word timing, faster than realtime on the CPU:

```java
try (var transcriber = JinferTranscriptionModel.builder()
        .model("mudler/parakeet-cpp-gguf/tdt-0.6b-v3-q8_0.gguf")
        .build()) {

    System.out.println(transcriber.transcribe(Path.of("speech.wav")).text());
}
```

The same model behind the CLI's `transcribe` command handles audio files, while `server` serves an
OpenAI-compatible `POST /v1/audio/transcriptions` (multipart; `response_format` of `json`,
`text`, or `verbose_json` with word timestamps).

**Spoken replies.** A request names what its reply is made of: text (the default), text and audio, or audio alone.
Text and audio is a spoken reply with its transcript, audio alone is speech without one: the request decides, as in LiquidAI's reference and llama.cpp, never the prompt.
LiquidAI's voice-chat prompt, "Respond with interleaved text and audio.", shapes short spoken answers; a text-only reply under it can stop mid-sentence, so it belongs with requests that speak.
A request without audio is answered in text and never switches on its own.
A model refuses a request only when it can produce none of the outputs, so a model without a voice answers text and audio in text:

```java
ChatEngine.Completion reply = engine.complete(
        ChatEngine.Request.builder(messages, sampling)
                .output(Modality.TEXT, Modality.AUDIO)   // speech and its transcript
                .build(),
        new ChatEngine.ReplySink() {
            @Override public void on(ChatEngine.Delta delta) { show(delta.text()); }
            @Override public void onMedia(Media part) { play((Media.Audio) part); } // 24 kHz
        });
```

Each 80 ms part reaches `onMedia` as it is spoken, and `cancelled()` stops the reply.
A reply that spoke carries its words as its text and the speech as a `Content.Media` audio whose caption is the transcript, the words it spoke.
Every reply carries how it was said, a `Verbatim` record on the `Message`: the prompt's reply prefix and every generated id, a speech frame as `Verbatim.FRAME` with its codes aside, stamped with the model that said it.
When the conversation continues, the template writes the record in place of the turn (`PromptWriter.replay`), so the model reads back exactly what it wrote and the prompt cache recognizes the stream it holds; a turn from another model, or one edited since, renders from its parts.
A message's media is one part, `Content.Media`: an image, audio or video the caller gives the model, keyed to the prompt cache.
A reply's parts are its stream folded, in the order the model wrote them: a run of reasoning is one `Content.Reasoning`, a call claimed while thinking sits between the runs it interrupted, and `Message.reasoning()` joins the runs as `text()` joins the text.
Text to speech is the same call: the family's reading instruction (LFM3's is "Perform TTS in English using a female voice.") as the system turn, the text as the user's, and `Modality.AUDIO` alone.
The speech draws from the request's `Sampling` seed, so a seeded reading is reproducible, sample for sample.

**Streaming transcription.** Feed audio as it arrives and poll the evolving transcript; text
behind the commit horizon no longer changes, and `finish()` equals the offline transcript:

```java
try (var state = parakeet.newState(); var stream = parakeet.stream(state)) {
    while (capturing) {
        stream.feed(nextPcmChunk);
        display(stream.partial().text());
    }
    System.out.println(stream.finish().text());
}
```

Or from a microphone straight through the CLI, live partials on stderr:

```bash
ffmpeg -nostats -loglevel error -f avfoundation -i ":0" -ar 16000 -ac 1 -f s16le - \
  | jinfer -m parakeet.gguf transcribe - --raw-pcm
```

On a terminal the partials render as one status line updated in place; redirected stderr gets one
line per partial instead, so scripts can follow along.

## Chat CLI

To test different models, a simple CLI is bundled that can chat with all the supported models.
It is published as a single executable jar, so [JBang](https://www.jbang.dev/) runs it without a
checkout, in this mode and in the server, transcription and speech synthesis modes:

```bash
jbang jinfer@qxoticai chat --model LiquidAI/LFM2.5-350M-GGUF:Q8_0
```

JBang keeps the version it resolved first; `jbang --fresh jinfer@qxoticai --version` moves it to the latest release.

From a checkout, build it and run the jar:

```bash
mvn -pl jinfer/jinfer-cli -am package -DskipTests

java \
  --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED \
  -jar jinfer/jinfer-cli/target/jinfer.jar \
  --model LiquidAI/LFM2.5-350M-GGUF:Q8_0 \
  chat
```

## Text-to-speech CLI

Use `speak` with a speech model and `--output` to write a 16-bit PCM WAV:

```bash
jbang jinfer@qxoticai -m remixerdec/Inflect-Nano-v2-GGUF:Q8_0 \
  --with lexicon=remixerdec/Inflect-Nano-v2-GGUF/lexicon.bin \
  speak "Hello world." --output hello.wav --speed 1.2

jbang jinfer@qxoticai -m simonfxr/kokoro.cpp-GGUF/kokoro-82m-q8_0.gguf \
  --with voice=simonfxr/kokoro.cpp-GGUF/voices/kokoro-voice-af_heart.gguf \
  speak "Hello from Kokoro." --output kokoro.wav
```

Local model and companion paths work too.
Kokoro requires a `voice` companion; Inflect2 takes its pronunciation lexicon via `--with lexicon=<path|ref>`, and without one it needs `espeak-ng` on the `PATH`.
`--speed` selects a positive speaking-rate multiplier within the model's supported range; omitted, it uses the model's default.
Without `--output`, speech is played after synthesis.

Use `--stream` to start playback with the first clip while later clips are synthesized:

```bash
jinfer -m inflect.gguf speak "Hello world."
jinfer -m inflect.gguf speak "Hello world. Here is the next sentence." --stream
```

Both playback modes support Linux, macOS and Windows:

| Platform | Playback backend | Requirement |
|----------|------------------|-------------|
| Linux | `aplay`, falling back to `ffplay` if unavailable | Install ALSA utilities or FFmpeg with `ffplay` |
| macOS | `afplay`, falling back to `ffplay` if unavailable | `afplay` is built in |
| Windows | Windows PowerShell's `.NET SoundPlayer`, falling back to `ffplay` if unavailable | Windows PowerShell is built in |

Streaming feeds continuous PCM on Linux; macOS and Windows play WAV clips while synthesizing one clip ahead.
Players must be available on `PATH`; a player that launches but fails reports its error.
Choose playback or `--output`; they cannot be combined.
Use `--stream` to enable streaming or `--no-stream` to disable it; these switches take no values.

`speak -` reads UTF-8 text from stdin, and `--output -` writes WAV bytes to stdout, with diagnostics on stderr:

```bash
jinfer -m inflect.gguf speak - --output - < story.txt > story.wav
```

The same flags work with the executable jar shown above.

## OpenAI-compatible server

A simple OpenAI-compatible server is also provided.  
Multimodal models can attach their audio/image projector with `--with media=<clip.gguf>`; clients then send images or audio as base64 `data:` URIs in `/v1/chat/completions`.
Only the server uses a projector: `chat` and `instruct` send text only. Pass `--help` for more details.

```bash
mvn -pl jinfer/jinfer-cli -am package -DskipTests

java \
  --add-modules jdk.incubator.vector \
  --enable-native-access=ALL-UNNAMED \
  -jar jinfer/jinfer-cli/target/jinfer.jar \
  --model LiquidAI/LFM2.5-2.6B-GGUF:Q8_0 \
  --context-capacity 65536 \
  server
```

The server runs by default at `localhost:54154`, to verify it works:
```shell
curl -s http://127.0.0.1:54154/v1/chat/completions \
    -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

### Structured output

Chat Completions accepts `response_format` with type `text`, `json_object`, or `json_schema`.
For `json_schema`, the server describes the schema in a system instruction and constrains the generated answer with a grammar.
The question itself need not mention JSON or name the fields.
The instruction applies to the final answer, so tools can still be called before answering.
Schema support follows `Grammar.fromSchema`'s supported subset, and `strict: true` does not widen it.
A schema using a constraint the grammar cannot enforce (numeric bounds, `pattern`, `allOf`, `uniqueItems`, `additionalProperties` other than `false`, …) is refused with a 400 naming the keyword, instead of being enforced only in part.

```shell
curl -s http://127.0.0.1:54154/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "max_tokens": 256,
    "reasoning_effort": "none",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "capital",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"],
          "additionalProperties": false
        }
      }
    }
  }'
```

For `/v1/responses`, use `text.format: {"type":"json_schema","name":"capital","strict":true,"schema":{...}}` and `max_output_tokens`.
Both APIs support streaming structured output.
In `json_object` mode, a system or user message must explicitly request JSON.

A token budget can interrupt a document before it is valid JSON.
Chat Completions reports `finish_reason: "length"`; Responses reports `status: "incomplete"` with `incomplete_details.reason: "max_output_tokens"`, and streams `response.incomplete` as its terminal response event.
Check termination before parsing partial output; typed SDK parsers may raise when a document is incomplete.

## GraalVM Native Image

From the repository root:

```bash
make native
./bin/jinfer --model ./model.gguf chat
```

One self-contained binary, instant startup. Requires GraalVM Native Image 25.0.4+.
An application's own native image, plain Java, LangChain4j or Spring Boot, needs no flags either: jinfer's jars carry their native-image configuration, the kernels' vector width included.

> [!IMPORTANT]
> **`jinfer` does not use `jota`'s Tensor API**, instead, it uses `jota`'s low-level memory APIs, which also support CuTe nested layouts and strong encapsulation, but without multi-backend kernel generation.  
> The first `jinfer` prototype was written using the Tensor API but could only get up to ~70%-90% of the tokens/s compared to hand-written kernels.  
> To achieve this already sub-par performance, the code used the Tensor API, but instead of pristine, beautiful code, it was rather complex and ugly; naive code using the Tensor API only reached a mere ~30%. The `jota` (tensor) compiler was no match for the hand-written kernels.  
> The transformer architecture has been optimized A LOT, the popular implementations consist of a few hand-written kernels optimized for the hardware and we already reached the point where the hardware is being optimized for the transformer.  
> No matter how many compiler tricks (and I know some) to borderline magic I poured into the jota's (tensor) compiler, I couldn't beat the hand-written kernels.  
> I just postponed the effort... I dropped the pure, beautiful approach and accepted the pragmatic complexity, all in the name of better performance.  
> Having sub-par performance for the `jinfer` MVP was a no-go, this is something that cannot be hidden under the _"JVM is safe, thus slower"_ carpet. I decided to go with the hand-written kernels and drop GPU support for now.
> I still have hope, that the Tensor API could be re-introduced gradually later on in `jinfer`. There are some components that are performant using the pristine Tensor API with a decent (tensor) compiler.  
> **Advice for compiler hobbyists:** If you are designing, implementing, or planning to, a tensor DSL or programming language for accelerators or custom hardware ... top performance **requires** access to the hardware in a specialized way e.g. via intrinsics, escape hatches, dialects and custom extensions ...  there's no one true language/DSL, portability and performance hardly come together. The one language/DSL to rule them all, is only a fantasy. This is obvious, but sometimes we get blinded by biases and hubris; don't.

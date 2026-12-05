# Tok'n'Roll GGUF Loader

Loads Tok'n'Roll `Tokenizer` instances from GGUF files (llama.cpp format).

## Maven

```xml
<dependency>
  <groupId>com.qxotic</groupId>
  <artifactId>toknroll-gguf</artifactId>
  <version>0.4.0</version>
</dependency>
```

## Quick Start

```java
import com.qxotic.format.gguf.GGUF;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.nio.file.Path;

GGUFTokenizerLoader loader = GGUFTokenizerLoader.createBuilderWithBuiltins().build();

// From a local .gguf file
Tokenizer t = loader.fromLocal(Path.of("/models/model.gguf"));

// From Hugging Face
Tokenizer hf = loader.fromHuggingFace("unsloth", "Llama-3.2-1B-Instruct-GGUF",
    "Llama-3.2-1B-Instruct-Q8_0.gguf");

// From ModelScope
Tokenizer ms = loader.fromModelScope("Qwen", "Qwen3-8B-GGUF",
    "qwen3-8b-Q8_0.gguf");

// From a pre-parsed GGUF instance
GGUF metadata = GGUF.read(Path.of("/models/model.gguf"));
Tokenizer gguf = loader.fromGGUF(metadata);

// Encode and decode
int[] tokens = hf.encodeToArray("Hello, world!");
String decoded = hf.decode(tokens);
```

## Examples by model family

```java
GGUFTokenizerLoader loader = GGUFTokenizerLoader.createBuilderWithBuiltins().build();

// Meta Llama 3
Tokenizer llama = loader.fromHuggingFace("unsloth", "Llama-3.2-1B-Instruct-GGUF",
    "Llama-3.2-1B-Instruct-Q8_0.gguf");

// Google Gemma 4
Tokenizer gemma = loader.fromHuggingFace("unsloth", "gemma-4-E2B-it-GGUF",
    "gemma-4-E2B-it-Q8_0.gguf");

// Qwen 3.6
Tokenizer qwen = loader.fromHuggingFace("unsloth", "Qwen3.6-35B-A3B-GGUF",
    "Qwen3.6-35B-A3B-Q8_0.gguf");

// Kimi 2.6 (ModelScope)
Tokenizer kimi = loader.fromModelScope("unsloth", "Kimi-K2.6-GGUF",
    "BF16/Kimi-K2.6-BF16-00001-of-00046.gguf");
```

## Extending

Register custom model factories, pre-tokenizers, and normalizers:

```java
GGUFTokenizerLoader loader = GGUFTokenizerLoader.createBuilderWithBuiltins()
    // tokenizer.ggml.model
    .registerModelFactory("my-model", gguf -> myModel)
    // tokenizer.ggml.pre
    .registerPreTokenizer("my-pre", gguf -> mySplitter)
    .registerNormalizer("my-pre", gguf -> myNormalizer)
    .build();
```

Use `createEmptyBuilder()` to start with an empty registry and register only what you need.

## Configuration

| Key | Purpose |
|---|---|
| `toknroll.cache.root` / `TOKNROLL_CACHE_ROOT` | Cache directory for downloaded GGUF metadata |
| `toknroll.huggingface.token` / `HF_TOKEN` | Hugging Face authentication token |
| `toknroll.modelscope.token` / `MODELSCOPE_TOKEN` | ModelScope authentication token |

## Tested Models

Token-perfect against each model's own tokenizer, with the [known divergences](#known-divergences) below, tested against tokenizers from 19 model vendors:

- **OpenAI** - tiktoken (GPT-2, GPT-3.5, GPT-4, GPT-4o), gpt-oss
- **Google** - Gemma 4, EmbeddingGemma 2
- **Alibaba** - Qwen 3.5+
- **Liquid AI** - LFM 2.5, LFM 3
- **OpenBMB** - MiniCPM5, MiniCPM5 MoE
- **Moonshot AI** - Kimi 2.5+, Kimi K3
- **DeepSeek** - DeepSeek 3.2, DeepSeek 4
- **Mistral AI** - Tekken
- **IBM** - Granite 4+
- **Meta** - Llama 3+
- **Hugging Face** - SmolLM3
- **NVIDIA** - Nemotron 3
- **Z.ai** - GLM 5.1
- **MiniMax** - M2.7
- **Xiaomi** - MiMo V2
- **Poolside** - Laguna XS 2.1, Laguna S 2.1
- **inclusionAI** - Ling 3.0, Ling 3.1
- **Thinking Machines** - Inkling 2
- **JetBrains** - Mellum 2

Other models are likely to work but are not tested against the Hugging Face or llama.cpp reference tokenizers.

## Raw text and special tokens

`encode` takes its input as raw text: no added token is matched, special or not, as with tiktoken's `encode_ordinary`.
`Specials.of(tokenizer).encode(tokenizer, text)` matches every added token in the text and substitutes its id, as Hugging Face's `encode` and llama.cpp with `parse_special` do.
Use it for text you wrote, such as a rendered chat template, never for a user's text.
Each mode is parity-tested against its own reference: `encode` against the reference with its added tokens switched off, `Specials` against the reference as it is.

## Known divergences

Where llama.cpp differs from the model's own tokenizer, Tok'n'Roll follows the model's tokenizer:

- llama.cpp's case-rewriting regexes for gpt-oss, Nemotron, Kimi and Inkling 2 split words at non-ASCII capitals.
- llama.cpp's Laguna regex cuts `\r` from `\n`.
- llama.cpp matches gpt-oss's Harmony control tokens even in raw text.
- llama.cpp retypes a normal token named like an end-of-generation marker (Qwen2's `</s>`) as a control token, so `parse_special` matches it.

---
sidebar_position: 1
---

# GGUF

**GGUF for the JVM.** Read and write [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) files, the binary format [llama.cpp](https://github.com/ggml-org/llama.cpp) uses to store model weights and metadata, in pure Java. Zero dependencies, Java 11+, GraalVM native-image ready.

## What is GGUF?

GGUF (GGML Universal Format) packs a large language model into one binary file:

- **Metadata:** key-value pairs describing the model (name, architecture, context length, tokenizer info, ...)
- **Tensor information:** names, shapes and data types for each weight tensor
- **Tensor data:** the weight values themselves, usually quantized

This library handles the format parsing and provides type-safe access to metadata and tensor information.

:::info Library scope

**Metadata and tensor layout only.** This library does **not** read or write tensor payload bytes (you do that yourself, at offsets it provides), perform inference, or do quantization math. That keeps it small, focused and dependency-free. For inference, see [jinfer](/jinfer).

:::

## Quick Start

A complete example reading a GGUF file and accessing its contents:

```java
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import java.nio.file.Path;

// Read the GGUF file
GGUF gguf = GGUF.read(Path.of("model.gguf"));

// Access metadata
String name = gguf.getValue(String.class, "general.name");
int contextLength = gguf.getValueOrDefault(int.class, "llama.context_length", 4096);

// List tensors
for (TensorEntry tensor : gguf.getTensors()) {
    System.out.println(tensor.name() + ": " + tensor.ggmlType());
}

// Get specific tensor info
TensorEntry weights = gguf.getTensor("token_embd.weight");
long filePosition = gguf.absoluteOffset(weights);
long byteSize = weights.byteSize();
```

### Inspect a Local Model

Simple program to inspect a GGUF file on disk:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/UtilitySnippets.java" tag="inspector-complete"
```

Usage:

```bash
java GGUFInspector.java model.gguf
```

## Installation

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

<Tabs>
  <TabItem value="maven" label="Maven">

```xml
<dependency>
    <groupId>com.qxotic</groupId>
    <artifactId>gguf</artifactId>
    <version>0.4.1</version>
</dependency>
```

  </TabItem>
  <TabItem value="gradle" label="Gradle">

```groovy
implementation 'com.qxotic:gguf:0.4.1'
```

  </TabItem>
  <TabItem value="mill" label="Mill">

```scala
mvn"com.qxotic:gguf:0.4.1"
```

  </TabItem>
</Tabs>

## Reading GGUF Files

### From a Local File

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/ReadingSnippets.java" tag="read-path"
```

### A Split Model

llama.cpp's `llama-gguf-split` writes a model as `<name>-00001-of-0000N.gguf` and the files numbered after it.
`GGUF.splitPaths` takes any one of them, or a single-file model, and returns every part path in order (pure path rule, no I/O).
The first part's header holds the model's metadata.

```java
List<Path> parts = GGUF.splitPaths(Path.of("model-00002-of-00003.gguf"));
GGUF first = GGUF.read(parts.get(0));
System.out.println("Architecture: " + first.getString("general.architecture"));
for (int i = 0; i < parts.size(); i++) {
    GGUF header = i == 0 ? first : GGUF.read(parts.get(i));
    System.out.println(parts.get(i) + ": " + header.getTensors().size() + " tensors");
}
```

### From a ByteChannel

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/ReadingSnippets.java" tag="read-channel"
```

### From Hugging Face

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/UtilitySnippets.java" tag="read-from-huggingface"
```

Usage:

```java
GGUF gguf = readFromHuggingFace("TheBloke", "Llama-2-7B-GGUF", "llama-2-7b.Q4_K_M.gguf");
```

## Accessing Metadata

### Getting Values

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/MetadataSnippets.java" tag="metadata-access"
```

### Unsigned Types

GGUF stores unsigned integer types (UINT8, UINT16, UINT32, UINT64), but Java doesn't have unsigned primitive types. When reading unsigned values, use the corresponding signed type and conversion methods if you need to work with values larger than the signed maximum.

**Type Mapping:**

| GGUF Type | Java Type | Notes |
|-----------|-----------|-------|
| UINT8 | `byte` | Values 0-255 stored as -128 to 127 |
| UINT16 | `short` | Use `Short.toUnsignedInt()` if needed |
| UINT32 | `int` | Use `Integer.toUnsignedLong()` if needed |
| UINT64 | `long` | Use `Long.toUnsignedString()` for display |

Example reading an unsigned 64-bit parameter count:

```java
long paramCount = gguf.getValue(long.class, "general.parameter_count");
String display = Long.toUnsignedString(paramCount);
```

### Default Values

Use `getValueOrDefault()` when a key might not exist and you want to provide a fallback:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/MetadataSnippets.java" tag="metadata-or-default"
```

### Checking for Keys

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/MetadataSnippets.java" tag="metadata-check"
```

### Listing All Keys

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/MetadataSnippets.java" tag="metadata-keys"
```

## Working with Tensors

### Tensor Information

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorSnippets.java" tag="tensor-access"
```

### Getting a Specific Tensor

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorSnippets.java" tag="tensor-info"
```

The `offset()` is relative to `gguf.getTensorDataOffset()`. The actual file position is:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorSnippets.java" tag="tensor-offset"
```

### Reading Tensor Data

:::info

**Reading Tensor Bytes:** This library provides tensor offsets and sizes, but does **not** read tensor data. You read the bytes yourself using the approaches below.
:::

#### Read tensor data into a ByteBuffer

For smaller tensors, allocate a heap-based ByteBuffer:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorDataSnippets.java" tag="read-tensor-bytebuffer"
```

#### Using a Memory-Mapped ByteBuffer

For large models, memory mapping is more efficient as the OS loads data on-demand:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorDataSnippets.java" tag="read-tensor-mmap"
```

:::tip

**Memory Mapping on Windows:** On Windows, memory-mapped files keep the file locked until the buffer is garbage collected.
Use `buffer.clear()` and `System.gc()` if you need to modify or delete the file after reading.
:::

#### Reading Multiple Tensors

When reading all tensors, reuse the channel:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/TensorDataSnippets.java" tag="read-all-tensors"
```

## Quantization Types

| Type | Bits/Weight | Block Size | Description |
|------|-------------|------------|-------------|
| F32 | 32 | 1 | Full 32-bit float |
| F16 | 16 | 1 | Half precision |
| Q4_0 | 4.5 | 32 | 4-bit quantization |
| Q5_0 | 5.5 | 32 | 5-bit quantization |
| Q8_0 | 8.5 | 32 | 8-bit quantization |
| Q4_K | 4.5 | 256 | K-quantized 4-bit |
| Q6_K | 6.56 | 256 | K-quantized 6-bit |
| Q2_0 | 2.25 | 64 | 2-bit codes -1, 0, +1, +2 |
| PQ2_0 | 2.125 | 128 | PrismML: Q2_0 codes at a 128-element block |
| PTQ1_0 | 1.75 | 128 | PrismML: ternary, TQ1_0 packing at a 128-element block |
| Q1_0 | 1.125 | 128 | 1-bit sign quantization |

The table shows common types; `GGMLType` lists every type the reader accepts, with its block layout.
PQ2_0 and PTQ1_0 use the ids the PrismML llama.cpp fork reserves, not upstream GGML ids.

## Writing GGUF Files

### Basic Writing

Write a complete GGUF file (metadata only):

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/WritingSnippets.java" tag="write-file"
```

### Creating New Files

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/BuildingSnippets.java" tag="builder-create"
```

### Modifying Existing Files

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/BuildingSnippets.java" tag="builder-modify"
```

### Alignment

Tensor data must start at aligned byte boundaries for efficient CPU/GPU access. The alignment value must be a power of 2 (default: 32 bytes). Padding is added automatically between tensors:

```
[Tensor 1 Data][padding][Tensor 2 Data][padding][Tensor 3 Data]
               ^^^^^^^^               ^^^^^^^^
               aligned to 32 bytes    aligned to 32 bytes
```

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/BuildingSnippets.java" tag="builder-alignment"
```

### Tensor Offsets

When building a GGUF file, tensor offsets specify where each tensor's data begins in the file. These offsets are relative to the start of the tensor data section (after all metadata).

**When modifying existing files**, you typically want to re-compute tensor offsets automatically:

- Adding or removing metadata changes the tensor data section's starting position
- Changing alignment requires re-calculating padding between tensors
- Adding or removing tensors changes the layout

By default, `build()` automatically re-computes offsets. Use `build(false)` only if you need to preserve exact offsets from the original file (e.g., when making metadata-only changes where tensor data positions must not change).

```java
// Default: automatically re-compute offsets
GGUF gguf = builder.build();

// Or explicitly
GGUF gguf = builder.build(true);

// Preserve original offsets (use with caution)
GGUF gguf = builder.build(false);
```

### Writing Tensor Data

This library writes GGUF metadata only. Tensor data must be written separately after the metadata.

:::note

**Writing Metadata Only:** `GGUF.write()` writes only the metadata section (up to `tensorDataOffset`). It does not truncate the file. If the output file already exists and contains tensor data, that data will remain in the file beyond the metadata. To create a clean file with metadata only, truncate the channel after writing.
:::

#### Writing from ByteBuffer

Write metadata, then seek to the tensor's position and write the data:

```snippet path="gguf/src/test/java/com/qxotic/format/gguf/snippets/WritingSnippets.java" tag="write-tensor-buffer"
```

#### Writing Multiple Tensors

When writing all tensors, loop through and write each at its offset:

```java
try (FileChannel channel = FileChannel.open(Path.of("output.gguf"),
        StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
    GGUF.write(gguf, channel);

    for (TensorEntry tensor : gguf.getTensors()) {
        ByteBuffer data = getTensorData(tensor.name()); // your data source
        channel.position(gguf.absoluteOffset(tensor));
        channel.write(data);
    }
}
```

## Error Handling

The library throws `GGUFFormatException` for invalid GGUF files:

- **Corrupted files**: Invalid magic number, version mismatch, truncated data
- **Format violations**: Tensor names longer than 64 UTF-8 bytes (the writer stops at 63, the most ggml loads), more than 4 dimensions, unaligned offsets
- **Type mismatches**: Wrong metadata value types for keys the format defines, such as `general.alignment`
- **Duplicate entries**: Duplicate tensor names or metadata keys
- **Mis-sized tensors**: Each tensor's byte size, from its shape and type, must fill its slot exactly: up to the next tensor with alignment padding only, the first tensor at the start of the data.
  A tensor may lie wholly inside another or share its bytes (Q and K as views of a stacked QK tensor); tensors that cross, or gaps of an alignment or more, are refused.

`GGUFFormatException` extends `IllegalArgumentException`.
Reading a metadata value with `getValue` as a type other than the one stored throws `ClassCastException`, not `GGUFFormatException`.

```java
try {
    GGUF gguf = GGUF.read(Path.of("model.gguf"));
} catch (GGUFFormatException e) {
    System.err.println("Invalid GGUF file: " + e.getMessage());
}
```

## Thread Safety

:::info

**Concurrency:**
- `GGUF` instances are **immutable** and safe to share across threads
- `Builder` is **mutable** and not thread-safe - create a new Builder per thread
- `TensorEntry` objects are immutable value objects

:::

package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jota.distributed.program.ModelFingerprint;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.OptionalInt;
import java.util.SplittableRandom;

/** A small Llama with random F32 weights under GGUF tensor names, held in memory. */
final class SyntheticLlama implements AutoCloseable {

    final Llama.Configuration config;
    final RoPE.Schedule rope;
    final Map<String, MemoryView<MemorySegment>> tensors = new LinkedHashMap<>();
    private final Arena arena = Arena.ofShared();

    /**
     * @param biases add every optional bias
     * @param tied no {@code output.weight}: the head reuses the embedding
     */
    SyntheticLlama(Llama.Configuration config, boolean biases, boolean tied, long seed) {
        this.config = config;
        this.rope = RoPE.plain(config.ropeDimensionCount(), config.ropeTheta());
        MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
        SplittableRandom random = new SplittableRandom(seed);
        int dim = config.embeddingLength();
        int q = config.queryDim();
        int kv = config.kvDim();
        int hidden = config.hiddenDim();
        int vocab = config.vocabularySize();
        put(memory, random, "token_embd.weight", 1f, vocab, dim);
        put(memory, random, "output_norm.weight", 0.2f, dim);
        if (!tied) {
            put(memory, random, "output.weight", 0.3f, vocab, dim);
        }
        for (int l = 0; l < config.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            put(memory, random, p + "attn_norm.weight", 0.2f, dim);
            put(memory, random, p + "attn_q.weight", 0.3f, q, dim);
            put(memory, random, p + "attn_k.weight", 0.3f, kv, dim);
            put(memory, random, p + "attn_v.weight", 0.3f, kv, dim);
            put(memory, random, p + "attn_output.weight", 0.3f, dim, q);
            put(memory, random, p + "ffn_norm.weight", 0.2f, dim);
            put(memory, random, p + "ffn_gate.weight", 0.3f, hidden, dim);
            put(memory, random, p + "ffn_up.weight", 0.3f, hidden, dim);
            put(memory, random, p + "ffn_down.weight", 0.3f, dim, hidden);
            if (biases) {
                put(memory, random, p + "attn_q.bias", 0.1f, q);
                put(memory, random, p + "attn_k.bias", 0.1f, kv);
                put(memory, random, p + "attn_v.bias", 0.1f, kv);
                put(memory, random, p + "attn_output.bias", 0.1f, dim);
                put(memory, random, p + "ffn_gate.bias", 0.1f, hidden);
                put(memory, random, p + "ffn_up.bias", 0.1f, hidden);
                put(memory, random, p + "ffn_down.bias", 0.1f, dim);
            }
        }
    }

    /** Llama 3-like dimensions, plain Llama scaling. */
    static Llama.Configuration config(int layers) {
        return new Llama.Configuration(
                32, layers, 4, 2, 8, 61, 256, 1e-5f, 10_000f, 8, 48, 1f, 1f, 1f, 0f, 0, 0f, 0);
    }

    /** MiniCPM scales, SmolLM3 NoPE every 2nd layer, Mistral 3 attention temperature. */
    static Llama.Configuration variantConfig(int layers) {
        return new Llama.Configuration(
                32, layers, 4, 1, 8, 61, 256, 1e-5f, 500_000f, 6, 40, 3f, 0.7f, 2f, 0.1f, 4, 0f, 2);
    }

    private void put(
            MemoryAllocator<MemorySegment> memory,
            SplittableRandom random,
            String name,
            float scale,
            long... dims) {
        int n = 1;
        for (long d : dims) {
            n *= (int) d;
        }
        float[] values = new float[n];
        boolean norm = name.endsWith("norm.weight");
        for (int i = 0; i < n; i++) {
            float r = (float) (random.nextDouble() * 2 - 1) * scale;
            values[i] = norm ? 1f + r : r;
        }
        MemoryView<MemorySegment> view = Views.allocateF32(memory, dims);
        Views.copyFromArray(view, 0, values, 0, n, name);
        tensors.put(name, view);
    }

    Map<String, TensorInfo> infos() {
        Map<String, TensorInfo> map = new LinkedHashMap<>();
        tensors.forEach((name, view) -> map.put(name, TensorInfo.of(name, view)));
        return map;
    }

    ModelFingerprint fingerprint() {
        return LlamaPipeline.fingerprint("synthetic", config, infos());
    }

    ModelProgram program() {
        return LlamaPipeline.program(fingerprint(), config, infos());
    }

    /** The reference: jinfer's own {@code Llama} over the same views. */
    Llama reference() {
        return Llama.of(config, null, Llama.loadWeights(tensors, config, rope));
    }

    DistributedLlama.Weights driverWeights() {
        MemoryView<MemorySegment> embeddings = tensors.get("token_embd.weight");
        return new DistributedLlama.Weights(
                embeddings,
                tensors.get("output_norm.weight"),
                tensors.getOrDefault("output.weight", embeddings));
    }

    /** Adds llama3 RoPE frequency factors ({@code rope_freqs.weight}); see {@link #writeGguf}. */
    SyntheticLlama withRopeFreqs(float... factors) {
        MemoryView<MemorySegment> view =
                Views.fromFloatArray(MemoryAllocators.ofArena(arena), factors);
        tensors.put(LlamaCheckpoint.ROPE_FREQS, view);
        return this;
    }

    /**
     * Writes this model as a Llama GGUF (metadata of {@link #config}, F32 tensors). Read it with a
     * tokenizer of {@code vocabularySize} ids ({@link #tokenizer}).
     */
    void writeGguf(Path file) throws IOException {
        Llama.Configuration c = config;
        Builder b =
                Builder.newBuilder()
                        .putString("general.architecture", "llama")
                        .putString("general.name", "synthetic")
                        .putUnsignedInteger("llama.context_length", c.maxContextLength())
                        .putUnsignedInteger("llama.embedding_length", c.embeddingLength())
                        .putUnsignedInteger("llama.block_count", c.numberOfLayers())
                        .putUnsignedInteger("llama.attention.head_count", c.numberOfHeads())
                        .putUnsignedInteger(
                                "llama.attention.head_count_kv", c.numberOfKeyValueHeads())
                        .putUnsignedInteger("llama.feed_forward_length", c.hiddenDim())
                        .putUnsignedInteger("llama.rope.dimension_count", c.ropeDimensionCount())
                        .putFloat("llama.rope.freq_base", c.ropeTheta())
                        .putFloat("llama.attention.layer_norm_rms_epsilon", c.rmsNormEps());
        if (tensors.containsKey(LlamaCheckpoint.ROPE_FREQS)) {
            b.putString("llama.rope.scaling.type", "llama3");
        }
        long offset = 0;
        for (var e : tensors.entrySet()) {
            long[] dims = e.getValue().shape().toArray();
            long[] gguf = new long[dims.length];
            for (int i = 0; i < dims.length; i++) {
                gguf[i] = dims[dims.length - 1 - i];
            }
            b.putTensor(TensorEntry.create(e.getKey(), gguf, GGMLType.F32, offset));
            long bytes = e.getValue().shape().size() * Float.BYTES;
            offset += (bytes + 31) / 32 * 32;
        }
        GGUF gguf = b.build();
        GGUF.write(gguf, file);
        try (FileChannel out = FileChannel.open(file, StandardOpenOption.WRITE)) {
            long base = GGUF.read(file).getTensorDataOffset();
            for (TensorEntry t : gguf.getTensors()) {
                MemoryView<MemorySegment> v = tensors.get(t.name());
                ByteBuffer bytes =
                        v.memory()
                                .base()
                                .asSlice(v.byteOffset(), v.shape().size() * Float.BYTES)
                                .asByteBuffer();
                long at = base + t.offset();
                while (bytes.hasRemaining()) {
                    at += out.write(bytes, at);
                }
            }
        }
    }

    /** A tokenizer that only knows its vocabulary size (all the model loaders read). */
    Tokenizer tokenizer() {
        return tokenizer(config.vocabularySize());
    }

    static Tokenizer tokenizer(int size) {
        Vocabulary vocabulary =
                (Vocabulary)
                        Proxy.newProxyInstance(
                                SyntheticLlama.class.getClassLoader(),
                                new Class<?>[] {Vocabulary.class},
                                (proxy, method, args) -> {
                                    if (method.getName().equals("size")) return size;
                                    if (method.getName().equals("findId")) {
                                        return OptionalInt.empty(); // no special tokens
                                    }
                                    throw new UnsupportedOperationException(method.getName());
                                });
        return (Tokenizer)
                Proxy.newProxyInstance(
                        SyntheticLlama.class.getClassLoader(),
                        new Class<?>[] {Tokenizer.class},
                        (proxy, method, args) -> {
                            if (method.getName().equals("vocabulary")) return vocabulary;
                            throw new UnsupportedOperationException(method.getName());
                        });
    }

    @Override
    public void close() {
        arena.close();
    }
}

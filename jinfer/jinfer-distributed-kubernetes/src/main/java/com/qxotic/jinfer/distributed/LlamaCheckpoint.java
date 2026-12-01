package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jota.distributed.program.ModelFingerprint;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * What every rank reads from its copy of a Llama-family GGUF before any weight: configuration,
 * tensor table, fingerprint and the pipeline program. Metadata only: no tokenizer is built (workers
 * never need one), the vocabulary size comes from the GGUF ({@link #vocabularySize}).
 */
public record LlamaCheckpoint(
        GGUF gguf,
        String architecture,
        Llama.Configuration configuration,
        Map<String, TensorInfo> tensors,
        ModelFingerprint fingerprint,
        ModelProgram program) {

    /** Architectures whose graph is {@code Llama}'s. */
    public static final Set<String> ARCHITECTURES =
            Set.of("llama", "minicpm", "mistral3", "smollm3");

    public static final String ROPE_FREQS = "rope_freqs.weight";

    public static LlamaCheckpoint read(GGUF gguf) {
        String arch = gguf.getString("general.architecture");
        if (!ARCHITECTURES.contains(arch)) {
            throw new IllegalArgumentException(
                    "the distributed backend runs " + ARCHITECTURES + ", not '" + arch + "'");
        }
        Map<String, TensorInfo> tensors = LlamaPipeline.tensors(gguf);
        if (tensors.containsKey("blk.0.attn_qkv.weight")) {
            throw new IllegalArgumentException("Llama: fused QKV checkpoints are not supported");
        }
        Llama.Configuration config =
                Llama.readConfiguration(gguf, arch, vocabularySize(gguf, arch, tensors));
        String name = gguf.getStringOrDefault("general.name", arch);
        ModelFingerprint fingerprint = LlamaPipeline.fingerprint(name, config, tensors);
        return new LlamaCheckpoint(
                gguf,
                arch,
                config,
                tensors,
                fingerprint,
                LlamaPipeline.program(fingerprint, config, tensors));
    }

    /**
     * The vocabulary size every rank agrees on without a tokenizer: {@code <arch>.vocab_size}, else
     * the length of {@code tokenizer.ggml.tokens}, else the rows of {@code token_embd.weight}.
     */
    static int vocabularySize(GGUF gguf, String arch, Map<String, TensorInfo> tensors) {
        if (gguf.containsKey(arch + ".vocab_size")) {
            return gguf.getValue(int.class, arch + ".vocab_size");
        }
        if (gguf.containsKey("tokenizer.ggml.tokens")) {
            return gguf.getValue(String[].class, "tokenizer.ggml.tokens").length;
        }
        TensorInfo embeddings = tensors.get("token_embd.weight");
        if (embeddings == null || embeddings.dims().length != 2) {
            throw new IllegalArgumentException("missing tensor: token_embd.weight");
        }
        return Math.toIntExact(embeddings.dims()[0]);
    }

    /**
     * The configuration rank 0 runs with {@code tokenizer}: as {@link #configuration()}, with the
     * tokenizer's vocabulary size (validated against the metadata, as {@code Llama} does).
     */
    public Llama.Configuration configurationFor(Tokenizer tokenizer) {
        return Llama.readConfiguration(gguf, architecture, tokenizer.vocabulary().size());
    }

    /** The GGUF's own tokenizer (rank 0 only). */
    public Tokenizer loadTokenizer() {
        return GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
    }

    /** The RoPE schedule; loads {@code rope_freqs.weight} when the checkpoint has one. */
    public RoPE.Schedule rope(GgufWeights weights) {
        Map<String, MemoryView<MemorySegment>> freqs =
                tensors.containsKey(ROPE_FREQS)
                        ? weights.loadSegments(List.of(ROPE_FREQS))
                        : Map.of();
        return Llama.buildRope(gguf, architecture, configuration, freqs);
    }

    /** Rank 0's weights: embedding, final norm and classifier (the embedding when tied). */
    public DistributedLlama.Weights driverWeights(GgufWeights weights) {
        boolean tied = !tensors.containsKey("output.weight");
        List<String> names =
                tied
                        ? List.of("token_embd.weight", "output_norm.weight")
                        : List.of("token_embd.weight", "output_norm.weight", "output.weight");
        Map<String, MemoryView<MemorySegment>> views = weights.loadSegments(names);
        MemoryView<MemorySegment> embeddings = views.get("token_embd.weight");
        return new DistributedLlama.Weights(
                embeddings,
                views.get("output_norm.weight"),
                tied ? embeddings : views.get("output.weight"));
    }
}

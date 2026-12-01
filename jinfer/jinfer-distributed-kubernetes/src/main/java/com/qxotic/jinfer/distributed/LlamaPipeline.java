package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jota.DataType;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.Dim;
import com.qxotic.jota.distributed.program.ModelFingerprint;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.SegmentResources;
import com.qxotic.jota.distributed.program.SegmentRole;
import com.qxotic.jota.distributed.program.SegmentSpec;
import com.qxotic.jota.distributed.program.Step;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;

/**
 * The {@link ModelProgram} of a Llama-family model, cut for a pipeline: {@code embed} (rank 0), one
 * segment per layer, {@code head} (rank 0).
 *
 * <pre>
 * embed            token_embd                     -> hidden   [tokens, dim]
 * layer.i (i<L-1)  blk.i.*, K/V cache i  hidden   -> hidden   [tokens, dim]
 * layer.L-1        blk.L-1.*, K/V cache  hidden   -> finished [outputs, dim]  (K/V of every row,
 *                                                                              tail of the queried)
 * head             output_norm, output   finished -> logits (on rank 0)
 * </pre>
 *
 * Every rank builds the same program from its own copy of the checkpoint; {@link #fingerprint}
 * proves they read the same one.
 */
public final class LlamaPipeline {

    /** The ring input: residual rows of a micro-batch, F32 {@code [tokens, dim]}. */
    public static final String HIDDEN = "hidden";

    /**
     * The ring output: finished last-layer rows of the queried outputs, F32 {@code [outputs, dim]}.
     */
    public static final String FINISHED = "finished";

    /** Kernel of a full layer (attention + FFN). */
    public static final String LAYER_KERNEL = "llama.layer";

    /** Kernel of the last layer: K/V of every row, the lazy tail of the queried rows. */
    public static final String LAST_LAYER_KERNEL = "llama.lastLayer";

    /** Kernels of rank 0's segments; the driver runs them itself, the ring never does. */
    public static final String EMBED_KERNEL = "llama.embed";

    public static final String HEAD_KERNEL = "llama.head";

    /** Attribute of a layer step: the layer index. */
    public static final String LAYER = "layer";

    /** Fixed workspace allowance per stage (decode scratch, single-row buffers, slack). */
    private static final long FIXED_WORKSPACE = 1L << 20;

    private LlamaPipeline() {}

    /** Name of the F16 key cache of layer {@code l} (a per-sequence STATE buffer). */
    public static String keyCache(int l) {
        return "blk." + l + ".cache_k";
    }

    /** Name of the F16 value cache of layer {@code l} (a per-sequence STATE buffer). */
    public static String valueCache(int l) {
        return "blk." + l + ".cache_v";
    }

    /** The tensor table of a GGUF, by name. */
    public static Map<String, TensorInfo> tensors(GGUF gguf) {
        return tensors(gguf.getTensors());
    }

    public static Map<String, TensorInfo> tensors(Collection<TensorEntry> entries) {
        Map<String, TensorInfo> map = new LinkedHashMap<>();
        for (TensorEntry e : entries) {
            map.put(e.name(), TensorInfo.of(e));
        }
        return map;
    }

    /**
     * Identifies a checkpoint by its architecture, configuration and tensor table (names, types,
     * shapes): the same on every rank that reads the same file, without hashing gigabytes.
     */
    public static ModelFingerprint fingerprint(
            String name, Llama.Configuration config, Map<String, TensorInfo> tensors) {
        try {
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            sha.update(config.toString().getBytes(StandardCharsets.UTF_8));
            for (TensorInfo t : new TreeMap<>(tensors).values()) {
                sha.update(t.toString().getBytes(StandardCharsets.UTF_8));
                sha.update((byte) 0);
            }
            return new ModelFingerprint(name, HexFormat.of().formatHex(sha.digest()));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is missing", e);
        }
    }

    /** The program; {@code tensors} must hold every weight of the model. */
    public static ModelProgram program(
            ModelFingerprint model, Llama.Configuration config, Map<String, TensorInfo> tensors) {
        int dim = config.embeddingLength();
        int layers = config.numberOfLayers();
        BufferSpec hidden = BufferSpec.activation(HIDDEN, DataType.FP32, Dim.tokens(), Dim.of(dim));
        BufferSpec finished =
                BufferSpec.activation(FINISHED, DataType.FP32, Dim.outputs(), Dim.of(dim));
        long rowBytes = (long) dim * Float.BYTES;

        List<SegmentSpec> segments = new ArrayList<>();
        List<SegmentResources> resources = new ArrayList<>();

        TensorInfo embeddings = require(tensors, "token_embd.weight");
        segments.add(
                new SegmentSpec(
                        "embed",
                        EMBED_KERNEL,
                        SegmentRole.INPUT,
                        List.of(weight(embeddings), hidden),
                        null,
                        HIDDEN,
                        List.of(
                                new Step.KernelStep(
                                        EMBED_KERNEL,
                                        List.of(embeddings.name()),
                                        List.of(HIDDEN),
                                        Map.of()))));
        resources.add(
                new SegmentResources(
                        embeddings.byteSize(), 0, rowBytes, 0, rowBytes, 0)); // a gather per row

        for (int l = 0; l < layers; l++) {
            boolean last = l == layers - 1;
            List<TensorInfo> weights = layerWeights(tensors, l);
            List<BufferSpec> buffers = new ArrayList<>();
            List<String> inputs = new ArrayList<>();
            inputs.add(HIDDEN);
            long weightBytes = 0;
            long params = 0;
            for (TensorInfo t : weights) {
                buffers.add(weight(t));
                inputs.add(t.name());
                weightBytes += t.byteSize();
                params += t.elements();
            }
            buffers.add(
                    BufferSpec.state(
                            keyCache(l), DataType.FP16, Dim.context(), Dim.of(config.kvDim())));
            buffers.add(
                    BufferSpec.state(
                            valueCache(l), DataType.FP16, Dim.context(), Dim.of(config.kvDim())));
            buffers.add(hidden);
            if (last) {
                buffers.add(finished);
            }
            inputs.add(keyCache(l));
            inputs.add(valueCache(l));
            String kernel = last ? LAST_LAYER_KERNEL : LAYER_KERNEL;
            segments.add(
                    new SegmentSpec(
                            "layer." + l,
                            kernel,
                            SegmentRole.LAYER,
                            buffers,
                            HIDDEN,
                            last ? FINISHED : HIDDEN,
                            List.of(
                                    new Step.KernelStep(
                                            kernel,
                                            inputs,
                                            List.of(last ? FINISHED : HIDDEN),
                                            Map.of(LAYER, Integer.toString(l))))));
            resources.add(
                    new SegmentResources(
                            weightBytes,
                            2L * config.kvDim() * Short.BYTES,
                            scratchBytesPerToken(config),
                            FIXED_WORKSPACE + 2 * rowBytes,
                            rowBytes,
                            2.0 * params));
        }

        TensorInfo norm = require(tensors, "output_norm.weight");
        Optional<TensorInfo> output = Optional.ofNullable(tensors.get("output.weight"));
        // tied embeddings: the head reuses token_embd, which embed already holds on rank 0
        TensorInfo classifier = output.orElse(embeddings);
        List<BufferSpec> headBuffers = new ArrayList<>();
        headBuffers.add(weight(norm));
        output.ifPresent(t -> headBuffers.add(weight(t)));
        headBuffers.add(finished);
        segments.add(
                new SegmentSpec(
                        "head",
                        HEAD_KERNEL,
                        SegmentRole.OUTPUT,
                        headBuffers,
                        FINISHED,
                        null,
                        List.of(
                                new Step.KernelStep(
                                        HEAD_KERNEL,
                                        List.of(FINISHED, norm.name(), classifier.name()),
                                        List.of(),
                                        Map.of()))));
        long vocabBytes = (long) config.vocabularySize() * Float.BYTES;
        resources.add(
                new SegmentResources(
                        norm.byteSize() + output.map(TensorInfo::byteSize).orElse(0L),
                        0,
                        0,
                        vocabBytes + 2 * rowBytes,
                        rowBytes,
                        2.0 * classifier.elements()));
        return new ModelProgram(model, segments, resources);
    }

    /** Tensors of layer {@code l} present in the checkpoint ({@code blk.<l>.*}), in name order. */
    static List<TensorInfo> layerWeights(Map<String, TensorInfo> tensors, int l) {
        String prefix = "blk." + l + ".";
        List<TensorInfo> list = new ArrayList<>();
        for (TensorInfo t : new TreeMap<>(tensors).values()) {
            if (t.name().startsWith(prefix)) {
                list.add(t);
            }
        }
        if (list.isEmpty()) {
            throw new IllegalArgumentException("no tensor for layer " + l + " (" + prefix + "*)");
        }
        return list;
    }

    /** F32 scratch of one row of a micro-batch ({@code LlamaLayers.Scratch}). */
    static long scratchBytesPerToken(Llama.Configuration c) {
        long floats =
                2L * c.embeddingLength()
                        + 2L * c.kvDim()
                        + 2L * c.queryDim()
                        + 2L * c.hiddenDim()
                        + 2L * c.ropeHalf();
        return floats * Float.BYTES;
    }

    private static BufferSpec weight(TensorInfo t) {
        return BufferSpec.weight(t.name(), t.dataType(), t.dims());
    }

    private static TensorInfo require(Map<String, TensorInfo> tensors, String name) {
        TensorInfo t = tensors.get(name);
        if (t == null) {
            throw new IllegalArgumentException("missing tensor: " + name);
        }
        return t;
    }
}

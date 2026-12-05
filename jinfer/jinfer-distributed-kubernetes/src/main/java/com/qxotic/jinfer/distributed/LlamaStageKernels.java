package com.qxotic.jinfer.distributed;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.models.llama.LlamaLayers;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.program.StepContext;
import com.qxotic.jota.distributed.program.StepKernel;
import com.qxotic.jota.distributed.ring.StepRegistry;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The step kernels of a Llama stage: {@value LlamaPipeline#LAYER_KERNEL} and {@value
 * LlamaPipeline#LAST_LAYER_KERNEL}, over {@link LlamaLayers} (the code {@code Llama} itself runs).
 *
 * <p>One instance per stage, called from the stage's compute thread only. It owns the stage's
 * working buffers ({@link LlamaLayers.Scratch}, grown to the largest micro-batch seen); the K/V
 * caches are the per-sequence STATE buffers of the program, the weights its WEIGHT buffers.
 *
 * <p>Each layer copies the incoming residual rows into the scratch and back (a few KB per row: far
 * below a layer's matrix products), so a stage holds no state between micro-batches but the K/V
 * caches. RoPE rows are filled once per micro-batch, as {@code Llama} does.
 */
public final class LlamaStageKernels implements AutoCloseable {

    private final Llama.Configuration config;
    private final RoPE.Schedule rope;
    private final Set<String> tensorNames;
    private final Arena arena = Arena.ofShared();
    private final Map<Integer, Llama.LayerWeights> layers = new HashMap<>();
    private LlamaLayers.Scratch scratch;

    /** Positions whose RoPE rows the scratch holds, or -1 when unknown. */
    private int ropeStart = -1;

    private int ropeRows;

    /**
     * @param tensorNames every tensor name of the checkpoint (to tell which optional biases exist)
     */
    public LlamaStageKernels(
            Llama.Configuration config, RoPE.Schedule rope, Set<String> tensorNames) {
        this.config = Objects.requireNonNull(config, "config");
        this.rope = Objects.requireNonNull(rope, "rope");
        this.tensorNames = Set.copyOf(tensorNames);
    }

    /** A registry with both kernels of this stage. */
    public StepRegistry registry() {
        return new StepRegistry().register(layerKernel()).register(lastLayerKernel());
    }

    public StepKernel layerKernel() {
        return new StepKernel() {
            @Override
            public String name() {
                return LlamaPipeline.LAYER_KERNEL;
            }

            @Override
            public void run(StepContext context) {
                runLayer(context);
            }
        };
    }

    public StepKernel lastLayerKernel() {
        return new StepKernel() {
            @Override
            public String name() {
                return LlamaPipeline.LAST_LAYER_KERNEL;
            }

            @Override
            public void run(StepContext context) {
                runLastLayer(context);
            }
        };
    }

    private void runLayer(StepContext ctx) {
        int l = layer(ctx);
        DimBindings b = ctx.bindings();
        int n = (int) b.tokens();
        int startPos = (int) b.startPos();
        LlamaLayers.Scratch s = scratch(n);
        MemoryView<MemorySegment> hidden = segmentView(ctx.view(LlamaPipeline.HIDDEN));
        long bytes = (long) n * config.embeddingLength() * Float.BYTES;
        copy(hidden, 0, s.residual(), 0, bytes);
        rope(s, startPos, n);
        LlamaLayers.layer(
                config,
                weights(ctx, l),
                l,
                s,
                segmentView(ctx.view(LlamaPipeline.keyCache(l))),
                segmentView(ctx.view(LlamaPipeline.valueCache(l))),
                startPos,
                n);
        copy(s.residual(), 0, hidden, 0, bytes);
    }

    private void runLastLayer(StepContext ctx) {
        int l = layer(ctx);
        DimBindings b = ctx.bindings();
        int n = (int) b.tokens();
        int outputs = (int) b.outputs();
        int startPos = (int) b.startPos();
        LlamaLayers.Scratch s = scratch(n);
        int dim = config.embeddingLength();
        long rowBytes = (long) dim * Float.BYTES;
        MemoryView<MemorySegment> hidden = segmentView(ctx.view(LlamaPipeline.HIDDEN));
        MemoryView<MemorySegment> finished = segmentView(ctx.view(LlamaPipeline.FINISHED));
        MemoryView<MemorySegment> keys = segmentView(ctx.view(LlamaPipeline.keyCache(l)));
        MemoryView<MemorySegment> values = segmentView(ctx.view(LlamaPipeline.valueCache(l)));
        Llama.LayerWeights lw = weights(ctx, l);
        copy(hidden, 0, s.residual(), 0, n * rowBytes);
        rope(s, startPos, n);
        LlamaLayers.writeKv(config, lw, l, s, keys, values, startPos, n);
        // the queried rows are the last `outputs` rows of the micro-batch, as in ContextState
        for (int j = 0; j < outputs; j++) {
            int i = n - outputs + j;
            LlamaLayers.tail(config, rope, lw, l, s, keys, values, i, startPos + i);
            ropeStart = -1; // the tail refilled RoPE row 0 for its own position
            copy(s.finished(), 0, finished, j * rowBytes, rowBytes);
        }
    }

    private void rope(LlamaLayers.Scratch s, int startPos, int rows) {
        if (ropeStart != startPos || ropeRows < rows) {
            LlamaLayers.fillRope(config, rope, s, startPos, rows);
            ropeStart = startPos;
            ropeRows = rows;
        }
    }

    private LlamaLayers.Scratch scratch(int rows) {
        if (scratch == null || scratch.batchCapacity() < rows) {
            int capacity = scratch == null ? rows : Math.max(rows, 2 * scratch.batchCapacity());
            scratch = new LlamaLayers.Scratch(config, capacity, MemoryAllocators.ofArena(arena));
            ropeStart = -1;
        }
        return scratch;
    }

    private Llama.LayerWeights weights(StepContext ctx, int l) {
        Llama.LayerWeights w = layers.get(l);
        if (w == null) {
            String prefix = "blk." + l + ".";
            Map<String, MemoryView<MemorySegment>> views = new HashMap<>();
            for (String name : tensorNames) {
                if (name.startsWith(prefix)) {
                    views.put(name, segmentView(ctx.view(name)));
                }
            }
            w = Llama.loadLayer(views, config, l);
            layers.put(l, w);
        }
        return w;
    }

    private static int layer(StepContext ctx) {
        String value = ctx.attributes().get(LlamaPipeline.LAYER);
        if (value == null) {
            throw new IllegalStateException(ctx.segment() + ": step has no 'layer' attribute");
        }
        return Integer.parseInt(value);
    }

    @SuppressWarnings("unchecked")
    static MemoryView<MemorySegment> segmentView(MemoryView<?> view) {
        if (!(view.memory().base() instanceof MemorySegment)) {
            throw new IllegalStateException(
                    "Llama kernels need native memory, got "
                            + view.memory().base().getClass().getSimpleName());
        }
        return (MemoryView<MemorySegment>) view;
    }

    static void copy(
            MemoryView<MemorySegment> src,
            long srcOffset,
            MemoryView<MemorySegment> dst,
            long dstOffset,
            long bytes) {
        MemorySegment.copy(
                src.memory().base(),
                src.byteOffset() + srcOffset,
                dst.memory().base(),
                dst.byteOffset() + dstOffset,
                bytes);
    }

    @Override
    public void close() {
        layers.clear();
        scratch = null;
        arena.close();
    }
}

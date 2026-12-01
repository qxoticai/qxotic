package com.qxotic.jota.distributed.toy;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.distributed.io.Payloads;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.Dim;
import com.qxotic.jota.distributed.program.ModelFingerprint;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.SegmentResources;
import com.qxotic.jota.distributed.program.SegmentRole;
import com.qxotic.jota.distributed.program.SegmentSpec;
import com.qxotic.jota.distributed.program.Step;
import com.qxotic.jota.distributed.program.StepContext;
import com.qxotic.jota.distributed.program.StepKernel;
import com.qxotic.jota.distributed.program.ViewExpr;
import com.qxotic.jota.distributed.program.WeightSource;
import com.qxotic.jota.distributed.ring.StepRegistry;
import com.qxotic.jota.memory.Memories;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A small f32 model with the shape of a transformer for pipeline tests: an input segment, {@code
 * layers} layers that append their input rows to a per-sequence cache and mix each row with the
 * mean of the cache rows up to its position (causal, like attention), a "tail" layer that keeps
 * only the queried rows (like jinfer's lazy last layer), and an output segment. {@link Reference}
 * computes the same floats in plain Java, in the same order, so results must match bit for bit.
 */
public final class ToyModel {

    public static final String LAYER_KERNEL = "toy.layer";
    public static final String TAIL_KERNEL = "toy.tail";

    private final int layers;
    private final int dim;
    private final String fingerprint;

    public ToyModel(int layers, int dim) {
        this(layers, dim, "toy-v1");
    }

    public ToyModel(int layers, int dim, String fingerprint) {
        this.layers = layers;
        this.dim = dim;
        this.fingerprint = fingerprint;
    }

    public int dim() {
        return dim;
    }

    public int layers() {
        return layers;
    }

    public ModelProgram program() {
        Dim t = Dim.tokens();
        BufferSpec h = BufferSpec.activation("h", DataType.FP32, t, Dim.of(dim));
        BufferSpec y = BufferSpec.activation("y", DataType.FP32, Dim.outputs(), Dim.of(dim));
        List<SegmentSpec> segments = new ArrayList<>();
        List<SegmentResources> resources = new ArrayList<>();
        segments.add(
                new SegmentSpec(
                        "embed", "embed", SegmentRole.INPUT, List.of(h), null, "h", List.of()));
        resources.add(new SegmentResources(0, 0, 0, 0, 4L * dim, 0));
        for (int l = 0; l < layers; l++) {
            String w = "w." + l;
            String kv = "kv." + l;
            segments.add(
                    new SegmentSpec(
                            "layer." + l,
                            "layer",
                            SegmentRole.LAYER,
                            List.of(
                                    h,
                                    BufferSpec.weight(w, DataType.FP32, dim),
                                    BufferSpec.state(
                                            kv, DataType.FP32, Dim.context(), Dim.of(dim))),
                            "h",
                            "h",
                            List.of(
                                    new Step.CopyStep(
                                            "h",
                                            ViewExpr.WHOLE,
                                            kv,
                                            ViewExpr.slice(0, Dim.startPos(), Dim.tokens())),
                                    new Step.ViewStep(
                                            kv,
                                            ViewExpr.slice(
                                                    0,
                                                    Dim.of(0),
                                                    Dim.sum(Dim.startPos(), Dim.tokens())),
                                            "past"),
                                    new Step.KernelStep(
                                            LAYER_KERNEL,
                                            List.of("h", w, "past"),
                                            List.of("h"),
                                            Map.of()))));
            resources.add(new SegmentResources(4L * dim, 4L * dim, 0, 0, 4L * dim, 3.0 * dim));
        }
        segments.add(
                new SegmentSpec(
                        "tail",
                        "tail",
                        SegmentRole.LAYER,
                        List.of(h, y),
                        "h",
                        "y",
                        List.of(
                                new Step.KernelStep(
                                        TAIL_KERNEL, List.of("h"), List.of("y"), Map.of()))));
        resources.add(new SegmentResources(0, 0, 0, 0, 4L * dim, dim));
        segments.add(
                new SegmentSpec(
                        "head", "head", SegmentRole.OUTPUT, List.of(y), "y", null, List.of()));
        resources.add(new SegmentResources(0, 0, 0, 0, 0, 0));
        return new ModelProgram(
                new ModelFingerprint("toy", fingerprint + "/" + layers + "x" + dim),
                segments,
                resources);
    }

    public static float weight(int layer, int d) {
        return 0.9f + 0.01f * ((layer * 7 + d) % 11);
    }

    /** The input activation of position {@code p}. */
    public static float input(long seed, int p, int d) {
        return (float) Math.sin(p * 0.37 + d * 0.11 + seed * 1.3);
    }

    public WeightSource weights() {
        return names -> {
            Map<String, MemoryView<?>> map = new LinkedHashMap<>();
            for (String name : names) {
                int l = Integer.parseInt(name.substring(2));
                float[] w = new float[dim];
                for (int d = 0; d < dim; d++) {
                    w[d] = weight(l, d);
                }
                map.put(
                        name,
                        MemoryView.of(
                                Memories.of(w), DataType.FP32, Layout.rowMajor(Shape.flat(dim))));
            }
            return map;
        };
    }

    public StepRegistry kernels() {
        return new StepRegistry().register(new LayerKernel()).register(new TailKernel());
    }

    public static MemoryView<?> inputRows(long seed, int startPos, int tokens, int dim) {
        float[] x = new float[tokens * dim];
        for (int r = 0; r < tokens; r++) {
            for (int d = 0; d < dim; d++) {
                x[r * dim + d] = input(seed, startPos + r, d);
            }
        }
        return MemoryView.of(
                Memories.of(x), DataType.FP32, Layout.rowMajor(Shape.flat(tokens, dim)));
    }

    public static float[] floats(MemoryView<?> view) {
        return Payloads.segment(view).toArray(ValueLayout.JAVA_FLOAT);
    }

    public static MemoryView<?> rows(int rows, int dim) {
        return MemoryView.of(
                Memories.of(new float[rows * dim]),
                DataType.FP32,
                Layout.rowMajor(Shape.flat(rows, dim)));
    }

    static final class LayerKernel implements StepKernel {
        @Override
        public String name() {
            return LAYER_KERNEL;
        }

        @Override
        public void run(StepContext c) {
            MemorySegment h = Payloads.segment(c.view("h"));
            MemoryView<?> wView = c.view(c.segment().replace("layer", "w"));
            MemorySegment w = Payloads.segment(wView);
            MemorySegment past = Payloads.segment(c.view("past"));
            int tokens = (int) c.bindings().tokens();
            int start = (int) c.bindings().startPos();
            int dim = (int) wView.shape().size();
            layer(h, w, past, tokens, start, dim);
        }
    }

    static final class TailKernel implements StepKernel {
        @Override
        public String name() {
            return TAIL_KERNEL;
        }

        @Override
        public void run(StepContext c) {
            MemorySegment h = Payloads.segment(c.view("h"));
            MemoryView<?> yView = c.view("y");
            MemorySegment y = Payloads.segment(yView);
            int tokens = (int) c.bindings().tokens();
            int outputs = (int) c.bindings().outputs();
            int dim = outputs == 0 ? 0 : (int) (yView.shape().size() / outputs);
            tail(h, y, tokens, outputs, dim);
        }
    }

    static void layer(
            MemorySegment h, MemorySegment w, MemorySegment past, int tokens, int start, int dim) {
        for (int r = 0; r < tokens; r++) {
            int p = start + r;
            for (int d = 0; d < dim; d++) {
                float sum = 0f;
                for (int j = 0; j <= p; j++) {
                    sum += past.getAtIndex(ValueLayout.JAVA_FLOAT, (long) j * dim + d);
                }
                float mean = sum / (p + 1);
                long i = (long) r * dim + d;
                float v =
                        h.getAtIndex(ValueLayout.JAVA_FLOAT, i)
                                * w.getAtIndex(ValueLayout.JAVA_FLOAT, d);
                h.setAtIndex(ValueLayout.JAVA_FLOAT, i, v + 0.5f * mean);
            }
        }
    }

    static void tail(MemorySegment h, MemorySegment y, int tokens, int outputs, int dim) {
        for (int k = 0; k < outputs; k++) {
            int r = tokens - outputs + k;
            for (int d = 0; d < dim; d++) {
                float v = h.getAtIndex(ValueLayout.JAVA_FLOAT, (long) r * dim + d);
                y.setAtIndex(ValueLayout.JAVA_FLOAT, (long) k * dim + d, (float) Math.tanh(v));
            }
        }
    }

    /** The same model in one process, without the runtime. */
    public final class Reference {
        private final float[][] caches = new float[layers][];
        private final int context;

        public Reference(int context) {
            this.context = context;
            for (int l = 0; l < layers; l++) {
                caches[l] = new float[context * dim];
            }
        }

        public float[] forward(long seed, int startPos, int tokens, int outputs) {
            float[] x = floats(inputRows(seed, startPos, tokens, dim));
            MemorySegment h = MemorySegment.ofArray(x);
            for (int l = 0; l < layers; l++) {
                MemorySegment cache = MemorySegment.ofArray(caches[l]);
                MemorySegment.copy(h, 0, cache, (long) startPos * dim * 4, (long) tokens * dim * 4);
                float[] w = new float[dim];
                for (int d = 0; d < dim; d++) {
                    w[d] = weight(l, d);
                }
                layer(h, MemorySegment.ofArray(w), cache, tokens, startPos, dim);
            }
            float[] y = new float[outputs * dim];
            tail(h, MemorySegment.ofArray(y), tokens, outputs, dim);
            return y;
        }
    }
}

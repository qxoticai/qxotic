package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.QuantTest;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Plan P6: a small Qwen3.5 (every matrix 256 wide, so k-quant blocks fit) whose matrices are GGUF
 * blocks (Q4_K, Q5_K, Q6_K, Q8_0 in turn), exported in {@code RAW} mode — block bytes as {@code i8}
 * arguments, dequantized in the program — against the Java model reading the same blocks. Each
 * runner is fed through {@link GgufWeights}, as a real checkpoint would be.
 */
class Qwen35HloQuantTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, {5, 8}, {7}, {9}};
    private static final Quant.Format[] CYCLE = {
        Quant.Format.Q4_K, Quant.Format.Q5_K, Quant.Format.Q6_K, Quant.Format.Q8_0
    };

    static Qwen35.Configuration config(boolean moe) {
        return new Qwen35.Configuration(
                256, // embeddingLength
                2, // numberOfLayers
                0, // nextnPredictLayers
                4, // numberOfHeads
                2, // numberOfKeyValueHeads
                64, // headSize: qDim 256
                32, // vocabularySize
                64, // maxContextLength
                1e-6f,
                10_000f,
                16, // ropeDimensionCount
                new int[] {8, 0, 0},
                256, // hiddenDim
                new boolean[] {false, true},
                256, // ssmInnerSize
                2, // ssmGroupCount
                4, // ssmTimeStepRank: delta heads of 64
                64, // ssmStateSize
                4, // ssmConvKernel
                moe ? 4 : 0,
                moe ? 2 : 0,
                moe ? 256 : 0,
                moe ? 256 : 0,
                true);
    }

    @Test
    void interpreterDense() {
        check(config(false), InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoe() {
        check(config(true), InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(false), m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(config(true), m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(false), m -> new IreeHloRunner(m, config));
        check(config(true), m -> new IreeHloRunner(m, config));
    }

    private static void check(Qwen35.Configuration c, Function<ExportedModel, HloRunner> open) {
        Qwen35HloExporter.Options plain = new Qwen35HloExporter.Options(CONTEXT, 8, 1);
        // the logical slots (names, dims) of the f32 export decide which weights are quantized
        Map<String, Slot> logical = new LinkedHashMap<>();
        for (Slot s : Qwen35HloExporter.export(c, plain).manifest().weights()) {
            logical.put(s.name(), s);
        }
        Map<String, Quant.Format> formats = new LinkedHashMap<>();
        int i = 0;
        for (Slot s : logical.values()) {
            if (s.type().rank() >= 2 && !s.name().endsWith("ssm_conv1d.weight")) {
                formats.put(s.name(), CYCLE[i++ % CYCLE.length]);
            }
        }
        ExportedModel exported = Qwen35HloExporter.export(c, plain.withFormats(formats));
        Hlo.assertVerifies(exported.program());

        Map<String, float[]> floats =
                Qwen35HloParityTest.weights(
                        java.util.List.copyOf(logical.values()), new Random(42));
        Random r = new Random(7);
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            for (Slot s : logical.values()) {
                long[] dims = s.type().dims();
                Quant.Format f = formats.get(s.name());
                if (f == null) {
                    tensors.put(
                            s.name(),
                            Views.fromFloatArray(memory, floats.get(s.name()))
                                    .view(Shape.flat(dims)));
                    continue;
                }
                long k = dims[dims.length - 1];
                long blocks = s.type().numElements() / f.elementsPerBlock();
                byte[] raw = QuantTest.randomBlocks(f, blocks, r, (float) (1.7 / Math.sqrt(k)));
                MemorySegment seg =
                        arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                long[] blockDims = dims.clone();
                blockDims[dims.length - 1] = k / f.elementsPerBlock();
                DataType dt = QuantTest.dataType(f);
                tensors.put(s.name(), Views.wrap(seg, dt, Shape.flat(blockDims)));
            }
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            Qwen35 model = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            Qwen35.State state = model.newState(CONTEXT, 16);
            for (int[] tokens : CALLS) {
                model.ingest(
                        state, tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                @SuppressWarnings("unchecked")
                float[] expected =
                        Views.toFloatArray(
                                (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                int pos = runner.position();
                float[] actual = runner.forward(tokens);
                System.out.printf(
                        "qwen35 quantized %s %s, %d tokens at %d: logits max abs err %.2e"
                                + " (max |logit| %.2f)%n",
                        runner.getClass().getSimpleName(),
                        c.expertCount() > 0 ? "moe" : "dense",
                        tokens.length,
                        pos,
                        Hlo.maxAbsErr(expected, actual),
                        maxAbs(expected));
                assertClose(expected, actual, 2e-3, 1e-3);
            }
        }
    }

    private static float maxAbs(float[] x) {
        float m = 0;
        for (float v : x) {
            m = Math.max(m, Math.abs(v));
        }
        return m;
    }
}

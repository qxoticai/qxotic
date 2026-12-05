package com.qxotic.jinfer.models.qwen3;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen3.Qwen3HloExporter;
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
import com.qxotic.jinfer.stablehlo.testing.RandomWeights;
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
 * Plan G1: Qwen3 dense exported with {@link Qwen3HloExporter} against the Java {@code Qwen3} on a
 * tiny random config, through {@link HloRunner} (entry selection, padding, splitting): the
 * interpreter always, XLA and IREE when configured. Variants: partial rotary, tied output head, raw
 * Q8_0 matrices.
 */
class Qwen3HloParityTest {

    private static final int CONTEXT = 32;

    /**
     * A full bucket, a padded one (2 of 8), 3 more, then decodes. Every call fits one entry: Qwen3
     * attends a batch's own rows with f32 K/V and earlier ones from the f16 cache, so a prompt the
     * runner splits (8 + 2) differs from Java reading it whole by that rounding.
     */
    private static final int[][] CALLS = {{3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}};

    /**
     * dim 32, 2 layers, 4 heads / 2 KV heads of 8, hidden 64; {@code ropeDim} of each head rotates.
     */
    static Qwen3.Configuration config(int ropeDim) {
        int dim = 32, heads = 4, kvHeads = 2, headSize = 8;
        return new Qwen3.Configuration(
                dim,
                2,
                heads,
                kvHeads,
                32,
                64,
                64,
                1e-6f,
                10_000f,
                headSize,
                ropeDim,
                heads * headSize,
                kvHeads * headSize,
                heads / kvHeads);
    }

    @Test
    void interpreter() {
        check(config(8), false, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterPartialRotaryTiedOutput() {
        check(config(4), true, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8_0() {
        check(config(8), true, true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(8), false, false, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(config(4), true, true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(8), false, false, m -> new IreeHloRunner(m, config));
        check(config(4), true, true, m -> new IreeHloRunner(m, config));
    }

    private static void check(
            Qwen3.Configuration c,
            boolean tied,
            boolean rawQ8,
            Function<ExportedModel, HloRunner> open) {
        Qwen3HloExporter.Options plain = new Qwen3HloExporter.Options(CONTEXT, 8, 1);
        Map<String, Slot> logical = new LinkedHashMap<>();
        for (Slot s : Qwen3HloExporter.export(c, plain).manifest().weights()) {
            logical.put(s.name(), s);
        }
        Map<String, float[]> floats =
                RandomWeights.of(java.util.List.copyOf(logical.values()), new Random(42));
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            Map<String, Quant.Format> formats = new HashMap<>();
            Random r = new Random(7);
            for (Slot s : logical.values()) {
                if (tied && s.name().equals("output.weight")) {
                    continue; // the checkpoint ties the head to the embedding
                }
                long[] dims = s.type().dims();
                if (rawQ8 && dims.length == 2) {
                    Quant.Format f = Quant.Format.Q8_0;
                    long k = dims[1];
                    byte[] raw =
                            QuantTest.randomBlocks(
                                    f,
                                    s.type().numElements() / f.elementsPerBlock(),
                                    r,
                                    (float) (1.7 / Math.sqrt(k)));
                    MemorySegment seg =
                            arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                    tensors.put(
                            s.name(),
                            Views.wrap(
                                    seg,
                                    QuantTest.dataType(f),
                                    Shape.flat(dims[0], k / f.elementsPerBlock())));
                    formats.put(s.name(), f);
                } else {
                    tensors.put(
                            s.name(),
                            Views.fromFloatArray(memory, floats.get(s.name()))
                                    .view(Shape.flat(dims)));
                }
            }
            if (tied && formats.containsKey("token_embd.weight")) {
                formats.put("output.weight", formats.get("token_embd.weight"));
            }
            ExportedModel exported = Qwen3HloExporter.export(c, plain.withFormats(formats));
            Hlo.assertVerifies(exported.program());
            Hlo.assertRoundTrips(exported.program());
            Qwen3 model = new Qwen3(c, null, Qwen3.loadWeights(tensors, c));
            Qwen3.State state = model.newState(CONTEXT, 16);
            try (HloRunner runner = open.apply(exported)) {
                runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
                for (int[] tokens : CALLS) {
                    model.ingest(
                            state,
                            tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                    @SuppressWarnings("unchecked")
                    float[] expected =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                    int pos = runner.position();
                    float[] actual = runner.forward(tokens);
                    System.out.printf(
                            "qwen3 %s (ropeDim %d%s%s), %d tokens at %d: logits max abs err %.2e%n",
                            runner.getClass().getSimpleName(),
                            c.ropeDim(),
                            tied ? ", tied" : "",
                            rawQ8 ? ", raw Q8_0" : "",
                            tokens.length,
                            pos,
                            Hlo.maxAbsErr(expected, actual));
                    assertClose(expected, actual, 2e-4, 1e-3);
                }
                int i = 0;
                for (int l = 0; l < c.numberOfLayers(); l++) {
                    assertClose(
                            Hlo.f16ToFloats(state.keyCache[l]),
                            runner.state().get(i++),
                            2e-3,
                            2e-3);
                    assertClose(
                            Hlo.f16ToFloats(state.valueCache[l]),
                            runner.state().get(i++),
                            2e-3,
                            2e-3);
                }
            }
        }
    }
}

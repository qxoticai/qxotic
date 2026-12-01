package com.qxotic.jinfer.models.mellum;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.mellum.MellumHloExporter;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.QuantTest;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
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
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Mellum export ({@link MellumHloExporter}) against the Java {@code Mellum} on tiny random configs:
 * three sliding-window layers (window 4, plain RoPE) and one full layer (YaRN), MoE 4 experts top
 * 2; prompts long enough that the windows slide. Every call fits one entry (the batch's own K/V are
 * attended in f32). KV caches are compared on the full layer only: Java keeps rings on the window
 * layers, the export linear caches.
 */
class MellumHloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    /**
     * dim 32, 4 layers (window, window, window, full), 4 heads / 2 KV heads of 8, 4 experts of 32.
     */
    static Mellum.Configuration config(float yarnFactor) {
        return new Mellum.Configuration(
                32,
                4,
                4,
                2,
                8,
                32,
                64,
                1e-6f,
                4,
                2,
                32,
                4,
                new boolean[] {true, true, true, false},
                10_000.0,
                yarnFactor,
                16,
                1f);
    }

    @Test
    void interpreterYarn() {
        check(config(4f), false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterPlainRope() {
        check(config(1f), false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8() {
        check(config(4f), true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(4f), false, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(config(4f), true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(4f), false, m -> new IreeHloRunner(m, config));
        check(config(4f), true, m -> new IreeHloRunner(m, config));
    }

    /** The tensors of a random checkpoint for {@code c} (raw Q8_0 matrices when asked). */
    private static Map<String, MemoryView<MemorySegment>> tensors(
            Mellum.Configuration c, boolean rawQ8, Map<String, Quant.Format> formats, Arena arena) {
        Map<String, Slot> logical = new LinkedHashMap<>();
        for (Slot s :
                MellumHloExporter.export(c, new MellumHloExporter.Options(CONTEXT, 8, 1))
                        .manifest()
                        .weights()) {
            logical.put(s.name(), s);
        }
        Map<String, float[]> floats =
                RandomWeights.of(List.copyOf(logical.values()), new Random(42));
        MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
        Random r = new Random(7);
        for (Slot s : logical.values()) {
            long[] dims = s.type().dims();
            if (rawQ8 && dims.length >= 2) {
                Quant.Format f = Quant.Format.Q8_0;
                long k = dims[dims.length - 1];
                byte[] raw =
                        QuantTest.randomBlocks(
                                f,
                                s.type().numElements() / f.elementsPerBlock(),
                                r,
                                (float) (1.7 / Math.sqrt(k)));
                MemorySegment seg =
                        arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                long[] blocks = dims.clone();
                blocks[dims.length - 1] = k / f.elementsPerBlock();
                tensors.put(s.name(), Views.wrap(seg, QuantTest.dataType(f), Shape.flat(blocks)));
                formats.put(s.name(), f);
            } else {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, floats.get(s.name())).view(Shape.flat(dims)));
            }
        }
        return tensors;
    }

    private static void check(
            Mellum.Configuration c, boolean rawQ8, Function<ExportedModel, HloRunner> open) {
        try (Arena arena = Arena.ofShared()) {
            Map<String, Quant.Format> formats = new HashMap<>();
            Map<String, MemoryView<MemorySegment>> tensors = tensors(c, rawQ8, formats, arena);
            ExportedModel exported =
                    MellumHloExporter.export(
                            c, new MellumHloExporter.Options(CONTEXT, 8, 1).withFormats(formats));
            Hlo.assertVerifies(exported.program());
            Hlo.assertRoundTrips(exported.program());
            Mellum model = new Mellum(c, null, Mellum.loadWeights(tensors, c));
            Mellum.State state = model.newState(CONTEXT, 16);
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
                            "mellum %s (yarn %.0f%s), %d tokens at %d: logits max abs err %.2e%n",
                            runner.getClass().getSimpleName(),
                            c.ropeScalingFactor(),
                            rawQ8 ? ", raw Q8_0" : "",
                            tokens.length,
                            pos,
                            Hlo.maxAbsErr(expected, actual));
                    assertClose(expected, actual, 5e-4, 1e-3);
                }
                for (int l = 0; l < c.numberOfLayers(); l++) {
                    if (!c.isSwa()[l]) {
                        assertClose(
                                Hlo.f16ToFloats(state.keyCache[l]),
                                runner.state().get(2 * l),
                                2e-3,
                                2e-3);
                        assertClose(
                                Hlo.f16ToFloats(state.valueCache[l]),
                                runner.state().get(2 * l + 1),
                                2e-3,
                                2e-3);
                    }
                }
            }
        }
    }

    /**
     * Checkpoints move Java ↔ runner in {@code MellumCheckpointCodec}'s layout (one row per
     * position per layer, ring layers read through their slots), a prompt longer than the window.
     */
    @Test
    void checkpointsMoveBothWays() {
        Mellum.Configuration c = config(4f);
        int[] prompt = {3, 1, 4, 1, 5, 9, 2};
        int[] next = {6, 5, 3, 5, 8};
        try (Arena arena = Arena.ofShared()) {
            Map<String, MemoryView<MemorySegment>> tensors =
                    tensors(c, false, new HashMap<>(), arena);
            ExportedModel exported =
                    MellumHloExporter.export(c, new MellumHloExporter.Options(CONTEXT, 8, 1));
            KvCheckpoints hlo = KvCheckpoints.ofLayers(c.numberOfLayers());
            try (HloRunner runner = new InterpreterHloRunner(exported)) {
                runner.bindWeights(GgufWeights.of(tensors, Map.of()));
                Mellum model = new Mellum(c, null, Mellum.loadWeights(tensors, c));
                CheckpointCodec<Mellum.State> codec = model.checkpointCodec().orElseThrow();
                int p = prompt.length;
                for (int n : new int[] {0, 1, p, CONTEXT}) {
                    assertEquals(codec.byteSize(n), hlo.byteSize(runner, n), "positions " + n);
                }
                MemorySegment blob = arena.allocate(codec.byteSize(p));
                Mellum.State state = model.newState(CONTEXT, 16);
                model.ingest(state, Batch.prefill(prompt));
                codec.capture(state, 0, p, blob);
                hlo.restore(runner, 0, p, blob);
                runner.resumeAt(p);
                continueBoth("java -> runner", model, state, runner, next);

                runner.reset();
                runner.forward(prompt);
                blob.fill((byte) 0);
                hlo.capture(runner, 0, p, blob);
                Mellum.State restored = model.newState(CONTEXT, 16);
                codec.restore(restored, 0, p, blob);
                restored.resumeAt(p);
                continueBoth("runner -> java", model, restored, runner, next);
            }
        }
    }

    private static void continueBoth(
            String label, Mellum model, Mellum.State state, HloRunner runner, int[] next) {
        for (int token : next) {
            model.ingest(state, Batch.step(token));
            @SuppressWarnings("unchecked")
            float[] expected =
                    Views.toFloatArray(
                            (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
            float[] actual = runner.forward(token);
            System.out.printf(
                    "mellum checkpoint %s, token %d: logits max abs err %.2e%n",
                    label, token, Hlo.maxAbsErr(expected, actual));
            assertClose(expected, actual, 5e-4, 1e-3);
        }
    }
}

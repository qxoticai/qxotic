package com.qxotic.jinfer.models.llama;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.models.llama.LlamaHloExporter;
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
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Llama-family export ({@link LlamaHloExporter}) against the Java {@code Llama} on tiny random
 * configs covering its options: plain Llama; MiniCPM-like scales, explicit attention scale, biases
 * on every projection and partial rotary; SmolLM3-like NoPE layers and a position-dependent
 * attention temperature; raw Q8_0 weights with a tied head. Every call fits one entry (the batch's
 * own K/V are attended in f32, so Java and the runner must see the same chunks).
 *
 * <p>Mutation checks: disabling the attention temperature, the residual scale or the NoPE layers
 * fails these tests (logits off by 0.27–0.41). Reading the last layer's own K/V in f32 instead of
 * from the f16 cache (Llama's lazy tail) does not: that is f16 rounding of one row, ≈ 2e-4 against
 * ≈ 7e-5, within float noise; the exporter follows the Java code there.
 */
class LlamaHloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}
    };

    /** A variant of the tiny config and of the checkpoint built for it. */
    record Variant(
            String name,
            int ropeDim,
            float embeddingScale,
            float residualScale,
            float logitScale,
            float attnTempScale,
            int attnTempFloorScale,
            float attentionScale,
            int noRopeLayerStep,
            boolean biases,
            boolean tied,
            boolean rawQ8) {}

    static final Variant PLAIN =
            new Variant("plain", 8, 1f, 1f, 1f, 0f, 0, 0f, 0, false, false, false);
    static final Variant MINICPM =
            new Variant("minicpm-like", 4, 3f, 0.6f, 2f, 0f, 0, 0.3f, 0, true, false, false);
    static final Variant SMOLLM3 =
            new Variant("smollm3-like", 8, 1f, 1f, 1f, 0.4f, 4, 0f, 2, false, false, false);
    static final Variant RAW =
            new Variant("raw Q8_0, tied", 8, 1f, 1f, 1f, 0f, 0, 0f, 0, true, true, true);

    /** dim 32, 3 layers, 4 heads / 2 KV heads of 8, hidden 64. */
    static Llama.Configuration config(Variant v) {
        return new Llama.Configuration(
                32,
                3,
                4,
                2,
                8,
                32,
                64,
                1e-5f,
                10_000f,
                v.ropeDim(),
                64,
                v.embeddingScale(),
                v.residualScale(),
                v.logitScale(),
                v.attnTempScale(),
                v.attnTempFloorScale(),
                v.attentionScale(),
                v.noRopeLayerStep());
    }

    @Test
    void interpreterPlain() {
        check(PLAIN, InterpreterHloRunner::new);
    }

    @Test
    void interpreterMiniCpmLike() {
        check(MINICPM, InterpreterHloRunner::new);
    }

    @Test
    void interpreterSmolLm3Like() {
        check(SMOLLM3, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(RAW, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        for (Variant v : List.of(PLAIN, MINICPM, SMOLLM3, RAW)) {
            check(v, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        }
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        for (Variant v : List.of(PLAIN, MINICPM, SMOLLM3, RAW)) {
            check(v, m -> new IreeHloRunner(m, config));
        }
    }

    /** The bias names a checkpoint with biases on every projection has. */
    static Set<String> allBiases(int layers) {
        Set<String> b = new HashSet<>();
        for (int l = 0; l < layers; l++) {
            for (String k :
                    new String[] {
                        "attn_q",
                        "attn_k",
                        "attn_v",
                        "attn_output",
                        "ffn_gate",
                        "ffn_up",
                        "ffn_down"
                    }) {
                b.add("blk." + l + "." + k + ".bias");
            }
        }
        return b;
    }

    static void check(Variant v, Function<ExportedModel, HloRunner> open) {
        Llama.Configuration c = config(v);
        RoPE.Schedule rope = RoPE.plain(c.ropeDimensionCount(), c.ropeTheta());
        LlamaHloExporter.Options plain =
                new LlamaHloExporter.Options(CONTEXT, 8, 1)
                        .withRope(rope)
                        .withBiases(v.biases() ? allBiases(c.numberOfLayers()) : Set.of());
        Map<String, Slot> logical = new LinkedHashMap<>();
        for (Slot s : LlamaHloExporter.export(c, plain).manifest().weights()) {
            logical.put(s.name(), s);
        }
        Map<String, float[]> floats =
                RandomWeights.of(List.copyOf(logical.values()), new Random(42));
        floats.replaceAll(
                (name, a) -> {
                    if (name.endsWith(".bias")) {
                        for (int i = 0; i < a.length; i++) {
                            a[i] *= 0.1f;
                        }
                    }
                    return a;
                });
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            Map<String, Quant.Format> formats = new HashMap<>();
            Random r = new Random(7);
            for (Slot s : logical.values()) {
                if (v.tied() && s.name().equals("output.weight")) {
                    continue;
                }
                long[] dims = s.type().dims();
                if (v.rawQ8() && dims.length == 2) {
                    Quant.Format f = Quant.Format.Q8_0;
                    byte[] raw =
                            QuantTest.randomBlocks(
                                    f,
                                    s.type().numElements() / f.elementsPerBlock(),
                                    r,
                                    (float) (1.7 / Math.sqrt(dims[1])));
                    MemorySegment seg =
                            arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                    tensors.put(
                            s.name(),
                            Views.wrap(
                                    seg,
                                    QuantTest.dataType(f),
                                    Shape.flat(dims[0], dims[1] / f.elementsPerBlock())));
                    formats.put(s.name(), f);
                } else {
                    tensors.put(
                            s.name(),
                            Views.fromFloatArray(memory, floats.get(s.name()))
                                    .view(Shape.flat(dims)));
                }
            }
            if (v.tied() && formats.containsKey("token_embd.weight")) {
                formats.put("output.weight", formats.get("token_embd.weight"));
            }
            ExportedModel exported = LlamaHloExporter.export(c, plain.withFormats(formats));
            Hlo.assertVerifies(exported.program());
            Hlo.assertRoundTrips(exported.program());
            Llama model = Llama.of(c, null, Llama.loadWeights(tensors, c, rope));
            Llama.State state = model.newState(CONTEXT, 16);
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
                            "llama %s %s, %d tokens at %d: logits max abs err %.2e%n",
                            runner.getClass().getSimpleName(),
                            v.name(),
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

    /**
     * Validation step 9: checkpoints move Java ↔ runner in {@code LlamaCheckpointCodec}'s layout.
     */
    @Test
    void checkpointsMoveBothWays() {
        Llama.Configuration c = config(PLAIN);
        RoPE.Schedule rope = RoPE.plain(c.ropeDimensionCount(), c.ropeTheta());
        ExportedModel exported =
                LlamaHloExporter.export(
                        c, new LlamaHloExporter.Options(CONTEXT, 8, 1).withRope(rope));
        Map<String, float[]> w = RandomWeights.of(exported.manifest().weights(), new Random(42));
        int[] prompt = {3, 1, 4, 1, 5, 9, 2};
        int[] next = {6, 5, 3};
        KvCheckpoints hlo = KvCheckpoints.ofLayers(c.numberOfLayers());
        try (Arena arena = Arena.ofShared();
                HloRunner runner = new InterpreterHloRunner(exported)) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            for (Slot s : exported.manifest().weights()) {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, w.get(s.name()))
                                .view(Shape.flat(s.type().dims())));
            }
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            Llama model = Llama.of(c, null, Llama.loadWeights(tensors, c, rope));
            CheckpointCodec<Llama.State> codec = model.checkpointCodec().orElseThrow();
            int p = prompt.length;
            for (int n : new int[] {0, 1, p, CONTEXT}) {
                org.junit.jupiter.api.Assertions.assertEquals(
                        codec.byteSize(n), hlo.byteSize(runner, n), "positions " + n);
            }
            MemorySegment blob = arena.allocate(codec.byteSize(p));
            Llama.State state = model.newState(CONTEXT, 16);
            model.ingest(state, Batch.prefill(prompt));
            codec.capture(state, 0, p, blob);
            hlo.restore(runner, 0, p, blob);
            runner.resumeAt(p);
            continueBoth("java -> runner", model, state, runner, next);

            runner.reset();
            runner.forward(prompt);
            blob.fill((byte) 0);
            hlo.capture(runner, 0, p, blob);
            Llama.State restored = model.newState(CONTEXT, 16);
            codec.restore(restored, 0, p, blob);
            restored.resumeAt(p);
            continueBoth("runner -> java", model, restored, runner, next);
        }
    }

    private static void continueBoth(
            String label, Llama model, Llama.State state, HloRunner runner, int[] next) {
        for (int token : next) {
            model.ingest(state, Batch.step(token));
            @SuppressWarnings("unchecked")
            float[] expected =
                    Views.toFloatArray(
                            (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
            float[] actual = runner.forward(token);
            System.out.printf(
                    "llama checkpoint %s, token %d: logits max abs err %.2e%n",
                    label, token, Hlo.maxAbsErr(expected, actual));
            assertClose(expected, actual, 2e-4, 1e-3);
        }
    }
}

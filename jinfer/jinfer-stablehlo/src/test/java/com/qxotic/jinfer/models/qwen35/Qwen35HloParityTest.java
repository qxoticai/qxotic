package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.interpret.Interpreter;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * A tiny random Qwen3.5 (two Gated DeltaNet layers, two full-attention layers, dense FFN) run by
 * the Java model and by its StableHLO export on {@code jota-stablehlo}'s interpreter, from the same
 * weights: logits and every state tensor (KV caches, conv and recurrent states) are compared after
 * every call, for exact-size prefills and for padded prefill buckets ({@code count < T}).
 *
 * <p>In the model's package (test sources only) for its package-private constructor, {@code
 * loadWeights} and {@code State} fields; {@code jinfer-qwen35} itself is unchanged.
 */
class Qwen35HloParityTest {

    private static final int CONTEXT = 16;

    static Qwen35.Configuration config() {
        return config(0, 0, 0, 0);
    }

    /** {@link #config()} with an MoE FFN: 8 experts, 2 per token, shared expert of 10. */
    static Qwen35.Configuration moeConfig() {
        return config(8, 2, 12, 10);
    }

    private static Qwen35.Configuration config(int experts, int used, int expertFfn, int shared) {
        return config(experts, used, expertFfn, shared, true);
    }

    /** {@link #config()} for a decision checkpoint: full attention reads the prompt both ways. */
    static Qwen35.Configuration bidirectionalConfig() {
        return config(0, 0, 0, 0, false);
    }

    private static Qwen35.Configuration config(
            int experts, int used, int expertFfn, int shared, boolean causal) {
        return new Qwen35.Configuration(
                16, // embeddingLength
                4, // numberOfLayers
                0, // nextnPredictLayers
                4, // numberOfHeads
                2, // numberOfKeyValueHeads
                8, // headSize
                32, // vocabularySize
                32, // maxContextLength
                1e-6f, // rmsNormEps
                10_000f, // ropeTheta
                4, // ropeDimensionCount: partial rotary, 2 lanes of a head of 8
                new int[] {2, 0, 0},
                24, // hiddenDim
                new boolean[] {false, true, false, true},
                16, // ssmInnerSize
                2, // ssmGroupCount
                4, // ssmTimeStepRank (delta heads of 4)
                4, // ssmStateSize
                4, // ssmConvKernel
                experts,
                used,
                expertFfn,
                shared,
                causal);
    }

    /** Random weights shaped as the manifest says, scaled so activations stay O(1). */
    static Map<String, float[]> weights(List<Slot> slots, Random r) {
        return com.qxotic.jinfer.stablehlo.testing.RandomWeights.of(slots, r);
    }

    @Test
    void bidirectionalPromptMatchesTheJavaModel() {
        run(
                bidirectionalConfig(),
                new Qwen35HloExporter.Options(CONTEXT, 8),
                new int[][] {{3, 1, 4, 1, 5}});
        run(
                bidirectionalConfig(),
                new Qwen35HloExporter.Options(CONTEXT, 8),
                new int[][] {{3, 1, 4, 1, 5, 9, 2, 6}});
    }

    @Test
    void prefillThenStepsMatchTheJavaModel() {
        run(new int[] {5, 1}, new int[][] {{3, 1, 4, 1, 5}, {9}, {26}});
    }

    /**
     * Prompts shorter than the bucket: 5 then 3 tokens through {@code prefill_8}, then decode.
     * Padding rows must leave the caches, conv and recurrent states as the Java model has them.
     */
    @Test
    void paddedPrefillBucketsMatchTheJavaModel() {
        run(new int[] {8, 1}, new int[][] {{3, 1, 4, 1, 5}, {9, 2, 6}, {5}, {3}});
    }

    /**
     * MoE layers (top-2 of 8 experts + shared expert), each expert form: gather for every entry,
     * dense for every entry, and the per-entry automatic choice.
     */
    @Test
    void moePrefillAndDecodeMatchTheJavaModel() {
        int[][] calls = {{3, 1, 4, 1, 5}, {9, 2, 6}, {5}, {3}};
        Map<Moe.Impl, List<List<float[]>>> out = new java.util.EnumMap<>(Moe.Impl.class);
        for (Moe.Impl impl : Moe.Impl.values()) {
            out.put(
                    impl,
                    run(
                            moeConfig(),
                            new Qwen35HloExporter.Options(CONTEXT, 8, 1).withMoe(impl),
                            calls));
        }
        // the two expert forms agree far more tightly than either agrees with the Java model
        for (int i = 0; i < calls.length; i++) {
            for (int j = 0; j < out.get(Moe.Impl.GATHER).get(i).size(); j++) {
                assertClose(
                        out.get(Moe.Impl.GATHER).get(i).get(j),
                        out.get(Moe.Impl.DENSE).get(i).get(j),
                        1e-5,
                        1e-4);
            }
        }
    }

    /** A prompt filling the bucket exactly, then one token through the same bucket. */
    @Test
    void fullAndSingleRowPrefillBucketsMatchTheJavaModel() {
        run(new int[] {4, 1}, new int[][] {{7, 7, 1, 2}, {8}, {2, 8, 1}});
    }

    /**
     * Padding must have no effect at all: the same calls through {@code prefill_8} (padded) and
     * through exact-size buckets give the same logits and states, up to float noise far below the
     * Java-vs-HLO tolerance (a padding bug, such as a padded row reaching a state, is O(0.1)).
     */
    @Test
    void paddingDoesNotChangeTheResults() {
        int[][] calls = {{9, 2, 6}, {3, 1, 4, 1, 5}, {2, 8}, {5}};
        List<List<float[]>> padded = run(new int[] {8, 1}, calls);
        List<List<float[]>> exact = run(new int[] {5, 3, 2, 1}, calls);
        for (int i = 0; i < calls.length; i++) {
            for (int j = 0; j < padded.get(i).size(); j++) {
                assertClose(exact.get(i).get(j), padded.get(i).get(j), 1e-6, 1e-5);
            }
        }
    }

    /**
     * Runs the calls in order on both sides: a call of {@code n} tokens uses {@code decode} when
     * {@code n == 1}, else the smallest {@code prefill_T} bucket with {@code T ≥ n}, padded with
     * token {@code 31}. Returns the HLO outputs (logits then state) of every call.
     */
    private static List<List<float[]>> run(int[] rowCounts, int[][] calls) {
        return run(config(), new Qwen35HloExporter.Options(CONTEXT, rowCounts), calls);
    }

    private static List<List<float[]>> run(
            Qwen35.Configuration c, Qwen35HloExporter.Options options, int[][] calls) {
        ExportedModel exported = Qwen35HloExporter.export(c, options);
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());

        Map<String, float[]> w = weights(exported.manifest().weights(), new Random(42));
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            for (Slot s : exported.manifest().weights()) {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, w.get(s.name()))
                                .view(Shape.flat(s.type().dims())));
            }
            Qwen35 model = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            Qwen35.State state = model.newState(CONTEXT, 8);

            List<Object> weightArgs = new ArrayList<>();
            for (Slot s : exported.manifest().weights()) {
                weightArgs.add(Hlo.f32(w.get(s.name()), s.type().dims()));
            }
            List<Object> hloState = new ArrayList<>();
            for (Slot s : exported.manifest().state()) {
                float[] zeros = new float[Math.toIntExact(s.type().numElements())];
                hloState.add(Hlo.floats(s.type().elementType(), zeros, s.type().dims()));
            }

            List<List<float[]>> results = new ArrayList<>();
            int pos = 0;
            for (int[] tokens : calls) {
                model.ingest(
                        state, tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                @SuppressWarnings("unchecked")
                float[] expected =
                        Views.toFloatArray(
                                (MemoryView<MemorySegment>) model.logits(state, 0), "logits");

                EntryPoint entry = entryFor(exported, tokens.length);
                if (pos + entry.rows() > CONTEXT) {
                    // dynamic_update_slice would clamp the KV write: the manifest's contract
                    throw new IllegalArgumentException(entry.function() + " at " + pos);
                }
                int[] padded = java.util.Arrays.copyOf(tokens, entry.rows());
                java.util.Arrays.fill(padded, tokens.length, padded.length, 31);
                List<Object> args = new ArrayList<>(weightArgs);
                args.addAll(hloState);
                args.add(Hlo.i32(padded, padded.length));
                args.add(Hlo.i32(pos));
                if (entry.padded()) {
                    args.add(Hlo.i32(tokens.length));
                }
                List<Object> out = Interpreter.run(exported.program(), entry.function(), args);
                hloState = new ArrayList<>(out.subList(1, out.size()));

                String step =
                        entry.function()
                                + " tokens "
                                + java.util.Arrays.toString(tokens)
                                + " at "
                                + pos;
                System.out.printf(
                        "qwen35 hlo parity (%s), %s: logits max abs err %.2e, max rel err %.2e%n",
                        c.expertCount() > 0 ? "moe " + options.moe() : "dense",
                        step,
                        Hlo.maxAbsErr(expected, toFloats(out.get(0))),
                        Hlo.maxRelErr(expected, toFloats(out.get(0))));
                // the error grows along the recurrence: up to ~2.5e-4 on logits O(0.1..1), ~7e-4
                // with MoE layers (more summation-order differences per layer)
                assertClose(
                        expected, toFloats(out.get(0)), c.expertCount() > 0 ? 1.5e-3 : 5e-4, 1e-3);
                compareState(c, state, exported.manifest().state(), hloState, step);
                results.add(out.stream().map(Hlo::toFloats).toList());
                pos += tokens.length;
            }
            return results;
        }
    }

    private static EntryPoint entryFor(ExportedModel e, int n) {
        return e.manifest().entryPoints().stream()
                .filter(x -> n == 1 ? !x.padded() : x.padded() && x.rows() >= n)
                .min(java.util.Comparator.comparingInt(EntryPoint::rows))
                .orElseThrow(() -> new AssertionError("no entry for " + n + " tokens"));
    }

    private static void compareState(
            Qwen35.Configuration c,
            Qwen35.State state,
            List<Slot> slots,
            List<Object> hlo,
            String step) {
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isFullAttention()[l]) {
                // f16 caches: one f16 ulp, the f32 inputs differ in the last bits
                assertClose(Hlo.f16ToFloats(state.keyCache[l]), toFloats(hlo.get(i++)), 2e-3, 2e-3);
                assertClose(
                        Hlo.f16ToFloats(state.valueCache[l]), toFloats(hlo.get(i++)), 2e-3, 2e-3);
            } else {
                assertClose(
                        Views.toFloatArray(state.convState[l], "conv"),
                        toFloats(hlo.get(i++)),
                        1e-4,
                        1e-3);
                assertClose(
                        Views.toFloatArray(state.recurrentState[l], "ssm"),
                        toFloats(hlo.get(i++)),
                        1e-4,
                        1e-3);
            }
        }
        if (i != slots.size()) throw new AssertionError(step + ": " + i + " of " + slots.size());
    }

    /** The exported program prints, so it can be inspected or fed to other StableHLO tools. */
    @Test
    void exportedProgramHasOneEntryPerBatchSize() {
        ExportedModel e =
                Qwen35HloExporter.export(config(), new Qwen35HloExporter.Options(CONTEXT, 1, 4));
        org.junit.jupiter.api.Assertions.assertEquals(
                List.of("decode", "prefill_4"),
                e.manifest().entryPoints().stream().map(x -> x.function()).toList());
        org.junit.jupiter.api.Assertions.assertTrue(e.program().function("prefill_4").isPresent());
        TensorType logits =
                (TensorType)
                        ((com.qxotic.jota.stablehlo.type.FunctionType)
                                        e.program().function("decode").orElseThrow().functionType())
                                .results()
                                .get(0);
        org.junit.jupiter.api.Assertions.assertEquals(
                TensorType.of(FloatType.F32, 1, config().vocabularySize()), logits);
    }
}

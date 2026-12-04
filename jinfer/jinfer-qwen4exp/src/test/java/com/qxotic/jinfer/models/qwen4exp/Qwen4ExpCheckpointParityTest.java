package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.Arrays;
import java.util.Set;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A restored state continues as the state it was captured from: the same logits, bit for bit, for
 * the same batches, once the kernels are warm. The cuts fall inside an open pool, and on the long
 * prompt past the dense prefix, where the continuation selects pools whose keys the checkpoint
 * carried.
 */
@Tag("integration")
final class Qwen4ExpCheckpointParityTest {

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void aRestoredStateContinuesBitForBit(String quant) throws Exception {
        int[] prompt = Oracle.ints(Oracle.dir(quant + "/short").resolve("tokens.i32"));
        int[] longer = Oracle.ints(Oracle.dir(quant + "/long").resolve("tokens.i32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena);
            // PromptCache's law: stop one short, re-ingest the last token
            continues(model, arena, prompt, prompt.length - 1, prompt);
            // a cut inside a pool, then a continuation in one batch and a branch off the prefix
            continues(model, arena, prompt, 21, prompt);
            int[] branch = prompt.clone();
            for (int i = 21; i < branch.length; i++) branch[i] = prompt[branch.length - 1 - i + 21];
            continues(model, arena, prompt, 21, branch);
            // past the dense prefix: the continuation scores pools the checkpoint restored
            continues(model, arena, longer, 2301, longer);
        }
    }

    /**
     * With the draft block attached the checkpoint also holds its K/V and indexer rows and the
     * hidden state the next draft pairs with: a restored state continues and speculates as the
     * state it was captured from.
     */
    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void aRestoredStateSpeculatesAsBefore(String quant) throws Exception {
        int[] prompt = Oracle.ints(Oracle.dir(quant + "/short").resolve("tokens.i32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp plain =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena);
            Qwen4Exp model =
                    plain.withSpeculation(
                            TestModels.require(Qwen4ExpMtpParityTest.sidecar(quant)), arena);
            int cut = 21, n = prompt.length;
            assertTrue(
                    model.checkpointCodec().orElseThrow().byteSize(cut)
                            > plain.checkpointCodec().orElseThrow().byteSize(cut),
                    "the draft block's rows are in the checkpoint");
            continues(model, arena, prompt, cut, prompt);

            var codec = model.checkpointCodec().orElseThrow();
            MemorySegment blob = arena.allocate(codec.byteSize(cut), 64);
            int[] last = null;
            boolean settled = false;
            for (int round = 0; round < 8 && !settled; round++)
                try (Qwen4Exp.State state = model.newState(n + 40, n)) {
                    model.ingest(state, Batch.prefill(Arrays.copyOf(prompt, cut)));
                    codec.capture(state, 0, cut, blob);
                    model.ingest(state, Batch.prefill(Arrays.copyOfRange(prompt, cut, n)));
                    int[] now = speculate(model, state);
                    settled = Arrays.equals(last, now);
                    last = now;
                }
            assertTrue(settled, "speculation repeats itself once compiled");
            try (Qwen4Exp.State state = model.newState(n + 40, n)) {
                codec.restore(state, 0, cut, blob);
                state.resumeAt(cut);
                model.ingest(state, Batch.prefill(Arrays.copyOfRange(prompt, cut, n)));
                assertArrayEquals(last, speculate(model, state), "speculation after a restore");
            }
        }
    }

    private static int[] speculate(Qwen4Exp model, Qwen4Exp.State state) {
        return model.speculate(
                        state,
                        Sampler.ARGMAX,
                        new Constraints(24, Duration.ZERO, Set.of()),
                        3,
                        null,
                        null)
                .emitted()
                .toArray();
    }

    /**
     * Ingests {@code prefix[0, cut)}, captures it, and checks that {@code tokens[cut, n)} gives the
     * same logits on a state restored from the capture as on a fresh state fed {@code tokens[0,
     * cut)} and then the same batch.
     */
    private static void continues(
            Qwen4Exp model, Arena arena, int[] prefix, int cut, int[] tokens) {
        var codec = model.checkpointCodec().orElseThrow();
        int n = tokens.length;
        // the kernels settle first: while the JIT still swaps code in, two identical forwards
        // differ in their last bits, and this model turns last bits into different logits. Settled
        // is two fresh states in a row agreeing to the bit.
        float[] last = null;
        boolean settled = false;
        for (int warm = 0; warm < 8 && !settled; warm++)
            try (Qwen4Exp.State state = model.newState(n, n)) {
                model.ingest(state, Batch.prefill(Arrays.copyOf(prefix, cut)));
                model.ingest(state, Batch.prefill(Arrays.copyOfRange(tokens, cut, n)));
                float[] now = logits(model, state);
                settled = Arrays.equals(last, now);
                last = now;
            }
        if (!settled) throw new AssertionError("two identical forwards never agreed to the bit");
        MemorySegment blob = arena.allocate(codec.byteSize(cut), 64);
        float[] expected;
        try (Qwen4Exp.State state = model.newState(n, n)) {
            model.ingest(state, Batch.prefill(Arrays.copyOf(prefix, cut)));
            codec.capture(state, 0, cut, blob);
            // the reference continues from the prefix it actually read
            if (!Arrays.equals(Arrays.copyOf(prefix, cut), Arrays.copyOf(tokens, cut)))
                throw new AssertionError("a branch shares its prefix");
            model.ingest(state, Batch.prefill(Arrays.copyOfRange(tokens, cut, n)));
            expected = logits(model, state);
        }
        try (Qwen4Exp.State state = model.newState(n, n)) {
            codec.restore(state, 0, cut, blob);
            state.resumeAt(cut);
            MemorySegment again = arena.allocate(codec.byteSize(cut), 64);
            codec.capture(state, 0, cut, again);
            assertEquals(-1, blob.mismatch(again), "a restored state captures as it was captured");
            model.ingest(state, Batch.prefill(Arrays.copyOfRange(tokens, cut, n)));
            assertArrayEquals(expected, logits(model, state), "cut at " + cut + " of " + n);
        }
    }

    private static float[] logits(Qwen4Exp model, Qwen4Exp.State state) {
        float[] out = new float[model.configuration().vocabularySize()];
        Views.copyToArray(
                Views.castToSegmentBacked(model.logits(state, 0), "logits"),
                0,
                out,
                0,
                out.length,
                "logits");
        return out;
    }
}

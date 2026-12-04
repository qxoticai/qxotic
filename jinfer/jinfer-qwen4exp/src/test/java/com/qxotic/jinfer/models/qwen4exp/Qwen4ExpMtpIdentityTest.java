package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Set;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Speculation never changes what the model says: every token a draft-and-verify pass emits is the
 * target's own greedy choice at its position, and the stream is the plain greedy loop's.
 *
 * <p>The first holds on every backend. The second is asserted where the engine computes a row the
 * same way whatever batch it arrives in: without jam-native, whose batched kernels round the
 * activations to int8 where its single-row path keeps them F32 (the verify pass is a batch, the
 * plain loop single rows). The module's tests run one class per JVM, so the switch below is set
 * before the kernels choose their backends.
 */
@Tag("integration")
final class Qwen4ExpMtpIdentityTest {

    private static final int TOKENS = 64;

    static {
        for (String backend : new String[] {"native", "vector", "scalar"})
            System.setProperty("jam." + backend + ".disabled", "true");
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void speculationEmitsTheGreedyStream(String quant) throws Exception {
        int[] prompt = Oracle.ints(Oracle.dir(quant + "/short").resolve("tokens.i32"));
        try (Arena arena = Arena.ofShared()) {
            Path sidecar = TestModels.require(Qwen4ExpMtpParityTest.sidecar(quant));
            Qwen4Exp plain =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena);
            assertTrue(!plain.speculationReady(), "no draft block without the sidecar");
            Qwen4Exp model = plain.withSpeculation(sidecar, arena);
            assertTrue(model.speculationReady(), "the sidecar's draft block");
            int vocab = model.configuration().vocabularySize();
            int context = prompt.length + TOKENS + 16;

            // Compiled code is what repeats bit for bit (interpreted Vector API code sums in
            // another order), so the plain loop runs until two rounds in a row agree to the bit,
            // and the speculative loop gets one discarded round of its own.
            int[] greedy = null;
            float[][] logits = null; // the plain loop's, to explain a difference
            boolean settled = false;
            for (int round = 0; round < 6 && !settled; round++) {
                int[] tokens = new int[TOKENS];
                float[][] rows = new float[TOKENS][];
                try (Qwen4Exp.State state = plain.newState(context, prompt.length)) {
                    plain.ingest(state, Batch.prefill(prompt));
                    for (int i = 0; i < TOKENS; i++) {
                        rows[i] =
                                Oracle.rows(
                                        Views.castToSegmentBacked(plain.logits(state, 0), "logits"),
                                        1,
                                        vocab);
                        tokens[i] = Oracle.argmax(rows[i], 0, vocab);
                        plain.ingest(state, Batch.prefill(new int[] {tokens[i]}));
                    }
                }
                settled = logits != null && java.util.Arrays.deepEquals(logits, rows);
                System.out.printf(
                        "%s plain round %d: repeats the last %b%n", quant, round, settled);
                greedy = tokens;
                logits = rows;
            }
            assertTrue(settled, "the plain loop repeats itself bit for bit once compiled");
            try (Qwen4Exp.State state = model.newState(context, prompt.length)) {
                model.ingest(state, Batch.prefill(prompt));
                model.speculate(
                        state,
                        Sampler.ARGMAX,
                        new Constraints(TOKENS, Duration.ZERO, Set.of()),
                        3,
                        null,
                        null);
            }

            for (int depth : new int[] {1, 3, 8}) {
                try (Qwen4Exp.State state = model.newState(context, prompt.length)) {
                    model.ingest(state, Batch.prefill(prompt));
                    int[] audited = {0}, violations = {0};
                    SpeculationResult result =
                            model.speculate(
                                    state,
                                    Sampler.ARGMAX,
                                    new Constraints(TOKENS, Duration.ZERO, Set.of()),
                                    depth,
                                    null,
                                    (token, targetArgmax) -> {
                                        audited[0]++;
                                        if (token != targetArgmax) violations[0]++;
                                    });
                    System.out.printf(
                            "%s depth %d: %d emitted, drafted %d, accepted %d, rejected %d,"
                                    + " %d target forwards%n",
                            quant,
                            depth,
                            result.emitted().length(),
                            result.drafted(),
                            result.accepted(),
                            result.drafted() - result.accepted(),
                            result.forwards());
                    assertEquals(TOKENS, result.emitted().length(), "emitted");
                    assertEquals(TOKENS, audited[0], "every emitted token was audited");
                    assertEquals(0, violations[0], "emitted tokens that were not the target's");
                    assertTrue(result.accepted() > 0, "accepted drafts");
                    assertTrue(result.forwards() < TOKENS, "fewer target forwards than tokens");
                    assertEquals(
                            prompt.length + result.committed().length(),
                            state.position(),
                            "the committed tokens are the state's");
                    int[] emitted = result.emitted().toArray();
                    int d = 0;
                    while (d < TOKENS && emitted[d] == greedy[d]) d++;
                    if (d < TOKENS)
                        System.out.printf(
                                "%s depth %d: first difference at %d, the plain loop's margin"
                                        + " between the two tokens is %.4f%n",
                                quant, depth, d, logits[d][greedy[d]] - logits[d][emitted[d]]);
                    assertArrayEquals(greedy, emitted, "depth " + depth + ": the stream");

                    // and again after a reset: the draft block's caches and pending hidden reset
                    state.reset();
                    model.ingest(state, Batch.prefill(prompt));
                    SpeculationResult replay =
                            model.speculate(
                                    state,
                                    Sampler.ARGMAX,
                                    new Constraints(TOKENS, Duration.ZERO, Set.of()),
                                    depth,
                                    null,
                                    null);
                    assertEquals(result.emitted(), replay.emitted(), "a reset state repeats it");
                }
            }

            try (Qwen4Exp.State state = plain.newState(context, prompt.length)) {
                plain.ingest(state, Batch.prefill(prompt));
                IllegalStateException refused =
                        assertThrows(
                                IllegalStateException.class,
                                () ->
                                        plain.speculate(
                                                state,
                                                Sampler.ARGMAX,
                                                new Constraints(4, Duration.ZERO, Set.of()),
                                                2,
                                                null,
                                                null));
                assertTrue(refused.getMessage().contains("mtp-"), refused.getMessage());
            }
        }
    }
}

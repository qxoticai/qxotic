package com.qxotic.jinfer.distributed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Real checkpoints through {@link Models#load} with {@code -Djinfer.distributed=inproc}: the
 * provider plans each model over two in-process workers that load their layers from the file. The
 * logits must agree with the bundled {@code Llama} (to float rounding: jinfer kernels are not
 * bit-reproducible call to call), greedy tokens must be the same, and the chat setup must match.
 *
 * <p>Per model: 64 greedy steps; a 300-token {@link Batch#score} (several micro-batches, every
 * row's logits); a 2 000-token prompt in micro-batches of {@value #MAX_TOKENS} against {@code
 * Llama} fed the same chunks. Prints load, prefill and decode times of both.
 *
 * <pre>
 * mvn -f jinfer/jinfer-distributed-kubernetes/pom.xml test -Dsurefire.excludedGroups= -Dgroups=integration
 * </pre>
 */
@Tag("integration")
class RealModelInProcessTest {

    private static final int CONTEXT = 2304;
    private static final int MAX_TOKENS = 256;
    private static final int GREEDY_STEPS = 64;
    private static final int SCORE_TOKENS = 300;
    private static final int LONG_TOKENS = 2000;

    @ParameterizedTest
    @ValueSource(
            strings = {
                "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:Q8_0",
                "hf.co/ggml-org/SmolLM3-3B-GGUF:Q4_K_M",
                "hf.co/openbmb/MiniCPM5-1B-GGUF:Q8_0"
            })
    void overTwoInProcessWorkersMatchesTheBundledModel(String ref) throws Exception {
        Assumptions.assumeTrue(
                ref.contains(System.getProperty("real.models", "")), "-Dreal.models filter");
        Path path = TestModels.require(ref);
        try (Arena weights = Arena.ofShared()) {
            long t0 = System.nanoTime();
            LoadedModel<?> bundled = Models.load(path, weights);
            long t1 = System.nanoTime();
            assertInstanceOf(Llama.class, bundled.model());
            LoadedModel<?> distributed;
            System.setProperty(DistributedSettings.MODE, "inproc");
            System.setProperty(DistributedSettings.WORKERS, "2");
            System.setProperty(DistributedSettings.CONTEXT, Integer.toString(CONTEXT));
            System.setProperty(DistributedSettings.MAX_TOKENS, Integer.toString(MAX_TOKENS));
            try {
                distributed = Models.load(path, weights);
            } finally {
                System.clearProperty(DistributedSettings.MODE);
                System.clearProperty(DistributedSettings.WORKERS);
                System.clearProperty(DistributedSettings.CONTEXT);
                System.clearProperty(DistributedSettings.MAX_TOKENS);
            }
            long t2 = System.nanoTime();
            report(ref, "load", t1 - t0, t2 - t1, 1);
            DistributedLlama model = assertInstanceOf(DistributedLlama.class, distributed.model());
            try {
                assertEquals(bundled.stopTokens(), distributed.stopTokens());
                assertEquals(
                        bundled.template().map(t -> t.getClass()),
                        distributed.template().map(t -> t.getClass()));
                LanguageModel<?, ?, Llama.State> reference = asLlama(bundled);
                int[] prompt =
                        bundled.tokenizer()
                                .encodeToArray(
                                        "Pipeline parallelism splits a model's layers over"
                                                + " several machines, so that");
                int[] text = longText(bundled, LONG_TOKENS);
                warmUp(reference, model, Arrays.copyOf(text, MAX_TOKENS));
                greedy(ref, reference, model, prompt, GREEDY_STEPS);
                score(ref, reference, model, Arrays.copyOf(text, SCORE_TOKENS));
                longPrefill(ref, reference, model, text, 8);
            } finally {
                model.session().close();
            }
        }
    }

    /**
     * Runs every kernel path once (prefill, decode, scored rows) before any comparison: while the
     * JIT is still compiling the Vector API kernels, the bundled model disagrees with itself by far
     * more than float rounding (seen: 4e-2 of the logits' range on Llama 3.2 1B, enough to flip a
     * near-tie greedy token), and a cold first state would be the odd one out.
     */
    private static void warmUp(
            LanguageModel<?, ?, Llama.State> reference, DistributedLlama model, int[] tokens) {
        for (int round = 0; round < 2; round++) {
            try (Llama.State r = reference.newState(CONTEXT, MAX_TOKENS);
                    DistributedLlama.State d = model.newState(CONTEXT, MAX_TOKENS)) {
                reference.ingest(r, Batch.score(tokens));
                model.ingest(d, Batch.score(tokens));
                for (int step = 0; step < 32; step++) {
                    reference.ingest(r, Batch.step(tokens[step]));
                    model.ingest(d, Batch.step(tokens[step]));
                    logits(reference, r, 0);
                    logits(model, d, 0);
                }
            }
        }
    }

    /**
     * Prefill, then {@code steps} greedy steps: same token at every step, logits as close to the
     * bundled model as a second bundled state is (the control).
     */
    private static void greedy(
            String ref,
            LanguageModel<?, ?, Llama.State> reference,
            DistributedLlama model,
            int[] prompt,
            int steps) {
        Drift drift = new Drift(ref + " greedy " + steps);
        try (Llama.State expected = reference.newState(CONTEXT, MAX_TOKENS);
                Llama.State control = reference.newState(CONTEXT, MAX_TOKENS);
                DistributedLlama.State actual = model.newState(CONTEXT, MAX_TOKENS)) {
            reference.ingest(expected, Batch.prefill(prompt));
            reference.ingest(control, Batch.prefill(prompt));
            model.ingest(actual, Batch.prefill(prompt));
            long te = 0, ta = 0;
            for (int step = 0; step < steps; step++) {
                int next =
                        drift.add(
                                "step " + step,
                                logits(reference, expected, 0),
                                logits(model, actual, 0),
                                logits(reference, control, 0));
                long s0 = System.nanoTime();
                reference.ingest(expected, Batch.step(next));
                long s1 = System.nanoTime();
                model.ingest(actual, Batch.step(next));
                te += s1 - s0;
                ta += System.nanoTime() - s1;
                reference.ingest(control, Batch.step(next));
            }
            report(ref, "decode (per token)", te / steps, ta / steps, 1);
        }
        drift.check();
    }

    /**
     * {@code Batch.score} over several micro-batches, every row's logits; the bundled model scores
     * the same chunks as the pipeline cuts (a different batch shape changes the rounding).
     */
    private static void score(
            String ref,
            LanguageModel<?, ?, Llama.State> reference,
            DistributedLlama model,
            int[] tokens) {
        Drift drift = new Drift(ref + " score " + tokens.length);
        try (Llama.State expected = reference.newState(CONTEXT, MAX_TOKENS);
                Llama.State control = reference.newState(CONTEXT, MAX_TOKENS);
                DistributedLlama.State actual = model.newState(CONTEXT, tokens.length)) {
            long s0 = System.nanoTime();
            model.ingest(actual, Batch.score(tokens));
            long s1 = System.nanoTime();
            assertEquals(tokens.length, actual.outputCount());
            long te = 0;
            for (int off = 0; off < tokens.length; off += MAX_TOKENS) {
                int[] chunk =
                        Arrays.copyOfRange(tokens, off, Math.min(tokens.length, off + MAX_TOKENS));
                long c0 = System.nanoTime();
                reference.ingest(expected, Batch.score(chunk));
                te += System.nanoTime() - c0;
                reference.ingest(control, Batch.score(chunk));
                assertEquals(chunk.length, expected.outputCount());
                for (int row = 0; row < chunk.length; row++) {
                    drift.add(
                            "row " + (off + row),
                            logits(reference, expected, row),
                            logits(model, actual, off + row),
                            logits(reference, control, row));
                }
            }
            report(ref, "score " + tokens.length, te, s1 - s0, tokens.length);
        }
        drift.check();
    }

    /**
     * A prompt of {@code text.length} tokens: {@code Llama} fed chunks of {@link #MAX_TOKENS}, the
     * distributed model the whole batch (it cuts the same chunks); then {@code steps} greedy steps.
     */
    private static void longPrefill(
            String ref,
            LanguageModel<?, ?, Llama.State> reference,
            DistributedLlama model,
            int[] text,
            int steps) {
        Drift drift = new Drift(ref + " prefill " + text.length);
        try (Llama.State expected = reference.newState(CONTEXT, MAX_TOKENS);
                Llama.State control = reference.newState(CONTEXT, MAX_TOKENS);
                DistributedLlama.State actual = model.newState(CONTEXT, text.length)) {
            long te = 0;
            for (int off = 0; off < text.length; off += MAX_TOKENS) {
                Batch chunk =
                        Batch.prefill(
                                Arrays.copyOfRange(
                                        text, off, Math.min(text.length, off + MAX_TOKENS)));
                long c0 = System.nanoTime();
                reference.ingest(expected, chunk);
                te += System.nanoTime() - c0;
                reference.ingest(control, chunk);
            }
            long s1 = System.nanoTime();
            model.ingest(actual, Batch.prefill(text));
            long s2 = System.nanoTime();
            report(ref, "prefill " + text.length, te, s2 - s1, text.length);
            assertEquals(expected.position(), actual.position());
            for (int step = 0; step <= steps; step++) {
                int next =
                        drift.add(
                                "step " + step,
                                logits(reference, expected, 0),
                                logits(model, actual, 0),
                                logits(reference, control, 0));
                reference.ingest(expected, Batch.step(next));
                model.ingest(actual, Batch.step(next));
                reference.ingest(control, Batch.step(next));
            }
        }
        drift.check();
    }

    /**
     * Worst logits difference, relative to the logits' range, of the pipeline and of a control (a
     * second bundled state fed the same batches) against the bundled model. The pipeline must stay
     * within the larger of 1e-4 and four times the control's drift, and pick the same argmax.
     */
    private static final class Drift {
        private final String what;
        private double pipeline;
        private double control;
        private String worstAt = "-";

        Drift(String what) {
            this.what = what;
        }

        /** Records one position; returns the bundled model's argmax. */
        int add(String at, float[] expected, float[] actual, float[] reference) {
            assertEquals(expected.length, actual.length, what + " " + at);
            float scale = 1f;
            for (float v : expected) {
                scale = Math.max(scale, Math.abs(v));
            }
            double p = 0, c = 0;
            for (int i = 0; i < expected.length; i++) {
                p = Math.max(p, Math.abs(expected[i] - actual[i]));
                c = Math.max(c, Math.abs(expected[i] - reference[i]));
            }
            if (p / scale > pipeline) {
                pipeline = p / scale;
                worstAt = at;
            }
            control = Math.max(control, c / scale);
            int best = argmax(expected);
            int got = argmax(actual);
            if (best != got) {
                throw new AssertionError(
                        String.format(
                                Locale.ROOT,
                                "%s %s: argmax %d, pipeline %d; bundled logits %.6f vs %.6f,"
                                        + " pipeline %.6f vs %.6f; drift here %.2e (control"
                                        + " %.2e, scale %.2f), worst so far %.2e at %s",
                                what,
                                at,
                                best,
                                got,
                                expected[best],
                                expected[got],
                                actual[best],
                                actual[got],
                                p / scale,
                                c / scale,
                                scale,
                                pipeline,
                                worstAt));
            }
            return best;
        }

        void check() {
            System.out.printf(
                    Locale.ROOT,
                    "[%s] relative logits drift: pipeline %.2e (worst at %s), control %.2e%n",
                    what,
                    pipeline,
                    worstAt,
                    control);
            assertTrue(
                    pipeline <= Math.max(1e-4, 4 * control),
                    what
                            + ": pipeline drift "
                            + pipeline
                            + " at "
                            + worstAt
                            + " exceeds max(1e-4, 4 x control "
                            + control
                            + ")");
        }
    }

    /** At least {@code tokens} tokens of varied English text, cut to exactly {@code tokens}. */
    private static int[] longText(LoadedModel<?> loaded, int tokens) {
        String[] subjects = {
            "The planner", "Each worker", "The driver", "A stage", "The ring", "Rank zero"
        };
        String[] verbs = {"assigns", "computes", "forwards", "receives", "checks", "keeps"};
        String[] objects = {
            "the hidden rows of a micro-batch",
            "its contiguous range of layers",
            "the key and value caches of every sequence",
            "the logits of the last position",
            "a plan that fits the memory of each node",
            "the activations of the previous stage"
        };
        StringBuilder sb = new StringBuilder();
        int[] ids = new int[0];
        for (int i = 0; ids.length < tokens; i++) {
            for (int j = 0; j < 64; j++, i++) {
                sb.append(subjects[i % subjects.length])
                        .append(' ')
                        .append(verbs[(i / 6) % verbs.length])
                        .append(' ')
                        .append(objects[(i / 36) % objects.length])
                        .append(" in step ")
                        .append(i)
                        .append(". ");
            }
            ids = loaded.tokenizer().encodeToArray(sb.toString());
        }
        assertTrue(ids.length >= tokens);
        return Arrays.copyOf(ids, tokens);
    }

    private static void report(String ref, String what, long bundled, long pipelined, int tokens) {
        String perToken =
                tokens > 1
                        ? String.format(
                                Locale.ROOT,
                                "  (%.1f vs %.1f tokens/s)",
                                tokens * 1e9 / bundled,
                                tokens * 1e9 / pipelined)
                        : "";
        System.out.printf(
                Locale.ROOT,
                "[%s] %s: bundled %.1f ms, 2 in-process workers %.1f ms%s%n",
                ref,
                what,
                bundled / 1e6,
                pipelined / 1e6,
                perToken);
    }

    @SuppressWarnings("unchecked")
    private static LanguageModel<?, ?, Llama.State> asLlama(LoadedModel<?> loaded) {
        return (LanguageModel<?, ?, Llama.State>) loaded.model();
    }

    private static <S extends ContextState> float[] logits(
            LanguageModel<?, ?, S> m, S state, int output) {
        return Views.toFloatArray(Views.castToSegmentBacked(m.logits(state, output), "l"), "l");
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}

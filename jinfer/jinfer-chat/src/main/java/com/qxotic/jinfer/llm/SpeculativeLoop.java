package com.qxotic.jinfer.llm;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.llm.Generator.FinishReason;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.telemetry.SpeculationEvent;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.OptionalInt;
import java.util.Set;

/**
 * Shared draft-and-verify speculative decoding loop used by every self-speculative model family
 * (BailingMoe3 NextN, Qwen 3.5 MTP, Gemma 4 MTP). Owns depth validation, pre-allocated candidate
 * and rollback prefix buffers, sample-and-accept verification, bounds checking on sampled token
 * ids, lockstep stop/abort accounting, {@link SpeculationAudit} argmax tracking, deadline checks,
 * and JFR {@link SpeculationEvent} emission.
 */
public final class SpeculativeLoop {

    private SpeculativeLoop() {}

    /** Model-specific hooks for one speculative decode session. */
    public interface Driver {
        int vocabSize();

        int position();

        int contextCapacity();

        /** Pre-allocated verification logits buffer of shape {@code [depth + 1, vocabSize]}. */
        MemoryView<MemorySegment> vlogits();

        /** Logits for the last already-ingested row (seeds the first verified token). */
        MemoryView<?> initialLogits();

        /** Runs before drafting (e.g. recurrent state checkpoint); default no-op. */
        default void prepareStep(int basePos, int drafts) {}

        /**
         * Fills {@code candidates[1..drafts]} starting from the already-populated {@code
         * candidates[0]}. Only invoked when {@code drafts > 0}.
         */
        void draft(int[] candidates, int drafts);

        /**
         * Runs one backbone forward over {@code candidates} (length {@code drafts + 1}) and writes
         * all {@code drafts + 1} logit rows into {@code vlogits}.
         */
        void verify(int[] candidates, MemoryView<MemorySegment> vlogits);

        /**
         * Commits {@code candidates[0..keep)}, rolling back any rejected tail past {@code keep},
         * and returns any extra backbone forwards performed (e.g. {@code 1} for recurrent
         * re-ingest, {@code 0} for in-place KV rollback). {@code prefix} is a pre-allocated buffer
         * of length {@code keep} when {@code keep < drafts + 1}, or {@code null} otherwise.
         */
        int commit(int basePos, int[] candidates, int[] prefix, int accepted, int keep, int drafts);
    }

    /** Validates {@code depth} in {@code 1..8} and clamps to {@code batchCapacity - 1}. */
    public static int clampDepth(int depth, int batchCapacity) {
        if (depth < 1 || depth > 8) {
            throw new IllegalArgumentException("speculation depth " + depth + " outside 1..8");
        }
        return Math.max(0, Math.min(depth, batchCapacity - 1));
    }

    public static SpeculationResult run(
            Driver driver,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit) {
        if (depth < 0 || depth > 8) {
            throw new IllegalArgumentException("speculation depth " + depth + " outside 0..8");
        }
        long started = System.nanoTime();
        SpeculationResult result =
                walk(
                        driver,
                        maxTokens,
                        timeoutNanos,
                        stops,
                        depth,
                        sampler,
                        listener,
                        audit,
                        started);
        SpeculationEvent event = new SpeculationEvent();
        if (event.isEnabled()) {
            event.draftedTokens = result.drafted();
            event.acceptedTokens = result.accepted();
            event.forwards = result.forwards();
            event.commit();
        }
        return result;
    }

    private static SpeculationResult walk(
            Driver driver,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit,
            long started) {
        IntSequence.Builder emitted = IntSequence.newBuilder();
        IntSequence.Builder committed = IntSequence.newBuilder();
        int drafted = 0, acceptedTotal = 0, forwards = 0;
        if (maxTokens <= 0 || driver.position() >= driver.contextCapacity()) {
            return result(
                    emitted, committed, OptionalInt.empty(), FinishReason.LENGTH, started, 0, 0, 0);
        }

        int vocab = driver.vocabSize();
        MemoryView<MemorySegment> vlogits = driver.vlogits();
        int[][] blocks = new int[depth + 1][];
        for (int d = 0; d <= depth; d++) blocks[d] = new int[d + 1];
        int[][] prefixes = new int[depth + 1][];
        for (int len = 1; len <= depth; len++) prefixes[len] = new int[len];

        MemoryView<?> promptLogits = driver.initialLogits();
        int next = sample(sampler, promptLogits, vocab);
        int pending =
                audit == null
                        ? 0
                        : Ops.argmax(Views.castToSegmentBacked(promptLogits, "logits"), 0, vocab);
        int[] targetArgmax = audit == null ? null : new int[depth + 1];

        FinishReason finish = FinishReason.LENGTH;
        while (emitted.size() < maxTokens
                && driver.position() < driver.contextCapacity()
                && (timeoutNanos <= 0 || System.nanoTime() - started < timeoutNanos)) {
            int drafts =
                    Math.min(
                            depth,
                            Math.min(
                                    driver.contextCapacity() - driver.position() - 1,
                                    maxTokens - emitted.size() - 1));
            int[] candidates = blocks[drafts];
            int basePos = driver.position();
            driver.prepareStep(basePos, drafts);

            candidates[0] = next;
            if (drafts > 0) driver.draft(candidates, drafts);
            drafted += drafts;

            driver.verify(candidates, vlogits);
            forwards++;

            int accepted = 0;
            int nextAfter = -1;
            while (accepted < drafts) {
                MemoryView<MemorySegment> row = row(vlogits, accepted, vocab);
                if (targetArgmax != null) targetArgmax[accepted] = Ops.argmax(row, 0, vocab);
                int target = sample(sampler, row, vocab);
                if (candidates[accepted + 1] == target) accepted++;
                else {
                    nextAfter = target;
                    break;
                }
            }
            if (nextAfter < 0) {
                MemoryView<MemorySegment> row = row(vlogits, accepted, vocab);
                if (targetArgmax != null) targetArgmax[accepted] = Ops.argmax(row, 0, vocab);
                nextAfter = sample(sampler, row, vocab);
            }
            acceptedTotal += accepted;

            int stop = -1;
            for (int i = 0; i <= accepted && stop < 0; i++) {
                if (stops.contains(candidates[i])) stop = i;
            }
            int keep = stop >= 0 ? stop + 1 : accepted + 1;
            int[] prefix = keep < drafts + 1 ? prefixes[keep] : null;
            forwards += driver.commit(basePos, candidates, prefix, accepted, keep, drafts);

            for (int i = 0; i < keep; i++) {
                committed.add(candidates[i]);
                if (listener != null) listener.onIngested(candidates[i]);
            }

            boolean aborted = false;
            for (int i = 0; i < keep && (stop < 0 || i < stop); i++) {
                emitted.add(candidates[i]);
                if (audit != null) {
                    audit.onEmit(candidates[i], i == 0 ? pending : targetArgmax[i - 1]);
                }
                if (listener != null && !listener.onToken(candidates[i])) {
                    aborted = true;
                    break;
                }
                if (emitted.size() >= maxTokens) {
                    return result(
                            emitted,
                            committed,
                            OptionalInt.empty(),
                            FinishReason.LENGTH,
                            started,
                            drafted,
                            acceptedTotal,
                            forwards);
                }
            }
            if (audit != null) pending = targetArgmax[accepted];
            next = nextAfter;

            if (aborted) {
                return result(
                        emitted,
                        committed,
                        OptionalInt.empty(),
                        FinishReason.ABORT,
                        started,
                        drafted,
                        acceptedTotal,
                        forwards);
            }
            if (stop >= 0) {
                if (listener != null) listener.onToken(candidates[stop]);
                return result(
                        emitted,
                        committed,
                        OptionalInt.of(candidates[stop]),
                        FinishReason.STOP,
                        started,
                        drafted,
                        acceptedTotal,
                        forwards);
            }
        }
        if (timeoutNanos > 0
                && System.nanoTime() - started >= timeoutNanos
                && emitted.size() < maxTokens) {
            finish = FinishReason.TIMEOUT;
        }
        return result(
                emitted,
                committed,
                OptionalInt.empty(),
                finish,
                started,
                drafted,
                acceptedTotal,
                forwards);
    }

    private static int sample(Sampler sampler, MemoryView<?> logits, int vocabularySize) {
        int token = sampler.sampleToken(logits);
        if (token < 0 || token >= vocabularySize) {
            throw new IllegalArgumentException(
                    "sampler returned token id " + token + " outside [0," + vocabularySize + ")");
        }
        return token;
    }

    private static MemoryView<MemorySegment> row(
            MemoryView<MemorySegment> matrix, int row, int vocab) {
        return matrix.slice(0, row, row + 1).view(Shape.flat(vocab));
    }

    private static SpeculationResult result(
            IntSequence.Builder emitted,
            IntSequence.Builder committed,
            OptionalInt stop,
            FinishReason finish,
            long started,
            int drafted,
            int accepted,
            int forwards) {
        return new SpeculationResult(
                emitted.build(),
                committed.build(),
                stop,
                finish,
                Duration.ofNanos(System.nanoTime() - started),
                drafted,
                accepted,
                forwards);
    }
}

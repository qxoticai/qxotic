package com.qxotic.jinfer.models.gemma4;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.llm.SpeculativeLoop;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.Set;

/**
 * Self-speculative decode over the Gemma 4 MTP draft head. Per iteration: chain {@code depth}
 * greedy drafts through {@link Gemma4MtpDecoder} (no backbone forwards), then verify them in ONE
 * backbone ALL-outputs batch via {@link SpeculativeLoop}; SWA ring slots overwritten by the verify
 * batch are snapshotted and restored on rejection.
 */
final class Gemma4Speculative {

    private Gemma4Speculative() {}

    /**
     * Pre-allocated per-STATE speculation scratch, from the state's own arena: freed exactly when
     * the state closes.
     */
    static final class Scratch {
        final Gemma4MtpDecoder decoder;
        final MemoryView<MemorySegment> vlogits; // verify rows [depth+1, vocab], one head GEMM
        final MemoryView<MemorySegment> h; // the draft chain's seed hidden
        final MemoryView<MemorySegment>[] swaSaveK; // pre-verify SWA ring slots [depth+1, kvDim]
        final MemoryView<MemorySegment>[] swaSaveV;
        final int depth;

        @SuppressWarnings("unchecked")
        Scratch(Gemma4 model, Gemma4.State s, int depth) {
            var arena = s.specArena();
            Gemma4.Configuration c = model.configuration();
            this.decoder = model.mtpDecoder(arena);
            this.vlogits = Views.allocateF32(arena, (long) depth + 1, c.vocabularySize());
            this.h = Views.allocateF32(arena, c.embeddingLength());
            this.swaSaveK = new MemoryView[c.ownKvLayers()];
            this.swaSaveV = new MemoryView[c.ownKvLayers()];
            for (int l = 0; l < c.ownKvLayers(); l++) {
                if (c.isSwa()[l]) {
                    int kvDim = c.kvDim(l);
                    this.swaSaveK[l] = Views.allocateF16(arena, (long) depth + 1, kvDim);
                    this.swaSaveV[l] = Views.allocateF16(arena, (long) depth + 1, kvDim);
                }
            }
            this.depth = depth;
        }
    }

    public static SpeculationResult generate(
            Gemma4 model,
            Gemma4.State s,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit) {
        if (depth < 1 || depth > 8) {
            throw new IllegalArgumentException("speculation depth " + depth + " outside 1..8");
        }
        if (!model.speculationReady())
            throw new IllegalStateException(
                    "MTP sidecar not loaded - use loadWithMtp(gguf, mtpSidecar, arena)");
        int effectiveDepth = SpeculativeLoop.clampDepth(depth, s.batchCapacity());
        Scratch scratch = s.specScratch;
        if (scratch == null || scratch.depth < effectiveDepth) {
            scratch = new Scratch(model, s, effectiveDepth);
            s.specScratch = scratch;
        }
        // Seed precondition check runs even when maxTokens == 0 (preserves contract).
        int lastRow = s.lastBatchSize() - 1;
        if (lastRow < 0 || s.lastTokens == null || lastRow >= s.lastTokens.length) {
            throw new IllegalStateException(
                    "speculation continues from a token batch: ingest one (a prompt or a step)"
                            + " before speculate, media rows or a rewind leave no seed");
        }
        Gemma4.Configuration config = model.configuration();
        int vocab = config.vocabularySize();
        int dim = config.embeddingLength();
        Scratch active = scratch;
        Convert.copyF32(s.residual, (long) lastRow * dim, active.h, 0, dim);

        return SpeculativeLoop.run(
                new SpeculativeLoop.Driver() {
                    private int tLast = s.lastTokens[lastRow];
                    private boolean savedSwa;

                    @Override
                    public int vocabSize() {
                        return vocab;
                    }

                    @Override
                    public int position() {
                        return s.position();
                    }

                    @Override
                    public int contextCapacity() {
                        return s.contextCapacity();
                    }

                    @Override
                    public MemoryView<MemorySegment> vlogits() {
                        return active.vlogits;
                    }

                    @Override
                    public MemoryView<?> initialLogits() {
                        return model.logits(s, s.outputCount() - 1);
                    }

                    @Override
                    public void draft(int[] candidates, int drafts) {
                        int pos = s.position() - 1;
                        active.decoder.draft(s, active.h, 0, tLast, pos);
                        int dTok = candidates[0];
                        for (int i = 1; i <= drafts; i++) {
                            MemoryView<MemorySegment> dl =
                                    active.decoder.draft(
                                            s, active.decoder.chainedHidden(), 0, dTok, pos);
                            dTok = Ops.argmax(dl, 0, vocab);
                            candidates[i] = dTok;
                        }
                    }

                    @Override
                    public void verify(int[] candidates, MemoryView<MemorySegment> vlogits) {
                        int basePos = s.position();
                        int drafts = candidates.length - 1;
                        savedSwa = basePos + drafts >= config.slidingWindow();
                        if (savedSwa) {
                            saveSwaSlots(
                                    config,
                                    s,
                                    active.swaSaveK,
                                    active.swaSaveV,
                                    basePos,
                                    drafts + 1);
                        }
                        model.ingest(s, Batch.score(candidates));
                        model.logitsAll(s, vlogits);
                    }

                    @Override
                    public int commit(
                            int basePos,
                            int[] candidates,
                            int[] prefix,
                            int accepted,
                            int keep,
                            int drafts) {
                        // Extract next iteration's seed BEFORE rollback.
                        Convert.copyF32(s.residual, (long) accepted * dim, active.h, 0, dim);
                        tLast = candidates[accepted];
                        s.resumeAt(basePos + keep);
                        if (savedSwa && keep <= drafts) {
                            restoreSwaSlots(
                                    config,
                                    s,
                                    active.swaSaveK,
                                    active.swaSaveV,
                                    basePos,
                                    keep,
                                    drafts + 1);
                        }
                        return 0;
                    }
                },
                maxTokens,
                timeoutNanos,
                stops,
                effectiveDepth,
                sampler,
                listener,
                audit);
    }

    static void saveSwaSlots(
            Gemma4.Configuration config,
            Gemma4.State s,
            MemoryView<MemorySegment>[] saveK,
            MemoryView<MemorySegment>[] saveV,
            int basePos,
            int count) {
        copySwaSlots(config, s, saveK, saveV, basePos, 0, count, false);
    }

    static void restoreSwaSlots(
            Gemma4.Configuration config,
            Gemma4.State s,
            MemoryView<MemorySegment>[] saveK,
            MemoryView<MemorySegment>[] saveV,
            int basePos,
            int from,
            int count) {
        copySwaSlots(config, s, saveK, saveV, basePos, from, count, true);
    }

    private static void copySwaSlots(
            Gemma4.Configuration config,
            Gemma4.State s,
            MemoryView<MemorySegment>[] saveK,
            MemoryView<MemorySegment>[] saveV,
            int basePos,
            int from,
            int count,
            boolean restore) {
        int mask = config.slidingWindow() - 1;
        MemoryView<MemorySegment>[] srcK = restore ? saveK : s.keyCache;
        MemoryView<MemorySegment>[] srcV = restore ? saveV : s.valueCache;
        MemoryView<MemorySegment>[] dstK = restore ? s.keyCache : saveK;
        MemoryView<MemorySegment>[] dstV = restore ? s.valueCache : saveV;
        int step = restore ? -1 : 1;
        for (int l = 0; l < config.ownKvLayers(); l++) {
            if (saveK[l] == null) continue;
            long rowBytes = (long) config.kvDim(l) * Short.BYTES;
            MemorySegment ks = srcK[l].memory().base(), vs = srcV[l].memory().base();
            MemorySegment kd = dstK[l].memory().base(), vd = dstV[l].memory().base();
            long ksBase = srcK[l].byteOffset(), vsBase = srcV[l].byteOffset();
            long kdBase = dstK[l].byteOffset(), vdBase = dstV[l].byteOffset();
            // reverse on restore preserves earliest pre-verify values even if count > slidingWindow
            for (int i = restore ? count - 1 : from; restore ? i >= from : i < count; i += step) {
                long ringOff = (long) ((basePos + i) & mask) * rowBytes;
                long saveOff = (long) i * rowBytes;
                long srcOff = restore ? saveOff : ringOff;
                long dstOff = restore ? ringOff : saveOff;
                MemorySegment.copy(ks, ksBase + srcOff, kd, kdBase + dstOff, rowBytes);
                MemorySegment.copy(vs, vsBase + srcOff, vd, vdBase + dstOff, rowBytes);
            }
        }
    }
}

package com.qxotic.jinfer.models.bailingmoe3;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.llm.SpeculativeLoop;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.Set;

/** Draft-and-verify loop for BailingMoe3's embedded single-layer NextN head. */
final class BailingMoe3Speculative {

    private BailingMoe3Speculative() {}

    static final class Scratch {
        final MemoryView<MemorySegment> verificationLogits;
        final BailingMoe3CheckpointCodec codec;
        final MemorySegment checkpoint;
        final int depth;

        Scratch(BailingMoe3 model, BailingMoe3.State state, int depth) {
            var arena = state.specArena();
            int vocab = model.configuration().vocabularySize();
            verificationLogits = Views.allocateF32(arena, (long) depth + 1, vocab);
            codec = new BailingMoe3CheckpointCodec(model.configuration());
            checkpoint = arena.allocateMemory(codec.byteSize(0), 64).base();
            this.depth = depth;
        }
    }

    static SpeculationResult generate(
            BailingMoe3 model,
            BailingMoe3.State state,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit) {
        if (depth < 1 || depth > 8)
            throw new IllegalArgumentException("speculation depth " + depth + " outside 1..8");
        if (!model.speculationReady())
            throw new IllegalStateException("BailingMoe3 model has no embedded NextN layer");
        int effectiveDepth = SpeculativeLoop.clampDepth(depth, state.batchCapacity());
        Scratch scratch = state.specScratch;
        if (scratch == null || scratch.depth < effectiveDepth) {
            scratch = new Scratch(model, state, effectiveDepth);
            state.specScratch = scratch;
        }
        Scratch active = scratch;
        int vocab = model.configuration().vocabularySize();
        return SpeculativeLoop.run(
                new SpeculativeLoop.Driver() {
                    @Override
                    public int vocabSize() {
                        return vocab;
                    }

                    @Override
                    public int position() {
                        return state.position();
                    }

                    @Override
                    public int contextCapacity() {
                        return state.contextCapacity();
                    }

                    @Override
                    public MemoryView<MemorySegment> vlogits() {
                        return active.verificationLogits;
                    }

                    @Override
                    public MemoryView<?> initialLogits() {
                        return model.logits(state, state.outputCount() - 1);
                    }

                    @Override
                    public void prepareStep(int basePos, int drafts) {
                        if (drafts > 0)
                            active.codec.capture(state, basePos, basePos, active.checkpoint);
                    }

                    @Override
                    public void draft(int[] candidates, int drafts) {
                        model.draft(state, drafts, candidates);
                    }

                    @Override
                    public void verify(int[] candidates, MemoryView<MemorySegment> vlogits) {
                        model.ingest(state, Batch.score(candidates));
                        model.logitsAll(state, vlogits);
                    }

                    @Override
                    public int commit(
                            int basePos,
                            int[] candidates,
                            int[] prefix,
                            int accepted,
                            int keep,
                            int drafts) {
                        if (keep < drafts + 1) {
                            active.codec.restore(state, basePos, basePos, active.checkpoint);
                            state.resumeAt(basePos);
                            System.arraycopy(candidates, 0, prefix, 0, keep);
                            model.ingest(state, Batch.score(prefix));
                            return 1;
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
}

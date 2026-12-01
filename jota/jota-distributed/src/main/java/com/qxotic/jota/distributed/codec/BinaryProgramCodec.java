package com.qxotic.jota.distributed.codec;

import com.qxotic.jota.distributed.plan.ChannelKind;
import com.qxotic.jota.distributed.plan.ChannelPlan;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.DistributedProgramCodec;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.SegmentRange;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.program.ModelFingerprint;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

/**
 * Compact, deterministic binary form of a {@link DistributedProgram}; the hash is the SHA-256 of
 * the encoding with an empty hash field, so it is the same on every JVM.
 */
public final class BinaryProgramCodec implements DistributedProgramCodec {

    private static final int MAGIC = 0x4A445047; // "JDPG"
    private static final int VERSION = 1;

    @Override
    public byte[] encode(DistributedProgram p) {
        Encoder e = new Encoder().i32(MAGIC).i32(VERSION);
        e.str(p.model().name()).str(p.model().digest());
        PlanOptions o = p.options();
        e.i32(o.contextCapacity())
                .i32(o.maxSequences())
                .i32(o.maxTokens())
                .i32(o.objective().ordinal())
                .f64(o.safetyMargin())
                .i32(o.queueDepth());
        e.i32(p.stages().size());
        for (StagePlan s : p.stages()) {
            e.i32(s.rank()).str(s.device()).i32(s.ranges().size());
            for (SegmentRange r : s.ranges()) {
                e.i32(r.from()).i32(r.to());
            }
            e.strings(s.ownedWeights()).i64(s.plannedBytes()).f64(s.plannedSecondsPerToken());
        }
        e.i32(p.channels().size());
        for (ChannelPlan c : p.channels()) {
            e.i32(c.fromRank()).i32(c.toRank()).buffer(c.activation()).i64(c.maxBytes());
            e.i32(c.kind().ordinal());
        }
        e.str(p.hash());
        return e.toByteArray();
    }

    @Override
    public DistributedProgram decode(byte[] bytes) {
        Decoder d = new Decoder(bytes);
        if (d.i32() != MAGIC) {
            throw new IllegalArgumentException("not an encoded distributed program");
        }
        int version = d.i32();
        if (version != VERSION) {
            throw new IllegalArgumentException("unsupported program encoding version " + version);
        }
        ModelFingerprint model = new ModelFingerprint(d.str(), d.str());
        PlanOptions options =
                new PlanOptions(
                        d.i32(), d.i32(), d.i32(), Objective.values()[d.i32()], d.f64(), d.i32());
        int stageCount = d.length();
        List<StagePlan> stages = new ArrayList<>(stageCount);
        for (int i = 0; i < stageCount; i++) {
            int rank = d.i32();
            String device = d.str();
            int rangeCount = d.length();
            List<SegmentRange> ranges = new ArrayList<>(rangeCount);
            for (int r = 0; r < rangeCount; r++) {
                ranges.add(new SegmentRange(d.i32(), d.i32()));
            }
            stages.add(new StagePlan(rank, device, ranges, d.strings(), d.i64(), d.f64()));
        }
        int channelCount = d.length();
        List<ChannelPlan> channels = new ArrayList<>(channelCount);
        for (int i = 0; i < channelCount; i++) {
            channels.add(
                    new ChannelPlan(
                            d.i32(), d.i32(), d.buffer(), d.i64(), ChannelKind.values()[d.i32()]));
        }
        String hash = d.str();
        d.requireEnd();
        return new DistributedProgram(model, options, stages, channels, hash);
    }

    @Override
    public String hash(DistributedProgram program) {
        byte[] bytes = encode(program.withHash(""));
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 unavailable", ex);
        }
    }

    /** {@code program} with its hash set. */
    public DistributedProgram sealed(DistributedProgram program) {
        return program.withHash(hash(program));
    }
}

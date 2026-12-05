package com.qxotic.jota.distributed.plan;

import com.qxotic.jota.distributed.program.ModelFingerprint;
import java.util.List;
import java.util.Objects;

/**
 * The result of planning: which rank runs which segments, and what crosses each link. Holds segment
 * indices, not code: every rank builds the same {@link
 * com.qxotic.jota.distributed.program.ModelProgram} from the model file and checks the fingerprint.
 * Computed once by the driver, encoded with a {@link DistributedProgramCodec}, verified by hash.
 *
 * @param stages one entry per rank, index = rank
 * @param channels one entry per link of the ring, from rank i to rank (i + 1) mod worldSize
 * @param hash hex digest of the encoded program (empty while unhashed)
 */
public record DistributedProgram(
        ModelFingerprint model,
        PlanOptions options,
        List<StagePlan> stages,
        List<ChannelPlan> channels,
        String hash) {

    public DistributedProgram {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(options, "options");
        stages = List.copyOf(stages);
        channels = List.copyOf(channels);
        Objects.requireNonNull(hash, "hash");
        for (int i = 0; i < stages.size(); i++) {
            if (stages.get(i).rank() != i) {
                throw new IllegalArgumentException(
                        "stage " + i + " has rank " + stages.get(i).rank());
            }
        }
        if (channels.size() != stages.size()) {
            throw new IllegalArgumentException(
                    stages.size()
                            + " ranks need "
                            + stages.size()
                            + " ring links, got "
                            + channels.size());
        }
    }

    public int worldSize() {
        return stages.size();
    }

    public StagePlan stage(int rank) {
        return stages.get(rank);
    }

    public DistributedProgram withHash(String newHash) {
        return new DistributedProgram(model, options, stages, channels, newHash);
    }
}

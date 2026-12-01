package com.qxotic.jota.distributed.program;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * The unit of placement: the planner cuts only between segments.
 *
 * @param name unique name ({@code "embed"}, {@code "layer.12"}, {@code "head"})
 * @param kind segments of the same kind share their steps' code ({@code "layer"})
 * @param input boundary activation read by this segment, {@code null} for {@link SegmentRole#INPUT}
 * @param output boundary activation written by this segment, {@code null} for {@link
 *     SegmentRole#OUTPUT}
 */
public record SegmentSpec(
        String name,
        String kind,
        SegmentRole role,
        List<BufferSpec> buffers,
        String input,
        String output,
        List<Step> steps) {

    public SegmentSpec {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(role, "role");
        buffers = List.copyOf(buffers);
        steps = List.copyOf(steps);
        if (role == SegmentRole.LAYER && (input == null || output == null)) {
            throw new IllegalArgumentException(name + ": a layer needs an input and an output");
        }
        if (role == SegmentRole.INPUT && output == null) {
            throw new IllegalArgumentException(name + ": an input segment needs an output");
        }
        if (role == SegmentRole.OUTPUT && input == null) {
            throw new IllegalArgumentException(name + ": an output segment needs an input");
        }
        long distinct = buffers.stream().map(BufferSpec::name).distinct().count();
        if (distinct != buffers.size()) {
            throw new IllegalArgumentException(name + ": duplicate buffer names");
        }
        for (String boundary : new String[] {input, output}) {
            if (boundary != null) {
                BufferSpec b =
                        buffers.stream()
                                .filter(x -> x.name().equals(boundary))
                                .findFirst()
                                .orElseThrow(
                                        () ->
                                                new IllegalArgumentException(
                                                        name
                                                                + ": boundary '"
                                                                + boundary
                                                                + "' is not declared"));
                if (b.kind() != BufferKind.ACTIVATION) {
                    throw new IllegalArgumentException(
                            name + ": boundary '" + boundary + "' must be an ACTIVATION");
                }
            }
        }
    }

    public Optional<BufferSpec> buffer(String bufferName) {
        return buffers.stream().filter(b -> b.name().equals(bufferName)).findFirst();
    }

    /** Names of the weights this segment needs: what its stage loads. */
    public List<String> weightNames() {
        return buffers.stream()
                .filter(b -> b.kind() == BufferKind.WEIGHT)
                .map(BufferSpec::name)
                .toList();
    }
}

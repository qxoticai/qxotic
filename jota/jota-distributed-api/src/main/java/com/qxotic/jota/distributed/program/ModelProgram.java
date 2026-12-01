package com.qxotic.jota.distributed.program;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * A model as an ordered list of segments: {@link SegmentRole#INPUT} segments first, then {@link
 * SegmentRole#LAYER} segments, then {@link SegmentRole#OUTPUT} segments, each consuming the
 * activation the previous one produced. Built independently by every rank from the same model file;
 * no TIR in it.
 */
public record ModelProgram(
        ModelFingerprint model, List<SegmentSpec> segments, List<SegmentResources> resources) {

    public ModelProgram {
        Objects.requireNonNull(model, "model");
        segments = List.copyOf(segments);
        resources = List.copyOf(resources);
        if (segments.size() != resources.size()) {
            throw new IllegalArgumentException(
                    segments.size() + " segments but " + resources.size() + " resource entries");
        }
        int phase = 0;
        for (SegmentSpec s : segments) {
            int p = s.role().ordinal();
            if (p < phase) {
                throw new IllegalArgumentException(
                        "segment " + s.name() + " (" + s.role() + ") comes after a later role");
            }
            phase = p;
        }
        for (int i = 1; i < segments.size(); i++) {
            SegmentSpec previous = segments.get(i - 1);
            SegmentSpec current = segments.get(i);
            if (!Objects.equals(previous.output(), current.input())) {
                throw new IllegalArgumentException(
                        current.name()
                                + " reads '"
                                + current.input()
                                + "' but "
                                + previous.name()
                                + " writes '"
                                + previous.output()
                                + "'");
            }
            BufferSpec out = previous.buffer(previous.output()).orElseThrow();
            BufferSpec in = current.buffer(current.input()).orElseThrow();
            if (!out.equals(in)) {
                throw new IllegalArgumentException(
                        "boundary '"
                                + in.name()
                                + "' differs between "
                                + previous.name()
                                + " ("
                                + out
                                + ") and "
                                + current.name()
                                + " ("
                                + in
                                + ")");
            }
        }
        if (firstLayer(segments) < 0) {
            throw new IllegalArgumentException("a model program needs at least one layer segment");
        }
    }

    /** Index of the first {@link SegmentRole#LAYER} segment, -1 if none. */
    public int firstLayer() {
        return firstLayer(segments);
    }

    private static int firstLayer(List<SegmentSpec> segments) {
        for (int i = 0; i < segments.size(); i++) {
            if (segments.get(i).role() == SegmentRole.LAYER) {
                return i;
            }
        }
        return -1;
    }

    /** Index one past the last {@link SegmentRole#LAYER} segment. */
    public int endLayer() {
        int end = -1;
        for (int i = 0; i < segments.size(); i++) {
            if (segments.get(i).role() == SegmentRole.LAYER) {
                end = i + 1;
            }
        }
        return end;
    }

    /** The activation that enters the first layer: what the driver sends. */
    public BufferSpec ringInput() {
        SegmentSpec first = segments.get(firstLayer());
        return first.buffer(first.input()).orElseThrow();
    }

    /** The activation that leaves the last layer: what the driver receives. */
    public BufferSpec ringOutput() {
        SegmentSpec last = segments.get(endLayer() - 1);
        return last.buffer(last.output()).orElseThrow();
    }

    /** Segments {@code [from, to)}. */
    public List<SegmentSpec> range(int from, int to) {
        return new ArrayList<>(segments.subList(from, to));
    }
}

package com.qxotic.jota.distributed.plan;

/** Segments {@code [from, to)} of a model program. */
public record SegmentRange(int from, int to) {

    public SegmentRange {
        if (from < 0 || to < from) {
            throw new IllegalArgumentException("bad segment range [" + from + ", " + to + ")");
        }
    }

    public boolean isEmpty() {
        return from == to;
    }

    public int size() {
        return to - from;
    }

    @Override
    public String toString() {
        return "[" + from + ", " + to + ")";
    }
}

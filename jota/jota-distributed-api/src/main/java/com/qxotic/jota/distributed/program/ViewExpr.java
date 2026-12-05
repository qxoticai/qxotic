package com.qxotic.jota.distributed.program;

import java.util.Objects;

/**
 * A slice {@code [start, start + length)} of one axis of a buffer, resolved per micro-batch. {@link
 * #WHOLE} keeps the whole buffer.
 */
public record ViewExpr(int axis, Dim start, Dim length) {

    /** The whole buffer. */
    public static final ViewExpr WHOLE = new ViewExpr(-1, Dim.of(0), Dim.of(0));

    public ViewExpr {
        if (axis < -1) {
            throw new IllegalArgumentException("axis must be >= -1, got " + axis);
        }
        Objects.requireNonNull(start, "start");
        Objects.requireNonNull(length, "length");
    }

    public static ViewExpr slice(int axis, Dim start, Dim length) {
        if (axis < 0) {
            throw new IllegalArgumentException("axis must be >= 0, got " + axis);
        }
        return new ViewExpr(axis, start, length);
    }

    public boolean isWhole() {
        return axis < 0;
    }

    @Override
    public String toString() {
        return isWhole() ? "[:]" : "[axis " + axis + ": " + start + " +" + length + "]";
    }
}

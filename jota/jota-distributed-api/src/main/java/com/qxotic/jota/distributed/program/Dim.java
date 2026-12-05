package com.qxotic.jota.distributed.program;

import java.util.Objects;

/**
 * A dimension known only at run time, resolved against the {@linkplain DimBindings bindings} of one
 * micro-batch. Serializable by construction: a small closed set of forms.
 */
public sealed interface Dim {

    long resolve(DimBindings bindings);

    /** A constant. */
    record Fixed(long value) implements Dim {
        public Fixed {
            if (value < 0) {
                throw new IllegalArgumentException("negative dimension " + value);
            }
        }

        @Override
        public long resolve(DimBindings bindings) {
            return value;
        }

        @Override
        public String toString() {
            return Long.toString(value);
        }
    }

    /** Rows of the micro-batch (tokens ingested). */
    record Tokens() implements Dim {
        @Override
        public long resolve(DimBindings bindings) {
            return bindings.tokens();
        }

        @Override
        public String toString() {
            return "tokens";
        }
    }

    /** Rows that must leave the last layer (queried outputs, 0..tokens). */
    record Outputs() implements Dim {
        @Override
        public long resolve(DimBindings bindings) {
            return bindings.outputs();
        }

        @Override
        public String toString() {
            return "outputs";
        }
    }

    /** Position of the first row of the micro-batch in its sequence. */
    record StartPos() implements Dim {
        @Override
        public long resolve(DimBindings bindings) {
            return bindings.startPos();
        }

        @Override
        public String toString() {
            return "startPos";
        }
    }

    /** Context capacity of a sequence (rows of a KV cache). */
    record Context() implements Dim {
        @Override
        public long resolve(DimBindings bindings) {
            return bindings.contextCapacity();
        }

        @Override
        public String toString() {
            return "context";
        }
    }

    /** {@code left + right}. */
    record Sum(Dim left, Dim right) implements Dim {
        public Sum {
            Objects.requireNonNull(left, "left");
            Objects.requireNonNull(right, "right");
        }

        @Override
        public long resolve(DimBindings bindings) {
            return Math.addExact(left.resolve(bindings), right.resolve(bindings));
        }

        @Override
        public String toString() {
            return "(" + left + " + " + right + ")";
        }
    }

    static Dim of(long value) {
        return new Fixed(value);
    }

    static Dim tokens() {
        return new Tokens();
    }

    static Dim outputs() {
        return new Outputs();
    }

    static Dim startPos() {
        return new StartPos();
    }

    static Dim context() {
        return new Context();
    }

    static Dim sum(Dim left, Dim right) {
        return new Sum(left, right);
    }
}

package com.qxotic.jota.distributed.program;

import com.qxotic.jota.Shape;
import java.util.List;
import java.util.stream.Collectors;

/** A flat shape whose dimensions may depend on the micro-batch. */
public record ShapeExpr(List<Dim> dims) {

    public ShapeExpr {
        dims = List.copyOf(dims);
    }

    public static ShapeExpr of(Dim... dims) {
        return new ShapeExpr(List.of(dims));
    }

    public Shape resolve(DimBindings bindings) {
        long[] values = new long[dims.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = dims.get(i).resolve(bindings);
        }
        return Shape.flat(values);
    }

    public int rank() {
        return dims.size();
    }

    @Override
    public String toString() {
        return dims.stream().map(Dim::toString).collect(Collectors.joining(", ", "[", "]"));
    }
}

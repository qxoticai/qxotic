package com.qxotic.jota.distributed.program;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import java.util.Objects;

/**
 * A named buffer of a segment. Activation and workspace shapes may use {@link Dim#tokens()} or
 * {@link Dim#outputs()}; state shapes use {@link Dim#context()}; weight shapes are fixed.
 */
public record BufferSpec(String name, BufferKind kind, DataType dataType, ShapeExpr shape) {

    public BufferSpec {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(dataType, "dataType");
        Objects.requireNonNull(shape, "shape");
        if (name.isBlank()) {
            throw new IllegalArgumentException("blank buffer name");
        }
        if (kind != BufferKind.WEIGHT && dataType.elementsPerBlock() != 1) {
            throw new IllegalArgumentException(
                    name + ": only weights may use a block-quantized type, got " + dataType);
        }
    }

    public static BufferSpec weight(String name, DataType dataType, long... dims) {
        Dim[] fixed = new Dim[dims.length];
        for (int i = 0; i < dims.length; i++) {
            fixed[i] = Dim.of(dims[i]);
        }
        return new BufferSpec(name, BufferKind.WEIGHT, dataType, ShapeExpr.of(fixed));
    }

    public static BufferSpec state(String name, DataType dataType, Dim... dims) {
        return new BufferSpec(name, BufferKind.STATE, dataType, ShapeExpr.of(dims));
    }

    public static BufferSpec activation(String name, DataType dataType, Dim... dims) {
        return new BufferSpec(name, BufferKind.ACTIVATION, dataType, ShapeExpr.of(dims));
    }

    public static BufferSpec workspace(String name, DataType dataType, Dim... dims) {
        return new BufferSpec(name, BufferKind.WORKSPACE, dataType, ShapeExpr.of(dims));
    }

    /** Bytes of this buffer for the given bindings (dense types only). */
    public long byteSize(DimBindings bindings) {
        Shape s = shape.resolve(bindings);
        if (dataType.elementsPerBlock() != 1) {
            throw new IllegalStateException(
                    name + ": byte size of a block type is not defined here");
        }
        return Math.multiplyExact(s.size(), dataType.byteSize());
    }
}

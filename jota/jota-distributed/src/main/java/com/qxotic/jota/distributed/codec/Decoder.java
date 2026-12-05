package com.qxotic.jota.distributed.codec;

import com.qxotic.jota.distributed.program.BufferKind;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.Dim;
import com.qxotic.jota.distributed.program.ShapeExpr;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Reader for {@link Encoder}'s format. */
final class Decoder {

    private static final int MAX_LENGTH = 1 << 26;

    private final DataInputStream in;

    Decoder(byte[] bytes) {
        this.in = new DataInputStream(new ByteArrayInputStream(bytes));
    }

    int i32() {
        try {
            return in.readInt();
        } catch (EOFException e) {
            throw new IllegalArgumentException("truncated message", e);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    long i64() {
        try {
            return in.readLong();
        } catch (EOFException e) {
            throw new IllegalArgumentException("truncated message", e);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    double f64() {
        return Double.longBitsToDouble(i64());
    }

    boolean bool() {
        return i32() != 0;
    }

    String str() {
        try {
            return in.readUTF();
        } catch (EOFException e) {
            throw new IllegalArgumentException("truncated message", e);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    int length() {
        int n = i32();
        if (n < 0 || n > MAX_LENGTH) {
            throw new IllegalArgumentException("bad length " + n);
        }
        return n;
    }

    byte[] blob() {
        byte[] b = new byte[length()];
        try {
            in.readFully(b);
        } catch (EOFException e) {
            throw new IllegalArgumentException("truncated message", e);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return b;
    }

    List<String> strings() {
        int n = length();
        List<String> list = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(str());
        }
        return list;
    }

    Map<String, String> stringMap() {
        int n = length();
        Map<String, String> map = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            map.put(str(), str());
        }
        return map;
    }

    Dim dim() {
        int tag = i32();
        return switch (tag) {
            case 0 -> Dim.of(i64());
            case 1 -> Dim.tokens();
            case 2 -> Dim.outputs();
            case 3 -> Dim.startPos();
            case 4 -> Dim.context();
            case 5 -> Dim.sum(dim(), dim());
            default -> throw new IllegalArgumentException("unknown dim tag " + tag);
        };
    }

    ShapeExpr shape() {
        int n = length();
        List<Dim> dims = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            dims.add(dim());
        }
        return new ShapeExpr(dims);
    }

    BufferSpec buffer() {
        String name = str();
        BufferKind kind = BufferKind.values()[i32()];
        return new BufferSpec(name, kind, DataTypes.byName(str()), shape());
    }

    void requireEnd() {
        try {
            if (in.available() != 0) {
                throw new IllegalArgumentException(in.available() + " trailing bytes");
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}

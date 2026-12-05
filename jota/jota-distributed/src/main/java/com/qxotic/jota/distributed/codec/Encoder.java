package com.qxotic.jota.distributed.codec;

import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.Dim;
import com.qxotic.jota.distributed.program.ShapeExpr;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Big-endian binary writer used by the codecs; deterministic for equal inputs. */
final class Encoder {

    private final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    private final DataOutputStream out = new DataOutputStream(bytes);

    Encoder i32(int v) {
        try {
            out.writeInt(v);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return this;
    }

    Encoder i64(long v) {
        try {
            out.writeLong(v);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return this;
    }

    Encoder f64(double v) {
        return i64(Double.doubleToLongBits(v));
    }

    Encoder bool(boolean v) {
        return i32(v ? 1 : 0);
    }

    Encoder str(String s) {
        try {
            out.writeUTF(s);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return this;
    }

    Encoder blob(byte[] b) {
        i32(b.length);
        try {
            out.write(b);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return this;
    }

    Encoder strings(List<String> list) {
        i32(list.size());
        list.forEach(this::str);
        return this;
    }

    /** Map entries in key order, so equal maps encode identically. */
    Encoder stringMap(Map<String, String> map) {
        Map<String, String> sorted = new TreeMap<>(map);
        i32(sorted.size());
        sorted.forEach(
                (k, v) -> {
                    str(k);
                    str(v);
                });
        return this;
    }

    Encoder dim(Dim d) {
        switch (d) {
            case Dim.Fixed f -> i32(0).i64(f.value());
            case Dim.Tokens t -> i32(1);
            case Dim.Outputs o -> i32(2);
            case Dim.StartPos s -> i32(3);
            case Dim.Context c -> i32(4);
            case Dim.Sum s -> {
                i32(5);
                dim(s.left());
                dim(s.right());
            }
        }
        return this;
    }

    Encoder shape(ShapeExpr s) {
        i32(s.rank());
        s.dims().forEach(this::dim);
        return this;
    }

    Encoder buffer(BufferSpec b) {
        str(b.name());
        i32(b.kind().ordinal());
        str(DataTypes.nameOf(b.dataType()));
        shape(b.shape());
        return this;
    }

    byte[] toByteArray() {
        try {
            out.flush();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return bytes.toByteArray();
    }
}

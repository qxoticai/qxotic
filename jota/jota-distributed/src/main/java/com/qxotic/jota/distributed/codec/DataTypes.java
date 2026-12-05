package com.qxotic.jota.distributed.codec;

import com.qxotic.jota.DataType;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Name ↔ {@link DataType} for the codecs (no reflection, native-image friendly). */
final class DataTypes {

    private static final Map<String, DataType> BY_NAME = new LinkedHashMap<>();

    static {
        for (DataType t :
                List.of(
                        DataType.BOOL,
                        DataType.I8,
                        DataType.I16,
                        DataType.I32,
                        DataType.I64,
                        DataType.FP16,
                        DataType.BF16,
                        DataType.FP32,
                        DataType.FP64,
                        DataType.Q4_0,
                        DataType.Q4_1,
                        DataType.Q5_0,
                        DataType.Q5_1,
                        DataType.Q8_0,
                        DataType.Q4_K,
                        DataType.Q5_K,
                        DataType.Q6_K,
                        DataType.MXFP4,
                        DataType.NVFP4,
                        DataType.Q1_0,
                        DataType.Q2_0,
                        DataType.PQ2_0,
                        DataType.PTQ1_0,
                        DataType.TQ1_0,
                        DataType.TQ2_0)) {
            BY_NAME.put(t.name(), t);
        }
    }

    private DataTypes() {}

    static DataType byName(String name) {
        DataType t = BY_NAME.get(name);
        if (t == null) {
            throw new IllegalArgumentException("unknown data type '" + name + "'");
        }
        return t;
    }

    static String nameOf(DataType t) {
        if (!t.equals(BY_NAME.get(t.name()))) {
            throw new IllegalArgumentException("data type not encodable: " + t);
        }
        return t.name();
    }
}

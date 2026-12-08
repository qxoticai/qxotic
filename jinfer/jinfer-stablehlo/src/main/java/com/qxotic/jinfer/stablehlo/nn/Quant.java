package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.DataType;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.Arrays;
import java.util.Optional;

/**
 * Weight storage formats (plan §4): float tensors, or GGUF blocks passed as their raw bytes and
 * dequantized in the program ({@code RAW} mode).
 *
 * <p>A block-quantized tensor of logical dims {@code [L..., K]} is stored as {@code tensor<L... x
 * K/epb x blockBytes x i8>}: the GGUF bytes unchanged, signless {@code i8} because runtimes have no
 * common unsigned byte type (IREE's ABI has none); the decoders mask to {@code 0..255}. {@link
 * #dequant} emits the GGUF formulas with integer {@code and / or / shift} and f32 {@code multiply /
 * subtract} in the order of jinfer's scalar decoders (jam {@code Decode}), so the interpreter
 * reproduces {@code Convert.copyToF32} bit for bit.
 */
public final class Quant {

    private Quant() {}

    /** A storage format: elements and bytes per block (1 and the element size for floats). */
    public enum Format {
        F32(1, 4),
        F16(1, 2),
        BF16(1, 2),
        Q8_0(32, 34),
        Q4_K(256, 144),
        Q5_K(256, 176),
        Q6_K(256, 210);

        private final int elementsPerBlock;
        private final int blockBytes;

        Format(int elementsPerBlock, int blockBytes) {
            this.elementsPerBlock = elementsPerBlock;
            this.blockBytes = blockBytes;
        }

        public int elementsPerBlock() {
            return elementsPerBlock;
        }

        public int blockBytes() {
            return blockBytes;
        }

        public boolean isBlock() {
            return elementsPerBlock > 1;
        }

        /** The format matching a jinfer / GGUF data type, if this class decodes it. */
        public static Optional<Format> of(DataType t) {
            Format f =
                    t == DataType.FP32
                            ? F32
                            : t == DataType.FP16
                                    ? F16
                                    : t == DataType.BF16
                                            ? BF16
                                            : t == DataType.Q8_0
                                                    ? Q8_0
                                                    : t == DataType.Q4_K
                                                            ? Q4_K
                                                            : t == DataType.Q5_K
                                                                    ? Q5_K
                                                                    : t == DataType.Q6_K
                                                                            ? Q6_K
                                                                            : null;
            return Optional.ofNullable(f);
        }

        /** The float format of an element type (f32 / f16 / bf16). */
        public static Format of(ElementType t) {
            if (t.equals(FloatType.F32)) {
                return F32;
            }
            if (t.equals(FloatType.F16)) {
                return F16;
            }
            if (t.equals(FloatType.BF16)) {
                return BF16;
            }
            throw new IllegalArgumentException("no weight format for " + t.mlir());
        }
    }

    /** The argument type holding a tensor of logical {@code dims} in format {@code f}. */
    public static TensorType storage(Format f, long... dims) {
        return switch (f) {
            case F32 -> TensorType.of(FloatType.F32, dims);
            case F16 -> TensorType.of(FloatType.F16, dims);
            case BF16 -> TensorType.of(FloatType.BF16, dims);
            default -> {
                long k = dims[dims.length - 1];
                if (dims.length == 0 || k % f.elementsPerBlock() != 0) {
                    throw new IllegalArgumentException(
                            f
                                    + " needs a last dim multiple of "
                                    + f.elementsPerBlock()
                                    + ": "
                                    + Arrays.toString(dims));
                }
                long[] s = Arrays.copyOf(dims, dims.length + 1);
                s[dims.length - 1] = k / f.elementsPerBlock();
                s[dims.length] = f.blockBytes();
                yield TensorType.of(IntegerType.I8, s);
            }
        };
    }

    /** The logical dims of a value stored in format {@code f}. */
    public static long[] logicalDims(Format f, Value stored) {
        long[] d = HloBuilder.dims(stored);
        if (!f.isBlock()) {
            return d;
        }
        long[] out = Arrays.copyOf(d, d.length - 1);
        out[out.length - 1] = d[d.length - 2] * f.elementsPerBlock();
        return out;
    }

    /** {@code stored} (see {@link #storage}) as f32 of its logical dims. */
    public static Value dequant(HloBuilder b, Format f, Value stored) {
        if (!f.isBlock()) {
            return b.convert(stored, FloatType.F32);
        }
        return b.reshape(dequantBlocks(b, f, stored), logicalDims(f, stored));
    }

    /**
     * The shape of one decoded block, row-major in element order: {@code Q8_0 [32]}, {@code Q4_K /
     * Q5_K [4 groups, 2 halves, 32]}, {@code Q6_K [2 halves, 2, 2, 2, 16]} (element {@code 128h +
     * 64a + 32b + 16c + e}); the scale of an element is constant along the last axis.
     */
    public static long[] blockShape(Format f) {
        return switch (f) {
            case Q8_0 -> new long[] {32};
            case Q4_K, Q5_K -> new long[] {4, 2, 32};
            case Q6_K -> new long[] {2, 2, 2, 2, 16};
            default -> new long[] {1};
        };
    }

    /**
     * {@code stored} ({@code [L..., nb, blockBytes]}) decoded as {@code [L..., nb, blockShape...]}
     * f32: reshaping it gives {@link #dequant}; contracting it directly (see {@code Linear}) keeps
     * reshapes out of the element-wise decode, which backends fuse into one loop.
     */
    public static Value dequantBlocks(HloBuilder b, Format f, Value stored) {
        long[] lead = Arrays.copyOf(HloBuilder.dims(stored), HloBuilder.dims(stored).length - 1);
        return switch (f) {
            case Q8_0 -> q8_0(b, stored, lead);
            case Q4_K -> q4_k(b, stored, lead);
            case Q5_K -> q5_k(b, stored, lead);
            case Q6_K -> q6_k(b, stored, lead);
            default -> throw new IllegalArgumentException(f + " is not a block format");
        };
    }

    // ------------------------------------------------------------ decoders
    // Per-block values (f16 scales, unpacked 6-bit scales) go through an optimization_barrier:
    // computed once per block, not re-derived for every element of a fused decode loop.

    /** {@code [L..., nb, 34]}: f16 d, int8 qs[32]; v = q·d. */
    private static Value q8_0(HloBuilder b, Value raw, long[] lead) {
        Value d = b.optimizationBarrier(f16(b, raw, 0, lead)).get(0);
        Value q = b.convert(bytes(b, raw, 2, 34), FloatType.F32);
        return b.mul(q, expand(b, d, dims(lead, 32)));
    }

    /**
     * {@code [L..., nb, 144]}: f16 d, f16 dmin, 6-bit scales/mins[12], nibbles qs[128]. Element
     * {@code (g, half, e)} is the low ({@code half = 0}) or high nibble of byte {@code 32g + e}, in
     * sub-block {@code 2g + half}; v = d·sc·q − dmin·mn.
     */
    private static Value q4_k(HloBuilder b, Value raw, long[] lead) {
        Value[] dm = scalesAndMins(b, raw, lead);
        return kQuant(b, nibblePairs(b, bytes(b, raw, 16, 144), lead), dm, lead);
    }

    /**
     * {@code [L..., nb, 176]}: Q4_K plus qh[32] at 16, nibbles at 48; the fifth bit of element
     * {@code (g, half, e)} is bit {@code 2g + half} of {@code qh[e]}.
     */
    private static Value q5_k(HloBuilder b, Value raw, long[] lead) {
        Value[] dm = scalesAndMins(b, raw, lead);
        Value q = nibblePairs(b, bytes(b, raw, 48, 176), lead);
        long[] es = dims(lead, 4, 2, 32);
        Value qh = expand(b, b.reshape(u8(b, bytes(b, raw, 16, 48)), dims(lead, 1, 1, 32)), es);
        Value j =
                b.add(
                        b.mul(b.iota(IntegerType.I32, lead.length, es), i32(b, es, 2)),
                        b.iota(IntegerType.I32, lead.length + 1, es));
        Value hi = b.and(b.shiftRightLogical(qh, j), i32(b, es, 1));
        return kQuant(b, b.or(q, b.shiftLeft(hi, i32(b, es, 4))), dm, lead);
    }

    /**
     * {@code [L..., nb, 210]}: ql[128], qh[64], int8 scales[16], f16 d. Element {@code (h, a, c,
     * half, e)} = {@code 128h + 32k + 16·half + e} with {@code k = 2a + c} takes the low ({@code a
     * = 0}) or high nibble of {@code ql[64h + 32c + 16·half + e]} and bits {@code 2k, 2k+1} of
     * {@code qh[32h + 16·half + e]}; its scale is {@code sc[8h + 2k + half]}; v = d·sc·(q − 32).
     */
    private static Value q6_k(HloBuilder b, Value raw, long[] lead) {
        long[] es = dims(lead, 2, 2, 2, 2, 16);
        int h = lead.length;
        Value ql =
                expand(b, b.reshape(u8(b, bytes(b, raw, 0, 128)), dims(lead, 2, 1, 2, 2, 16)), es);
        Value nib = nibble(b, ql, h + 1);
        Value qh =
                expand(
                        b,
                        b.reshape(u8(b, bytes(b, raw, 128, 192)), dims(lead, 2, 1, 1, 2, 16)),
                        es);
        Value shift =
                b.add(
                        b.mul(b.iota(IntegerType.I32, h + 1, es), i32(b, es, 4)),
                        b.mul(b.iota(IntegerType.I32, h + 2, es), i32(b, es, 2)));
        Value hi = b.and(b.shiftRightLogical(qh, shift), i32(b, es, 3));
        Value q = b.sub(b.or(nib, b.shiftLeft(hi, i32(b, es, 4))), i32(b, es, 32));
        Value d = f16(b, raw, 208, lead);
        Value sc = b.convert(bytes(b, raw, 192, 208), FloatType.F32);
        Value s = b.mul(expand(b, d, dims(lead, 16)), sc);
        s = b.optimizationBarrier(b.reshape(s, dims(lead, 2, 2, 2, 2))).get(0);
        return b.mul(b.convert(q, FloatType.F32), expand(b, s, es));
    }

    /** The k-quant {@code (d·sc, dmin·mn)} per sub-block, {@code [L..., nb, 4, 2]} each. */
    private static Value[] scalesAndMins(HloBuilder b, Value raw, long[] lead) {
        Value s = u8(b, bytes(b, raw, 4, 16));
        int axis = lead.length;
        Value a = b.sliceAxis(s, axis, 0, 4);
        Value m = b.sliceAxis(s, axis, 4, 8);
        Value c = b.sliceAxis(s, axis, 8, 12);
        long[] four = dims(lead, 4);
        Value hiA = b.shiftLeft(b.shiftRightLogical(a, i32(b, four, 6)), i32(b, four, 4));
        Value hiM = b.shiftLeft(b.shiftRightLogical(m, i32(b, four, 6)), i32(b, four, 4));
        Value sc =
                b.concatenate(
                        axis, b.and(a, i32(b, four, 63)), b.or(b.and(c, i32(b, four, 15)), hiA));
        Value mn =
                b.concatenate(
                        axis,
                        b.and(m, i32(b, four, 63)),
                        b.or(b.shiftRightLogical(c, i32(b, four, 4)), hiM));
        long[] eight = dims(lead, 8);
        Value d = expand(b, f16(b, raw, 0, lead), eight);
        Value dmin = expand(b, f16(b, raw, 2, lead), eight);
        long[] pairs = dims(lead, 4, 2);
        return b.optimizationBarrier(
                        b.reshape(b.mul(d, b.convert(sc, FloatType.F32)), pairs),
                        b.reshape(b.mul(dmin, b.convert(mn, FloatType.F32)), pairs))
                .toArray(Value[]::new);
    }

    /** Nibble bytes {@code [L..., nb, 128]} → {@code [L..., nb, 4, 2, 32]} (i32). */
    private static Value nibblePairs(HloBuilder b, Value qs, long[] lead) {
        long[] es = dims(lead, 4, 2, 32);
        Value q = expand(b, b.reshape(u8(b, qs), dims(lead, 4, 1, 32)), es);
        return nibble(b, q, lead.length + 1);
    }

    /** The low (index 0 along {@code axis}) or high (index 1) nibble of each byte of {@code q}. */
    private static Value nibble(HloBuilder b, Value q, int axis) {
        long[] shape = HloBuilder.dims(q);
        Value shift = b.mul(b.iota(IntegerType.I32, axis, shape), i32(b, shape, 4));
        return b.and(b.shiftRightLogical(q, shift), i32(b, shape, 15));
    }

    /** {@code q·dl − ml}, {@code q} {@code [L..., nb, 4, 2, 32]} (i32): multiply, then subtract. */
    private static Value kQuant(HloBuilder b, Value q, Value[] dm, long[] lead) {
        long[] es = dims(lead, 4, 2, 32);
        return b.sub(
                b.mul(b.convert(q, FloatType.F32), expand(b, dm[0], es)), expand(b, dm[1], es));
    }

    // ------------------------------------------------------------ helpers

    /** Bytes {@code [from, to)} of every block, {@code [L..., nb, to-from]} i8. */
    private static Value bytes(HloBuilder b, Value raw, long from, long to) {
        return b.sliceAxis(raw, HloBuilder.type(raw).rank() - 1, from, to);
    }

    /** i8 → i32 in {@code 0..255}. */
    private static Value u8(HloBuilder b, Value v) {
        Value w = b.convert(v, IntegerType.I32);
        return b.and(w, b.splatLike(w, 255));
    }

    /** The little-endian f16 at byte {@code at} of every block, as f32 {@code [L..., nb]}. */
    private static Value f16(HloBuilder b, Value raw, long at, long[] lead) {
        Value lo = u8(b, bytes(b, raw, at, at + 1));
        Value hi = u8(b, bytes(b, raw, at + 1, at + 2));
        Value bits = b.or(lo, b.shiftLeft(hi, b.splatLike(hi, 8)));
        Value h = b.bitcastConvert(b.convert(bits, IntegerType.unsigned(16)), FloatType.F16);
        return b.reshape(b.convert(h, FloatType.F32), lead);
    }

    /**
     * {@code v} ({@code [L..., nb]} or {@code [L..., nb, n]}) broadcast to {@code shape} on its
     * leading axes.
     */
    private static Value expand(HloBuilder b, Value v, long[] shape) {
        int rank = HloBuilder.type(v).rank();
        long[] map = new long[rank];
        for (int i = 0; i < rank; i++) {
            map[i] = i;
        }
        return b.broadcastInDim(v, map, shape);
    }

    private static Value i32(HloBuilder b, long[] shape, int value) {
        return b.constant(TensorType.of(IntegerType.I32, shape), value);
    }

    private static long[] dims(long[] lead, long... tail) {
        long[] d = Arrays.copyOf(lead, lead.length + tail.length);
        System.arraycopy(tail, 0, d, lead.length, tail.length);
        return d;
    }
}

package com.qxotic.jam.vector;

import static com.qxotic.jam.vector.VectorSupport.F_SPECIES;
import static com.qxotic.jam.vector.VectorSupport.readFloat16;

import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;

/**
 * Q8_0 band gemm ({@code C = W @ Aᵀ}): weights are Q8_0 blocks ({@code fp16 d; 32 int8 q})
 * dequantized per band into F32 scratch via {@link BandGemm}.
 */
final class Q8Kernel {

    private Q8Kernel() {}

    private static final int BLOCK = 32,
            TYPE = 34; // Q8_0: 32 elems, 34 bytes/block (fp16 scale + 32 int8)

    /**
     * Dequantize {@code count} Q8_0 elements of one weight row (from element offset {@code
     * rowElemOffset}, block-aligned) into F32 at {@code dstBase} of the routed {@code dst}: per
     * 34-byte block, two 16-byte int8 chunks scaled by the block's fp16 {@code d}.
     */
    static void dequantizeRow(
            MemorySegment ws,
            long wb,
            long rowElemOffset,
            int count,
            MemorySegment dst,
            long dstBase) {
        long blkOff = wb + rowElemOffset / BLOCK * TYPE;
        long d = dstBase;
        for (int j = 0; j < count; j += BLOCK, blkOff += TYPE, d += (long) BLOCK * 4) {
            var vd = FloatVector.broadcast(F_SPECIES, readFloat16(ws, blkOff));
            var lo =
                    ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_128, ws, blkOff + 2, ByteOrder.LITTLE_ENDIAN);
            var hi =
                    ByteVector.fromMemorySegment(
                            ByteVector.SPECIES_128, ws, blkOff + 18, ByteOrder.LITTLE_ENDIAN);
            VectorSupport.storeScaled(lo, vd, dst, d);
            VectorSupport.storeScaled(hi, vd, dst, d + 64);
        }
    }

    public static void gemm(
            MemorySegment w,
            MemorySegment a,
            long aBase,
            MemorySegment o,
            long oBase,
            int thatStride,
            int outStride,
            int sequenceLength,
            int dim0,
            int dim1,
            long thisOffset,
            Scratch scratch) {
        BandGemm.gemm(
                w,
                a,
                aBase,
                o,
                oBase,
                thatStride,
                outStride,
                sequenceLength,
                dim0,
                dim1,
                thisOffset,
                scratch,
                Q8Kernel::dequantizeRow);
    }
}

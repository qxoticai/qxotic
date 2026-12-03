package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.RuntimeFlags;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

/**
 * Exhaustive unit and contract tests for {@link FlashAttention}'s microkernels, array pack/decode
 * helpers, tiling tiers, decode dispatch paths, and numerical edge cases.
 */
class FlashAttentionKernelsContractTest {

    private static final float SENTINEL = 777.25f;

    private final MemoryArena<MemorySegment> memory = MemoryAllocators.ofArena(Arena.ofAuto());

    // ---- Group A: Direct microkernel & helper tests -------------------------------------------

    @Test
    void transposeKToPanelAndQkPanelAllTilesMatchOracle() {
        assumeTrue(Segments.USE_VECTOR_API);
        int len = Segments.F_SPECIES.length();
        int[] headSizes = {19, 64, 80, 128, 256};
        int[] nRowsList = {1, 2, 3, 4, 5, 7, 8, 9, 13};
        int[] nKeysList = {1, 3, len - 1, len, len + 1, 2 * len, 3 * len - 3};

        for (int headSize : headSizes) {
            for (int nRows : nRowsList) {
                for (int nKeys : nKeysList) {
                    if (nKeys <= 0) continue;
                    int qRow0 = 2;
                    int sRow0 = 5;
                    int nStrips = (nKeys + len - 1) / len;
                    int sStride = nStrips * len + 3;

                    float[] qBuf =
                            randomFloats(
                                    (qRow0 + nRows + 2) * headSize, 1000L + headSize * 31L + nRows);
                    float[] kSrc = randomFloats(nKeys * headSize, 2000L + headSize * 17L + nKeys);
                    float[] kPanel = new float[nStrips * headSize * len];
                    Arrays.fill(kPanel, SENTINEL);
                    FlashAttention.transposeKToPanel(kSrc, nKeys, headSize, kPanel);

                    float[] S = new float[sRow0 + (nRows + 2) * sStride + 11];
                    Arrays.fill(S, SENTINEL);
                    FlashAttention.qkPanel(
                            qBuf, qRow0, nRows, headSize, kPanel, nStrips, S, sRow0, sStride);

                    String tag = "qkPanel h=" + headSize + " r=" + nRows + " k=" + nKeys;
                    for (int i = 0; i < sRow0; i++) {
                        assertEquals(SENTINEL, S[i], tag + " lead sentinel " + i);
                    }
                    for (int r = 0; r < nRows; r++) {
                        int rowBase = sRow0 + r * sStride;
                        int qBase = (qRow0 + r) * headSize;
                        for (int k = 0; k < nKeys; k++) {
                            double exp = 0.0;
                            int kBase = k * headSize;
                            for (int d = 0; d < headSize; d++) {
                                exp += (double) qBuf[qBase + d] * kSrc[kBase + d];
                            }
                            double tol = Math.max(1e-5, Math.abs(exp) * 1e-4);
                            assertEquals(exp, S[rowBase + k], tol, tag + " r=" + r + " k=" + k);
                        }
                        // Unwritten trailing columns beyond written strips must remain untouched.
                        for (int k = nStrips * len; k < sStride; k++) {
                            assertEquals(
                                    SENTINEL,
                                    S[rowBase + k],
                                    tag + " pad sentinel r=" + r + " k=" + k);
                        }
                    }
                    int after = sRow0 + nRows * sStride;
                    for (int i = after; i < S.length; i++) {
                        assertEquals(SENTINEL, S[i], tag + " tail sentinel " + i);
                    }
                }
            }
        }
    }

    @Test
    void pvArrayAllTilesAndRemaindersMatchOracle() {
        assumeTrue(Segments.USE_VECTOR_API);
        int[] headSizes = {19, 37, 64, 80, 128, 256};
        int[] nRowsList = {1, 2, 3, 4, 5, 6, 7, 9};
        int[] nKeysList = {1, 7, 33};

        for (int headSize : headSizes) {
            for (int nRows : nRowsList) {
                for (int nKeys : nKeysList) {
                    int oRow0 = 2;
                    int pRow0 = 3;
                    int pStride = nKeys + 5;
                    int totalORows = oRow0 + nRows + 2;
                    float[] initialO =
                            randomFloats(totalORows * headSize, 3000L + headSize + nRows);
                    float[] oBuf = initialO.clone();
                    float[] vBuf = randomFloats(nKeys * headSize, 4000L + headSize + nKeys);
                    float[] P = new float[pRow0 + nRows * pStride + 7];
                    Arrays.fill(P, SENTINEL);
                    for (int r = 0; r < nRows; r++) {
                        float[] weights = nonNegWeights(nKeys, 5000L + r * 31L + nKeys);
                        System.arraycopy(weights, 0, P, pRow0 + r * pStride, nKeys);
                    }

                    FlashAttention.pvArray(
                            oBuf, oRow0, nRows, headSize, vBuf, nKeys, P, pRow0, pStride);

                    String tag = "pvArray h=" + headSize + " r=" + nRows + " k=" + nKeys;
                    for (int d = 0; d < oRow0 * headSize; d++) {
                        assertEquals(initialO[d], oBuf[d], tag + " guard before " + d);
                    }
                    for (int r = 0; r < nRows; r++) {
                        int oBase = (oRow0 + r) * headSize;
                        int pBase = pRow0 + r * pStride;
                        for (int d = 0; d < headSize; d++) {
                            double exp = initialO[oBase + d];
                            for (int k = 0; k < nKeys; k++) {
                                exp += (double) P[pBase + k] * vBuf[k * headSize + d];
                            }
                            double tol = Math.max(1e-5, Math.abs(exp) * 1e-4);
                            assertEquals(exp, oBuf[oBase + d], tol, tag + " r=" + r + " d=" + d);
                        }
                    }
                    for (int d = (oRow0 + nRows) * headSize; d < oBuf.length; d++) {
                        assertEquals(initialO[d], oBuf[d], tag + " guard after " + d);
                    }
                }
            }
        }
    }

    @Test
    void pvArrayBlock64AllTilesAndOffsetsMatchOracle() {
        assumeTrue(Segments.USE_VECTOR_API && Segments.F_SPECIES.length() == 16);
        int[] headSizes = {128, 256};
        int[] nRowsList = {1, 2, 3, 4, 5, 6, 7, 9};
        int[] nKeysList = {1, 13, 64};

        for (int headSize : headSizes) {
            int nBlocks = headSize >> 6;
            for (int nRows : nRowsList) {
                for (int nKeys : nKeysList) {
                    int oRow0 = 1;
                    int pRow0 = 2;
                    int pStride = nKeys + 4;
                    int leadOffset = 17;
                    int blockElems = nKeys * 64;

                    float[] initialO =
                            randomFloats((oRow0 + nRows + 2) * headSize, 6100L + headSize + nRows);
                    float[] oBuf = initialO.clone();
                    float[] vLinear = randomFloats(nKeys * headSize, 6200L + headSize + nKeys);
                    float[] vBlocked = new float[leadOffset + nBlocks * blockElems + 9];
                    Arrays.fill(vBlocked, SENTINEL);
                    for (int db = 0, dOff = 0; db < nBlocks; db++, dOff += 64) {
                        for (int k = 0; k < nKeys; k++) {
                            System.arraycopy(
                                    vLinear,
                                    k * headSize + dOff,
                                    vBlocked,
                                    leadOffset + db * blockElems + k * 64,
                                    64);
                        }
                    }
                    float[] P = new float[pRow0 + nRows * pStride + 5];
                    Arrays.fill(P, SENTINEL);
                    for (int r = 0; r < nRows; r++) {
                        float[] weights = nonNegWeights(nKeys, 6300L + r * 17L + nKeys);
                        System.arraycopy(weights, 0, P, pRow0 + r * pStride, nKeys);
                    }

                    for (int db = 0, dOff = 0; db < nBlocks; db++, dOff += 64) {
                        FlashAttention.pvArrayBlock64(
                                oBuf,
                                oRow0,
                                nRows,
                                headSize,
                                dOff,
                                vBlocked,
                                leadOffset + db * blockElems,
                                nKeys,
                                P,
                                pRow0,
                                pStride);
                    }

                    String tag = "pvBlock64 h=" + headSize + " r=" + nRows + " k=" + nKeys;
                    for (int d = 0; d < oRow0 * headSize; d++) {
                        assertEquals(initialO[d], oBuf[d], tag + " guard before " + d);
                    }
                    for (int r = 0; r < nRows; r++) {
                        int oBase = (oRow0 + r) * headSize;
                        int pBase = pRow0 + r * pStride;
                        for (int d = 0; d < headSize; d++) {
                            double exp = initialO[oBase + d];
                            for (int k = 0; k < nKeys; k++) {
                                exp += (double) P[pBase + k] * vLinear[k * headSize + d];
                            }
                            double tol = Math.max(1e-5, Math.abs(exp) * 1e-4);
                            assertEquals(exp, oBuf[oBase + d], tol, tag + " r=" + r + " d=" + d);
                        }
                    }
                    for (int d = (oRow0 + nRows) * headSize; d < oBuf.length; d++) {
                        assertEquals(initialO[d], oBuf[d], tag + " guard after " + d);
                    }
                }
            }
        }
    }

    @Test
    void qkDecodeAllHeadSizesAndGroupSizesMatchOracle() {
        assumeTrue(Segments.USE_VECTOR_API);
        int[] headSizes = {19, 48, 64, 80, 128, 256};
        int[] groups = {1, 2, 3, 4, 5, 6, 7, 8};
        int[] nKeysList = {1, 2, 3, 4, 5, 17, 63, 64, 65};

        for (int headSize : headSizes) {
            for (int gSize : groups) {
                for (int nKeys : nKeysList) {
                    int sStride = nKeys + 7;
                    float[] qBuf = randomFloats(gSize * headSize, 7100L + headSize + gSize);
                    float[] kBuf = randomFloats(nKeys * headSize, 7200L + headSize + nKeys);
                    float[] S = new float[gSize * sStride + 13];
                    Arrays.fill(S, SENTINEL);

                    FlashAttention.qkDecode(qBuf, gSize, headSize, kBuf, nKeys, S, sStride);

                    String tag = "qkDecode h=" + headSize + " g=" + gSize + " k=" + nKeys;
                    for (int g = 0; g < gSize; g++) {
                        int rowBase = g * sStride;
                        int qBase = g * headSize;
                        for (int k = 0; k < nKeys; k++) {
                            double exp = 0.0;
                            int kBase = k * headSize;
                            for (int d = 0; d < headSize; d++) {
                                exp += (double) qBuf[qBase + d] * kBuf[kBase + d];
                            }
                            double tol = Math.max(1e-5, Math.abs(exp) * 1e-4);
                            assertEquals(exp, S[rowBase + k], tol, tag + " g=" + g + " k=" + k);
                        }
                        for (int k = nKeys; k < sStride; k++) {
                            assertEquals(
                                    SENTINEL,
                                    S[rowBase + k],
                                    tag + " pad sentinel g=" + g + " k=" + k);
                        }
                    }
                    for (int i = gSize * sStride; i < S.length; i++) {
                        assertEquals(SENTINEL, S[i], tag + " tail sentinel " + i);
                    }
                }
            }
        }
    }

    @Test
    void rowMaxAndExpRowInPlaceMatchOracle() {
        int[] lengths = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65};
        int maxBase = 3;
        int expBase = 5;

        for (int n : lengths) {
            // Pattern 0: random mixed; Pattern 1: all negative; Pattern 2/3/4: peak at 0, n/2, n-1
            for (int pattern = 0; pattern < 5; pattern++) {
                float[] s = new float[maxBase + n + 4];
                Arrays.fill(s, 1e9f); // higher than any valid score to ensure guards aren't read
                float[] baseVals = randomFloats(n, 8100L + n * 13L + pattern);
                for (int j = 0; j < n; j++) {
                    float v = baseVals[j] * 6f;
                    if (pattern == 1) v = -Math.abs(v) - 1.5f;
                    s[maxBase + j] = v;
                }
                if (pattern == 2) s[maxBase] += 25f;
                if (pattern == 3) s[maxBase + n / 2] += 25f;
                if (pattern == 4) s[maxBase + n - 1] += 25f;

                float expectedMax = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < n; j++) {
                    expectedMax = Math.max(expectedMax, s[maxBase + j]);
                }
                assertEquals(
                        expectedMax,
                        FlashAttention.rowMax(s, maxBase, n),
                        0f,
                        "rowMax n=" + n + " p=" + pattern);
            }

            // expRowInPlace: mix near-max, S[j]==max, and deep underflow (-120f -> 0f)
            float[] rawScores = randomFloats(n, 8200L + n);
            float max = 3.5f;
            float[] sExp = new float[expBase + n + 6];
            Arrays.fill(sExp, SENTINEL);
            for (int j = 0; j < n; j++) {
                sExp[expBase + j] = max - Math.abs(rawScores[j]) * 4f;
            }
            sExp[expBase] = max;
            if (n > 2) {
                sExp[expBase + n - 1] = max - 120f;
            }

            double[] oracleExp = new double[n];
            double oracleSum = 0.0;
            for (int j = 0; j < n; j++) {
                float diff = sExp[expBase + j] - max;
                double e = diff < -103f ? 0.0 : Math.exp(diff);
                oracleExp[j] = e;
                oracleSum += e;
            }

            double actualSum = FlashAttention.expRowInPlace(sExp, expBase, n, max);

            for (int i = 0; i < expBase; i++) {
                assertEquals(SENTINEL, sExp[i], "exp lead guard n=" + n + " i=" + i);
            }
            assertEquals(1.0f, sExp[expBase], 1e-6f, "exp(0) at j=0 for n=" + n);
            if (n > 2) {
                assertEquals(0.0f, sExp[expBase + n - 1], 0f, "underflow flush for n=" + n);
            }
            for (int j = 0; j < n; j++) {
                assertTrue(Float.isFinite(sExp[expBase + j]), "finite n=" + n + " j=" + j);
                assertEquals(oracleExp[j], sExp[expBase + j], 1e-5, "exp n=" + n + " j=" + j);
            }
            double sumTol = Math.max(1e-5, Math.abs(oracleSum) * 1e-4);
            assertEquals(oracleSum, actualSum, sumTol, "expSum n=" + n);
            for (int i = expBase + n; i < sExp.length; i++) {
                assertEquals(SENTINEL, sExp[i], "exp tail guard n=" + n + " i=" + i);
            }
        }
    }

    @Test
    void f16DecodersAndArrayPackNormalizeHelpersMatchExactSemantics() {
        float tiny = Float.float16ToFloat(Float.floatToFloat16(3e-5f));
        float[] specials = {0.0f, -0.0f, tiny, -tiny, 65504f, -0.125f, 1.5f};

        // Part A: decodeF16LinearToArray & decodeF16ToArray (runs in scalar and all vector modes)
        for (int headSize : new int[] {19, 64, 80}) {
            int nKeys = 7;
            int rowStride = headSize + 13;
            int baseElemOff = 5;
            int totalElems = baseElemOff + nKeys * rowStride + 9;
            MemoryView<MemorySegment> f16View = Views.allocateF16(memory, totalElems);
            MemoryView<MemorySegment> f32Ref = Views.allocateF32(memory, totalElems);
            MemoryView<MemorySegment> rnd = randomF32(totalElems, 9100L + headSize);
            for (int i = 0; i < totalElems; i++) {
                roundToF16(rnd, i, f16View, f32Ref, i);
            }
            for (int j = 0; j < nKeys; j++) {
                long rOff = baseElemOff + (long) j * rowStride;
                for (int k = 0; k < Math.min(specials.length, headSize); k++) {
                    short bits = Float.floatToFloat16(specials[(j + k) % specials.length]);
                    setF16AndWidened(f16View, f32Ref, (int) (rOff + k), bits);
                }
            }

            int dstRow0 = 2;
            float[] linearOut = new float[(dstRow0 + nKeys + 2) * headSize];
            Arrays.fill(linearOut, SENTINEL);
            float[] indexedOut = linearOut.clone();
            long[] kvOff = new long[nKeys + 4];
            for (int j = 0; j < nKeys; j++) {
                kvOff[1 + j] = baseElemOff + (long) ((nKeys - 1 - j)) * rowStride;
            }

            Raw srcRaw = Raw.of(f16View, DataType.FP16, "f16");
            try {
                FlashAttention.decodeF16LinearToArray(
                        srcRaw, baseElemOff, rowStride, nKeys, headSize, linearOut, dstRow0);
                FlashAttention.decodeF16ToArray(
                        srcRaw, kvOff, 1, nKeys, headSize, indexedOut, dstRow0);
            } finally {
                Reference.reachabilityFence(f16View);
            }

            for (int i = 0; i < dstRow0 * headSize; i++) {
                assertEquals(SENTINEL, linearOut[i], "linear lead guard");
                assertEquals(SENTINEL, indexedOut[i], "indexed lead guard");
            }
            for (int j = 0; j < nKeys; j++) {
                for (int d = 0; d < headSize; d++) {
                    float expLin =
                            Views.getFloat(f32Ref, baseElemOff + (long) j * rowStride + d, "ref");
                    float expIdx = Views.getFloat(f32Ref, kvOff[1 + j] + d, "ref");
                    int outIdx = (dstRow0 + j) * headSize + d;
                    assertEquals(expLin, linearOut[outIdx], 0f, "decodeF16Linear h=" + headSize);
                    assertEquals(expIdx, indexedOut[outIdx], 0f, "decodeF16Indexed h=" + headSize);
                }
            }
            for (int i = (dstRow0 + nKeys) * headSize; i < linearOut.length; i++) {
                assertEquals(SENTINEL, linearOut[i], "linear tail guard");
                assertEquals(SENTINEL, indexedOut[i], "indexed tail guard");
            }
        }

        // Part B: decodeF16LinearToVBlocks & decodeF16ToVBlocks (16-lane AVX-512 path)
        if (Segments.USE_VECTOR_API && Segments.F_SPECIES.length() == 16) {
            for (int headSize : new int[] {128, 256}) {
                int totalRows = 11;
                int split1 = 5;
                int split2 = totalRows - split1;
                int rowStride = headSize + 19;
                int baseElemOff = 7;
                int totalElems = baseElemOff + totalRows * rowStride + 5;
                MemoryView<MemorySegment> f16View = Views.allocateF16(memory, totalElems);
                MemoryView<MemorySegment> f32Ref = Views.allocateF32(memory, totalElems);
                MemoryView<MemorySegment> rnd = randomF32(totalElems, 9200L + headSize);
                for (int i = 0; i < totalElems; i++) {
                    roundToF16(rnd, i, f16View, f32Ref, i);
                }
                for (int j = 0; j < totalRows; j++) {
                    setF16AndWidened(
                            f16View,
                            f32Ref,
                            baseElemOff + j * rowStride + 64,
                            Float.floatToFloat16(tiny));
                }

                int nBlocks = headSize >> 6;
                int blockElems = totalRows * 64;
                float[] vBlockLin = new float[nBlocks * blockElems + 13];
                Arrays.fill(vBlockLin, SENTINEL);
                float[] vBlockIdx = vBlockLin.clone();
                long[] kvOff = new long[totalRows + 3];
                for (int j = 0; j < totalRows; j++) {
                    int perm = (j * 7 + 3) % totalRows;
                    kvOff[2 + j] = baseElemOff + (long) perm * rowStride;
                }

                Raw srcRaw = Raw.of(f16View, DataType.FP16, "f16");
                try {
                    FlashAttention.decodeF16LinearToVBlocks(
                            srcRaw,
                            baseElemOff,
                            rowStride,
                            split1,
                            headSize,
                            vBlockLin,
                            0,
                            totalRows);
                    FlashAttention.decodeF16LinearToVBlocks(
                            srcRaw,
                            baseElemOff + (long) split1 * rowStride,
                            rowStride,
                            split2,
                            headSize,
                            vBlockLin,
                            split1,
                            totalRows);

                    FlashAttention.decodeF16ToVBlocks(
                            srcRaw, kvOff, 2, split1, headSize, vBlockIdx, 0, totalRows);
                    FlashAttention.decodeF16ToVBlocks(
                            srcRaw,
                            kvOff,
                            2 + split1,
                            split2,
                            headSize,
                            vBlockIdx,
                            split1,
                            totalRows);
                } finally {
                    Reference.reachabilityFence(f16View);
                }

                for (int j = 0; j < totalRows; j++) {
                    for (int db = 0, dOff = 0; db < nBlocks; db++, dOff += 64) {
                        for (int off = 0; off < 64; off++) {
                            int idx = db * blockElems + j * 64 + off;
                            float expLin =
                                    Views.getFloat(
                                            f32Ref,
                                            baseElemOff + (long) j * rowStride + dOff + off,
                                            "ref");
                            float expIdx = Views.getFloat(f32Ref, kvOff[2 + j] + dOff + off, "ref");
                            assertEquals(expLin, vBlockLin[idx], 0f, "vBlockLin h=" + headSize);
                            assertEquals(expIdx, vBlockIdx[idx], 0f, "vBlockIdx h=" + headSize);
                        }
                    }
                }
                for (int i = nBlocks * blockElems; i < vBlockLin.length; i++) {
                    assertEquals(SENTINEL, vBlockLin[i], "vBlockLin sentinel");
                    assertEquals(SENTINEL, vBlockIdx[i], "vBlockIdx sentinel");
                }
            }
        }

        // Part C: packScaledQToArray, normalizeArray, storeNormalized
        if (Segments.USE_VECTOR_API) {
            for (int headSize : new int[] {19, 64, 80, 256}) {
                int qRow0 = 2;
                int nRows = 3;
                int qStride = headSize * 2 + 7;
                int hHead = headSize + 3;
                float scale = 0.125f;
                MemoryView<MemorySegment> qView =
                        randomF32((qRow0 + nRows + 1) * qStride, 9300L + headSize);
                int dstRow0 = 1;
                float[] qArr = new float[(dstRow0 + nRows + 1) * headSize];
                Arrays.fill(qArr, SENTINEL);

                Raw qRaw = Raw.f32(qView, "q");
                try {
                    FlashAttention.packScaledQToArray(
                            qRaw, qRow0, qStride, hHead, nRows, headSize, scale, qArr, dstRow0);
                } finally {
                    Reference.reachabilityFence(qView);
                }

                for (int r = 0; r < nRows; r++) {
                    for (int d = 0; d < headSize; d++) {
                        float expected =
                                Views.getFloat(qView, (long) (qRow0 + r) * qStride + hHead + d, "q")
                                        * scale;
                        assertEquals(
                                expected,
                                qArr[(dstRow0 + r) * headSize + d],
                                1e-6f,
                                "packScaledQ h=" + headSize);
                    }
                }
                assertEquals(SENTINEL, qArr[0], "packScaledQ guard before");
                assertEquals(
                        SENTINEL, qArr[(dstRow0 + nRows) * headSize], "packScaledQ guard after");

                int srcOff = 5;
                float[] normArr = randomFloats(srcOff + headSize + 7, 9400L + headSize);
                float[] normOrig = normArr.clone();
                normArr[srcOff - 1] = SENTINEL;
                normArr[srcOff + headSize] = SENTINEL;
                float normScale = 0.375f;
                FlashAttention.normalizeArray(normArr, srcOff, headSize, normScale);
                for (int d = 0; d < headSize; d++) {
                    assertEquals(
                            normOrig[srcOff + d] * normScale,
                            normArr[srcOff + d],
                            1e-6f,
                            "normalizeArray h=" + headSize);
                }
                assertEquals(SENTINEL, normArr[srcOff - 1], "normalizeArray guard before");
                assertEquals(SENTINEL, normArr[srcOff + headSize], "normalizeArray guard after");

                int dstElemOff = 11;
                MemoryView<MemorySegment> dstView =
                        Views.allocateF32(memory, dstElemOff + headSize + 5);
                for (long i = 0; i < dstView.shape().size(); i++) {
                    setFloat(dstView, (int) i, SENTINEL);
                }
                float storeScale = 1.25f;
                Raw dstRaw = Raw.f32(dstView, "dst");
                try {
                    FlashAttention.storeNormalized(
                            normOrig, srcOff, dstRaw, dstElemOff, headSize, storeScale);
                } finally {
                    Reference.reachabilityFence(dstView);
                }
                for (int i = 0; i < dstElemOff; i++) {
                    assertEquals(SENTINEL, Views.getFloat(dstView, i, "dst"), "store guard before");
                }
                for (int d = 0; d < headSize; d++) {
                    assertEquals(
                            normOrig[srcOff + d] * storeScale,
                            Views.getFloat(dstView, dstElemOff + d, "dst"),
                            1e-6f,
                            "storeNormalized h=" + headSize);
                }
                for (long i = dstElemOff + headSize; i < dstView.shape().size(); i++) {
                    assertEquals(SENTINEL, Views.getFloat(dstView, i, "dst"), "store guard after");
                }
            }
        }
    }

    // ---- Group B: End-to-end attention implementation & dispatch tests -----------------------

    @Test
    void wide256SwaRingMaskAndMixedF16BatchPrefillMatchesOracle() {
        int nHeads = 8;
        int kvMul = 4;
        int window = 64;
        int ringMask = window - 1;
        int startPos = 95;
        int seqLen = 73;
        int total = startPos + seqLen;
        float tiny = Float.float16ToFloat(Float.floatToFloat16(3e-5f));
        float[] sinkVals = {0.2f, -0.4f, 0.7f, -0.9f, 0.1f, 0.5f, -0.3f, 1.1f};
        MemoryView<MemorySegment> sinksView = Views.fromFloatArray(memory, sinkVals);

        for (int headSize : new int[] {128, 256}) {
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = (float) (1.0 / Math.sqrt(headSize));
            float[] q = randomFloats(seqLen * queryDim, 10100L + headSize);
            float[] fullK = randomFloats(total * kvDim, 10200L + headSize);
            float[] fullV = randomFloats(total * kvDim, 10300L + headSize);

            MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);
            MemoryView<MemorySegment> ringK32 = Views.allocateF32(memory, window * kvDim);
            MemoryView<MemorySegment> ringV32 = Views.allocateF32(memory, window * kvDim);
            for (int p = startPos - window; p < startPos; p++) {
                int slot = p & ringMask;
                for (int i = 0; i < kvDim; i++) {
                    setFloat(ringK32, slot * kvDim + i, fullK[p * kvDim + i]);
                    setFloat(ringV32, slot * kvDim + i, fullV[p * kvDim + i]);
                }
            }
            float[] bKArr = Arrays.copyOfRange(fullK, startPos * kvDim, total * kvDim);
            float[] bVArr = Arrays.copyOfRange(fullV, startPos * kvDim, total * kvDim);
            MemoryView<MemorySegment> bK32 = Views.fromFloatArray(memory, bKArr);
            MemoryView<MemorySegment> bV32 = Views.fromFloatArray(memory, bVArr);

            for (boolean bidir : new boolean[] {false, true}) {
                MemoryView<MemorySegment> out32 = Views.allocateF32(memory, seqLen * queryDim);
                FlashAttention.slidingWindowPrefill(
                        qView, out32, ringK32, ringV32, bK32, bV32, nHeads, startPos, seqLen,
                        headSize, kvDim, queryDim, kvDim, kvMul, scale, window, ringMask, sinksView,
                        bidir);
                for (int t = 0; t < seqLen; t += 11) {
                    int pos = startPos + t;
                    int kStart = Math.max(0, pos - window + 1);
                    int kEnd = bidir ? total - 1 : pos;
                    for (int h = 0; h < nHeads; h++) {
                        assertAttentionHeadOracle(
                                q,
                                t * queryDim + h * headSize,
                                fullK,
                                fullV,
                                kvDim,
                                (h / kvMul) * headSize,
                                headSize,
                                kStart,
                                kEnd,
                                scale,
                                sinkVals[h],
                                null,
                                0,
                                0,
                                out32,
                                t * queryDim + h * headSize,
                                "wideSwa h=" + headSize + " bidir=" + bidir + " t=" + t);
                    }
                }
            }

            // F16 ring cache + F16 batch straddling cache/batch boundary inside one bc=64 tile,
            // plus a subnormal constant across all V dims at offset 64 of kvHead 0 & 1
            MemoryView<MemorySegment> ringK16 = Views.allocateF16(memory, window * kvDim);
            MemoryView<MemorySegment> ringV16 = Views.allocateF16(memory, window * kvDim);
            MemoryView<MemorySegment> ringKW = Views.allocateF32(memory, window * kvDim);
            MemoryView<MemorySegment> ringVW = Views.allocateF32(memory, window * kvDim);
            for (int p = startPos - window; p < startPos; p++) {
                int slot = p & ringMask;
                for (int i = 0; i < kvDim; i++) {
                    roundToF16(ringK32, slot * kvDim + i, ringK16, ringKW, slot * kvDim + i);
                    roundToF16(ringV32, slot * kvDim + i, ringV16, ringVW, slot * kvDim + i);
                }
                for (int kvh = 0; kvh < nHeads / kvMul; kvh++) {
                    setF16AndWidened(
                            ringV16,
                            ringVW,
                            slot * kvDim + kvh * headSize + 64,
                            Float.floatToFloat16(tiny));
                }
            }
            MemoryView<MemorySegment> bK16 = Views.allocateF16(memory, seqLen * kvDim);
            MemoryView<MemorySegment> bV16 = Views.allocateF16(memory, seqLen * kvDim);
            MemoryView<MemorySegment> bKW = Views.allocateF32(memory, seqLen * kvDim);
            MemoryView<MemorySegment> bVW = Views.allocateF32(memory, seqLen * kvDim);
            for (int i = 0; i < seqLen * kvDim; i++) {
                roundToF16(bK32, i, bK16, bKW, i);
                roundToF16(bV32, i, bV16, bVW, i);
            }
            for (int t = 0; t < seqLen; t++) {
                for (int kvh = 0; kvh < nHeads / kvMul; kvh++) {
                    setF16AndWidened(
                            bV16, bVW, t * kvDim + kvh * headSize + 64, Float.floatToFloat16(tiny));
                }
            }

            MemoryView<MemorySegment> out16 = Views.allocateF32(memory, seqLen * queryDim);
            MemoryView<MemorySegment> outRef = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    qView, out16, ringK16, ringV16, bK16, bV16, nHeads, startPos, seqLen, headSize,
                    kvDim, queryDim, kvDim, kvMul, scale, window, ringMask, null, false);
            FlashAttention.slidingWindowPrefill(
                    qView, outRef, ringKW, ringVW, bKW, bVW, nHeads, startPos, seqLen, headSize,
                    kvDim, queryDim, kvDim, kvMul, scale, window, ringMask, null, false);
            assertClose(outRef, out16);
            for (int t = 0; t < seqLen; t += 17) {
                for (int h = 0; h < nHeads; h++) {
                    assertEquals(
                            tiny,
                            Views.getFloat(out16, t * queryDim + h * headSize + 64, "out16"),
                            1e-9f,
                            "subnormal survives ring+batch vBlocked t=" + t + " h=" + h);
                }
            }

            // causalPrefill F16 vs widened-F32 for wide headSize
            MemoryView<MemorySegment> causalOut16 = Views.allocateF32(memory, seqLen * queryDim);
            MemoryView<MemorySegment> causalOutRef = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.causalPrefill(
                    qView,
                    causalOut16,
                    bK16,
                    bV16,
                    nHeads,
                    0,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul,
                    scale);
            FlashAttention.causalPrefill(
                    qView,
                    causalOutRef,
                    bKW,
                    bVW,
                    nHeads,
                    0,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul,
                    scale);
            assertClose(causalOutRef, causalOut16);
        }
    }

    @Test
    void prefillAllTilingTiersAndLowKvHeadDepthSwitchingMatchOracle() {
        // Tier 1: br=32 short-context low-KV tier (startPos=0 < seqLen)
        {
            int nHeads = 8, kvMul = 4, headSize = 256, seqLen = 513;
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = 1f / 16f;
            float[] q = randomFloats(seqLen * queryDim, 11101);
            float[] k = randomFloats(seqLen * kvDim, 11102);
            float[] v = randomFloats(seqLen * kvDim, 11103);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.causalPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    Views.fromFloatArray(memory, k),
                    Views.fromFloatArray(memory, v),
                    nHeads,
                    0,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul,
                    scale);
            for (int t : new int[] {0, 1, 31, 32, 63, 64, 255, 511, 512}) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            k,
                            v,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            out,
                            t * queryDim + h * headSize,
                            "tier1-br32 t=" + t + " h=" + h);
                }
            }
        }

        // Tier 2: br=64 long-context low-KV tier (startPos >= seqLen)
        {
            int nHeads = 8, kvMul = 4, headSize = 256, startPos = 520, seqLen = 513;
            int total = startPos + seqLen;
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = 1f / 16f;
            float[] q = randomFloats(seqLen * queryDim, 11201);
            float[] fullK = randomFloats(total * kvDim, 11202);
            float[] fullV = randomFloats(total * kvDim, 11203);
            MemoryView<MemorySegment> cK = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> cV = Views.fromFloatArray(memory, fullV);
            MemoryView<MemorySegment> bK = slice(cK, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> bV = slice(cV, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    cK,
                    cV,
                    bK,
                    bV,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            for (int t : new int[] {0, 1, 63, 64, 256, 511, 512}) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            startPos + t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            out,
                            t * queryDim + h * headSize,
                            "tier2-br64 t=" + t + " h=" + h);
                }
            }
        }

        // Tier 3: br=128 high-KV tier
        {
            int nHeads = 16, kvMul = 2, headSize = 64, seqLen = 517;
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = 1f / 8f;
            float[] q = randomFloats(seqLen * queryDim, 11301);
            float[] k = randomFloats(seqLen * kvDim, 11302);
            float[] v = randomFloats(seqLen * kvDim, 11303);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.causalPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    Views.fromFloatArray(memory, k),
                    Views.fromFloatArray(memory, v),
                    nHeads,
                    0,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul,
                    scale);
            for (int t : new int[] {0, 1, 127, 128, 255, 512, 516}) {
                for (int h = 0; h < nHeads; h += 3) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            k,
                            v,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            out,
                            t * queryDim + h * headSize,
                            "tier3-br128 t=" + t + " h=" + h);
                }
            }
        }

        // Tier 4: group-splitting else tier (small seqLen at depth)
        {
            int nHeads = 8, kvMul = 4, headSize = 64, startPos = 100, seqLen = 73;
            int total = startPos + seqLen;
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = 1f / 8f;
            float[] q = randomFloats(seqLen * queryDim, 11401);
            float[] fullK = randomFloats(total * kvDim, 11402);
            float[] fullV = randomFloats(total * kvDim, 11403);
            MemoryView<MemorySegment> cK = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> cV = Views.fromFloatArray(memory, fullV);
            MemoryView<MemorySegment> bK = slice(cK, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> bV = slice(cV, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    cK,
                    cV,
                    bK,
                    bV,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            MemoryView<MemorySegment> cK16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> cV16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> cKW = Views.allocateF32(memory, total * kvDim);
            MemoryView<MemorySegment> cVW = Views.allocateF32(memory, total * kvDim);
            for (int i = 0; i < startPos * kvDim; i++) {
                roundToF16(cK, i, cK16, cKW, i);
                roundToF16(cV, i, cV16, cVW, i);
            }
            for (int i = startPos * kvDim; i < total * kvDim; i++) {
                setFloat(cKW, i, fullK[i]);
                setFloat(cVW, i, fullV[i]);
            }
            MemoryView<MemorySegment> qV = Views.fromFloatArray(memory, q);
            MemoryView<MemorySegment> out16 = Views.allocateF32(memory, seqLen * queryDim);
            MemoryView<MemorySegment> out16Ref = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    qV, out16, cK16, cV16, bK, bV, nHeads, startPos, seqLen, headSize, kvDim,
                    queryDim, kvDim, kvMul, scale, 0, 0, null);
            FlashAttention.slidingWindowPrefill(
                    qV, out16Ref, cKW, cVW, bK, bV, nHeads, startPos, seqLen, headSize, kvDim,
                    queryDim, kvDim, kvMul, scale, 0, 0, null);
            assertClose(out16Ref, out16);
            for (int t : new int[] {0, 1, 35, 63, 64, 72}) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            startPos + t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            out,
                            t * queryDim + h * headSize,
                            "tier4-else t=" + t + " h=" + h);
                }
            }
        }
    }

    @Test
    void stridedQueryAndBatchKvViewsDoNotReadOrClobberPadding() {
        int nHeads = 4, kvMul = 2, startPos = 35, seqLen = 41, total = startPos + seqLen;
        float paddingOutSentinel = 12345.5f;
        int extent = 20;

        for (int headSize : new int[] {64, 256}) {
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            int queryStride = queryDim + 37;
            int batchKvStride = kvDim + 29;
            float scale = (float) (1.0 / Math.sqrt(headSize));

            float[] qDense = randomFloats(seqLen * queryDim, 12100L + headSize);
            float[] fullK = randomFloats(total * kvDim, 12200L + headSize);
            float[] fullV = randomFloats(total * kvDim, 12300L + headSize);

            float[] qStrided = new float[seqLen * queryStride];
            Arrays.fill(qStrided, Float.NaN);
            float[] bKStrided = new float[seqLen * batchKvStride];
            float[] bVStrided = new float[seqLen * batchKvStride];
            Arrays.fill(bKStrided, Float.NaN);
            Arrays.fill(bVStrided, Float.NaN);
            for (int t = 0; t < seqLen; t++) {
                System.arraycopy(qDense, t * queryDim, qStrided, t * queryStride, queryDim);
                System.arraycopy(
                        fullK, (startPos + t) * kvDim, bKStrided, t * batchKvStride, kvDim);
                System.arraycopy(
                        fullV, (startPos + t) * kvDim, bVStrided, t * batchKvStride, kvDim);
            }

            MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, qStrided);
            MemoryView<MemorySegment> cK32 =
                    Views.fromFloatArray(memory, Arrays.copyOf(fullK, startPos * kvDim));
            MemoryView<MemorySegment> cV32 =
                    Views.fromFloatArray(memory, Arrays.copyOf(fullV, startPos * kvDim));
            MemoryView<MemorySegment> bK32 = Views.fromFloatArray(memory, bKStrided);
            MemoryView<MemorySegment> bV32 = Views.fromFloatArray(memory, bVStrided);

            // 1. slidingWindowPrefill F32 strided
            MemoryView<MemorySegment> outSwa32 =
                    filledF32(seqLen * queryStride, paddingOutSentinel);
            FlashAttention.slidingWindowPrefill(
                    qView,
                    outSwa32,
                    cK32,
                    cV32,
                    bK32,
                    bV32,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryStride,
                    batchKvStride,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            assertPaddingIntact(outSwa32, seqLen, queryDim, queryStride, paddingOutSentinel);
            for (int t = 0; t < seqLen; t += 10) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            qDense,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            startPos + t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outSwa32,
                            t * queryStride + h * headSize,
                            "stridedSwa32 h=" + headSize + " t=" + t);
                }
            }

            // 2. slidingWindowPrefill F16 cache & F16 strided batch
            MemoryView<MemorySegment> cK16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> cV16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> cKW = Views.allocateF32(memory, startPos * kvDim);
            MemoryView<MemorySegment> cVW = Views.allocateF32(memory, startPos * kvDim);
            for (int i = 0; i < startPos * kvDim; i++) {
                roundToF16(cK32, i, cK16, cKW, i);
                roundToF16(cV32, i, cV16, cVW, i);
            }
            MemoryView<MemorySegment> bK16 = Views.allocateF16(memory, seqLen * batchKvStride);
            MemoryView<MemorySegment> bV16 = Views.allocateF16(memory, seqLen * batchKvStride);
            MemoryView<MemorySegment> bKW = Views.allocateF32(memory, seqLen * batchKvStride);
            MemoryView<MemorySegment> bVW = Views.allocateF32(memory, seqLen * batchKvStride);
            for (int i = 0; i < seqLen * batchKvStride; i++) {
                setF16AndWidened(bK16, bKW, i, Float.floatToFloat16(Float.NaN));
                setF16AndWidened(bV16, bVW, i, Float.floatToFloat16(Float.NaN));
            }
            for (int t = 0; t < seqLen; t++) {
                for (int d = 0; d < kvDim; d++) {
                    int sIdx = t * batchKvStride + d;
                    roundToF16(bK32, sIdx, bK16, bKW, sIdx);
                    roundToF16(bV32, sIdx, bV16, bVW, sIdx);
                }
            }
            MemoryView<MemorySegment> outSwa16 =
                    filledF32(seqLen * queryStride, paddingOutSentinel);
            MemoryView<MemorySegment> outSwa16Ref =
                    filledF32(seqLen * queryStride, paddingOutSentinel);
            FlashAttention.slidingWindowPrefill(
                    qView,
                    outSwa16,
                    cK16,
                    cV16,
                    bK16,
                    bV16,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryStride,
                    batchKvStride,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            FlashAttention.slidingWindowPrefill(
                    qView,
                    outSwa16Ref,
                    cKW,
                    cVW,
                    bKW,
                    bVW,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryStride,
                    batchKvStride,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            assertPaddingIntact(outSwa16, seqLen, queryDim, queryStride, paddingOutSentinel);
            for (int t = 0; t < seqLen; t++) {
                for (int d = 0; d < queryDim; d++) {
                    float exp = Views.getFloat(outSwa16Ref, (long) t * queryStride + d, "ref");
                    float act = Views.getFloat(outSwa16, (long) t * queryStride + d, "act");
                    assertEquals(exp, act, Math.max(1e-6f, Math.abs(exp) * 1e-5f), "strided16");
                }
            }

            // 3. bidirectionalPrefill strided q/out (note: bidirectionalPrefill reads dense kvDim
            // stride for bK/bV)
            float[] kDenseBatch = Arrays.copyOfRange(fullK, startPos * kvDim, total * kvDim);
            float[] vDenseBatch = Arrays.copyOfRange(fullV, startPos * kvDim, total * kvDim);
            MemoryView<MemorySegment> outBidir =
                    filledF32(seqLen * queryStride, paddingOutSentinel);
            FlashAttention.bidirectionalPrefill(
                    qView,
                    outBidir,
                    Views.fromFloatArray(memory, kDenseBatch),
                    Views.fromFloatArray(memory, vDenseBatch),
                    nHeads,
                    seqLen,
                    headSize,
                    kvDim,
                    queryStride,
                    kvMul,
                    scale);
            assertPaddingIntact(outBidir, seqLen, queryDim, queryStride, paddingOutSentinel);
            for (int t = 0; t < seqLen; t += 13) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            qDense,
                            t * queryDim + h * headSize,
                            kDenseBatch,
                            vDenseBatch,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            seqLen - 1,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outBidir,
                            t * queryStride + h * headSize,
                            "stridedBidir h=" + headSize + " t=" + t);
                }
            }

            // 4. relativePrefill strided q/out/bK/bV with per-query sinks and bias
            float[] bias = randomFloats(seqLen * nHeads * extent, 12400L + headSize);
            float[] sinks = randomFloats(seqLen * nHeads, 12500L + headSize);
            MemoryView<MemorySegment> outRel = filledF32(seqLen * queryStride, paddingOutSentinel);
            FlashAttention.relativePrefill(
                    qView,
                    outRel,
                    cK32,
                    cV32,
                    bK32,
                    bV32,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryStride,
                    batchKvStride,
                    kvMul,
                    scale,
                    0,
                    0,
                    Views.fromFloatArray(memory, sinks),
                    Views.fromFloatArray(memory, bias),
                    extent);
            assertPaddingIntact(outRel, seqLen, queryDim, queryStride, paddingOutSentinel);
            for (int t = 0; t < seqLen; t += 10) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            qDense,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            startPos + t,
                            scale,
                            sinks[t * nHeads + h],
                            bias,
                            (t * nHeads + h) * extent,
                            extent,
                            outRel,
                            t * queryStride + h * headSize,
                            "stridedRel h=" + headSize + " t=" + t);
                }
            }
        }
    }

    @Test
    void flashDecodeAllDispatchTiersAndEdgeCasesMatchOracle() {
        // Reuse one DecodeScratch across all sub-cases to test growth and reuse
        FlashAttention.DecodeScratch scratch = new FlashAttention.DecodeScratch(memory);

        // 1. position = 0 (range = 1, rollingDecode): F32 & F16, with & without bK/bV, with &
        // without sinks
        {
            int nHeads = 8, kvMul = 4, headSize = 256;
            int kvDim = (nHeads / kvMul) * headSize;
            int queryDim = nHeads * headSize;
            float scale = 1f / 16f;
            float[] q = randomFloats(queryDim, 13101);
            float[] k = randomFloats(kvDim, 13102);
            float[] v = randomFloats(kvDim, 13103);
            float[] sinks = randomFloats(nHeads, 13104);
            MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);
            MemoryView<MemorySegment> k32 = Views.fromFloatArray(memory, k);
            MemoryView<MemorySegment> v32 = Views.fromFloatArray(memory, v);
            MemoryView<MemorySegment> k16 = Views.allocateF16(memory, kvDim);
            MemoryView<MemorySegment> v16 = Views.allocateF16(memory, kvDim);
            MemoryView<MemorySegment> k16W = Views.allocateF32(memory, kvDim);
            MemoryView<MemorySegment> v16W = Views.allocateF32(memory, kvDim);
            for (int i = 0; i < kvDim; i++) {
                roundToF16(k32, i, k16, k16W, i);
                roundToF16(v32, i, v16, v16W, i);
            }
            MemoryView<MemorySegment> empty32 = Views.allocateF32(memory, kvDim);
            MemoryView<MemorySegment> empty16 = Views.allocateF16(memory, kvDim);
            MemoryView<MemorySegment> sinksView = Views.fromFloatArray(memory, sinks);

            for (boolean withSinks : new boolean[] {false, true}) {
                for (boolean viaBatch : new boolean[] {false, true}) {
                    MemoryView<MemorySegment> out32 = Views.allocateF32(memory, queryDim);
                    MemoryView<MemorySegment> out16 = Views.allocateF32(memory, queryDim);
                    MemoryView<MemorySegment> out16Ref = Views.allocateF32(memory, queryDim);
                    FlashAttention.flashDecode(
                            qView,
                            out32,
                            viaBatch ? empty32 : k32,
                            viaBatch ? empty32 : v32,
                            viaBatch ? k32 : null,
                            viaBatch ? v32 : null,
                            nHeads,
                            0,
                            0,
                            headSize,
                            kvDim,
                            kvMul,
                            scale,
                            0,
                            withSinks ? sinksView : null,
                            scratch);
                    FlashAttention.flashDecode(
                            qView,
                            out16,
                            viaBatch ? empty16 : k16,
                            viaBatch ? empty16 : v16,
                            viaBatch ? k16 : null,
                            viaBatch ? v16 : null,
                            nHeads,
                            0,
                            0,
                            headSize,
                            kvDim,
                            kvMul,
                            scale,
                            0,
                            withSinks ? sinksView : null,
                            scratch);
                    FlashAttention.flashDecode(
                            qView,
                            out16Ref,
                            viaBatch ? empty32 : k16W,
                            viaBatch ? empty32 : v16W,
                            viaBatch ? k16W : null,
                            viaBatch ? v16W : null,
                            nHeads,
                            0,
                            0,
                            headSize,
                            kvDim,
                            kvMul,
                            scale,
                            0,
                            withSinks ? sinksView : null,
                            scratch);
                    assertClose(out16Ref, out16);
                    for (int h = 0; h < nHeads; h++) {
                        assertAttentionHeadOracle(
                                q,
                                h * headSize,
                                k,
                                v,
                                kvDim,
                                (h / kvMul) * headSize,
                                headSize,
                                0,
                                0,
                                scale,
                                withSinks ? sinks[h] : Float.NEGATIVE_INFINITY,
                                null,
                                0,
                                0,
                                out32,
                                h * headSize,
                                "pos0 sinks=" + withSinks + " batch=" + viaBatch + " h=" + h);
                    }
                }
            }
        }

        // 2. Continuity across range = 31 (rollingDecode) and range = 32 (vector flashDecode)
        for (int range : new int[] {31, 32}) {
            verifyDecodeCase(8, 4, 256, range, false, false, false, 0, scratch, "edge-" + range);
        }

        // 3. Mid-range nParts = 1: nKvHeads < threads (shrinks gSize) and nKvHeads >= threads
        verifyDecodeCase(8, 4, 256, 131, false, false, false, 0, scratch, "mid-lowKv-nParts1");
        verifyDecodeCase(32, 1, 64, 131, false, false, false, 0, scratch, "mid-highKv-nParts1");

        // 4. Mid-range multi-partition (256 <= range < DECODE_BLOCK_SIZE -> range = 300)
        verifyDecodeCase(8, 2, 128, 300, true, false, false, 0, scratch, "mid-part-128-g2");
        verifyDecodeCase(8, 4, 256, 300, true, true, false, 0, scratch, "mid-part-256-g4");

        // 5. Long-range multi-partition (range = DECODE_BLOCK_SIZE * 2 + 37) with F16 cache & F16
        // batch, sinks, relative bias, and ring-masked SWA
        int longRange = RuntimeFlags.DECODE_BLOCK_SIZE * 2 + 37;
        verifyDecodeCase(8, 4, 256, longRange, true, true, true, 0, scratch, "long-linear");
        verifyDecodeCase(8, 4, 256, longRange, true, false, true, 1024, scratch, "long-ring");

        // 6. GQA variants (kvMul 1, 2, 4) at headSize=64 across short and multi-partition ranges
        for (int kvMul : new int[] {1, 2, 4}) {
            for (int r : new int[] {16, 64, 300, 1200}) {
                verifyDecodeCase(
                        8, kvMul, 64, r, true, true, true, 0, scratch, "hs64-g" + kvMul + "-r" + r);
                if (r >= 64) {
                    int win = r >= 300 ? 256 : 32;
                    verifyDecodeCase(
                            8,
                            kvMul,
                            64,
                            r,
                            true,
                            true,
                            false,
                            win,
                            scratch,
                            "hs64-ring-g" + kvMul + "-r" + r);
                }
            }
        }
    }

    @Test
    void edgeCasesSmallOddHeadsZeroSeqLenExtremeScoresAndValidation() {
        FlashAttention.DecodeScratch scratch = new FlashAttention.DecodeScratch(memory);

        // 1. seqLen == 0 leaves out untouched across causal, swa, bidirectional
        {
            int nHeads = 4, kvMul = 2, headSize = 64;
            int kvDim = 2 * headSize, queryDim = 4 * headSize;
            MemoryView<MemorySegment> q = Views.allocateF32(memory, queryDim);
            MemoryView<MemorySegment> k = Views.allocateF32(memory, kvDim);
            MemoryView<MemorySegment> v = Views.allocateF32(memory, kvDim);
            MemoryView<MemorySegment> out = filledF32(queryDim, SENTINEL);
            FlashAttention.causalPrefill(
                    q, out, k, v, nHeads, 0, 0, headSize, kvDim, queryDim, kvMul);
            FlashAttention.slidingWindowPrefill(
                    q, out, k, v, k, v, nHeads, 10, 0, headSize, kvDim, queryDim, kvDim, kvMul,
                    0.125f, 0, 0, null);
            FlashAttention.bidirectionalPrefill(
                    q, out, k, v, nHeads, 0, headSize, kvDim, queryDim, kvMul, 0.125f);
            for (int i = 0; i < queryDim; i++) {
                assertEquals(SENTINEL, Views.getFloat(out, i, "out"), "seqLen=0 untouched");
            }
        }

        // 2. seqLen == 1 slidingWindowPrefill matches flashDecode at same position (startPos = 0 &
        // 135)
        for (int headSize : new int[] {64, 256}) {
            int nHeads = 8,
                    kvMul = 4,
                    kvDim = (nHeads / kvMul) * headSize,
                    queryDim = nHeads * headSize;
            float scale = (float) (1.0 / Math.sqrt(headSize));
            for (int startPos : new int[] {0, 135}) {
                int total = startPos + 1;
                float[] q = randomFloats(queryDim, 14100L + headSize + startPos);
                float[] fullK = randomFloats(total * kvDim, 14200L + headSize + startPos);
                float[] fullV = randomFloats(total * kvDim, 14300L + headSize + startPos);
                MemoryView<MemorySegment> qV = Views.fromFloatArray(memory, q);
                MemoryView<MemorySegment> kV = Views.fromFloatArray(memory, fullK);
                MemoryView<MemorySegment> vV = Views.fromFloatArray(memory, fullV);
                MemoryView<MemorySegment> bK = slice(kV, (long) startPos * kvDim, kvDim);
                MemoryView<MemorySegment> bV = slice(vV, (long) startPos * kvDim, kvDim);

                MemoryView<MemorySegment> outPrefill = Views.allocateF32(memory, queryDim);
                MemoryView<MemorySegment> outDecode = Views.allocateF32(memory, queryDim);
                FlashAttention.slidingWindowPrefill(
                        qV,
                        outPrefill,
                        kV,
                        vV,
                        bK,
                        bV,
                        nHeads,
                        startPos,
                        1,
                        headSize,
                        kvDim,
                        queryDim,
                        kvDim,
                        kvMul,
                        scale,
                        0,
                        0,
                        null);
                FlashAttention.flashDecode(
                        qV, outDecode, kV, vV, bK, bV, nHeads, startPos, 0, headSize, kvDim, kvMul,
                        scale, 0, null, scratch);
                assertClose(outPrefill, outDecode);
            }
        }

        // 3. Small/odd/non-64 headSizes {19, 37, 80, 96} across causalPrefill (default & explicit
        // scale), bidirectionalPrefill, slidingWindowPrefill (F32 & F16), flashDecode (range=17,
        // 600)
        for (int headSize : new int[] {19, 37, 80, 96}) {
            int nHeads = 4, kvMul = 2, startPos = 29, seqLen = 45, total = startPos + seqLen;
            int kvDim = (nHeads / kvMul) * headSize, queryDim = nHeads * headSize;
            float scale = 1.0f / (float) Math.sqrt(headSize);
            float[] q = randomFloats(seqLen * queryDim, 15100L + headSize);
            float[] fullK = randomFloats(total * kvDim, 15200L + headSize);
            float[] fullV = randomFloats(total * kvDim, 15300L + headSize);
            MemoryView<MemorySegment> qV = Views.fromFloatArray(memory, q);
            MemoryView<MemorySegment> k32 = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> v32 = Views.fromFloatArray(memory, fullV);

            // Default causalPrefill overload matches explicit 1/sqrt(headSize) scale overload
            MemoryView<MemorySegment> qTotal = randomF32(total * queryDim, 15400L + headSize);
            MemoryView<MemorySegment> outDefault = Views.allocateF32(memory, total * queryDim);
            MemoryView<MemorySegment> outExplicit = Views.allocateF32(memory, total * queryDim);
            FlashAttention.causalPrefill(
                    qTotal,
                    outDefault,
                    k32,
                    v32,
                    nHeads,
                    0,
                    total,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul);
            FlashAttention.causalPrefill(
                    qTotal,
                    outExplicit,
                    k32,
                    v32,
                    nHeads,
                    0,
                    total,
                    headSize,
                    kvDim,
                    queryDim,
                    kvMul,
                    scale);
            assertClose(outExplicit, outDefault);

            // F16 vs widened F32 slidingWindowPrefill + oracle check
            MemoryView<MemorySegment> k16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> v16 = Views.allocateF16(memory, startPos * kvDim);
            MemoryView<MemorySegment> k16W = Views.allocateF32(memory, total * kvDim);
            MemoryView<MemorySegment> v16W = Views.allocateF32(memory, total * kvDim);
            for (int i = 0; i < startPos * kvDim; i++) {
                roundToF16(k32, i, k16, k16W, i);
                roundToF16(v32, i, v16, v16W, i);
            }
            for (int i = startPos * kvDim; i < total * kvDim; i++) {
                setFloat(k16W, i, fullK[i]);
                setFloat(v16W, i, fullV[i]);
            }
            MemoryView<MemorySegment> bK = slice(k32, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> bV = slice(v32, (long) startPos * kvDim, seqLen * kvDim);
            MemoryView<MemorySegment> outSwa32 = Views.allocateF32(memory, seqLen * queryDim);
            MemoryView<MemorySegment> outSwa16 = Views.allocateF32(memory, seqLen * queryDim);
            MemoryView<MemorySegment> outSwa16Ref = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    qV, outSwa32, k32, v32, bK, bV, nHeads, startPos, seqLen, headSize, kvDim,
                    queryDim, kvDim, kvMul, scale, 0, 0, null);
            FlashAttention.slidingWindowPrefill(
                    qV, outSwa16, k16, v16, bK, bV, nHeads, startPos, seqLen, headSize, kvDim,
                    queryDim, kvDim, kvMul, scale, 0, 0, null);
            FlashAttention.slidingWindowPrefill(
                    qV,
                    outSwa16Ref,
                    k16W,
                    v16W,
                    bK,
                    bV,
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
            assertClose(outSwa16Ref, outSwa16);
            for (int t = 0; t < seqLen; t += 14) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            startPos + t,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outSwa32,
                            t * queryDim + h * headSize,
                            "oddSwa h=" + headSize + " t=" + t);
                }
            }

            // bidirectionalPrefill odd headSize
            MemoryView<MemorySegment> outBi = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.bidirectionalPrefill(
                    qV, outBi, bK, bV, nHeads, seqLen, headSize, kvDim, queryDim, kvMul, scale);
            for (int t = 0; t < seqLen; t += 15) {
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            startPos,
                            total - 1,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outBi,
                            t * queryDim + h * headSize,
                            "oddBidir h=" + headSize + " t=" + t);
                }
            }

            // flashDecode odd headSize for range=17 and range=600
            for (int r : new int[] {17, 600}) {
                verifyDecodeCase(
                        nHeads, kvMul, headSize, r, true, false, false, 0, scratch, "odd-" + r);
            }
        }

        // 4. Tight sliding window (window = 7 < bc) hitting hi <= lo empty intersections
        {
            int nHeads = 4, kvMul = 2, headSize = 64, startPos = 40, seqLen = 73, window = 7;
            int total = startPos + seqLen;
            int kvDim = (nHeads / kvMul) * headSize, queryDim = nHeads * headSize;
            float scale = 1f / 8f;
            float[] q = randomFloats(seqLen * queryDim, 16101);
            float[] fullK = randomFloats(total * kvDim, 16102);
            float[] fullV = randomFloats(total * kvDim, 16103);
            MemoryView<MemorySegment> kV = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> vV = Views.fromFloatArray(memory, fullV);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    kV,
                    vV,
                    slice(kV, (long) startPos * kvDim, seqLen * kvDim),
                    slice(vV, (long) startPos * kvDim, seqLen * kvDim),
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    window,
                    0,
                    null);
            for (int t = 0; t < seqLen; t += 9) {
                int pos = startPos + t;
                int kStart = Math.max(0, pos - window + 1);
                for (int h = 0; h < nHeads; h++) {
                    assertAttentionHeadOracle(
                            q,
                            t * queryDim + h * headSize,
                            fullK,
                            fullV,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            kStart,
                            pos,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            out,
                            t * queryDim + h * headSize,
                            "tightWindow t=" + t + " h=" + h);
                }
            }
        }

        // 5. Extreme score magnitudes (~±60) across causalPrefill, slidingWindowPrefill,
        // flashDecode
        {
            int nHeads = 4, kvMul = 2, headSize = 64, startPos = 35, seqLen = 40;
            int total = startPos + seqLen;
            int kvDim = (nHeads / kvMul) * headSize, queryDim = nHeads * headSize;
            float scale = 1.0f; // unscaled dots of 8*q * 8*k easily reach ±50..±70
            float[] q = randomFloats(total * queryDim, 17101);
            float[] k = randomFloats(total * kvDim, 17102);
            float[] v = randomFloats(total * kvDim, 17103);
            for (int i = 0; i < q.length; i++) q[i] *= 8.0f;
            for (int i = 0; i < k.length; i++) k[i] *= 8.0f;

            MemoryView<MemorySegment> qAll = Views.fromFloatArray(memory, q);
            MemoryView<MemorySegment> kAll = Views.fromFloatArray(memory, k);
            MemoryView<MemorySegment> vAll = Views.fromFloatArray(memory, v);
            MemoryView<MemorySegment> outCausal = Views.allocateF32(memory, total * queryDim);
            FlashAttention.causalPrefill(
                    qAll, outCausal, kAll, vAll, nHeads, 0, total, headSize, kvDim, queryDim, kvMul,
                    scale);

            MemoryView<MemorySegment> qTail =
                    slice(qAll, (long) startPos * queryDim, seqLen * queryDim);
            MemoryView<MemorySegment> outSwa = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.slidingWindowPrefill(
                    qTail,
                    outSwa,
                    kAll,
                    vAll,
                    slice(kAll, (long) startPos * kvDim, seqLen * kvDim),
                    slice(vAll, (long) startPos * kvDim, seqLen * kvDim),
                    nHeads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);

            MemoryView<MemorySegment> outDec = Views.allocateF32(memory, queryDim);
            FlashAttention.flashDecode(
                    slice(qAll, (long) (total - 1) * queryDim, queryDim),
                    outDec,
                    kAll,
                    vAll,
                    null,
                    null,
                    nHeads,
                    total - 1,
                    0,
                    headSize,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    null,
                    scratch);

            for (int t = 0; t < seqLen; t += 13) {
                for (int h = 0; h < nHeads; h++) {
                    int pos = startPos + t;
                    assertAttentionHeadOracle(
                            q,
                            pos * queryDim + h * headSize,
                            k,
                            v,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            pos,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outCausal,
                            pos * queryDim + h * headSize,
                            "extremeCausal",
                            1e-4);
                    assertAttentionHeadOracle(
                            q,
                            pos * queryDim + h * headSize,
                            k,
                            v,
                            kvDim,
                            (h / kvMul) * headSize,
                            headSize,
                            0,
                            pos,
                            scale,
                            Float.NEGATIVE_INFINITY,
                            null,
                            0,
                            0,
                            outSwa,
                            t * queryDim + h * headSize,
                            "extremeSwa",
                            1e-4);
                }
            }
            for (int h = 0; h < nHeads; h++) {
                assertAttentionHeadOracle(
                        q,
                        (total - 1) * queryDim + h * headSize,
                        k,
                        v,
                        kvDim,
                        (h / kvMul) * headSize,
                        headSize,
                        0,
                        total - 1,
                        scale,
                        Float.NEGATIVE_INFINITY,
                        null,
                        0,
                        0,
                        outDec,
                        h * headSize,
                        "extremeDecode",
                        1e-4);
            }
        }

        // 6. Validation: flashDecode rejects F16 q, out, sinks, bias
        {
            int nHeads = 4, kvMul = 2, headSize = 64, kvDim = 2 * headSize, queryDim = 4 * headSize;
            MemoryView<MemorySegment> q32 = Views.allocateF32(memory, queryDim);
            MemoryView<MemorySegment> out32 = Views.allocateF32(memory, queryDim);
            MemoryView<MemorySegment> k32 = Views.allocateF32(memory, 8 * kvDim);
            MemoryView<MemorySegment> v32 = Views.allocateF32(memory, 8 * kvDim);
            MemoryView<MemorySegment> q16 = Views.allocateF16(memory, queryDim);
            MemoryView<MemorySegment> out16 = Views.allocateF16(memory, queryDim);
            MemoryView<MemorySegment> sinks16 = Views.allocateF16(memory, nHeads);
            MemoryView<MemorySegment> bias16 = Views.allocateF16(memory, nHeads * 4);

            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            FlashAttention.flashDecode(
                                    q16, out32, k32, v32, null, null, nHeads, 3, 0, headSize, kvDim,
                                    kvMul, 0.125f, 0, null, null, 0, scratch));
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            FlashAttention.flashDecode(
                                    q32, out16, k32, v32, null, null, nHeads, 3, 0, headSize, kvDim,
                                    kvMul, 0.125f, 0, null, null, 0, scratch));
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            FlashAttention.flashDecode(
                                    q32, out32, k32, v32, null, null, nHeads, 3, 0, headSize, kvDim,
                                    kvMul, 0.125f, 0, sinks16, null, 0, scratch));
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            FlashAttention.flashDecode(
                                    q32, out32, k32, v32, null, null, nHeads, 3, 0, headSize, kvDim,
                                    kvMul, 0.125f, 0, null, bias16, 4, scratch));
        }
    }

    // ---- helpers ------------------------------------------------------------------------------

    private void verifyDecodeCase(
            int nHeads,
            int kvMul,
            int headSize,
            int range,
            boolean withF16,
            boolean withSinks,
            boolean withBias,
            int ringWindow,
            FlashAttention.DecodeScratch scratch,
            String label) {
        int pos = range - 1;
        int attStart = ringWindow > 0 ? Math.max(0, pos - ringWindow + 1) : 0;
        int ringMask = ringWindow > 0 ? ringWindow - 1 : 0;
        int kvDim = (nHeads / kvMul) * headSize;
        int queryDim = nHeads * headSize;
        int extent = withBias ? 24 : 0;
        float scale = (float) (1.0 / Math.sqrt(headSize));
        long seedBase = label.hashCode() * 31L + range;

        float[] q = randomFloats(queryDim, seedBase + 1);
        float[] fullK = randomFloats(range * kvDim, seedBase + 2);
        float[] fullV = randomFloats(range * kvDim, seedBase + 3);
        float[] sinks = withSinks ? randomFloats(nHeads, seedBase + 4) : null;
        float[] bias = withBias ? randomFloats(nHeads * extent, seedBase + 5) : null;

        MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);
        MemoryView<MemorySegment> sinksView =
                withSinks ? Views.fromFloatArray(memory, sinks) : null;
        MemoryView<MemorySegment> biasView = withBias ? Views.fromFloatArray(memory, bias) : null;

        if (ringWindow == 0) {
            MemoryView<MemorySegment> k32 = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> v32 = Views.fromFloatArray(memory, fullV);
            MemoryView<MemorySegment> out32 = Views.allocateF32(memory, queryDim);
            FlashAttention.flashDecode(
                    qView, out32, k32, v32, null, null, nHeads, pos, attStart, headSize, kvDim,
                    kvMul, scale, 0, sinksView, biasView, extent, scratch);
            for (int h = 0; h < nHeads; h++) {
                assertAttentionHeadOracle(
                        q,
                        h * headSize,
                        fullK,
                        fullV,
                        kvDim,
                        (h / kvMul) * headSize,
                        headSize,
                        attStart,
                        pos,
                        scale,
                        withSinks ? sinks[h] : Float.NEGATIVE_INFINITY,
                        bias,
                        h * extent,
                        extent,
                        out32,
                        h * headSize,
                        label + " f32 h=" + h);
            }

            if (withF16) {
                MemoryView<MemorySegment> k16 = Views.allocateF16(memory, range * kvDim);
                MemoryView<MemorySegment> v16 = Views.allocateF16(memory, range * kvDim);
                MemoryView<MemorySegment> k16W = Views.allocateF32(memory, range * kvDim);
                MemoryView<MemorySegment> v16W = Views.allocateF32(memory, range * kvDim);
                for (int i = 0; i < range * kvDim; i++) {
                    roundToF16(k32, i, k16, k16W, i);
                    roundToF16(v32, i, v16, v16W, i);
                }
                MemoryView<MemorySegment> curK16 = slice(k16, (long) pos * kvDim, kvDim);
                MemoryView<MemorySegment> curV16 = slice(v16, (long) pos * kvDim, kvDim);
                MemoryView<MemorySegment> curK16W = slice(k16W, (long) pos * kvDim, kvDim);
                MemoryView<MemorySegment> curV16W = slice(v16W, (long) pos * kvDim, kvDim);

                MemoryView<MemorySegment> out16 = Views.allocateF32(memory, queryDim);
                MemoryView<MemorySegment> out16Ref = Views.allocateF32(memory, queryDim);
                FlashAttention.flashDecode(
                        qView, out16, k16, v16, curK16, curV16, nHeads, pos, attStart, headSize,
                        kvDim, kvMul, scale, 0, sinksView, biasView, extent, scratch);
                FlashAttention.flashDecode(
                        qView, out16Ref, k16W, v16W, curK16W, curV16W, nHeads, pos, attStart,
                        headSize, kvDim, kvMul, scale, 0, sinksView, biasView, extent, scratch);
                assertClose(out16Ref, out16);
            }
        } else {
            MemoryView<MemorySegment> ringK16 = Views.allocateF16(memory, ringWindow * kvDim);
            MemoryView<MemorySegment> ringV16 = Views.allocateF16(memory, ringWindow * kvDim);
            MemoryView<MemorySegment> ringKW = Views.allocateF32(memory, ringWindow * kvDim);
            MemoryView<MemorySegment> ringVW = Views.allocateF32(memory, ringWindow * kvDim);
            MemoryView<MemorySegment> fullKView = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> fullVView = Views.fromFloatArray(memory, fullV);
            for (int p = attStart; p <= pos; p++) {
                int slot = p & ringMask;
                for (int i = 0; i < kvDim; i++) {
                    roundToF16(fullKView, p * kvDim + i, ringK16, ringKW, slot * kvDim + i);
                    roundToF16(fullVView, p * kvDim + i, ringV16, ringVW, slot * kvDim + i);
                }
            }
            MemoryView<MemorySegment> outRing16 = Views.allocateF32(memory, queryDim);
            MemoryView<MemorySegment> outRingRef = Views.allocateF32(memory, queryDim);
            FlashAttention.flashDecode(
                    qView, outRing16, ringK16, ringV16, null, null, nHeads, pos, attStart, headSize,
                    kvDim, kvMul, scale, ringMask, sinksView, biasView, extent, scratch);
            FlashAttention.flashDecode(
                    qView,
                    outRingRef,
                    ringKW,
                    ringVW,
                    null,
                    null,
                    nHeads,
                    pos,
                    attStart,
                    headSize,
                    kvDim,
                    kvMul,
                    scale,
                    ringMask,
                    sinksView,
                    biasView,
                    extent,
                    scratch);
            assertClose(outRingRef, outRing16);

            // Also validate F32 ring against oracle
            MemoryView<MemorySegment> ringK32 = Views.allocateF32(memory, ringWindow * kvDim);
            MemoryView<MemorySegment> ringV32 = Views.allocateF32(memory, ringWindow * kvDim);
            for (int p = attStart; p <= pos; p++) {
                int slot = p & ringMask;
                for (int i = 0; i < kvDim; i++) {
                    setFloat(ringK32, slot * kvDim + i, fullK[p * kvDim + i]);
                    setFloat(ringV32, slot * kvDim + i, fullV[p * kvDim + i]);
                }
            }
            MemoryView<MemorySegment> outRing32 = Views.allocateF32(memory, queryDim);
            FlashAttention.flashDecode(
                    qView, outRing32, ringK32, ringV32, null, null, nHeads, pos, attStart, headSize,
                    kvDim, kvMul, scale, ringMask, sinksView, biasView, extent, scratch);
            for (int h = 0; h < nHeads; h++) {
                assertAttentionHeadOracle(
                        q,
                        h * headSize,
                        fullK,
                        fullV,
                        kvDim,
                        (h / kvMul) * headSize,
                        headSize,
                        attStart,
                        pos,
                        scale,
                        withSinks ? sinks[h] : Float.NEGATIVE_INFINITY,
                        bias,
                        h * extent,
                        extent,
                        outRing32,
                        h * headSize,
                        label + " ring32 h=" + h);
            }
        }
    }

    private MemoryView<MemorySegment> filledF32(int size, float value) {
        float[] arr = new float[size];
        Arrays.fill(arr, value);
        return Views.fromFloatArray(memory, arr);
    }

    private static void assertPaddingIntact(
            MemoryView<MemorySegment> out,
            int seqLen,
            int queryDim,
            int queryStride,
            float sentinel) {
        for (int t = 0; t < seqLen; t++) {
            for (int d = queryDim; d < queryStride; d++) {
                assertEquals(
                        sentinel,
                        Views.getFloat(out, (long) t * queryStride + d, "pad"),
                        "padding clobbered at t=" + t + " d=" + d);
            }
        }
    }

    private static float[] nonNegWeights(int n, long seed) {
        float[] w = new float[n];
        long state = seed;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            w[i] = ((state >>> 40) & 0xffff) / 65536f;
            sum += w[i];
        }
        float inv = sum == 0.0 ? 1f : (float) (1.0 / sum);
        for (int i = 0; i < n; i++) w[i] *= inv;
        return w;
    }

    private static float[] randomFloats(int size, long seed) {
        float[] values = new float[size];
        long state = seed;
        for (int i = 0; i < size; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            values[i] = ((state >>> 40) & 0xffff) / 65536f - 0.5f;
        }
        return values;
    }

    private MemoryView<MemorySegment> randomF32(int size, long seed) {
        return Views.fromFloatArray(memory, randomFloats(size, seed));
    }

    private static MemoryView<MemorySegment> slice(
            MemoryView<MemorySegment> view, long from, long length) {
        return view.slice(0, from, from + length);
    }

    private static void roundToF16(
            MemoryView<MemorySegment> source,
            int sourceIndex,
            MemoryView<MemorySegment> f16,
            MemoryView<MemorySegment> widened,
            int targetIndex) {
        short bits = Float.floatToFloat16(Views.getFloat(source, sourceIndex, "source"));
        setF16AndWidened(f16, widened, targetIndex, bits);
    }

    private static void setF16AndWidened(
            MemoryView<MemorySegment> f16,
            MemoryView<MemorySegment> widened,
            int targetIndex,
            short bits) {
        f16.memory()
                .base()
                .set(
                        ValueLayout.JAVA_SHORT_UNALIGNED,
                        f16.byteOffset() + (long) targetIndex * Short.BYTES,
                        bits);
        setFloat(widened, targetIndex, Float.float16ToFloat(bits));
    }

    private static void setFloat(MemoryView<MemorySegment> view, int index, float value) {
        view.memory()
                .base()
                .set(
                        ValueLayout.JAVA_FLOAT_UNALIGNED,
                        view.byteOffset() + (long) index * Float.BYTES,
                        value);
    }

    private static void assertClose(
            MemoryView<MemorySegment> expected, MemoryView<MemorySegment> actual) {
        assertEquals(expected.shape().size(), actual.shape().size());
        for (long i = 0; i < expected.shape().size(); i++) {
            float value = Views.getFloat(expected, i, "expected");
            assertEquals(
                    value,
                    Views.getFloat(actual, i, "actual"),
                    Math.max(1e-6f, Math.abs(value) * 1e-5f),
                    "element " + i);
        }
    }

    private static void assertAttentionHeadOracle(
            float[] q,
            int qAt,
            float[] k,
            float[] v,
            int kvDim,
            int kvHead,
            int headSize,
            int kStart,
            int kEnd,
            float scale,
            float sink,
            float[] bias,
            int biasBase,
            int extent,
            MemoryView<MemorySegment> actual,
            int outAt,
            String label) {
        assertAttentionHeadOracle(
                q, qAt, k, v, kvDim, kvHead, headSize, kStart, kEnd, scale, sink, bias, biasBase,
                extent, actual, outAt, label, 1e-5);
    }

    private static void assertAttentionHeadOracle(
            float[] q,
            int qAt,
            float[] k,
            float[] v,
            int kvDim,
            int kvHead,
            int headSize,
            int kStart,
            int kEnd,
            float scale,
            float sink,
            float[] bias,
            int biasBase,
            int extent,
            MemoryView<MemorySegment> actual,
            int outAt,
            String label,
            double absTol) {
        int count = kEnd - kStart + 1;
        double[] w = new double[count];
        double max = sink;
        for (int idx = 0; idx < count; idx++) {
            int j = kStart + idx;
            double dot = 0;
            for (int d = 0; d < headSize; d++) {
                dot += (double) q[qAt + d] * k[j * kvDim + kvHead + d];
            }
            w[idx] = dot * scale;
            if (bias != null && (kEnd - j) < extent) {
                w[idx] += bias[biasBase + (kEnd - j)];
            }
            max = Math.max(max, w[idx]);
        }
        double sum = sink == Float.NEGATIVE_INFINITY ? 0.0 : Math.exp(sink - max);
        for (int idx = 0; idx < count; idx++) {
            sum += w[idx] = Math.exp(w[idx] - max);
        }
        for (int d = 0; d < headSize; d++) {
            double expected = 0;
            for (int idx = 0; idx < count; idx++) {
                int j = kStart + idx;
                expected += w[idx] / sum * v[j * kvDim + kvHead + d];
            }
            float got = Views.getFloat(actual, outAt + d, "out");
            assertTrue(Float.isFinite(got), label + " non-finite at d=" + d);
            assertEquals(expected, got, absTol, label + " d=" + d);
        }
    }
}

package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.RuntimeFlags;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;

/** Behavioral contracts for cached-prefix prefill, independent of the retired implementation. */
class FlashAttentionContractTest {

    private static final int HEADS = 4;
    private static final int KV_MUL = 2;
    private static final int HEAD_SIZE = 64;
    private static final int KV_DIM = (HEADS / KV_MUL) * HEAD_SIZE;
    private static final int QUERY_DIM = HEADS * HEAD_SIZE;

    private final MemoryArena<MemorySegment> memory = MemoryAllocators.ofArena(Arena.ofAuto());

    @Test
    void chunkedPrefillMatchesSingleShotAtDepth() {
        int prefix = 96, tail = 61, length = prefix + tail;
        MemoryView<MemorySegment> q = randomF32(length * QUERY_DIM, 1);
        MemoryView<MemorySegment> k = randomF32(length * KV_DIM, 2);
        MemoryView<MemorySegment> v = randomF32(length * KV_DIM, 3);
        MemoryView<MemorySegment> empty = Views.allocateF32(memory, 1);

        MemoryView<MemorySegment> single = Views.allocateF32(memory, length * QUERY_DIM);
        prefill(q, single, empty, empty, k, v, 0, length);

        MemoryView<MemorySegment> qTail = slice(q, (long) prefix * QUERY_DIM, tail * QUERY_DIM);
        MemoryView<MemorySegment> kTail = slice(k, (long) prefix * KV_DIM, tail * KV_DIM);
        MemoryView<MemorySegment> vTail = slice(v, (long) prefix * KV_DIM, tail * KV_DIM);
        MemoryView<MemorySegment> chunked = Views.allocateF32(memory, tail * QUERY_DIM);
        prefill(qTail, chunked, k, v, kTail, vTail, prefix, tail);

        assertClose(slice(single, (long) prefix * QUERY_DIM, tail * QUERY_DIM), chunked);
    }

    @Test
    void f16CacheMatchesItsWidenedF32Values() {
        int prefix = 96, tail = 61, elements = prefix * KV_DIM;
        MemoryView<MemorySegment> q = randomF32(tail * QUERY_DIM, 21);
        MemoryView<MemorySegment> batchK = randomF32(tail * KV_DIM, 22);
        MemoryView<MemorySegment> batchV = randomF32(tail * KV_DIM, 23);
        MemoryView<MemorySegment> cacheK16 = Views.allocateF16(memory, elements);
        MemoryView<MemorySegment> cacheV16 = Views.allocateF16(memory, elements);
        MemoryView<MemorySegment> cacheK32 = Views.allocateF32(memory, elements);
        MemoryView<MemorySegment> cacheV32 = Views.allocateF32(memory, elements);
        MemoryView<MemorySegment> source = randomF32(2 * elements, 24);
        for (int i = 0; i < elements; i++) {
            roundToF16(source, i, cacheK16, cacheK32, i);
            roundToF16(source, elements + i, cacheV16, cacheV32, i);
        }

        MemoryView<MemorySegment> out16 = Views.allocateF32(memory, tail * QUERY_DIM);
        MemoryView<MemorySegment> out32 = Views.allocateF32(memory, tail * QUERY_DIM);
        prefill(q, out16, cacheK16, cacheV16, batchK, batchV, prefix, tail);
        prefill(q, out32, cacheK32, cacheV32, batchK, batchV, prefix, tail);
        assertClose(out32, out16);
    }

    @Test
    void f16SubnormalValuesSurviveTheRemainderRows() {
        // bidirectional prefill over an F16 batch (the ViT path) with seqLen = 5: four rows go
        // through the 4-row tiles, the fifth through the per-row accumulate with its own decoder.
        // Dim 0 of every V row holds a half subnormal, so dim 0 of every output row is that value
        // whatever the attention weights; a decoder that flushes subnormals returns 0 there.
        int seqLen = 5, elements = seqLen * KV_DIM;
        float tiny = Float.float16ToFloat(Float.floatToFloat16(3e-5f));
        MemoryView<MemorySegment> q = randomF32(seqLen * QUERY_DIM, 31);
        MemoryView<MemorySegment> source = randomF32(2 * elements, 34);
        for (int i = 0; i < elements; i += HEAD_SIZE) setFloat(source, elements + i, tiny);
        MemoryView<MemorySegment> k16 = Views.allocateF16(memory, elements);
        MemoryView<MemorySegment> v16 = Views.allocateF16(memory, elements);
        MemoryView<MemorySegment> k32 = Views.allocateF32(memory, elements);
        MemoryView<MemorySegment> v32 = Views.allocateF32(memory, elements);
        for (int i = 0; i < elements; i++) {
            roundToF16(source, i, k16, k32, i);
            roundToF16(source, elements + i, v16, v32, i);
        }

        MemoryView<MemorySegment> out16 = Views.allocateF32(memory, seqLen * QUERY_DIM);
        MemoryView<MemorySegment> out32 = Views.allocateF32(memory, seqLen * QUERY_DIM);
        FlashAttention.bidirectionalPrefill(
                q, out16, k16, v16, HEADS, seqLen, HEAD_SIZE, KV_DIM, QUERY_DIM, KV_MUL, 1f / 8f);
        FlashAttention.bidirectionalPrefill(
                q, out32, k32, v32, HEADS, seqLen, HEAD_SIZE, KV_DIM, QUERY_DIM, KV_MUL, 1f / 8f);
        for (int i = 0; i < seqLen * QUERY_DIM; i += HEAD_SIZE) {
            assertEquals(tiny, Views.getFloat(out32, i, "out32"), 1e-9f, "reference dim 0 at " + i);
        }
        assertClose(out32, out16);
    }

    @Test
    void rejectsMismatchedKvCacheDataTypes() {
        int elements = 16 * KV_DIM;
        MemoryView<MemorySegment> q = randomF32(4 * QUERY_DIM, 71);
        MemoryView<MemorySegment> out = Views.allocateF32(memory, 4 * QUERY_DIM);
        MemoryView<MemorySegment> k16 = Views.allocateF16(memory, elements);
        MemoryView<MemorySegment> v32 = Views.allocateF32(memory, elements);
        MemoryView<MemorySegment> bk = randomF32(4 * KV_DIM, 72);
        MemoryView<MemorySegment> bv = randomF32(4 * KV_DIM, 73);
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        FlashAttention.causalPrefill(
                                q, out, k16, v32, HEADS, 0, 4, HEAD_SIZE, KV_DIM, QUERY_DIM,
                                KV_MUL));
        assertThrows(IllegalArgumentException.class, () -> prefill(q, out, k16, v32, bk, bv, 8, 4));
    }

    @Test
    void wideHeadsMatchPlainCausalAttention() {
        // head sizes that are a multiple of 64 above 64 take the wide 4-row QK tile on 16 lanes
        for (int headSize : new int[] {128, 256}) {
            int seqLen = 37, kvDim = (HEADS / KV_MUL) * headSize, queryDim = HEADS * headSize;
            float scale = (float) (1 / Math.sqrt(headSize));
            float[] q = randomFloats(seqLen * queryDim, 41);
            float[] k = randomFloats(seqLen * kvDim, 42);
            float[] v = randomFloats(seqLen * kvDim, 43);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * queryDim);
            FlashAttention.causalPrefill(
                    Views.fromFloatArray(memory, q),
                    out,
                    Views.fromFloatArray(memory, k),
                    Views.fromFloatArray(memory, v),
                    HEADS,
                    0,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    KV_MUL,
                    scale);

            for (int t = 0; t < seqLen; t++) {
                for (int h = 0; h < HEADS; h++) {
                    int qAt = t * queryDim + h * headSize, kvHead = (h / KV_MUL) * headSize;
                    double[] weights = new double[t + 1];
                    double max = Double.NEGATIVE_INFINITY, sum = 0;
                    for (int j = 0; j <= t; j++) {
                        double dot = 0;
                        for (int d = 0; d < headSize; d++)
                            dot += (double) q[qAt + d] * k[j * kvDim + kvHead + d];
                        weights[j] = dot * scale;
                        max = Math.max(max, weights[j]);
                    }
                    for (int j = 0; j <= t; j++) sum += weights[j] = Math.exp(weights[j] - max);
                    for (int d = 0; d < headSize; d++) {
                        double expected = 0;
                        for (int j = 0; j <= t; j++)
                            expected += weights[j] / sum * v[j * kvDim + kvHead + d];
                        assertEquals(
                                expected,
                                Views.getFloat(out, qAt + d, "out"),
                                1e-5,
                                "head size " + headSize + ", token " + t + ", head " + h);
                    }
                }
            }
        }
    }

    @Test
    void relativeBiasAndPerQuerySinksMatchTheirDefinition() {
        // long enough for several key blocks and a partitioned decode; extent below and above the
        // window, so both the bias reach and the window bound the biased keys
        int length = 600, extent = 40;
        float scale = 1f / 8f;
        float[] q = randomFloats(length * QUERY_DIM, 31);
        float[] k = randomFloats(length * KV_DIM, 32);
        float[] v = randomFloats(length * KV_DIM, 33);
        float[] bias = randomFloats(length * HEADS * extent, 34);
        float[] sinks = randomFloats(length * HEADS, 35);
        MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);
        MemoryView<MemorySegment> kView = Views.fromFloatArray(memory, k);
        MemoryView<MemorySegment> vView = Views.fromFloatArray(memory, v);
        MemoryView<MemorySegment> biasView = Views.fromFloatArray(memory, bias);
        MemoryView<MemorySegment> sinksView = Views.fromFloatArray(memory, sinks);
        MemoryView<MemorySegment> empty = Views.allocateF32(memory, 1);

        for (int window : new int[] {0, 24, 128}) {
            float[] expected = new float[length * QUERY_DIM];
            for (int i = 0; i < length; i++)
                for (int h = 0; h < HEADS; h++) {
                    int from = window > 0 ? Math.max(0, i - window + 1) : 0;
                    double[] score = new double[i + 1];
                    double total = Math.exp(sinks[i * HEADS + h]);
                    for (int j = from; j <= i; j++) {
                        double dot = 0;
                        for (int d = 0; d < HEAD_SIZE; d++)
                            dot +=
                                    q[i * QUERY_DIM + h * HEAD_SIZE + d]
                                            * k[j * KV_DIM + (h / KV_MUL) * HEAD_SIZE + d];
                        score[j] = scale * dot;
                        if (i - j < extent) score[j] += bias[(i * HEADS + h) * extent + i - j];
                        total += Math.exp(score[j]);
                    }
                    for (int j = from; j <= i; j++)
                        for (int d = 0; d < HEAD_SIZE; d++)
                            expected[i * QUERY_DIM + h * HEAD_SIZE + d] +=
                                    (float)
                                            (Math.exp(score[j])
                                                    / total
                                                    * v[j * KV_DIM + (h / KV_MUL) * HEAD_SIZE + d]);
                }

            MemoryView<MemorySegment> out = Views.allocateF32(memory, length * QUERY_DIM);
            FlashAttention.relativePrefill(
                    qView, out, empty, empty, kView, vView, HEADS, 0, length, HEAD_SIZE, KV_DIM,
                    QUERY_DIM, KV_DIM, KV_MUL, scale, window, 0, sinksView, biasView, extent);
            assertClose(expected, 0, out, length * QUERY_DIM);

            // the last position as a decode step over the same keys, now the cache
            int last = length - 1;
            MemoryView<MemorySegment> step = Views.allocateF32(memory, QUERY_DIM);
            FlashAttention.flashDecode(
                    slice(qView, (long) last * QUERY_DIM, QUERY_DIM),
                    step,
                    kView,
                    vView,
                    null,
                    null,
                    HEADS,
                    last,
                    window > 0 ? last - window + 1 : 0,
                    HEAD_SIZE,
                    KV_DIM,
                    KV_MUL,
                    scale,
                    0,
                    slice(sinksView, (long) last * HEADS, HEADS),
                    slice(biasView, (long) last * HEADS * extent, HEADS * extent),
                    extent,
                    new FlashAttention.DecodeScratch(memory));
            assertClose(expected, last * QUERY_DIM, step, QUERY_DIM);
        }
    }

    private static void assertClose(
            float[] expected, int from, MemoryView<MemorySegment> actual, int count) {
        for (int i = 0; i < count; i++)
            assertEquals(
                    expected[from + i], Views.getFloat(actual, i, "actual"), 1e-5f, "element " + i);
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

    private static void prefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cacheK,
            MemoryView<MemorySegment> cacheV,
            MemoryView<MemorySegment> batchK,
            MemoryView<MemorySegment> batchV,
            int start,
            int length) {
        FlashAttention.slidingWindowPrefill(
                q, out, cacheK, cacheV, batchK, batchV, HEADS, start, length, HEAD_SIZE, KV_DIM,
                QUERY_DIM, KV_DIM, KV_MUL, 1f / 8f, 0, 0, null);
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

    @Test
    void heapBackedKvViewsAreRefusedNotDereferenced() {
        assumeTrue(Segments.absoluteAddressing());
        int seqLen = 4;
        MemoryView<MemorySegment> q = randomF32(seqLen * QUERY_DIM, 51);
        MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * QUERY_DIM);
        MemoryView<MemorySegment> nativeKv = randomF32(seqLen * KV_DIM, 52);
        MemoryView<MemorySegment> heapK =
                Views.wrap(
                        MemorySegment.ofArray(new float[seqLen * KV_DIM]),
                        DataType.FP32,
                        Shape.flat(seqLen * KV_DIM));
        MemoryView<MemorySegment> heapV16 =
                Views.wrap(
                        MemorySegment.ofArray(new short[seqLen * KV_DIM]),
                        DataType.FP16,
                        Shape.flat(seqLen * KV_DIM));

        assertThrows(
                IllegalArgumentException.class,
                () ->
                        FlashAttention.causalPrefill(
                                q, out, heapK, nativeKv, HEADS, 0, seqLen, HEAD_SIZE, KV_DIM,
                                QUERY_DIM, KV_MUL, 1f / 8f));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        FlashAttention.bidirectionalPrefill(
                                q, out, nativeKv, heapV16, HEADS, seqLen, HEAD_SIZE, KV_DIM,
                                QUERY_DIM, KV_MUL, 1f / 8f));
    }

    @Test
    void softmaxRowsValidatesDtypeAndLiveness() {
        MemoryView<MemorySegment> fp16 = Views.allocateF16(memory, 16);
        assertThrows(
                IllegalArgumentException.class, () -> FlashAttention.softmaxRows(fp16, 4, 4, 1f));

        Arena closed = Arena.ofShared();
        MemoryView<MemorySegment> closedScores =
                Views.allocateF32(MemoryAllocators.ofArena(closed), 16);
        closed.close();
        assertThrows(
                IllegalStateException.class,
                () -> FlashAttention.softmaxRows(closedScores, 4, 4, 1f));
    }

    @Test
    void softmaxRowsMatchesDoublePrecisionOracle() {
        int rows = 5, cols = 37;
        float scale = 0.25f;
        float[] src = randomFloats(rows * cols, 81);
        MemoryView<MemorySegment> scores = Views.fromFloatArray(memory, src);
        FlashAttention.softmaxRows(scores, rows, cols, scale);
        for (int r = 0; r < rows; r++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int c = 0; c < cols; c++) max = Math.max(max, src[r * cols + c] * scale);
            double sum = 0;
            double[] exp = new double[cols];
            for (int c = 0; c < cols; c++)
                sum += exp[c] = Math.exp(src[r * cols + c] * scale - max);
            for (int c = 0; c < cols; c++) {
                assertEquals(
                        exp[c] / sum,
                        Views.getFloat(scores, (long) r * cols + c, "scores"),
                        1e-5,
                        "row " + r + " col " + c);
            }
        }
    }

    @Test
    void slidingWindowPrefillWithRingMaskSinksAndBidirMatchesOracle() {
        int window = 16, ringMask = window - 1;
        int startPos = 21, seqLen = 13, total = startPos + seqLen;
        float scale = 1f / 8f;
        float[] q = randomFloats(seqLen * QUERY_DIM, 91);
        float[] fullK = randomFloats(total * KV_DIM, 92);
        float[] fullV = randomFloats(total * KV_DIM, 93);
        float[] sinkVals = {0.3f, -0.5f, 1.2f, 0.0f};
        MemoryView<MemorySegment> ringK = Views.allocateF32(memory, window * KV_DIM);
        MemoryView<MemorySegment> ringV = Views.allocateF32(memory, window * KV_DIM);
        // populate ring with the most recent `window` prefix positions [startPos - window,
        // startPos)
        for (int p = startPos - window; p < startPos; p++) {
            int slot = p & ringMask;
            for (int i = 0; i < KV_DIM; i++) {
                setFloat(ringK, slot * KV_DIM + i, fullK[p * KV_DIM + i]);
                setFloat(ringV, slot * KV_DIM + i, fullV[p * KV_DIM + i]);
            }
        }
        float[] bK = new float[seqLen * KV_DIM];
        float[] bV = new float[seqLen * KV_DIM];
        System.arraycopy(fullK, startPos * KV_DIM, bK, 0, bK.length);
        System.arraycopy(fullV, startPos * KV_DIM, bV, 0, bV.length);
        MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);
        MemoryView<MemorySegment> bKView = Views.fromFloatArray(memory, bK);
        MemoryView<MemorySegment> bVView = Views.fromFloatArray(memory, bV);
        MemoryView<MemorySegment> sinksView = Views.fromFloatArray(memory, sinkVals);

        for (boolean bidir : new boolean[] {false, true}) {
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen * QUERY_DIM);
            FlashAttention.slidingWindowPrefill(
                    qView, out, ringK, ringV, bKView, bVView, HEADS, startPos, seqLen, HEAD_SIZE,
                    KV_DIM, QUERY_DIM, KV_DIM, KV_MUL, scale, window, ringMask, sinksView, bidir);
            for (int t = 0; t < seqLen; t++) {
                int pos = startPos + t;
                int kEnd = bidir ? total - 1 : pos;
                int kStart = Math.max(0, pos - window + 1);
                for (int h = 0; h < HEADS; h++) {
                    assertAttentionHead(
                            q,
                            t * QUERY_DIM + h * HEAD_SIZE,
                            fullK,
                            fullV,
                            (h / KV_MUL) * HEAD_SIZE,
                            kStart,
                            kEnd,
                            scale,
                            sinkVals[h],
                            out,
                            t * QUERY_DIM + h * HEAD_SIZE,
                            "bidir=" + bidir + " t=" + t + " h=" + h);
                }
            }
        }
    }

    @Test
    void flashDecodeSingleAndMultiPartitionF32AndF16WithRingAndSinksMatchesOracle() {
        float scale = 1f / 8f;
        float[] sinkVals = {0.4f, -0.2f, 0.9f, -1.1f};
        MemoryView<MemorySegment> sinksView = Views.fromFloatArray(memory, sinkVals);
        FlashAttention.DecodeScratch scratch = new FlashAttention.DecodeScratch(memory);

        int[] positions = {37, RuntimeFlags.DECODE_BLOCK_SIZE * 2 + 19};
        for (int pos : positions) {
            int total = pos + 1;
            float[] q = randomFloats(QUERY_DIM, 101 + pos);
            float[] fullK = randomFloats(total * KV_DIM, 102 + pos);
            float[] fullV = randomFloats(total * KV_DIM, 103 + pos);
            MemoryView<MemorySegment> qView = Views.fromFloatArray(memory, q);

            // Linear cache (F32 and F16), current token passed via bK/bV, with sinks
            MemoryView<MemorySegment> k32 = Views.fromFloatArray(memory, fullK);
            MemoryView<MemorySegment> v32 = Views.fromFloatArray(memory, fullV);
            MemoryView<MemorySegment> k16 = Views.allocateF16(memory, total * KV_DIM);
            MemoryView<MemorySegment> v16 = Views.allocateF16(memory, total * KV_DIM);
            MemoryView<MemorySegment> k16W = Views.allocateF32(memory, total * KV_DIM);
            MemoryView<MemorySegment> v16W = Views.allocateF32(memory, total * KV_DIM);
            for (int i = 0; i < total * KV_DIM; i++) {
                roundToF16(k32, i, k16, k16W, i);
                roundToF16(v32, i, v16, v16W, i);
            }
            MemoryView<MemorySegment> curK = slice(k32, (long) pos * KV_DIM, KV_DIM);
            MemoryView<MemorySegment> curV = slice(v32, (long) pos * KV_DIM, KV_DIM);
            MemoryView<MemorySegment> out32 = Views.allocateF32(memory, QUERY_DIM);
            MemoryView<MemorySegment> out16 = Views.allocateF32(memory, QUERY_DIM);

            FlashAttention.flashDecode(
                    qView, out32, k32, v32, curK, curV, HEADS, pos, 0, HEAD_SIZE, KV_DIM, KV_MUL,
                    scale, 0, sinksView, scratch);
            FlashAttention.flashDecode(
                    qView, out16, k16, v16, null, null, HEADS, pos, 0, HEAD_SIZE, KV_DIM, KV_MUL,
                    scale, 0, sinksView, scratch);

            for (int h = 0; h < HEADS; h++) {
                assertAttentionHead(
                        q,
                        h * HEAD_SIZE,
                        fullK,
                        fullV,
                        (h / KV_MUL) * HEAD_SIZE,
                        0,
                        pos,
                        scale,
                        sinkVals[h],
                        out32,
                        h * HEAD_SIZE,
                        "decodeF32 pos=" + pos + " h=" + h);
            }
            // Compare F16 decode against widened-F16 F32 decode
            MemoryView<MemorySegment> out16Ref = Views.allocateF32(memory, QUERY_DIM);
            FlashAttention.flashDecode(
                    qView, out16Ref, k16W, v16W, null, null, HEADS, pos, 0, HEAD_SIZE, KV_DIM,
                    KV_MUL, scale, 0, sinksView, scratch);
            assertClose(out16Ref, out16);

            // Ring-masked SWA decode with window > DECODE_BLOCK_SIZE for multi-partition case
            int window = pos < 64 ? 32 : 512;
            int ringMask = window - 1;
            int attStart = Math.max(0, pos - window + 1);
            MemoryView<MemorySegment> ringK = Views.allocateF32(memory, window * KV_DIM);
            MemoryView<MemorySegment> ringV = Views.allocateF32(memory, window * KV_DIM);
            for (int p = attStart; p <= pos; p++) {
                int slot = p & ringMask;
                for (int i = 0; i < KV_DIM; i++) {
                    setFloat(ringK, slot * KV_DIM + i, fullK[p * KV_DIM + i]);
                    setFloat(ringV, slot * KV_DIM + i, fullV[p * KV_DIM + i]);
                }
            }
            MemoryView<MemorySegment> outRing = Views.allocateF32(memory, QUERY_DIM);
            FlashAttention.flashDecode(
                    qView, outRing, ringK, ringV, null, null, HEADS, pos, attStart, HEAD_SIZE,
                    KV_DIM, KV_MUL, scale, ringMask, sinksView, scratch);
            for (int h = 0; h < HEADS; h++) {
                assertAttentionHead(
                        q,
                        h * HEAD_SIZE,
                        fullK,
                        fullV,
                        (h / KV_MUL) * HEAD_SIZE,
                        attStart,
                        pos,
                        scale,
                        sinkVals[h],
                        outRing,
                        h * HEAD_SIZE,
                        "decodeRing pos=" + pos + " h=" + h);
            }
        }
    }

    private static void assertAttentionHead(
            float[] q,
            int qAt,
            float[] k,
            float[] v,
            int kvHead,
            int kStart,
            int kEnd,
            float scale,
            float sink,
            MemoryView<MemorySegment> actual,
            int outAt,
            String label) {
        int count = kEnd - kStart + 1;
        double[] w = new double[count];
        double max = sink;
        for (int idx = 0; idx < count; idx++) {
            int j = kStart + idx;
            double dot = 0;
            for (int d = 0; d < HEAD_SIZE; d++)
                dot += (double) q[qAt + d] * k[j * KV_DIM + kvHead + d];
            w[idx] = dot * scale;
            max = Math.max(max, w[idx]);
        }
        double sum = Math.exp(sink - max);
        for (int idx = 0; idx < count; idx++) sum += w[idx] = Math.exp(w[idx] - max);
        for (int d = 0; d < HEAD_SIZE; d++) {
            double expected = 0;
            for (int idx = 0; idx < count; idx++) {
                int j = kStart + idx;
                expected += w[idx] / sum * v[j * KV_DIM + kvHead + d];
            }
            assertEquals(
                    expected, Views.getFloat(actual, outAt + d, "out"), 1e-5, label + " d=" + d);
        }
    }
}

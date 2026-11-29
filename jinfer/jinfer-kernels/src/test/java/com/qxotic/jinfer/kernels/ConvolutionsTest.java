package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.Random;
import jdk.incubator.vector.FloatVector;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** Direct contracts for the stateful causal convolution used by recurrent models. */
class ConvolutionsTest {

    private final Arena arena = Arena.ofAuto();

    @Test
    void statefulCausalDepthwiseSiluMatchesScalarOracle() {
        float[] input = {1, 2, 3, 4, 5, 6};
        float[] taps = {0.5f, -1, 2, -0.25f, 0.75f, 1.5f};
        float[] initial = {-2, -1, 0.25f, 0.5f};
        float[] expected = new float[input.length];
        int rows = 3, channels = 2, kernel = 3, hist = 2;
        for (int row = 0; row < rows; row++) {
            for (int c = 0; c < channels; c++) {
                float sum = 0;
                for (int k = 0; k < kernel; k++) {
                    int pos = row - hist + k;
                    sum +=
                            taps[c * kernel + k]
                                    * (pos < 0
                                            ? initial[(pos + hist) * channels + c]
                                            : input[pos * channels + c]);
                }
                expected[row * channels + c] = (float) (sum / (1 + Math.exp(-sum)));
            }
        }
        MemorySegment in = arena.allocate(4L * input.length, 64);
        MemorySegment w = arena.allocate(4L * taps.length, 64);
        in.copyFrom(MemorySegment.ofArray(input));
        w.copyFrom(MemorySegment.ofArray(taps));
        MemorySegment state = arena.allocate(4L * initial.length, 64), out = arena.allocate(24, 64);
        state.copyFrom(MemorySegment.ofArray(initial));
        Convolutions.causalDepthwiseSilu(
                Oracles.f32View(in, input.length),
                Oracles.f32View(w, taps.length),
                Oracles.f32View(state, initial.length),
                Oracles.f32View(out, input.length),
                rows,
                channels,
                kernel);
        assertArrayEquals(expected, out.toArray(ValueLayout.JAVA_FLOAT), 1e-6f);
        assertArrayEquals(new float[] {3, 4, 5, 6}, state.toArray(ValueLayout.JAVA_FLOAT));
    }

    /** The biased form, wide enough for the vector lanes and a scalar tail (37 channels). */
    @ParameterizedTest(name = "bias={0}")
    @CsvSource({"true", "false"})
    void wideCausalDepthwiseSiluMatchesScalarOracle(boolean biased) {
        int rows = 5, channels = 37, kernel = 4, hist = kernel - 1;
        Random rnd = new Random(7);
        float[] input = new float[rows * channels], taps = new float[channels * kernel];
        float[] initial = new float[hist * channels], bias = new float[channels];
        for (int i = 0; i < input.length; i++) input[i] = rnd.nextFloat() * 2 - 1;
        for (int i = 0; i < taps.length; i++) taps[i] = rnd.nextFloat() * 2 - 1;
        for (int i = 0; i < initial.length; i++) initial[i] = rnd.nextFloat() * 2 - 1;
        for (int i = 0; i < bias.length; i++) bias[i] = biased ? rnd.nextFloat() * 2 - 1 : 0;
        float[] expected = new float[input.length];
        for (int row = 0; row < rows; row++)
            for (int c = 0; c < channels; c++) {
                float sum = bias[c];
                for (int k = 0; k < kernel; k++) {
                    int pos = row - hist + k;
                    sum +=
                            taps[c * kernel + k]
                                    * (pos < 0
                                            ? initial[(pos + hist) * channels + c]
                                            : input[pos * channels + c]);
                }
                expected[row * channels + c] = (float) (sum / (1 + Math.exp(-sum)));
            }
        MemorySegment in = arena.allocate(4L * input.length, 64);
        MemorySegment w = arena.allocate(4L * taps.length, 64);
        MemorySegment b = arena.allocate(4L * bias.length, 64);
        MemorySegment state = arena.allocate(4L * initial.length, 64);
        MemorySegment out = arena.allocate(4L * input.length, 64);
        in.copyFrom(MemorySegment.ofArray(input));
        w.copyFrom(MemorySegment.ofArray(taps));
        b.copyFrom(MemorySegment.ofArray(bias));
        state.copyFrom(MemorySegment.ofArray(initial));
        Convolutions.causalDepthwiseSilu(
                Oracles.f32View(in, input.length),
                Oracles.f32View(w, taps.length),
                biased ? Oracles.f32View(b, bias.length) : null,
                Oracles.f32View(state, initial.length),
                Oracles.f32View(out, input.length),
                rows,
                channels,
                kernel);
        // the vector lanes use the shared tanh-based sigmoid, within ~1e-5 of 1/(1+e^-x)
        assertArrayEquals(expected, out.toArray(ValueLayout.JAVA_FLOAT), 1e-4f);
        float[] rolled = Arrays.copyOfRange(input, (rows - hist) * channels, rows * channels);
        assertArrayEquals(rolled, state.toArray(ValueLayout.JAVA_FLOAT));
    }

    /**
     * {@link Convolutions#conv1dRows} against a scalar reference, over shapes that reach every
     * path: full 4-channel groups and a partial group, the branch-free interior at each register
     * tile ({@code -Djinfer.convTile}, see {@link KernelSelectionTest}), both edges, dilation, an
     * even kernel (asymmetric "same" padding) and a time axis shorter than one tile span.
     */
    @ParameterizedTest(name = "in={0} out={1} time={2} kernel={3} dilation={4}")
    @CsvSource({
        "3, 8, 300, 5, 1",
        "3, 8, 300, 5, 2",
        "2, 9, 257, 11, 1",
        "2, 4, 300, 4, 1",
        "2, 4, 300, 4, 3",
        "1, 4, 7, 3, 1",
        "5, 1, 130, 1, 1",
    })
    void conv1dRowsMatchesScalarOracle(
            int inChannels, int outChannels, int time, int kernel, int dilation) {
        Random rnd = new Random(31L * inChannels + 7L * outChannels + time + kernel + dilation);
        float[] input = new float[inChannels * time];
        float[] taps = new float[outChannels * inChannels * kernel];
        float[] bias = new float[outChannels];
        for (int i = 0; i < input.length; i++) input[i] = rnd.nextFloat() * 2 - 1;
        for (int i = 0; i < taps.length; i++) taps[i] = rnd.nextFloat() * 2 - 1;
        for (int i = 0; i < bias.length; i++) bias[i] = rnd.nextFloat() * 2 - 1;

        int pad = ((kernel - 1) * dilation) / 2;
        float[] expected = new float[outChannels * time];
        for (int oc = 0; oc < outChannels; oc++) {
            for (int t = 0; t < time; t++) {
                double sum = bias[oc];
                for (int ic = 0; ic < inChannels; ic++) {
                    for (int k = 0; k < kernel; k++) {
                        int pos = t + k * dilation - pad;
                        if (pos < 0 || pos >= time) continue;
                        sum += taps[(oc * inChannels + ic) * kernel + k] * input[ic * time + pos];
                    }
                }
                expected[oc * time + t] = (float) sum;
            }
        }

        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> in = Views.allocateF32(memory, inChannels, time);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, outChannels, time);
            MemoryView<MemorySegment> biasView = Views.allocateF32(memory, outChannels);
            Views.copyFromArray(in, 0, input, 0, input.length, "in");
            Views.copyFromArray(biasView, 0, bias, 0, bias.length, "bias");
            Convolutions.conv1dRows(
                    in, inChannels, out, outChannels, time, kernel, dilation, taps, biasView);
            float[] actual = Views.toFloatArray(out, "out");
            for (int i = 0; i < expected.length; i++) {
                assertEquals(
                        expected[i],
                        actual[i],
                        1e-4f,
                        "channel "
                                + i / time
                                + " sample "
                                + i % time
                                + " (tile "
                                + Convolutions.tileCode()
                                + ")");
            }
        }
    }

    @Test
    void biasedStatefulCausalDepthwiseSiluMatchesScalarOracle() {
        int rows = 3, channels = 2, kernel = 3;
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> input =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), rows, channels);
            MemoryView<MemorySegment> taps =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), channels, kernel);
            MemoryView<MemorySegment> bias =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), channels);
            MemoryView<MemorySegment> history =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), kernel - 1, channels);
            MemoryView<MemorySegment> output =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), rows, channels);
            Views.copyFromArray(input, 0, new float[] {1, 2, 3, 4, 5, 6}, 0, 6, "input");
            Views.copyFromArray(taps, 0, new float[] {.1f, .2f, .3f, -.2f, .4f, .1f}, 0, 6, "taps");
            Views.copyFromArray(bias, 0, new float[] {.5f, -.25f}, 0, 2, "bias");
            Views.copyFromArray(history, 0, new float[] {-1, -2, -.5f, -1.5f}, 0, 4, "history");
            float[] oldHistory = Views.toFloatArray(history, "history");
            float[] values = Views.toFloatArray(input, "input");
            float[] weights = Views.toFloatArray(taps, "taps");
            float[] biases = Views.toFloatArray(bias, "bias");
            Convolutions.causalDepthwiseSilu(
                    input, taps, bias, history, output, rows, channels, kernel);
            for (int row = 0; row < rows; row++)
                for (int channel = 0; channel < channels; channel++) {
                    float sum = biases[channel];
                    for (int k = 0; k < kernel; k++) {
                        int pos = row - kernel + 1 + k;
                        float value =
                                pos < 0
                                        ? oldHistory[(pos + kernel - 1) * channels + channel]
                                        : values[pos * channels + channel];
                        sum += weights[channel * kernel + k] * value;
                    }
                    assertEquals(
                            Activations.silu(sum),
                            Views.getFloat(output, row * channels + channel, "output"));
                }
        }
    }

    /**
     * Many channels split into bands, chunks shorter and longer than the history, bit for bit: the
     * vector SiLU below the row's last whole vector, the scalar one past it, whatever the bands.
     */
    @ParameterizedTest
    @CsvSource({"1, 37, 4", "2, 37, 4", "9, 37, 4", "5, 1, 3"})
    void causalDepthwiseSiluBandsMatchThePerChannelOracle(int rows, int channels, int kernel) {
        int hist = kernel - 1;
        Random random = new Random(rows * 31L + channels);
        float[] input = new float[rows * channels], taps = new float[channels * kernel];
        float[] initial = new float[hist * channels];
        for (float[] a : new float[][] {input, taps, initial})
            for (int i = 0; i < a.length; i++) a[i] = random.nextFloat() * 2 - 1;
        float[] expected = new float[rows * channels], all = new float[(hist + rows) * channels];
        System.arraycopy(initial, 0, all, 0, initial.length);
        System.arraycopy(input, 0, all, initial.length, input.length);
        int vectorEnd = Segments.USE_VECTOR_API ? Segments.F_SPECIES.loopBound(channels) : 0;
        for (int row = 0; row < rows; row++)
            for (int c = 0; c < channels; c++) {
                float sum = 0;
                for (int k = 0; k < kernel; k++)
                    sum += taps[c * kernel + k] * all[(row + k) * channels + c];
                expected[row * channels + c] =
                        c < vectorEnd
                                ? Ops.siluVec(FloatVector.broadcast(Segments.F_SPECIES, sum))
                                        .lane(0)
                                : Activations.silu(sum);
            }
        MemorySegment in = arena.allocate(4L * input.length, 64);
        MemorySegment w = arena.allocate(4L * taps.length, 64);
        MemorySegment state = arena.allocate(4L * initial.length, 64);
        MemorySegment out = arena.allocate(4L * input.length, 64);
        in.copyFrom(MemorySegment.ofArray(input));
        w.copyFrom(MemorySegment.ofArray(taps));
        state.copyFrom(MemorySegment.ofArray(initial));
        Convolutions.causalDepthwiseSilu(
                Oracles.f32View(in, input.length),
                Oracles.f32View(w, taps.length),
                Oracles.f32View(state, initial.length),
                Oracles.f32View(out, input.length),
                rows,
                channels,
                kernel);
        assertArrayEquals(expected, out.toArray(ValueLayout.JAVA_FLOAT));
        assertArrayEquals(
                Arrays.copyOfRange(all, rows * channels, all.length),
                state.toArray(ValueLayout.JAVA_FLOAT));
    }

    @Test
    void unbiasedCausalDepthwiseSiluDoesNotLeakBiasFromPriorBiasedCall() {
        int rows = 4, channels = 64, kernel = 4, hist = kernel - 1;
        float[] input = new float[rows * channels];
        float[] taps = new float[channels * kernel];
        float[] bias = new float[channels];
        Arrays.fill(input, 0.25f);
        Arrays.fill(taps, 0.5f);
        Arrays.fill(bias, 50f);
        try (Arena arena = Arena.ofShared()) {
            var mem = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> inV = Views.allocateF32(mem, rows, channels);
            MemoryView<MemorySegment> wV = Views.allocateF32(mem, channels, kernel);
            MemoryView<MemorySegment> bV = Views.allocateF32(mem, channels);
            MemoryView<MemorySegment> st1 = Views.allocateF32(mem, hist, channels);
            MemoryView<MemorySegment> st2 = Views.allocateF32(mem, hist, channels);
            MemoryView<MemorySegment> outBiased = Views.allocateF32(mem, rows, channels);
            MemoryView<MemorySegment> outUnbiased = Views.allocateF32(mem, rows, channels);
            Views.copyFromArray(inV, 0, input, 0, input.length, "in");
            Views.copyFromArray(wV, 0, taps, 0, taps.length, "w");
            Views.copyFromArray(bV, 0, bias, 0, bias.length, "b");

            // Prime SlotScratch with large bias values on all worker slots.
            Convolutions.causalDepthwiseSilu(inV, wV, bV, st1, outBiased, rows, channels, kernel);
            // Follow immediately with bias == null: reused SlotScratch must zero the bias row.
            Convolutions.causalDepthwiseSilu(
                    inV, wV, null, st2, outUnbiased, rows, channels, kernel);

            float[] got = Views.toFloatArray(outUnbiased, "outUnbiased");
            for (int row = 0; row < rows; row++) {
                float expectedSum = Math.min(row + 1, kernel) * 0.25f * 0.5f;
                float expected = Activations.silu(expectedSum);
                for (int c = 0; c < channels; c++) {
                    assertEquals(
                            expected,
                            got[row * channels + c],
                            1e-4f,
                            "stale bias leaked at row=" + row + " ch=" + c);
                }
            }
        }
    }

    /**
     * The banded scan (one band per participant) equals a plain per-position scan, state included.
     */
    @ParameterizedTest
    @CsvSource({"7, 3", "7, 4", "5, 2", "1, 3", "2, 3"})
    void shortConvScanBandsMatchTheSequentialScan(int seqLen, int dConv) {
        int dim = 200, parts = 3, hist = dConv - 1;
        Random random = new Random(11);
        float[] kernel = new float[dim * dConv],
                state0 = new float[hist * dim],
                packed0 = new float[seqLen * parts * dim];
        for (int i = 0; i < kernel.length; i++) kernel[i] = random.nextFloat() - 0.5f;
        for (int i = 0; i < state0.length; i++) state0[i] = random.nextFloat() - 0.5f;
        for (int i = 0; i < packed0.length; i++) packed0[i] = random.nextFloat() - 0.5f;
        // reference: the scan written out per position
        float[] state = state0.clone(),
                packed = packed0.clone(),
                expected = new float[seqLen * dim];
        for (int s = 0; s < seqLen; s++)
            for (int c = 0; c < dim; c++) {
                int off = s * parts * dim;
                float bx = packed[off + c] * packed[off + 2 * dim + c];
                float sum = 0f;
                for (int k = 0; k < hist; k++) sum += state[k * dim + c] * kernel[c * dConv + k];
                sum += bx * kernel[c * dConv + hist];
                expected[s * dim + c] = packed[off + dim + c] * sum;
                for (int k = 0; k + 1 < hist; k++) state[k * dim + c] = state[(k + 1) * dim + c];
                state[(hist - 1) * dim + c] = bx;
            }
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> k = Views.allocateF32(memory, dim, dConv);
            MemoryView<MemorySegment> st = Views.allocateF32(memory, hist, dim);
            MemoryView<MemorySegment> p = Views.allocateF32(memory, seqLen, parts * dim);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, seqLen, dim);
            Views.copyFromArray(k, 0, kernel, 0, kernel.length, "kernel");
            Views.copyFromArray(st, 0, state0, 0, state0.length, "state");
            Views.copyFromArray(p, 0, packed0, 0, packed0.length, "packed");
            Convolutions.shortConvScan(k, st, p, out, seqLen, dim, dConv, parts);
            assertArrayEquals(expected, Views.toFloatArray(out, "out"));
            assertArrayEquals(state, Views.toFloatArray(st, "state"));
        }
    }

    /**
     * A scan over a batch's last rows, started from the history before the batch instead of the
     * rows just before them, is exact from row {@code dConv - 1} on, final state included, and not
     * before: why a last-row prefill carries {@code dConv - 1} more rows per trailing conv layer.
     */
    @ParameterizedTest
    @CsvSource({"3, 40, 5", "7, 40, 9"})
    void aScanFromStaleHistoryIsExactFromRowDConvMinusOne(int dConv, int seqLen, int tail) {
        int dim = 64, parts = 3, hist = dConv - 1;
        Random random = new Random(5);
        float[] kernel = new float[dim * dConv],
                history = new float[hist * dim],
                packed = new float[seqLen * parts * dim];
        for (float[] a : new float[][] {kernel, history, packed})
            for (int i = 0; i < a.length; i++) a[i] = random.nextFloat() - 0.5f;
        float[][] full = scan(kernel, history, packed, seqLen, dim, dConv);
        float[] suffix = Arrays.copyOfRange(packed, (seqLen - tail) * parts * dim, packed.length);
        float[][] stale = scan(kernel, history, suffix, tail, dim, dConv);
        assertArrayEquals(full[1], stale[1], "final state");
        for (int r = 0; r < tail; r++) {
            int at = (seqLen - tail + r) * dim;
            float[] want = Arrays.copyOfRange(full[0], at, at + dim);
            float[] got = Arrays.copyOfRange(stale[0], r * dim, r * dim + dim);
            if (r >= hist) assertArrayEquals(want, got, "row " + r);
            else assertFalse(Arrays.equals(want, got), "row " + r + " reads the stale history");
        }
    }

    /** {@code {out, final state}} of one scan over copies of the inputs. */
    private static float[][] scan(
            float[] kernel, float[] history, float[] packed, int rows, int dim, int dConv) {
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> k = Views.fromFloatArray(memory, kernel);
            MemoryView<MemorySegment> st = Views.fromFloatArray(memory, history);
            MemoryView<MemorySegment> p = Views.fromFloatArray(memory, packed);
            MemoryView<MemorySegment> out = Views.allocateF32(memory, rows, dim);
            Convolutions.shortConvScan(k, st, p, out, rows, dim, dConv, 3);
            return new float[][] {Views.toFloatArray(out, "out"), Views.toFloatArray(st, "state")};
        }
    }
}

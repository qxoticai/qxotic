package com.qxotic.jinfer.kernels;

import static com.qxotic.jinfer.Segments.F_SPECIES;
import static com.qxotic.jinfer.Segments.USE_VECTOR_API;
import static com.qxotic.jinfer.Segments.readFloat;
import static com.qxotic.jinfer.Segments.writeFloat;

import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Segments;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import jdk.incubator.vector.FloatVector;

/** Convolution kernels over dense FP32 views. */
public final class Convolutions {
    private Convolutions() {}

    private static final ByteOrder LE = ByteOrder.LITTLE_ENDIAN;

    /**
     * Per-participant tap transpose scratch, sized by the running host's thread count at runtime
     * (registered under {@code --initialize-at-run-time} in {@code native-image.properties} so
     * {@link Convolutions} itself stays build-time initialized).
     */
    private static final class SlotScratch {
        static final float[][] TAPS = new float[Parallel.threads()][];

        static float[] taps(int slot, int needed) {
            float[] buf = TAPS[slot];
            if (buf == null || buf.length < needed) {
                TAPS[slot] = buf = new float[needed];
            }
            return buf;
        }
    }

    /**
     * Time samples per unit of work. Only parallel granularity now that a unit writes its output
     * once; the inputs a single vector step touches are a few KB, so they stay in L1 regardless.
     */
    private static final int TILE = 4096;

    /**
     * 3x3 stride-2, pad-1 convolution over channel-major {@code [channel][time][frequency]} data.
     * Taps are {@code [outChannel][inChannel][3][3]}; output dimensions are ceilings of halves.
     * Input and output must not alias.
     */
    public static void conv2dStride2Pad1(
            MemoryView<MemorySegment> in,
            int timeIn,
            int frequencyIn,
            int inChannels,
            float[] taps,
            int outChannels,
            MemoryView<MemorySegment> out) {
        Raw x = Raw.f32(in, "in");
        Raw y = Raw.f32(out, "out");
        int timeOut = (timeIn - 1) / 2 + 1;
        int frequencyOut = (frequencyIn - 1) / 2 + 1;
        try {
            Parallel.forLoop(
                    0,
                    outChannels,
                    oc -> {
                        for (int ot = 0; ot < timeOut; ot++) {
                            for (int of = 0; of < frequencyOut; of++) {
                                float sum = 0f;
                                for (int ic = 0; ic < inChannels; ic++) {
                                    int tapBase = (oc * inChannels + ic) * 9;
                                    for (int ky = 0; ky < 3; ky++) {
                                        int it = 2 * ot - 1 + ky;
                                        if (it < 0 || it >= timeIn) continue;
                                        for (int kx = 0; kx < 3; kx++) {
                                            int inf = 2 * of - 1 + kx;
                                            if (inf < 0 || inf >= frequencyIn) continue;
                                            sum +=
                                                    taps[tapBase + ky * 3 + kx]
                                                            * readFloat(
                                                                    x.vseg(),
                                                                    x.vbase()
                                                                            + ((long) ic
                                                                                                    * timeIn
                                                                                                    * frequencyIn
                                                                                            + (long)
                                                                                                            it
                                                                                                    * frequencyIn
                                                                                            + inf)
                                                                                    * Float.BYTES);
                                        }
                                    }
                                }
                                writeFloat(
                                        y.vseg(),
                                        y.vbase()
                                                + ((long) oc * timeOut * frequencyOut
                                                                + (long) ot * frequencyOut
                                                                + of)
                                                        * Float.BYTES,
                                        sum);
                            }
                        }
                    });
        } finally {
            Reference.reachabilityFence(in);
            Reference.reachabilityFence(out);
        }
    }

    /**
     * Left-padded depthwise convolution over time-major {@code [time][channel]} data. Taps are
     * {@code [channel][kernel]}, with the newest sample aligned to the last tap. Input and output
     * must not alias.
     */
    public static void causalDepthwise1d(
            MemoryView<MemorySegment> in,
            MemoryView<MemorySegment> taps,
            MemoryView<MemorySegment> out,
            int time,
            int channels,
            int kernel) {
        Raw x = Raw.f32(in, "in");
        Raw w = Raw.f32(taps, "taps");
        Raw y = Raw.f32(out, "out");
        try {
            Parallel.forLoop(
                    time,
                    t -> {
                        for (int c = 0; c < channels; c++) {
                            float sum = 0f;
                            for (int k = 0; k < kernel; k++) {
                                int source = t - kernel + 1 + k;
                                if (source < 0) continue;
                                sum +=
                                        readFloat(
                                                        w.vseg(),
                                                        w.vbase()
                                                                + ((long) c * kernel + k)
                                                                        * Float.BYTES)
                                                * readFloat(
                                                        x.vseg(),
                                                        x.vbase()
                                                                + ((long) source * channels + c)
                                                                        * Float.BYTES);
                            }
                            writeFloat(
                                    y.vseg(),
                                    y.vbase() + ((long) t * channels + c) * Float.BYTES,
                                    sum);
                        }
                    });
        } finally {
            Reference.reachabilityFence(in);
            Reference.reachabilityFence(taps);
            Reference.reachabilityFence(out);
        }
    }

    /**
     * Stateful causal depthwise convolution for Qwen3.5. History is {@code [kernel-1][channels]};
     * every output row is computed against the history as it stood at entry, then history is rolled
     * from the concatenation of old history and the complete input chunk.
     */
    public static void causalDepthwiseSilu(
            MemoryView<MemorySegment> input,
            MemoryView<MemorySegment> taps,
            MemoryView<MemorySegment> history,
            MemoryView<MemorySegment> output,
            int rows,
            int channels,
            int kernel) {
        causalDepthwiseSilu(input, taps, null, history, output, rows, channels, kernel);
    }

    /** Stateful causal depthwise convolution with an optional per-channel bias. */
    public static void causalDepthwiseSilu(
            MemoryView<MemorySegment> input,
            MemoryView<MemorySegment> taps,
            MemoryView<MemorySegment> bias,
            MemoryView<MemorySegment> history,
            MemoryView<MemorySegment> output,
            int rows,
            int channels,
            int kernel) {
        Raw x = Raw.f32(input, "input");
        Raw w = Raw.f32(taps, "taps");
        Raw b = bias == null ? null : Raw.f32(bias, "bias");
        Raw state = Raw.f32(history, "history");
        Raw out = Raw.f32(output, "output");
        // Bands of channels, rows outer: every row reads and writes a contiguous run of channels.
        // A channel walked down the rows strides a power-of-two row width, so its lines collide
        // in the same cache sets (that walk was ~0.5 s of a 512-token Qwen3.5-4B prefill on an
        // M3). SiLU is the shared vector one (as in every SwiGLU) on every channel below the last
        // whole vector; band edges sit on vector boundaries so the thread count never moves a
        // channel between the two.
        Parallel parallel = Parallel.shared();
        int bands = Math.min(channels, (rows == 1 ? 1 : 2) * parallel.width());
        int lanes = USE_VECTOR_API ? F_SPECIES.length() : 1;
        try {
            if (rows == 1) {
                parallel.run(
                        bands,
                        (band, slot) ->
                                depthwiseSiluDecodeBand(
                                        x,
                                        w,
                                        b,
                                        state,
                                        out,
                                        channels,
                                        kernel,
                                        bandEdge(channels, bands, lanes, band),
                                        bandEdge(channels, bands, lanes, band + 1)));
            } else {
                parallel.run(
                        bands,
                        (band, slot) ->
                                depthwiseSiluBand(
                                        x,
                                        w,
                                        b,
                                        state,
                                        out,
                                        rows,
                                        channels,
                                        kernel,
                                        bandEdge(channels, bands, lanes, band),
                                        bandEdge(channels, bands, lanes, band + 1),
                                        slot));
            }
        } finally {
            Reference.reachabilityFence(input);
            Reference.reachabilityFence(taps);
            Reference.reachabilityFence(bias);
            Reference.reachabilityFence(history);
            Reference.reachabilityFence(output);
        }
    }

    /** Vector-aligned start of {@code band}; the last band ends at {@code channels}. */
    private static int bandEdge(int channels, int bands, int lanes, int band) {
        return band == bands ? channels : (int) ((long) channels * band / bands) / lanes * lanes;
    }

    /** Decode (rows == 1): no tap transpose or heap scratch, same vector/scalar SiLU split. */
    private static void depthwiseSiluDecodeBand(
            Raw x, Raw w, Raw b, Raw state, Raw out, int channels, int kernel, int c0, int c1) {
        int hist = kernel - 1, width = c1 - c0;
        int vectorEnd = USE_VECTOR_API ? c0 + F_SPECIES.loopBound(width) : c0;
        for (int c = c0; c < c1; c++) {
            float xc = readFloat(x.vseg(), x.vbase() + (long) c * Float.BYTES);
            float sum = b == null ? 0f : readFloat(b.vseg(), b.vbase() + (long) c * Float.BYTES);
            long wBase = w.vbase() + (long) c * kernel * Float.BYTES;
            for (int k = 0; k < hist; k++) {
                float hv =
                        readFloat(
                                state.vseg(),
                                state.vbase() + ((long) k * channels + c) * Float.BYTES);
                sum += readFloat(w.vseg(), wBase + (long) k * Float.BYTES) * hv;
            }
            sum += readFloat(w.vseg(), wBase + (long) hist * Float.BYTES) * xc;
            writeFloat(out.vseg(), out.vbase() + (long) c * Float.BYTES, sum);
            for (int k = 0; k < hist - 1; k++) {
                float next =
                        readFloat(
                                state.vseg(),
                                state.vbase() + ((long) (k + 1) * channels + c) * Float.BYTES);
                writeFloat(
                        state.vseg(),
                        state.vbase() + ((long) k * channels + c) * Float.BYTES,
                        next);
            }
            if (hist > 0) {
                writeFloat(
                        state.vseg(),
                        state.vbase() + ((long) (hist - 1) * channels + c) * Float.BYTES,
                        xc);
            }
        }
        int c = c0;
        for (; c < vectorEnd; c += F_SPECIES.length()) {
            long at = out.vbase() + (long) c * Float.BYTES;
            Ops.siluVec(FloatVector.fromMemorySegment(F_SPECIES, out.vseg(), at, LE))
                    .intoMemorySegment(out.vseg(), at, LE);
        }
        for (; c < c1; c++) {
            long at = out.vbase() + (long) c * Float.BYTES;
            writeFloat(out.vseg(), at, Activations.silu(readFloat(out.vseg(), at)));
        }
    }

    private static void depthwiseSiluBand(
            Raw x,
            Raw w,
            Raw b,
            Raw state,
            Raw out,
            int rows,
            int channels,
            int kernel,
            int c0,
            int c1,
            int slot) {
        int hist = kernel - 1, width = c1 - c0, biasRow = kernel * width;
        // The taps transposed to [k][channel], the bias as one more row (zeros without one): one
        // vector load each and no branch in the loops. Everything the loops could decide is decided
        // here, once: Oracle GraalVM unswitches a loop-invariant `b == null` out of a Vector API
        // loop nest and the duplicated loops lose their intrinsics (the Java fallback, 7x slower,
        // half of a Qwen3.5 prefill).
        float[] taps = SlotScratch.taps(slot, biasRow + width);
        if (b == null) {
            Arrays.fill(taps, biasRow, biasRow + width, 0f);
        }
        for (int c = c0; c < c1; c++) {
            for (int k = 0; k < kernel; k++)
                taps[k * width + c - c0] =
                        readFloat(w.vseg(), w.vbase() + ((long) c * kernel + k) * Float.BYTES);
            if (b != null)
                taps[biasRow + c - c0] = readFloat(b.vseg(), b.vbase() + (long) c * Float.BYTES);
        }
        int vectorEnd = USE_VECTOR_API ? c0 + F_SPECIES.loopBound(width) : c0;
        for (int row = 0; row < rows; row++) {
            long outRow = out.vbase() + (long) row * channels * Float.BYTES;
            int c = c0;
            // the scalar tail's order of operations, a lane at a time
            for (; c < vectorEnd; c += F_SPECIES.length()) {
                FloatVector sum = FloatVector.fromArray(F_SPECIES, taps, biasRow + c - c0);
                for (int k = 0; k < kernel; k++) {
                    int pos = row - hist + k;
                    Raw source = pos < 0 ? state : x;
                    long at =
                            source.vbase()
                                    + ((long) (pos < 0 ? pos + hist : pos) * channels + c)
                                            * Float.BYTES;
                    sum =
                            sum.add(
                                    FloatVector.fromArray(F_SPECIES, taps, k * width + c - c0)
                                            .mul(
                                                    FloatVector.fromMemorySegment(
                                                            F_SPECIES, source.vseg(), at, LE)));
                }
                Ops.siluVec(sum).intoMemorySegment(out.vseg(), outRow + (long) c * Float.BYTES, LE);
            }
            for (; c < c1; c++) {
                float sum = taps[biasRow + c - c0];
                for (int k = 0; k < kernel; k++)
                    sum +=
                            taps[k * width + c - c0]
                                    * tap(x, state, row - hist + k, hist, channels, c);
                writeFloat(out.vseg(), outRow + (long) c * Float.BYTES, Activations.silu(sum));
            }
        }
        // roll the history: the new rows are the last hist of (old history, input); ascending k
        // only reads a history row at or past the one it writes
        for (int k = 0; k < hist; k++)
            for (int c = c0; c < c1; c++)
                writeFloat(
                        state.vseg(),
                        state.vbase() + ((long) k * channels + c) * Float.BYTES,
                        tap(x, state, rows - hist + k, hist, channels, c));
    }

    /** Row {@code pos} of (history, input) at channel {@code c}; negative rows are history. */
    private static float tap(Raw x, Raw state, int pos, int hist, int channels, int c) {
        return pos < 0
                ? readFloat(
                        state.vseg(),
                        state.vbase() + ((long) (pos + hist) * channels + c) * Float.BYTES)
                : readFloat(x.vseg(), x.vbase() + ((long) pos * channels + c) * Float.BYTES);
    }

    /**
     * Opt-in shape census ({@code -Djinfer.convProfile}): tally every call by shape and dump it at
     * exit, ranked by share of total FLOPs. Exists because tuning {@link #TILE_CODE} against a
     * hand-written shape ladder guesses both the shapes and their weights, and guessed both wrong
     * for Inflect2 - the real ladder runs 3x longer per chunk and is dominated by dilation 1, which
     * inverted the answer. Feed the dump to {@code bench/ConvPeak.java} to benchmark what a model
     * actually runs, weighted how it runs it.
     *
     * <p>Off by default: one {@code static final} false, so the branch folds away. NOT available in
     * a native image - {@code com.qxotic.*} initializes at build time, so this freezes to the build
     * machine's value (see {@link #TILE_CODE}).
     */
    private static final boolean PROFILE = Boolean.getBoolean("jinfer.convProfile");

    private static final Map<String, long[]> CENSUS =
            PROFILE ? new ConcurrentHashMap<>() : Map.of();

    static {
        if (PROFILE) Runtime.getRuntime().addShutdownHook(new Thread(Convolutions::dumpCensus));
    }

    private static void tally(int inChannels, int outChannels, int time, int kernel, int dilation) {
        String key =
                String.format(
                        "%4d->%4d ch  %7dt  k=%-2d d=%-2d",
                        inChannels, outChannels, time, kernel, dilation);
        long flops = 2L * outChannels * inChannels * kernel * time;
        CENSUS.compute(
                key,
                (k, cell) -> {
                    long[] counts = cell == null ? new long[2] : cell;
                    counts[0]++;
                    counts[1] += flops;
                    return counts;
                });
    }

    private static void dumpCensus() {
        long total = CENSUS.values().stream().mapToLong(cell -> cell[1]).sum();
        if (total == 0) return;
        System.err.printf(
                "%n[conv census] %d distinct shapes, %.2f GFLOP total%n",
                CENSUS.size(), total / 1e9);
        System.err.printf("%-34s %8s %12s %8s%n", "shape", "calls", "GFLOP", "share");
        CENSUS.entrySet().stream()
                .sorted((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1]))
                .forEach(
                        e ->
                                System.err.printf(
                                        "%-34s %8d %12.3f %7.1f%%%n",
                                        e.getKey(),
                                        e.getValue()[0],
                                        e.getValue()[1] / 1e9,
                                        100.0 * e.getValue()[1] / total));
    }

    /**
     * Dilated 1-D convolution, "same" padding: {@code out[oc][t] = bias[oc] + Σ_ic Σ_k
     * taps[oc][ic][k] * in[ic][t + k*dilation - pad]}.
     *
     * <p>{@code taps} is dequantized and laid out {@code [outChannel][inChannel][kernel]}; {@code
     * bias} may be null. {@code in} and {@code out} must not be the same view.
     *
     * <p>Each output vector accumulates every tap in a register and is stored once - the difference
     * that matters, since a per-tap sweep would read and write the whole output row {@code
     * inChannels * kernel} times over (132 times for a 12-channel, 11-tap layer).
     */
    public static void conv1dRows(
            MemoryView<MemorySegment> in,
            int inChannels,
            MemoryView<MemorySegment> out,
            int outChannels,
            int time,
            int kernel,
            int dilation,
            float[] taps,
            MemoryView<MemorySegment> bias) {
        if (PROFILE) tally(inChannels, outChannels, time, kernel, dilation);
        Raw inRaw = Raw.f32(in, "in");
        Raw outRaw = Raw.f32(out, "out");
        Raw biasRaw = bias != null ? Raw.f32(bias, "bias") : null;
        int pad = ((kernel - 1) * dilation) / 2;
        int tapsPerOutput = kernel * inChannels;
        int tiles = (time + TILE - 1) / TILE;
        // Output channels are handled in groups so that each input vector loaded serves the whole
        // group: with one channel at a time the loop issues one load per multiply-add and stalls on
        // the load ports, which is most of what separates this from a tuned BLAS convolution.
        int groups = (outChannels + GROUP - 1) / GROUP;

        // Units write disjoint slices of `out` and only read `in`, so no synchronization is needed.
        try {
            Parallel.forLoop(
                    0,
                    groups * tiles,
                    unit -> {
                        int firstChannel = (unit / tiles) * GROUP;
                        int channels = Math.min(GROUP, outChannels - firstChannel);
                        int from = (unit % tiles) * TILE, to = Math.min(time, from + TILE);
                        if (from >= to) return;

                        // Every tap is in range exactly while t is at least pad from the start and
                        // reach from the end (they differ by one for an even kernel, whose "same"
                        // padding is asymmetric); the interior is therefore branch-free, and the
                        // two
                        // edges are a few samples wide.
                        int reach = (kernel - 1) * dilation - pad;
                        int bodyFrom = Math.max(from, pad), bodyTo = Math.min(to, time - reach);
                        if (bodyTo < bodyFrom) bodyTo = bodyFrom;

                        if (channels == GROUP)
                            group(
                                    inRaw,
                                    inChannels,
                                    outRaw,
                                    time,
                                    kernel,
                                    dilation,
                                    pad,
                                    taps,
                                    tapsPerOutput,
                                    biasRaw,
                                    firstChannel,
                                    bodyFrom,
                                    bodyTo);
                        for (int oc = firstChannel; oc < firstChannel + channels; oc++) {
                            float biasValue = biasOf(biasRaw, oc);
                            int tapRow = oc * tapsPerOutput;
                            long outRow = (long) oc * time;
                            if (channels != GROUP)
                                body(
                                        inRaw,
                                        inChannels,
                                        outRaw,
                                        time,
                                        kernel,
                                        dilation,
                                        pad,
                                        taps,
                                        tapRow,
                                        biasValue,
                                        outRow,
                                        bodyFrom,
                                        bodyTo);
                            // Clamp both edge spans to the tile's [from, to): when pad >= the tile
                            // span (pad > time is the extreme) bodyFrom overshoots `to`, and an
                            // unclamped edge would write outputs past the row - through
                            // GLOBAL_SEGMENT
                            // that is an unchecked wild write.
                            edge(
                                    inRaw,
                                    inChannels,
                                    outRaw,
                                    time,
                                    kernel,
                                    dilation,
                                    pad,
                                    taps,
                                    tapRow,
                                    biasValue,
                                    outRow,
                                    from,
                                    Math.min(bodyFrom, to));
                            edge(
                                    inRaw,
                                    inChannels,
                                    outRaw,
                                    time,
                                    kernel,
                                    dilation,
                                    pad,
                                    taps,
                                    tapRow,
                                    biasValue,
                                    outRow,
                                    Math.max(bodyTo, from),
                                    to);
                        }
                    });
        } finally {
            Reference.reachabilityFence(in);
            Reference.reachabilityFence(out);
            Reference.reachabilityFence(bias);
        }
    }

    /**
     * Output channels per group - four accumulators of one vector each, so 4 FMAs per input load.
     */
    private static final int GROUP = 4;

    /**
     * Register-tile shape for {@link #group}, {@code channels x vectorsOfTime}: how many time
     * vectors are kept in flight per output channel. {@code -Djinfer.convTile=4x2} or {@code 4x4}.
     *
     * <p>Deeper tiles issue fewer instructions per multiply-add - 4x1 spends 1 load + 4 broadcasts
     * on 4 FMAs, while 4x2 spends 2 + 4 on 8 - but only while the accumulators stay in registers.
     * Live vectors are {@code channels*time + time + 1}: 4x1 holds 6, 4x2 11, 4x4 21, 6x4 29, 4x6
     * 31. Stock C2 and Graal allocate only zmm0-15, the same limit that pins jam's Q8_0 gemm to a
     * 3x2 tile (see VectorSupport.autoTileCode); a native image allocates from all 32 zmm, which is
     * why the ranking inverts between the two runtimes.
     *
     * <p>Measured on Zen 5 (9950X3D, avx512) against the Inflect2 census, idle machine:
     *
     * <ul>
     *   <li>NATIVE IMAGE - 4x4 wins by a wide margin: +14% (nano) / +29% (micro) end to end over
     *       4x1, and roughly half the convolution time. Deeper does NOT continue to pay: 4x6 (31
     *       live) and 6x4 (29 live) are 51-67% and 40-134% slower than 4x4 at every thread count,
     *       so the usable register ceiling is somewhere between 21 and 29 rather than at 32.
     *   <li>JIT - 4x1 is right on x86. 4x2 is model- and JVM-dependent (nano regresses ~5% on
     *       GraalVM 25.2.4 while micro gains ~5%), and 4x4 loses outright. On AArch64, 4x4 reduces
     *       warmed Kokoro synthesis by about 8% over 4x2 once every intrinsic reads the canonical
     *       species directly. Note the JIT is ~1.9x slower than the image on the same
     *       single-threaded convolutions either way.
     *   <li>Forcing {@code load}/{@code store} inline via hotspot_compile_commands made the JIT
     *       10-20% SLOWER (the loop is already register-starved) and did nothing at all in the
     *       image.
     * </ul>
     *
     * <p>So: the JIT defaults to 4x1 on x86 and 4x4 on AArch64, and an image should be built with
     * 4x4 - which it can only be at BUILD time. {@code com.qxotic.*} initializes at build time, so
     * this constant freezes then and {@code -Djinfer.convTile} on a binary is silently ignored;
     * pass it to the image build instead (the {@code jinfer.convTile} pom property). Being a true
     * constant is also what lets the tile branch fold away entirely in the image.
     */
    private static final int TILE_CODE =
            selectTileCode(
                    System.getProperty("jinfer.convTile", "auto"),
                    System.getProperty("os.arch", ""));

    static int selectTileCode(String requested, String architecture) {
        return switch (requested) {
            case "4x1" -> 0;
            case "4x2" -> 1;
            case "4x4" -> 2;
            case "auto" ->
                    architecture.equalsIgnoreCase("aarch64")
                                    || architecture.equalsIgnoreCase("arm64")
                            ? 2
                            : 0;
            default ->
                    throw new IllegalArgumentException(
                            "jinfer.convTile: auto, 4x1, 4x2 or 4x4, not '" + requested + "'");
        };
    }

    /** The register tile in force: 0 = 4x1, 1 = 4x2, 2 = 4x4. For the selection tests. */
    static int tileCode() {
        return TILE_CODE;
    }

    /**
     * The interior for a full group of {@link #GROUP} output channels: one input vector is loaded
     * per (input channel, tap) and multiplied into every channel's accumulator, so the loop issues
     * {@code GROUP} multiply-adds per load instead of one.
     */
    private static void group(
            Raw in,
            int inChannels,
            Raw out,
            int time,
            int kernel,
            int dilation,
            int pad,
            float[] taps,
            int tapsPerOutput,
            Raw bias,
            int firstChannel,
            int from,
            int to) {
        if (!Segments.USE_VECTOR_API) {
            for (int oc = firstChannel; oc < firstChannel + GROUP; oc++)
                body(
                        in,
                        inChannels,
                        out,
                        time,
                        kernel,
                        dilation,
                        pad,
                        taps,
                        oc * tapsPerOutput,
                        biasOf(bias, oc),
                        (long) oc * time,
                        from,
                        to);
            return;
        }
        int lanes = F_SPECIES.length();
        int row0 = firstChannel * tapsPerOutput;
        int row1 = row0 + tapsPerOutput, row2 = row1 + tapsPerOutput, row3 = row2 + tapsPerOutput;
        int t = from;
        // A deeper tile, when one is selected, takes as much of the span as it can; whatever it
        // leaves falls through to the one-vector loop below and then to body()'s scalar tail.
        if (TILE_CODE != 0)
            t =
                    tile(
                            in,
                            inChannels,
                            out,
                            time,
                            kernel,
                            dilation,
                            pad,
                            taps,
                            tapsPerOutput,
                            bias,
                            firstChannel,
                            t,
                            to);
        for (; t <= to - lanes; t += lanes) {
            FloatVector acc0 = FloatVector.broadcast(F_SPECIES, biasOf(bias, firstChannel));
            FloatVector acc1 = FloatVector.broadcast(F_SPECIES, biasOf(bias, firstChannel + 1));
            FloatVector acc2 = FloatVector.broadcast(F_SPECIES, biasOf(bias, firstChannel + 2));
            FloatVector acc3 = FloatVector.broadcast(F_SPECIES, biasOf(bias, firstChannel + 3));
            for (int ic = 0; ic < inChannels; ic++) {
                long inRow = (long) ic * time;
                int tap = ic * kernel;
                for (int k = 0; k < kernel; k++) {
                    FloatVector x =
                            FloatVector.fromMemorySegment(
                                    F_SPECIES,
                                    in.vseg(),
                                    in.vbase()
                                            + (inRow + t + (long) k * dilation - pad) * Float.BYTES,
                                    LE);
                    acc0 = FloatVector.broadcast(F_SPECIES, taps[row0 + tap + k]).fma(x, acc0);
                    acc1 = FloatVector.broadcast(F_SPECIES, taps[row1 + tap + k]).fma(x, acc1);
                    acc2 = FloatVector.broadcast(F_SPECIES, taps[row2 + tap + k]).fma(x, acc2);
                    acc3 = FloatVector.broadcast(F_SPECIES, taps[row3 + tap + k]).fma(x, acc3);
                }
            }
            long at = out.vbase() + ((long) firstChannel * time + t) * Float.BYTES;
            acc0.intoMemorySegment(out.vseg(), at, LE);
            acc1.intoMemorySegment(out.vseg(), at + (long) time * Float.BYTES, LE);
            acc2.intoMemorySegment(out.vseg(), at + (long) 2 * time * Float.BYTES, LE);
            acc3.intoMemorySegment(out.vseg(), at + (long) 3 * time * Float.BYTES, LE);
        }
        for (int oc = firstChannel; oc < firstChannel + GROUP; oc++)
            body(
                    in,
                    inChannels,
                    out,
                    time,
                    kernel,
                    dilation,
                    pad,
                    taps,
                    oc * tapsPerOutput,
                    biasOf(bias, oc),
                    (long) oc * time,
                    t,
                    to);
    }

    /**
     * The deeper tiles {@link #TILE_CODE} can select: {@link #GROUP} output channels by two or four
     * vectors of time, each time vector loaded once and reused across every channel. Returns the
     * first time step it did not cover, for the caller's narrower loops to finish.
     */
    private static int tile(
            Raw in,
            int inChannels,
            Raw out,
            int time,
            int kernel,
            int dilation,
            int pad,
            float[] taps,
            int tapsPerOutput,
            Raw bias,
            int firstChannel,
            int from,
            int to) {
        int lanes = F_SPECIES.length();
        int row0 = firstChannel * tapsPerOutput;
        int row1 = row0 + tapsPerOutput, row2 = row1 + tapsPerOutput, row3 = row2 + tapsPerOutput;
        float bias0 = biasOf(bias, firstChannel), bias1 = biasOf(bias, firstChannel + 1);
        float bias2 = biasOf(bias, firstChannel + 2), bias3 = biasOf(bias, firstChannel + 3);
        long rowBytes = (long) time * Float.BYTES, laneBytes = (long) lanes * Float.BYTES;
        long outBase = out.vbase() + (long) firstChannel * time * Float.BYTES;
        int t = from;
        if (TILE_CODE == 1) { // 4x2 - 11 live vectors, spill-free on a 16-register allocator
            for (int span = 2 * lanes; t <= to - span; t += span) {
                FloatVector a00 = FloatVector.broadcast(F_SPECIES, bias0), a01 = a00;
                FloatVector a10 = FloatVector.broadcast(F_SPECIES, bias1), a11 = a10;
                FloatVector a20 = FloatVector.broadcast(F_SPECIES, bias2), a21 = a20;
                FloatVector a30 = FloatVector.broadcast(F_SPECIES, bias3), a31 = a30;
                for (int ic = 0; ic < inChannels; ic++) {
                    long inRow = (long) ic * time;
                    int tap = ic * kernel;
                    for (int k = 0; k < kernel; k++) {
                        long at =
                                in.vbase() + (inRow + t + (long) k * dilation - pad) * Float.BYTES;
                        FloatVector x0 =
                                FloatVector.fromMemorySegment(F_SPECIES, in.vseg(), at, LE);
                        FloatVector x1 =
                                FloatVector.fromMemorySegment(
                                        F_SPECIES, in.vseg(), at + laneBytes, LE);
                        FloatVector w = FloatVector.broadcast(F_SPECIES, taps[row0 + tap + k]);
                        a00 = w.fma(x0, a00);
                        a01 = w.fma(x1, a01);
                        w = FloatVector.broadcast(F_SPECIES, taps[row1 + tap + k]);
                        a10 = w.fma(x0, a10);
                        a11 = w.fma(x1, a11);
                        w = FloatVector.broadcast(F_SPECIES, taps[row2 + tap + k]);
                        a20 = w.fma(x0, a20);
                        a21 = w.fma(x1, a21);
                        w = FloatVector.broadcast(F_SPECIES, taps[row3 + tap + k]);
                        a30 = w.fma(x0, a30);
                        a31 = w.fma(x1, a31);
                    }
                }
                long at = outBase + (long) t * Float.BYTES;
                a00.intoMemorySegment(out.vseg(), at, LE);
                a01.intoMemorySegment(out.vseg(), at + laneBytes, LE);
                a10.intoMemorySegment(out.vseg(), at + rowBytes, LE);
                a11.intoMemorySegment(out.vseg(), at + rowBytes + laneBytes, LE);
                a20.intoMemorySegment(out.vseg(), at + 2 * rowBytes, LE);
                a21.intoMemorySegment(out.vseg(), at + 2 * rowBytes + laneBytes, LE);
                a30.intoMemorySegment(out.vseg(), at + 3 * rowBytes, LE);
                a31.intoMemorySegment(out.vseg(), at + 3 * rowBytes + laneBytes, LE);
            }
            return t;
        }
        for (int span = 4 * lanes; t <= to - span; t += span) { // 4x4 - 21 live vectors
            FloatVector a00 = FloatVector.broadcast(F_SPECIES, bias0),
                    a01 = a00,
                    a02 = a00,
                    a03 = a00;
            FloatVector a10 = FloatVector.broadcast(F_SPECIES, bias1),
                    a11 = a10,
                    a12 = a10,
                    a13 = a10;
            FloatVector a20 = FloatVector.broadcast(F_SPECIES, bias2),
                    a21 = a20,
                    a22 = a20,
                    a23 = a20;
            FloatVector a30 = FloatVector.broadcast(F_SPECIES, bias3),
                    a31 = a30,
                    a32 = a30,
                    a33 = a30;
            for (int ic = 0; ic < inChannels; ic++) {
                long inRow = (long) ic * time;
                int tap = ic * kernel;
                for (int k = 0; k < kernel; k++) {
                    long at = in.vbase() + (inRow + t + (long) k * dilation - pad) * Float.BYTES;
                    FloatVector x0 = FloatVector.fromMemorySegment(F_SPECIES, in.vseg(), at, LE);
                    FloatVector x1 =
                            FloatVector.fromMemorySegment(F_SPECIES, in.vseg(), at + laneBytes, LE);
                    FloatVector x2 =
                            FloatVector.fromMemorySegment(
                                    F_SPECIES, in.vseg(), at + 2 * laneBytes, LE);
                    FloatVector x3 =
                            FloatVector.fromMemorySegment(
                                    F_SPECIES, in.vseg(), at + 3 * laneBytes, LE);
                    FloatVector w = FloatVector.broadcast(F_SPECIES, taps[row0 + tap + k]);
                    a00 = w.fma(x0, a00);
                    a01 = w.fma(x1, a01);
                    a02 = w.fma(x2, a02);
                    a03 = w.fma(x3, a03);
                    w = FloatVector.broadcast(F_SPECIES, taps[row1 + tap + k]);
                    a10 = w.fma(x0, a10);
                    a11 = w.fma(x1, a11);
                    a12 = w.fma(x2, a12);
                    a13 = w.fma(x3, a13);
                    w = FloatVector.broadcast(F_SPECIES, taps[row2 + tap + k]);
                    a20 = w.fma(x0, a20);
                    a21 = w.fma(x1, a21);
                    a22 = w.fma(x2, a22);
                    a23 = w.fma(x3, a23);
                    w = FloatVector.broadcast(F_SPECIES, taps[row3 + tap + k]);
                    a30 = w.fma(x0, a30);
                    a31 = w.fma(x1, a31);
                    a32 = w.fma(x2, a32);
                    a33 = w.fma(x3, a33);
                }
            }
            long at = outBase + (long) t * Float.BYTES;
            a00.intoMemorySegment(out.vseg(), at, LE);
            a01.intoMemorySegment(out.vseg(), at + laneBytes, LE);
            a02.intoMemorySegment(out.vseg(), at + 2 * laneBytes, LE);
            a03.intoMemorySegment(out.vseg(), at + 3 * laneBytes, LE);
            a10.intoMemorySegment(out.vseg(), at + rowBytes, LE);
            a11.intoMemorySegment(out.vseg(), at + rowBytes + laneBytes, LE);
            a12.intoMemorySegment(out.vseg(), at + rowBytes + 2 * laneBytes, LE);
            a13.intoMemorySegment(out.vseg(), at + rowBytes + 3 * laneBytes, LE);
            a20.intoMemorySegment(out.vseg(), at + 2 * rowBytes, LE);
            a21.intoMemorySegment(out.vseg(), at + 2 * rowBytes + laneBytes, LE);
            a22.intoMemorySegment(out.vseg(), at + 2 * rowBytes + 2 * laneBytes, LE);
            a23.intoMemorySegment(out.vseg(), at + 2 * rowBytes + 3 * laneBytes, LE);
            a30.intoMemorySegment(out.vseg(), at + 3 * rowBytes, LE);
            a31.intoMemorySegment(out.vseg(), at + 3 * rowBytes + laneBytes, LE);
            a32.intoMemorySegment(out.vseg(), at + 3 * rowBytes + 2 * laneBytes, LE);
            a33.intoMemorySegment(out.vseg(), at + 3 * rowBytes + 3 * laneBytes, LE);
        }
        return t;
    }

    private static float biasOf(Raw bias, int channel) {
        return bias == null
                ? 0f
                : readFloat(bias.vseg(), bias.vbase() + (long) channel * Float.BYTES);
    }

    /** The interior: every tap reads inside the sequence, so this carries no bounds tests. */
    private static void body(
            Raw in,
            int inChannels,
            Raw out,
            int time,
            int kernel,
            int dilation,
            int pad,
            float[] taps,
            int tapRow,
            float bias,
            long outRow,
            int from,
            int to) {
        int t = from;
        if (Segments.USE_VECTOR_API) {
            int lanes = F_SPECIES.length();
            // Four accumulators, not one: every tap of an output is a multiply-add into the same
            // register, so a single accumulator would serialize the whole (inChannel, tap) loop on
            // FMA latency. Four independent chains keep the units fed, and each broadcast tap is
            // reused across all four.
            int stride = 4 * lanes;
            for (; t <= to - stride; t += stride) {
                FloatVector acc0 = FloatVector.broadcast(F_SPECIES, bias);
                FloatVector acc1 = acc0, acc2 = acc0, acc3 = acc0;
                for (int ic = 0; ic < inChannels; ic++) {
                    long inRow = (long) ic * time;
                    int tap = tapRow + ic * kernel;
                    for (int k = 0; k < kernel; k++) {
                        FloatVector weight = FloatVector.broadcast(F_SPECIES, taps[tap + k]);
                        long at =
                                in.vbase() + (inRow + t + (long) k * dilation - pad) * Float.BYTES;
                        acc0 =
                                weight.fma(
                                        FloatVector.fromMemorySegment(F_SPECIES, in.vseg(), at, LE),
                                        acc0);
                        acc1 =
                                weight.fma(
                                        FloatVector.fromMemorySegment(
                                                F_SPECIES,
                                                in.vseg(),
                                                at + (long) lanes * Float.BYTES,
                                                LE),
                                        acc1);
                        acc2 =
                                weight.fma(
                                        FloatVector.fromMemorySegment(
                                                F_SPECIES,
                                                in.vseg(),
                                                at + (long) 2 * lanes * Float.BYTES,
                                                LE),
                                        acc2);
                        acc3 =
                                weight.fma(
                                        FloatVector.fromMemorySegment(
                                                F_SPECIES,
                                                in.vseg(),
                                                at + (long) 3 * lanes * Float.BYTES,
                                                LE),
                                        acc3);
                    }
                }
                long at = out.vbase() + (outRow + t) * Float.BYTES;
                acc0.intoMemorySegment(out.vseg(), at, LE);
                acc1.intoMemorySegment(out.vseg(), at + (long) lanes * Float.BYTES, LE);
                acc2.intoMemorySegment(out.vseg(), at + (long) 2 * lanes * Float.BYTES, LE);
                acc3.intoMemorySegment(out.vseg(), at + (long) 3 * lanes * Float.BYTES, LE);
            }
            for (; t <= to - lanes; t += lanes) {
                FloatVector acc = FloatVector.broadcast(F_SPECIES, bias);
                for (int ic = 0; ic < inChannels; ic++) {
                    long inRow = (long) ic * time;
                    int tap = tapRow + ic * kernel;
                    for (int k = 0; k < kernel; k++)
                        acc =
                                FloatVector.broadcast(F_SPECIES, taps[tap + k])
                                        .fma(
                                                FloatVector.fromMemorySegment(
                                                        F_SPECIES,
                                                        in.vseg(),
                                                        in.vbase()
                                                                + (inRow
                                                                                + t
                                                                                + (long) k
                                                                                        * dilation
                                                                                - pad)
                                                                        * Float.BYTES,
                                                        LE),
                                                acc);
                }
                acc.intoMemorySegment(out.vseg(), out.vbase() + (outRow + t) * Float.BYTES, LE);
            }
        }
        for (; t < to; t++) {
            float acc = bias;
            for (int ic = 0; ic < inChannels; ic++) {
                long inRow = (long) ic * time;
                int tap = tapRow + ic * kernel;
                for (int k = 0; k < kernel; k++)
                    acc +=
                            taps[tap + k]
                                    * readFloat(
                                            in.vseg(),
                                            in.vbase()
                                                    + (inRow + t + (long) k * dilation - pad)
                                                            * Float.BYTES);
            }
            writeFloat(out.vseg(), out.vbase() + (outRow + t) * Float.BYTES, acc);
        }
    }

    /** The first and last {@code pad} samples, where some taps fall outside the sequence. */
    private static void edge(
            Raw in,
            int inChannels,
            Raw out,
            int time,
            int kernel,
            int dilation,
            int pad,
            float[] taps,
            int tapRow,
            float bias,
            long outRow,
            int from,
            int to) {
        for (int t = from; t < to; t++) {
            float acc = bias;
            for (int ic = 0; ic < inChannels; ic++) {
                long inRow = (long) ic * time;
                int tap = tapRow + ic * kernel;
                for (int k = 0; k < kernel; k++) {
                    int source = t + k * dilation - pad;
                    if (source < 0 || source >= time) continue;
                    acc +=
                            taps[tap + k]
                                    * readFloat(
                                            in.vseg(), in.vbase() + (inRow + source) * Float.BYTES);
                }
            }
            writeFloat(out.vseg(), out.vbase() + (outRow + t) * Float.BYTES, acc);
        }
    }

    /**
     * Causal short-convolution as a dConv-tap FIR over bx = B∘x rows (ported verbatim from {@code
     * Lfm2.shortConvScan}). {@code packed} holds [seqLen][parts*dim] rows with B in block 0, the C
     * gate in block 1 and x in block 2; bx is materialized in place over block 0. For each channel:
     * {@code out[s] = C_gate[s] * (Σ_{k<hist} state[k]·kernel[k] + bx[s]·kernel[hist])}, where
     * {@code state} ([hist][dim], hist = dConv-1) holds the previous bx values; the newest bx rolls
     * into {@code state}. Per-channel taps at {@code kernel[c*dConv + k]}.
     */
    public static void shortConvScan(
            MemoryView<MemorySegment> kernel,
            MemoryView<MemorySegment> convState,
            MemoryView<MemorySegment> packed,
            MemoryView<MemorySegment> out,
            int seqLen,
            int dim,
            int dConv,
            int parts) {
        Raw kernelRaw = Raw.f32(kernel, "kernel");
        Raw convRaw = Raw.f32(convState, "convState");
        Raw tmpRaw = Raw.f32(packed, "packed");
        Raw outRaw = Raw.f32(out, "out");
        MemorySegment ks = kernelRaw.vseg(),
                cs = convRaw.vseg(),
                ts = tmpRaw.vseg(),
                os = outRaw.vseg();
        long kb = kernelRaw.vbase(), cb = convRaw.vbase(), tb = tmpRaw.vbase(), ob = outRaw.vbase();
        // Every channel owns its column of the state, so bands of channels scan independently; a
        // single position stays inline (a region costs more than the scan).
        Parallel parallel = Parallel.shared();
        int bands = seqLen == 1 ? 1 : Math.min(dim, 2 * parallel.width());
        try {
            parallel.run(
                    bands,
                    (band, slot) ->
                            scanChannels(
                                    ks,
                                    cs,
                                    ts,
                                    os,
                                    kb,
                                    cb,
                                    tb,
                                    ob,
                                    seqLen,
                                    dim,
                                    dConv,
                                    parts,
                                    (int) ((long) dim * band / bands),
                                    (int) ((long) dim * (band + 1) / bands),
                                    slot));
        } finally {
            Reference.reachabilityFence(kernel);
            Reference.reachabilityFence(convState);
            Reference.reachabilityFence(packed);
            Reference.reachabilityFence(out);
        }
    }

    private static void scanChannels(
            MemorySegment ks,
            MemorySegment cs,
            MemorySegment ts,
            MemorySegment os,
            long kb,
            long cb,
            long tb,
            long ob,
            int seqLen,
            int dim,
            int dConv,
            int parts,
            int c0,
            int c1,
            int slot) {
        if (USE_VECTOR_API && dConv == 3 && seqLen > 1) {
            // one channel vector at a time, positions inner: the two state rows live in registers
            // across the scan and reach memory once; the scalar products are formed and added in
            // the scalar loop's order, so the two paths agree bit for bit
            int lanes = F_SPECIES.length();
            float[] taps = SlotScratch.taps(slot, 3 * lanes);
            for (; c0 + lanes <= c1; c0 += lanes) {
                for (int i = 0; i < lanes; i++)
                    for (int t = 0; t < 3; t++)
                        taps[t * lanes + i] = readFloat(ks, kb + 4L * ((c0 + i) * 3L + t));
                FloatVector k0 = FloatVector.fromArray(F_SPECIES, taps, 0);
                FloatVector k1 = FloatVector.fromArray(F_SPECIES, taps, lanes);
                FloatVector k2 = FloatVector.fromArray(F_SPECIES, taps, 2 * lanes);
                FloatVector s0 = FloatVector.fromMemorySegment(F_SPECIES, cs, cb + 4L * c0, LE);
                FloatVector s1 =
                        FloatVector.fromMemorySegment(F_SPECIES, cs, cb + 4L * (dim + c0), LE);
                for (int s = 0; s < seqLen; s++) {
                    long row = tb + 4L * ((long) s * parts * dim + c0);
                    FloatVector bx =
                            FloatVector.fromMemorySegment(F_SPECIES, ts, row, LE)
                                    .mul(
                                            FloatVector.fromMemorySegment(
                                                    F_SPECIES, ts, row + 8L * dim, LE));
                    bx.intoMemorySegment(ts, row, LE);
                    FloatVector sum = s0.mul(k0).add(s1.mul(k1)).add(bx.mul(k2));
                    FloatVector.fromMemorySegment(F_SPECIES, ts, row + 4L * dim, LE)
                            .mul(sum)
                            .intoMemorySegment(os, ob + 4L * ((long) s * dim + c0), LE);
                    s0 = s1;
                    s1 = bx;
                }
                s0.intoMemorySegment(cs, cb + 4L * c0, LE);
                s1.intoMemorySegment(cs, cb + 4L * (dim + c0), LE);
            }
        }
        int hist = dConv - 1;
        for (int s = 0; s < seqLen; s++) {
            int tmpOff = s * parts * dim, outOff = s * dim;
            for (int c = c0; c < c1; c++) {
                float b = readFloat(ts, tb + 4L * (tmpOff + c));
                float cg = readFloat(ts, tb + 4L * (tmpOff + dim + c));
                float xv = readFloat(ts, tb + 4L * (tmpOff + 2 * dim + c));
                float bx = b * xv;
                writeFloat(ts, tb + 4L * (tmpOff + c), bx);
                int kBase = c * dConv;
                float sum = 0f;
                for (int k = 0; k < hist; k++)
                    sum +=
                            readFloat(cs, cb + 4L * ((long) k * dim + c))
                                    * readFloat(ks, kb + 4L * (kBase + k));
                sum += bx * readFloat(ks, kb + 4L * (kBase + dConv - 1));
                writeFloat(os, ob + 4L * (outOff + c), cg * sum);
                for (int k = 0; k < hist - 1; k++)
                    writeFloat(
                            cs,
                            cb + 4L * ((long) k * dim + c),
                            readFloat(cs, cb + 4L * ((long) (k + 1) * dim + c)));
                if (hist > 0) writeFloat(cs, cb + 4L * ((long) (hist - 1) * dim + c), bx);
            }
        }
    }

    /**
     * The centered-window twin of {@link #shortConvScan} for segmented sequences (ported verbatim
     * from {@code Lfm2}'s segmented path): bx = B∘x is materialized in place over block 0 of {@code
     * packed} (block 1 = C gate, block 2 = x) FIRST, since the centered window reads neighbour
     * rows; then each segment {@code [segRow0[g], segRow0[g]+segLen[g])} is convolved with
     * "same"-padding that zeroes beyond the SEGMENT's own edges and gated: {@code out[s] =
     * C_gate[s] * Σ_k bx[s-pad+k]·kernel[k]}, pad = (dConv-1)/2.
     */
    public static void segmentedShortConv(
            MemoryView<MemorySegment> kernel,
            MemoryView<MemorySegment> packed,
            MemoryView<MemorySegment> out,
            int[] segRow0,
            int[] segLen,
            int seqLen,
            int dim,
            int dConv,
            int parts) {
        Raw kernelRaw = Raw.f32(kernel, "kernel");
        Raw tmp = Raw.f32(packed, "packed");
        Raw outRaw = Raw.f32(out, "out");
        int pad = (dConv - 1) / 2;
        for (int s = 0; s < seqLen; s++) {
            int tmpOff = s * parts * dim;
            for (int c = 0; c < dim; c++) {
                writeFloat(
                        tmp.vseg(),
                        tmp.vbase() + (long) (tmpOff + c) * Float.BYTES,
                        readFloat(tmp.vseg(), tmp.vbase() + (long) (tmpOff + c) * Float.BYTES)
                                * readFloat(
                                        tmp.vseg(),
                                        tmp.vbase() + (long) (tmpOff + 2 * dim + c) * Float.BYTES));
            }
        }
        for (int g = 0; g < segLen.length; g++) {
            int r0 = segRow0[g], rEnd = r0 + segLen[g];
            for (int s = r0; s < rEnd; s++) {
                int tmpOff = s * parts * dim, outOff = s * dim;
                for (int c = 0; c < dim; c++) {
                    float cg =
                            readFloat(
                                    tmp.vseg(),
                                    tmp.vbase() + (long) (tmpOff + dim + c) * Float.BYTES);
                    int kBase = c * dConv;
                    float sum = 0f;
                    for (int k = 0; k < dConv; k++) {
                        int row = s - pad + k; // zero beyond this sequence's own edges
                        if (row >= r0 && row < rEnd) {
                            sum +=
                                    readFloat(
                                                    tmp.vseg(),
                                                    tmp.vbase()
                                                            + ((long) row * parts * dim + c)
                                                                    * Float.BYTES)
                                            * readFloat(
                                                    kernelRaw.vseg(),
                                                    kernelRaw.vbase()
                                                            + (long) (kBase + k) * Float.BYTES);
                        }
                    }
                    writeFloat(
                            outRaw.vseg(),
                            outRaw.vbase() + (long) (outOff + c) * Float.BYTES,
                            cg * sum);
                }
            }
        }
        Reference.reachabilityFence(kernel);
        Reference.reachabilityFence(packed);
        Reference.reachabilityFence(out);
    }
}

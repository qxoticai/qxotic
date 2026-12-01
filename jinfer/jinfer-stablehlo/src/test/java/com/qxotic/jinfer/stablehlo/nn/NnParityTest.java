package com.qxotic.jinfer.stablehlo.nn;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.f16;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.f32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.i32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.random;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.view;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Each {@code nn} block against the {@code jinfer-kernels} function it mirrors, on random inputs:
 * the block is exported, verified, round-tripped and interpreted by {@code jota-stablehlo}; the
 * kernel runs on the same values.
 */
class NnParityTest {

    private static TensorType f32t(long... dims) {
        return TensorType.of(FloatType.F32, dims);
    }

    private static Program checked(HloModule m) {
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        return p;
    }

    @Test
    void rmsNormMatchesNormsRmsnormRows() {
        int rows = 3, dim = 37;
        float eps = 1e-6f;
        Random r = new Random(1);
        float[] x = random(r, rows * dim, 2f);
        float[] w = random(r, dim, 1f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, dim));
        Value wv = f.arg("w", f32t(dim));
        f.returns(Norm.rms(f.body(), xv, wv, eps));
        float[] actual =
                toFloats(Hlo.run(checked(m), "main", f32(x, rows, dim), f32(w, dim)).get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var out = Views.allocateF32(mem, rows * dim);
            Norms.rmsnormRows(out, view(mem, x, rows * dim), view(mem, w, dim), rows, dim, eps);
            assertClose(Views.toFloatArray(out, "out"), actual, 1e-6, 1e-5);
        }
    }

    @Test
    void linearMatchesMatMulGemm() {
        int rows = 3, in = 24, out = 5;
        Random r = new Random(2);
        float[] x = random(r, rows * in, 1f);
        float[] w = random(r, out * in, 0.3f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, in));
        Value wv = f.arg("w", f32t(out, in));
        f.returns(Linear.apply(f.body(), xv, wv));
        float[] actual =
                toFloats(Hlo.run(checked(m), "main", f32(x, rows, in), f32(w, out, in)).get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var c = Views.allocateF32(mem, rows, out);
            MatMul.gemm(view(mem, w, out, in), view(mem, x, rows, in), c, rows);
            assertClose(Views.toFloatArray(c, "c"), actual, 1e-5, 1e-5);
        }
    }

    @Test
    void ropeNeoxPlainMatchesKernel() {
        rope(RoPE.plain(16, 10000.0), 16, 8, true, 5, 3, 2e-5);
    }

    @Test
    void ropeNeoxPartialRotaryMatchesKernel() {
        rope(RoPE.plain(12, 1_000_000.0), 16, 6, true, 41, 4, 2e-5);
    }

    @Test
    void ropeNeoxYarnMatchesKernel() {
        // YaRN blends two float angles; p * angles(1) rounds differently by a few ulps of the angle
        rope(RoPE.yarn(16, 10000.0, 4f, 256, 32f, 1f, 1f, 1f), 16, 8, true, 300, 3, 1e-4);
    }

    @Test
    void ropeInterleavedMatchesKernel() {
        rope(RoPE.plain(16, 500000.0), 16, 8, false, 7, 2, 2e-5);
    }

    @Test
    void nonLinearScheduleIsRejected() {
        RoPE.Schedule quadratic =
                (p, out) -> {
                    for (int j = 0; j < out.length; j++) out[j] = (float) p * p * (j + 1);
                };
        assertThrows(IllegalArgumentException.class, () -> Rope.Tables.of(quadratic, 4));
    }

    private static void rope(
            RoPE.Schedule schedule,
            int hd,
            int lanes,
            boolean neox,
            int start,
            int rows,
            double rtol) {
        int heads = 3;
        Random r = new Random(3);
        float[] x = random(r, rows * heads * hd, 1f);
        int[] positions = new int[rows];
        for (int i = 0; i < rows; i++) positions[i] = start + i;

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, heads, hd));
        Value pv = f.arg("pos", TensorType.of(IntegerType.I32, rows));
        HloBuilder b = f.body();
        Value[] cs = Rope.cosSin(b, pv, Rope.Tables.of(schedule, lanes));
        f.returns(neox ? Rope.neox(b, xv, cs[0], cs[1]) : Rope.interleaved(b, xv, cs[0], cs[1]));
        float[] actual =
                toFloats(
                        Hlo.run(checked(m), "main", f32(x, rows, heads, hd), i32(positions, rows))
                                .get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var q = view(mem, x, x.length);
            var cos = Views.allocateF32(mem, (long) rows * lanes);
            var sin = Views.allocateF32(mem, (long) rows * lanes);
            RoPE.fill(cos, sin, start, rows, lanes, schedule);
            for (int row = 0; row < rows; row++) {
                for (int h = 0; h < heads; h++) {
                    long off = ((long) row * heads + h) * hd;
                    if (neox) RoPE.applyNeox(q, off, row, cos, sin, lanes);
                    else RoPE.applyInterleaved(q, off, row, cos, sin, lanes);
                }
            }
            assertClose(Views.toFloatArray(q, "q"), actual, 2e-6, rtol);
        }
    }

    @Test
    void swigluMatchesGemmSiluMultiplyGemm() {
        int rows = 2, dim = 16, hidden = 40;
        Random r = new Random(4);
        float[] x = random(r, rows * dim, 1f);
        float[] wg = random(r, hidden * dim, 0.3f);
        float[] wu = random(r, hidden * dim, 0.3f);
        float[] wd = random(r, dim * hidden, 0.2f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, dim));
        Value g = f.arg("gate", f32t(hidden, dim));
        Value u = f.arg("up", f32t(hidden, dim));
        Value d = f.arg("down", f32t(dim, hidden));
        f.returns(Ffn.swiglu(f.body(), xv, g, u, d));
        float[] actual =
                toFloats(
                        Hlo.run(
                                        checked(m),
                                        "main",
                                        f32(x, rows, dim),
                                        f32(wg, hidden, dim),
                                        f32(wu, hidden, dim),
                                        f32(wd, dim, hidden))
                                .get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var xs = view(mem, x, rows, dim);
            var h1 = Views.allocateF32(mem, rows, hidden);
            var h2 = Views.allocateF32(mem, rows, hidden);
            var out = Views.allocateF32(mem, rows, dim);
            MatMul.gemm(view(mem, wg, hidden, dim), xs, h1, rows);
            MatMul.gemm(view(mem, wu, hidden, dim), xs, h2, rows);
            Activations.siluMultiplyRows(h1, h2, rows, hidden);
            MatMul.gemm(view(mem, wd, dim, hidden), h1, out, rows);
            assertClose(Views.toFloatArray(out, "out"), actual, 1e-5, 1e-4);
        }
    }

    // ------------------------------------------------------------ attention

    private static final int H = 4, HKV = 2, HD = 8, CTX = 16;

    private static Program attentionProgram(int rows, int window) {
        Attention.Spec spec = Attention.Spec.causal(H, HKV, HD).withWindow(window);
        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value q = f.arg("q", f32t(rows, spec.queryDim()));
        Value k = f.arg("k", f32t(rows, spec.kvDim()));
        Value v = f.arg("v", f32t(rows, spec.kvDim()));
        Value kc =
                f.arg(
                        "kcache",
                        TensorType.of(FloatType.F16, CTX, spec.kvDim()),
                        List.of(HloFunction.aliasOutput(1)));
        Value vc =
                f.arg(
                        "vcache",
                        TensorType.of(FloatType.F16, CTX, spec.kvDim()),
                        List.of(HloFunction.aliasOutput(2)));
        Value pos = f.arg("pos", TensorType.of(IntegerType.I32));
        Attention.Result res = Attention.gqa(f.body(), spec, q, k, v, kc, vc, pos);
        f.returns(res.output(), res.keyCache(), res.valueCache());
        return checked(m);
    }

    /** Prefill of 5 rows at 0, then 3 rows at 5, then one decode row at 8, vs the kernel. */
    @Test
    void causalGqaMatchesFlashAttentionCausalPrefill() {
        int qDim = H * HD, kvDim = HKV * HD;
        Random r = new Random(5);
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> kCache = Views.allocateF16(mem, (long) CTX * kvDim);
            MemoryView<MemorySegment> vCache = Views.allocateF16(mem, (long) CTX * kvDim);
            Tensor hk = f16(new float[CTX * kvDim], CTX, kvDim);
            Tensor hv = f16(new float[CTX * kvDim], CTX, kvDim);
            int pos = 0;
            for (int rows : new int[] {5, 3, 1}) {
                float[] q = random(r, rows * qDim, 1f);
                float[] k = random(r, rows * kvDim, 1f);
                float[] v = random(r, rows * kvDim, 1f);

                List<Object> res =
                        Hlo.run(
                                attentionProgram(rows, 0),
                                "main",
                                f32(q, rows, qDim),
                                f32(k, rows, kvDim),
                                f32(v, rows, kvDim),
                                hk,
                                hv,
                                i32(pos));
                hk = (Tensor) res.get(1);
                hv = (Tensor) res.get(2);

                var out = Views.allocateF32(mem, (long) rows * qDim);
                Convert.f32ToF16Rows(
                        view(mem, k, rows * kvDim), kCache, (long) pos * kvDim, rows, kvDim);
                Convert.f32ToF16Rows(
                        view(mem, v, rows * kvDim), vCache, (long) pos * kvDim, rows, kvDim);
                FlashAttention.causalPrefill(
                        view(mem, q, rows * qDim),
                        out,
                        kCache,
                        vCache,
                        H,
                        pos,
                        rows,
                        HD,
                        kvDim,
                        qDim,
                        H / HKV);
                String at = "rows " + rows + " at " + pos;
                assertClose(Views.toFloatArray(out, "out"), toFloats(res.get(0)), 2e-5, 2e-4);
                assertClose(Hlo.f16ToFloats(kCache), toFloats(hk), 0, 0);
                assertClose(Hlo.f16ToFloats(vCache), toFloats(hv), 0, 0);
                pos += rows;
            }
        }
    }

    /** Sliding window: against a direct evaluation of the definition on f16-rounded K/V. */
    @Test
    void windowedGqaMatchesDefinition() {
        int rows = 6, pos = 4, window = 3, qDim = H * HD, kvDim = HKV * HD;
        Random r = new Random(6);
        float[] q = random(r, rows * qDim, 1f);
        float[] k = random(r, rows * kvDim, 1f);
        float[] v = random(r, rows * kvDim, 1f);
        float[] kc = random(r, CTX * kvDim, 1f);
        float[] vc = random(r, CTX * kvDim, 1f);
        List<Object> res =
                Hlo.run(
                        attentionProgram(rows, window),
                        "main",
                        f32(q, rows, qDim),
                        f32(k, rows, kvDim),
                        f32(v, rows, kvDim),
                        f16(kc, CTX, kvDim),
                        f16(vc, CTX, kvDim),
                        i32(pos));
        float[] keys = toFloats(res.get(1));
        float[] values = toFloats(res.get(2));
        float[] expected = new float[rows * qDim];
        float scale = (float) (1 / Math.sqrt(HD));
        for (int i = 0; i < rows; i++) {
            int p = pos + i;
            for (int h = 0; h < H; h++) {
                int kvh = h / (H / HKV);
                double max = Double.NEGATIVE_INFINITY;
                double[] s = new double[CTX];
                for (int j = 0; j < CTX; j++) {
                    if (j > p || j <= p - window) {
                        s[j] = Double.NEGATIVE_INFINITY;
                        continue;
                    }
                    double dot = 0;
                    for (int d = 0; d < HD; d++)
                        dot += q[i * qDim + h * HD + d] * keys[j * kvDim + kvh * HD + d];
                    s[j] = dot * scale;
                    max = Math.max(max, s[j]);
                }
                double sum = 0;
                for (int j = 0; j < CTX; j++) sum += s[j] = Math.exp(s[j] - max);
                for (int d = 0; d < HD; d++) {
                    double o = 0;
                    for (int j = 0; j < CTX; j++)
                        o += s[j] / sum * values[j * kvDim + kvh * HD + d];
                    expected[i * qDim + h * HD + d] = (float) o;
                }
            }
        }
        assertClose(expected, toFloats(res.get(0)), 1e-5, 1e-4);
    }

    /**
     * {@code Moe.route} + {@code Moe.experts} (both forms) against {@code Moe.softmaxSelectTopK} +
     * {@code Moe.dispatch} with the SwiGLU expert kernel of {@code Qwen35.moe}, then the shared
     * expert against gemm + siluMultiplyRows + sigmoid-scaled saxpy.
     */
    @Test
    void moeMatchesSoftmaxTopKDispatch() {
        int rows = 5, dim = 16, experts = 8, k = 2, fe = 12, fs = 10;
        Random r = new Random(9);
        float[] x = random(r, rows * dim, 1f);
        float[] router = random(r, experts * dim, 0.5f);
        float[] gate = random(r, experts * fe * dim, 0.25f);
        float[] up = random(r, experts * fe * dim, 0.25f);
        float[] down = random(r, experts * dim * fe, 0.3f);
        float[] sg = random(r, fs * dim, 0.25f);
        float[] su = random(r, fs * dim, 0.25f);
        float[] sd = random(r, dim * fs, 0.3f);
        float[] si = random(r, dim, 0.25f);

        float[] expected = new float[rows * dim];
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var logits = Views.allocateF32(mem, rows, experts);
            var xv = view(mem, x, rows, dim);
            MatMul.gemm(view(mem, router, experts, dim), xv, logits, rows);
            int[] topE = new int[rows * k], counts = new int[experts];
            float[] topP = new float[rows * k];
            com.qxotic.jinfer.kernels.Moe.softmaxSelectTopK(
                    logits, rows, experts, k, topE, topP, counts);
            var routing = new com.qxotic.jinfer.kernels.Moe.Routing(topE, topP, counts, k);
            var g = Views.allocateF32(mem, rows, fe);
            var u = Views.allocateF32(mem, rows, fe);
            var out = Views.allocateF32(mem, rows, dim);
            var gw = view(mem, gate, experts, fe, dim);
            var uw = view(mem, up, experts, fe, dim);
            var dw = view(mem, down, experts, dim, fe);
            var gs = Views.sliceLeadingAxis(gw);
            var us = Views.sliceLeadingAxis(uw);
            var ds = Views.sliceLeadingAxis(dw);
            com.qxotic.jinfer.kernels.Moe.dispatch(
                    routing,
                    rows,
                    dim,
                    xv,
                    Views.allocateF32(mem, rows, dim),
                    Views.allocateF32(mem, rows, dim),
                    out,
                    null,
                    (e, n, gather, o) -> {
                        MatMul.gemm(gs[e], gather, g, n);
                        MatMul.gemm(us[e], gather, u, n);
                        Activations.siluMultiplyRows(g, u, n, fe);
                        MatMul.gemm(ds[e], g, o, n);
                    });
            float[] routed = Views.toFloatArray(out, "out");
            var sgv = Views.allocateF32(mem, rows, fs);
            var suv = Views.allocateF32(mem, rows, fs);
            var so = Views.allocateF32(mem, rows, dim);
            var sc = Views.allocateF32(mem, rows, 1);
            MatMul.gemm(view(mem, sg, fs, dim), xv, sgv, rows);
            MatMul.gemm(view(mem, su, fs, dim), xv, suv, rows);
            Activations.siluMultiplyRows(sgv, suv, rows, fs);
            MatMul.gemm(view(mem, sd, dim, fs), sgv, so, rows);
            MatMul.gemm(view(mem, si, 1, dim), xv, sc, rows);
            float[] shared = Views.toFloatArray(so, "so");
            float[] scale = Views.toFloatArray(sc, "sc");
            for (int i = 0; i < rows * dim; i++)
                expected[i] = routed[i] + Activations.sigmoid(scale[i / dim]) * shared[i];
        }

        for (Moe.Impl impl : Moe.Impl.values()) {
            HloModule m = new HloModule();
            HloFunction f = m.function("main");
            Value xv = f.arg("x", f32t(rows, dim));
            Value rv = f.arg("router", f32t(experts, dim));
            Value gv = f.arg("gate", f32t(experts, fe, dim));
            Value uv = f.arg("up", f32t(experts, fe, dim));
            Value dv = f.arg("down", f32t(experts, dim, fe));
            Value sgv = f.arg("sg", f32t(fs, dim));
            Value suv = f.arg("su", f32t(fs, dim));
            Value sdv = f.arg("sd", f32t(dim, fs));
            Value siv = f.arg("si", f32t(dim));
            HloBuilder b = f.body();
            Moe.Routing routing = Moe.route(b, xv, rv, k);
            f.returns(
                    b.add(
                            Moe.experts(b, impl, xv, routing, gv, uv, dv),
                            Moe.sharedExpert(b, xv, sgv, suv, sdv, siv)));
            float[] actual =
                    toFloats(
                            Hlo.run(
                                            checked(m),
                                            "main",
                                            f32(x, rows, dim),
                                            f32(router, experts, dim),
                                            f32(gate, experts, fe, dim),
                                            f32(up, experts, fe, dim),
                                            f32(down, experts, dim, fe),
                                            f32(sg, fs, dim),
                                            f32(su, fs, dim),
                                            f32(sd, dim, fs),
                                            f32(si, dim))
                                    .get(0));
            assertClose(expected, actual, 1e-5, 1e-4);
        }
    }
}

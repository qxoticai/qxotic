package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Gated DeltaNet token mixer (Qwen3.5 linear-attention layers). Mirrors {@code
 * Convolutions.causalDepthwiseSilu} and {@code GatedDeltaNet.prepareQkv / gates / scan / postNorm}.
 *
 * <p>Layouts are jinfer's: the convolved projection {@code [T, C]} holds Q groups {@code [G, hd]},
 * K groups {@code [G, hd]} then V heads {@code [Hs, hd]} ({@code C = (2G + Hs)·hd}); delta head
 * {@code h} reads group {@code h mod G}; the recurrent state is {@code [Hs, hd(j), hd(d)]}.
 */
public final class DeltaNet {

    private DeltaNet() {}

    /**
     * Geometry of one layer: {@code groups} Q/K groups, {@code heads} delta heads of {@code
     * headDim}.
     */
    public record Spec(int groups, int heads, int headDim, int convKernel, float eps) {
        public int channels() {
            return (2 * groups + heads) * headDim;
        }

        public int inner() {
            return heads * headDim;
        }
    }

    /**
     * Causal depthwise convolution over {@code concat(state, x)} then SiLU: {@code y[t,c] =
     * silu(Σ_k taps[c,k] · xs[t+k, c])}; the new state is the last {@code K−1} rows of {@code xs}.
     * {@code x [T, C]}, {@code taps [C, K]}, {@code state [K−1, C]} → {@code {y, state'}}.
     */
    public static Value[] causalConvSilu(HloBuilder b, Value x, Value taps, Value state) {
        return causalConvSilu(b, x, taps, state, null);
    }

    /**
     * As {@link #causalConvSilu(HloBuilder, Value, Value, Value)} for a padded batch: the new state
     * is the {@code K−1} rows of {@code xs} ending at row {@code count − 1} of {@code x} (rank-0
     * {@code i32}, {@code 1 ≤ count ≤ T}); outputs of rows {@code ≥ count} are meaningless. {@code
     * count == null} means {@code T}.
     */
    public static Value[] causalConvSilu(
            HloBuilder b, Value x, Value taps, Value state, Value count) {
        long t = HloBuilder.dims(x)[0];
        long c = HloBuilder.dims(x)[1];
        int kernel = (int) HloBuilder.dims(taps)[1];
        Value xs = b.concatenate(0, state, x);
        Value sum = null;
        for (int k = 0; k < kernel; k++) {
            Value tap = b.reshape(b.sliceAxis(taps, 1, k, k + 1), c);
            Value term =
                    b.mul(
                            b.sliceAxis(xs, 0, k, k + t),
                            b.broadcastInDim(tap, new long[] {1}, t, c));
            sum = sum == null ? term : b.add(sum, term);
        }
        Value next =
                count == null
                        ? b.sliceAxis(xs, 0, t, t + kernel - 1)
                        : b.dynamicSlice(
                                xs, List.of(count, b.scalar(IntegerType.I32, 0)), kernel - 1, c);
        return new Value[] {b.silu(sum), next};
    }

    /**
     * Splits the convolved rows into Q, K, V {@code [T, Hs, hd]}: Q and K L2-normalized per group
     * ({@code x / sqrt(Σx² + eps)}, Q also scaled by {@code 1/sqrt(hd)}) and tiled from groups to
     * heads.
     */
    public static Value[] prepareQkv(HloBuilder b, Spec s, Value conv) {
        long t = HloBuilder.dims(conv)[0];
        int g = s.groups(), hd = s.headDim(), hs = s.heads();
        Value qg = b.reshape(b.sliceAxis(conv, 1, 0, (long) g * hd), t, g, hd);
        Value kg = b.reshape(b.sliceAxis(conv, 1, (long) g * hd, 2L * g * hd), t, g, hd);
        Value v = b.reshape(b.sliceAxis(conv, 1, 2L * g * hd, s.channels()), t, hs, hd);
        Value q = b.mulScalar(l2(b, qg, s.eps()), 1.0 / Math.sqrt(hd));
        Value k = l2(b, kg, s.eps());
        return new Value[] {tile(b, q, hs), tile(b, k, hs), v};
    }

    private static Value l2(HloBuilder b, Value x, float eps) {
        long[] d = HloBuilder.dims(x);
        Value inv = b.rsqrt(b.addScalar(b.reduceSum(b.mul(x, x), 2), eps));
        return b.mul(x, b.broadcastInDim(inv, new long[] {0, 1}, d));
    }

    /** {@code [T, G, hd]} → {@code [T, Hs, hd]} with head {@code h} = group {@code h mod G}. */
    private static Value tile(HloBuilder b, Value x, int heads) {
        long[] d = HloBuilder.dims(x);
        Value r = b.broadcastInDim(x, new long[] {0, 2, 3}, d[0], heads / d[1], d[1], d[2]);
        return b.reshape(r, d[0], heads, d[2]);
    }

    /**
     * Decay and write strength: {@code g = softplus(alpha + dtBias) · a} (the kernel's softplus:
     * {@code x} above 20, {@code exp(x)} below −20) and {@code β = sigmoid(beta)}. {@code alpha,
     * beta [T, Hs]}, {@code dtBias, a [Hs]}.
     */
    public static Value[] gates(HloBuilder b, Value alpha, Value beta, Value dtBias, Value a) {
        long[] d = HloBuilder.dims(alpha);
        Value x = b.add(alpha, b.broadcastTo(dtBias, d));
        Value e = b.exp(x);
        Value soft =
                b.select(
                        b.compare(Cmp.GT, x, b.splatLike(x, 20)),
                        x,
                        b.select(b.compare(Cmp.LT, x, b.splatLike(x, -20)), e, b.log1p(e)));
        return new Value[] {b.mul(soft, b.broadcastTo(a, d)), b.logistic(beta)};
    }

    /**
     * The delta-rule recurrence over the {@code T} rows: one straight step for {@code T = 1}, a
     * {@code while} loop otherwise. {@code q, k, v [T, Hs, hd]}, {@code g, beta [T, Hs]}, {@code
     * state [Hs, hd, hd]} → {@code {out [T, Hs, hd], state'}}.
     */
    public static Value[] scan(
            HloBuilder b, Value q, Value k, Value v, Value g, Value beta, Value state) {
        return scan(b, q, k, v, g, beta, state, null);
    }

    /**
     * As {@link #scan(HloBuilder, Value, Value, Value, Value, Value, Value)} for a padded batch:
     * the loop runs over the first {@code count} rows only (rank-0 {@code i32}, {@code 1 ≤ count ≤
     * T}), outputs of the other rows are zero. {@code count == null} means {@code T}.
     */
    public static Value[] scan(
            HloBuilder b,
            Value q,
            Value k,
            Value v,
            Value g,
            Value beta,
            Value state,
            Value count) {
        long[] d = HloBuilder.dims(q);
        long t = d[0], hs = d[1], hd = d[2];
        if (t == 1) {
            Value[] r =
                    step(
                            b,
                            state,
                            b.reshape(q, hs, hd),
                            b.reshape(k, hs, hd),
                            b.reshape(v, hs, hd),
                            b.reshape(g, hs),
                            b.reshape(beta, hs));
            return new Value[] {b.reshape(r[0], 1, hs, hd), r[1]};
        }
        Value out0 = b.splatLike(q, 0);
        Value limit = count != null ? count : b.scalar(IntegerType.I32, t);
        List<Value> init =
                List.of(b.scalar(IntegerType.I32, 0), state, out0, q, k, v, g, beta, limit);
        List<Value> end =
                b.whileLoop(
                        init,
                        c -> c.b().compare(Cmp.LT, c.arg(0), c.arg(8)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value i = c.arg(0);
                            Value zero = bb.scalar(IntegerType.I32, 0);
                            List<Value> at3 = List.of(i, zero, zero);
                            List<Value> at2 = List.of(i, zero);
                            Value qi =
                                    bb.reshape(bb.dynamicSlice(c.arg(3), at3, 1, hs, hd), hs, hd);
                            Value ki =
                                    bb.reshape(bb.dynamicSlice(c.arg(4), at3, 1, hs, hd), hs, hd);
                            Value vi =
                                    bb.reshape(bb.dynamicSlice(c.arg(5), at3, 1, hs, hd), hs, hd);
                            Value gi = bb.reshape(bb.dynamicSlice(c.arg(6), at2, 1, hs), hs);
                            Value bi = bb.reshape(bb.dynamicSlice(c.arg(7), at2, 1, hs), hs);
                            Value[] r = step(bb, c.arg(1), qi, ki, vi, gi, bi);
                            Value out =
                                    bb.dynamicUpdateSlice(
                                            c.arg(2), bb.reshape(r[0], 1, hs, hd), at3);
                            return List.of(
                                    bb.addScalar(i, 1),
                                    r[1],
                                    out,
                                    c.arg(3),
                                    c.arg(4),
                                    c.arg(5),
                                    c.arg(6),
                                    c.arg(7),
                                    c.arg(8));
                        });
        return new Value[] {end.get(2), end.get(1)};
    }

    /**
     * One row: {@code S ← S·exp(g)}; {@code sk = S·k}; {@code δ = (v − sk)·β}; {@code S ← S + δ⊗k};
     * {@code o = S·q}. {@code q, k, v [Hs, hd]}, {@code g, beta [Hs]}, {@code s [Hs, hd, hd]}.
     */
    static Value[] step(HloBuilder b, Value s, Value q, Value k, Value v, Value g, Value beta) {
        long[] sd = HloBuilder.dims(s);
        long[] vd = HloBuilder.dims(v);
        long[] batch = {0};
        Value decayed = b.mul(s, b.broadcastInDim(b.exp(g), batch, sd));
        Value sk = b.dotGeneral(decayed, k, batch, batch, new long[] {2}, new long[] {1});
        Value delta = b.mul(b.sub(v, sk), b.broadcastInDim(beta, batch, vd));
        Value outer =
                b.mul(
                        b.broadcastInDim(delta, new long[] {0, 1}, sd),
                        b.broadcastInDim(k, new long[] {0, 2}, sd));
        Value next = b.add(decayed, outer);
        Value o = b.dotGeneral(next, q, batch, batch, new long[] {2}, new long[] {1});
        return new Value[] {o, next};
    }

    /**
     * Gated RMS norm per head: {@code o · rsqrt(mean(o²) + eps) · w · silu(z)}. {@code o [T, Hs,
     * hd]}, {@code z [T, Hs·hd]}, {@code w [hd]} → {@code [T, Hs·hd]}.
     */
    public static Value postNorm(HloBuilder b, Value o, Value z, Value w, float eps) {
        long[] d = HloBuilder.dims(o);
        Value normed = Norm.rms(b, o, w, eps);
        Value gated = b.mul(normed, b.silu(b.reshape(z, d)));
        return b.reshape(gated, d[0], d[1] * d[2]);
    }
}

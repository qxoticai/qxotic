package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;

/**
 * Mixture of experts with softmax routing. Mirrors {@code Moe.softmaxSelectTopK} (softmax, top-k,
 * renormalized weights) and {@code Moe.dispatch} with a SwiGLU expert ({@code MatMul.gemm} gate /
 * up, {@code Activations.siluMultiplyRows}, {@code MatMul.gemm} down).
 *
 * <p>Expert weights are stacked as in GGUF: {@code gate, up [E, Fe, D]}, {@code down [E, D, Fe]}.
 * Two equivalent forms of the expert step:
 *
 * <ul>
 *   <li>{@link Impl#GATHER}: gathers the {@code K} selected expert matrices of every row ({@code
 *       T·K} matrices read, {@code T·K} expert FFNs computed). Best for decode.
 *   <li>{@link Impl#DENSE}: runs every expert on every row and combines with a {@code [T, E]}
 *       weight matrix that is zero outside the top-k ({@code E} matrices read, {@code T·E} FFNs).
 *       Best once {@code T·K ≥ E} (prefill), where the gather would read more weight bytes.
 * </ul>
 *
 * The kernel sums the experts of a row in expert order, these forms in route order (gather) or as
 * one contraction (dense): results agree up to float rounding.
 */
public final class Moe {

    private Moe() {}

    /** How the selected experts are evaluated. */
    public enum Impl {
        GATHER,
        DENSE,
        /** {@link #GATHER} when {@code T·K < E}, else {@link #DENSE}. */
        AUTO
    }

    /**
     * The top-k routes of every row: {@code weights [T, K]} f32 (sum 1), {@code experts [T, K]}
     * i32.
     */
    public record Routing(Value weights, Value experts) {}

    /** Softmax over the last axis (max-subtracted, as {@code Ops.softmaxInPlace}). */
    public static Value softmax(HloBuilder b, Value x) {
        long[] d = HloBuilder.dims(x);
        int last = d.length - 1;
        long[] map = new long[last];
        for (int i = 0; i < last; i++) {
            map[i] = i;
        }
        Value m = b.broadcastInDim(b.reduceMax(x, last), map, d);
        Value e = b.exp(b.sub(x, m));
        return b.div(e, b.broadcastInDim(b.reduceSum(e, last), map, d));
    }

    /**
     * {@code Moe.softmaxSelectTopK}: router logits {@code x · routerᵀ} ({@code router [E, D]}),
     * softmax, the {@code k} largest (ties: lowest expert first), weights renormalized to sum 1.
     */
    public static Routing route(HloBuilder b, Value x, Value router, int k) {
        Value probs = softmax(b, Linear.apply(b, x, router));
        HloBuilder.TopK top = b.topK(probs, k);
        long[] d = HloBuilder.dims(top.values());
        Value sum = b.broadcastInDim(b.reduceSum(top.values(), 1), new long[] {0}, d);
        return new Routing(b.div(top.values(), sum), top.indices());
    }

    /**
     * {@code Σ_k weights[t,k] · swiglu_{experts[t,k]}(x[t])} for {@code x [T, D]} → {@code [T, D]}.
     */
    public static Value experts(
            HloBuilder b, Impl impl, Value x, Routing r, Value gate, Value up, Value down) {
        long[] xd = HloBuilder.dims(x);
        long[] rd = HloBuilder.dims(r.experts());
        long rows = xd[0], dim = xd[1], k = rd[1], experts = HloBuilder.dims(gate)[0];
        if (impl == Impl.AUTO) {
            impl = rows * k < experts ? Impl.GATHER : Impl.DENSE;
        }
        return impl == Impl.GATHER
                ? gathered(b, x, r, gate, up, down, rows, dim, k)
                : dense(b, x, r, gate, up, down, experts);
    }

    private static Value gathered(
            HloBuilder b,
            Value x,
            Routing r,
            Value gate,
            Value up,
            Value down,
            long rows,
            long dim,
            long k) {
        Value idx = b.reshape(r.experts(), rows * k);
        // one row per route: [T·K, D]
        Value xk = b.reshape(b.broadcastInDim(x, new long[] {0, 2}, rows, k, dim), rows * k, dim);
        long[] batch = {0};
        Value g =
                b.dotGeneral(
                        xk,
                        f32(b, b.take(gate, idx)),
                        batch,
                        batch,
                        new long[] {1},
                        new long[] {2});
        Value u =
                b.dotGeneral(
                        xk, f32(b, b.take(up, idx)), batch, batch, new long[] {1}, new long[] {2});
        Value h = b.mul(b.silu(g), u); // [T·K, Fe]
        Value o =
                b.dotGeneral(
                        h, f32(b, b.take(down, idx)), batch, batch, new long[] {1}, new long[] {2});
        // Σ_k w[t,k] · o[t,k,:]
        return b.dotGeneral(
                r.weights(),
                b.reshape(o, rows, k, dim),
                batch,
                batch,
                new long[] {1},
                new long[] {1});
    }

    private static Value dense(
            HloBuilder b, Value x, Routing r, Value gate, Value up, Value down, long experts) {
        long[] rd = HloBuilder.dims(r.experts());
        long rows = rd[0], k = rd[1];
        // combine[t,e] = Σ_k (experts[t,k] == e) · weights[t,k]
        long[] tke = {rows, k, experts};
        Value hit =
                b.compare(
                        HloBuilder.Cmp.EQ,
                        b.broadcastInDim(r.experts(), new long[] {0, 1}, tke),
                        b.iota(HloBuilder.type(r.experts()).elementType(), 2, tke));
        Value w = b.broadcastInDim(r.weights(), new long[] {0, 1}, tke);
        Value combine = b.reduceSum(b.select(hit, w, b.splatLike(w, 0)), 1); // [T, E]
        long[] none = {};
        Value g = b.dotGeneral(x, f32(b, gate), none, none, new long[] {1}, new long[] {2});
        Value u = b.dotGeneral(x, f32(b, up), none, none, new long[] {1}, new long[] {2});
        Value h = b.mul(b.silu(g), u); // [T, E, Fe]
        Value o =
                b.dotGeneral(
                        h,
                        f32(b, down),
                        new long[] {1},
                        new long[] {0},
                        new long[] {2},
                        new long[] {2});
        // o [E, T, D]; Σ_e combine[t,e] · o[e,t,:]
        return b.dotGeneral(
                combine, o, new long[] {0}, new long[] {1}, new long[] {1}, new long[] {0});
    }

    /**
     * The shared expert of Qwen-style MoE: {@code sigmoid(x · inputGate) · swiglu(x)}, {@code
     * inputGate [D]} gives one scalar per row.
     */
    public static Value sharedExpert(
            HloBuilder b, Value x, Value gate, Value up, Value down, Value inputGate) {
        Value y = Ffn.swiglu(b, x, gate, up, down);
        Value s =
                b.logistic(
                        b.dotGeneral(
                                x,
                                f32(b, inputGate),
                                new long[0],
                                new long[0],
                                new long[] {1},
                                new long[] {0}));
        return b.mul(y, b.broadcastInDim(s, new long[] {0}, HloBuilder.dims(y)));
    }

    private static Value f32(HloBuilder b, Value w) {
        return b.convert(w, FloatType.F32);
    }
}

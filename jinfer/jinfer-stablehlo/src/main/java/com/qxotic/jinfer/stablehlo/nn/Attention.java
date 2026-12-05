package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Grouped-query attention over a linear KV cache. Mirrors {@code FlashAttention.causalPrefill},
 * {@code slidingWindowPrefill} and {@code flashDecode}, together with the K/V cache writes the
 * models do around them ({@code Convert.f32ToF16Rows} at row {@code pos}).
 *
 * <p>Layouts are jinfer's: {@code q [T, H·hd]}, {@code k, v [T, Hkv·hd]}, caches {@code [Ctx,
 * Hkv·hd]} (f16 in jinfer, any float type here). Query head {@code h} reads KV head {@code h /
 * (H/Hkv)}. Row {@code i} of the batch sits at position {@code pos + i} and attends to cache slots
 * {@code j} with {@code j ≤ pos + i}, and {@code j > pos + i − window} when {@code window > 0}. A
 * bidirectional spec ({@code FlashAttention.bidirectionalPrefill}) lets every row attend to every
 * slot below {@code pos + count} (the whole prompt, which its callers read in one batch at {@code
 * pos = 0}); padding rows stay out of every real row's view either way.
 *
 * <p>The cache update uses {@code dynamic_update_slice}, which clamps its start so the update fits:
 * callers must keep {@code pos + T ≤ Ctx}, also for padded batches.
 *
 * <p>Padded batches: with a {@code count}, rows {@code i ≥ count} are padding and their cache slots
 * keep their previous contents. Their outputs are computed but meaningless. Real rows never attend
 * to them, since slot {@code pos + i} is past every real row's causal limit.
 */
public final class Attention {

    private Attention() {}

    /**
     * Head geometry, scale and mask of one attention layer. {@code batchKvF32}: the batch's own
     * rows are attended with their f32 K/V, earlier positions with the cache's (as {@code
     * FlashAttention.slidingWindowPrefill / flashDecode} given {@code batchK / batchV}); otherwise
     * every position is read back from the cache (as {@code FlashAttention.causalPrefill}).
     */
    public record Spec(
            int heads,
            int kvHeads,
            int headSize,
            float scale,
            int window,
            boolean causal,
            boolean batchKvF32) {
        public Spec {
            if (heads % kvHeads != 0) {
                throw new IllegalArgumentException(heads + " heads for " + kvHeads + " KV heads");
            }
        }

        /** Causal, no window, scale {@code 1/sqrt(headSize)}. */
        public static Spec causal(int heads, int kvHeads, int headSize) {
            return new Spec(
                    heads, kvHeads, headSize, (float) (1.0 / Math.sqrt(headSize)), 0, true, false);
        }

        public Spec withWindow(int window) {
            return new Spec(heads, kvHeads, headSize, scale, window, causal, batchKvF32);
        }

        /** Every row sees every real row of the batch (no window). */
        public Spec bidirectional() {
            return new Spec(heads, kvHeads, headSize, scale, 0, false, batchKvF32);
        }

        /** The batch's own rows attended with their f32 K/V, not the cache's rounded copy. */
        public Spec withBatchKvF32() {
            return new Spec(heads, kvHeads, headSize, scale, window, causal, true);
        }

        public int groups() {
            return heads / kvHeads;
        }

        public int queryDim() {
            return heads * headSize;
        }

        public int kvDim() {
            return kvHeads * headSize;
        }
    }

    /** The attention output {@code [T, H·hd]} (f32) and the updated caches. */
    public record Result(Value output, Value keyCache, Value valueCache) {}

    /**
     * Writes {@code k}, {@code v} at row {@code pos} of the caches, then attends {@code q} over
     * them. {@code pos} is a rank-0 {@code i32}.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos) {
        return gqa(b, s, q, k, v, keyCache, valueCache, pos, null);
    }

    /**
     * As {@link #gqa(HloBuilder, Spec, Value, Value, Value, Value, Value, Value)} for a padded
     * batch: only the first {@code count} rows (rank-0 {@code i32}, {@code 1 ≤ count ≤ T}) are
     * written to the caches. {@code count == null} writes all rows.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos,
            Value count) {
        long t = HloBuilder.dims(q)[0];
        long ctx = HloBuilder.dims(keyCache)[0];
        Value zero = b.scalar(IntegerType.I32, 0);
        List<Value> at = List.of(pos, zero);
        Value kc = b.dynamicUpdateSlice(keyCache, rowsToWrite(b, k, keyCache, at, count), at);
        Value vc = b.dynamicUpdateSlice(valueCache, rowsToWrite(b, v, valueCache, at, count), at);

        int kvh = s.kvHeads(), g = s.groups(), hd = s.headSize();
        Value keyRows = b.convert(kc, FloatType.F32), valueRows = b.convert(vc, FloatType.F32);
        if (s.batchKvF32()) {
            // rows past count (padding) land on slots no real row attends to
            keyRows = b.dynamicUpdateSlice(keyRows, b.convert(k, FloatType.F32), at);
            valueRows = b.dynamicUpdateSlice(valueRows, b.convert(v, FloatType.F32), at);
        }
        Value keys = b.reshape(keyRows, ctx, kvh, hd);
        Value values = b.reshape(valueRows, ctx, kvh, hd);
        Value qg = b.reshape(q, t, kvh, g, hd);

        // scores [Hkv, T, G, Ctx]
        Value scores =
                b.dotGeneral(
                        qg, keys, new long[] {1}, new long[] {1}, new long[] {3}, new long[] {2});
        scores = b.mulScalar(scores, s.scale());
        long[] sd = {kvh, t, g, ctx};

        // mask: j <= pos + i (and j > pos + i - window); bidirectional: j < pos + count
        Value col = b.iota(IntegerType.I32, 3, sd);
        Value allowed;
        if (!s.causal()) {
            Value end = b.add(pos, count != null ? count : b.scalar(IntegerType.I32, t));
            allowed = b.compare(Cmp.LT, col, b.broadcastInDim(end, new long[0], sd));
        } else {
            allowed = causalMask(b, s, pos, col, sd);
        }
        Value masked = b.select(allowed, scores, b.splatLike(scores, Double.NEGATIVE_INFINITY));

        // softmax over Ctx
        long[] keep = {0, 1, 2};
        Value m = b.broadcastInDim(b.reduceMax(masked, 3), keep, sd);
        Value e = b.exp(b.sub(masked, m));
        Value p = b.div(e, b.broadcastInDim(b.reduceSum(e, 3), keep, sd));

        // [Hkv, T, G, hd] -> [T, Hkv, G, hd] -> [T, H·hd]
        Value o =
                b.dotGeneral(
                        p, values, new long[] {0}, new long[] {1}, new long[] {3}, new long[] {0});
        Value out = b.reshape(b.transpose(o, 1, 0, 2, 3), t, s.queryDim());
        return new Result(out, kc, vc);
    }

    /** {@code j ≤ pos + i}, and {@code j > pos + i − window} with a window. */
    private static Value causalMask(HloBuilder b, Spec s, Value pos, Value col, long[] sd) {
        Value row = b.iota(IntegerType.I32, 1, sd);
        Value posI = b.add(row, b.broadcastInDim(pos, new long[0], sd));
        Value allowed = b.compare(Cmp.LE, col, posI);
        if (s.window() > 0) {
            Value lower = b.add(posI, b.constant(HloBuilder.type(posI), -s.window()));
            allowed = b.and(allowed, b.compare(Cmp.GT, col, lower));
        }
        return allowed;
    }

    /**
     * The {@code [T, kvDim]} block written at {@code at}: {@code x} in the cache's element type,
     * with rows {@code ≥ count} replaced by the cache's current rows (no change there).
     */
    private static Value rowsToWrite(
            HloBuilder b, Value x, Value cache, List<Value> at, Value count) {
        ElementType cacheType = HloBuilder.type(cache).elementType();
        Value fresh = b.convert(x, cacheType);
        if (count == null) {
            return fresh;
        }
        long[] d = HloBuilder.dims(x);
        Value old = b.dynamicSlice(cache, at, d);
        Value row = b.iota(IntegerType.I32, 0, d);
        Value real = b.compare(Cmp.LT, row, b.broadcastInDim(count, new long[0], d));
        return b.select(real, fresh, old);
    }
}

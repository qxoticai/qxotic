package com.qxotic.jinfer.stablehlo.models.llama;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.LlmProgram;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Exports a Llama-family model ({@code llama}, {@code mistral3}, {@code minicpm}, {@code smollm3}
 * as {@code Llama} reads them) as StableHLO, with the calling contract of {@link LlmProgram}:
 * embedding × {@code embeddingScale}; per layer pre-norm GQA attention (optional biases,
 * interleaved RoPE on {@code ropeHalf} lanes, skipped on SmolLM3's NoPE layers, query × the
 * per-position attention temperature, scale {@code attentionScale()}, f16 linear KV cache) and
 * SwiGLU FFN (optional biases), each added back × {@code residualScale}; final RMS-norm, the output
 * head, logits ÷ {@code logitScale}.
 *
 * <p>Mirrors the Java attention exactly: layers {@code 0..L−2} attend the batch's own rows with
 * their f32 K/V ({@code FlashAttention.slidingWindowPrefill / flashDecode} with {@code batchK /
 * batchV}); the last layer is {@code Llama}'s lazy tail, which writes every row's K/V and then
 * finishes the queried row reading all positions from the f16 cache.
 */
public final class LlamaHloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code rope}: the schedule {@code Llama.buildRope} returns for the checkpoint
     * ({@code null}: {@code RoPE.plain(ropeDimensionCount, ropeTheta)}); {@code biases}: the bias
     * tensors the checkpoint has (e.g. {@code blk.0.attn_q.bias}), see {@link #biasesOf}.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            RoPE.Schedule rope,
            Set<String> biases) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), null, Set.of());
        }

        public Options {
            formats = Map.copyOf(formats);
            biases = Set.copyOf(biases);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, rope, biases);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, rope, biases);
        }

        public Options withRope(RoPE.Schedule rope) {
            return new Options(contextCapacity, rowCounts, weightType, formats, rope, biases);
        }

        public Options withBiases(Set<String> biases) {
            return new Options(contextCapacity, rowCounts, weightType, formats, rope, biases);
        }

        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** The bias tensor names {@code Llama.loadLayer} would read, among {@code tensorNames}. */
    public static Set<String> biasesOf(Set<String> tensorNames) {
        Set<String> out = new java.util.HashSet<>();
        for (String n : tensorNames) {
            if (n.startsWith("blk.") && n.endsWith(".bias")) {
                out.add(n);
            }
        }
        return out;
    }

    private final Llama.Configuration c;
    private final Options options;
    private final RoPE.Schedule rope;

    private LlamaHloExporter(Llama.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.rope =
                options.rope() != null
                        ? options.rope()
                        : RoPE.plain(c.ropeDimensionCount(), c.ropeTheta());
    }

    /** The program and its manifest. */
    public static ExportedModel export(Llama.Configuration c, Options options) {
        LlamaHloExporter e = new LlamaHloExporter(c, options);
        return LlmProgram.export(
                "llama",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private void bias(List<Slot> s, String name, long width) {
        if (options.biases().contains(name)) {
            s.add(new Slot(name, TensorType.of(FloatType.F32, width)));
        }
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), q = c.queryDim(), kv = c.kvDim(), f = c.hiddenDim();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", q, dim));
            bias(s, p + "attn_q.bias", q);
            s.add(slot(p + "attn_k.weight", kv, dim));
            bias(s, p + "attn_k.bias", kv);
            s.add(slot(p + "attn_v.weight", kv, dim));
            bias(s, p + "attn_v.bias", kv);
            s.add(slot(p + "attn_output.weight", dim, q));
            bias(s, p + "attn_output.bias", dim);
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate.weight", f, dim));
            bias(s, p + "ffn_gate.bias", f);
            s.add(slot(p + "ffn_up.weight", f, dim));
            bias(s, p + "ffn_up.bias", f);
            s.add(slot(p + "ffn_down.weight", dim, f));
            bias(s, p + "ffn_down.bias", dim);
        }
        return s;
    }

    /** {@code Llama.State}'s caches: per layer, K then V, {@code [Ctx, kvDim]} f16. */
    private List<Slot> stateSlots() {
        TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), c.kvDim());
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            s.add(new Slot("blk." + l + ".key_cache", cache));
            s.add(new Slot("blk." + l + ".value_cache", cache));
        }
        return s;
    }

    /** {@code x · Wᵀ (+ b)} for weight {@code <p><kind>.weight} and its optional bias. */
    private Value linear(LlmProgram.Entry e, String p, String kind, Value x) {
        WeightValues w = e.weights();
        Value y = w.linear(p + kind + ".weight", x);
        String bias = p + kind + ".bias";
        if (!options.biases().contains(bias)) {
            return y;
        }
        HloBuilder b = e.b();
        return b.add(y, b.broadcastInDim(w.get(bias), new long[] {1}, HloBuilder.dims(y)));
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        Value x = w.rows("token_embd.weight", e.tokens());
        if (c.embeddingScale() != 1.0f) {
            x = b.mulScalar(x, c.embeddingScale());
        }
        Value[] cs = Rope.cosSin(b, e.positions(), Rope.Tables.of(rope, c.ropeHalf()));
        Value temp = attentionTemperature(e);
        int last = c.numberOfLayers() - 1;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            x = residual(b, x, attention(e, l, p, h, cs, temp, l < last));
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            Value g = linear(e, p, "ffn_gate", h);
            Value u = linear(e, p, "ffn_up", h);
            x = residual(b, x, linear(e, p, "ffn_down", b.mul(b.silu(g), u)));
        }
        Value normed = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        Value logits = w.linear("output.weight", normed);
        // Ops.divideInPlace: a true division, not a multiply by the reciprocal
        return c.logitScale() != 1.0f ? b.div(logits, b.splatLike(logits, c.logitScale())) : logits;
    }

    /** {@code x + residualScale · branch} ({@code Ops.addScaledRows}). */
    private Value residual(HloBuilder b, Value x, Value branch) {
        float s = c.residualScale();
        return b.add(x, s != 1.0f ? b.mulScalar(branch, s) : branch);
    }

    /**
     * {@code Configuration.attnTemp(pos)} per row, {@code [rows]} f32, or {@code null} when
     * disabled: {@code log(floor(pos / floorScale) + 1) · scale + 1}.
     */
    private Value attentionTemperature(LlmProgram.Entry e) {
        if (c.attnTempScale() == 0f || c.attnTempFloorScale() <= 0) {
            return null;
        }
        HloBuilder b = e.b();
        Value positions = e.positions();
        Value buckets =
                b.div(positions, b.splatLike(positions, c.attnTempFloorScale())); // floor (≥ 0)
        Value f = b.addScalar(b.convert(buckets, FloatType.F32), 1.0);
        return b.addScalar(b.mulScalar(b.log(f), c.attnTempScale()), 1.0);
    }

    private Value attention(
            LlmProgram.Entry e,
            int layer,
            String p,
            Value h,
            Value[] cs,
            Value temp,
            boolean batchKvF32) {
        HloBuilder b = e.b();
        int rows = e.rows(), heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads();
        int hd = c.headSize();
        Value q = b.reshape(linear(e, p, "attn_q", h), rows, heads, hd);
        Value k = b.reshape(linear(e, p, "attn_k", h), rows, kvHeads, hd);
        Value v = linear(e, p, "attn_v", h);
        if (c.useRope(layer)) {
            q = Rope.interleaved(b, q, cs[0], cs[1]);
            k = Rope.interleaved(b, k, cs[0], cs[1]);
        }
        Value q2 = b.reshape(q, rows, c.queryDim());
        if (temp != null) {
            q2 = b.mul(q2, b.broadcastInDim(temp, new long[] {0}, rows, c.queryDim()));
        }
        Attention.Spec spec =
                new Attention.Spec(heads, kvHeads, hd, c.attentionScale(), 0, true, false);
        // layers 0..L−2: the batch's own K/V in f32; the last layer is the lazy tail (cache only)
        if (batchKvF32) {
            spec = spec.withBatchKvF32();
        }
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        q2,
                        b.reshape(k, rows, c.kvDim()),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return linear(e, p, "attn_output", r.output());
    }
}

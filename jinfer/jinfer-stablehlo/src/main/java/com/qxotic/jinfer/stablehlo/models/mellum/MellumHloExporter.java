package com.qxotic.jinfer.stablehlo.models.mellum;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.mellum.Mellum;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Moe;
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

/**
 * Exports Mellum ({@code Mellum.forward}) as StableHLO, with the calling contract of {@link
 * LlmProgram}: per layer pre-norm GQA attention (per-head Q/K RMS-norm, NeoX RoPE on the whole
 * head: YaRN on full-attention layers, plain on sliding-window layers; the batch's own K/V in f32;
 * a window of {@code slidingWindow} positions on the {@code isSwa} layers) and a pre-norm MoE block
 * (router softmax → top-k → renormalized, SwiGLU experts, no shared expert); final RMS-norm and the
 * output head.
 *
 * <p>Norms: {@code Norms.rmsnormRowsGgml} sums the squares in double; the value is the plain
 * RMS-norm's, {@link Norm#rms}.
 *
 * <p>KV caches: every layer gets a linear {@code [Ctx, kvDim]} f16 cache, also the window layers
 * (Java keeps a ring of {@code min(Ctx, W)} slots there). The window mask keeps the logits equal;
 * only memory is spent. Checkpoints still interoperate with {@code MellumCheckpointCodec} through
 * {@code KvCheckpoints}: its blob holds one row per position for every layer.
 */
public final class MellumHloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code moe}: how experts are evaluated ({@link Moe.Impl#AUTO}).
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), Moe.Impl.AUTO);
        }

        public Options {
            formats = Map.copyOf(formats);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, moe);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(contextCapacity, rowCounts, weightType, formats, impl);
        }

        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    private final Mellum.Configuration c;
    private final Options options;
    private final int qDim, kvDim;

    private MellumHloExporter(Mellum.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
    }

    /** The program and its manifest. */
    public static ExportedModel export(Mellum.Configuration c, Options options) {
        MellumHloExporter e = new MellumHloExporter(c, options);
        return LlmProgram.export(
                "mellum",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    /** The full-attention layers' schedule, as {@code Mellum.loadWeights} builds it. */
    static RoPE.Schedule fullRope(Mellum.Configuration c) {
        return c.ropeScalingFactor() == 1f
                ? RoPE.plain(c.headSize(), c.ropeTheta())
                : RoPE.yarn(
                        c.headSize(),
                        c.ropeTheta(),
                        c.ropeScalingFactor(),
                        c.ropeOriginalContext(),
                        32f,
                        1f,
                        1f,
                        c.ropeAttentionFactor());
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), e = c.expertCount(), fe = c.expertFeedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", qDim, dim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            s.add(slot(p + "attn_output.weight", dim, qDim));
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate_inp.weight", e, dim));
            s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
        }
        return s;
    }

    /** Per layer, K then V, {@code [Ctx, kvDim]} f16 (linear also on window layers). */
    private List<Slot> stateSlots() {
        TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), kvDim);
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            s.add(new Slot("blk." + l + ".key_cache", cache));
            s.add(new Slot("blk." + l + ".value_cache", cache));
        }
        return s;
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int lanes = c.headSize() / 2;
        Value positions = e.positions();
        Value[] full = Rope.cosSin(b, positions, Rope.Tables.of(fullRope(c), lanes));
        Value[] swa =
                Rope.cosSin(
                        b,
                        positions,
                        Rope.Tables.of(RoPE.plain(c.headSize(), c.ropeTheta()), lanes));
        Value x = w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            boolean window = c.isSwa()[l];
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            x = b.add(x, attention(e, p, h, window ? swa : full, window));
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            Moe.Routing r = Moe.route(b, h, w.get(p + "ffn_gate_inp.weight"), c.expertUsedCount());
            x =
                    b.add(
                            x,
                            Moe.experts(
                                    b,
                                    options.moe(),
                                    h,
                                    r,
                                    w.get(p + "ffn_gate_exps.weight"),
                                    w.get(p + "ffn_up_exps.weight"),
                                    w.get(p + "ffn_down_exps.weight")));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
    }

    private Value attention(LlmProgram.Entry e, String p, Value h, Value[] cs, boolean window) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads();
        int hd = c.headSize();
        float eps = c.rmsNormEps();
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        Value k = b.reshape(w.linear(p + "attn_k.weight", h), rows, kvHeads, hd);
        Value v = w.linear(p + "attn_v.weight", h);
        q = Rope.neox(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Attention.Spec spec = Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32();
        if (window) {
            spec = spec.withWindow(c.slidingWindow());
        }
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        b.reshape(q, rows, qDim),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return w.linear(p + "attn_output.weight", r.output());
    }
}

package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.DeltaNet;
import com.qxotic.jinfer.stablehlo.nn.Hadamard;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.LlmProgram;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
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
 * Exports a Qwen3.5 text model ({@code Qwen35.forward} without media or Hadamard folding) as
 * StableHLO: {@code @decode} for one token and a padded {@code @prefill_<T>} per prefill bucket
 * {@code T} (reads {@code count ≤ T} tokens), see {@link ProgramManifest} for the signatures. Only
 * the {@link Qwen35.Configuration} is needed, not the weights.
 *
 * <p>Supported: dense FFN, MoE (softmax top-k routing, shared expert with input gate), full
 * attention with Q gate, per-head Q/K norm and partial NeoX RoPE, Gated DeltaNet layers with conv
 * and recurrent state. The MTP (nextn) layer of a checkpoint is not exported: like {@code
 * Qwen35.forward}, the program runs the {@code numberOfLayers} trunk layers only (drafting is plan
 * §8.1). A non-causal checkpoint ({@code causalAttention == false}, decision checkpoints) gets
 * bidirectional full-attention layers: like {@code Qwen35}, callers read a whole prompt in one call
 * at {@code pos = 0} (the Gated DeltaNet layers stay causal). A Prism checkpoint ({@link
 * PrismRotation}, {@link Options#withRotation}) gets the inputs of its folded projections rotated
 * and its embedding rows rotated back, as {@code Qwen35} does. Not yet: media rows.
 */
public final class Qwen35HloExporter {

    /**
     * {@code contextCapacity}: KV cache rows (callers keep {@code pos + T ≤ contextCapacity});
     * {@code rowCounts}: one entry function per batch size, {@code decode} for 1, the padded {@code
     * prefill_<T>} otherwise; {@code weightType}: the element type of the weight arguments
     * (converted to f32 in the program); {@code moe}: how MoE layers evaluate their experts ({@link
     * Moe.Impl#AUTO}: per entry function, gather for decode, dense for large buckets); {@code
     * formats}: per weight name, a storage format overriding {@code weightType} (plan §4 {@code
     * RAW} mode: GGUF blocks passed as bytes, dequantized in the program, see {@link Quant});
     * {@code rotation}: a Prism checkpoint's folded Hadamard rotation, or {@code null}.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Moe.Impl moe,
            Map<String, Quant.Format> formats,
            PrismRotation rotation) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Moe.Impl.AUTO, Map.of(), null);
        }

        public Options {
            formats = Map.copyOf(formats);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(contextCapacity, rowCounts, weightType, impl, formats, rotation);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, moe, formats, rotation);
        }

        /** Weights named in {@code formats} stored in that format (e.g. GGUF block bytes). */
        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, moe, formats, rotation);
        }

        /** A Prism checkpoint's folded rotation ({@link PrismRotation#read}), or {@code null}. */
        public Options withRotation(PrismRotation rotation) {
            return new Options(contextCapacity, rowCounts, weightType, moe, formats, rotation);
        }

        /** The storage format of weight {@code name}. */
        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    private final Qwen35.Configuration c;
    private final Options options;
    private final int qDim, kvDim, convChannels, headVDim;

    private Qwen35HloExporter(Qwen35.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
        this.headVDim = c.ssmInnerSize() / c.ssmTimeStepRank();
        this.convChannels = c.ssmInnerSize() + 2 * c.ssmGroupCount() * c.ssmStateSize();
        if (options.rotation() != null && c.expertCount() > 0) {
            throw new UnsupportedOperationException("a Hadamard-folded MoE checkpoint");
        }
        if (c.ssmStateSize() != headVDim) {
            throw new UnsupportedOperationException(
                    "ssm state size " + c.ssmStateSize() + " != head size " + headVDim);
        }
    }

    /** The program and its manifest. */
    public static ExportedModel export(Qwen35.Configuration c, Options options) {
        return new Qwen35HloExporter(c, options).build();
    }

    private ExportedModel build() {
        List<Slot> weights = weightSlots();
        List<Slot> state = stateSlots();
        return LlmProgram.export(
                "qwen35",
                options.contextCapacity(),
                options.rowCounts(),
                weights,
                state,
                options::format,
                this::body);
    }

    // ------------------------------------------------------------ manifest

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "post_attention_norm.weight", dim));
            if (c.isFullAttention()[l]) {
                s.add(slot(p + "attn_q.weight", 2L * qDim, dim));
                s.add(slot(p + "attn_k.weight", kvDim, dim));
                s.add(slot(p + "attn_v.weight", kvDim, dim));
                s.add(slot(p + "attn_output.weight", dim, qDim));
                s.add(slot(p + "attn_q_norm.weight", c.headSize()));
                s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            } else {
                int hs = c.ssmTimeStepRank();
                s.add(slot(p + "attn_qkv.weight", convChannels, dim));
                s.add(slot(p + "attn_gate.weight", c.ssmInnerSize(), dim));
                s.add(slot(p + "ssm_alpha.weight", hs, dim));
                s.add(slot(p + "ssm_beta.weight", hs, dim));
                s.add(slot(p + "ssm_out.weight", dim, c.ssmInnerSize()));
                s.add(slot(p + "ssm_conv1d.weight", convChannels, c.ssmConvKernel()));
                s.add(slot(p + "ssm_a", hs));
                s.add(slot(p + "ssm_dt.bias", hs));
                s.add(slot(p + "ssm_norm.weight", headVDim));
            }
            if (c.expertCount() > 0) {
                int e = c.expertCount(), fe = c.expertFeedForwardLength();
                s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
                int fs = c.expertSharedFeedForwardLength();
                if (fs > 0) {
                    s.add(slot(p + "ffn_gate_shexp.weight", fs, dim));
                    s.add(slot(p + "ffn_up_shexp.weight", fs, dim));
                    s.add(slot(p + "ffn_down_shexp.weight", dim, fs));
                    s.add(slot(p + "ffn_gate_inp_shexp.weight", dim));
                }
            } else {
                s.add(slot(p + "ffn_gate.weight", c.hiddenDim(), dim));
                s.add(slot(p + "ffn_up.weight", c.hiddenDim(), dim));
                s.add(slot(p + "ffn_down.weight", dim, c.hiddenDim()));
            }
        }
        return s;
    }

    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isFullAttention()[l]) {
                TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), kvDim);
                s.add(new Slot(p + "key_cache", cache));
                s.add(new Slot(p + "value_cache", cache));
            } else {
                int hs = c.ssmTimeStepRank();
                s.add(
                        new Slot(
                                p + "conv_state",
                                TensorType.of(FloatType.F32, c.ssmConvKernel() - 1, convChannels)));
                s.add(
                        new Slot(
                                p + "recurrent_state",
                                TensorType.of(FloatType.F32, hs, headVDim, headVDim)));
            }
        }
        return s;
    }

    // ------------------------------------------------------------ forward

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues wv = e.weights();
        Map<String, Value> state = e.state();
        Value tokens = e.tokens(), pos = e.pos(), count = e.count();
        int rows = e.rows();
        float eps = c.rmsNormEps();

        Value x = wv.rows("token_embd.weight", tokens);
        if (options.rotation() != null) {
            PrismRotation r = options.rotation();
            x = Hadamard.inverse(b, x, r.factor(c.embeddingLength()), r.block());
        }
        Value positions = e.positions();
        int ropeDim = c.ropeDimensionCount();
        Value[] cs =
                Rope.cosSin(
                        b,
                        positions,
                        Rope.Tables.of(RoPE.plain(ropeDim, c.ropeTheta()), ropeDim / 2));

        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, wv.get(p + "attn_norm.weight"), eps);
            Value branch =
                    c.isFullAttention()[l]
                            ? attention(b, wv, state, p, h, cs, pos, count, rows)
                            : delta(b, wv, state, p, h, count);
            x = b.add(x, branch);
            h = Norm.rms(b, x, wv.get(p + "post_attention_norm.weight"), eps);
            x = b.add(x, ffn(b, wv, p, h));
        }
        Value last = e.lastRow(x);
        Value logits =
                wv.linear(
                        "output.weight",
                        folded(
                                b,
                                Norm.rms(b, last, wv.get("output_norm.weight"), eps),
                                c.embeddingLength()));
        return logits;
    }

    private Value ffn(HloBuilder b, WeightValues wv, String p, Value h) {
        if (c.expertCount() == 0) {
            Value hf = folded(b, h, c.embeddingLength());
            Value g = wv.linear(p + "ffn_gate.weight", hf);
            Value u = wv.linear(p + "ffn_up.weight", hf);
            return wv.linear(p + "ffn_down.weight", folded(b, b.mul(b.silu(g), u), c.hiddenDim()));
        }
        Moe.Routing r = Moe.route(b, h, wv.get(p + "ffn_gate_inp.weight"), c.expertUsedCount());
        Value y =
                Moe.experts(
                        b,
                        options.moe(),
                        h,
                        r,
                        wv.get(p + "ffn_gate_exps.weight"),
                        wv.get(p + "ffn_up_exps.weight"),
                        wv.get(p + "ffn_down_exps.weight"));
        if (c.expertSharedFeedForwardLength() == 0) {
            return y;
        }
        return b.add(
                y,
                Moe.sharedExpert(
                        b,
                        h,
                        wv.get(p + "ffn_gate_shexp.weight"),
                        wv.get(p + "ffn_up_shexp.weight"),
                        wv.get(p + "ffn_down_shexp.weight"),
                        wv.get(p + "ffn_gate_inp_shexp.weight")));
    }

    private Value attention(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            String p,
            Value h,
            Value[] cs,
            Value pos,
            Value count,
            int rows) {
        int heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads(), hd = c.headSize();
        float eps = c.rmsNormEps();
        // per head [Q(hd), gate(hd)]
        Value hf = folded(b, h, c.embeddingLength());
        Value packed = b.reshape(wv.linear(p + "attn_q.weight", hf), rows, heads, 2, hd);
        Value q = b.reshape(b.sliceAxis(packed, 2, 0, 1), rows, heads, hd);
        Value gate = b.reshape(b.sliceAxis(packed, 2, 1, 2), rows, qDim);
        Value k = b.reshape(wv.linear(p + "attn_k.weight", hf), rows, kvHeads, hd);
        Value v = wv.linear(p + "attn_v.weight", hf);
        q = Rope.neox(b, Norm.rms(b, q, wv.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, wv.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Attention.Result r =
                Attention.gqa(
                        b,
                        c.causalAttention()
                                ? Attention.Spec.causal(heads, kvHeads, hd)
                                : Attention.Spec.causal(heads, kvHeads, hd).bidirectional(),
                        b.reshape(q, rows, qDim),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        pos,
                        count);
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        Value gated = b.mul(r.output(), b.logistic(gate));
        return wv.linear(p + "attn_output.weight", folded(b, gated, qDim));
    }

    private Value delta(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            String p,
            Value h,
            Value count) {
        DeltaNet.Spec s =
                new DeltaNet.Spec(
                        c.ssmGroupCount(),
                        c.ssmTimeStepRank(),
                        headVDim,
                        c.ssmConvKernel(),
                        c.rmsNormEps());
        Value hf = folded(b, h, c.embeddingLength());
        Value qkv = wv.linear(p + "attn_qkv.weight", hf);
        Value z = wv.linear(p + "attn_gate.weight", hf);
        Value alpha = wv.linear(p + "ssm_alpha.weight", h);
        Value beta = wv.linear(p + "ssm_beta.weight", h);
        Value taps = b.convert(wv.get(p + "ssm_conv1d.weight"), FloatType.F32);
        Value[] conv = DeltaNet.causalConvSilu(b, qkv, taps, state.get(p + "conv_state"), count);
        Value[] qkvh = DeltaNet.prepareQkv(b, s, conv[0]);
        Value[] gates =
                DeltaNet.gates(
                        b,
                        alpha,
                        beta,
                        b.convert(wv.get(p + "ssm_dt.bias"), FloatType.F32),
                        b.convert(wv.get(p + "ssm_a"), FloatType.F32));
        Value[] scan =
                DeltaNet.scan(
                        b,
                        qkvh[0],
                        qkvh[1],
                        qkvh[2],
                        gates[0],
                        gates[1],
                        state.get(p + "recurrent_state"),
                        count);
        state.put(p + "conv_state", conv[1]);
        state.put(p + "recurrent_state", scan[1]);
        Value out =
                DeltaNet.postNorm(
                        b,
                        scan[0],
                        z,
                        b.convert(wv.get(p + "ssm_norm.weight"), FloatType.F32),
                        c.rmsNormEps());
        PrismRotation r = options.rotation();
        if (r != null) {
            int inner = c.ssmInnerSize();
            out =
                    r.repeats() > 1
                            ? Hadamard.forwardGrouped(
                                    b,
                                    out,
                                    r.factor(inner),
                                    r.block(),
                                    headVDim,
                                    c.ssmGroupCount(),
                                    r.repeats())
                            : Hadamard.forward(b, out, r.factor(inner), r.block());
        }
        return wv.linear(p + "ssm_out.weight", out);
    }

    /** The input of a folded projection: {@code x} itself, or {@code H·(D·x)} for Prism. */
    private Value folded(HloBuilder b, Value x, int width) {
        PrismRotation r = options.rotation();
        return r == null ? x : Hadamard.forward(b, x, r.factor(width), r.block());
    }
}

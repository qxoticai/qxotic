package com.qxotic.jinfer.stablehlo.models.qwen3;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.qwen3.Qwen3;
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

/**
 * Exports a Qwen3 dense model ({@code Qwen3.forward} for one sequence) as StableHLO, with the
 * calling contract of {@link LlmProgram}: pre-norm GQA attention with per-head Q/K RMS-norm and
 * NeoX RoPE on {@code ropeDim} of each head, f16 linear KV cache, SwiGLU FFN, final RMS-norm and
 * the output head ({@code output.weight}, or the token embedding when the checkpoint ties them, see
 * {@code GgufWeights.TIED_OUTPUT}).
 *
 * <p>Not exported: packed multi-sequence batches ({@code Batch.Input.Sequences}, the embedding /
 * reranker paths), whose positions restart per sequence.
 */
public final class Qwen3HloExporter {

    /**
     * {@code contextCapacity}: KV cache rows; {@code rowCounts}: one entry per batch size ({@code
     * decode} for 1, padded {@code prefill_N} otherwise); {@code weightType}: element type of the
     * float weight arguments; {@code formats}: per weight name, a storage format overriding it
     * ({@code RAW} GGUF blocks); {@code rope}: the RoPE schedule, {@code null} for {@code
     * RoPE.plain(headSize, ropeTheta)} (a checkpoint with {@code rope_freqs.weight} needs {@code
     * RoPE.withFreqFactors}, as {@code Qwen3.loadWeights} builds it).
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            RoPE.Schedule rope) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), null);
        }

        public Options {
            formats = Map.copyOf(formats);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, rope);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, rope);
        }

        public Options withRope(RoPE.Schedule rope) {
            return new Options(contextCapacity, rowCounts, weightType, formats, rope);
        }

        /** The storage format of weight {@code name}. */
        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    private final Qwen3.Configuration c;
    private final Options options;
    private final RoPE.Schedule rope;

    private Qwen3HloExporter(Qwen3.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.rope =
                options.rope() != null ? options.rope() : RoPE.plain(c.headSize(), c.ropeTheta());
    }

    /** The program and its manifest. */
    public static ExportedModel export(Qwen3.Configuration c, Options options) {
        Qwen3HloExporter e = new Qwen3HloExporter(c, options);
        return LlmProgram.export(
                "qwen3",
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
            s.add(slot(p + "attn_k.weight", kv, dim));
            s.add(slot(p + "attn_v.weight", kv, dim));
            s.add(slot(p + "attn_output.weight", dim, q));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate.weight", f, dim));
            s.add(slot(p + "ffn_up.weight", f, dim));
            s.add(slot(p + "ffn_down.weight", dim, f));
        }
        return s;
    }

    /** {@code Qwen3.State}'s caches: per layer, K then V, {@code [Ctx, kvDim]} f16. */
    private List<Slot> stateSlots() {
        TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), c.kvDim());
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
        Value x = w.rows("token_embd.weight", e.tokens());
        Value[] cs = Rope.cosSin(b, e.positions(), Rope.Tables.of(rope, c.ropeDim() / 2));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            x = b.add(x, attention(e, p, Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps), cs));
            Value h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            Value g = w.linear(p + "ffn_gate.weight", h);
            Value u = w.linear(p + "ffn_up.weight", h);
            x = b.add(x, w.linear(p + "ffn_down.weight", b.mul(b.silu(g), u)));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
    }

    private Value attention(LlmProgram.Entry e, String p, Value h, Value[] cs) {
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
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        // Qwen3's kernels read the chunk's own K/V in f32
                        Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32(),
                        b.reshape(q, rows, c.queryDim()),
                        b.reshape(k, rows, c.kvDim()),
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

package com.qxotic.jinfer.models.clipstral;

import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.FastMath;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Map;

/**
 * The transformer stack the text and vision towers share: pre-norm blocks of RMSNorm, attention
 * over interleaved-pair RoPE and a SwiGLU feed-forward, no biases. The text tower runs it causally,
 * the vision tower bidirectionally; the caller fills the rotary tables, one row per input row.
 */
final class Encoder {
    record Layer(
            MemoryView<MemorySegment> attentionNorm,
            MemoryView<MemorySegment> query,
            MemoryView<MemorySegment> key,
            MemoryView<MemorySegment> value,
            MemoryView<MemorySegment> output,
            MemoryView<MemorySegment> feedForwardNorm,
            MemoryView<MemorySegment> gate,
            MemoryView<MemorySegment> up,
            MemoryView<MemorySegment> down) {}

    final Layer[] layers;
    final int width, hidden, head;
    final float eps;

    /**
     * The {@code count} layers under {@code prefix}, e.g. {@code blk.}, with heads of {@code head}.
     * llama.cpp names a text model's block norms and attention output otherwise than a clip
     * tower's, so the caller says which.
     */
    Encoder(
            Map<String, MemoryView<MemorySegment>> tensors,
            String prefix,
            String attentionNorm,
            String output,
            String feedForwardNorm,
            int count,
            int head,
            float eps) {
        this.head = head;
        this.eps = eps;
        layers = new Layer[count];
        for (int l = 0; l < count; l++) {
            String p = prefix + l + ".";
            layers[l] =
                    new Layer(
                            ModelLoader.requireF32(tensors, p + attentionNorm + ".weight"),
                            ModelLoader.require(tensors, p + "attn_q.weight"),
                            ModelLoader.require(tensors, p + "attn_k.weight"),
                            ModelLoader.require(tensors, p + "attn_v.weight"),
                            ModelLoader.require(tensors, p + output + ".weight"),
                            ModelLoader.requireF32(tensors, p + feedForwardNorm + ".weight"),
                            ModelLoader.require(tensors, p + "ffn_gate.weight"),
                            ModelLoader.require(tensors, p + "ffn_up.weight"),
                            ModelLoader.require(tensors, p + "ffn_down.weight"));
        }
        width = (int) layers[0].attentionNorm.shape().size();
        hidden = rows(layers[0].gate);
        if (width % head != 0 || rows(layers[0].query) != width)
            throw new IllegalArgumentException(
                    prefix + ": width " + width + " is not whole heads of " + head);
    }

    /** The buffers of one pass of this stack over at most {@code rows} rows. */
    Scratch scratch(MemoryArena<MemorySegment> arena, int rows) {
        return new Scratch(arena, rows, width, hidden, head);
    }

    /** A weight matrix's output width. */
    static int rows(MemoryView<MemorySegment> weight) {
        return (int) weight.dataType().logicalShape(weight.shape()).flatAt(0);
    }

    /** {@code x} is the residual; {@code cos} and {@code sin} hold one row's rotary pairs. */
    static final class Scratch {
        final MemoryView<MemorySegment> x, normed, branch, query, key, value, mixed;
        final MemoryView<MemorySegment> hidden, hidden2, cos, sin;

        private Scratch(
                MemoryArena<MemorySegment> arena, int rows, int width, int hidden, int head) {
            x = Views.allocateF32(arena, rows, width);
            normed = Views.allocateF32(arena, rows, width);
            branch = Views.allocateF32(arena, rows, width);
            query = Views.allocateF32(arena, rows, width);
            key = Views.allocateF32(arena, rows, width);
            value = Views.allocateF32(arena, rows, width);
            mixed = Views.allocateF32(arena, rows, width);
            this.hidden = Views.allocateF32(arena, rows, hidden);
            hidden2 = Views.allocateF32(arena, rows, hidden);
            cos = Views.allocateF32(arena, rows, head / 2);
            sin = Views.allocateF32(arena, rows, head / 2);
        }
    }

    /**
     * Runs every layer over {@code s.x}, cut into independent sequences of {@code lengths}: each
     * row attends within its own sequence, to the rows up to itself when {@code causal}.
     */
    void forward(Scratch s, int[] lengths, boolean causal, String stage, Clipstral.Probe probe) {
        int n = Arrays.stream(lengths).sum(), heads = width / head;
        float scale = (float) (1 / Math.sqrt(head));
        for (int l = 0; l < layers.length; l++) {
            Layer w = layers[l];
            Norms.rmsnormRows(s.normed, s.x, w.attentionNorm, n, width, eps);
            MatMul.gemm(w.query, s.normed, s.query, n);
            MatMul.gemm(w.key, s.normed, s.key, n);
            MatMul.gemm(w.value, s.normed, s.value, n);
            Parallel.forLoop(
                    n,
                    r -> {
                        for (long at = (long) r * width, end = at + width; at < end; at += head) {
                            RoPE.applyInterleaved(s.query, at, r, s.cos, s.sin, head / 2);
                            RoPE.applyInterleaved(s.key, at, r, s.cos, s.sin, head / 2);
                        }
                    });
            for (int first = 0, i = 0; i < lengths.length; first += lengths[i++]) {
                int end = first + lengths[i];
                MemoryView<MemorySegment> q = s.query.slice(0, first, end);
                MemoryView<MemorySegment> out = s.mixed.slice(0, first, end);
                MemoryView<MemorySegment> k = s.key.slice(0, first, end);
                MemoryView<MemorySegment> v = s.value.slice(0, first, end);
                if (causal)
                    FlashAttention.causalPrefill(
                            q, out, k, v, heads, 0, lengths[i], head, width, width, 1, scale);
                else
                    FlashAttention.bidirectionalPrefill(
                            q, out, k, v, heads, lengths[i], head, width, width, 1, scale);
            }
            MatMul.gemm(w.output, s.mixed, s.branch, n);
            Ops.addRows(s.x, s.branch, n, width);

            Norms.rmsnormRows(s.normed, s.x, w.feedForwardNorm, n, width, eps);
            MatMul.gemm(w.gate, s.normed, s.hidden, n);
            MatMul.gemm(w.up, s.normed, s.hidden2, n);
            // SiLU through the exp sigmoid: the fused kernel's rational tanh is within 1e-5, and
            // the vision tower's outlier tokens amplify that a hundredfold past rounding
            Parallel.forLoop(
                    n,
                    r -> {
                        long at = (long) r * hidden;
                        Ops.mapInPlace(s.hidden, at, hidden, x -> x * FastMath.sigmoid(x));
                        Ops.multiplyInPlace(s.hidden, at, s.hidden2, at, hidden);
                    });
            MatMul.gemm(w.down, s.hidden, s.branch, n);
            Ops.addRows(s.x, s.branch, n, width);
            if (probe != null) probe.accept(stage + ".layer." + l, s.x, n);
        }
    }
}

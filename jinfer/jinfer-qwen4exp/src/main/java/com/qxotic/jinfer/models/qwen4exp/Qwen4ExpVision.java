package com.qxotic.jinfer.models.qwen4exp;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.function.ObjIntConsumer;

/**
 * Qwen3-VL vision tower and 2x2 spatial merger ({@code projector_type=qwen3vl_merger}) carried by
 * the Qwen4 mmproj: a fused-QKV ViT with a DUAL summed patch convolution, an absolute position
 * table bilinearly resized to the target grid, vision M-RoPE ({@code [yyyyxxxx]} per head),
 * tanh-GELU FFNs, and a final {mm.0 → GELU → mm.2} MLP over each 2x2 patch block.
 *
 * <p>Ported from llama.cpp's {@code clip_graph_qwen3vl}. The tower emits tokens in the 2x2-block
 * major order its mrope position table implies, so the merger is a plain contiguous copy.
 */
final class Qwen4ExpVision implements MediaProjector<Media.Image> {
    private final int minTokens, maxTokens;
    private final int patchSize,
            patchVector,
            visionDim,
            modelDim,
            headCount,
            headDim,
            ffnDim,
            merge,
            positionSide;
    private final float normEps;
    private final float[] imageMean, imageStd;
    private final MemoryView<MemorySegment> patch0, patch1, patchBias;
    private final MemoryView<MemorySegment> positionEmbedding;
    private final MemoryView<MemorySegment> postLnW, postLnB;
    private final Linear mm0, mm2;
    private final Layer[] layers;
    private final float[] invFreq;

    /** Where a test reads every block's output, llama.cpp's {@code layer_out}; null otherwise. */
    ObjIntConsumer<MemoryView<MemorySegment>> layerProbe;

    record Linear(
            MemoryView<MemorySegment> weight,
            MemoryView<MemorySegment> bias,
            int outputDim,
            int inputDim) {}

    record Layer(
            MemoryView<MemorySegment> ln1W,
            MemoryView<MemorySegment> ln1B,
            MemoryView<MemorySegment> qkvW,
            MemoryView<MemorySegment> qkvB,
            MemoryView<MemorySegment> attnOutW,
            MemoryView<MemorySegment> attnOutB,
            MemoryView<MemorySegment> ln2W,
            MemoryView<MemorySegment> ln2B,
            MemoryView<MemorySegment> ffnUpW,
            MemoryView<MemorySegment> ffnUpB,
            MemoryView<MemorySegment> ffnDownW,
            MemoryView<MemorySegment> ffnDownB) {}

    Qwen4ExpVision(
            int patchSize,
            int visionDim,
            int modelDim,
            int headCount,
            int ffnDim,
            int merge,
            int positionSide,
            float normEps,
            float[] imageMean,
            float[] imageStd,
            MemoryView<MemorySegment> patch0,
            MemoryView<MemorySegment> patch1,
            MemoryView<MemorySegment> patchBias,
            MemoryView<MemorySegment> positionEmbedding,
            MemoryView<MemorySegment> postLnW,
            MemoryView<MemorySegment> postLnB,
            Linear mm0,
            Linear mm2,
            Layer[] layers) {
        this(
                patchSize,
                visionDim,
                modelDim,
                headCount,
                ffnDim,
                merge,
                positionSide,
                normEps,
                imageMean,
                imageStd,
                patch0,
                patch1,
                patchBias,
                positionEmbedding,
                postLnW,
                postLnB,
                mm0,
                mm2,
                layers,
                Qwen4ExpVisionPreprocess.MIN_IMAGE_TOKENS,
                Qwen4ExpVisionPreprocess.MAX_IMAGE_TOKENS);
    }

    /** As above, an image resized to between {@code minTokens} and {@code maxTokens} rows. */
    Qwen4ExpVision(
            int patchSize,
            int visionDim,
            int modelDim,
            int headCount,
            int ffnDim,
            int merge,
            int positionSide,
            float normEps,
            float[] imageMean,
            float[] imageStd,
            MemoryView<MemorySegment> patch0,
            MemoryView<MemorySegment> patch1,
            MemoryView<MemorySegment> patchBias,
            MemoryView<MemorySegment> positionEmbedding,
            MemoryView<MemorySegment> postLnW,
            MemoryView<MemorySegment> postLnB,
            Linear mm0,
            Linear mm2,
            Layer[] layers,
            int minTokens,
            int maxTokens) {
        if (minTokens <= 0 || maxTokens < minTokens)
            throw new IllegalArgumentException(
                    "image tokens " + minTokens + ".." + maxTokens + " are not a range");
        this.minTokens = minTokens;
        this.maxTokens = maxTokens;
        if (patchSize <= 0
                || visionDim <= 0
                || modelDim <= 0
                || headCount <= 0
                || ffnDim <= 0
                || merge <= 1
                || positionSide <= 0
                || !(normEps > 0f)
                || !Float.isFinite(normEps))
            throw new IllegalArgumentException("vision dimensions must be positive");
        // the merger scratch and tokenX/tokenY assume 2x2 blocks (Qwen3-VL's only geometry)
        if (merge != 2) throw new IllegalArgumentException("unsupported spatial merge " + merge);
        if (visionDim % headCount != 0)
            throw new IllegalArgumentException(
                    "head_count " + headCount + " does not divide embedding_length " + visionDim);
        int headDim = visionDim / headCount;
        if (headDim % 4 != 0)
            throw new IllegalArgumentException(
                    "head_dim " + headDim + " must be divisible by 4 (vision M-RoPE sections)");

        this.patchSize = patchSize;
        this.patchVector = Math.multiplyExact(3, Math.multiplyExact(patchSize, patchSize));
        this.visionDim = visionDim;
        this.modelDim = modelDim;
        this.headCount = headCount;
        this.headDim = headDim;
        this.ffnDim = ffnDim;
        this.merge = merge;
        this.positionSide = positionSide;
        this.normEps = normEps;
        if (imageMean.length != 3 || imageStd.length != 3)
            throw new IllegalArgumentException("vision image mean/std must have three channels");
        for (int i = 0; i < 3; i++)
            if (!Float.isFinite(imageMean[i])
                    || !(imageStd[i] > 0f)
                    || !Float.isFinite(imageStd[i]))
                throw new IllegalArgumentException("invalid vision image mean/std");
        this.imageMean = imageMean.clone();
        this.imageStd = imageStd.clone();
        // The patch embedding runs as im2col + gemm, so the kernels follow MatMul's weight
        // contract (FP32/FP16/BF16) like every other gemm weight in the tower. The file stores
        // each kernel 4D [out, channel, ky, kx]; the contiguous flat view is the [out, in]
        // gemm matrix.
        this.patch0 = requirePatchKernel(patch0, "v.patch_embd.weight", visionDim, patchVector);
        this.patch1 = requirePatchKernel(patch1, "v.patch_embd.weight.1", visionDim, patchVector);
        this.patchBias = requireF32(patchBias, "v.patch_embd.bias", Shape.flat(visionDim));
        this.positionEmbedding =
                requireF32(
                        positionEmbedding,
                        "v.position_embd.weight",
                        Shape.flat(Math.multiplyExact(positionSide, positionSide), visionDim));
        this.postLnW = requireF32(postLnW, "v.post_ln.weight", Shape.flat(visionDim));
        this.postLnB = requireF32(postLnB, "v.post_ln.bias", Shape.flat(visionDim));
        this.mm0 = requireLinear(mm0, "mm.0");
        this.mm2 = requireLinear(mm2, "mm.2");
        if (this.mm0.inputDim() != Math.multiplyExact(Math.multiplyExact(merge, merge), visionDim)
                || this.mm2.inputDim() != this.mm0.outputDim()
                || this.mm2.outputDim() != modelDim)
            throw new IllegalArgumentException("invalid qwen3vl_merger projection geometry");
        this.layers = Objects.requireNonNull(layers, "layers").clone();
        for (int i = 0; i < this.layers.length; i++) validateLayer(this.layers[i], i);

        // ggml_rope_multi receives n_dims = headDim/2, so theta_scale is
        // base^(-2/(headDim/2)) and each M-RoPE section restarts its theta at base^0. Section 0
        // (j < headDim/4) reads tokenY, section 1 reads tokenX - the [yyyyxxxx] layout.
        this.invFreq = new float[headDim / 4];
        for (int j = 0; j < invFreq.length; j++)
            invFreq[j] = (float) Math.pow(10000.0, -2.0 * j / (headDim / 2.0));
    }

    @Override
    public int positions(Media.Image image) {
        int[] grid = mergedGrid(image);
        return Math.multiplyExact(grid[0], grid[1]);
    }

    /** The image's {width, height} in merged patches; the decoder sees one row per cell. */
    private int[] mergedGrid(Media.Image image) {
        Objects.requireNonNull(image, "image");
        int cell = Math.multiplyExact(patchSize, merge);
        int[] size =
                Qwen4ExpVisionPreprocess.smartResize(
                        image.width(), image.height(), cell, minTokens, maxTokens);
        return new int[] {size[0] / cell, size[1] / cell};
    }

    @Override
    public Batch.Positions decoderPositions(Media.Image image) {
        int[] grid = mergedGrid(image);
        int width = grid[0], height = grid[1];
        int[] positions = new int[Math.multiplyExact(3, Math.multiplyExact(width, height))];
        for (int row = 0; row < width * height; row++) {
            positions[row * 3 + 1] = row / width;
            positions[row * 3 + 2] = row % width;
        }
        return new Batch.Positions(3, positions, Math.max(width, height));
    }

    @Override
    public String planId() {
        return "qwen3vl patch="
                + patchSize
                + " merge="
                + merge
                + " pos="
                + positionSide
                + " decoder-mrope=3d"
                + " norm="
                + imageMean[0]
                + ","
                + imageMean[1]
                + ","
                + imageMean[2]
                + "/"
                + imageStd[0]
                + ","
                + imageStd[1]
                + ","
                + imageStd[2]
                + " tokens="
                + minTokens
                + ".."
                + maxTokens;
    }

    @Override
    public void project(Media.Image image, int maxChunkSize, Consumer<MemoryView<?>> sink) {
        Objects.requireNonNull(image, "image");
        Objects.requireNonNull(sink, "sink");
        if (maxChunkSize <= 0) throw new IllegalArgumentException("maxChunkSize must be positive");
        Views.checkAlive(patch0, "patch0"); // fail-fast on freed weights
        int[] size =
                Qwen4ExpVisionPreprocess.smartResize(
                        image.width(),
                        image.height(),
                        Math.multiplyExact(patchSize, merge),
                        minTokens,
                        maxTokens);
        int patchesX = size[0] / patchSize, patchesY = size[1] / patchSize;
        MemoryArena<MemorySegment> scratch = Arenas.newCrossThreadMemoryArena();
        try {
            MemoryView<MemorySegment> rows = encode(image, scratch, size, patchesX, patchesY);
            int count = Math.toIntExact(rows.shape().flatAt(0));
            for (int from = 0; from < count; from += maxChunkSize)
                sink.accept(rows.slice(0, from, Math.min(count, from + maxChunkSize)));
        } finally {
            Arenas.close(scratch);
        }
        Reference.reachabilityFence(this); // kernels read weights via raw bases; pin `this`
    }

    private MemoryView<MemorySegment> encode(
            Media.Image image,
            MemoryArena<MemorySegment> scratch,
            int[] size,
            int patchesX,
            int patchesY) {
        int nPos = Math.multiplyExact(patchesX, patchesY);
        int merged = nPos / Math.multiplyExact(merge, merge);
        float[] pixels =
                Qwen4ExpVisionPreprocess.normalize(image, size[0], size[1], imageMean, imageStd);
        int plane = Math.multiplyExact(size[0], size[1]);

        // the patch embedding is im2col + TWO gemms (one per kernel), with the im2col
        // rows built in the 2x2-block-major token order llama's spatial-merge permute implies;
        // do not "fix" this to raster - it is what makes the merger below a single contiguous
        // copy. im2col+gemm (rather than a scalar conv loop) is what lets the kernels keep their
        // FILE dtype: MatMul's shaped contract takes FP32/FP16/BF16/Q8_0 weights, so an F16
        // mmproj runs as F16 instead of being widened to F32 (F32's cost, F16's precision).
        int pp = Math.multiplyExact(patchSize, patchSize);
        MemoryView<MemorySegment> patchCols = Views.allocateF32(scratch, nPos, patchVector);
        MemoryView<MemorySegment> tokens = Views.allocateF32(scratch, nPos, visionDim);
        MemoryView<MemorySegment> patch1Out = Views.allocateF32(scratch, nPos, visionDim);
        MemoryView<MemorySegment> positions = resizePositions(scratch, patchesX, patchesY);
        Parallel.forLoop(
                nPos,
                t -> {
                    int py = tokenY(t, patchesX), px = tokenX(t, patchesX);
                    long row = (long) t * patchVector;
                    int base = (py * patchSize) * size[0] + px * patchSize;
                    for (int ky = 0; ky < patchSize; ky++) {
                        int rowOff = base + ky * size[0];
                        long xRow = row + (long) ky * patchSize;
                        for (int kx = 0; kx < patchSize; kx++) {
                            putF(patchCols, xRow + kx, pixels[rowOff + kx]);
                            putF(patchCols, xRow + pp + kx, pixels[plane + rowOff + kx]);
                            putF(patchCols, xRow + 2 * pp + kx, pixels[2 * plane + rowOff + kx]);
                        }
                    }
                });
        MatMul.gemm(patch0, patchCols, tokens, nPos);
        MatMul.gemm(patch1, patchCols, patch1Out, nPos);
        Ops.addInPlace(tokens, 0, patch1Out, 0, nPos * visionDim);
        Parallel.forLoop(
                nPos,
                t -> {
                    int py = tokenY(t, patchesX), px = tokenX(t, patchesX);
                    long row = (long) t * visionDim;
                    long posRow = (long) py * patchesX + px;
                    for (int c = 0; c < visionDim; c++) {
                        float v = getF(tokens, row + c);
                        v += getF(patchBias, c);
                        v += getF(positions, posRow * visionDim + c);
                        putF(tokens, row + c, v);
                    }
                });

        // Tower layers: ln1 -> fused QKV -> vision M-RoPE -> full attention -> +bias -> +residual
        // -> ln2 -> tanh-GELU FFN -> +residual.
        MemoryView<MemorySegment> hidden = Views.allocateF32(scratch, nPos, visionDim);
        MemoryView<MemorySegment> qkv = Views.allocateF32(scratch, nPos, 3 * visionDim);
        MemoryView<MemorySegment> attn = Views.allocateF32(scratch, nPos, visionDim);
        MemoryView<MemorySegment> ffn = Views.allocateF32(scratch, nPos, ffnDim);
        boolean flash = flashAttention();
        // flash: per-head Q/K/V rows at the tower width; legacy: per-head gathers plus the full
        // nPos x nPos score matrix
        MemoryView<MemorySegment> q = Views.allocateF32(scratch, nPos, flash ? visionDim : headDim);
        MemoryView<MemorySegment> k = Views.allocateF32(scratch, nPos, flash ? visionDim : headDim);
        MemoryView<MemorySegment> v =
                flash
                        ? Views.allocateF32(scratch, nPos, visionDim)
                        : Views.allocateF32(scratch, headDim, nPos);
        MemoryView<MemorySegment> scores = flash ? null : Views.allocateF32(scratch, nPos, nPos);
        MemoryView<MemorySegment> o = flash ? null : Views.allocateF32(scratch, nPos, headDim);
        // Vision M-RoPE angles depend only on (tokenY, tokenX, j), identical across all layers and
        // heads: precompute once per image instead of recomputing cos/sin per (layer, head, Q/K).
        int halfDim = headDim / 2;
        MemoryView<MemorySegment> ropeCos = Views.allocateF32(scratch, nPos, halfDim);
        MemoryView<MemorySegment> ropeSin = Views.allocateF32(scratch, nPos, halfDim);
        fillRopeTables(ropeCos, ropeSin, nPos, patchesX);
        for (int index = 0; index < layers.length; index++) {
            Layer layer = layers[index];
            Norms.layerNormRows(
                    hidden, tokens, layer.ln1W(), layer.ln1B(), nPos, visionDim, normEps);
            MatMul.gemm(layer.qkvW(), hidden, qkv, nPos);
            Ops.addRowBiasInPlace(qkv, 0, layer.qkvB(), 0, nPos, 3 * visionDim);
            if (flash) flashAttention(qkv, attn, q, k, v, ropeCos, ropeSin, nPos);
            else attention(qkv, attn, scores, q, k, v, o, ropeCos, ropeSin, nPos);
            MatMul.gemm(layer.attnOutW(), attn, hidden, nPos);
            Ops.addRowBiasInPlace(hidden, 0, layer.attnOutB(), 0, nPos, visionDim);
            Ops.addInPlace(tokens, 0, hidden, 0, nPos * visionDim);

            Norms.layerNormRows(
                    hidden, tokens, layer.ln2W(), layer.ln2B(), nPos, visionDim, normEps);
            MatMul.gemm(layer.ffnUpW(), hidden, ffn, nPos);
            Ops.addRowBiasInPlace(ffn, 0, layer.ffnUpB(), 0, nPos, ffnDim);
            geluTanhInPlace(ffn, nPos, ffnDim);
            MatMul.gemm(layer.ffnDownW(), ffn, hidden, nPos);
            Ops.addRowBiasInPlace(hidden, 0, layer.ffnDownB(), 0, nPos, visionDim);
            Ops.addInPlace(tokens, 0, hidden, 0, nPos * visionDim);
            if (layerProbe != null) layerProbe.accept(tokens, index);
        }

        // Post-layernorm then the merger. The tower's block-major layout already places each 2x2
        // block's four rows consecutively, so the merger input is a single contiguous copy.
        // the merger hidden width is mm0's OUTPUT dim, not visionDim - for Qwen4's
        // mmproj they differ (1024 vs 4096), so the tower's `hidden` scratch cannot be reused
        // here (MatMul's shaped contract rejects a c narrower than the weight rows).
        Norms.layerNormRows(tokens, tokens, postLnW, postLnB, nPos, visionDim, normEps);
        MemoryView<MemorySegment> mergedRows = Views.allocateF32(scratch, merged, 4 * visionDim);
        MemoryView<MemorySegment> mergerHidden =
                Views.allocateF32(scratch, merged, mm0.outputDim());
        MemoryView<MemorySegment> out = Views.allocateF32(scratch, merged, modelDim);
        Convert.copyF32(tokens, 0, mergedRows, 0, (long) nPos * visionDim);
        MatMul.gemm(mm0.weight(), mergedRows, mergerHidden, merged);
        Ops.addRowBiasInPlace(mergerHidden, 0, mm0.bias(), 0, merged, mm0.outputDim());
        geluTanhInPlace(mergerHidden, merged, mm0.outputDim());
        MatMul.gemm(mm2.weight(), mergerHidden, out, merged);
        Ops.addRowBiasInPlace(out, 0, mm2.bias(), 0, merged, modelDim);
        return out;
    }

    /** Set {@code -Djinfer.qwen4exp.visionFlash=false} to run the reference softmax attention. */
    static boolean flashAttention() {
        return Boolean.parseBoolean(System.getProperty("jinfer.qwen4exp.visionFlash", "true"));
    }

    /**
     * Fused-QKV attention for one tower layer through the shared flash kernel: Q/K/V are split per
     * head into [nPos, visionDim] rows, Q/K vision M-RoPE'd in place, then one bidirectional (no
     * mask) pass over all tokens. Scratch is O(nPos * visionDim) instead of the reference path's
     * O(nPos^2).
     */
    private void flashAttention(
            MemoryView<MemorySegment> qkv,
            MemoryView<MemorySegment> attn,
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> k,
            MemoryView<MemorySegment> v,
            MemoryView<MemorySegment> ropeCos,
            MemoryView<MemorySegment> ropeSin,
            int nPos) {
        int halfDim = headDim / 2;
        Parallel.forLoop(
                nPos,
                t -> {
                    long src = (long) t * 3 * visionDim, dst = (long) t * visionDim;
                    Convert.copyF32(qkv, src, q, dst, visionDim);
                    Convert.copyF32(qkv, src + visionDim, k, dst, visionDim);
                    Convert.copyF32(qkv, src + 2L * visionDim, v, dst, visionDim);
                    for (int h = 0; h < headCount; h++) {
                        RoPE.applyNeox(q, dst + (long) h * headDim, t, ropeCos, ropeSin, halfDim);
                        RoPE.applyNeox(k, dst + (long) h * headDim, t, ropeCos, ropeSin, halfDim);
                    }
                });
        FlashAttention.bidirectionalPrefill(
                q,
                attn,
                k,
                v,
                headCount,
                nPos,
                headDim,
                visionDim,
                visionDim,
                1,
                (float) (1.0 / Math.sqrt(headDim)));
    }

    /**
     * Reference attention for one tower layer, kept behind {@link #flashAttention()} for parity
     * work: Q/K are gathered per head, vision M-RoPE'd, then attended over all tokens through an
     * explicit nPos x nPos softmax. V is gathered transposed so the OV gemm contracts tokens. It
     * matches llama.cpp's flash-disabled clip output to the last ulp; the flash kernel's online
     * softmax does not.
     */
    private void attention(
            MemoryView<MemorySegment> qkv,
            MemoryView<MemorySegment> attn,
            MemoryView<MemorySegment> scores,
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> k,
            MemoryView<MemorySegment> vT,
            MemoryView<MemorySegment> o,
            MemoryView<MemorySegment> ropeCos,
            MemoryView<MemorySegment> ropeSin,
            int nPos) {
        float scale = (float) (1.0 / Math.sqrt(headDim));
        int halfDim = headDim / 2;
        for (int h = 0; h < headCount; h++) {
            long hb = (long) h * headDim;
            for (int t = 0; t < nPos; t++) {
                long src = (long) t * 3 * visionDim + hb;
                for (int j = 0; j < headDim; j++) {
                    putF(q, (long) t * headDim + j, getF(qkv, src + j));
                    putF(k, (long) t * headDim + j, getF(qkv, src + visionDim + j));
                    putF(vT, (long) j * nPos + t, getF(qkv, src + 2 * visionDim + j));
                }
                RoPE.applyNeox(q, (long) t * headDim, t, ropeCos, ropeSin, halfDim);
                RoPE.applyNeox(k, (long) t * headDim, t, ropeCos, ropeSin, halfDim);
            }
            // C[s][row] = W[row] · A[s] with W=k, A=q puts s=query, row=key.
            MatMul.gemm(k, q, scores, nPos);
            for (int i = 0; i < nPos; i++) {
                long row = (long) i * nPos;
                for (int j = 0; j < nPos; j++) putF(scores, row + j, getF(scores, row + j) * scale);
                Ops.softmaxInPlace(scores, row, nPos);
            }
            // o[t][d] = Σ_j vT[d][j] · scores[t][j].
            MatMul.gemm(vT, scores, o, nPos);
            for (int t = 0; t < nPos; t++) {
                long dst = (long) t * visionDim + hb;
                for (int j = 0; j < headDim; j++)
                    putF(attn, dst + j, getF(o, (long) t * headDim + j));
            }
        }
    }

    private void fillRopeTables(
            MemoryView<MemorySegment> cosTable,
            MemoryView<MemorySegment> sinTable,
            int nPos,
            int patchesX) {
        int halfDim = headDim / 2, quarterDim = headDim / 4;
        Parallel.forLoop(
                nPos,
                t -> {
                    int posY = tokenY(t, patchesX), posX = tokenX(t, patchesX);
                    long row = (long) t * halfDim;
                    for (int j = 0; j < halfDim; j++) {
                        int section = j < quarterDim ? 0 : 1;
                        int pos = section == 0 ? posY : posX;
                        float theta = pos * invFreq[section == 0 ? j : j - quarterDim];
                        putF(cosTable, row + j, (float) Math.cos(theta));
                        putF(sinTable, row + j, (float) Math.sin(theta));
                    }
                });
    }

    private int tokenY(int t, int patchesX) {
        int yb = t / (4 * (patchesX / 2));
        return yb * 2 + (t % 4) / 2;
    }

    private int tokenX(int t, int patchesX) {
        int rem = t % (4 * (patchesX / 2));
        return (rem / 4) * 2 + rem % 2;
    }

    /** Position table resized to the target grid (align-corners bilinear; identity at native). */
    private MemoryView<MemorySegment> resizePositions(
            MemoryArena<MemorySegment> scratch, int patchesX, int patchesY) {
        if (patchesX == positionSide && patchesY == positionSide) return positionEmbedding;
        MemoryView<MemorySegment> out =
                Views.allocateF32(scratch, (long) patchesX * patchesY, visionDim);
        Parallel.forLoop(
                patchesY,
                y -> {
                    float gy = y * (positionSide - 1.0f) / Math.max(1, patchesY - 1);
                    int y0 = (int) gy, y1 = Math.min(positionSide - 1, y0 + 1);
                    float wy = gy - y0;
                    for (int x = 0; x < patchesX; x++) {
                        float gx = x * (positionSide - 1.0f) / Math.max(1, patchesX - 1);
                        int x0 = (int) gx, x1 = Math.min(positionSide - 1, x0 + 1);
                        float wx = gx - x0;
                        long dst = ((long) y * patchesX + x) * visionDim;
                        for (int c = 0; c < visionDim; c++) {
                            float a =
                                    getF(
                                            positionEmbedding,
                                            ((long) y0 * positionSide + x0) * visionDim + c);
                            float b =
                                    getF(
                                            positionEmbedding,
                                            ((long) y0 * positionSide + x1) * visionDim + c);
                            float d0 =
                                    getF(
                                            positionEmbedding,
                                            ((long) y1 * positionSide + x0) * visionDim + c);
                            float d1 =
                                    getF(
                                            positionEmbedding,
                                            ((long) y1 * positionSide + x1) * visionDim + c);
                            putF(
                                    out,
                                    dst + c,
                                    a * (1 - wx) * (1 - wy)
                                            + b * wx * (1 - wy)
                                            + d0 * (1 - wx) * wy
                                            + d1 * wx * wy);
                        }
                    }
                });
        return out;
    }

    /**
     * llama.cpp's {@code ggml_gelu_f32} tanh approximation with the same op order and constants
     * ({@code 0.5f*x*(1 + tanhf(SQRT_2_OVER_PI*x*(1 + 0.044715f*x*x)))}). The qwen3vl tower FFN and
     * merger both use {@code FFN_GELU} (clip.use_gelu=1), not {@code FFN_GELU_QUICK}.
     */
    private static void geluTanhInPlace(MemoryView<MemorySegment> t, int rows, int rowDim) {
        Parallel.forLoop(
                rows, r -> Activations.geluInPlace(t, Math.multiplyExact(r, rowDim), rowDim));
    }

    private static float getF(MemoryView<MemorySegment> v, long i) {
        return Segments.readFloat(v.memory().base(), v.byteOffset() + i * Float.BYTES);
    }

    private static void putF(MemoryView<MemorySegment> v, long i, float f) {
        Segments.writeFloat(v.memory().base(), v.byteOffset() + i * Float.BYTES, f);
    }

    // --- loading ---

    public static Qwen4ExpVision loadModel(
            Path label, GGUF gguf, Map<String, MemoryView<MemorySegment>> tensors) {
        Objects.requireNonNull(label, "label");
        Objects.requireNonNull(gguf, "gguf");
        Objects.requireNonNull(tensors, "tensors");
        String projectorType =
                gguf.getStringOrDefault(
                        "clip.vision.projector_type",
                        gguf.getStringOrDefault("clip.projector_type", ""));
        if (!"qwen3vl_merger".equals(projectorType))
            throw new IllegalArgumentException(
                    label.getFileName()
                            + ": unsupported vision projector '"
                            + projectorType
                            + "' (expected qwen3vl_merger)");

        int patchSize = gguf.getValueOrDefault(int.class, "clip.vision.patch_size", 16);
        int merge = gguf.getValueOrDefault(int.class, "clip.vision.spatial_merge_size", 2);
        int visionDim = gguf.getValueOrDefault(int.class, "clip.vision.embedding_length", 1152);
        int modelDim = gguf.getValueOrDefault(int.class, "clip.vision.projection_dim", visionDim);
        int headCount = gguf.getValueOrDefault(int.class, "clip.vision.attention.head_count", 16);
        int layerCount = gguf.getValueOrDefault(int.class, "clip.vision.block_count", 27);
        int ffnDim = gguf.getValueOrDefault(int.class, "clip.vision.feed_forward_length", 4304);
        float eps =
                gguf.getValueOrDefault(
                        float.class, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        float[] imageMean =
                gguf.getValueOrDefault(
                        float[].class, "clip.vision.image_mean", new float[] {0.5f, 0.5f, 0.5f});
        float[] imageStd =
                gguf.getValueOrDefault(
                        float[].class, "clip.vision.image_std", new float[] {0.5f, 0.5f, 0.5f});
        if (patchSize <= 0
                || visionDim <= 0
                || modelDim <= 0
                || headCount <= 0
                || layerCount <= 0
                || ffnDim <= 0
                || merge <= 1)
            throw new IllegalArgumentException(label.getFileName() + ": invalid vision metadata");

        MemoryView<MemorySegment> position = require(tensors, "v.position_embd.weight");
        Shape positionShape = position.dataType().logicalShape(position.shape());
        if (position.dataType() != DataType.FP32
                || !positionShape.isFlat()
                || positionShape.flatRank() != 2
                || positionShape.flatAt(1) != visionDim)
            throw new IllegalArgumentException(
                    label.getFileName()
                            + ": v.position_embd.weight expected [positions, "
                            + visionDim
                            + "] FP32 but was "
                            + positionShape
                            + " "
                            + position.dataType().name());
        int positionSize = Math.toIntExact(positionShape.flatAt(0));
        int positionSide = (int) Math.sqrt(positionSize);
        if (positionSide * positionSide != positionSize)
            throw new IllegalArgumentException(
                    label.getFileName()
                            + ": v.position_embd.weight positions "
                            + positionSize
                            + " is not a perfect square (native grid expected)");

        Layer[] layers = new Layer[layerCount];
        for (int i = 0; i < layerCount; i++) {
            String p = "v.blk." + i + ".";
            layers[i] =
                    new Layer(
                            require(tensors, p + "ln1.weight"),
                            require(tensors, p + "ln1.bias"),
                            require(tensors, p + "attn_qkv.weight"),
                            require(tensors, p + "attn_qkv.bias"),
                            require(tensors, p + "attn_out.weight"),
                            require(tensors, p + "attn_out.bias"),
                            require(tensors, p + "ln2.weight"),
                            require(tensors, p + "ln2.bias"),
                            require(tensors, p + "ffn_up.weight"),
                            require(tensors, p + "ffn_up.bias"),
                            require(tensors, p + "ffn_down.weight"),
                            require(tensors, p + "ffn_down.bias"));
        }

        int projectorInput = Math.multiplyExact(Math.multiplyExact(merge, merge), visionDim);
        MemoryView<MemorySegment> mm0Weight = require(tensors, "mm.0.weight");
        Shape mm0Shape = mm0Weight.dataType().logicalShape(mm0Weight.shape());
        if (!mm0Shape.isFlat() || mm0Shape.flatRank() != 2 || mm0Shape.flatAt(1) != projectorInput)
            throw new IllegalArgumentException(
                    label.getFileName()
                            + ": mm.0.weight expected input width "
                            + projectorInput
                            + " but was "
                            + mm0Shape);
        int projectorDim = Math.toIntExact(mm0Shape.flatAt(0));
        Linear mm0 = loadLinear(tensors, "mm.0", projectorDim, projectorInput);
        Linear mm2 = loadLinear(tensors, "mm.2", modelDim, projectorDim);

        return new Qwen4ExpVision(
                patchSize,
                visionDim,
                modelDim,
                headCount,
                ffnDim,
                merge,
                positionSide,
                eps,
                imageMean,
                imageStd,
                require(tensors, "v.patch_embd.weight"),
                require(tensors, "v.patch_embd.weight.1"),
                require(tensors, "v.patch_embd.bias"),
                position,
                require(tensors, "v.post_ln.weight"),
                require(tensors, "v.post_ln.bias"),
                mm0,
                mm2,
                layers,
                imageTokens(
                        gguf, "min", patchSize * merge, Qwen4ExpVisionPreprocess.MIN_IMAGE_TOKENS),
                imageTokens(
                        gguf, "max", patchSize * merge, Qwen4ExpVisionPreprocess.MAX_IMAGE_TOKENS));
    }

    /**
     * The image budget in rows: the mmproj's {@code clip.vision.image_<bound>_pixels} over a row's
     * pixels when it states one, else {@code fallback}; the {@code
     * jinfer.qwen4exp.imageMinTokens}/{@code imageMaxTokens} properties win over both.
     */
    private static int imageTokens(GGUF gguf, String bound, int cell, int fallback) {
        String property =
                "jinfer.qwen4exp.image" + (bound.equals("min") ? "Min" : "Max") + "Tokens";
        if (System.getProperty(property) != null) return fallback; // already the property's value
        int pixels = gguf.getValueOrDefault(int.class, "clip.vision.image_" + bound + "_pixels", 0);
        return pixels > 0 ? Math.max(1, pixels / (cell * cell)) : fallback;
    }

    private void validateLayer(Layer layer, int index) {
        Objects.requireNonNull(layer, "layer " + index);
        String prefix = "v.blk." + index + ".";
        int qkvDim = 3 * visionDim;
        requireWeight(layer.qkvW(), prefix + "attn_qkv.weight", Shape.flat(qkvDim, visionDim));
        requireF32(layer.qkvB(), prefix + "attn_qkv.bias", Shape.flat(qkvDim));
        requireWeight(
                layer.attnOutW(), prefix + "attn_out.weight", Shape.flat(visionDim, visionDim));
        requireF32(layer.attnOutB(), prefix + "attn_out.bias", Shape.flat(visionDim));
        requireF32(layer.ln1W(), prefix + "ln1.weight", Shape.flat(visionDim));
        requireF32(layer.ln1B(), prefix + "ln1.bias", Shape.flat(visionDim));
        requireF32(layer.ln2W(), prefix + "ln2.weight", Shape.flat(visionDim));
        requireF32(layer.ln2B(), prefix + "ln2.bias", Shape.flat(visionDim));
        requireWeight(layer.ffnUpW(), prefix + "ffn_up.weight", Shape.flat(ffnDim, visionDim));
        requireF32(layer.ffnUpB(), prefix + "ffn_up.bias", Shape.flat(ffnDim));
        requireWeight(layer.ffnDownW(), prefix + "ffn_down.weight", Shape.flat(visionDim, ffnDim));
        requireF32(layer.ffnDownB(), prefix + "ffn_down.bias", Shape.flat(visionDim));
    }

    private static Linear loadLinear(
            Map<String, MemoryView<MemorySegment>> tensors,
            String name,
            int outputDim,
            int inputDim) {
        return requireLinear(
                new Linear(
                        require(tensors, name + ".weight"),
                        require(tensors, name + ".bias"),
                        outputDim,
                        inputDim),
                name);
    }

    private static Linear requireLinear(Linear linear, String name) {
        Objects.requireNonNull(linear, name);
        if (linear.outputDim() <= 0 || linear.inputDim() <= 0)
            throw new IllegalArgumentException(name + ": invalid dimensions");
        requireWeight(
                linear.weight(),
                name + ".weight",
                Shape.flat(linear.outputDim(), linear.inputDim()));
        requireF32(linear.bias(), name + ".bias", Shape.flat(linear.outputDim()));
        return linear;
    }

    private static MemoryView<MemorySegment> require(
            Map<String, MemoryView<MemorySegment>> tensors, String name) {
        MemoryView<MemorySegment> value = tensors.get(name);
        if (value == null) throw new IllegalStateException("mmproj tensor missing: " + name);
        return value;
    }

    private static MemoryView<MemorySegment> requireWeight(
            MemoryView<MemorySegment> value, String name, Shape expected) {
        Objects.requireNonNull(value, name);
        Views.requireContiguous(value, name);
        DataType type = value.dataType();
        if (type != DataType.FP32
                && type != DataType.FP16
                && type != DataType.BF16
                && type != DataType.Q8_0)
            throw new IllegalArgumentException(name + ": unsupported weight type " + type.name());
        Shape actual = type.logicalShape(value.shape());
        if (!actual.equals(expected))
            throw new IllegalArgumentException(
                    name + ": expected shape " + expected + " but was " + actual);
        return value;
    }

    private static MemoryView<MemorySegment> requirePatchKernel(
            MemoryView<MemorySegment> value, String name, int outputDim, int inputDim) {
        Objects.requireNonNull(value, name);
        Views.requireContiguous(value, name);
        DataType type = value.dataType();
        if (type != DataType.FP32 && type != DataType.FP16 && type != DataType.BF16)
            throw new IllegalArgumentException(name + ": unsupported weight type " + type.name());
        Shape actual = type.logicalShape(value.shape());
        if (!actual.isFlat()
                || actual.flatAt(0) != outputDim
                || actual.size() != (long) outputDim * inputDim)
            throw new IllegalArgumentException(
                    name
                            + ": expected output/input "
                            + outputDim
                            + "x"
                            + inputDim
                            + " but was "
                            + actual);
        return value.view(Shape.flat(outputDim, inputDim));
    }

    private static MemoryView<MemorySegment> requireF32(
            MemoryView<MemorySegment> value, String name, Shape expected) {
        Objects.requireNonNull(value, name);
        Views.requireDense(value, DataType.FP32, name);
        if (!value.shape().equals(expected))
            throw new IllegalArgumentException(
                    name + ": expected shape " + expected + " but was " + value.shape());
        return value;
    }
}

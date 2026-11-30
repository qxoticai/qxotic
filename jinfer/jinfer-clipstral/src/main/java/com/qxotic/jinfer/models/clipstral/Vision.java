package com.qxotic.jinfer.models.clipstral;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.GeluErf;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;

/**
 * The image and video path. An image is resized, cut into square patches, run through the vision
 * {@link Encoder} with 2D RoPE and merged 2x2 into tokens; the tokens are RMS-normed, max-pooled,
 * projected and L2-normalized. A video's frames each take that path up to their tokens, which the
 * temporal encoder (LayerNorm blocks with biases, a GELU MLP and rotate-half RoPE over frame, row
 * and column) then attends across jointly before the same pooling. Towers without a temporal
 * encoder, an mmproj of llama.cpp's converter, embed images only.
 */
final class Vision {
    /** A video frame's longer side: the model card's video example. */
    static final int FRAME_SIZE = 224;

    private static final double ROPE_THETA = 10_000; // vision_rope_theta, temporal_rope_theta
    private static final float LAYER_NORM_EPS = 1e-5f; // torch.nn.LayerNorm's default

    /** A weight with its bias: a linear layer of the temporal encoder, or one of its LayerNorms. */
    private record Affine(MemoryView<MemorySegment> weight, MemoryView<MemorySegment> bias) {
        Affine(Map<String, MemoryView<MemorySegment>> tensors, String name) {
            this(
                    ModelLoader.require(tensors, name + ".weight"),
                    ModelLoader.requireF32(tensors, name + ".bias"));
        }

        /** The linear layer: {@code out = weight in + bias} over {@code rows} rows. */
        void apply(MemoryView<MemorySegment> in, MemoryView<MemorySegment> out, int rows) {
            MatMul.gemm(weight, in, out, rows);
            Ops.addRowBiasInPlace(out, 0, bias, 0, rows, (int) bias.shape().size());
        }
    }

    private record TemporalBlock(
            Affine norm1,
            Affine query,
            Affine key,
            Affine value,
            Affine output,
            Affine norm2,
            Affine up,
            Affine down) {}

    private final Encoder encoder;
    private final MemoryView<MemorySegment> patchKernel, patchNorm, mergeNorm, merger;
    private final MemoryView<MemorySegment> poolNorm, projection;
    private final TemporalBlock[] temporal;
    private final Affine temporalNorm;
    private final float[] mean, std;
    private final int width, head, patch, merge, imageSize, temporalHeads;
    Clipstral.Probe probe;

    /**
     * The towers of {@code tensors}, shaped by the GGUF's {@code clip.vision} keys; a GGUF without
     * them is the published checkpoint, so each falls back to that one's config.json.
     */
    Vision(Map<String, MemoryView<MemorySegment>> tensors, GGUF gguf) {
        String v = "clip.vision.";
        patch = gguf.getValueOrDefault(int.class, v + "patch_size", 14);
        merge = gguf.getValueOrDefault(int.class, v + "spatial_merge_size", 2);
        imageSize = gguf.getValueOrDefault(int.class, v + "image_size", 448);
        mean =
                gguf.getValueOrDefault(
                        float[].class,
                        v + "image_mean",
                        new float[] {0.48145466f, 0.4578275f, 0.40821073f});
        std =
                gguf.getValueOrDefault(
                        float[].class,
                        v + "image_std",
                        new float[] {0.26862954f, 0.26130258f, 0.27577711f});
        patchNorm = ModelLoader.requireF32(tensors, "v.pre_ln.weight");
        width = (int) patchNorm.shape().size();
        head = width / gguf.getValueOrDefault(int.class, v + "attention.head_count", 8);
        encoder =
                new Encoder(
                        tensors,
                        "v.blk.",
                        "ln1",
                        "attn_out",
                        "ln2",
                        gguf.getValueOrDefault(int.class, v + "block_count", 24),
                        head,
                        gguf.getValueOrDefault(
                                float.class, v + "attention.layer_norm_epsilon", 1e-5f));
        patchKernel =
                ModelLoader.requireF32(tensors, "v.patch_embd.weight")
                        .view(Shape.flat(width, 3 * patch * patch));
        mergeNorm = ModelLoader.requireF32(tensors, "mm.input_norm.weight");
        merger = ModelLoader.require(tensors, "mm.patch_merger.weight");
        poolNorm = ModelLoader.requireF32(tensors, "mm.post_norm.weight");
        projection = ModelLoader.require(tensors, "mm.model.fc.weight");
        // llama.cpp converts no temporal encoder: an mmproj of its converter embeds images only
        int blocks = 0;
        while (tensors.containsKey("v.temporal.blk." + blocks + ".ln1.weight")) blocks++;
        temporalHeads = gguf.getValueOrDefault(int.class, v + "temporal.attention.head_count", 8);
        temporal = new TemporalBlock[blocks];
        for (int b = 0; b < blocks; b++) {
            String p = "v.temporal.blk." + b + ".";
            temporal[b] =
                    new TemporalBlock(
                            new Affine(tensors, p + "ln1"),
                            new Affine(tensors, p + "attn_q"),
                            new Affine(tensors, p + "attn_k"),
                            new Affine(tensors, p + "attn_v"),
                            new Affine(tensors, p + "attn_out"),
                            new Affine(tensors, p + "ln2"),
                            new Affine(tensors, p + "ffn_up"),
                            new Affine(tensors, p + "ffn_down"));
        }
        temporalNorm = blocks > 0 ? new Affine(tensors, "v.temporal.post_ln") : null;
        // the temporal blocks run in the encoder's scratch: same head and hidden widths
        if (blocks > 0
                && (width / temporalHeads != head
                        || Encoder.rows(temporal[0].up.weight) != encoder.hidden))
            throw new IllegalArgumentException(
                    "the temporal encoder's head and MLP widths differ from the vision tower's");
    }

    /** Whether these towers carry the temporal encoder a video needs. */
    boolean readsVideo() {
        return temporal.length > 0;
    }

    /**
     * {@code {height, width}} for a {@code height x width} image: the longer side at {@code side}
     * pixels, each side rounded up to whole {@code unit}s, a merged patch's side (the reference's
     * {@code keep_ratio}).
     */
    static int[] targetSize(int height, int width, int side, int unit) {
        double scale = (double) side / Math.max(height, width);
        int h = Math.max((int) Math.rint(height * scale), 1);
        int w = Math.max((int) Math.rint(width * scale), 1);
        return new int[] {((h - 1) / unit + 1) * unit, ((w - 1) / unit + 1) * unit};
    }

    /** {@code image} at {@code size}, normalized: interleaved RGB rows. */
    private float[] pixels(Media.Image image, int[] size) {
        int count = image.height() * image.width(), channels = image.channels();
        float[] rgb = image.values();
        if (channels != 3) { // gray repeats; alpha is dropped, as PIL's convert("RGB") drops it
            rgb = new float[count * 3];
            for (int i = 0; i < count; i++)
                for (int c = 0; c < 3; c++)
                    rgb[i * 3 + c] = image.values()[i * channels + (channels == 1 ? 0 : c)];
        }
        float[] out = AreaResize.resize(rgb, image.height(), image.width(), 3, size[0], size[1]);
        for (int i = 0; i < out.length; i++) out[i] = (out[i] - mean[i % 3]) / std[i % 3];
        return out;
    }

    /** One image's vector into {@code embedding}; returns the tokens pooled. */
    int embed(Media.Image image, MemoryView<MemorySegment> embedding) {
        int[] size = targetSize(image.height(), image.width(), imageSize, patch * merge);
        int tokens = size[0] / (patch * merge) * (size[1] / (patch * merge));
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            Pass pass = new Pass(arena, size, 1);
            tokens(image, size, pass, 0);
            pool(pass.tokens, tokens, pass, embedding);
        } finally {
            Arenas.close(arena);
        }
        return tokens;
    }

    /** One clip's vector into {@code embedding}, frames in order; returns the tokens pooled. */
    int embed(Media.Video video, MemoryView<MemorySegment> embedding) {
        if (!readsVideo())
            throw new UnsupportedOperationException(
                    "these vision towers carry no temporal encoder, so they embed images only:"
                            + " llama.cpp's converter leaves it out, scripts/clipstral-reference.py"
                            + " writes it");
        List<Media.Video.Frame> frames = video.frames();
        if (frames.isEmpty()) throw new IllegalArgumentException("a video needs a frame");
        Media.Image first = frames.getFirst().image();
        int[] size = targetSize(first.height(), first.width(), FRAME_SIZE, patch * merge);
        int rows = size[0] / (patch * merge), columns = size[1] / (patch * merge);
        int perFrame = rows * columns, tokens = frames.size() * perFrame;
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            Pass pass = new Pass(arena, size, frames.size());
            for (int f = 0; f < frames.size(); f++) {
                Media.Image image = frames.get(f).image();
                if (image.height() != first.height() || image.width() != first.width())
                    throw new IllegalArgumentException("video frames differ in size");
                tokens(image, size, pass, f * perFrame);
            }
            temporal(pass, frames.size(), rows, columns);
            pool(pass.scratch.x, tokens, pass, embedding);
        } finally {
            Arenas.close(arena);
        }
        return tokens;
    }

    /** The buffers of one image or clip of {@code frames} frames at {@code size}. */
    private final class Pass {
        final Encoder.Scratch scratch;
        final MemoryView<MemorySegment> patches, merged, tokens, pooled;

        Pass(MemoryArena<MemorySegment> arena, int[] size, int frames) {
            int count = size[0] / patch * (size[1] / patch), perFrame = count / (merge * merge);
            scratch = encoder.scratch(arena, Math.max(count, frames * perFrame));
            patches = Views.allocateF32(arena, count, 3 * patch * patch);
            merged = Views.allocateF32(arena, perFrame, merge * merge * width);
            tokens = Views.allocateF32(arena, frames * perFrame, width);
            pooled = Views.allocateF32(arena, 1, width);
        }
    }

    /** The merged tokens of {@code image} into {@code pass.tokens} from row {@code at}. */
    private void tokens(Media.Image image, int[] size, Pass pass, int at) {
        Encoder.Scratch s = pass.scratch;
        int gridWidth = size[1] / patch, count = size[0] / patch * gridWidth;
        float[] pixels = pixels(image, size);
        if (probe != null) probe.pixels(pixels, size[0], size[1]);

        // the patch convolution as a product: a kernel row is [channel, y, x]
        float[] patches = new float[count * 3 * patch * patch];
        Parallel.forLoop(
                count,
                p -> {
                    int y0 = p / gridWidth * patch, x0 = p % gridWidth * patch;
                    int o = p * 3 * patch * patch;
                    for (int c = 0; c < 3; c++)
                        for (int y = 0; y < patch; y++)
                            for (int x = 0; x < patch; x++)
                                patches[o++] = pixels[((y0 + y) * size[1] + x0 + x) * 3 + c];
                });
        Views.copyFromArray(pass.patches, 0, patches, 0, patches.length, "patches");
        MatMul.gemm(patchKernel, pass.patches, s.x, count);
        if (probe != null) probe.accept("vision.patches", s.x, count);
        Norms.rmsnormRows(s.x, s.x, patchNorm, count, width, encoder.eps);
        if (probe != null) probe.accept("vision.ln_pre", s.x, count);

        // 2D RoPE: the first half of a head's pairs turns by the row, the second by the column,
        // the two taking alternate frequencies of one schedule
        int lanes = head / 2, half = lanes / 2;
        float[] frequency = new float[lanes];
        for (int j = 0; j < lanes; j++) {
            int k = j < half ? 2 * j : 2 * (j - half) + 1;
            frequency[j] = (float) (1 / Math.pow(ROPE_THETA, 2.0 * k / head));
        }
        float[] angles = new float[count * lanes];
        for (int p = 0; p < count; p++)
            for (int j = 0; j < lanes; j++)
                angles[p * lanes + j] = (j < half ? p / gridWidth : p % gridWidth) * frequency[j];
        rotary(s, angles);
        encoder.forward(s, new int[] {count}, false, "vision", probe);

        Norms.rmsnormRows(s.normed, s.x, mergeNorm, count, width, encoder.eps);
        if (probe != null) probe.accept("vision.pre_merge_norm", s.normed, count);
        // 2x2 neighbours side by side, a channel's four values adjacent (torch's unfold order)
        float[] normed = new float[count * width], merged = new float[count * width];
        Views.copyToArray(s.normed, 0, normed, 0, normed.length, "normed");
        int mergedWidth = gridWidth / merge, tokens = count / (merge * merge);
        Parallel.forLoop(
                tokens,
                t -> {
                    int y0 = t / mergedWidth * merge, x0 = t % mergedWidth * merge;
                    for (int k = 0; k < merge * merge; k++) {
                        int from = ((y0 + k / merge) * gridWidth + x0 + k % merge) * width;
                        int to = t * merge * merge * width + k;
                        for (int d = 0; d < width; d++)
                            merged[to + d * merge * merge] = normed[from + d];
                    }
                });
        Views.copyFromArray(pass.merged, 0, merged, 0, merged.length, "merged");
        MemoryView<MemorySegment> out = pass.tokens.slice(0, at, at + tokens);
        MatMul.gemm(merger, pass.merged, out, tokens);
        if (probe != null) probe.accept("vision.merged", out, tokens);
    }

    /** Cos and sin of one angle per row and pair into the scratch's rotary tables. */
    private static void rotary(Encoder.Scratch s, float[] angles) {
        float[] cos = new float[angles.length], sin = new float[angles.length];
        for (int i = 0; i < angles.length; i++) {
            cos[i] = (float) Math.cos(angles[i]);
            sin[i] = (float) Math.sin(angles[i]);
        }
        Views.copyFromArray(s.cos, 0, cos, 0, cos.length, "rope cos");
        Views.copyFromArray(s.sin, 0, sin, 0, sin.length, "rope sin");
    }

    /** The temporal encoder over {@code pass.tokens}, all frames one sequence, into the scratch. */
    private void temporal(Pass pass, int frames, int rows, int columns) {
        Encoder.Scratch s = pass.scratch;
        int perFrame = rows * columns, n = frames * perFrame, hidden = encoder.hidden;
        int heads = temporalHeads, lanes = head / 2;
        // a head's pairs split three ways, frame then row then column, each its own schedule
        int perAxis = lanes / 3, forTime = lanes - 2 * perAxis;
        int[] axis = new int[lanes];
        float[] frequency = new float[lanes];
        for (int j = 0; j < lanes; j++) {
            axis[j] = j < forTime ? 0 : j < forTime + perAxis ? 1 : 2;
            int index = j - (axis[j] == 0 ? 0 : forTime + (axis[j] - 1) * perAxis);
            int count = axis[j] == 0 ? forTime : perAxis;
            frequency[j] = (float) Math.pow(ROPE_THETA, -(double) index / count);
        }
        float[] angles = new float[n * lanes];
        for (int r = 0; r < n; r++) {
            int patch = r % perFrame;
            int[] position = {r / perFrame, patch / columns, patch % columns};
            for (int j = 0; j < lanes; j++)
                angles[r * lanes + j] = position[axis[j]] * frequency[j];
        }
        rotary(s, angles);

        Convert.copyF32(pass.tokens, 0, s.x, 0, (long) n * width);
        float scale = (float) (1 / Math.sqrt(head));
        for (int b = 0; b < temporal.length; b++) {
            TemporalBlock w = temporal[b];
            layerNorm(w.norm1, s.x, s.normed, n);
            w.query.apply(s.normed, s.query, n);
            w.key.apply(s.normed, s.key, n);
            w.value.apply(s.normed, s.value, n);
            Parallel.forLoop(
                    n,
                    r -> {
                        for (int h = 0; h < heads; h++) {
                            long at = (long) r * width + (long) h * head;
                            RoPE.applyNeox(s.query, at, r, s.cos, s.sin, lanes);
                            RoPE.applyNeox(s.key, at, r, s.cos, s.sin, lanes);
                        }
                    });
            FlashAttention.bidirectionalPrefill(
                    s.query, s.mixed, s.key, s.value, heads, n, head, width, width, 1, scale);
            w.output.apply(s.mixed, s.branch, n);
            Ops.addRows(s.x, s.branch, n, width);

            layerNorm(w.norm2, s.x, s.normed, n);
            w.up.apply(s.normed, s.hidden, n);
            GeluErf.rows(s.hidden, n, hidden);
            w.down.apply(s.hidden, s.branch, n);
            Ops.addRows(s.x, s.branch, n, width);
            if (probe != null) probe.accept("temporal.block." + b, s.x, n);
        }
        layerNorm(temporalNorm, s.x, s.x, n);
        if (probe != null) probe.accept("temporal.norm", s.x, n);
    }

    private void layerNorm(
            Affine norm, MemoryView<MemorySegment> in, MemoryView<MemorySegment> out, int rows) {
        Norms.layerNormRows(out, in, norm.weight, norm.bias, rows, width, LAYER_NORM_EPS);
    }

    /** RMS-norm {@code tokens} rows, take each channel's maximum, project and L2-normalize. */
    private void pool(
            MemoryView<MemorySegment> rows,
            int tokens,
            Pass pass,
            MemoryView<MemorySegment> embedding) {
        Norms.rmsnormRows(rows, rows, poolNorm, tokens, width, encoder.eps);
        if (probe != null) probe.accept("vision.pre_pool_norm", rows, tokens);
        float[] values = new float[tokens * width], max = new float[width];
        Views.copyToArray(rows, 0, values, 0, values.length, "tokens");
        System.arraycopy(values, 0, max, 0, width);
        for (int t = 1; t < tokens; t++)
            for (int d = 0; d < width; d++) max[d] = Math.max(max[d], values[t * width + d]);
        Views.copyFromArray(pass.pooled, 0, max, 0, width, "pooled");
        MatMul.gemv(projection, pass.pooled, embedding);
        Clipstral.normalize(embedding);
    }
}

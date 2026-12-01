package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

/**
 * The folded Hadamard rotation of a Prism checkpoint (GGUF {@code prism.hadamard.*}, version 2,
 * tied output), as {@code jinfer-qwen35}'s {@code Hadamard.read} accepts it: every projection
 * stored as {@code W·D·H}, the token embedding as rotated rows that double as the output head.
 *
 * @param block the Walsh-Hadamard block size (a power of two)
 * @param signs {@code D}'s ±1 signs by input width; a width without an entry has identity signs
 * @param repeats Gated DeltaNet value heads per key head when {@code ssm_out}'s fold used the
 *     grouped head order ({@code gdn_v_grouped}), else 1
 */
public record PrismRotation(int block, Map<Integer, int[]> signs, int repeats) {

    public PrismRotation {
        if (block <= 0 || (block & (block - 1)) != 0) {
            throw new IllegalArgumentException("block " + block);
        }
        signs = Map.copyOf(signs);
    }

    /** {@code D}'s signs times {@code 1/sqrt(block)} for rows of {@code width}. */
    public float[] factor(int width) {
        if (width % block != 0) {
            throw new IllegalArgumentException("width " + width + " for block " + block);
        }
        float scale = (float) (1 / Math.sqrt(block));
        int[] sign = signs.get(width);
        float[] f = new float[width];
        for (int i = 0; i < width; i++) {
            f[i] = sign == null ? scale : sign[i] * scale;
        }
        return f;
    }

    /** The rotation {@code gguf} declares, or {@code null} for an ordinary checkpoint. */
    public static PrismRotation read(GGUF gguf, Qwen35.Configuration c, Set<String> tensorNames) {
        if (!gguf.containsKey("prism.hadamard.version")) {
            return null;
        }
        int version = gguf.getValue(int.class, "prism.hadamard.version");
        boolean tied = gguf.getValueOrDefault(boolean.class, "prism.hadamard.tied_output", false);
        if (version != 2 || !tied || tensorNames.contains("output.weight")) {
            throw unsupported("version " + version + " (only 2, tied output, is supported)");
        }
        require(gguf, "transform", "normalized-sylvester-walsh-hadamard");
        require(gguf, "axis", "input-last-dimension");
        if (c.expertCount() > 0 || c.nextnPredictLayers() > 0) {
            throw unsupported("MoE or MTP checkpoints");
        }
        int block = gguf.getValue(int.class, "prism.hadamard.block_size");
        if (block <= 0 || (block & (block - 1)) != 0) {
            throw unsupported("block_size " + block);
        }
        Set<String> expected = new HashSet<>();
        for (int i = 0; i < c.numberOfLayers(); i++) {
            String[] kinds =
                    c.isFullAttention()[i]
                            ? new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}
                            : new String[] {"attn_qkv", "attn_gate", "ssm_out"};
            for (String kind : kinds) {
                expected.add("blk." + i + "." + kind + ".weight");
            }
            for (String kind : new String[] {"ffn_gate", "ffn_up", "ffn_down"}) {
                expected.add("blk." + i + "." + kind + ".weight");
            }
        }
        String[] folded = gguf.getValue(String[].class, "prism.hadamard.weight_names");
        if (!new HashSet<>(Arrays.asList(folded)).equals(expected)) {
            throw unsupported("a folded weight set other than every projection");
        }
        String[] inverse = gguf.getValue(String[].class, "prism.hadamard.inverse_weight_names");
        if (!Arrays.equals(inverse, new String[] {"token_embd.weight"})) {
            throw unsupported("inverse weights " + Arrays.toString(inverse));
        }
        Map<Integer, int[]> signs = new HashMap<>();
        String mode = gguf.getString("prism.hadamard.sign_mode");
        if (mode.equals("explicit")) {
            int[] values = gguf.getValue(int[].class, "prism.hadamard.sign_values");
            int at = 0;
            for (int width : gguf.getValue(int[].class, "prism.hadamard.sign_widths")) {
                if (width <= 0 || at + width > values.length || signs.containsKey(width)) {
                    throw unsupported("sign width " + width);
                }
                int[] sign = Arrays.copyOfRange(values, at, at + width);
                if (Arrays.stream(sign).anyMatch(v -> v != 1 && v != -1)) {
                    throw unsupported("sign values other than ±1");
                }
                signs.put(width, sign);
                at += width;
            }
            if (at != values.length) {
                throw unsupported("sign_values longer than sign_widths");
            }
        } else if (!mode.equals("identity")) {
            throw unsupported("sign_mode " + mode);
        }
        int[] widths = {
            c.embeddingLength(), c.numberOfHeads() * c.headSize(), c.ssmInnerSize(), c.hiddenDim()
        };
        for (int width : widths) {
            if (width % block != 0 || (mode.equals("explicit") && !signs.containsKey(width))) {
                throw unsupported("input width " + width);
            }
        }
        boolean grouped =
                gguf.getValueOrDefault(boolean.class, "prism.hadamard.gdn_v_grouped", false);
        return new PrismRotation(
                block, signs, grouped ? c.ssmTimeStepRank() / c.ssmGroupCount() : 1);
    }

    private static void require(GGUF gguf, String key, String value) {
        String actual = gguf.getString("prism.hadamard." + key);
        if (!actual.equals(value)) {
            throw unsupported(key + " " + actual);
        }
    }

    private static IllegalArgumentException unsupported(String what) {
        return new IllegalArgumentException("Qwen3.5: unsupported prism.hadamard " + what);
    }
}

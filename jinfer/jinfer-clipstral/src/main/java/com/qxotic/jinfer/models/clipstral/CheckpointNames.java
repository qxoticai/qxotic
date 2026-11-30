package com.qxotic.jinfer.models.clipstral;

/**
 * The official checkpoint's parameter names in llama.cpp's. A GGUF under the checkpoint's own names
 * (the published files) is read through this table; {@code scripts/clipstral-reference.py} holds
 * the same one, for writing. The text tower takes a text model's names and the vision tower a clip
 * encoder's, as llama.cpp's converter gives them; the temporal encoder, which llama.cpp has no
 * names for, takes the clip pattern under {@code v.temporal}.
 */
final class CheckpointNames {
    private CheckpointNames() {}

    // per tower, replacements applied in order; BLOCK is what the text and vision blocks share
    private static final String[][] BLOCK = {
        {".self_attn.q_proj.", ".attn_q."},
        {".self_attn.k_proj.", ".attn_k."},
        {".self_attn.v_proj.", ".attn_v."},
        {".mlp.gate_proj.", ".ffn_gate."},
        {".mlp.up_proj.", ".ffn_up."},
        {".mlp.down_proj.", ".ffn_down."}
    };
    private static final String[][] TEXT = {
        {"text_model.embed_tokens.", "token_embd."},
        {"text_model.layers.", "blk."},
        {"text_model.norm.", "output_norm."},
        {"text_model.text_projection.", "dense_2."},
        {".input_layernorm.", ".attn_norm."},
        {".post_attention_layernorm.", ".ffn_norm."},
        {".self_attn.o_proj.", ".attn_output."}
    };
    private static final String[][] VISION = {
        {"vision_model.patch_conv.", "v.patch_embd."},
        {"vision_model.ln_pre.", "v.pre_ln."},
        {"vision_model.layers.", "v.blk."},
        {"vision_model.pre_mm_projector_norm.", "mm.input_norm."},
        {"vision_model.patch_merger.merging_layer.", "mm.patch_merger."},
        {"vision_model.contrastive_pre_norm.", "mm.post_norm."},
        {"vision_model.visual_projection.", "mm.model.fc."},
        {".input_layernorm.", ".ln1."},
        {".post_attention_layernorm.", ".ln2."},
        {".self_attn.o_proj.", ".attn_out."}
    };
    private static final String[][] TEMPORAL = {
        {"temporal_encoder.blocks.", "v.temporal.blk."},
        {"temporal_encoder.norm.", "v.temporal.post_ln."},
        {".norm1.", ".ln1."},
        {".norm2.", ".ln2."},
        {".q_proj.", ".attn_q."},
        {".k_proj.", ".attn_k."},
        {".v_proj.", ".attn_v."},
        {".out_proj.", ".attn_out."},
        {".mlp.c_fc.", ".ffn_up."},
        {".mlp.c_proj.", ".ffn_down."}
    };

    /** A tensor's llama.cpp name: its own, unless it is one of the checkpoint's parameter names. */
    static String standard(String name) {
        String[][] tower =
                name.startsWith("text_model.")
                        ? TEXT
                        : name.startsWith("vision_model.")
                                ? VISION
                                : name.startsWith("temporal_encoder.") ? TEMPORAL : null;
        if (tower == null) return name;
        for (String[] rule : tower) name = name.replace(rule[0], rule[1]);
        if (tower != TEMPORAL) for (String[] rule : BLOCK) name = name.replace(rule[0], rule[1]);
        return name;
    }
}

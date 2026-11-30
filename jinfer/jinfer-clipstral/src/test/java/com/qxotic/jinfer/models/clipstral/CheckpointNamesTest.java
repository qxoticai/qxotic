package com.qxotic.jinfer.models.clipstral;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

final class CheckpointNamesTest {

    /** One name of each kind: what a tower shares with the next is where a table goes wrong. */
    @Test
    void checkpointNamesBecomeLlamaCppNames() {
        String[][] names = {
            {"text_model.embed_tokens.weight", "token_embd.weight"},
            {"text_model.layers.13.input_layernorm.weight", "blk.13.attn_norm.weight"},
            {"text_model.layers.0.self_attn.o_proj.weight", "blk.0.attn_output.weight"},
            {"text_model.layers.0.mlp.gate_proj.weight", "blk.0.ffn_gate.weight"},
            {"text_model.norm.weight", "output_norm.weight"},
            {"text_model.text_projection.weight", "dense_2.weight"},
            {"vision_model.patch_conv.weight", "v.patch_embd.weight"},
            {"vision_model.layers.23.post_attention_layernorm.weight", "v.blk.23.ln2.weight"},
            {"vision_model.layers.5.self_attn.o_proj.weight", "v.blk.5.attn_out.weight"},
            {"vision_model.layers.5.self_attn.q_proj.weight", "v.blk.5.attn_q.weight"},
            {"vision_model.patch_merger.merging_layer.weight", "mm.patch_merger.weight"},
            {"vision_model.pre_mm_projector_norm.weight", "mm.input_norm.weight"},
            {"vision_model.contrastive_pre_norm.weight", "mm.post_norm.weight"},
            {"vision_model.visual_projection.weight", "mm.model.fc.weight"},
            {"temporal_encoder.blocks.3.norm1.bias", "v.temporal.blk.3.ln1.bias"},
            {"temporal_encoder.blocks.3.out_proj.weight", "v.temporal.blk.3.attn_out.weight"},
            {"temporal_encoder.blocks.0.mlp.c_fc.bias", "v.temporal.blk.0.ffn_up.bias"},
            {"temporal_encoder.norm.weight", "v.temporal.post_ln.weight"},
            {"logit_scale", "logit_scale"},
        };
        for (String[] name : names) {
            assertEquals(name[1], CheckpointNames.standard(name[0]));
            assertEquals(name[1], CheckpointNames.standard(name[1]), "a llama.cpp name stays");
        }
    }
}

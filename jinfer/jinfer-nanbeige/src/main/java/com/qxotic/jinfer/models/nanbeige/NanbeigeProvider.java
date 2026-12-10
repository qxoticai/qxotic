package com.qxotic.jinfer.models.nanbeige;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** {@link ModelProvider} service for {@code general.architecture} "nanbeige": Nanbeige 4.x. */
public final class NanbeigeProvider implements ModelProvider {
    /**
     * The model card's recommendation for reasoning/chat: temperature 0.6, top-p 0.95, top-k 20.
     */
    static final LoadedModel.SamplingDefaults SAMPLING_DEFAULTS =
            new LoadedModel.SamplingDefaults(0.6f, 0.95f, 20, null);

    @Override
    public Set<String> architectures() {
        return Set.of(Nanbeige.ARCHITECTURE);
    }

    @Override
    public LoadedModel<?> loadLanguage(
            GGUF gguf, Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        Nanbeige model = Nanbeige.loadModel(path, gguf, arena, tokenizer);
        Tokenizer tok = model.tokenizer();
        int eos = gguf.getValueOrDefault(int.class, "tokenizer.ggml.eos_token_id", -1);
        String template = gguf.getStringOrDefault("tokenizer.chat_template", "");
        boolean addBos =
                gguf.getValueOrDefault(Boolean.class, "tokenizer.ggml.add_bos_token", true);
        return new LoadedModel<>(
                model,
                tok,
                template,
                SpecialTokens.stops(tok, eos, "<|im_end|>", "<|endoftext|>"),
                Models.modelSeed(path),
                Optional.of(new NanbeigeChatTemplate(tok, addBos)),
                SAMPLING_DEFAULTS);
    }
}

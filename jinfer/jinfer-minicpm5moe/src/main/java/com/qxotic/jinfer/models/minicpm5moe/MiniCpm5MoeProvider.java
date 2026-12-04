package com.qxotic.jinfer.models.minicpm5moe;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.models.llama.MiniCpm5ChatTemplate;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Service-provider entry for OpenBMB MiniCPM5 MoE GGUF models. */
public final class MiniCpm5MoeProvider implements ModelProvider {
    @Override
    public Set<String> architectures() {
        return Set.of(MiniCpm5Moe.ARCH);
    }

    @Override
    public LoadedModel<?> loadLanguage(
            FileChannel channel,
            GGUF gguf,
            Path path,
            Arena arena,
            Map<String, Path> companions,
            Tokenizer tokenizer)
            throws IOException {
        MiniCpm5Moe model = MiniCpm5Moe.loadModel(channel, gguf, arena, tokenizer);
        Tokenizer tok = model.tokenizer();
        return new LoadedModel<>(
                model,
                tok,
                gguf.getStringOrDefault("tokenizer.chat_template", ""),
                MiniCpm5ChatTemplate.stops(tok),
                Models.modelSeed(channel),
                Optional.of(new MiniCpm5ChatTemplate(tok)),
                // the model card's thinking-mode recommendation
                new LoadedModel.SamplingDefaults(1f, .95f, 0, 0f));
    }
}

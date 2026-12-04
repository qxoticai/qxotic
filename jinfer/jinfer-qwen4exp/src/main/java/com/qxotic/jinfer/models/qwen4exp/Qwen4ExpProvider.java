package com.qxotic.jinfer.models.qwen4exp;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** {@link ModelProvider} service: the Qwen 4 port's arch-dispatch entry. */
public final class Qwen4ExpProvider implements ModelProvider {
    /** The checkpoint's {@code general.sampling.*}: temperature 1.0, top-p 0.95, top-k 20. */
    static final LoadedModel.SamplingDefaults SAMPLING_DEFAULTS =
            new LoadedModel.SamplingDefaults(1.0f, 0.95f, 20, null);

    @Override
    public Set<String> architectures() {
        return Set.of(Qwen4Exp.ARCH);
    }

    /** The sidecars published beside the model: {@code mmproj-*.gguf} and {@code mtp-*.gguf}. */
    @Override
    public Map<String, String> companionFiles() {
        return Map.of("media", "mmproj", "speculation", "mtp");
    }

    @Override
    public LoadedModel<?> loadLanguage(
            FileChannel fileChannel,
            GGUF gguf,
            Path path,
            Arena arena,
            Map<String, Path> companions,
            Tokenizer tokenizer)
            throws IOException {
        Qwen4Exp model = Qwen4Exp.loadModel(fileChannel, gguf, arena, tokenizer);
        Path media = companions.get("media");
        if (media != null) model = model.withMedia(media, arena);
        Path speculation = companions.get("speculation");
        if (speculation != null) model = model.withSpeculation(speculation, arena);
        Tokenizer tok = model.tokenizer();
        int eos = gguf.getValueOrDefault(int.class, "tokenizer.ggml.eos_token_id", -1);
        return new LoadedModel<>(
                model,
                tok,
                gguf.getStringOrDefault("tokenizer.chat_template", ""),
                SpecialTokens.stops(tok, eos, "<|im_end|>", "<|endoftext|>"),
                Models.modelSeed(fileChannel),
                // the GGUF template frames; the codec keeps the reply grammar (thinking, calls,
                // constrained and forced replies) on the native path
                Optional.of(new Qwen4ExpChatTemplate(model)),
                SAMPLING_DEFAULTS);
    }
}

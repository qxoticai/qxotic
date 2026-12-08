package com.qxotic.jinfer.models.clipstral;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * {@link ModelProvider} service for {@code general.architecture} "clipstral" and
 * "mistral_contrastive".
 */
public final class ClipstralProvider implements ModelProvider {

    @Override
    public Set<String> architectures() {
        return Clipstral.ARCHITECTURES;
    }

    @Override
    public Optional<Retrieval> retrieval(GGUF gguf) {
        return Optional.of(Retrieval.EMBEDDING);
    }

    /** The mmproj's vision towers, for images and video. */
    @Override
    public Map<String, String> companionFiles() {
        return Map.of("media", "mmproj");
    }

    @Override
    public LoadedEmbedder<?> loadEmbedder(GGUF gguf, Path path, Arena arena, Tokenizer tokenizer)
            throws IOException {
        return loadEmbedder(gguf, path, arena, Map.of(), tokenizer);
    }

    /**
     * A text is framed {@code <s> text </s>}; the card prescribes no retrieval prefixes and no
     * shorter widths. A {@code "media"} companion attaches the mmproj's towers.
     */
    @Override
    public LoadedEmbedder<?> loadEmbedder(
            GGUF gguf, Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        Clipstral model = Clipstral.loadModel(path, gguf, arena, tokenizer);
        Path mmproj = companions.get("media");
        if (mmproj != null) model = model.withMedia(mmproj, arena);
        int dimension = model.configuration().embeddingLength();
        return new LoadedEmbedder<>(
                model,
                model.tokenizer(),
                IntSequence.of(model.bos),
                IntSequence.of(model.eos),
                dimension,
                dimension,
                Models.name(path),
                "",
                "");
    }
}

package com.qxotic.jinfer.chat;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.llm.Sampling;
import java.time.Duration;
import java.util.List;
import java.util.Set;

/**
 * What an OpenAI-compatible server reads beyond {@link ChatBackend}: raw prompts, the model card,
 * {@code /props} and cache metrics. {@link ChatEngine} implements it; a server over a backend that
 * does not reports those as unavailable.
 */
public interface ServingBackend extends ChatBackend {

    /** What does not change while the model is loaded. */
    Facts facts();

    /**
     * What the model reads and writes, and its sizes.
     *
     * @param inputs the modalities a request may carry: {@code TEXT}, and the media the attached
     *     projectors read ({@code IMAGE}, {@code VIDEO}, {@code AUDIO})
     * @param outputs {@code TEXT}, and {@code AUDIO} when a speech head is attached
     * @param contextCapacity prompt plus completion positions this instance serves
     * @param trainedContextLength the model's maximum context, as trained
     * @param vocabularySize the model's vocabulary size
     * @param blockCaching whether the prompt cache's block layer exists for this model
     * @param speculationReady whether a self-speculation companion is attached and ready
     */
    record Facts(
            Set<Modality> inputs,
            Set<Modality> outputs,
            int contextCapacity,
            int trainedContextLength,
            int vocabularySize,
            boolean blockCaching,
            boolean speculationReady) {
        public Facts {
            inputs = Set.copyOf(inputs);
            outputs = Set.copyOf(outputs);
        }
    }

    /**
     * Lowers an already-tokenized prompt through the same sampling, grammar, timeout, stop and
     * cache path as chat; see {@link ChatEngine#prepareRaw}. Close it after {@link
     * #complete(ChatBackend.PreparedRequest, ChatEngine.ReplySink)}.
     */
    PreparedRequest prepareRaw(
            int[] promptTokens,
            Sampling sampling,
            int maxOutputTokens,
            Duration timeout,
            String grammar,
            List<String> stops);

    /** The current self-speculation depth; 0 = plain decoding. */
    int speculationDepth();

    /** The prompt cache's latest health reading. */
    PromptCache.Sample cacheSample();

    /** The projected-media cache's latest health reading. */
    MediaEncodingCache.Sample mediaCacheSample();
}

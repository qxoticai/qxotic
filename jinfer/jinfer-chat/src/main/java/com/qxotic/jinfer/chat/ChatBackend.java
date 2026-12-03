package com.qxotic.jinfer.chat;

import com.qxotic.jinfer.media.Media;
import com.qxotic.toknroll.Tokenizer;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;

/**
 * What the integrations (LangChain4j, Spring AI, the server's chat path) need from a chat model:
 * {@link ChatEngine} in this process, or another implementation that runs the model elsewhere, e.g.
 * in a supervised child JVM so a native crash does not take the application down.
 *
 * <p>Requests, sinks and completions are {@link ChatEngine}'s own types, so a caller written
 * against this interface behaves the same over either.
 */
public interface ChatBackend extends AutoCloseable {

    /** The name the model is served under. */
    String modelName();

    /** The model's recommended sampling, to resolve a request's {@code Sampling} with. */
    LoadedModel.SamplingDefaults samplingDefaults();

    /** See {@link ChatEngine#thinkingPolicy()}. */
    ChatTemplate.ThinkingPolicy thinkingPolicy();

    /** See {@link ChatEngine#requireThinkingRenderable(boolean)}. */
    void requireThinkingRenderable(boolean thinking);

    /**
     * Checks and lowers a request, on the caller's thread, so its errors are thrown before a stream
     * starts; close it after {@link #complete(PreparedRequest, ChatEngine.ReplySink)}.
     */
    PreparedRequest prepare(ChatEngine.Request request);

    /**
     * Runs a request this backend prepared.
     *
     * @throws IllegalArgumentException if {@code prepared} comes from another backend
     */
    ChatEngine.Completion complete(PreparedRequest prepared, ChatEngine.ReplySink out);

    /** Prepares, completes and releases one request. */
    ChatEngine.Completion complete(ChatEngine.Request request, ChatEngine.ReplySink out);

    /** Runs a streaming generation off the caller's thread, one at a time. */
    void stream(Runnable generation);

    /** See {@link ChatEngine#definePrompt(Conversation)}. */
    void definePrompt(Conversation prefix);

    /** See {@link ChatEngine#freezePrompts(Path)}. */
    void freezePrompts(Path out);

    /** See {@link ChatEngine#speculationDepth(int)}. */
    ChatBackend speculationDepth(int depth);

    /** This model's tokenizer: token counting, raw prompts. */
    Tokenizer tokenizer();

    /**
     * Whether {@link #mediaPositions} can answer: the model has a template that plans media. A
     * token estimator refuses media up front, before decoding it, when this is false.
     */
    boolean plansMediaPositions();

    /**
     * Prompt positions one media item takes, from the family's preprocessing plan (token
     * estimators).
     *
     * @throws UnsupportedOperationException when the family does not plan media positions
     */
    int mediaPositions(Media media);

    @Override
    void close();

    /** A request {@link #prepare prepared} by a backend, opaque to its caller. */
    interface PreparedRequest extends AutoCloseable {

        /** Prepared model-input positions, including template scaffolding and media rows. */
        int promptTokens();

        /** The request's wall-clock budget; {@link Duration#ZERO} = none. */
        Duration timeout();

        /**
         * The request's extra stop strings; the caller truncates the reply with {@link TextStops}.
         */
        List<String> stops();

        @Override
        void close();
    }
}

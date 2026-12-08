package com.qxotic.jinfer.server;

import com.qxotic.jinfer.media.Media;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.ObjIntConsumer;

/**
 * The live output channels of a streaming generation: the text and reasoning sinks. They travel
 * together so {@link Generation} takes one parameter instead of loose nulls for the common
 * non-streaming case ({@link #NONE}). Either channel may be null (completions have no reasoning
 * lane).
 *
 * <p>There is deliberately no running token counter here. One existed, and the pipeline only filled
 * it AFTER the pass completed - so every delta chunk carried a {@code usage} object reading all
 * zeros, a non-standard field that was also never true. Real usage rides the terminal chunk, built
 * from the finished {@link Reply}.
 */
record Sinks(
        Consumer<String> onText,
        Consumer<String> onReasoning,
        Consumer<Media.Audio> onSpeech,
        ObjIntConsumer<String> onToolCallText,
        BooleanSupplier cancelled) {

    /** No streaming: the result carries the full text and usage, so every channel is absent. */
    static final Sinks NONE = new Sinks(null, null, null);

    /** Channels of a pass nobody cancels, its tool calls read from the finished reply. */
    Sinks(Consumer<String> onText, Consumer<String> onReasoning, Consumer<Media.Audio> onSpeech) {
        this(onText, onReasoning, onSpeech, (text, call) -> {}, () -> false);
    }

    /** These channels, the pass ending once {@code cancelled} answers true. */
    Sinks until(BooleanSupplier cancelled) {
        return new Sinks(onText, onReasoning, onSpeech, onToolCallText, cancelled);
    }

    /** These channels, each tool call's text going to {@code onToolCallText} as it is written. */
    Sinks toolCalls(ObjIntConsumer<String> onToolCallText) {
        return new Sinks(onText, onReasoning, onSpeech, onToolCallText, cancelled);
    }

    /** Text and reasoning, no speech. */
    Sinks(Consumer<String> onText, Consumer<String> onReasoning) {
        this(onText, onReasoning, null);
    }

    /** A single text channel (completions and the Responses API). */
    static Sinks text(Consumer<String> onText) {
        return new Sinks(onText, null);
    }
}

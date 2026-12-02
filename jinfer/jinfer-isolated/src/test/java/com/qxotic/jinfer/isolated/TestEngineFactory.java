package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.EmbeddingModel;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Reranker;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.LoadedReranker;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestLanguageModel;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.DoubleConsumer;

/**
 * Child-side test factory: a weightless model that always says 'x', no GGUF needed. Options: {@code
 * fail} throws at load, {@code tokenMillis} sleeps that long per token.
 */
public final class TestEngineFactory implements EngineFactory {

    @Override
    public ChatEngine open(LoadSpec spec) {
        if (spec.options().containsKey("fail")) {
            throw new IllegalStateException("load refused: " + spec.options().get("fail"));
        }
        long tokenMillis = Long.parseLong(spec.options().getOrDefault("tokenMillis", "0"));
        var tokenizer = TestLanguageModel.TOKENIZER;
        ChatTemplate template =
                (conversation, capacity, sink) -> {
                    for (var message : conversation.messages()) {
                        int[] ids = tokenizer.encodeToArray(message.text());
                        if (ids.length > 0) sink.accept(Batch.prefill(ids));
                    }
                    sink.accept(Batch.step(0));
                    return new ChatTemplate.ReplyState(
                            IntSequence.empty(), ReplyParser.spans(tokenizer));
                };
        var loaded =
                new LoadedModel<>(
                        new Slow(new TestLanguageModel(), tokenMillis),
                        tokenizer,
                        "",
                        Set.of(),
                        new ContentKey("test-language-model"),
                        Optional.of(template),
                        new LoadedModel.SamplingDefaults(0.7f, null, 40, null));
        return new ChatEngine(loaded, spec.model(), EngineFactory.cacheOptions(spec));
    }

    /** The test tokenizer, in the parent: there is no GGUF to read it from. */
    @Override
    public Tokenizer tokenizer(LoadSpec spec) {
        return TestLanguageModel.TOKENIZER;
    }

    /**
     * A 4-wide embedder (Matryoshka down to 2): a text of {@code L} tokens starting with {@code t}
     * embeds as {@code [L, t, 1, 2]}; {@code embed(parts)} as {@code [parts, media parts, 1, 2]}.
     */
    @Override
    public LoadedEmbedder<?> openEmbedder(LoadSpec spec, Arena arena) {
        if (spec.options().containsKey("fail")) {
            throw new IllegalStateException("load refused: " + spec.options().get("fail"));
        }
        return new LoadedEmbedder<>(
                new FakeEmbedding(),
                TestLanguageModel.TOKENIZER,
                IntSequence.empty(),
                IntSequence.empty(),
                4,
                2,
                spec.model(),
                "query: ",
                "document: ");
    }

    /** Scores a document by its length, plus 1000 when the instruction is not the default. */
    @Override
    public LoadedReranker<?> openReranker(LoadSpec spec, Arena arena) {
        TestLanguageModel model = new TestLanguageModel();
        Reranker<TestLanguageModel.State> reranker =
                new Reranker<>() {
                    @Override
                    public TestLanguageModel model() {
                        return model;
                    }

                    @Override
                    public String defaultInstruction() {
                        return "judge";
                    }

                    @Override
                    public int scoreAll(
                            TestLanguageModel.State state,
                            String instruction,
                            String query,
                            List<String> documents,
                            DoubleConsumer sink) {
                        int tokens = 0;
                        for (String d : documents) {
                            sink.accept(d.length() + (instruction.equals("judge") ? 0 : 1000));
                            tokens += query.length() + d.length();
                        }
                        return tokens;
                    }
                };
        return new LoadedReranker<>(model, reranker, spec.model());
    }

    record FakeConfiguration(int vocabularySize, int maxContextLength)
            implements ContextConfiguration {}

    static final class FakeState extends ContextState {
        FakeState(int context, int batch, MemoryArena<MemorySegment> arena, boolean owns) {
            super(context, batch, arena, owns);
        }

        @Override
        protected void clearHistory() {}
    }

    static final class FakeEmbedding implements EmbeddingModel<FakeConfiguration, Void, FakeState> {

        @Override
        public FakeConfiguration configuration() {
            return new FakeConfiguration(256, 1024);
        }

        @Override
        public Void weights() {
            return null;
        }

        @Override
        public FakeState newState(int context, int batch) {
            return new FakeState(context, batch, Arenas.newCrossThreadMemoryArena(), true);
        }

        @Override
        public FakeState newState(int context, int batch, MemoryArena<MemorySegment> arena) {
            return new FakeState(context, batch, arena, false);
        }

        @Override
        public void ingest(FakeState state, Batch batch) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void projectEmbedding(
                FakeState state, int outputIndex, Consumer<MemoryView<?>> consumer) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void embedAll(
                FakeState state, Batch.Input.Sequences sequences, Consumer<MemoryView<?>> sink) {
            int[] ids = sequences.tokens().ids();
            int at = 0;
            for (int length : sequences.seqLen()) {
                sink.accept(view(length, ids[at], 1, 2));
                at += length;
            }
        }

        @Override
        public int embed(FakeState state, List<?> parts, Consumer<MemoryView<?>> consumer) {
            long media = parts.stream().filter(p -> p instanceof Media).count();
            consumer.accept(view(parts.size(), media, 1, 2));
            return parts.size();
        }

        private static MemoryView<?> view(float... values) {
            return Views.wrap(
                    MemorySegment.ofArray(values.clone()),
                    DataType.FP32,
                    Shape.flat(values.length));
        }
    }

    /** Delegates to the test model, sleeping on every logits read. */
    private record Slow(TestLanguageModel model, long millis)
            implements LanguageModel<
                    TestLanguageModel.Configuration, Void, TestLanguageModel.State> {

        @Override
        public TestLanguageModel.Configuration configuration() {
            return model.configuration();
        }

        @Override
        public Void weights() {
            return null;
        }

        @Override
        public TestLanguageModel.State newState(int context, int batch) {
            return model.newState(context, batch);
        }

        @Override
        public TestLanguageModel.State newState(
                int context, int batch, MemoryArena<MemorySegment> arena) {
            return model.newState(context, batch, arena);
        }

        @Override
        public void ingest(TestLanguageModel.State state, Batch batch) {
            model.ingest(state, batch);
        }

        @Override
        public MemoryView<?> logits(TestLanguageModel.State state, int output) {
            if (millis > 0) {
                try {
                    Thread.sleep(millis);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            return model.logits(state, output);
        }

        @Override
        public Optional<CheckpointCodec<TestLanguageModel.State>> checkpointCodec() {
            return model.checkpointCodec();
        }
    }
}

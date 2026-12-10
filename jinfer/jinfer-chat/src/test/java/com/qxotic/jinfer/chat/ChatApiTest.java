package com.qxotic.jinfer.chat;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Normalizer;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.TokenType;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Toknroll;
import com.qxotic.toknroll.Vocabulary;
import com.qxotic.toknroll.impl.ImplAccessor;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.stream.IntStream;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.junit.jupiter.api.Test;

final class ChatApiTest {
    private static final ByteTokenizer TOKENIZER = new ByteTokenizer();

    @Test
    void chatTemplatesNeedNoPromptStartByDefault() {
        ChatTemplate template = (conversation, batchCapacity, sink) -> null;

        assertTrue(template.promptStart().isEmpty());
    }

    @Test
    void rawPromptStartIsAddedExactlyOnce() {
        int[] bare = {3, 4};
        int[] explicit = {1, 2, 3, 4};
        IntSequence start = IntSequence.of(1, 2);

        assertArrayEquals(new int[] {1, 2, 3, 4}, ChatEngine.withPromptStart(bare, start));
        assertSame(explicit, ChatEngine.withPromptStart(explicit, start));
        assertArrayEquals(
                new int[] {1, 2, 1, 3}, ChatEngine.withPromptStart(new int[] {1, 3}, start));
        assertSame(bare, ChatEngine.withPromptStart(bare, IntSequence.empty()));
    }

    @Test
    void promptWriterPreservesRunsAndBoundsBatches() {
        TOKENIZER.takeEncoded();
        List<Batch> batches = new ArrayList<>();
        PromptWriter writer = new PromptWriter(TOKENIZER, 2, batches::add);
        writer.text("a").trusted("b<eot>c").text("d").finish();

        assertEquals(List.of("ab", "cd"), TOKENIZER.takeEncoded());
        assertArrayEquals(TOKENIZER.ids("ab", ByteTokenizer.EOT, "cd"), Batch.tokenIds(batches));
        assertTrue(batches.stream().allMatch(batch -> batch.count() <= 2));
    }

    @Test
    void trustedTextRecognizesPrefixingSpecialSpellings() {
        List<Batch> batches = new ArrayList<>();
        new PromptWriter(TOKENIZER, 32, batches::add).trusted("<x<x-long>").finish();

        assertArrayEquals(
                new int[] {ByteTokenizer.X, ByteTokenizer.X_LONG}, Batch.tokenIds(batches));
    }

    @Test
    void promptWriterTracksStartForMetaspaceFirstScheme() {
        int size = 264;
        String[] tokens = new String[size];
        int[] types = new int[size];
        float[] scores = new float[size];
        for (int b = 0; b < 256; b++) {
            tokens[b] = String.format("<0x%02X>", b);
            types[b] = StandardTokenType.BYTE.getId();
        }
        tokens[256] = "<|im_start|>";
        types[256] = StandardTokenType.CONTROL.getId();
        scores[256] = -1000f;
        tokens[257] = "<|im_end|>";
        types[257] = StandardTokenType.CONTROL.getId();
        scores[257] = -1000f;
        tokens[258] = "▁";
        types[258] = StandardTokenType.NORMAL.getId();
        scores[258] = -1f;
        tokens[259] = "a";
        types[259] = StandardTokenType.NORMAL.getId();
        scores[259] = 1f;
        tokens[260] = "b";
        types[260] = StandardTokenType.NORMAL.getId();
        scores[260] = 1f;
        tokens[261] = "▁a";
        types[261] = StandardTokenType.NORMAL.getId();
        scores[261] = 5f;
        tokens[262] = "ab";
        types[262] = StandardTokenType.NORMAL.getId();
        scores[262] = 10f;
        tokens[263] = "▁ab";
        types[263] = StandardTokenType.NORMAL.getId();
        scores[263] = 15f;
        Vocabulary vocab = ImplAccessor.createVocabulary(tokens, types);
        Tokenizer base =
                Toknroll.pipeline(
                        Normalizer.identity(), Toknroll.sentencePieceBpeModel(vocab, scores));
        Tokenizer spmFirst =
                ImplAccessor.metaspaceTokenizer(
                        base, text -> text.toString().replace(' ', '▁'), "first", true);

        List<Batch> batches = new ArrayList<>();
        new PromptWriter(spmFirst, 32, batches::add)
                .id(256)
                .text("a\nab")
                .id(257)
                .text("\n")
                .finish();
        assertArrayEquals(
                SpecialTokens.encode(spmFirst, "<|im_start|>a\nab<|im_end|>\n").toArray(),
                Batch.tokenIds(batches));

        List<Batch> plainStart = new ArrayList<>();
        new PromptWriter(spmFirst, 32, plainStart::add).text("ab").finish();
        assertArrayEquals(new int[] {263}, Batch.tokenIds(plainStart));
    }

    @Test
    void mediaRowsAreStreamedWithTheirKey() {
        List<Batch> batches = new ArrayList<>();
        ContentKey key = new ContentKey("media:test");
        Media.Image image = new Media.Image(new float[] {0, 0, 0}, 1, 1, 3);
        try (Arena arena = Arena.ofConfined()) {
            PromptWriter writer = new PromptWriter(TOKENIZER, 2, batches::add);
            writer.text("x");
            writer.media(
                    image,
                    key,
                    new MediaProjector<Media.Image>() {
                        @Override
                        public int positions(Media.Image source) {
                            return 2;
                        }

                        @Override
                        public Batch.Positions decoderPositions(Media.Image source) {
                            return new Batch.Positions(3, new int[] {0, 0, 0, 0, 0, 1}, 1);
                        }

                        @Override
                        public void project(
                                Media.Image source, int max, Consumer<MemoryView<?>> sink) {
                            sink.accept(Views.allocateF32(MemoryAllocators.ofArena(arena), 2, 4));
                        }
                    },
                    true);
            writer.text("y").finish();
        }

        assertEquals(3, batches.size());
        Batch.Input.Embeddings media =
                assertInstanceOf(Batch.Input.Embeddings.class, batches.get(1).input());
        assertEquals(key, media.contentKey());
        assertTrue(media.bidirectional());
        assertEquals(1, media.positions().advance());
        assertEquals(1, media.positions().value(1, 2));
    }

    @Test
    void cachedMediaUsesOneFragmentPathAndTracesOnlyActualProjection() throws Exception {
        Media.Image image = image(2, 3, 3);
        ContentKey key = new ContentKey("media:test");
        MediaEncodingCache cache = new MediaEncodingCache(1024);
        AtomicInteger projections = new AtomicInteger();
        Path recordingPath = Files.createTempFile("jinfer-media-cache", ".jfr");

        try (Recording recording = new Recording()) {
            recording.enable("jinfer.MediaProjection");
            recording.start();
            for (int pass = 0; pass < 2; pass++) {
                List<Batch> batches = new ArrayList<>();
                PromptWriter outer = new PromptWriter(TOKENIZER, 32, cache, batches::add);
                outer.text("before");
                outer.cachedMedia(
                        image,
                        key,
                        fragment -> {
                            assertNotSame(outer, fragment);
                            projections.incrementAndGet();
                            sleep(Duration.ofMillis(2));
                            fragment.id(ByteTokenizer.X);
                        });
                outer.text("after").finish();
                assertArrayEquals(
                        TOKENIZER.ids("before", ByteTokenizer.X, "after"), Batch.tokenIds(batches));
            }
            recording.stop();
            recording.dump(recordingPath);
        }

        assertEquals(1, projections.get(), "a cache hit must not invoke the projector");
        assertEquals(1, cache.sample().misses());
        assertEquals(1, cache.sample().hits());
        RecordedEvent event = event(recordingPath, "jinfer.MediaProjection", 0);
        assertEquals("image", event.getString("modality"));
        assertEquals(3, event.getInt("sourceWidth"));
        assertEquals(2, event.getInt("sourceHeight"));
        assertEquals(3, event.getInt("sourceChannels"));
        assertEquals("", event.getString("errorType"));
        assertTrue(event.getDuration().toNanos() > 0);
        assertEquals(1, events(recordingPath, "jinfer.MediaProjection").size());
    }

    @Test
    void uncachedMediaStillUsesAFreshAutoFinishedFragment() {
        List<Batch> batches = new ArrayList<>();
        PromptWriter outer = new PromptWriter(TOKENIZER, 32, batches::add);

        outer.cachedMedia(
                image(1, 1, 3),
                null,
                fragment -> {
                    assertNotSame(outer, fragment);
                    fragment.id(ByteTokenizer.X);
                });
        outer.finish();

        assertArrayEquals(new int[] {ByteTokenizer.X}, Batch.tokenIds(batches));
    }

    @Test
    void mediaProjectionReportsAudioAndSampledVideoSizes() throws Exception {
        Media.Audio audio = new Media.Audio(new float[160_000], 16_000, 1);
        Media.Image frame = image(2, 3, 3);
        Media.Video video =
                new Media.Video(
                        IntStream.range(0, 10)
                                .mapToObj(i -> new Media.Video.Frame(frame, Duration.ofSeconds(i)))
                                .toList());
        Media.Video mixed =
                new Media.Video(
                        List.of(
                                new Media.Video.Frame(frame, Duration.ZERO),
                                new Media.Video.Frame(image(1, 1, 3), Duration.ofSeconds(1))));
        Path recordingPath = Files.createTempFile("jinfer-media-sizes", ".jfr");

        try (Recording recording = new Recording()) {
            recording.enable("jinfer.MediaProjection");
            recording.start();
            projectEmpty(audio);
            projectEmpty(video);
            projectEmpty(mixed);
            recording.stop();
            recording.dump(recordingPath);
        }

        RecordedEvent audioEvent = event(recordingPath, "jinfer.MediaProjection", 0);
        assertEquals("audio", audioEvent.getString("modality"));
        assertEquals(1, audioEvent.getInt("sourceChannels"));
        assertEquals(16_000, audioEvent.getInt("sourceSampleRate"));
        assertEquals(Duration.ofSeconds(10).toNanos(), audioEvent.getLong("sourceDuration"));

        RecordedEvent videoEvent = event(recordingPath, "jinfer.MediaProjection", 1);
        assertEquals("video", videoEvent.getString("modality"));
        assertEquals(10, videoEvent.getInt("sampledFrames"));
        assertEquals(3, videoEvent.getInt("sourceWidth"));
        assertEquals(2, videoEvent.getInt("sourceHeight"));
        assertEquals(3, videoEvent.getInt("sourceChannels"));

        RecordedEvent mixedEvent = event(recordingPath, "jinfer.MediaProjection", 2);
        assertEquals(2, mixedEvent.getInt("sampledFrames"));
        assertEquals(0, mixedEvent.getInt("sourceWidth"));
        assertEquals(0, mixedEvent.getInt("sourceHeight"));
        assertEquals(0, mixedEvent.getInt("sourceChannels"));
    }

    @Test
    void mediaProjectionRecordsFailureWithoutChangingIt() throws Exception {
        Path recordingPath = Files.createTempFile("jinfer-media-failure", ".jfr");
        IllegalStateException failure = new IllegalStateException("projector failed");

        try (Recording recording = new Recording()) {
            recording.enable("jinfer.MediaProjection");
            recording.start();
            PromptWriter writer = new PromptWriter(TOKENIZER, 32, ignored -> {});
            IllegalStateException thrown =
                    assertThrows(
                            IllegalStateException.class,
                            () ->
                                    writer.cachedMedia(
                                            image(1, 1, 3),
                                            null,
                                            ignored -> {
                                                throw failure;
                                            }));
            assertEquals(failure, thrown);
            recording.stop();
            recording.dump(recordingPath);
        }

        RecordedEvent event = event(recordingPath, "jinfer.MediaProjection", 0);
        assertEquals("IllegalStateException", event.getString("errorType"));
    }

    @Test
    void seedSetsReasoningStateWithoutLeakingPromptText() {
        ReplyParser parser = ReplyParser.spans(TOKENIZER);
        parser.seed(IntSequence.of(ByteTokenizer.THINK_OPEN).concat(TOKENIZER.encode("prompt")));

        assertEquals(Channel.REASONING, parser.channel());
        TOKENIZER.encode("thought").forEachInt(parser::feed);
        parser.feed(ByteTokenizer.THINK_CLOSE);
        TOKENIZER.encode("answer").forEachInt(parser::feed);

        Message reply = parser.finish();
        Content.Reasoning reasoning =
                assertInstanceOf(Content.Reasoning.class, reply.content().get(0));
        assertEquals("thought", reasoning.text());
        assertEquals("answer", assertInstanceOf(Content.Text.class, reply.content().get(1)).text());
    }

    @Test
    void seededThinkingIsNotReplyContent() {
        for (boolean split : List.of(false, true)) {
            ReplyParser parser = ReplyParser.spans(TOKENIZER);
            if (split) {
                parser.seed(IntSequence.of(ByteTokenizer.THINK_OPEN));
                parser.seed(IntSequence.of(ByteTokenizer.THINK_CLOSE));
            } else {
                parser.seed(IntSequence.of(ByteTokenizer.THINK_OPEN, ByteTokenizer.THINK_CLOSE));
            }
            parser.seed(IntSequence.empty());
            assertEquals(Channel.CONTENT, parser.channel());
            Message reply = ReplyParser.parse(parser, TOKENIZER.encode("answer"));
            assertEquals("answer", reply.text());
            assertEquals(List.of(new Content.Text("answer")), reply.content());
        }
    }

    @Test
    void aClosedSeededThoughtDoesNotLeakPromptText() {
        ReplyParser parser = ReplyParser.spans(TOKENIZER);
        parser.seed(
                IntSequence.of(ByteTokenizer.THINK_OPEN)
                        .concat(TOKENIZER.encode("prompt-only thought"))
                        .concat(IntSequence.of(ByteTokenizer.THINK_CLOSE)));
        Message reply = ReplyParser.parse(parser, TOKENIZER.encode("answer"));
        assertEquals(1, reply.content().size());
        assertEquals(
                "answer", assertInstanceOf(Content.Text.class, reply.content().getFirst()).text());
    }

    @Test
    void forcedCallSeedKeepsOpenCapture() {
        ReplyParser parser =
                ReplyParser.spans(
                        TOKENIZER,
                        "<call>",
                        "</call>",
                        text -> List.of(new Content.ToolCall("", text, Map.of())));
        parser.seed(IntSequence.of(ByteTokenizer.CALL_OPEN).concat(TOKENIZER.encode("wea")));
        TOKENIZER.encode("ther").forEachInt(parser::feed);
        parser.feed(ByteTokenizer.CALL_CLOSE);

        Content.ToolCall call =
                assertInstanceOf(Content.ToolCall.class, parser.finish().content().getFirst());
        assertEquals("weather", call.name());
    }

    @Test
    void unclaimedCallSyntaxStaysVisibleText() {
        ReplyParser parser =
                ReplyParser.spans(
                        TOKENIZER,
                        "<call>",
                        "</call>",
                        text -> List.of(new Content.ToolCall("", text, Map.of())));
        parser.disableToolCalls();
        parser.feed(ByteTokenizer.CALL_OPEN);
        TOKENIZER.encode("weather").forEachInt(parser::feed);
        assertEquals(Channel.CONTENT, parser.channel());
        ReplyParser.Fragment close = parser.feed(ByteTokenizer.CALL_CLOSE);

        assertEquals("weather", close.text());
        Message reply = parser.finish();
        assertEquals("weather", reply.text());
        assertTrue(reply.content().stream().noneMatch(Content.ToolCall.class::isInstance));
    }

    @Test
    void droppingAlsoFiltersPromptOwnedTokens() {
        ReplyParser parser =
                ReplyParser.dropping(ReplyParser.spans(TOKENIZER), ByteTokenizer.THINK_CLOSE);
        parser.seed(IntSequence.of(ByteTokenizer.THINK_OPEN, ByteTokenizer.THINK_CLOSE));

        assertEquals(Channel.REASONING, parser.channel());
    }

    @Test
    void droppingPreservesParserLifecycle() {
        ReplyParser parser =
                ReplyParser.dropping(ReplyParser.spans(TOKENIZER), ByteTokenizer.THINK_CLOSE);
        assertEquals("", parser.feed(ByteTokenizer.THINK_CLOSE).text());
        assertThrows(IllegalStateException.class, () -> parser.seed(IntSequence.empty()));
        parser.finish();
        assertThrows(IllegalStateException.class, () -> parser.feed(ByteTokenizer.THINK_CLOSE));
    }

    private static Media.Image image(int height, int width, int channels) {
        return new Media.Image(new float[height * width * channels], height, width, channels);
    }

    private static void projectEmpty(Media source) {
        PromptWriter writer = new PromptWriter(TOKENIZER, 32, ignored -> {});
        writer.cachedMedia(source, null, ignored -> {});
        writer.finish();
    }

    private static RecordedEvent event(Path recording, String name, int index) throws Exception {
        return events(recording, name).get(index);
    }

    private static List<RecordedEvent> events(Path recording, String name) throws Exception {
        try (RecordingFile file = new RecordingFile(recording)) {
            List<RecordedEvent> found = new ArrayList<>();
            while (file.hasMoreEvents()) {
                RecordedEvent event = file.readEvent();
                if (event.getEventType().getName().equals(name)) found.add(event);
            }
            return found;
        }
    }

    private static void sleep(Duration duration) {
        try {
            Thread.sleep(duration);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError(interrupted);
        }
    }

    private static final class ByteTokenizer implements Tokenizer {
        static final int BOS = 0;
        static final int START_HEADER = 1;
        static final int END_HEADER = 2;
        static final int EOT = 3;
        static final int THINK_OPEN = 4;
        static final int THINK_CLOSE = 5;
        static final int CALL_OPEN = 6;
        static final int CALL_CLOSE = 7;
        static final int X = 8;
        static final int X_LONG = 9;
        private static final int BYTE_OFFSET = 10;
        private static final List<String> SPECIALS =
                List.of(
                        "<bos>",
                        "<header>",
                        "</header>",
                        "<eot>",
                        "<think>",
                        "</think>",
                        "<call>",
                        "</call>",
                        "<x",
                        "<x-long>");

        private final Vocabulary vocabulary = new ByteVocabulary();
        private final List<String> encoded = new ArrayList<>();

        @Override
        public Vocabulary vocabulary() {
            return vocabulary;
        }

        @Override
        public void encodeInto(CharSequence text, int start, int end, IntSequence.Builder out) {
            String value = text.subSequence(start, end).toString();
            encoded.add(value);
            for (byte next : value.getBytes(StandardCharsets.UTF_8))
                out.add(BYTE_OFFSET + (next & 255));
        }

        @Override
        public int countTokens(CharSequence text, int start, int end) {
            return text.subSequence(start, end).toString().getBytes(StandardCharsets.UTF_8).length;
        }

        @Override
        public int decodeBytesInto(IntSequence tokens, int from, ByteBuffer out) {
            if (from == tokens.length()) return 0;
            int token = tokens.intAt(from);
            byte[] bytes =
                    token < BYTE_OFFSET
                            ? SPECIALS.get(token).getBytes(StandardCharsets.UTF_8)
                            : new byte[] {(byte) (token - BYTE_OFFSET)};
            out.put(bytes);
            return 1;
        }

        List<String> takeEncoded() {
            List<String> copy = List.copyOf(encoded);
            encoded.clear();
            return copy;
        }

        int[] ids(Object... parts) {
            IntSequence.Builder out = IntSequence.newBuilder();
            for (Object part : parts) {
                if (part instanceof Integer token) out.add(token);
                else
                    for (byte next : ((String) part).getBytes(StandardCharsets.UTF_8))
                        out.add(BYTE_OFFSET + (next & 255));
            }
            return out.build().toArray();
        }

        private static final class ByteVocabulary implements Vocabulary {
            @Override
            public int size() {
                return BYTE_OFFSET + 256;
            }

            @Override
            public String token(int id) {
                if (!contains(id)) throw new NoSuchElementException("id " + id);
                return id < BYTE_OFFSET ? SPECIALS.get(id) : "byte:" + (id - BYTE_OFFSET);
            }

            @Override
            public int id(String text) {
                int id = SPECIALS.indexOf(text);
                if (id < 0) throw new NoSuchElementException(text);
                return id;
            }

            @Override
            public boolean contains(int id) {
                return id >= 0 && id < size();
            }

            @Override
            public boolean contains(String text) {
                return SPECIALS.contains(text);
            }

            @Override
            public boolean isTokenOfType(int id, TokenType type) {
                if (!contains(id)) throw new NoSuchElementException("id " + id);
                if (type == StandardTokenType.NORMAL) return id >= BYTE_OFFSET;
                if (type == StandardTokenType.CONTROL) return id < BYTE_OFFSET;
                return false;
            }

            @Override
            public Iterator<Map.Entry<String, Integer>> iterator() {
                return IntStream.range(0, size())
                        .<Map.Entry<String, Integer>>mapToObj(i -> Map.entry(token(i), i))
                        .iterator();
            }
        }
    }
}

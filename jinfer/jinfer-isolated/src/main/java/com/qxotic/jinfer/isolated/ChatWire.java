package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.Channel;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.JsonCodec;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.MediaEncodingCache;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Modality;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.ServingBackend;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import com.qxotic.toknroll.IntSequence;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;

/**
 * The {@code llm} service's payloads: jinfer's chat values written field by field with {@link
 * Wire}, never Java serialization. JSON-shaped values (tool definitions, call arguments, template
 * kwargs) travel as JSON text through {@link JsonCodec}, so they come back as jinfer's own value
 * model (integers as {@code Long}). Roles and channels come back as the shared constants when they
 * name one, since callers compare them with {@code ==}.
 */
final class ChatWire {

    private ChatWire() {}

    // ------------------------------------------------------------------ load

    static void writeSpec(Wire.Writer w, LoadSpec spec) {
        w.string(spec.model());
        writeStringMap(w, spec.companions());
        writeNullableInt(w, spec.retainedSessions());
        writeNullableInt(w, spec.contextCapacity());
        writeNullableLong(w, spec.blockBudgetBytes());
        w.string(spec.catalog());
        w.bool(spec.catalogReadOnly());
        writeNullableInt(w, spec.speculationDepth());
        w.string(spec.factory());
        writeStringMap(w, spec.options());
    }

    static LoadSpec readSpec(Wire.Reader r) {
        return new LoadSpec(
                r.string(),
                readStringMap(r),
                readNullableInt(r),
                readNullableInt(r),
                readNullableLong(r),
                r.string(),
                r.bool(),
                readNullableInt(r),
                r.string(),
                readStringMap(r));
    }

    /** What the parent learns of a loaded model. */
    record ModelInfo(
            String modelName,
            LoadedModel.SamplingDefaults samplingDefaults,
            ChatTemplate.ThinkingPolicy thinkingPolicy,
            boolean plansMediaPositions,
            ServingBackend.Facts facts) {}

    static void writeInfo(Wire.Writer w, ModelInfo info) {
        w.string(info.modelName());
        LoadedModel.SamplingDefaults d = info.samplingDefaults();
        writeNullableFloat(w, d.temperature());
        writeNullableFloat(w, d.topP());
        writeNullableInt(w, d.topK());
        writeNullableFloat(w, d.minP());
        w.string(info.thinkingPolicy().name()).bool(info.plansMediaPositions());
        writeFacts(w, info.facts());
    }

    private static void writeFacts(Wire.Writer w, ServingBackend.Facts f) {
        writeModalities(w, f.inputs());
        writeModalities(w, f.outputs());
        w.i32(f.contextCapacity()).i32(f.trainedContextLength()).i32(f.vocabularySize());
        w.bool(f.blockCaching()).bool(f.speculationReady());
    }

    private static ServingBackend.Facts readFacts(Wire.Reader r) {
        return new ServingBackend.Facts(
                readModalities(r),
                readModalities(r),
                r.i32(),
                r.i32(),
                r.i32(),
                r.bool(),
                r.bool());
    }

    private static void writeModalities(Wire.Writer w, Set<Modality> modalities) {
        w.i32(modalities.size());
        for (Modality m : modalities) w.string(m.name());
    }

    private static Set<Modality> readModalities(Wire.Reader r) {
        int n = count(r);
        Set<Modality> modalities = EnumSet.noneOf(Modality.class);
        for (int i = 0; i < n; i++) modalities.add(Modality.valueOf(r.string()));
        return modalities;
    }

    /** What a server reads that changes while the model is loaded. */
    record ServingState(
            int speculationDepth, PromptCache.Sample cache, MediaEncodingCache.Sample media) {}

    static void writeServingState(Wire.Writer w, ServingState s) {
        w.i32(s.speculationDepth());
        PromptCache.Sample c = s.cache();
        w.i32(c.retainedSessions()).i32(c.retainedSessionLimit());
        w.i64(c.sessionHits()).i64(c.stateAllocations()).i64(c.sessionSnapshotBytes());
        w.i32(c.blocks());
        w.i64(c.bytes()).i64(c.budgetBytes()).i64(c.blockHits()).i64(c.blockMisses());
        w.i64(c.blockEvictions()).i64(c.blockDiscards()).i64(c.blockRefusals());
        MediaEncodingCache.Sample m = s.media();
        w.i32(m.entries()).i64(m.bytes()).i64(m.budgetBytes());
        w.i64(m.hits()).i64(m.misses()).i64(m.refusals());
    }

    static ServingState readServingState(Wire.Reader r) {
        int depth = r.i32();
        PromptCache.Sample cache =
                new PromptCache.Sample(
                        r.i32(), r.i32(), r.i64(), r.i64(), r.i64(), r.i32(), r.i64(), r.i64(),
                        r.i64(), r.i64(), r.i64(), r.i64(), r.i64());
        MediaEncodingCache.Sample media =
                new MediaEncodingCache.Sample(r.i32(), r.i64(), r.i64(), r.i64(), r.i64(), r.i64());
        return new ServingState(depth, cache, media);
    }

    /** The arguments of {@link ServingBackend#prepareRaw}. */
    record RawPrompt(
            int[] promptTokens,
            Sampling sampling,
            int maxOutputTokens,
            Duration timeout,
            String grammar,
            List<String> stops) {}

    static void writeRawPrompt(Wire.Writer w, RawPrompt p) {
        writeInts(w, p.promptTokens());
        writeSampling(w, p.sampling());
        w.i32(p.maxOutputTokens());
        writeDuration(w, p.timeout());
        w.string(p.grammar());
        writeStrings(w, p.stops());
    }

    static RawPrompt readRawPrompt(Wire.Reader r) {
        return new RawPrompt(
                readInts(r), readSampling(r), r.i32(), readDuration(r), r.string(), readStrings(r));
    }

    static ModelInfo readInfo(Wire.Reader r) {
        String name = r.string();
        LoadedModel.SamplingDefaults defaults =
                new LoadedModel.SamplingDefaults(
                        readNullableFloat(r),
                        readNullableFloat(r),
                        readNullableInt(r),
                        readNullableFloat(r));
        return new ModelInfo(
                name,
                defaults,
                ChatTemplate.ThinkingPolicy.valueOf(r.string()),
                r.bool(),
                readFacts(r));
    }

    // ------------------------------------------------------------------ request

    static void writeRequest(Wire.Writer w, ChatEngine.Request q) {
        w.i32(q.messages().size());
        for (Message m : q.messages()) writeMessage(w, m);
        writeTools(w, q.tools());
        w.bool(q.thinking());
        w.i32(q.maxOutputTokens());
        writeNullableInt(w, q.maxReasoningTokens());
        w.string(q.reasoningCutoffMessage());
        writeDuration(w, q.timeout());
        writeSampling(w, q.sampling());
        w.string(q.grammar());
        writeForcedTool(w, q.forcedTool());
        writeStrings(w, q.stops());
        w.string(q.templateKwargs() == null ? null : JsonCodec.stringify(q.templateKwargs()));
        w.i32(q.output().size());
        for (Modality m : q.output()) w.string(m.name());
    }

    @SuppressWarnings("unchecked")
    static ChatEngine.Request readRequest(Wire.Reader r) {
        int n = count(r);
        List<Message> messages = new ArrayList<>(n);
        for (int i = 0; i < n; i++) messages.add(readMessage(r));
        List<Tool> tools = readTools(r);
        boolean thinking = r.bool();
        int maxOutputTokens = r.i32();
        Integer maxReasoningTokens = readNullableInt(r);
        String cutoff = r.string();
        Duration timeout = readDuration(r);
        Sampling sampling = readSampling(r);
        String grammar = r.string();
        ChatEngine.ForcedTool forced = readForcedTool(r);
        List<String> stops = readStrings(r);
        String kwargs = r.string();
        Map<String, Object> templateKwargs =
                kwargs == null ? null : (Map<String, Object>) JsonCodec.parse(kwargs);
        n = count(r);
        Set<Modality> output = EnumSet.noneOf(Modality.class);
        for (int i = 0; i < n; i++) output.add(Modality.valueOf(r.string()));
        return new ChatEngine.Request(
                messages,
                tools,
                thinking,
                maxOutputTokens,
                maxReasoningTokens,
                cutoff,
                timeout,
                sampling,
                grammar,
                forced,
                stops,
                templateKwargs,
                output);
    }

    private static void writeTools(Wire.Writer w, List<Tool> tools) {
        w.i32(tools.size());
        for (Tool t : tools) {
            w.string(t.name());
            w.string(JsonCodec.stringify(t.definition()));
        }
    }

    @SuppressWarnings("unchecked")
    private static List<Tool> readTools(Wire.Reader r) {
        int n = count(r);
        List<Tool> tools = new ArrayList<>(n);
        for (int i = 0; i < n; i++)
            tools.add(new Tool(r.string(), (Map<String, Object>) JsonCodec.parse(r.string())));
        return tools;
    }

    // ------------------------------------------------------------------ conversation

    static void writeConversation(Wire.Writer w, Conversation c) {
        w.i32(c.messages().size());
        for (Message m : c.messages()) writeMessage(w, m);
        writeTools(w, c.tools());
        w.bool(c.thinking());
    }

    static Conversation readConversation(Wire.Reader r) {
        int n = count(r);
        List<Message> messages = new ArrayList<>(n);
        for (int i = 0; i < n; i++) messages.add(readMessage(r));
        return new Conversation(messages, readTools(r), r.bool());
    }

    private static void writeSampling(Wire.Writer w, Sampling s) {
        w.f64(s.temperature()).f64(s.topP()).i32(s.topK()).f64(s.minP());
        writeNullableLong(w, s.seed());
    }

    private static Sampling readSampling(Wire.Reader r) {
        return new Sampling(
                (float) r.f64(), (float) r.f64(), r.i32(), (float) r.f64(), readNullableLong(r));
    }

    private static void writeForcedTool(Wire.Writer w, ChatEngine.ForcedTool f) {
        switch (f) {
            case ChatEngine.ForcedTool.Simple s -> w.i32(s == ChatEngine.ForcedTool.ANY ? 1 : 0);
            case ChatEngine.ForcedTool.Named named -> w.i32(2).string(named.name());
        }
    }

    private static ChatEngine.ForcedTool readForcedTool(Wire.Reader r) {
        return switch (r.i32()) {
            case 0 -> ChatEngine.ForcedTool.NONE;
            case 1 -> ChatEngine.ForcedTool.ANY;
            case 2 -> new ChatEngine.ForcedTool.Named(r.string());
            default -> throw new IllegalArgumentException("unknown forced tool tag");
        };
    }

    // ------------------------------------------------------------------ messages

    static void writeMessage(Wire.Writer w, Message m) {
        w.string(m.role().name());
        w.i32(m.content().size());
        for (Content c : m.content()) writeContent(w, c);
        writeVerbatim(w, m.verbatim());
    }

    static Message readMessage(Wire.Reader r) {
        Role role = role(r.string());
        int n = count(r);
        List<Content> content = new ArrayList<>(n);
        for (int i = 0; i < n; i++) content.add(readContent(r));
        return new Message(role, content, readVerbatim(r));
    }

    private static void writeContent(Wire.Writer w, Content c) {
        switch (c) {
            case Content.Text t -> w.i32(0).string(t.text());
            case Content.Reasoning t -> w.i32(1).string(t.text());
            case Content.ToolCall call ->
                    w.i32(2)
                            .string(call.id())
                            .string(call.name())
                            .string(JsonCodec.stringify(call.arguments()));
            case Content.ToolResult result ->
                    w.i32(3).string(result.callId()).string(result.text());
            case Content.Media m -> {
                w.i32(4);
                writeMedia(w, m.media());
                w.string(m.key() == null ? null : m.key().value());
                w.string(m.caption().orElse(null));
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static Content readContent(Wire.Reader r) {
        return switch (r.i32()) {
            case 0 -> new Content.Text(r.string());
            case 1 -> new Content.Reasoning(r.string());
            case 2 ->
                    new Content.ToolCall(
                            r.string(),
                            r.string(),
                            (Map<String, Object>) JsonCodec.parse(r.string()));
            case 3 -> new Content.ToolResult(r.string(), r.string());
            case 4 -> {
                Media media = readMedia(r);
                String key = r.string();
                String caption = r.string();
                yield new Content.Media(
                        media,
                        key == null ? null : new ContentKey(key),
                        Optional.ofNullable(caption));
            }
            default -> throw new IllegalArgumentException("unknown content tag");
        };
    }

    private static void writeVerbatim(Wire.Writer w, Verbatim v) {
        if (v.equals(Verbatim.NONE)) {
            w.bool(false);
            return;
        }
        w.bool(true).string(v.model().value());
        writeInts(w, v.positions().toArray());
        writeInts(w, v.codes().toArray());
    }

    private static Verbatim readVerbatim(Wire.Reader r) {
        if (!r.bool()) return Verbatim.NONE;
        return new Verbatim(
                new ContentKey(r.string()),
                IntSequence.wrap(readInts(r)),
                IntSequence.wrap(readInts(r)));
    }

    // ------------------------------------------------------------------ media

    static void writeMedia(Wire.Writer w, Media media) {
        switch (media) {
            case Media.Image image -> {
                w.i32(0);
                writeImage(w, image);
            }
            case Media.Audio audio -> {
                w.i32(1).i32(audio.sampleRate()).i32(audio.channels());
                writeFloats(w, audio.pcm());
            }
            case Media.Video video -> {
                w.i32(2).i32(video.frames().size());
                for (Media.Video.Frame f : video.frames()) {
                    writeImage(w, f.image());
                    writeDuration(w, f.timestamp());
                }
            }
        }
    }

    static Media readMedia(Wire.Reader r) {
        return switch (r.i32()) {
            case 0 -> readImage(r);
            case 1 -> {
                int rate = r.i32();
                int channels = r.i32();
                yield new Media.Audio(readFloats(r), rate, channels);
            }
            case 2 -> {
                int n = count(r);
                List<Media.Video.Frame> frames = new ArrayList<>(n);
                for (int i = 0; i < n; i++)
                    frames.add(new Media.Video.Frame(readImage(r), readDuration(r)));
                yield new Media.Video(frames);
            }
            default -> throw new IllegalArgumentException("unknown media tag");
        };
    }

    private static void writeImage(Wire.Writer w, Media.Image image) {
        w.i32(image.height()).i32(image.width()).i32(image.channels());
        writeFloats(w, image.values());
    }

    private static Media.Image readImage(Wire.Reader r) {
        int height = r.i32();
        int width = r.i32();
        int channels = r.i32();
        return new Media.Image(readFloats(r), height, width, channels);
    }

    // ------------------------------------------------------------------ stream items

    static final int ITEM_DELTA = 0;
    static final int ITEM_MEDIA = 1;

    static byte[] delta(ChatEngine.Delta d) {
        Wire.Writer w = Wire.writer().i32(ITEM_DELTA).string(d.channel().name()).string(d.text());
        writeInts(w, d.tokens().toArray());
        return w.toByteArray();
    }

    static byte[] media(Media m) {
        Wire.Writer w = Wire.writer().i32(ITEM_MEDIA);
        writeMedia(w, m);
        return w.toByteArray();
    }

    /** Hands one stream item to {@code sink}. */
    static void deliver(byte[] item, ChatEngine.ReplySink sink) {
        Wire.Reader r = Wire.reader(item);
        switch (r.i32()) {
            case ITEM_DELTA ->
                    sink.on(
                            new ChatEngine.Delta(
                                    channel(r.string()),
                                    r.string(),
                                    IntSequence.wrap(readInts(r))));
            case ITEM_MEDIA -> sink.onMedia(readMedia(r));
            default -> throw new IllegalArgumentException("unknown stream item");
        }
    }

    // ------------------------------------------------------------------ completion

    static void writeCompletion(Wire.Writer w, ChatEngine.Completion c) {
        w.bool(c.reply() != null);
        if (c.reply() != null) writeMessage(w, c.reply());
        w.bool(c.result() != null);
        if (c.result() != null) {
            Generator.GenerationResult g = c.result();
            writeInts(w, g.tokens());
            writeOptionalInt(w, g.stopToken());
            w.string(g.finishReason().name());
            writeDuration(w, g.promptTime());
            writeDuration(w, g.decodeTime());
        }
        w.bool(c.stopped()).i32(c.promptTokens()).i32(c.restoredTokens()).i32(c.reasoningTokens());
        w.string(c.tier() == null ? null : c.tier().name());
        SpeculativeDecoding.SpeculationResult s = c.speculation();
        w.bool(s != null);
        if (s != null) {
            writeInts(w, s.emitted().toArray());
            writeInts(w, s.committed().toArray());
            writeOptionalInt(w, s.stopToken());
            w.string(s.finishReason().name());
            writeDuration(w, s.decodeTime());
            w.i32(s.drafted()).i32(s.accepted()).i32(s.forwards());
        }
    }

    static ChatEngine.Completion readCompletion(Wire.Reader r) {
        Message reply = r.bool() ? readMessage(r) : null;
        Generator.GenerationResult result = null;
        if (r.bool()) {
            result =
                    new Generator.GenerationResult(
                            readInts(r),
                            readOptionalInt(r),
                            Generator.FinishReason.valueOf(r.string()),
                            readDuration(r),
                            readDuration(r));
        }
        boolean stopped = r.bool();
        int promptTokens = r.i32();
        int restoredTokens = r.i32();
        int reasoningTokens = r.i32();
        String tier = r.string();
        SpeculativeDecoding.SpeculationResult speculation = null;
        if (r.bool()) {
            speculation =
                    new SpeculativeDecoding.SpeculationResult(
                            IntSequence.wrap(readInts(r)),
                            IntSequence.wrap(readInts(r)),
                            readOptionalInt(r),
                            Generator.FinishReason.valueOf(r.string()),
                            readDuration(r),
                            r.i32(),
                            r.i32(),
                            r.i32());
        }
        return new ChatEngine.Completion(
                reply,
                result,
                stopped,
                promptTokens,
                restoredTokens,
                reasoningTokens,
                tier == null ? null : PromptCache.Tier.valueOf(tier),
                speculation);
    }

    // ------------------------------------------------------------------ shared constants

    private static Role role(String name) {
        for (Role known :
                List.of(Role.SYSTEM, Role.DEVELOPER, Role.USER, Role.ASSISTANT, Role.TOOL)) {
            if (known.name().equals(name)) return known;
        }
        return new Role(name);
    }

    private static Channel channel(String name) {
        for (Channel known :
                List.of(
                        Channel.CONTENT,
                        Channel.REASONING,
                        Channel.TOOL_CALL,
                        Channel.COMMENTARY)) {
            if (known.name().equals(name)) return known;
        }
        return new Channel(name);
    }

    // ------------------------------------------------------------------ primitives

    private static int count(Wire.Reader r) {
        int n = r.i32();
        if (n < 0) throw new IllegalArgumentException("negative count " + n);
        return n;
    }

    static void writeInts(Wire.Writer w, int[] values) {
        ByteBuffer b = ByteBuffer.allocate(Math.multiplyExact(values.length, Integer.BYTES));
        b.asIntBuffer().put(values);
        w.bytes(b.array());
    }

    static int[] readInts(Wire.Reader r) {
        byte[] bytes = r.bytes();
        int[] values = new int[bytes.length / Integer.BYTES];
        ByteBuffer.wrap(bytes).asIntBuffer().get(values);
        return values;
    }

    static void writeFloats(Wire.Writer w, float[] values) {
        ByteBuffer b = ByteBuffer.allocate(Math.multiplyExact(values.length, Float.BYTES));
        b.asFloatBuffer().put(values);
        w.bytes(b.array());
    }

    static float[] readFloats(Wire.Reader r) {
        byte[] bytes = r.bytes();
        float[] values = new float[bytes.length / Float.BYTES];
        ByteBuffer.wrap(bytes).asFloatBuffer().get(values);
        return values;
    }

    private static void writeDuration(Wire.Writer w, Duration d) {
        w.i64(d.getSeconds()).i32(d.getNano());
    }

    private static Duration readDuration(Wire.Reader r) {
        return Duration.ofSeconds(r.i64(), r.i32());
    }

    private static void writeOptionalInt(Wire.Writer w, OptionalInt v) {
        w.bool(v.isPresent()).i32(v.orElse(0));
    }

    private static OptionalInt readOptionalInt(Wire.Reader r) {
        boolean present = r.bool();
        int value = r.i32();
        return present ? OptionalInt.of(value) : OptionalInt.empty();
    }

    private static void writeNullableInt(Wire.Writer w, Integer v) {
        w.bool(v != null).i32(v == null ? 0 : v);
    }

    private static Integer readNullableInt(Wire.Reader r) {
        boolean present = r.bool();
        int value = r.i32();
        return present ? value : null;
    }

    private static void writeNullableLong(Wire.Writer w, Long v) {
        w.bool(v != null).i64(v == null ? 0 : v);
    }

    private static Long readNullableLong(Wire.Reader r) {
        boolean present = r.bool();
        long value = r.i64();
        return present ? value : null;
    }

    private static void writeNullableFloat(Wire.Writer w, Float v) {
        w.bool(v != null).f64(v == null ? 0 : v);
    }

    private static Float readNullableFloat(Wire.Reader r) {
        boolean present = r.bool();
        double value = r.f64();
        return present ? (float) value : null;
    }

    private static void writeStrings(Wire.Writer w, List<String> values) {
        w.i32(values.size());
        for (String s : values) w.string(s);
    }

    private static List<String> readStrings(Wire.Reader r) {
        int n = count(r);
        List<String> values = new ArrayList<>(n);
        for (int i = 0; i < n; i++) values.add(r.string());
        return values;
    }

    private static void writeStringMap(Wire.Writer w, Map<String, String> map) {
        w.i32(map.size());
        map.forEach((k, v) -> w.string(k).string(v));
    }

    private static Map<String, String> readStringMap(Wire.Reader r) {
        int n = count(r);
        Map<String, String> map = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) map.put(r.string(), r.string());
        return map;
    }
}

package com.qxotic.jinfer.langchain4j;

import com.qxotic.format.json.Json;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.JsonCodec;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.codecs.AudioCodec;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.codecs.VideoSampler;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.media.Media;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.data.audio.Audio;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.AudioContent;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.ImageContent;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.TextContent;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.data.message.VideoContent;
import dev.langchain4j.exception.TimeoutException;
import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.chat.request.json.JsonAnyOfSchema;
import dev.langchain4j.model.chat.request.json.JsonArraySchema;
import dev.langchain4j.model.chat.request.json.JsonBooleanSchema;
import dev.langchain4j.model.chat.request.json.JsonEnumSchema;
import dev.langchain4j.model.chat.request.json.JsonIntegerSchema;
import dev.langchain4j.model.chat.request.json.JsonNullSchema;
import dev.langchain4j.model.chat.request.json.JsonNumberSchema;
import dev.langchain4j.model.chat.request.json.JsonObjectSchema;
import dev.langchain4j.model.chat.request.json.JsonRawSchema;
import dev.langchain4j.model.chat.request.json.JsonReferenceSchema;
import dev.langchain4j.model.chat.request.json.JsonSchemaElement;
import dev.langchain4j.model.chat.request.json.JsonStringSchema;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.output.FinishReason;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * The mapping seam between langchain4j's message/tool model and jinfer's. One output shape: typed
 * {@link Message}s - the engine renders its own fallback maps from the conversation, so the adapter
 * no longer speaks raw maps at all.
 */
final class Mappings {

    private static final Json.ParseOptions JSON =
            Json.ParseOptions.defaults().decimalsAsBigDecimal(false);

    private Mappings() {}

    // ---- langchain4j -> jinfer ----

    /**
     * The messages as the engine's: an echo of a reply this model produced replays its record,
     * recalled from {@code replies}; any other assistant message renders from its parts.
     */
    static List<Message> toMessages(
            List<ChatMessage> messages, VideoSampler videoSampler, Replies replies) {
        List<Message> out = new ArrayList<>(messages.size());
        for (ChatMessage m : messages) {
            switch (m) {
                case SystemMessage s -> out.add(new Message(Role.SYSTEM, s.text()));
                case UserMessage u -> out.add(new Message(Role.USER, userParts(u, videoSampler)));
                case AiMessage ai -> out.add(assistant(ai, replies.recall(ai)));
                case ToolExecutionResultMessage r -> {
                    // A tool result reaches the model as TEXT: the chat templates render it into
                    // the family's tool-result span, and no family has a syntax for an image (or
                    // several parts) coming back from a tool. text() THROWS on anything else, so
                    // ask first and decline in the API's own vocabulary - an unsupported feature,
                    // not an IllegalStateException from inside the accessor.
                    if (!r.hasSingleText()) {
                        throw new UnsupportedFeatureException(
                                "a tool result with non-text content is not supported: tool"
                                        + " results reach the model as text");
                    }
                    out.add(
                            new Message(
                                    Role.TOOL, List.of(new Content.ToolResult(r.id(), r.text()))));
                }
                default ->
                        throw new UnsupportedFeatureException(
                                "message type " + m.type() + " is not supported");
            }
        }
        return out;
    }

    /** User content, media included: text stays text, image/audio/video decode to media parts. */
    private static List<Content> userParts(UserMessage u, VideoSampler videoSampler) {
        return parts(u.contents(), videoSampler);
    }

    /** Contents as parts, in order: text stays text, image/audio/video decode to media parts. */
    static List<Content> parts(
            List<dev.langchain4j.data.message.Content> contents, VideoSampler videoSampler) {
        List<Content> parts = new ArrayList<>();
        for (dev.langchain4j.data.message.Content c : contents) parts.add(part(c, videoSampler));
        return parts;
    }

    static Content part(dev.langchain4j.data.message.Content c, VideoSampler videoSampler) {
        return c instanceof TextContent t ? new Content.Text(t.text()) : media(c, videoSampler);
    }

    /** One image, audio or video content, decoded; anything else is refused. */
    static Content.Media media(dev.langchain4j.data.message.Content c, VideoSampler videoSampler) {
        return switch (c) {
            case ImageContent i -> {
                var image = i.image();
                byte[] src = bytes(image.base64Data(), image.url());
                yield blob(
                        "image",
                        source(image.base64Data(), image.url(), image.mimeType(), src),
                        ContentKey.sha256(src),
                        () -> ImageCodec.decode(src));
            }
            case AudioContent a -> {
                // an Audio alone of the three carries bytes as well: a reply's own clip sent back
                var audio = a.audio();
                byte[] src =
                        audio.binaryData() != null
                                ? audio.binaryData()
                                : bytes(audio.base64Data(), audio.url());
                yield blob(
                        "audio",
                        audio.binaryData() != null
                                ? inline(audio.mimeType(), src)
                                : source(audio.base64Data(), audio.url(), audio.mimeType(), src),
                        ContentKey.sha256(src),
                        () -> AudioCodec.decode(src));
            }
            case VideoContent v -> {
                // no base64 door here, unlike image/audio: the frame sampler reads a FILE
                // (ffmpeg seam), so the refusal must not advise the base64 the user just sent
                // inline bytes deferred - the fix is byte[] overloads on VideoCodec
                // when a caller actually holds bytes, NOT per-adapter temp-file handling
                if (v.video().base64Data() != null)
                    throw new UnsupportedFeatureException(
                            "inline base64 video is not supported: write it to a file and"
                                    + " pass its file:// URI");
                Path src = localPath(v.video().url());
                yield blob("video", src.toString(), sha256(src), () -> videoSampler.sample(src));
            }
            default ->
                    throw new UnsupportedFeatureException(
                            c.getClass().getSimpleName() + " is not supported");
        };
    }

    private interface MediaDecode {
        Media decode() throws IOException;
    }

    /** Decoded media; a failure names the input and keeps the codec's reason, as the server's. */
    private static Content.Media blob(
            String kind, String source, ContentKey contentKey, MediaDecode decode) {
        try {
            return new Content.Media(decode.decode(), contentKey);
        } catch (IOException e) {
            throw new UncheckedIOException(
                    kind + " " + source + " could not be decoded: " + e.getMessage(), e);
        }
    }

    /** The input {@link #bytes} read: its file, or its type and size when it came inline. */
    private static String source(String base64, URI url, String mimeType, byte[] bytes) {
        return base64 != null && !base64.isBlank()
                ? inline(mimeType, bytes)
                : localPath(url).toString();
    }

    private static String inline(String mimeType, byte[] bytes) {
        return "inline " + (mimeType != null ? mimeType + ", " : "") + bytes.length + " bytes";
    }

    /**
     * Streaming digest of a local file - videos should not be pulled onto the heap to be hashed.
     */
    private static ContentKey sha256(Path file) {
        try (var in = Files.newInputStream(file)) {
            var md = MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[1 << 16];
            for (int n; (n = in.read(buf)) > 0; ) md.update(buf, 0, n);
            return new ContentKey("sha256:" + HexFormat.of().formatHex(md.digest()));
        } catch (IOException e) {
            throw new UncheckedIOException("failed to read " + file, e);
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }

    /** Inline base64 first; else a LOCAL file URI. The library never fetches over the network. */
    private static byte[] bytes(String base64, URI url) {
        if (base64 != null && !base64.isBlank()) {
            return Base64.getDecoder().decode(base64);
        }
        try {
            return Files.readAllBytes(localPath(url));
        } catch (IOException e) {
            throw new UncheckedIOException("failed to read " + url, e);
        }
    }

    private static Path localPath(URI url) {
        if (url == null)
            throw new UnsupportedFeatureException("media needs base64 data or a file:// URI");
        if (!"file".equalsIgnoreCase(url.getScheme()))
            throw new UnsupportedFeatureException(
                    "remote image/media URLs are not supported ("
                            + url.getScheme()
                            + "): the library never fetches over the network; pass bytes or a"
                            + " file:// URI");
        return Path.of(url);
    }

    private static Message assistant(AiMessage ai, Verbatim record) {
        List<Content> parts = new ArrayList<>();
        if (ai.thinking() != null && !ai.thinking().isEmpty()) {
            parts.add(new Content.Reasoning(ai.thinking()));
        }
        if (ai.text() != null && !ai.text().isEmpty()) {
            parts.add(new Content.Text(ai.text()));
        }
        if (ai.hasToolExecutionRequests()) {
            for (ToolExecutionRequest r : ai.toolExecutionRequests()) {
                parts.add(
                        new Content.ToolCall(
                                r.id() == null ? "" : r.id(), r.name(), args(r.arguments())));
            }
        }
        return new Message(Role.ASSISTANT, parts, record);
    }

    /** A call's arguments JSON as the map jinfer's tools speak; empty/blank = no arguments. */
    private static Map<String, Object> args(String argumentsJson) {
        if (argumentsJson == null || argumentsJson.isBlank()) return Map.of();
        return Json.parseMap(argumentsJson, JSON);
    }

    static List<Tool> toTools(List<ToolSpecification> specs) {
        List<Tool> out = new ArrayList<>(specs.size());
        for (ToolSpecification spec : specs) {
            var function = new LinkedHashMap<String, Object>();
            function.put("name", spec.name());
            if (spec.description() != null) function.put("description", spec.description());
            if (spec.parameters() != null)
                function.put("parameters", toSchemaMap(spec.parameters()));
            var definition = new LinkedHashMap<String, Object>();
            definition.put("type", "function");
            definition.put("function", function);
            out.add(new Tool(spec.name(), definition));
        }
        return out;
    }

    // ---- JSON Schema: langchain4j's typed tree -> the plain map jinfer's grammar and templates
    // consume. Deliberately written against the PUBLIC dev.langchain4j.model.chat.request.json
    // types: langchain4j ships an internal JsonSchemaElementUtils.toMap that does this, but an
    // internal class can change in a patch release, and this is the one conversion both the tool
    // declarations and the structured-output grammar rest on. MappingsTest pins it against that
    // internal implementation as an oracle, so a semantic drift upstream fails a test rather than
    // a user's prompt. ----

    /**
     * One line telling the model the shape a JSON response format enforces: {@code Reply with JSON
     * of this shape: {"name": string (full name), "tags": [string], "genre": "a"|"b"}}. The grammar
     * guarantees the shape; without this line the model never sees the fields and settles on the
     * shortest valid object (a lone {@code "name"}, or the words of the chat reply it was
     * composing). About ten tokens per field, appended to the last user message.
     */
    static String describeSchema(Map<String, Object> schema) {
        // per-field optional marks made models drop fields the text DID give (3/12 seeds on the
        // 8B); one trailing sentence keeps "fill what is there, omit what is not" without that
        return "Reply with JSON of this shape: "
                + sketch(schema, schema)
                + (hasOptionalProperty(schema) ? " Leave out a field the text does not give." : "");
    }

    @SuppressWarnings("unchecked")
    private static boolean hasOptionalProperty(Map<String, Object> node) {
        if (node.get("properties") instanceof Map<?, ?> props && !props.isEmpty()) {
            List<?> required = node.get("required") instanceof List<?> r ? r : List.of();
            for (Map.Entry<?, ?> e : props.entrySet()) {
                if (!required.contains(e.getKey())) return true;
                if (e.getValue() instanceof Map<?, ?> m
                        && hasOptionalProperty((Map<String, Object>) m)) return true;
            }
        }
        return node.get("items") instanceof Map<?, ?> items
                && hasOptionalProperty((Map<String, Object>) items);
    }

    private static String sketch(Map<String, Object> node, Map<String, Object> root) {
        return sketch(node, root, new HashSet<>());
    }

    @SuppressWarnings("unchecked")
    private static String sketch(
            Map<String, Object> node, Map<String, Object> root, Set<String> visiting) {
        if (node.get("$ref") instanceof String ref && ref.startsWith("#/$defs/")) {
            if (!visiting.add(ref)) return "object";
            try {
                Object def =
                        ((Map<String, Object>) root.getOrDefault("$defs", Map.of()))
                                .get(ref.substring(8));
                return def instanceof Map<?, ?> m
                        ? sketch((Map<String, Object>) m, root, visiting)
                        : "object";
            } finally {
                visiting.remove(ref);
            }
        }
        if (node.get("enum") instanceof List<?> values) {
            StringBuilder sb = new StringBuilder();
            for (Object v : values)
                sb.append(sb.isEmpty() ? "" : "|").append('"').append(v).append('"');
            return sb.toString();
        }
        for (String key : List.of("anyOf", "oneOf")) {
            if (node.get(key) instanceof List<?> branches) {
                StringBuilder sb = new StringBuilder();
                for (Object b : branches) {
                    if (b instanceof Map<?, ?> m)
                        sb.append(sb.isEmpty() ? "" : "|")
                                .append(sketch((Map<String, Object>) m, root, visiting));
                }
                return sb.toString();
            }
        }
        Object type = node.get("type");
        if (node.get("properties") instanceof Map<?, ?> props || "object".equals(type)) {
            Map<String, Object> props =
                    (Map<String, Object>) node.getOrDefault("properties", Map.of());
            StringBuilder sb = new StringBuilder("{");
            props.forEach(
                    (name, child) -> {
                        if (sb.length() > 1) sb.append(", ");
                        sb.append('"').append(name).append("\": ");
                        sb.append(
                                child instanceof Map<?, ?> m
                                        ? sketch((Map<String, Object>) m, root, visiting)
                                        : "any");
                        if (child instanceof Map<?, ?> m
                                && m.get("description") instanceof String d
                                && !d.isBlank()) {
                            sb.append(" (").append(d.strip()).append(')');
                        }
                    });
            return sb.append('}').toString();
        }
        if (node.get("items") instanceof Map<?, ?> items || "array".equals(type)) {
            Object items = node.get("items");
            return "["
                    + (items instanceof Map<?, ?> m
                            ? sketch((Map<String, Object>) m, root, visiting)
                            : "any")
                    + "]";
        }
        if (type instanceof List<?> types) {
            StringBuilder sb = new StringBuilder();
            for (Object t : types) sb.append(sb.isEmpty() ? "" : "|").append(t);
            return sb.toString();
        }
        return type instanceof String t ? t : "any";
    }

    /**
     * Small models (Llama 3.2 1B) send an array or object argument as a JSON STRING, {@code
     * "priorities": "[\"high\"]"}; the tool then receives a string where it declared a list. Where
     * the offered tool's schema declares an array or object and the value is a string that parses
     * to one, the parsed value takes its place. Anything else is left exactly as sent.
     */
    @SuppressWarnings("unchecked")
    static AiMessage unwrapStringifiedArguments(AiMessage ai, List<Tool> tools) {
        if (!ai.hasToolExecutionRequests() || tools.isEmpty()) return ai;
        List<ToolExecutionRequest> requests = new ArrayList<>(ai.toolExecutionRequests().size());
        boolean changed = false;
        for (ToolExecutionRequest request : ai.toolExecutionRequests()) {
            Map<String, Object> declared = declaredProperties(tools, request.name());
            Object parsed = declared.isEmpty() ? null : parseQuietly(request.arguments());
            if (!(parsed instanceof Map<?, ?> args)) {
                requests.add(request);
                continue;
            }
            Map<String, Object> arguments = new LinkedHashMap<>((Map<String, Object>) args);
            boolean touched = false;
            for (Map.Entry<String, Object> e : arguments.entrySet()) {
                if (!(e.getValue() instanceof String text)) continue;
                String kind = declaredKind(declared.get(e.getKey()));
                String trimmed = text.strip();
                boolean wanted =
                        ("array".equals(kind) && trimmed.startsWith("["))
                                || ("object".equals(kind) && trimmed.startsWith("{"));
                if (!wanted) continue;
                Object inner = parseQuietly(trimmed);
                if (("array".equals(kind) && inner instanceof List)
                        || ("object".equals(kind) && inner instanceof Map)) {
                    e.setValue(inner);
                    touched = true;
                }
            }
            if (touched) {
                changed = true;
                requests.add(
                        ToolExecutionRequest.builder()
                                .id(request.id())
                                .name(request.name())
                                .arguments(JsonCodec.stringify(arguments))
                                .build());
            } else {
                requests.add(request);
            }
        }
        if (!changed) return ai;
        return AiMessage.builder()
                .text(ai.text())
                .thinking(ai.thinking())
                .toolExecutionRequests(requests)
                .attributes(ai.attributes())
                .build();
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> declaredProperties(List<Tool> tools, String name) {
        for (Tool tool : tools) {
            if (!tool.name().equals(name)) continue;
            // the OpenAI shape this adapter builds: {type: function, function: {parameters}}
            Object function = tool.definition().get("function");
            Map<?, ?> holder = function instanceof Map<?, ?> f ? f : tool.definition();
            if (holder.get("parameters") instanceof Map<?, ?> parameters
                    && parameters.get("properties") instanceof Map<?, ?> properties) {
                return (Map<String, Object>) properties;
            }
        }
        return Map.of();
    }

    private static String declaredKind(Object schema) {
        return schema instanceof Map<?, ?> m && m.get("type") instanceof String type ? type : "";
    }

    private static Object parseQuietly(String json) {
        try {
            return JsonCodec.parse(json);
        } catch (RuntimeException malformed) {
            // the pythonic spelling small models fall into: {'travel': 120.5} - single quotes
            // and no double quote anywhere, so swapping them is lossless
            if (json.indexOf('"') < 0 && json.indexOf('\'') >= 0) {
                try {
                    return JsonCodec.parse(json.replace('\'', '"'));
                } catch (RuntimeException stillMalformed) {
                    return null;
                }
            }
            return null;
        }
    }

    /** One schema element as a plain JSON-Schema map (recursive; ordering is insertion order). */
    static Map<String, Object> toSchemaMap(JsonSchemaElement element) {
        Map<String, Object> map = new LinkedHashMap<>();
        switch (element) {
            case JsonObjectSchema o -> {
                map.put("type", "object");
                putIfPresent(map, "description", o.description());
                Map<String, Object> properties = new LinkedHashMap<>();
                if (o.properties() != null) {
                    o.properties()
                            .forEach((name, child) -> properties.put(name, toSchemaMap(child)));
                }
                map.put("properties", properties);
                // ALWAYS present, empty list included: an object with no required properties still
                // renders "required": [] in the declaration models were trained on. Note
                // additionalProperties is deliberately NOT emitted - langchain4j's own conversion
                // drops it here, and these bytes go into the prompt
                map.put("required", o.required() == null ? List.of() : List.copyOf(o.required()));
                if (o.definitions() != null && !o.definitions().isEmpty()) {
                    Map<String, Object> defs = new LinkedHashMap<>();
                    o.definitions().forEach((name, child) -> defs.put(name, toSchemaMap(child)));
                    map.put("$defs", defs);
                }
            }
            case JsonArraySchema a -> {
                map.put("type", "array");
                putIfPresent(map, "description", a.description());
                map.put("items", toSchemaMap(a.items()));
            }
            case JsonEnumSchema e -> {
                map.put("type", "string");
                putIfPresent(map, "description", e.description());
                map.put("enum", List.copyOf(e.enumValues()));
            }
            case JsonAnyOfSchema anyOf -> {
                putIfPresent(map, "description", anyOf.description());
                List<Object> alternatives = new ArrayList<>();
                for (JsonSchemaElement child : anyOf.anyOf()) alternatives.add(toSchemaMap(child));
                map.put("anyOf", alternatives);
            }
            // the reference holds the DEFINITION NAME; the pointer prefix is added here (same rule
            // as langchain4j's conversion, so a name already spelled as a pointer double-prefixes)
            case JsonReferenceSchema r -> putIfPresent(map, "$ref", "#/$defs/" + r.reference());
            case JsonRawSchema raw -> {
                // already JSON text: parse it rather than re-describe it
                Object parsed = Json.parse(raw.schema(), JSON);
                if (!(parsed instanceof Map)) {
                    throw new UnsupportedFeatureException(
                            "a raw JSON schema must be a JSON object, got: " + raw.schema());
                }
                @SuppressWarnings("unchecked")
                Map<String, Object> object = (Map<String, Object>) nulls(parsed);
                return object;
            }
            case JsonStringSchema s -> scalar(map, "string", s.description());
            case JsonIntegerSchema i -> scalar(map, "integer", i.description());
            case JsonNumberSchema n -> scalar(map, "number", n.description());
            case JsonBooleanSchema b -> scalar(map, "boolean", b.description());
            case JsonNullSchema ignored -> map.put("type", "null");
            default ->
                    throw new UnsupportedFeatureException(
                            "unsupported JSON schema element: " + element.getClass().getName());
        }
        return map;
    }

    /** Json.NULL -> Java null, in place (the parser's containers are mutable). */
    private static Object nulls(Object value) {
        if (value == Json.NULL) return null;
        if (value instanceof Map<?, ?> map) {
            @SuppressWarnings("unchecked")
            Map<Object, Object> mutable = (Map<Object, Object>) map;
            mutable.replaceAll((k, v) -> nulls(v));
            return map;
        }
        if (value instanceof List<?> list) {
            for (int i = 0; i < list.size(); i++) {
                @SuppressWarnings("unchecked")
                List<Object> mutable = (List<Object>) list;
                mutable.set(i, nulls(mutable.get(i)));
            }
            return list;
        }
        return value;
    }

    private static void scalar(Map<String, Object> map, String type, String description) {
        map.put("type", type);
        putIfPresent(map, "description", description);
    }

    private static void putIfPresent(Map<String, Object> map, String key, Object value) {
        if (value != null) map.put(key, value);
    }

    // ---- jinfer reply -> langchain4j ----

    static AiMessage toAiMessage(Message reply) {
        StringBuilder text = new StringBuilder();
        StringBuilder thinking = new StringBuilder();
        List<ToolExecutionRequest> calls = new ArrayList<>();
        collect(reply.content(), text, thinking, calls);
        AiMessage.Builder b = AiMessage.builder();
        if (!text.isEmpty()) b.text(text.toString());
        if (!thinking.isEmpty()) b.thinking(thinking.toString());
        if (!calls.isEmpty()) b.toolExecutionRequests(calls);
        Map<String, Object> attributes = new LinkedHashMap<>();
        // the speech under langchain4j's own key, so AiMessage.audios() is the clip: WAV, so the
        // bytes name their own sample rate and channels; the transcript is the text
        reply.speech()
                .ifPresent(
                        clip ->
                                attributes.put(
                                        AiMessage.GENERATED_AUDIO_KEY,
                                        List.of(
                                                Audio.builder()
                                                        .binaryData(AudioCodec.wav(clip))
                                                        .mimeType("audio/wav")
                                                        .build())));
        b.attributes(Collections.unmodifiableMap(attributes));
        return b.build();
    }

    /** The reply flattened: content lane, reasoning lane, tool calls with canonical JSON args. */
    private static void collect(
            List<Content> parts,
            StringBuilder text,
            StringBuilder thinking,
            List<ToolExecutionRequest> calls) {
        for (Content part : parts) {
            switch (part) {
                case Content.Text t -> text.append(t.text());
                case Content.Reasoning r -> thinking.append(r.text());
                case Content.ToolCall c ->
                        // pythonic syntaxes carry no call ids: mint stable positional ones (what
                        // Ollama's server does); ids never render back into the prompt (the
                        // template's call syntax has no id slot), so echoes stay byte-identical
                        calls.add(
                                ToolExecutionRequest.builder()
                                        .id(c.id().isEmpty() ? "call_" + calls.size() : c.id())
                                        .name(c.name())
                                        // the engine's value model: a null argument (a model
                                        // sending "flexible": null) is JSON null, not a crash
                                        .arguments(JsonCodec.stringify(c.arguments()))
                                        .build());
                default -> {} // a ToolResult never appears in a reply; speech is read whole
            }
        }
    }

    /**
     * The same reply with replaced text - a stop-sequence cut. Attributes ride along; a cut reply's
     * record is never remembered, so its echo renders from what the caller saw.
     */
    static AiMessage withText(AiMessage ai, String text) {
        AiMessage.Builder b = AiMessage.builder();
        if (!text.isEmpty()) b.text(text);
        if (ai.thinking() != null && !ai.thinking().isEmpty()) b.thinking(ai.thinking());
        if (ai.hasToolExecutionRequests()) b.toolExecutionRequests(ai.toolExecutionRequests());
        b.attributes(ai.attributes());
        return b.build();
    }

    /**
     * A reply its deadline cut is langchain4j's {@link TimeoutException}, as a remote provider's
     * timeout is: as a response it would carry only what the deadline allowed, and an AI Service
     * would return its missing text as null, a failure no caller could tell from an empty answer.
     */
    static void requireInTime(ChatEngine.Completion done, Duration timeout) {
        Generator.GenerationResult result = done.result();
        if (result.finishReason() == Generator.FinishReason.TIMEOUT)
            throw new TimeoutException(
                    "the reply ran past its timeout of "
                            + timeout.toMillis()
                            + " ms after "
                            + result.completionTokens()
                            + " tokens: raise the timeout, or ask for fewer tokens");
    }

    static ChatResponse response(
            String modelName, AiMessage ai, int promptTokens, ChatEngine.Completion done) {
        Generator.GenerationResult result = done.result();
        return ChatResponse.builder()
                .id(UUID.randomUUID().toString()) // generation identity for listeners
                .aiMessage(ai)
                .modelName(modelName)
                // cache read + phase timings ride the usage: cache behavior and generation
                // speed are diagnosable per response, not guessed from latency
                .tokenUsage(new JinferTokenUsage(promptTokens, done))
                .finishReason(
                        done.stopped() // a stop-sequence cut IS a stop, not an abort
                                ? FinishReason.STOP
                                : toFinishReason(
                                        result.finishReason(), ai.hasToolExecutionRequests()))
                .build();
    }

    static FinishReason toFinishReason(Generator.FinishReason jinferReason, boolean hasToolCalls) {
        if (hasToolCalls) return FinishReason.TOOL_EXECUTION;
        return switch (jinferReason) {
            case STOP -> FinishReason.STOP;
            case LENGTH -> FinishReason.LENGTH;
            default -> FinishReason.OTHER;
        };
    }
}

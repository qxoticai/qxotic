// Request validation for the OpenAI endpoints: shape, roles, tools, and sampling parameters.
// Runs on the HTTP handler thread (before queueing) so malformed requests fail fast with a 400.
package com.qxotic.jinfer.server;

import java.util.List;
import java.util.Map;
import java.util.Set;

final class Validation {
    private Validation() {}

    /**
     * A message whose content array carries any TYPED non-text part is substance too (an image-only
     * message has legitimately empty text) - and letting unknown types through here means the
     * request fails later with the precise "unsupported content part type" error instead of a
     * misleading "messages must not be empty".
     */
    private static boolean hasMediaItem(Object content) {
        return content instanceof List<?> parts
                && parts.stream()
                        .anyMatch(
                                p ->
                                        p instanceof Map<?, ?> pm
                                                && pm.get("type") != null
                                                && !List.of("text", "input_text", "output_text")
                                                        .contains(pm.get("type")));
    }

    static void validateChatRequest(Map<String, Object> request) {
        validateChatRequest(request, Values.asArray(request.get("messages"), "messages"));
    }

    /**
     * As above over turns the caller already folded - /v1/responses builds its message list from
     * {@code input} and must be held to the same rules, without a synthetic copy of the request
     * carrying a {@code messages} key it never had.
     */
    static void validateChatRequest(Map<String, Object> request, List<Object> messages) {
        require(!messages.isEmpty(), "messages must not be empty");
        boolean substance = false;
        for (Object message : messages) {
            Map<String, Object> m = Values.asObject(message, "message");
            String role = Values.stringValue(m.get("role"), "");
            require(
                    List.of("system", "user", "assistant", "tool").contains(role),
                    "Invalid role: %s (must be system, user, assistant, or tool)",
                    role);
            Object content = m.get("content");
            require(
                    content == null || content instanceof String || content instanceof List<?>,
                    "message content must be a string, an array, or null");
            if (content instanceof List<?> parts) {
                for (Object part : parts) validateContentPart(part);
            }
            if (m.get("tool_calls") != null) {
                OpenAiChat.toolCalls(m.get("tool_calls"));
            }
            substance |=
                    !Values.messageContent(content).isBlank()
                            || (m.get("tool_calls") instanceof List<?> calls && !calls.isEmpty())
                            || hasMediaItem(content);
        }
        require(substance, "messages must contain at least one non-empty message");
        Object fmt = request.get("response_format");
        if (fmt instanceof Map<?, ?> m) {
            String type = Values.stringValue(m.get("type"), "");
            require(
                    "json_object".equals(type) || "json_schema".equals(type) || "text".equals(type),
                    "Unsupported response_format type: %s (only json_object, json_schema and text"
                            + " are supported)",
                    type);
            if ("json_schema".equals(type)) {
                // OpenAI's shape: {type, json_schema: {name, schema, strict?}}. The schema is the
                // whole point of the request, so a missing or non-object one is refused here
                // rather than silently degrading to unconstrained text.
                Map<String, Object> wrapper =
                        Values.asObject(m.get("json_schema"), "response_format.json_schema");
                Values.asObject(wrapper.get("schema"), "response_format.json_schema.schema");
            }
            if ("json_object".equals(type)) {
                boolean hasJsonHint = false;
                for (Object message : messages) {
                    Map<String, Object> msg = Values.asObject(message, "message");
                    String role = Values.stringValue(msg.get("role"), "");
                    String content = Values.messageContent(msg.get("content"));
                    if (("system".equals(role) || "user".equals(role))
                            && content.toLowerCase().contains("json")) hasJsonHint = true;
                }
                require(
                        hasJsonHint,
                        "response_format json_object requires the word 'json' in a system or user"
                                + " message");
            }
        }
        Object tools = request.get("tools");
        if (tools != null) {
            List<Object> toolList = Values.asArray(tools, "tools");
            for (Object value : toolList) validateTool(value);
        }
        Object toolChoice = request.get("tool_choice");
        if (toolChoice instanceof String s) {
            require(
                    List.of("auto", "none", "required").contains(s),
                    "tool_choice must be auto, none, required, or a function choice object");
            require(
                    !"required".equals(s) || tools instanceof List<?> offered && !offered.isEmpty(),
                    "tool_choice required needs at least one tool");
        } else if (toolChoice instanceof Map<?, ?> map) {
            require(
                    "function".equals(map.get("type")),
                    "Only function tool_choice objects are supported");
            Object function = map.get("function");
            require(
                    function instanceof Map<?, ?> fn && fn.get("name") instanceof String,
                    "tool_choice.function.name is required");
            String name = (String) ((Map<?, ?>) function).get("name");
            require(toolNamed(tools, name), "tool_choice names an unoffered tool: %s", name);
        } else if (toolChoice != null) {
            throw new IllegalArgumentException("tool_choice must be a string or object");
        }
    }

    /**
     * Chat fields whose advertised behavior the server cannot honor. Audio output is OpenAI's
     * shape: {@code modalities: ["text", "audio"]} with an {@code audio} object, whose {@code
     * format} is {@code wav} or {@code pcm16} (the only one a stream carries); whether the model
     * can speak is the engine's to say. {@code store}, {@code metadata}, {@code service_tier},
     * {@code user} and {@code prompt_cache_key} pass: on OpenAI they steer logging and billing,
     * never the reply.
     */
    static void validateChatOptions(Map<String, Object> request) {
        audioFormat(request);
        require(!present(request, "prediction"), "prediction is not supported");
        require(
                !present(request, "functions") && !present(request, "function_call"),
                "functions and function_call are the deprecated spelling: send tools and"
                        + " tool_choice");
    }

    /** Completions fields whose semantics the server does not implement. */
    static void validateCompletionOptions(Map<String, Object> request) {
        require(!Boolean.TRUE.equals(request.get("echo")), "echo is not supported");
        require(Values.stringValue(request.get("suffix"), "").isEmpty(), "suffix is not supported");
        requireParam(
                Values.intValue(request.get("best_of"), "best_of", 1) == 1,
                "best_of",
                "Only best_of=1 is supported");
    }

    /**
     * The audio output a validated chat request asks for: {@code "wav"}, {@code "pcm16"}, or null
     * for a text reply - the one reading every later stage takes. Refuses what {@link
     * #validateChatOptions} refuses.
     */
    static String audioFormat(Map<String, Object> request) {
        boolean speaks = false;
        if (present(request, "modalities")) {
            List<Object> modalities = Values.asArray(request.get("modalities"), "modalities");
            speaks = modalities.equals(List.of("text", "audio"));
            require(
                    speaks || modalities.equals(List.of("text")),
                    "modalities must be [\"text\"] or [\"text\", \"audio\"]");
        }
        require(
                speaks == present(request, "audio"),
                "audio output needs both modalities [\"text\", \"audio\"] and an audio object");
        if (speaks) {
            Map<String, Object> audio = Values.asObject(request.get("audio"), "audio");
            String format = Values.stringValue(audio.get("format"), null);
            require(
                    "wav".equals(format) || "pcm16".equals(format),
                    "audio.format must be wav or pcm16");
            require(
                    !Values.booleanValue(request.get("stream"), "stream", false)
                            || "pcm16".equals(format),
                    "streamed audio must be pcm16");
            return format;
        }
        return null;
    }

    /** Responses fields that would otherwise be silently accepted without their semantics. */
    static void validateResponseOptions(Map<String, Object> request) {
        require(!present(request, "previous_response_id"), "previous_response_id is not supported");
        require(!present(request, "reasoning"), "reasoning configuration is not supported");
        require(
                !Boolean.TRUE.equals(request.get("background")),
                "background responses are not supported");
        require(!Boolean.TRUE.equals(request.get("store")), "stored responses are not supported");
        require(
                audioFormat(request) == null,
                "audio output is not supported here: ask /v1/chat/completions");
        require(
                !present(request, "truncation") || "disabled".equals(request.get("truncation")),
                "Only truncation=disabled is supported");
        if (present(request, "include")) {
            require(
                    Values.asArray(request.get("include"), "include").isEmpty(),
                    "include is not supported");
        }
    }

    private static boolean toolNamed(Object tools, String name) {
        if (!(tools instanceof List<?> offered)) return false;
        for (Object value : offered) {
            if (value instanceof Map<?, ?> tool
                    && tool.get("function") instanceof Map<?, ?> function
                    && name.equals(function.get("name"))) return true;
        }
        return false;
    }

    static void validateTool(Object value) {
        Map<String, Object> tool = Values.asObject(value, "tool");
        require(
                "function".equals(Values.stringValue(tool.get("type"), "function")),
                "Only function tools are supported");
        Map<String, Object> function = Values.asObject(tool.get("function"), "tool.function");
        require(
                function.get("name") instanceof String name && !name.isBlank(),
                "tool.function.name is required");
        if (function.get("parameters") != null) {
            Values.asObject(function.get("parameters"), "tool.function.parameters");
        }
    }

    /**
     * A model name this server does not serve: OpenAI's SDKs expect 404 {@code not_found_error}.
     */
    static final class UnknownModel extends IllegalArgumentException {
        UnknownModel(String message) {
            super(message);
        }
    }

    /**
     * Rejects a malformed REQUEST. The message travels to the client in a 400 envelope, so it says
     * what is wrong with the request and never what the server is called or how it is configured.
     * The CLI has its own copy for argv, whose failure mode is different: usage text and exit 1.
     */
    static void require(boolean condition, String messageFormat, Object... args) {
        if (!condition) {
            throw new IllegalArgumentException(messageFormat.formatted(args));
        }
    }

    /** As {@link #require}, naming the field at fault. */
    static void requireParam(boolean condition, String param, String message) {
        if (!condition) throw new Values.InvalidParam(param, message);
    }

    /**
     * A field the request actually carries: an explicit null means "unset", as in OpenAI's SDKs.
     */
    private static boolean present(Map<String, Object> request, String field) {
        return request.get(field) != null;
    }

    /**
     * The request's {@code model}: optional, because a server has exactly one model, so an absent
     * or blank one can only mean it. Naming the WRONG model is still refused.
     */
    static void validateModel(Map<String, Object> request, String servedModel) {
        if (request.get("model") == null) return;
        requireParam(request.get("model") instanceof String, "model", "model must be a string");
        String name = (String) request.get("model");
        if (!name.isBlank() && !name.equalsIgnoreCase(servedModel)) {
            throw new UnknownModel(
                    "Unknown model: %s (this server serves %s)".formatted(name, servedModel));
        }
    }

    /**
     * Sampling-parameter validation shared by all endpoints; called on the HTTP handler thread
     * (before queueing, and before any SSE headers) so invalid requests fail fast with a 400.
     */
    static void validateGenerationParams(
            Map<String, Object> request, String servedModel, ServerConfig config) {
        validateModel(request, servedModel);
        if (present(request, "stream")) {
            require(request.get("stream") instanceof Boolean, "stream must be a boolean");
        }
        if (present(request, "stream_options")) {
            Map<String, Object> options =
                    Values.asObject(request.get("stream_options"), "stream_options");
            if (options.get("include_usage") != null) {
                require(
                        options.get("include_usage") instanceof Boolean,
                        "stream_options.include_usage must be a boolean");
            }
        }
        if (present(request, "grammar")) {
            require(request.get("grammar") instanceof String, "grammar must be a string");
        }
        if (present(request, "response_format")) {
            Values.asObject(request.get("response_format"), "response_format");
        }
        boolean grammar = request.get("grammar") instanceof String source && !source.isBlank();
        boolean json =
                request.get("response_format") instanceof Map<?, ?> format
                        && ("json_object".equals(format.get("type"))
                                || "json_schema".equals(format.get("type")));
        require(
                !(grammar && json),
                "grammar and response_format both constrain the reply: send one of them");
        boolean usesGrammar = grammar || json;
        require(
                !usesGrammar || config.limits().grammar(),
                "grammar constraints are disabled on this server");
        require(
                !(usesGrammar && ToolUse.forced(request) != null),
                "grammar/response_format cannot be combined with a forced tool_choice");
        if (present(request, "reasoning_effort")) {
            String effort = Values.stringValue(request.get("reasoning_effort"), "");
            require(
                    Set.of("none", "minimal", "low", "medium", "high").contains(effort),
                    "reasoning_effort must be one of none, minimal, low, medium, high");
        }
        if (present(request, "chat_template_kwargs")) {
            Map<String, Object> kwargs =
                    Values.asObject(request.get("chat_template_kwargs"), "chat_template_kwargs");
            if (kwargs.get("enable_thinking") != null) {
                require(
                        kwargs.get("enable_thinking") instanceof Boolean,
                        "chat_template_kwargs.enable_thinking must be a boolean");
            }
        }
        validateStops(request.get("stop"));
        requireParam(Values.intValue(request.get("n"), "n", 1) == 1, "n", "Only n=1 is supported");
        // Every range below is checked ONLY when the request carries the field. These are rules
        // about what a CLIENT may ask for (OpenAI's caps); the server's own defaults are the
        // operator's business and are validated where they are built - Sampling's constructor and
        // Options. Checking the RESOLVED value instead meant a server started with `--temp 9`
        // answered "Invalid argument: temperature must be within [0, 2]" to every request that did
        // not override it: the client blamed for the operator's flag, and the same shape of bug
        // that made a stock `--server` refuse every request omitting max_tokens.
        if (present(request, "temperature")) {
            float temperature = Values.floatValue(request.get("temperature"), "temperature", 1f);
            requireParam(
                    Float.isFinite(temperature) && 0 <= temperature && temperature <= 2,
                    "temperature",
                    "Invalid argument: temperature must be within [0, 2]");
        }
        if (present(request, "top_p")) {
            float topp = Values.floatValue(request.get("top_p"), "top_p", 1f);
            requireParam(
                    Float.isFinite(topp) && 0 < topp && topp <= 1,
                    "top_p",
                    "Invalid argument: top_p must be within (0, 1]"); // Sampling's own range
        }
        if (present(request, "top_k")) {
            requireParam(
                    Values.intValue(request.get("top_k"), "top_k", 0) >= 0,
                    "top_k",
                    "Invalid argument: top_k must be non-negative (0 disables it)");
        }
        if (present(request, "min_p")) {
            float minp = Values.floatValue(request.get("min_p"), "min_p", 0f);
            requireParam(
                    Float.isFinite(minp) && 0 <= minp && minp <= 1,
                    "min_p",
                    "Invalid argument: min_p must be within [0, 1]");
        }
        if (Requests.budget(request) != null) {
            int budget =
                    Values.intValue(Requests.budget(request), Requests.budgetField(request), -1);
            requireParam(
                    budget == -1 || budget >= 1,
                    Requests.budgetField(request),
                    "Invalid argument: "
                            + Requests.budgetField(request)
                            + " must be -1 (context-bounded) or at least 1");
        }
        requireParam(
                -1
                        <= Values.intValue(
                                request.get("max_reasoning_tokens"), "max_reasoning_tokens", -1),
                "max_reasoning_tokens",
                "Invalid argument: max_reasoning_tokens must be -1 (uncapped) or non-negative");
        Values.longValue(request.get("seed"), "seed", 0); // type check only
        // judged by VALUE: SDKs send their defaults (frequency_penalty 0, logprobs false), which
        // ask for nothing; only a value that asks for something the server cannot do is refused
        require(
                !present(request, "logprobs") || Boolean.FALSE.equals(request.get("logprobs")),
                "logprobs is not supported");
        require(
                Values.intValue(request.get("top_logprobs"), "top_logprobs", 0) == 0,
                "top_logprobs is not supported");
        require(
                !present(request, "logit_bias")
                        || Values.asObject(request.get("logit_bias"), "logit_bias").isEmpty(),
                "logit_bias is not supported");
        for (String penalty : List.of("frequency_penalty", "presence_penalty")) {
            requireParam(
                    Values.floatValue(request.get(penalty), penalty, 0f) == 0,
                    penalty,
                    penalty + " is not supported: only 0, no penalty");
        }
    }

    private static void validateStops(Object value) {
        if (value == null) return;
        if (value instanceof String s) {
            require(!s.isEmpty(), "stop strings must not be empty");
            return;
        }
        List<Object> stops = Values.asArray(value, "stop");
        require(stops.size() <= 4, "stop supports at most 4 strings");
        for (Object stop : stops) {
            require(stop instanceof String, "stop array must contain only strings");
            // "" matches at index 0 of any text: every reply would come back empty with
            // finish_reason "stop", and nothing downstream could tell the caller why
            require(!((String) stop).isEmpty(), "stop strings must not be empty");
        }
    }

    private static void validateContentPart(Object part) {
        Map<String, Object> value = Values.asObject(part, "content part");
        require(value.get("type") instanceof String, "content part type is required");
        String type = (String) value.get("type");
        require(
                List.of(
                                "text",
                                "input_text",
                                "image_url",
                                "input_image",
                                "input_audio",
                                "video_url")
                        .contains(type),
                "unsupported content part type: %s",
                type);
        if ("text".equals(type) || "input_text".equals(type)) {
            Object text = value.get("text") != null ? value.get("text") : value.get("input_text");
            require(text instanceof String, "content part text must be a string");
        }
    }
}

// OpenAI-compatible wire shapes: the JSON envelopes for chat/completions/responses (full and
// streaming chunks), usage, and llama.cpp-style timings. Pure builders from a Reply -
// no transport, no generation logic.
package com.qxotic.jinfer.server;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

final class OpenAiSchema {
    private OpenAiSchema() {}

    static Map<String, Object> usage(Reply result) {
        return JsonCodec.object(
                "prompt_tokens", result.promptTokens(),
                "completion_tokens", result.completionTokens(),
                "total_tokens", result.promptTokens() + result.completionTokens(),
                "prompt_tokens_details", JsonCodec.object("cached_tokens", result.cachedTokens()));
    }

    /**
     * llama.cpp-compatible timings extension ({@code server_slot_stats::to_json}): per-phase
     * durations and rates. As there, {@code prompt_n} counts the tokens this request evaluated and
     * {@code cache_n} the ones it reused, so the prompt rate is the prefill's own; {@code usage}
     * keeps OpenAI's meaning, where prompt_tokens includes the cached ones.
     */
    static Map<String, Object> timings(Reply result) {
        int evaluated = Math.max(0, result.promptTokens() - result.cachedTokens());
        Map<String, Object> timings = new LinkedHashMap<>();
        timings.put("cache_n", result.cachedTokens());
        timings.put("prompt_n", evaluated);
        timings.put("prompt_ms", Math.round(result.promptMillis() * 100.0) / 100.0);
        timings.put(
                "prompt_per_token_ms",
                evaluated > 0
                        ? Math.round(result.promptMillis() / evaluated * 100.0) / 100.0
                        : 0.0);
        timings.put(
                "prompt_per_second",
                result.promptMillis() > 0
                        ? Math.round(evaluated / result.promptMillis() * 100_000.0) / 100.0
                        : 0.0);
        timings.put("predicted_n", result.completionTokens());
        timings.put("predicted_ms", Math.round(result.predictedMillis() * 100.0) / 100.0);
        timings.put(
                "predicted_per_token_ms",
                result.completionTokens() > 0
                        ? Math.round(result.predictedMillis() / result.completionTokens() * 100.0)
                                / 100.0
                        : 0.0);
        timings.put(
                "predicted_per_second",
                result.predictedMillis() > 0
                        ? Math.round(
                                        result.completionTokens()
                                                / result.predictedMillis()
                                                * 100_000.0)
                                / 100.0
                        : 0.0);
        return timings;
    }

    // ---- chat completions ----

    static Map<String, Object> chatCompletionResponse(String id, String modelId, Reply result) {
        Map<String, Object> message = new LinkedHashMap<>();
        message.put("role", "assistant");
        // text the model wrote alongside its calls is content (it streamed as such); only a
        // call-only reply carries null
        String text = result.text() == null ? "" : result.text();
        message.put(
                "content",
                result.audio() == null && (result.toolCalls().isEmpty() || !text.isEmpty())
                        ? text
                        : null);
        if (result.audio() != null) message.put("audio", audio(result.audio()));
        if (result.reasoning() != null) message.put("reasoning_content", result.reasoning());
        if (!result.toolCalls().isEmpty())
            message.put("tool_calls", ToolCalls.toWire(result.toolCalls()));
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("message", message);
        choice.put("finish_reason", result.finishReason());
        return JsonCodec.object(
                "id",
                id,
                "object",
                "chat.completion",
                "created",
                System.currentTimeMillis() / 1000,
                "model",
                modelId,
                "choices",
                List.of(choice),
                "usage",
                usage(result),
                "timings",
                timings(result));
    }

    /**
     * OpenAI's {@code message.audio}: the spoken reply, its transcript, and when its id expires.
     */
    static Map<String, Object> audio(Reply.Audio audio) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("id", audio.id());
        out.put("expires_at", audio.expiresAt());
        if (audio.data() != null) out.put("data", audio.data());
        out.put("transcript", audio.transcript());
        return out;
    }

    static Map<String, Object> chatCompletionChunk(
            String id,
            String modelId,
            long created,
            Map<String, Object> delta,
            String finishReason) {
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("index", 0);
        choice.put("delta", delta);
        choice.put("finish_reason", finishReason);
        Map<String, Object> chunk = new LinkedHashMap<>();
        chunk.put("id", id);
        chunk.put("object", "chat.completion.chunk");
        chunk.put("created", created);
        chunk.put("model", modelId);
        chunk.put("choices", List.of(choice));
        return chunk;
    }

    // ---- text completions ----

    static Map<String, Object> completionResponse(String id, String modelId, Reply result) {
        return JsonCodec.object(
                "id",
                id,
                "object",
                "text_completion",
                "created",
                System.currentTimeMillis() / 1000,
                "model",
                modelId,
                "choices",
                List.of(
                        JsonCodec.object(
                                "text",
                                result.text(),
                                "index",
                                0,
                                "finish_reason",
                                result.finishReason())),
                "usage",
                usage(result),
                "timings",
                timings(result));
    }

    static Map<String, Object> completionChunk(
            String id, String modelId, long created, String text, String finishReason) {
        Map<String, Object> choice = new LinkedHashMap<>();
        choice.put("text", text);
        choice.put("index", 0);
        choice.put("finish_reason", finishReason);
        Map<String, Object> chunk = new LinkedHashMap<>();
        chunk.put("id", id);
        chunk.put("object", "text_completion");
        chunk.put("created", created);
        chunk.put("model", modelId);
        chunk.put("choices", List.of(choice));
        return chunk;
    }

    // ---- responses API ----

    /** A {@code response.output_text.delta} event payload (Responses API streaming). */
    static Map<String, Object> responseTextDelta(String itemId, String text) {
        Map<String, Object> delta = new LinkedHashMap<>();
        delta.put("type", "response.output_text.delta");
        delta.put("item_id", itemId);
        delta.put("output_index", 0);
        delta.put("content_index", 0);
        delta.put("delta", text);
        return delta;
    }

    /**
     * Why a Responses reply is incomplete; null when the model or a tool call ended it. The chat
     * finish reason already knows what "ended" means (a stop string and a tool call both come from
     * the generator as ABORT); the generator's reason tells a cut-short reply's budget from the
     * deadline and a cancel. {@code timeout} and {@code cancelled} are not among OpenAI's
     * documented reasons, but a truncated reply reported as completed would be worse than a reason
     * a client does not know.
     */
    private static String incompleteReason(Reply result) {
        if ("cancelled".equals(result.finishReason())) return "cancelled";
        if (!"length".equals(result.finishReason())) return null;
        return switch (result.result().finishReason()) {
            case TIMEOUT -> "timeout";
            case ABORT -> "cancelled";
            default -> "max_output_tokens";
        };
    }

    /**
     * What this turn actually produced, as Responses-API output items: one message, the function
     * calls, or a message followed by the calls when the reply had both. The streaming handler
     * emits these as {@code response.output_item.done} and the envelope below carries the same list
     * - one answer, so the item stream and the final response cannot disagree.
     */
    static List<Map<String, Object>> responseOutputItems(String id, Reply result) {
        String text = result.text() == null ? "" : result.text();
        String status = incompleteReason(result) == null ? "completed" : "incomplete";
        if (result.toolCalls().isEmpty()) {
            return List.of(responseMessageItem("msg_" + id, status, text));
        }
        List<Map<String, Object>> items = new ArrayList<>();
        if (!text.isEmpty()) items.add(responseMessageItem("msg_" + id, status, text));
        items.addAll(responseToolCallItems(ToolCalls.toWire(result.toolCalls())));
        return items;
    }

    static Map<String, Object> responseResponse(String id, String modelId, Reply result) {
        return responseResponse(id, modelId, result, responseOutputItems(id, result));
    }

    /**
     * As above over items the caller ALREADY built. The streaming handler must pass the very list
     * it emitted: a call the model did not name gets a random UUID id, so building the items twice
     * hands the same call two different {@code call_id}s - one in {@code
     * response.output_item.done}, another in {@code response.completed} - and a client correlating
     * them sees two calls where there was one.
     */
    static Map<String, Object> responseResponse(
            String id, String modelId, Reply result, List<Map<String, Object>> output) {
        return responseResponse(id, modelId, System.currentTimeMillis() / 1000, result, output);
    }

    static Map<String, Object> responseResponse(
            String id,
            String modelId,
            long created,
            Reply result,
            List<Map<String, Object>> output) {
        String reason = incompleteReason(result);
        Map<String, Object> response =
                responseEnvelope(
                        id,
                        modelId,
                        created,
                        reason == null ? "completed" : "incomplete",
                        output,
                        responseUsage(result));
        if (reason != null) response.put("incomplete_details", JsonCodec.object("reason", reason));
        response.put("timings", timings(result));
        return response;
    }

    static Map<String, Object> responseEnvelope(
            String id,
            String modelId,
            long created,
            String status,
            List<Map<String, Object>> output,
            Map<String, Object> usage) {
        Map<String, Object> response = new LinkedHashMap<>();
        response.put("id", id);
        response.put("object", "response");
        response.put("created_at", created);
        response.put("status", status);
        response.put("model", modelId);
        response.put("output", output);
        response.put("parallel_tool_calls", true); // not enforced: a reply may carry several
        response.put("tool_choice", "auto");
        response.put("usage", usage);
        return response;
    }

    static Map<String, Object> responseMessageItem(String id, String status, String text) {
        return JsonCodec.object(
                "id",
                id,
                "type",
                "message",
                "status",
                status,
                "role",
                "assistant",
                "content",
                "in_progress".equals(status) ? List.of() : List.of(outputText(text)));
    }

    static Map<String, Object> outputText(String text) {
        return JsonCodec.object("type", "output_text", "text", text, "annotations", List.of());
    }

    private static Map<String, Object> responseUsage(Reply result) {
        return JsonCodec.object(
                "input_tokens", result.promptTokens(),
                "output_tokens", result.completionTokens(),
                "total_tokens", result.promptTokens() + result.completionTokens());
    }

    private static List<Map<String, Object>> responseToolCallItems(
            List<Map<String, Object>> toolCalls) {
        List<Map<String, Object>> output = new ArrayList<>();
        for (Map<String, Object> toolCall : toolCalls) {
            Map<String, Object> function =
                    Values.asObject(toolCall.get("function"), "tool_call.function");
            output.add(
                    JsonCodec.object(
                            "id", Values.stringValue(toolCall.get("id"), ""),
                            "type", "function_call",
                            "status", "completed",
                            "call_id", Values.stringValue(toolCall.get("id"), ""),
                            "name", Values.stringValue(function.get("name"), ""),
                            "arguments", Values.stringValue(function.get("arguments"), "{}")));
        }
        return output;
    }
}

package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ValidationTest {

    private static Map<String, Object> user(String text) {
        return Map.of("messages", List.of(Map.of("role", "user", "content", text)));
    }

    @Test
    void acceptsAWellFormedConversation() {
        Validation.validateChatRequest(user("hello"));
    }

    @Test
    void rejectsEmptyTextAndUnknownRoles() {
        assertThrows(
                IllegalArgumentException.class, () -> Validation.validateChatRequest(user(" ")));
        Map<String, Object> bad =
                Map.of("messages", List.of(Map.of("role", "wizard", "content", "hi")));
        assertTrue(
                assertThrows(
                                IllegalArgumentException.class,
                                () -> Validation.validateChatRequest(bad))
                        .getMessage()
                        .contains("wizard"));
    }

    /** The refusal names the field twice: in the message for people, in param for the SDKs. */
    @Test
    void aMistypedFieldIsNamedInMessageAndParam() {
        ServerConfig config = ServerConfig.local(0);
        for (var bad :
                List.of(
                        Map.entry("temperature", (Object) "hot"),
                        Map.entry("top_k", 1.5),
                        Map.entry("max_completion_tokens", "lots"),
                        Map.entry("min_p", 7))) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.put(bad.getKey(), bad.getValue());
            var refusal =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> Validation.validateGenerationParams(request, "model", config));
            assertTrue(
                    refusal.getMessage().startsWith("Invalid argument: " + bad.getKey() + " "),
                    refusal.getMessage());
            assertEquals(bad.getKey(), Values.param(refusal));
            assertEquals(
                    bad.getKey(),
                    Http.errorPayload(400, refusal.getMessage(), Values.param(refusal))
                            .get("param"));
        }
        Map<String, Object> request = new HashMap<>(user("hi"));
        request.put("temperature", "hot");
        assertEquals(
                "Invalid argument: temperature must be a number; got 'hot'",
                assertThrows(
                                IllegalArgumentException.class,
                                () -> Validation.validateGenerationParams(request, "m", config))
                        .getMessage());
    }

    @Test
    void topPRangeIsTheEnginesRange() {
        // the validator used to admit 0, which Sampling refuses after the request was accepted
        ServerConfig config = ServerConfig.local(0);
        for (Object bad : List.of(0, 0.0, -0.1, 1.5)) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.put("top_p", bad);
            assertTrue(
                    assertThrows(
                                    IllegalArgumentException.class,
                                    () ->
                                            Validation.validateGenerationParams(
                                                    request, "model", config))
                            .getMessage()
                            .contains("top_p must be within (0, 1]"),
                    "top_p=" + bad);
        }
        for (Object fine : List.of(1e-6, 0.5, 1, 1.0)) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.put("top_p", fine);
            Validation.validateGenerationParams(request, "model", config);
        }
    }

    @Test
    void rejectsEmptyStopStrings() {
        // "" would stop every reply at its first fragment, an empty answer with finish "stop"
        ServerConfig config = ServerConfig.local(0);
        for (Object stop : List.of("", List.of(""), List.of("###", ""))) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.put("stop", stop);
            assertTrue(
                    assertThrows(
                                    IllegalArgumentException.class,
                                    () ->
                                            Validation.validateGenerationParams(
                                                    request, "model", config))
                            .getMessage()
                            .contains("stop strings must not be empty"),
                    "stop=" + stop);
        }
        Map<String, Object> fine = new HashMap<>(user("hi"));
        fine.put("stop", List.of("###"));
        Validation.validateGenerationParams(fine, "model", config);
    }

    @Test
    void validatesOnlyValuesTheClientProvided() {
        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> request = new HashMap<>(user("hi"));
        Validation.validateGenerationParams(request, "model", config);
        request.put("max_tokens", -1);
        Validation.validateGenerationParams(request, "model", config);
        request.put("max_tokens", -2);
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(request, "model", config));
        request.put("max_tokens", 0); // OpenAI refuses it too: nothing to generate
        assertTrue(
                assertThrows(
                                IllegalArgumentException.class,
                                () -> Validation.validateGenerationParams(request, "model", config))
                        .getMessage()
                        .contains("at least 1"));
    }

    @Test
    void anotherModelsNameIsNotFound() {
        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> request = new HashMap<>(user("hi"));
        request.put("model", "gpt-4o");
        Validation.UnknownModel e =
                assertThrows(
                        Validation.UnknownModel.class,
                        () -> Validation.validateGenerationParams(request, "model", config));
        assertTrue(e.getMessage().contains("gpt-4o") && e.getMessage().contains("model"));
    }

    @Test
    void modelIsOptionalButCannotNameAnotherModel() {
        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> request = new HashMap<>(user("hi"));
        Validation.validateGenerationParams(request, "maple", config);
        assertEquals("maple", Requests.modelId(request, "maple"));
        request.put("model", "other");
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(request, "maple", config));
    }

    @Test
    void nullLegacyBudgetDefersToNewSpelling() {
        Map<String, Object> request = new HashMap<>();
        request.put("max_tokens", null);
        request.put("max_completion_tokens", 12);
        assertEquals(12, Requests.budget(request));
    }

    @Test
    void rejectsTypeConfusionAtTheHttpBoundary() {
        ServerConfig config = ServerConfig.local(0);
        for (String field : List.of("n", "top_k", "max_tokens", "seed")) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.put(field, 1.5);
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateGenerationParams(request, "model", config),
                    field);
            request.put(field, true);
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateGenerationParams(request, "model", config),
                    field);
        }

        Map<String, Object> temperature = new HashMap<>(user("hi"));
        temperature.put("temperature", true);
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(temperature, "model", config));

        Map<String, Object> stream = new HashMap<>(user("hi"));
        stream.put("stream", "true");
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(stream, "model", config));

        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Validation.validateChatRequest(
                                Map.of(
                                        "messages",
                                        List.of(Map.of("role", "user", "content", 123)))));
    }

    @Test
    void treatsExplicitNullOptionsAsUnset() {
        Map<String, Object> request = new HashMap<>(user("hi"));
        for (String field :
                List.of(
                        "grammar",
                        "response_format",
                        "logprobs",
                        "top_logprobs",
                        "logit_bias",
                        "frequency_penalty",
                        "presence_penalty")) {
            request.put(field, null);
        }
        ServerConfig local = ServerConfig.local(0);
        ServerConfig.Limits defaults = local.limits();
        ServerConfig config =
                new ServerConfig(
                        local.bind(),
                        local.defaults(),
                        new ServerConfig.Limits(
                                defaults.threads(),
                                defaults.maxBodyBytes(),
                                false,
                                defaults.writeTimeout(),
                                defaults.requestTimeout(),
                                defaults.shutdownTimeout()),
                        local.access());

        Validation.validateGenerationParams(request, "model", config);

        request.put("grammar", "");
        request.put("response_format", Map.of("type", "text"));
        Validation.validateGenerationParams(request, "model", config);

        request.put("response_format", Map.of("type", "json_object"));
        // an API client cannot pass a CLI flag: the refusal names the server state, not argv
        assertEquals(
                "grammar constraints are disabled on this server",
                assertThrows(
                                IllegalArgumentException.class,
                                () -> Validation.validateGenerationParams(request, "model", config))
                        .getMessage());
    }

    /**
     * SDKs send their defaults: a value asking for nothing passes, one asking for more does not.
     */
    @Test
    void unsupportedSamplingFieldsAreJudgedByValue() {
        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> noOps = new HashMap<>(user("hi"));
        noOps.putAll(
                Map.of(
                        "frequency_penalty",
                        0.0,
                        "presence_penalty",
                        0,
                        "logprobs",
                        false,
                        "top_logprobs",
                        0,
                        "logit_bias",
                        Map.of()));
        Validation.validateGenerationParams(noOps, "model", config);
        for (Map<String, Object> asks :
                List.<Map<String, Object>>of(
                        Map.of("frequency_penalty", 0.5),
                        Map.of("presence_penalty", -1),
                        Map.of("logprobs", true),
                        Map.of("logprobs", 0), // /v1/completions: the sampled tokens' logprobs
                        Map.of("top_logprobs", 2),
                        Map.of("logit_bias", Map.of("42", -100)))) {
            Map<String, Object> request = new HashMap<>(user("hi"));
            request.putAll(asks);
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateGenerationParams(request, "model", config),
                    asks.toString());
        }
    }

    /** Two constraints on one reply cannot both hold: neither silently wins. */
    @Test
    void grammarAndResponseFormatAreExclusive() {
        Map<String, Object> request = new HashMap<>(user("json please"));
        request.put("grammar", "root ::= \"x\"");
        request.put("response_format", Map.of("type", "json_object"));
        assertEquals(
                "grammar and response_format both constrain the reply: send one of them",
                assertThrows(
                                IllegalArgumentException.class,
                                () ->
                                        Validation.validateGenerationParams(
                                                request, "model", ServerConfig.local(0)))
                        .getMessage());
        request.put("response_format", Map.of("type", "text"));
        Validation.validateGenerationParams(request, "model", ServerConfig.local(0));
    }

    @Test
    void completionOptionsWithoutSemanticsAreRefused() {
        Validation.validateCompletionOptions(Map.of("echo", false, "suffix", "", "best_of", 1));
        for (Map<String, Object> request :
                List.<Map<String, Object>>of(
                        Map.of("echo", true), Map.of("suffix", "}"), Map.of("best_of", 5)))
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateCompletionOptions(request),
                    request.toString());
    }

    @Test
    void forcedToolMustBeOffered() {
        Map<String, Object> required = new HashMap<>(user("hi"));
        required.put("tool_choice", "required");
        assertThrows(
                IllegalArgumentException.class, () -> Validation.validateChatRequest(required));

        Map<String, Object> named = new HashMap<>(user("hi"));
        named.put(
                "tools",
                List.of(Map.of("type", "function", "function", Map.of("name", "weather"))));
        named.put("tool_choice", Map.of("type", "function", "function", Map.of("name", "missing")));
        assertThrows(IllegalArgumentException.class, () -> Validation.validateChatRequest(named));
    }

    @Test
    void offeredToolsMayShareARequestWithConstrainedOutput() {
        // the tool-round-then-structured-answer loop sends both on every request; whether a
        // family can offer a call OR the document is the engine's call at request time, and a
        // family without that language refuses there - validation no longer pre-empts it
        Map<String, Object> request = new HashMap<>(user("return JSON"));
        request.put(
                "tools",
                List.of(Map.of("type", "function", "function", Map.of("name", "weather"))));
        request.put("response_format", Map.of("type", "json_object"));
        Validation.validateGenerationParams(request, "model", ServerConfig.local(0));
        request.put("tool_choice", "none");
        Validation.validateGenerationParams(request, "model", ServerConfig.local(0));
    }

    @Test
    void acceptsEverySupportedMediaInputWithoutKnowingTheModel() {
        Map<String, Object> request =
                Map.of(
                        "messages",
                        List.of(
                                Map.of(
                                        "role",
                                        "user",
                                        "content",
                                        List.of(
                                                Map.of(
                                                        "type",
                                                        "input_image",
                                                        "image_url",
                                                        "data:image/png;base64,AA=="),
                                                Map.of(
                                                        "type",
                                                        "input_audio",
                                                        "input_audio",
                                                        Map.of("data", "AA==", "format", "wav")),
                                                Map.of(
                                                        "type",
                                                        "video_url",
                                                        "video_url",
                                                        "data:video/mp4;base64,AA==")))));

        Validation.validateChatRequest(request);

        Map<String, Object> unknown =
                Map.of(
                        "messages",
                        List.of(
                                Map.of(
                                        "role",
                                        "user",
                                        "content",
                                        List.of(Map.of("type", "input_file")))));
        assertThrows(IllegalArgumentException.class, () -> Validation.validateChatRequest(unknown));
    }

    @Test
    void rejectsChatOptionsWhoseSemanticsAreNotImplemented() {
        Validation.validateChatOptions(Map.of());
        Validation.validateChatOptions(Map.of("modalities", List.of("text")));
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateChatOptions(Map.of("modalities", List.of("audio"))));
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateChatOptions(Map.of("audio", Map.of())));
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateChatOptions(Map.of("prediction", Map.of())));
        // the legacy tool API: accepted, it ran no tool loop and nothing said so
        for (String legacy : List.of("functions", "function_call"))
            assertTrue(
                    assertThrows(
                                    IllegalArgumentException.class,
                                    () -> Validation.validateChatOptions(Map.of(legacy, "auto")))
                            .getMessage()
                            .contains("send tools and tool_choice"));
    }

    /** OpenAI's audio output shape; whether the model speaks is the engine's to refuse. */
    @Test
    void audioOutputTakesOpenAisShape() {
        List<String> both = List.of("text", "audio");
        Validation.validateChatOptions(
                Map.of("modalities", both, "audio", Map.of("voice", "alloy", "format", "wav")));
        Validation.validateChatOptions(
                Map.of("modalities", both, "audio", Map.of("format", "pcm16"), "stream", true));
        for (Map<String, Object> refused :
                List.<Map<String, Object>>of(
                        Map.of("modalities", both),
                        Map.of("audio", Map.of("format", "wav")),
                        Map.of("modalities", both, "audio", Map.of()),
                        Map.of("modalities", both, "audio", Map.of("format", "mp3")),
                        Map.of(
                                "modalities",
                                both,
                                "audio",
                                Map.of("format", "wav"),
                                "stream",
                                true)))
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateChatOptions(refused),
                    refused.toString());
    }

    @Test
    void rejectsResponsesOptionsWhoseSemanticsAreNotImplemented() {
        Validation.validateResponseOptions(
                Map.of(
                        "background",
                        false,
                        "store",
                        false,
                        "truncation",
                        "disabled",
                        "include",
                        List.of(),
                        "modalities",
                        List.of("text")));

        for (Map<String, Object> request :
                List.<Map<String, Object>>of(
                        Map.of("previous_response_id", "resp_1"),
                        Map.of("reasoning", Map.of("effort", "low")),
                        Map.of("background", true),
                        Map.of("store", true),
                        Map.of("truncation", "auto"),
                        Map.of("include", List.of("message.input_image.image_url")),
                        Map.of(
                                "modalities",
                                List.of("text", "audio"),
                                "audio",
                                Map.of("format", "wav")))) {
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Validation.validateResponseOptions(request),
                    request.toString());
        }
    }

    @Test
    void reasoningEffortTakesOnlyTheKnownLevels() {
        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> request = new HashMap<>(user("hi"));
        request.put("reasoning_effort", "none");
        Validation.validateGenerationParams(request, "model", config);
        request.put("reasoning_effort", "bogus");
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(request, "model", config));
    }

    @Test
    void rejectsMalformedHistoryToolCallsAndForcedToolWithGrammar() {
        Map<String, Object> badHistory =
                Map.of(
                        "messages",
                        List.of(
                                Map.of(
                                        "role",
                                        "assistant",
                                        "content",
                                        "",
                                        "tool_calls",
                                        List.of(
                                                Map.of(
                                                        "id",
                                                        "call_1",
                                                        "type",
                                                        "function",
                                                        "function",
                                                        Map.of(
                                                                "name",
                                                                "write",
                                                                "arguments",
                                                                "{bad"))))));
        assertThrows(
                IllegalArgumentException.class, () -> Validation.validateChatRequest(badHistory));

        ServerConfig config = ServerConfig.local(0);
        Map<String, Object> forcedWithFormat = new HashMap<>();
        forcedWithFormat.put("messages", List.of(Map.of("role", "user", "content", "json please")));
        forcedWithFormat.put("response_format", Map.of("type", "json_object"));
        forcedWithFormat.put(
                "tools", List.of(Map.of("type", "function", "function", Map.of("name", "write"))));
        forcedWithFormat.put("tool_choice", "required");
        assertThrows(
                IllegalArgumentException.class,
                () -> Validation.validateGenerationParams(forcedWithFormat, "model", config));
    }
}

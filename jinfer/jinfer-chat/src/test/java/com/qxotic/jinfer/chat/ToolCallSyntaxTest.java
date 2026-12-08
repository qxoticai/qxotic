package com.qxotic.jinfer.chat;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * The tool-call payload grammars against what small models actually emit (langchain4j's
 * ToolExecutionRequestUtil tolerance cases, moved down to where jinfer parses): trailing commas,
 * double-encoded argument strings, escaped quotes, the {@code parameters} alias, the XML function
 * form's typed values - and the line in the sand: unparseable payloads drop the call instead of
 * fabricating one.
 */
final class ToolCallSyntaxTest {

    @Test
    void cleanEnvelopeSingleAndArray() {
        List<Content.ToolCall> one =
                ToolCallSyntax.parseBlock("{\"name\":\"f\",\"arguments\":{\"x\":1}}");
        assertEquals(1, one.size());
        assertEquals("f", one.get(0).name());
        assertEquals(Map.of("x", 1L), one.get(0).arguments());

        List<Content.ToolCall> two =
                ToolCallSyntax.parseBlock(
                        "[{\"name\":\"f\",\"arguments\":{}},{\"name\":\"g\",\"arguments\":null}]");
        assertEquals(List.of("f", "g"), two.stream().map(Content.ToolCall::name).toList());
        assertEquals(Map.of(), two.get(1).arguments(), "null arguments mean no arguments");
    }

    @Test
    void parametersIsAnAliasForArguments() {
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock("{\"name\":\"f\",\"parameters\":{\"x\":1}}");
        assertEquals(Map.of("x", 1L), calls.get(0).arguments());
    }

    @Test
    void functionEnvelopeVariantsAreAccepted() {
        List<Content.ToolCall> flat =
                ToolCallSyntax.parseBlock(
                        "{\"type\":\"function\",\"function\":\"f\",\"parameters\":{\"x\":1}}");
        assertEquals("f", flat.getFirst().name());
        assertEquals(Map.of("x", 1L), flat.getFirst().arguments());

        List<Content.ToolCall> nested =
                ToolCallSyntax.parseBlock(
                        "{\"type\":\"function\",\"function\":{\"name\":\"g\","
                                + "\"arguments\":{\"y\":2}}}");
        assertEquals("g", nested.getFirst().name());
        assertEquals(Map.of("y", 2L), nested.getFirst().arguments());
    }

    @Test
    void trailingCommasAreSalvaged() {
        // the langchain4j argument_comma case, one layer down: strict parse would drop this call
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock("{\"name\":\"f\",\"arguments\":{\"city\":\"Paris\",},}");
        assertEquals(1, calls.size());
        assertEquals(Map.of("city", "Paris"), calls.get(0).arguments());

        // and in Mistral's [ARGS] object body
        assertEquals(
                Map.of("x", 1L, "y", List.of(1L, 2L)),
                ToolCallSyntax.parseObject("{\"x\":1,\"y\":[1,2,],}"));
    }

    @Test
    void trailingCommaInsideAStringIsContent() {
        // the salvage is string-aware: "a,}" is a string value, never a syntax error to fix
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock("{\"name\":\"f\",\"arguments\":{\"text\":\"a,}\"}}");
        assertEquals(Map.of("text", "a,}"), calls.get(0).arguments());
    }

    @Test
    void doubleEncodedArgumentsAreUnwrapped() {
        // the langchain4j leading_trailing_quotes case: arguments as a JSON string holding JSON
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock(
                        "{\"name\":\"f\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}");
        assertEquals(Map.of("city", "Paris"), calls.get(0).arguments());
    }

    @Test
    void plainStringArgumentsLandUnderAConventionalKey() {
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock("{\"name\":\"f\",\"arguments\":\"just do it\"}");
        assertEquals(Map.of("value", "just do it"), calls.get(0).arguments());
    }

    @Test
    void escapedQuotesInArgumentsSurvive() {
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock(
                        "{\"name\":\"f\",\"arguments\":{\"text\":\"he said \\\"hi\\\"\"}}");
        assertEquals(Map.of("text", "he said \"hi\""), calls.get(0).arguments());
    }

    @Test
    void garbageDropsTheCallWithoutThrowing() {
        assertEquals(List.of(), ToolCallSyntax.parseBlock("not json at all"));
        assertEquals(
                List.of(), ToolCallSyntax.parseBlock("{\"name\":\"f\",\"arguments\":{\"x\":}"));
        assertEquals(List.of(), ToolCallSyntax.parseBlock("[]")); // no envelope entries
        assertEquals(List.of(), ToolCallSyntax.parseBlock("[{\"arguments\":{}}]")); // nameless
        assertNull(ToolCallSyntax.parseObject("[1,2,3]"));
        assertNull(ToolCallSyntax.parseObject("{\"x\":}"));
    }

    @ParameterizedTest(name = "{0}")
    @CsvSource(
            delimiter = '|',
            value = {
                "template frame      | >\\nParis\\n</ | Paris",
                "empty, one newline  | >\\n</           | ''",
                "empty, two newlines | >\\n\\n</        | ''",
                "no newline after >  | >Paris\\n</    | Paris",
                "no newline before < | >\\nParis</    | Paris",
                "bare value          | >Paris</      | Paris",
                "inner newline kept  | >\\na\\nb\\n</   | a\\nb",
            })
    void functionXmlFramingNewlinesAreOptional(String label, String frame, String expected) {
        // the templates print ">\n" + value + "\n</parameter>"; a model may drop either newline
        // (the one-newline empty value used to throw from inside the sampler)
        String span = "<function=f><parameter=k" + unescape(frame) + "parameter></function>";
        List<Content.ToolCall> calls = ToolCallSyntax.parseFunctionXml(span);
        assertEquals(1, calls.size());
        assertEquals(Map.of("k", unescape(expected)), calls.get(0).arguments(), label);
    }

    @Test
    void functionXmlNeverThrowsOnTruncatedOrOddSpans() {
        String span =
                "<function=search>\n<parameter=city>\nParis\n</parameter>\n"
                        + "<parameter=limit>\n3\n</parameter>\n</function>";
        for (int cut = 0; cut <= span.length(); cut++) {
            String prefix = span.substring(0, cut);
            assertDoesNotThrow(() -> ToolCallSyntax.parseFunctionXml(prefix), prefix);
        }
        for (String odd :
                List.of(
                        "",
                        "<function=>",
                        "<function=f>",
                        "<function=f><parameter=>",
                        "<function=f><parameter=k>",
                        "<function=f><parameter=k></parameter>",
                        "<function=f><parameter=k>v</parameter><parameter=")) {
            assertDoesNotThrow(() -> ToolCallSyntax.parseFunctionXml(odd), odd);
        }
        assertEquals(
                Map.of("k", ""),
                ToolCallSyntax.parseFunctionXml("<function=f><parameter=k></parameter>")
                        .get(0)
                        .arguments());
    }

    private static String unescape(String s) {
        return s.replace("\\n", "\n");
    }

    @Test
    void xmlFunctionFormTypesItsValues() {
        // Qwen 3.5 / Nemotron: values are tojson-for-objects, raw strings otherwise, with the
        // Python spellings typed back
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseFunctionXml(
                        "<function=search>\n<parameter=city>\nParis\n</parameter>\n"
                                + "<parameter=limit>\n3\n</parameter>\n"
                                + "<parameter=filters>\n{\"stars\": 4}\n</parameter>\n"
                                + "<parameter=recursive>\nTrue\n</parameter>\n"
                                + "<parameter=note>\nNone\n</parameter>\n</function>");
        assertEquals(1, calls.size());
        assertEquals("search", calls.get(0).name());
        Map<String, Object> args = calls.get(0).arguments();
        assertEquals("Paris", args.get("city"), "a bare word is a string, not broken JSON");
        assertEquals(3L, args.get("limit"));
        assertEquals(Map.of("stars", 4L), args.get("filters"));
        assertEquals(Boolean.TRUE, args.get("recursive"));
        assertTrue(args.containsKey("note") && args.get("note") == null, "None types back to null");
    }

    @Test
    void xmlFunctionFormRejectsTheMalformed() {
        assertEquals(List.of(), ToolCallSyntax.parseFunctionXml("no function here"));
        assertEquals(List.of(), ToolCallSyntax.parseFunctionXml("<function=>x</function>"));
    }

    @Test
    void bailingTaggedFormParsesTypedArgumentsAndWhitespace() {
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseTaggedXml(
                        "get_weather\n"
                                + "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n"
                                + "<arg_key>days</arg_key><arg_value>3</arg_value>\n");
        assertEquals(1, calls.size());
        assertEquals("get_weather", calls.get(0).name());
        assertEquals(Map.of("city", "Paris", "days", 3L), calls.get(0).arguments());
        assertEquals(
                List.of(new Content.ToolCall("", "ping", Map.of())),
                ToolCallSyntax.parseTaggedXml(" ping\n "));
        assertEquals(List.of(), ToolCallSyntax.parseTaggedXml(" \n "));

        String span = "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n";
        for (int cut = 0; cut <= span.length(); cut++) {
            String prefix = span.substring(0, cut);
            assertDoesNotThrow(() -> ToolCallSyntax.parseTaggedXml(prefix), prefix);
        }
        assertEquals(
                List.of(),
                ToolCallSyntax.parseTaggedXml(
                        "get_weather<arg_key>city</arg_key><arg_key>days</arg_key>"
                                + "<arg_value>3</arg_value>"));
    }

    /** MiniCPM5's XML wire is all text; the offered schema decides what becomes a value. */
    @Test
    void typedArgumentsFollowTheDeclaredSchema() {
        Map<String, Object> properties =
                Map.of(
                        "count", Map.of("type", "integer"),
                        "vip", Map.of("type", "boolean"),
                        "attendees", Map.of("type", "array"),
                        "options", Map.of("type", List.of("object", "null")),
                        "zip", Map.of("type", "string"),
                        "maybe", Map.of("type", List.of("string", "integer")),
                        "broken", Map.of("type", "integer"));
        Tool tool =
                new Tool(
                        "seat",
                        Map.of(
                                "type",
                                "function",
                                "function",
                                Map.of(
                                        "name",
                                        "seat",
                                        "parameters",
                                        Map.of("type", "object", "properties", properties))));
        Map<String, Object> raw = new java.util.LinkedHashMap<>();
        raw.put("count", " 3 ");
        raw.put("vip", "True");
        raw.put("attendees", "[{'name': 'Ada', 'age': 36}, {\"name\": \"Gr\\u00e1ce\"}]");
        raw.put("options", "{'window': True, 'row': None}");
        raw.put("zip", "02134");
        raw.put("maybe", "7");
        raw.put("broken", "three");
        raw.put("undeclared", "4");
        Message reply =
                new Message(
                        Role.ASSISTANT,
                        List.of(new Content.Text("ok"), new Content.ToolCall("c", "seat", raw)));

        Map<String, Object> typed =
                ((Content.ToolCall)
                                ToolCallSyntax.typedArguments(reply, List.of(tool))
                                        .content()
                                        .get(1))
                        .arguments();

        assertEquals(3L, typed.get("count"));
        assertEquals(true, typed.get("vip"));
        assertEquals(
                List.of(Map.of("name", "Ada", "age", 36L), Map.of("name", "Gr\u00e1ce")),
                typed.get("attendees"));
        Map<String, Object> options = new java.util.LinkedHashMap<>();
        options.put("window", true);
        options.put("row", null);
        assertEquals(options, typed.get("options"));
        assertEquals("02134", typed.get("zip"), "a declared string stays text");
        assertEquals("7", typed.get("maybe"), "a union with string stays text");
        assertEquals("three", typed.get("broken"), "unparseable text is kept");
        assertEquals("4", typed.get("undeclared"));
        assertEquals(reply, ToolCallSyntax.typedArguments(reply, List.of()));
    }

    @Test
    void parseBlockAcceptsPrettyPrintedJsonArrays() {
        List<Content.ToolCall> calls =
                ToolCallSyntax.parseBlock("[\n  {\"name\":\"f\",\"arguments\":{\"x\":1}}\n]");
        assertEquals(1, calls.size());
        assertEquals("f", calls.get(0).name());
        assertEquals(Map.of("x", 1L), calls.get(0).arguments());
    }

    @Test
    void typedArgumentsRestoresDeclaredStringsWithoutCoercingNullOrUnions() {
        Tool tool =
                new Tool(
                        "write",
                        Map.of(
                                "type",
                                "function",
                                "function",
                                Map.of(
                                        "name",
                                        "write",
                                        "parameters",
                                        Map.of(
                                                "type",
                                                "object",
                                                "properties",
                                                Map.of(
                                                        "content", Map.of("type", "string"),
                                                        "flag", Map.of("type", "string"),
                                                        "nullable",
                                                                Map.of(
                                                                        "type",
                                                                        List.of("string", "null")),
                                                        "extra", Map.of())))));
        List<Content.ToolCall> parsed =
                ToolCallSyntax.parseFunctionXml(
                        "<function=write>"
                                + "<parameter=content>\n{\"name\":\"app\"}\n</parameter>"
                                + "<parameter=flag>\n42\n</parameter>"
                                + "<parameter=nullable>\nNone\n</parameter>"
                                + "<parameter=extra>\ntrue\n</parameter>"
                                + "</function>");
        Message reply =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.ToolCall(
                                        "",
                                        "write",
                                        new java.util.LinkedHashMap<>(parsed.get(0).arguments()))));
        Map<String, Object> typed =
                ((Content.ToolCall)
                                ToolCallSyntax.typedArguments(reply, List.of(tool))
                                        .content()
                                        .get(0))
                        .arguments();
        assertEquals("{\"name\":\"app\"}", typed.get("content"));
        assertEquals("42", typed.get("flag"));
        assertTrue(typed.containsKey("nullable") && typed.get("nullable") == null);
        assertEquals(true, typed.get("extra"));
    }

    @Test
    void pythonCallsRejectNonFiniteDoubles() {
        assertEquals(List.of(), ToolCallSyntax.parsePythonCalls("[f(x=1e999)]"));
    }
}

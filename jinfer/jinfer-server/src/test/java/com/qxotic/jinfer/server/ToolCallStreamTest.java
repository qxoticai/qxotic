package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.chat.ToolCallSyntax;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;

class ToolCallStreamTest {

    /**
     * A request offering {@code write(path, content: strings; mode: integer; options: object)} and
     * {@code edit(path: string; edits: array)}.
     */
    private static final Map<String, Object> REQUEST =
            Values.asObject(
                    JsonCodec.parse(
                            """
                            {"tools": [
                              {"type": "function", "function": {"name": "write",
                                "parameters": {"type": "object", "properties": {
                                  "path": {"type": "string"}, "content": {"type": "string"},
                                  "mode": {"type": "integer"}, "options": {"type": "object"}}}}},
                              {"type": "function", "function": {"name": "edit",
                                "parameters": {"type": "object", "properties": {
                                  "path": {"type": "string"}, "edits": {"type": "array"}}}}}]}
                            """),
                    "request");

    /** What went out for one call: its opening event's fields and its joined arguments. */
    private record Sent(String id, String name, StringBuilder arguments) {}

    private final List<Map<String, Object>> deltas = new ArrayList<>();
    private final ToolCallStream stream = new ToolCallStream(REQUEST, deltas::add);

    private List<Sent> sent() {
        List<Sent> calls = new ArrayList<>();
        for (Map<String, Object> delta : deltas) {
            int index = (Integer) delta.get("index");
            Map<String, Object> function = Values.asObject(delta.get("function"), "function");
            if (index == calls.size()) {
                assertEquals("function", delta.get("type"));
                calls.add(
                        new Sent(
                                (String) delta.get("id"),
                                (String) function.get("name"),
                                new StringBuilder()));
            } else {
                assertEquals(calls.size() - 1, index, "a delta for a call already closed");
                assertEquals(1, function.size(), "only the opening event names the call");
            }
            calls.get(index).arguments().append(function.get("arguments"));
        }
        return calls;
    }

    private static String canonical(String json) {
        return JsonCodec.stringify(JsonCodec.parse(json));
    }

    private static String parsed(String call) {
        return JsonCodec.stringify(ToolCallSyntax.parseFunctionXml(call).get(0).arguments());
    }

    private static final String WRITE =
            "\n<function=write>\n<parameter=path>\nsite/index.html\n</parameter>\n"
                    + "<parameter=content>\n<!DOCTYPE html>\n<p class=\"a\">\\o/ café"
                    + " 🌊\t</p>\n</parameter>\n<parameter=mode>\n420\n</parameter>\n"
                    + "</function>\n";

    @Test
    void aCallStreamsItsNameThenItsArguments() {
        stream.accept(WRITE, 0);
        stream.finish();

        Map<String, Object> opening = deltas.get(0);
        assertEquals(0, opening.get("index"));
        assertTrue(((String) opening.get("id")).startsWith("call_"), opening.toString());
        assertEquals(
                Map.of("name", "write", "arguments", "{"),
                opening.get("function"),
                "the object opens with the name, so the first event already carries arguments");
        Sent call = sent().get(0);
        assertEquals("write", call.name());
        assertEquals(
                "{\"path\":\"site/index.html\",\"content\":\"<!DOCTYPE html>\\n<p class=\\\"a\\\">"
                        + "\\\\o/ café 🌊\\t</p>\",\"mode\":420}",
                call.arguments().toString());
        assertEquals(1, stream.streamed());
    }

    /** Calls whose streamed arguments must equal what the whole-text parser reads. */
    private static final List<String> CALLS =
            List.of(
                    WRITE,
                    "<function=write><parameter=path>a.txt</parameter></function>",
                    "<function=write></function>",
                    "<function=write>",
                    "  <function= write >\n<parameter= path >\nx\n</parameter>",
                    "<function=write>\n<parameter=content>\n\n</parameter>\n</function>",
                    "<function=write>\n<parameter=content>\n\n\n</parameter>\n</function>",
                    "<function=write>\n<parameter=content></parameter>\n</function>",
                    "<function=write>\n<parameter=content>\n</para\n</parameters>\n</ parameter>"
                            + "\n<parameter=x>\n\n</parameter>\n</function>",
                    "<function=write>\n<parameter=content>\nline one\nline two\n\n</parameter>",
                    "<function=write>\n<parameter=mode>\n-1.5e3\n</parameter>\n<parameter=options>"
                            + "\n{\"a\": [1, \"b\", null], \"c\": {\"d\": true}}\n</parameter>\n"
                            + "</function>",
                    "<function=write>\n<parameter=mode>\nTrue\n</parameter>\n<parameter=options>\n"
                            + "None\n</parameter>\n<parameter=other>\nFalse\n</parameter>",
                    "<function=write>\n<parameter=other>\nplain words\n</parameter>\n"
                            + "<parameter=more>\n[1, 2\n</parameter>\n</function>",
                    "<function=write>\n<parameter=>\ndropped\n</parameter>\n<parameter=path>\nkept"
                            + "\n</parameter>\n</function>",
                    "<function=write>\nnoise\n<parameter=path>\na\n</parameter>\nmore noise\n"
                            + "<parameter=content>\nb\n</parameter>\n</function>\ntrailing",
                    "<function=write>\n<parameter=path>\na\n</parameter>\n</function>\n"
                            + "<parameter=content>\nafter the close\n</parameter>",
                    "<function=unknown_tool>\n<parameter=q>\nwords, not json\n</parameter>\n"
                            + "<parameter=n>\n7\n</parameter>\n</function>",
                    "<function=edit>\n"
                        + "<parameter=edits>\n"
                        + "[{\"oldText\": \"a\\\\\\\"[0]\\n"
                        + "\", \"newText\": \"b\"}, {\"oldText\": \"c\\\\\", \"newText\": \"d\"}]\n"
                        + "</parameter>\n"
                        + "<parameter=path>\n"
                        + "App.java\n"
                        + "</parameter>\n"
                        + "</function>",
                    "<function=edit><parameter=edits>[]</parameter><parameter=path>a</parameter>"
                            + "</function>");

    @Test
    void wholeTextGivesTheParsersArguments() {
        for (String call : CALLS) assertStreamsAs(call, List.of(call));
    }

    @Test
    void everySplitInTwoGivesTheParsersArguments() {
        for (String call : CALLS) {
            for (int at = call.offsetByCodePoints(0, 1);
                    at < call.length();
                    at = call.offsetByCodePoints(at, 1)) {
                assertStreamsAs(call, List.of(call.substring(0, at), call.substring(at)));
            }
        }
    }

    @Test
    void oneCharacterAtATimeGivesTheParsersArguments() {
        for (String call : CALLS) {
            List<String> characters = new ArrayList<>();
            call.codePoints().forEach(c -> characters.add(Character.toString(c)));
            assertStreamsAs(call, characters);
        }
    }

    private static void assertStreamsAs(String call, List<String> fragments) {
        ToolCallStreamTest run = new ToolCallStreamTest();
        for (String fragment : fragments) run.stream.accept(fragment, 0);
        run.stream.finish();
        List<Sent> sent = run.sent();
        assertEquals(1, sent.size(), call);
        assertEquals(ToolCallSyntax.parseFunctionXml(call).get(0).name(), sent.get(0).name(), call);
        assertEquals(
                parsed(call),
                canonical(sent.get(0).arguments().toString()),
                call + "\nin " + fragments.size() + " fragments");
    }

    @Test
    void aStringStreamsBeforeItsParameterCloses() {
        stream.accept("<function=write>\n<parameter=content>\nfirst line\nsecond", 0);

        assertEquals("{\"content\":\"first line\\nsecond", sent().get(0).arguments().toString());
    }

    @Test
    void aStringHoldsBackWhatMayBeItsClosingFrame() {
        stream.accept("<function=write>\n<parameter=content>\nbody\n</param", 0);
        assertEquals("{\"content\":\"body", sent().get(0).arguments().toString());

        stream.accept("eter>", 0);
        assertEquals("{\"content\":\"body\"", sent().get(0).arguments().toString());
    }

    @Test
    void aScalarOrUndeclaredValueWaitsForItsClose() {
        stream.accept("<function=write>\n<parameter=mode>\n42", 0);
        assertEquals("{", sent().get(0).arguments().toString());

        stream.accept("\n</parameter>", 0);
        assertEquals("{\"mode\":42", sent().get(0).arguments().toString());
    }

    @Test
    void declaredObjectsAndArraysStreamBeforeClosing() {
        stream.accept(
                "<function=edit>\n<parameter=path>\nApp.java\n</parameter>\n"
                        + "<parameter=edits>\n[{\"oldText\":\"long prefix",
                0);
        assertEquals(
                "{\"path\":\"App.java\",\"edits\":[{\"oldText\":\"long prefix",
                sent().get(0).arguments().toString());

        stream.accept("\",\"newText\":\"short\"}]\n</para", 0);
        assertEquals(
                "{\"path\":\"App.java\",\"edits\":[{\"oldText\":\"long"
                        + " prefix\",\"newText\":\"short\"}]",
                sent().get(0).arguments().toString());

        stream.accept("meter>\n</function>", 0);
        assertEquals(
                "{\"path\":\"App.java\",\"edits\":[{\"oldText\":\"long"
                        + " prefix\",\"newText\":\"short\"}]}",
                sent().get(0).arguments().toString());

        ToolCallStreamTest obj = new ToolCallStreamTest();
        obj.stream.accept("<function=write>\n<parameter=options>\n{\"deep\": [1, 2", 0);
        assertEquals("{\"options\":{\"deep\": [1, 2", obj.sent().get(0).arguments().toString());
        obj.stream.accept(", 3]}\n</parameter>\n</function>", 0);
        assertEquals(
                "{\"options\":{\"deep\": [1, 2, 3]}}", obj.sent().get(0).arguments().toString());
    }

    @Test
    void declaredObjectOrArrayWithNullFallsBackToHeld() {
        stream.accept("<function=write>\n<parameter=options>\nNone\n</parameter>\n</function>", 0);
        stream.finish(true);
        assertEquals("{\"options\":null}", sent().get(0).arguments().toString());
    }

    @Test
    void aDeclaredStringStaysAStringWhereTheParserGuessesAType() {
        String call = "<function=write>\n<parameter=content>\n42\n</parameter>\n</function>";
        stream.accept(call, 0);
        stream.finish();

        assertEquals("{\"content\":\"42\"}", sent().get(0).arguments().toString());
        assertEquals("{\"content\":42}", parsed(call), "the whole-text parser reads a number");
    }

    @Test
    void aParameterNamedTwiceKeepsItsFirstValueWhereTheParserKeepsTheLast() {
        String call =
                "<function=write>\n<parameter=path>\nfirst\n</parameter>\n<parameter=path>\n"
                        + "second\n</parameter>\n<parameter=mode>\n1\n</parameter>\n</function>";
        stream.accept(call, 0);
        stream.finish();

        assertEquals("{\"path\":\"first\",\"mode\":1}", sent().get(0).arguments().toString());
        assertEquals("{\"path\":\"second\",\"mode\":1}", parsed(call));
    }

    @Test
    void severalCallsTakeTheirIndicesInOrderAndTheirOwnIds() {
        stream.accept("<function=write>\n<parameter=path>\na\n</parameter>\n</function>", 0);
        stream.accept("<function=write>\n<parameter=path>\nb", 1);
        stream.accept("\n</parameter>\n</function>", 1);
        stream.accept("<function=other>\n</function>", 2);
        stream.finish();

        List<Sent> sent = sent();
        assertEquals(3, sent.size());
        assertEquals("{\"path\":\"a\"}", sent.get(0).arguments().toString());
        assertEquals("{\"path\":\"b\"}", sent.get(1).arguments().toString());
        assertEquals("other", sent.get(2).name());
        assertEquals("{}", sent.get(2).arguments().toString());
        assertNotEquals(sent.get(0).id(), sent.get(1).id());
        assertEquals(3, stream.streamed());
    }

    @Test
    void theNextCallClosesOneLeftOpen() {
        stream.accept("<function=write>\n<parameter=content>\nunfinished", 0);
        stream.accept("<function=write>\n</function>", 1);
        stream.finish();

        assertEquals("{\"content\":\"unfinished\"}", sent().get(0).arguments().toString());
        assertEquals("{}", sent().get(1).arguments().toString());
    }

    @Test
    void aCallCutShortLeavesJsonUnclosedAndACompleteCallWithoutEndTagStillCloses() {
        for (String cut :
                List.of(
                        "<function=write>",
                        "<function=write>\n<parameter=pa",
                        "<function=write>\n<parameter=content>",
                        "<function=write>\n<parameter=content>\nhalf a li",
                        "<function=write>\n<parameter=content>\nbody\n</para",
                        "<function=write>\n<parameter=path>\na\n</parameter>\n<parameter=mode>\n4",
                        "<function=write>\n<parameter=path>\na\n</parameter>\n")) {
            ToolCallStreamTest run = new ToolCallStreamTest();
            run.stream.accept(cut, 0);
            run.stream.finish(false);
            Sent call = run.sent().get(0);
            assertThrows(
                    RuntimeException.class,
                    () -> JsonCodec.parse(call.arguments().toString()),
                    cut);
        }

        ToolCallStreamTest closed = new ToolCallStreamTest();
        closed.stream.accept("<function=write>\n<parameter=path>\na\n</parameter>", 0);
        closed.stream.finish(true);
        assertEquals("{\"path\":\"a\"}", closed.sent().get(0).arguments().toString());
    }

    @Test
    void aCallCutShortKeepsWhatItsStringHadWithoutClosingJson() {
        stream.accept("<function=write>\n<parameter=content>\nhalf a li", 0);
        stream.finish(false);

        assertEquals("{\"content\":\"half a li", sent().get(0).arguments().toString());

        ToolCallStreamTest cutEdit = new ToolCallStreamTest();
        cutEdit.stream.accept("<function=edit>\n<parameter=edits>\n[{\"oldText\":\"half", 0);
        cutEdit.stream.finish(false);
        String args = cutEdit.sent().get(0).arguments().toString();
        assertEquals("{\"edits\":[{\"oldText\":\"half", args);
        assertThrows(RuntimeException.class, () -> JsonCodec.parse(args));
    }

    @Test
    void aHeldParameterContainingClosingFunctionTagStillParses() {
        stream.accept(
                "<function=write>\n<parameter=other>\n{\"tag\":\"</function>\"}\n</parameter>\n"
                        + "</function>",
                0);
        stream.finish(true);

        assertEquals("{\"other\":{\"tag\":\"</function>\"}}", sent().get(0).arguments().toString());
    }

    @Test
    void aCallCutBeforeItsNameSendsNothing() {
        for (String cut : List.of("", "\n", "<func", "<function=", "<function=wri")) {
            ToolCallStreamTest run = new ToolCallStreamTest();
            run.stream.accept(cut, 0);
            run.stream.finish();
            assertEquals(List.of(), run.deltas, cut);
            assertEquals(0, run.stream.streamed(), cut);
        }
    }

    @Test
    void aCallInAnotherSyntaxIsLeftWholeAndSoIsEveryCallAfterIt() {
        for (String other :
                List.of(
                        "{\"name\": \"write\", \"arguments\": {\"path\": \"a\"}}",
                        "[write(path=\"a\")]",
                        "write<arg_key>path</arg_key><arg_value>a</arg_value>",
                        "<function=>\n</function>",
                        "<functions>")) {
            ToolCallStreamTest run = new ToolCallStreamTest();
            run.stream.accept(other, 0);
            run.stream.accept("<function=write>\n</function>", 1);
            run.stream.finish();
            assertEquals(List.of(), run.deltas, other);
            assertEquals(0, run.stream.streamed(), other);
        }
    }

    @Test
    void callsBeforeOneInAnotherSyntaxStayStreamed() {
        stream.accept("<function=write>\n</function>", 0);
        stream.accept("{\"name\": \"write\"}", 1);
        stream.accept("<function=write>\n</function>", 2);
        stream.finish();

        assertEquals(1, sent().size());
        assertEquals(1, stream.streamed(), "the reply's later calls are owed whole from here");
    }

    @Test
    void aRequestWithoutToolSchemasHoldsEveryValue() {
        ToolCallStream bare = new ToolCallStream(Map.of(), deltas::add);
        bare.accept("<function=write>\n<parameter=content>\nsome text", 0);
        assertEquals("{", sent().get(0).arguments().toString());

        bare.accept("\n</parameter>\n</function>", 0);
        assertEquals("{\"content\":\"some text\"}", sent().get(0).arguments().toString());
    }

    @Test
    void declaredJsonStreamsCloseTagsInsideStringsAndHandlesOmittedCloseTag() {
        stream.accept(
                "<function=edit>\n<parameter=edits>\n"
                        + "[{\"oldText\":\"</parameter>\",\"newText\":\"ok\"}]\n"
                        + "<parameter=path>\nApp.java\n</parameter>\n</function>",
                0);
        stream.finish(true);
        assertEquals(
                "{\"edits\":[{\"oldText\":\"</parameter>\",\"newText\":\"ok\"}],\"path\":\"App.java\"}",
                sent().get(0).arguments().toString());
    }

    @Test
    void unionSchemaRulesForStreamingJsonAndString() {
        Map<String, Object> req =
                Values.asObject(
                        JsonCodec.parse(
                                """
                                {"tools": [{"type": "function", "function": {"name": "u",
                                  "parameters": {"type": "object", "properties": {
                                    "both": {"type": ["array", "object"]},
                                    "mixed": {"type": ["string", "array"]},
                                    "nestedMixed": {"anyOf": [{"type": ["string", "null"]}, {"type": ["array", "null"]}]},
                                    "nullable": {"anyOf": [{"type": "array"}, {"type": "null"}]}}}}}]}
                                """),
                        "request");

        List<Map<String, Object>> localDeltas = new ArrayList<>();
        ToolCallStream u = new ToolCallStream(req, localDeltas::add);
        u.accept("<function=u>\n<parameter=both>\n{\"k\":1}\n</parameter>", 0);
        u.accept("\n<parameter=mixed>\n[INFO] hello\n</parameter>", 0);
        u.accept("\n<parameter=nestedMixed>\n[INFO] hello\n</parameter>", 0);
        u.accept("\n<parameter=nullable>\nNone\n</parameter>\n</function>", 0);
        u.finish(true);
        assertTrue(
                JsonCodec.parse(argumentsFrom(localDeltas)) instanceof Map<?, ?> map
                        && "[INFO] hello".equals(map.get("mixed"))
                        && "[INFO] hello".equals(map.get("nestedMixed"))
                        && map.containsKey("nullable")
                        && map.get("nullable") == null);

        localDeltas.clear();
        ToolCallStream u2 = new ToolCallStream(req, localDeltas::add);
        u2.accept("<function=u>\n<parameter=both>\n[1, ", 0);
        assertTrue(argumentsFrom(localDeltas).startsWith("{\"both\":[1, "), localDeltas.toString());
        u2.accept("2]\n</parameter>\n<parameter=nullable>\n[3", 0);
        assertTrue(argumentsFrom(localDeltas).contains("\"nullable\":[3"), localDeltas.toString());
        u2.accept("]\n</parameter>\n</function>", 0);
        u2.finish(true);
        assertEquals("{\"both\":[1, 2],\"nullable\":[3]}", argumentsFrom(localDeltas));
    }

    @Test
    void malformedJsonBeforeCloseStillAdvancingAndDoesNotFakeOuterBrace() {
        stream.accept(
                "<function=edit>\n<parameter=edits>\n[1, 2\n</parameter>\n"
                        + "<parameter=path>\nApp.java\n</parameter>\n</function>",
                0);
        stream.finish(true);
        assertTrue(
                sent().get(0).arguments().toString().contains("\"path\":\"App.java\""),
                sent().get(0).arguments().toString());

        ToolCallStreamTest cut = new ToolCallStreamTest();
        cut.stream.accept("<function=edit>\n<parameter=edits>\n[{\"oldText\":\"cut", 0);
        cut.stream.finish(true);
        assertEquals("{\"edits\":[{\"oldText\":\"cut", cut.sent().get(0).arguments().toString());
    }

    @Test
    void randomChunkBoundariesPreserveComplexEditJson() {
        String call =
                "<function=edit>\n<parameter=path>\nsrc/ToolCallStream.java\n</parameter>\n"
                        + "<parameter=edits>\n"
                        + "[{\"oldText\": \"CLOSE = \\\"</parameter>\\\"; // café 🌊\\\\\","
                        + " \"newText\": \"CLOSE = \\\"</function>\\\";\"}, "
                        + "{\"oldText\": \"a[0]\", \"newText\": \"a[1]\"}]"
                        + "\n</parameter>\n</function>";
        Map<String, Object> expected =
                Values.asObject(
                        JsonCodec.parse(
                                "{\"path\":\"src/ToolCallStream.java\",\"edits\":["
                                        + "{\"oldText\":\"CLOSE = \\\"</parameter>\\\"; // café"
                                        + " 🌊\\\\\",\"newText\":\"CLOSE ="
                                        + " \\\"</function>\\\";\"},"
                                        + "{\"oldText\":\"a[0]\",\"newText\":\"a[1]\"}]}"),
                        "expected");
        Random rnd = new Random(5150);
        for (int trial = 0; trial < 200; trial++) {
            ToolCallStreamTest run = new ToolCallStreamTest();
            for (int pos = 0; pos < call.length(); ) {
                int step = 1 + rnd.nextInt(7);
                int next =
                        call.offsetByCodePoints(
                                pos, Math.min(step, call.codePointCount(pos, call.length())));
                run.stream.accept(call.substring(pos, next), 0);
                pos = next;
            }
            run.stream.finish(true);
            assertTrue(run.deltas.size() > 10, "expected incremental deltas: " + run.deltas.size());
            List<Sent> sent = run.sent();
            assertEquals(1, sent.size());
            assertEquals("edit", sent.get(0).name());
            assertEquals(expected, JsonCodec.parse(sent.get(0).arguments().toString()));
        }
    }

    @Test
    void jsonEscapeAndFrameTailSplitsStayExact() {
        stream.accept("<function=edit>\n<parameter=edits>\n[{\"oldText\":\"a\\", 0);
        stream.accept("\"b\\\\", 0);
        stream.accept("\",\"newText\":\"c\"}]", 0);
        stream.accept("\n</parameter>\n</function>", 0);
        stream.finish(true);

        assertEquals(
                "{\"edits\":[{\"oldText\":\"a\\\"b\\\\\",\"newText\":\"c\"}]}",
                sent().get(0).arguments().toString());

        ToolCallStreamTest tail = new ToolCallStreamTest();
        tail.stream.accept("<function=edit>\n<parameter=edits>\n[1, </para", 0);
        assertEquals("{\"edits\":[1, ", tail.sent().get(0).arguments().toString());
        tail.stream.accept("meter>\n<parameter=path>\na\n</parameter>\n</function>", 0);
        tail.stream.finish(true);
        assertEquals("{\"edits\":[1, ,\"path\":\"a\"}", tail.sent().get(0).arguments().toString());
    }

    private static String argumentsFrom(List<Map<String, Object>> events) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, Object> e : events) {
            sb.append(Values.asObject(e.get("function"), "f").get("arguments"));
        }
        return sb.toString();
    }
}

package com.qxotic.jinfer.models.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.chat.Content;
import java.util.Map;
import org.junit.jupiter.api.Test;

final class MiniCpmToolSyntaxTest {

    @Test
    void parsesRawAndCdataArguments() {
        String payload =
                " name=\"search\"><param name=\"query\"><![CDATA[a < b & c\nnext]]></param>"
                        + "<param name=\"limit\">3</param>";

        Content.ToolCall call = MiniCpmToolSyntax.parsePayload(payload).getFirst();

        assertEquals("search", call.name());
        assertEquals(Map.of("query", "a < b & c\nnext", "limit", "3"), call.arguments());
    }

    @Test
    void cdataValueMayHoldAParamCloser() {
        String payload =
                " name=\"write\"><param name=\"body\"><![CDATA[<param>x</param>]]></param>"
                        + "<param name=\"empty\"></param>";

        Content.ToolCall call = MiniCpmToolSyntax.parsePayload(payload).getFirst();

        assertEquals(Map.of("body", "<param>x</param>", "empty", ""), call.arguments());
    }

    /**
     * The template never escapes {@code ]]>}: the value ends at {@code ]]></param>}, not before.
     */
    @Test
    void cdataValueMayHoldACdataCloser() {
        String payload =
                " name=\"echo\"><param name=\"text\"><![CDATA[a<![CDATA[b]]>c]]></param><param"
                        + " name=\"note\"><![CDATA[x]]>y\n"
                        + "z]]></param><param name=\"n\">2</param>";

        Content.ToolCall call = MiniCpmToolSyntax.parsePayload(payload).getFirst();

        assertEquals(
                Map.of("text", "a<![CDATA[b]]>c", "note", "x]]>y\nz", "n", "2"), call.arguments());
    }

    /** A model that spaces the terminator out still yields the value, not a dropped argument. */
    @Test
    void cdataWithoutTheExactTerminatorEndsAtItsCloser() {
        String payload = " name=\"echo\"><param name=\"text\"><![CDATA[a\nb]]>\n</param>";

        Content.ToolCall call = MiniCpmToolSyntax.parsePayload(payload).getFirst();

        assertEquals(Map.of("text", "a\nb"), call.arguments());
    }
}

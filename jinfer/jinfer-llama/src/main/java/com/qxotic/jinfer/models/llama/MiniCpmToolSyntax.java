package com.qxotic.jinfer.models.llama;

import com.qxotic.jinfer.chat.Content;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * MiniCPM5's XML function-call payload: the span between the trusted {@code <function} and {@code
 * </function>} ids carries {@code name="NAME"><param name="K">V</param>...}, values optionally
 * CDATA-wrapped ({@code <![CDATA[...]]>}) when they contain {@code <}, {@code &} or newlines. The
 * template never escapes {@code ]]>} inside a value and always writes {@code ]]></param>} at its
 * end, so a CDATA value runs to the first {@code ]]></param>}, holding {@code ]]>} or {@code
 * </param>} alone; without that terminator, to the first {@code ]]>}. Values stay the text the
 * model wrote; the engine types them against the offered tools' schemas.
 */
final class MiniCpmToolSyntax {

    private static final String CDATA_OPEN = "<![CDATA[",
            CDATA_CLOSE = "]]>",
            PARAM_CLOSE = "</param>";

    private MiniCpmToolSyntax() {}

    /** Parse one function span's payload (everything between the two trusted ids). */
    static List<Content.ToolCall> parsePayload(String block) {
        int nameAt = block.indexOf("name=\"");
        if (nameAt < 0) return List.of();
        int nameEnd = block.indexOf('"', nameAt + 6);
        if (nameEnd < 0) return List.of();
        String name = block.substring(nameAt + 6, nameEnd);
        if (name.isEmpty()) return List.of();
        Map<String, Object> args = new LinkedHashMap<>();
        int p = block.indexOf("<param", nameEnd);
        while (p >= 0) {
            int kAt = block.indexOf("name=\"", p);
            if (kAt < 0) break;
            int kEnd = block.indexOf('"', kAt + 6);
            if (kEnd < 0) break;
            String key = block.substring(kAt + 6, kEnd);
            int vAt = block.indexOf('>', kEnd) + 1;
            if (vAt == 0) break;
            int end = vAt;
            if (block.startsWith(CDATA_OPEN, vAt)) {
                end = block.indexOf(CDATA_CLOSE + PARAM_CLOSE, vAt);
                if (end < 0) end = block.indexOf(CDATA_CLOSE, vAt);
                if (end < 0) break;
            }
            int close = block.indexOf(PARAM_CLOSE, end);
            if (close < 0) break;
            String value =
                    end == vAt
                            ? block.substring(vAt, close)
                            : block.substring(vAt + CDATA_OPEN.length(), end);
            if (!key.isEmpty()) args.put(key, value);
            p = block.indexOf("<param", close);
        }
        return List.of(new Content.ToolCall("", name, args));
    }
}

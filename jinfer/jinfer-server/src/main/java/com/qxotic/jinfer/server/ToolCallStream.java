package com.qxotic.jinfer.server;

import com.qxotic.jinfer.chat.ToolCallSyntax;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.function.Consumer;

/**
 * Tool calls put on the wire while the model still writes them: the call's name as soon as it is
 * known, then its arguments in fragments that join to one JSON object. A client sees a long call
 * progress where it saw minutes of silence.
 *
 * <p>It reads one call syntax, {@code <function=NAME><parameter=KEY>VALUE</parameter>...}, as
 * {@link ToolCallSyntax#parseFunctionXml} does. A call in any other syntax, and every call after
 * it, is left to arrive whole with the finished reply.
 *
 * <p>A value streams when its tool declares the parameter a {@code string} (JSON-escaped as
 * written) or an {@code array}/{@code object} (raw JSON once its opening bracket/brace arrives).
 * Scalars and undeclared parameters wait for their closing tag. What is sent cannot be taken back:
 * a call cut short leaves its JSON unclosed rather than fabricating valid arguments.
 */
final class ToolCallStream {
    private static final String OPEN = "<function=";
    private static final String PARAMETER = "<parameter=";
    private static final String CLOSE = "</parameter>";
    private static final String END = "</function>";

    private enum Phase {
        NAME,
        PARAMETERS,
        STRING,
        JSON,
        HELD,
        DONE
    }

    private enum ParamKind {
        STRING,
        ARRAY,
        OBJECT,
        STRUCTURE // admits both array and object (neither string)
    }

    private final Map<String, Map<String, ParamKind>> streamedTypes; // per tool
    private final Consumer<Map<String, Object>> emit; // one entry of a delta's tool_calls
    private final StringBuilder text = new StringBuilder(); // of this call, not yet consumed
    private final StringBuilder arguments = new StringBuilder(); // translated, not yet sent
    private int index = -1; // the engine's, of the call being read
    private int streamed;
    private boolean whole; // met a call this cannot read
    private Phase phase = Phase.DONE;
    private Map<String, ParamKind> paramTypes;
    private final Set<String> keys = new HashSet<>(); // sent for this call
    private String key; // null: a parameter that is not sent
    private ParamKind paramKind;
    private int jsonDepth;
    private boolean jsonInString;
    private boolean jsonEscaped;
    private boolean valueStart; // the value's framing newline or opening delimiter is still ahead

    ToolCallStream(Map<String, Object> request, Consumer<Map<String, Object>> emit) {
        this.streamedTypes = parameterKinds(request);
        this.emit = emit;
    }

    /** How many calls went out, the first of the reply's: the rest are still owed whole. */
    int streamed() {
        return streamed;
    }

    /** The next text of the engine's call {@code call}. */
    void accept(String fragment, int call) {
        if (whole) return;
        if (call != index) {
            finish();
            index = call;
            phase = Phase.NAME;
        }
        text.append(fragment);
        while (step()) {}
        flush();
    }

    /** Closes a completed call. */
    void finish() {
        finish(true);
    }

    /** Finishes the call being read; leaves JSON unclosed when cut short ({@code !complete}). */
    void finish(boolean complete) {
        boolean unclosedJson = phase == Phase.JSON && !valueStart;
        if (phase == Phase.STRING) {
            arguments.append(escaped(text.toString()));
            if (complete) arguments.append('"');
        } else if (unclosedJson) {
            arguments.append(text);
        }
        if (complete && phase != Phase.DONE && phase != Phase.NAME && !unclosedJson)
            arguments.append('}');
        phase = Phase.DONE;
        text.setLength(0);
        flush();
    }

    private boolean step() {
        return switch (phase) {
            case NAME -> name();
            case PARAMETERS -> parameter();
            case STRING -> string();
            case JSON -> json();
            case HELD -> held();
            case DONE -> false;
        };
    }

    private boolean name() {
        int start = 0;
        while (start < text.length() && Character.isWhitespace(text.charAt(start))) start++;
        String head = text.substring(start);
        if (head.length() < OPEN.length() ? !OPEN.startsWith(head) : !head.startsWith(OPEN)) {
            return unreadable();
        }
        int end = head.indexOf('>');
        if (end < 0) return false;
        String name = head.substring(OPEN.length(), end).strip();
        if (name.isEmpty()) return unreadable();
        text.delete(0, start + end + 1);
        paramTypes = streamedTypes.getOrDefault(name, Map.of());
        keys.clear();
        phase = Phase.PARAMETERS;
        // the object opens here, so the first event already carries arguments: clients report
        // a call from its first argument text
        emit.accept(
                JsonCodec.object(
                        "index",
                        streamed++,
                        "id",
                        "call_" + UUID.randomUUID(),
                        "type",
                        "function",
                        "function",
                        JsonCodec.object("name", name, "arguments", "{")));
        return true;
    }

    private boolean unreadable() {
        whole = true;
        phase = Phase.DONE;
        text.setLength(0);
        return false;
    }

    private boolean parameter() {
        int end = text.indexOf(END);
        int open = text.indexOf(PARAMETER);
        if (end >= 0 && (open < 0 || end < open)) {
            finish();
            return false;
        }
        if (open < 0) return false;
        int keyEnd = text.indexOf(">", open);
        if (keyEnd < 0) return false;
        key = text.substring(open + PARAMETER.length(), keyEnd).strip();
        text.delete(0, keyEnd + 1);
        // no name, as the parser drops it, or a name already sent: the first one stands, since
        // it cannot be taken back and an object naming a key twice is refused by strict readers
        if (key.isEmpty() || keys.contains(key)) key = null;
        ParamKind kind = key == null ? null : paramTypes.get(key);
        if (kind == ParamKind.STRING) {
            key();
            arguments.append('"');
            valueStart = true;
            phase = Phase.STRING;
        } else if (kind != null) {
            paramKind = kind;
            valueStart = true;
            phase = Phase.JSON;
        } else {
            phase = Phase.HELD;
        }
        return true;
    }

    /** A string value goes out as it comes, less the tail that may yet be its closing frame. */
    private boolean string() {
        if (valueStart) {
            if (text.isEmpty()) return false;
            if (text.charAt(0) == '\n') text.deleteCharAt(0);
            valueStart = false;
        }
        int close = text.indexOf(CLOSE);
        if (close >= 0) {
            int end = close > 0 && text.charAt(close - 1) == '\n' ? close - 1 : close;
            arguments.append(escaped(text.substring(0, end))).append('"');
            text.delete(0, close + CLOSE.length());
            phase = Phase.PARAMETERS;
            return true;
        }
        int safe = text.length() - frameTail();
        arguments.append(escaped(text.substring(0, safe)));
        text.delete(0, safe);
        return false;
    }

    /** The length of the text's longest suffix that could begin {@code \n</parameter>}. */
    private int frameTail() {
        for (int n = Math.min(text.length(), CLOSE.length() + 1); n > 0; n--) {
            String tail = text.substring(text.length() - n);
            if (("\n" + CLOSE).startsWith(tail) || CLOSE.startsWith(tail)) return n;
        }
        return 0;
    }

    /**
     * A declared array or object value streams verbatim once its opening delimiter arrives,
     * stopping as soon as its brackets balance; any other leading value (e.g. {@code null}/{@code
     * None}) falls back to {@link #held}.
     */
    // shortcut: assumes XML models emit JSON (tojson) rather than Python repr for array/object
    private boolean json() {
        if (valueStart) {
            int start = 0;
            while (start < text.length() && Character.isWhitespace(text.charAt(start))) start++;
            if (start == text.length()) return false;
            char first = text.charAt(start);
            boolean matches =
                    (paramKind == ParamKind.ARRAY && first == '[')
                            || (paramKind == ParamKind.OBJECT && first == '{')
                            || (paramKind == ParamKind.STRUCTURE && (first == '[' || first == '{'));
            if (!matches) {
                phase = Phase.HELD;
                return true;
            }
            text.delete(0, start);
            key();
            valueStart = false;
            jsonDepth = 0;
            jsonInString = false;
            jsonEscaped = false;
        }
        int limit = text.length() - frameTail();
        int i = 0;
        while (i < text.length()) {
            if (!jsonInString) {
                if (text.charAt(i) == '<' && text.indexOf(CLOSE, i) == i) {
                    int end = i > 0 && text.charAt(i - 1) == '\n' ? i - 1 : i;
                    arguments.append(text, 0, end);
                    text.delete(0, i + CLOSE.length());
                    phase = Phase.PARAMETERS;
                    return true;
                }
                if (i >= limit) break;
            }
            char ch = text.charAt(i++);
            if (jsonInString) {
                if (jsonEscaped) jsonEscaped = false;
                else if (ch == '\\') jsonEscaped = true;
                else if (ch == '"') jsonInString = false;
            } else if (ch == '"') {
                jsonInString = true;
            } else if (ch == '[' || ch == '{') {
                jsonDepth++;
            } else if (ch == ']' || ch == '}') {
                jsonDepth--;
                if (jsonDepth == 0) {
                    arguments.append(text, 0, i);
                    text.delete(0, i);
                    phase = Phase.PARAMETERS;
                    return true;
                }
            }
        }
        if (i > 0) {
            arguments.append(text, 0, i);
            text.delete(0, i);
        }
        return false;
    }

    /** Any other value is typed once whole, by the parser that reads the finished call. */
    private boolean held() {
        int close = text.indexOf(CLOSE);
        if (close < 0) return false;
        if (key != null) {
            Object value = ToolCallSyntax.parseFunctionXmlValue(text.substring(0, close));
            key();
            arguments.append(JsonCodec.stringify(value));
        }
        text.delete(0, close + CLOSE.length());
        phase = Phase.PARAMETERS;
        return true;
    }

    private void key() {
        arguments.append(keys.isEmpty() ? "" : ",").append(JsonCodec.stringify(key)).append(':');
        keys.add(key);
    }

    private void flush() {
        if (arguments.isEmpty()) return;
        emit.accept(
                JsonCodec.object(
                        "index",
                        streamed - 1,
                        "function",
                        JsonCodec.object("arguments", arguments.toString())));
        arguments.setLength(0);
    }

    /** The inside of a JSON string. */
    private static String escaped(String value) {
        String quoted = JsonCodec.stringify(value);
        return quoted.substring(1, quoted.length() - 1);
    }

    private static Map<String, Map<String, ParamKind>> parameterKinds(Map<String, Object> request) {
        Map<String, Map<String, ParamKind>> out = new HashMap<>();
        if (!(request.get("tools") instanceof List<?> tools)) return out;
        for (Object tool : tools) {
            if (!(tool instanceof Map<?, ?> definition)
                    || !(definition.get("function") instanceof Map<?, ?> function)
                    || !(function.get("name") instanceof String name)
                    || !(function.get("parameters") instanceof Map<?, ?> parameters)
                    || !(parameters.get("properties") instanceof Map<?, ?> properties)) continue;
            Map<String, ParamKind> kinds = new HashMap<>();
            properties.forEach(
                    (key, schema) -> {
                        if (!(schema instanceof Map<?, ?> s)) return;
                        Object type = s.get("type");
                        if ("string".equals(type)) {
                            kinds.put(String.valueOf(key), ParamKind.STRING);
                        } else if (!admitsType(s, "string")) {
                            boolean arr = admitsType(s, "array"), obj = admitsType(s, "object");
                            if (arr && obj) kinds.put(String.valueOf(key), ParamKind.STRUCTURE);
                            else if (arr) kinds.put(String.valueOf(key), ParamKind.ARRAY);
                            else if (obj) kinds.put(String.valueOf(key), ParamKind.OBJECT);
                        }
                    });
            out.put(name, kinds);
        }
        return out;
    }

    private static boolean admitsType(Map<?, ?> schema, String want) {
        Object type = schema.get("type");
        if (want.equals(type)) return true;
        if (type instanceof List<?> types && types.contains(want)) return true;
        for (String comb : List.of("anyOf", "oneOf")) {
            if (schema.get(comb) instanceof List<?> variants) {
                for (Object variant : variants) {
                    if (variant instanceof Map<?, ?> vm && admitsType(vm, want)) return true;
                }
            }
        }
        return false;
    }
}

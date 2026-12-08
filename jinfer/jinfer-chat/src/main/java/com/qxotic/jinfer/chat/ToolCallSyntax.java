package com.qxotic.jinfer.chat;

import com.qxotic.format.json.Json;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Parses the payload inside a claimed tool-call span into structured {@link Content.ToolCall}s:
 * JSON envelopes, Qwen/Nemotron's XML function form, Ling/Bailing's tagged argument form, and
 * LFM2's pythonic call list.
 *
 * <p>Only the payload text is parsed here; the span boundaries are the reply language's job and are
 * decided on token ids, so this never has to guard against content faking a marker. A payload that
 * matches no supported grammar yields an empty list - the walk drops the call without ending the
 * reply.
 */
public final class ToolCallSyntax {

    /**
     * Format-instructions block emitted after XML function tool declarations, shared verbatim by
     * Qwen 3.5 and Nemotron-H templates.
     */
    public static final String XML_TOOL_INSTRUCTIONS =
            "\n\n"
                + "If you choose to call a function ONLY reply in the following format with NO"
                + " suffix:\n\n"
                + "<tool_call>\n"
                + "<function=example_function_name>\n"
                + "<parameter=example_parameter_1>\n"
                + "value_1\n"
                + "</parameter>\n"
                + "<parameter=example_parameter_2>\n"
                + "This is the value for the second parameter\n"
                + "that can span\n"
                + "multiple lines\n"
                + "</parameter>\n"
                + "</function>\n"
                + "</tool_call>\n\n"
                + "<IMPORTANT>\n"
                + "Reminder:\n"
                + "- Function calls MUST follow the specified format: an inner"
                + " <function=...></function> block must be nested within <tool_call></tool_call>"
                + " XML tags\n"
                + "- Required parameters MUST be specified\n"
                + "- You may provide optional reasoning for your function call in natural language"
                + " BEFORE the function call, but NOT after\n"
                + "- If there is no function call available, answer the question like normal with"
                + " your current knowledge and do not tell the user about function calls\n"
                + "</IMPORTANT>";

    private ToolCallSyntax() {}

    /** Validates that messages only contain text plus role-appropriate tool/reasoning parts. */
    public static void requireTextToolShapes(List<Message> msgs) {
        for (Message m : msgs) {
            boolean assistant = m.role().equals(Role.ASSISTANT);
            boolean tool = m.role().equals(Role.TOOL);
            for (Content part : m.content()) {
                boolean ok =
                        part instanceof Content.Text
                                || (assistant
                                        && (part instanceof Content.ToolCall
                                                || part instanceof Content.Reasoning))
                                || (tool && part instanceof Content.ToolResult);
                if (!ok) {
                    throw new UnsupportedConversation(
                            m.role().name() + " turn: " + part.getClass().getSimpleName());
                }
            }
        }
    }

    /** Python {@code s.lstrip('\n')}. */
    public static String stripLeadingNewlines(String s) {
        int i = 0;
        while (i < s.length() && s.charAt(i) == '\n') i++;
        return s.substring(i);
    }

    /** Python {@code s.rstrip('\n')}. */
    public static String stripTrailingNewlines(String s) {
        int end = s.length();
        while (end > 0 && s.charAt(end - 1) == '\n') end--;
        return s.substring(0, end);
    }

    /** Python {@code s.strip('\n')}. */
    public static String stripNewlines(String s) {
        int end = s.length();
        while (end > 0 && s.charAt(end - 1) == '\n') end--;
        int start = 0;
        while (start < end && s.charAt(start) == '\n') start++;
        return s.substring(start, end);
    }

    /** Last index of {@code role} in {@code msgs}, or {@code -1}. */
    public static int lastIndexOfRole(List<Message> msgs, Role role) {
        for (int i = msgs.size() - 1; i >= 0; i--) {
            if (msgs.get(i).role().equals(role)) return i;
        }
        return -1;
    }

    /**
     * Parse one span's content as a JSON call envelope: a single {@code {name, arguments}} object
     * or an array of them. {@code id} on each call is blank - the caller assigns one if the wire
     * needs it.
     */
    public static List<Content.ToolCall> parseBlock(String content) {
        String c = content.strip();
        if (c.isEmpty() || !(c.startsWith("{") || c.startsWith("["))) {
            return List.of();
        }
        try {
            // JsonCodec, not raw Json: argument types must be the engine's value model
            // (double decimals, Java null) on EVERY family's wire
            return fromJson(parseLenient(c));
        } catch (RuntimeException notJson) {
            return List.of();
        }
    }

    /**
     * Strict first, then one salvage pass with trailing commas removed: small models emit {@code
     * {"city": "Paris",}} often enough that langchain4j's own tool layer strips them too - a
     * strict-only parse DROPS the whole call here, silently.
     */
    private static Object parseLenient(String text) {
        try {
            return JsonCodec.parse(text);
        } catch (RuntimeException strict) {
            return JsonCodec.parse(stripTrailingCommas(text));
        }
    }

    /** Commas immediately before a closing brace/bracket, removed outside string literals. */
    static String stripTrailingCommas(String json) {
        StringBuilder out = new StringBuilder(json.length());
        boolean inString = false, escaped = false;
        for (int i = 0; i < json.length(); i++) {
            char ch = json.charAt(i);
            if (inString) {
                out.append(ch);
                if (escaped) escaped = false;
                else if (ch == '\\') escaped = true;
                else if (ch == '"') inString = false;
            } else if (ch == '"') {
                inString = true;
                out.append(ch);
            } else if (ch == ',') {
                int next = i + 1;
                while (next < json.length() && Character.isWhitespace(json.charAt(next))) next++;
                if (next < json.length()
                        && (json.charAt(next) == '}' || json.charAt(next) == ']')) {
                    continue; // trailing comma: drop
                }
                out.append(ch);
            } else {
                out.append(ch);
            }
        }
        return out.toString();
    }

    /**
     * Parse one XML-function span, {@code <function=NAME><parameter=K>\nV\n</parameter>...
     * </function>} - the form Qwen 3.5 and Nemotron emit between their trusted {@code <tool_call>}
     * / {@code </tool_call>} ids (one function per span; both templates emit one span per call). A
     * parameter value is the template's {@code tojson}-for-objects / raw-string-otherwise, so it
     * parses as JSON when it is valid JSON (numbers, objects, arrays, booleans) and stays a plain
     * string otherwise (an unquoted word like {@code Paris} is not valid JSON).
     *
     * <p>The templates print each value framed as {@code >\n} + value + {@code \n</parameter>}; the
     * model is not held to that, so each newline of the frame is optional and everything between is
     * the value verbatim. Like every parser here this never throws: the text is the model's, and a
     * malformed span is a dropped call, not a dead generation.
     */
    public static List<Content.ToolCall> parseFunctionXml(String block) {
        int fn = block.indexOf("<function=");
        if (fn < 0) return List.of();
        int nameEnd = block.indexOf('>', fn);
        if (nameEnd < 0) return List.of();
        String name = block.substring(fn + "<function=".length(), nameEnd).strip();
        if (name.isEmpty()) return List.of();

        Map<String, Object> arguments = new LinkedHashMap<>();
        for (int at = nameEnd + 1; ; ) {
            int fnClose = block.indexOf("</function>", at);
            int p = block.indexOf("<parameter=", at);
            if (p < 0 || (fnClose >= 0 && fnClose < p)) break;
            int keyEnd = block.indexOf('>', p);
            if (keyEnd < 0) break;
            String key = block.substring(p + "<parameter=".length(), keyEnd).strip();
            int close = block.indexOf("</parameter>", keyEnd);
            if (close < 0) break;
            if (!key.isEmpty()) arguments.put(key, typedValue(unframed(block, keyEnd + 1, close)));
            at = close + "</parameter>".length();
        }
        return List.of(new Content.ToolCall("", name, arguments));
    }

    /** One XML parameter value, unframed and typed as {@link #parseFunctionXml} types it. */
    public static Object parseFunctionXmlValue(String raw) {
        return typedValue(unframed(raw, 0, raw.length()));
    }

    /**
     * Parse Ling/Bailing's tagged form: {@code NAME<arg_key>K</arg_key><arg_value>V</arg_value>}.
     * Inter-tag whitespace is ignored; values keep their JSON type when the model rendered one.
     */
    public static List<Content.ToolCall> parseTaggedXml(String block) {
        String text = block.strip();
        int firstArg = text.indexOf("<arg_key>");
        int line = text.indexOf('\n');
        int nameEnd = firstArg < 0 ? text.length() : firstArg;
        if (line >= 0) nameEnd = Math.min(nameEnd, line);
        String name = text.substring(0, nameEnd).strip();
        if (name.isEmpty()) return List.of();

        Map<String, Object> arguments = new LinkedHashMap<>();
        for (int at = skipWhitespace(text, nameEnd); at < text.length(); ) {
            if (!text.startsWith("<arg_key>", at)) return List.of();
            int keyStart = at + "<arg_key>".length();
            int keyEnd = text.indexOf("</arg_key>", keyStart);
            if (keyEnd < 0) return List.of();
            String key = text.substring(keyStart, keyEnd).strip();
            if (key.isEmpty()) return List.of();
            at = skipWhitespace(text, keyEnd + "</arg_key>".length());
            if (!text.startsWith("<arg_value>", at)) return List.of();
            int valueStart = at + "<arg_value>".length();
            int valueEnd = text.indexOf("</arg_value>", valueStart);
            if (valueEnd < 0) return List.of();
            arguments.put(key, typedValue(text.substring(valueStart, valueEnd).strip()));
            at = skipWhitespace(text, valueEnd + "</arg_value>".length());
        }
        return List.of(new Content.ToolCall("", name, arguments));
    }

    private static int skipWhitespace(String text, int at) {
        while (at < text.length() && Character.isWhitespace(text.charAt(at))) at++;
        return at;
    }

    /** {@code text[start, end)} minus one leading and one trailing newline, each if present. */
    private static String unframed(String text, int start, int end) {
        if (start < end && text.charAt(start) == '\n') start++;
        if (start < end && text.charAt(end - 1) == '\n') end--;
        return text.substring(start, end);
    }

    /**
     * A parameter value as its JSON type when it is valid JSON, else the raw string - with the
     * Python spellings the templates PRINT ({@code x | string} renders {@code True}/{@code
     * False}/{@code None}) typed back, so booleans round-trip instead of arriving as "True".
     */
    private static Object typedValue(String value) {
        switch (value) {
            case "True" -> {
                return Boolean.TRUE;
            }
            case "False" -> {
                return Boolean.FALSE;
            }
            case "None" -> {
                return null;
            }
            default -> {}
        }
        try {
            return JsonCodec.parse(value);
        } catch (RuntimeException notJson) {
            return value;
        }
    }

    /**
     * A JSON object payload as the engine's value model (Mistral's {@code [ARGS]} body), or null
     * when the text does not parse as a JSON object.
     */
    public static Map<String, Object> parseObject(String text) {
        try {
            if (parseLenient(text) instanceof Map<?, ?> parsed) {
                Map<String, Object> out = new LinkedHashMap<>();
                for (Map.Entry<?, ?> e : parsed.entrySet()) {
                    out.put(String.valueOf(e.getKey()), e.getValue());
                }
                return out;
            }
        } catch (RuntimeException malformed) {
            // not a JSON object: no call
        }
        return null;
    }

    /**
     * The tool's inner {@code function} object from its definition envelope ({@code {"type":
     * "function","function":{...}}}), lenient when the definition IS already that object.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> functionObject(Tool tool) {
        Map<String, Object> definition = tool.definition();
        return definition.get("function") instanceof Map<?, ?> fn
                ? (Map<String, Object>) fn
                : definition;
    }

    /**
     * A template value as Jinja renders it: {@code tojson} for maps and lists, {@code |string}
     * otherwise (Python spellings: {@code True}/{@code False}/{@code None}).
     */
    public static String jinjaValue(Object v) {
        if (v instanceof Map || v instanceof List) return jinjaJson(v);
        if (v instanceof Boolean b) return b ? "True" : "False";
        if (v == null) return "None";
        return String.valueOf(v);
    }

    /**
     * Serialize a parsed JSON value exactly as Jinja's {@code tojson} filter does: {@code ", "} and
     * {@code ": "} separators, map insertion order preserved, JSON booleans/null (lowercase). This
     * is the canonical form a model was trained on, so both the tool-definition JSON and
     * object-valued call arguments must go through it to stay byte-exact with the model's template.
     */
    public static String jinjaJson(Object value) {
        StringBuilder sb = new StringBuilder();
        writeJinja(sb, value);
        return sb.toString();
    }

    private static void writeJinja(StringBuilder sb, Object v) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof String s) {
            sb.append(Json.stringify(s));
        } else if (v instanceof Boolean b) {
            sb.append(b.booleanValue());
        } else if (v instanceof Map<?, ?> m) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (!first) sb.append(", ");
                first = false;
                sb.append(Json.stringify(String.valueOf(e.getKey()))).append(": ");
                writeJinja(sb, e.getValue());
            }
            sb.append('}');
        } else if (v instanceof List<?> l) {
            sb.append('[');
            for (int i = 0; i < l.size(); i++) {
                if (i > 0) sb.append(", ");
                writeJinja(sb, l.get(i));
            }
            sb.append(']');
        } else {
            sb.append(v); // numbers
        }
    }

    /** A JSON tool-call payload: a single {@code {name,arguments}} object or an array of them. */
    private static List<Content.ToolCall> fromJson(Object parsed) {
        List<?> list = parsed instanceof List<?> l ? l : List.of(parsed);
        List<Content.ToolCall> calls = new ArrayList<>();
        for (Object value : list) {
            if (!(value instanceof Map<?, ?> m)) continue;
            Object name = m.get("name");
            Object args = m.containsKey("arguments") ? m.get("arguments") : m.get("parameters");
            if (!(name instanceof String) && "function".equals(m.get("type"))) {
                Object function = m.get("function");
                if (function instanceof String) {
                    name = function;
                } else if (function instanceof Map<?, ?> fn) {
                    name = fn.get("name");
                    args = fn.containsKey("arguments") ? fn.get("arguments") : fn.get("parameters");
                }
            }
            if (!(name instanceof String n) || n.isEmpty()) continue;
            calls.add(new Content.ToolCall("", n, asArguments(args)));
        }
        return calls;
    }

    /** Coerce a JSON arguments value (object, or a JSON string holding an object) to a map. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> asArguments(Object args) {
        if (args instanceof Map<?, ?> m) return (Map<String, Object>) m;
        if (args instanceof String s && !s.isBlank()) {
            try {
                if (JsonCodec.parse(s) instanceof Map<?, ?> m) return (Map<String, Object>) m;
            } catch (RuntimeException notJson) {
                // a plain string argument value - keep it under a conventional key
            }
            return Map.of("value", s);
        }
        return Map.of();
    }

    /**
     * LFM2's pythonic call list, {@code [name(key=value, ...), ...]} with Python literal values;
     * empty when the text is not one.
     */
    public static List<Content.ToolCall> parsePythonCalls(String text) {
        try {
            return new Python(text).parse();
        } catch (RuntimeException notPython) {
            return List.of();
        }
    }

    /**
     * {@code reply} with each call's string arguments typed against the offered tools, as
     * llama.cpp's schema-driven parsers type them: a value whose declared type is not {@code
     * string} becomes the JSON or Python literal it spells ({@code 3}, {@code True}, {@code
     * [{'name': 'Ada'}]}). XML wires (MiniCPM5's {@code <param>}) carry every value as text, and
     * the model writes structure in the Python repr its training template printed. A declared
     * string, an undeclared argument, or text that parses as neither stays exactly as written.
     */
    static Message typedArguments(Message reply, List<Tool> tools) {
        if (tools.isEmpty()
                || reply.content().stream().noneMatch(Content.ToolCall.class::isInstance))
            return reply;
        List<Content> content = new ArrayList<>(reply.content().size());
        for (Content part : reply.content()) {
            if (!(part instanceof Content.ToolCall call)) {
                content.add(part);
                continue;
            }
            Map<?, ?> declared = declaredProperties(tools, call.name());
            Map<String, Object> arguments = new LinkedHashMap<>(call.arguments());
            arguments.replaceAll(
                    (key, value) -> {
                        Object schema = declared.get(key);
                        if (value instanceof String text && !declaresString(schema)) {
                            return literal(text);
                        }
                        // shortcut: non-streaming XML JSON-object-as-string compacts whitespace,
                        // upgrade by deferring typing until schema is known
                        if (value != null
                                && !(value instanceof String)
                                && declaresOnlyString(schema)) {
                            return JsonCodec.stringify(value);
                        }
                        return value;
                    });
            content.add(new Content.ToolCall(call.id(), call.name(), arguments));
        }
        return new Message(reply.role(), content, reply.verbatim());
    }

    /** The {@code properties} of {@code name}'s parameter schema, or empty when undeclared. */
    private static Map<?, ?> declaredProperties(List<Tool> tools, String name) {
        for (Tool tool : tools) {
            if (!tool.name().equals(name)) continue;
            Map<String, Object> function = functionObject(tool);
            if (function.get("parameters") instanceof Map<?, ?> parameters
                    && parameters.get("properties") instanceof Map<?, ?> properties)
                return properties;
        }
        return Map.of();
    }

    /** Whether the schema declares strictly {@code "string"} (not a union or untyped). */
    private static boolean declaresOnlyString(Object schema) {
        return schema instanceof Map<?, ?> map && "string".equals(map.get("type"));
    }

    /**
     * Whether the schema admits a string: no declared type, {@code "string"}, or a union with it.
     */
    private static boolean declaresString(Object schema) {
        if (!(schema instanceof Map<?, ?> map)) return true;
        Object type = map.get("type");
        if (type instanceof String name) return name.equals("string");
        if (type instanceof List<?> names) return names.contains("string");
        return true;
    }

    /** {@code text} as the JSON, else Python, literal it spells; the text itself when neither. */
    private static Object literal(String text) {
        String value = text.strip();
        try {
            return JsonCodec.parse(value);
        } catch (RuntimeException notJson) {
            try {
                return new Python(value).parseLiteral();
            } catch (RuntimeException notPython) {
                return text;
            }
        }
    }

    private static final class Python {
        private final String text;
        private int at;

        Python(String text) {
            this.text = text;
        }

        List<Content.ToolCall> parse() {
            List<Content.ToolCall> calls = calls();
            whitespace();
            if (at != text.length()) throw error("end of input");
            return calls;
        }

        Object parseLiteral() {
            Object value = literal();
            whitespace();
            if (at != text.length()) throw error("end of input");
            return value;
        }

        private List<Content.ToolCall> calls() {
            List<Content.ToolCall> out = new ArrayList<>();
            whitespace();
            if (peek() != '[') {
                out.add(call());
                return out;
            }
            at++;
            whitespace();
            if (peek() == ']') {
                at++;
                return out;
            }
            while (true) {
                out.add(call());
                whitespace();
                char next = next();
                if (next == ']') return out;
                if (next != ',') throw error("',' or ']'");
            }
        }

        private Content.ToolCall call() {
            String name = identifier();
            whitespace();
            if (next() != '(') throw error("'('");
            Map<String, Object> arguments = new LinkedHashMap<>();
            whitespace();
            if (peek() == ')') {
                at++;
                return new Content.ToolCall("", name, arguments);
            }
            while (true) {
                whitespace();
                String key = identifier();
                whitespace();
                if (peek() == '=') {
                    at++;
                    if (arguments.containsKey(key)) throw error("unique argument name");
                    arguments.put(key, literal());
                } else {
                    throw error("keyword argument");
                }
                whitespace();
                char next = next();
                if (next == ')') return new Content.ToolCall("", name, arguments);
                if (next != ',') throw error("',' or ')'");
            }
        }

        private Object literal() {
            whitespace();
            char next = peek();
            if (next == '\'' || next == '"') return string();
            if (next == '[') return sequence('[', ']');
            if (next == '(') return sequence('(', ')');
            if (next == '{') return dictionary();
            if (next == '+' || next == '-' || next == '.' || Character.isDigit(next))
                return number();
            return switch (identifier()) {
                case "True", "true" -> Boolean.TRUE;
                case "False", "false" -> Boolean.FALSE;
                case "None", "null" -> null;
                default -> throw error("literal");
            };
        }

        private String string() {
            char quote = next();
            StringBuilder out = new StringBuilder();
            while (at < text.length()) {
                char next = text.charAt(at++);
                if (next == quote) {
                    if (closesString()) return out.toString();
                    out.append(next);
                } else if (next == '\\' && at < text.length()) {
                    char escaped = text.charAt(at++);
                    int digits = escaped == 'u' ? 4 : escaped == 'x' ? 2 : 0;
                    if (digits > 0 && at + digits <= text.length()) {
                        out.append((char) Integer.parseInt(text.substring(at, at + digits), 16));
                        at += digits;
                        continue;
                    }
                    out.append(
                            switch (escaped) {
                                case 'n' -> '\n';
                                case 'r' -> '\r';
                                case 't' -> '\t';
                                case '0' -> '\0';
                                default -> escaped;
                            });
                } else {
                    out.append(next);
                }
            }
            throw error("closing quote");
        }

        private boolean closesString() {
            int next = at;
            while (next < text.length() && Character.isWhitespace(text.charAt(next))) next++;
            return next == text.length() || ",)]}:".indexOf(text.charAt(next)) >= 0;
        }

        private Number number() {
            int from = at;
            if (peek() == '+' || peek() == '-') at++;
            boolean decimal = false;
            while (at < text.length()) {
                char next = text.charAt(at);
                if (Character.isDigit(next)) {
                    at++;
                } else if (next == '.' || next == 'e' || next == 'E') {
                    decimal = true;
                    at++;
                } else if ((next == '+' || next == '-')
                        && at > from
                        && (text.charAt(at - 1) == 'e' || text.charAt(at - 1) == 'E')) {
                    at++;
                } else {
                    break;
                }
            }
            String value = text.substring(from, at);
            if (decimal) {
                double parsed = Double.parseDouble(value);
                if (!Double.isFinite(parsed)) throw error("finite number");
                return parsed;
            }
            // Python ints are unbounded: beyond long range, a BigInteger as JsonCodec yields
            BigInteger integer = new BigInteger(value);
            return integer.bitLength() < Long.SIZE ? (Number) integer.longValue() : integer;
        }

        private List<Object> sequence(char open, char close) {
            if (next() != open) throw error("'" + open + "'");
            List<Object> out = new ArrayList<>();
            whitespace();
            if (peek() == close) {
                at++;
                return out;
            }
            while (true) {
                out.add(literal());
                whitespace();
                char next = next();
                if (next == close) return out;
                if (next != ',') throw error("',' or '" + close + "'");
                whitespace();
                if (peek() == close) {
                    at++;
                    return out;
                }
            }
        }

        private Map<String, Object> dictionary() {
            if (next() != '{') throw error("'{'");
            Map<String, Object> out = new LinkedHashMap<>();
            whitespace();
            if (peek() == '}') {
                at++;
                return out;
            }
            while (true) {
                Object key = literal();
                whitespace();
                if (next() != ':') throw error("':'");
                out.put(String.valueOf(key), literal());
                whitespace();
                char next = next();
                if (next == '}') return out;
                if (next != ',') throw error("',' or '}'");
                whitespace();
                if (peek() == '}') {
                    at++;
                    return out;
                }
            }
        }

        private String identifier() {
            whitespace();
            int from = at;
            while (at < text.length()) {
                char next = text.charAt(at);
                if (!Character.isLetterOrDigit(next) && next != '_' && next != '.') break;
                at++;
            }
            if (from == at) throw error("identifier");
            return text.substring(from, at);
        }

        private void whitespace() {
            while (at < text.length() && Character.isWhitespace(text.charAt(at))) at++;
        }

        private char peek() {
            return at < text.length() ? text.charAt(at) : '\0';
        }

        private char next() {
            if (at == text.length()) throw error("more input");
            return text.charAt(at++);
        }

        private IllegalArgumentException error(String expected) {
            return new IllegalArgumentException(
                    "expected " + expected + " at offset " + at + " in: " + text);
        }
    }
}

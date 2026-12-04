package com.qxotic.jinfer.jinja;

import com.qxotic.format.json.Json;
import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.time.format.TextStyle;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.DoubleBinaryOperator;
import java.util.function.LongBinaryOperator;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Minimal Jinja template renderer for LLM chat templates. {@link #template(String)} compiles the
 * source once; the returned {@link CompiledTemplate} renders it against a variable context as many
 * times as needed.
 *
 * <pre>{@code
 * CompiledTemplate template = JinjaRenderer.template(chatTemplateSource);
 * String prompt = template.render(Map.of(
 *         "messages", List.of(Map.of("role", "user", "content", "Hello!")),
 *         "add_generation_prompt", true));
 * }</pre>
 *
 * <p>Two-phase architecture (lexer then parser, like llama.cpp's jinja/): tokenize the template
 * into a flat token stream, parse the stream into an AST, then execute the AST against the variable
 * context. The AST and parser are internal; callers only see a render-only template.
 */
public final class JinjaRenderer {

    // ── Value system ──────────────────────────────────────────────

    sealed interface Val {
        default boolean truthy() {
            return true;
        }

        default String asStr() {
            return toString();
        }

        default boolean isString() {
            return this instanceof Str;
        }

        default boolean isMapping() {
            return this instanceof Obj;
        }

        default boolean isSequence() {
            return this instanceof Arr;
        }

        default boolean isDefined() {
            return !(this instanceof Undef);
        }

        default boolean isNone() {
            return this instanceof None;
        }

        record Int(long v) implements Val {
            @Override
            public boolean truthy() {
                return v != 0;
            }

            @Override
            public String asStr() {
                return Long.toString(v);
            }
        }

        record Flt(double v) implements Val {
            @Override
            public boolean truthy() {
                return v != 0.0;
            }

            @Override
            public String asStr() {
                return fmtDouble(v);
            }
        }

        record Str(String v) implements Val {
            @Override
            public boolean truthy() {
                return !v.isEmpty();
            }

            @Override
            public String asStr() {
                return v;
            }
        }

        record Bool(boolean v) implements Val {
            @Override
            public boolean truthy() {
                return v;
            }

            @Override
            public String asStr() {
                return v ? "True" : "False";
            }
        }

        record Arr(List<Val> v) implements Val {
            @Override
            public boolean truthy() {
                return !v.isEmpty();
            }

            // Python/Jinja str(list): elements use repr (strings quoted)
            @Override
            public String asStr() {
                var sb = new StringBuilder("[");
                for (int i = 0; i < v.size(); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(pyRepr(v.get(i)));
                }
                return sb.append("]").toString();
            }
        }

        record Obj(LinkedHashMap<String, Val> v, boolean hasBuiltins) implements Val {
            Obj(LinkedHashMap<String, Val> v) {
                this(v, true);
            }

            @Override
            public boolean truthy() {
                return !v.isEmpty();
            }

            // Python/Jinja str(dict): {'key': <repr>, ...} - what models trained on `tools |
            // string`
            @Override
            public String asStr() {
                var sb = new StringBuilder("{");
                boolean first = true;
                for (var e : v.entrySet()) {
                    if (!first) sb.append(", ");
                    first = false;
                    sb.append('\'').append(e.getKey()).append("': ").append(pyRepr(e.getValue()));
                }
                return sb.append("}").toString();
            }

            Val get(String key) {
                Val found = v.get(key);
                if (found != null) return found;
                if (!hasBuiltins) return new Undef(key);
                Val.Obj self = this;
                return switch (key) {
                    case "items" -> new Val.Func("items", args -> items(self));
                    case "keys" ->
                            new Val.Func(
                                    "keys",
                                    args -> {
                                        var keys = new ArrayList<Val>();
                                        for (String k : self.v.keySet()) keys.add(new Val.Str(k));
                                        return new Val.Arr(keys);
                                    });
                    case "values" ->
                            new Val.Func(
                                    "values",
                                    args -> {
                                        return new Val.Arr(new ArrayList<>(self.v.values()));
                                    });
                    case "get" ->
                            new Val.Func(
                                    "get",
                                    args -> {
                                        String k = expectStr(requireArg(args, 0));
                                        Val def = args.size() > 1 ? requireArg(args, 1) : Val.NONE;
                                        Val f = self.v.get(k);
                                        return f != null ? f : def;
                                    });
                    default -> new Undef(key);
                };
            }

            void set(String key, Val val) {
                v.put(key, val);
            }

            boolean has(String key) {
                return v.containsKey(key);
            }
        }

        record Func(String name, Callable fn) implements Val {
            @Override
            public String asStr() {
                return "[function " + name + "]";
            }

            @FunctionalInterface
            interface Callable {
                Val call(List<Val> args);
            }
        }

        record None() implements Val {
            @Override
            public boolean truthy() {
                return false;
            }

            @Override
            public String asStr() {
                return "None";
            }
        }

        record Undef(String hint) implements Val {
            @Override
            public boolean truthy() {
                return false;
            }

            @Override
            public String asStr() {
                return "";
            }
        }

        static final None NONE = new None();

        static Val of(Object o) {
            return switch (o) {
                case null -> NONE;
                case Val v -> v;
                case Boolean b -> new Bool(b);
                case Integer i -> new Int(i);
                case Long l -> new Int(l);
                case Double d -> new Flt(d);
                case Float f -> new Flt(f);
                case Number n -> new Flt(n.doubleValue());
                case String s -> new Str(s);
                case Map<?, ?> m -> {
                    var obj = new LinkedHashMap<String, Val>();
                    for (var e : m.entrySet())
                        obj.put(String.valueOf(e.getKey()), of(e.getValue()));
                    yield new Obj(obj);
                }
                case List<?> l -> {
                    var arr = new ArrayList<Val>(l.size());
                    for (var item : l) arr.add(of(item));
                    yield new Arr(arr);
                }
                case Iterable<?> it -> {
                    var arr = new ArrayList<Val>();
                    for (var item : it) arr.add(of(item));
                    yield new Arr(arr);
                }
                default -> new Str(String.valueOf(o));
            };
        }
    }

    /**
     * Python {@code repr(float)}: the shortest round-tripping digits (what {@link Double#toString}
     * picks too), positional for decimal exponents -4..15 with a whole value keeping its {@code .0}
     * ({@code 4 / 2} is {@code 2.0}, {@code 0.0005} stays as written), and {@code 1e+16} / {@code
     * 1.5e-05} scientific outside them.
     */
    private static String fmtDouble(double v) {
        if (Double.isNaN(v)) return "nan";
        if (Double.isInfinite(v)) return v > 0 ? "inf" : "-inf";
        if (v == 0) return 1 / v < 0 ? "-0.0" : "0.0";
        BigDecimal d = new BigDecimal(Double.toString(Math.abs(v))).stripTrailingZeros();
        String digits = d.unscaledValue().toString();
        int exp = digits.length() - 1 - d.scale(); // the decimal exponent of the leading digit
        String sign = v < 0 ? "-" : "";
        if (exp >= -4 && exp < 16) {
            String plain = d.toPlainString();
            return sign + (plain.indexOf('.') < 0 ? plain + ".0" : plain);
        }
        String mantissa =
                digits.length() == 1 ? digits : digits.charAt(0) + "." + digits.substring(1);
        return sign
                + mantissa
                + "e"
                + (exp < 0 ? "-" : "+")
                + (Math.abs(exp) < 10 ? "0" : "")
                + Math.abs(exp);
    }

    /**
     * Python {@code repr()} of a value as used inside a list/dict's {@code str()} - strings are
     * single-quoted, True/False/None capitalized, containers recurse. (Plain top-level {@code
     * str()} does NOT quote strings; that's {@link Val#asStr()}.)
     */
    static String pyRepr(Val v) {
        return switch (v) {
            case Val.Str s -> "'" + s.v.replace("\\", "\\\\").replace("'", "\\'") + "'";
            case Val.Bool b -> b.v ? "True" : "False";
            case Val.None n -> "None";
            default -> v.asStr(); // numbers, and Arr/Obj which already render as reprs
        };
    }

    /**
     * Thrown when a template uses a construct this minimal engine does not implement. Failing
     * loudly here is deliberate: the alternative is a silently mis-rendered prompt.
     */
    static RuntimeException unsupported(String feature) {
        return new RuntimeException("[jinja] unsupported template feature: " + feature);
    }

    // ── Filters ──────────────────────────────────────────────────

    static Val applyFilter(String name, Val val, List<Val> args) {
        return applyFilter(name, val, args, Map.of());
    }

    /**
     * Keyword arguments are honored where the filter defines them ({@code tojson(indent=)}, {@code
     * default(boolean=)}) and refused elsewhere: a kwarg silently read as None would render a
     * different prompt than the template author wrote.
     */
    static Val applyFilter(String name, Val val, List<Val> args, Map<String, Val> kwargs) {
        for (String k : kwargs.keySet()) {
            boolean known =
                    switch (name) {
                        case "tojson" -> JSON_KWARGS.contains(k);
                        case "default" -> k.equals("boolean");
                        case "sort" -> k.equals("attribute") || k.equals("reverse");
                        default -> false;
                    };
            if (!known) throw unsupported("filter '" + name + "' keyword argument '" + k + "'");
        }
        return switch (name) {
            case "tojson" -> {
                Val indent = kwargs.getOrDefault("indent", args.isEmpty() ? Val.NONE : args.get(0));
                yield tojson(val, JsonStyle.of(indent, kwargs));
            }
            case "trim" -> new Val.Str(val.asStr().strip());
            case "string" -> new Val.Str(val.asStr());
            case "length" -> new Val.Int(length(val));
            case "default" -> {
                // default(value, boolean=false): with boolean, a falsy value is replaced too
                Val fallback = args.isEmpty() ? new Val.Str("") : args.get(0);
                Val bool = kwargs.getOrDefault("boolean", args.size() > 1 ? args.get(1) : Val.NONE);
                boolean replace =
                        !val.isDefined() || (!bool.isNone() && bool.truthy() && !val.truthy());
                yield replace ? fallback : val;
            }
            case "join" ->
                    new Val.Str(join(val, args.isEmpty() ? "" : expectStr(requireArg(args, 0))));
            case "split" -> split(val, expectStr(requireArg(args, 0)));
            case "upper" -> new Val.Str(val.asStr().toUpperCase(Locale.ROOT));
            case "lower" -> new Val.Str(val.asStr().toLowerCase(Locale.ROOT));
            case "startswith" ->
                    new Val.Bool(val.asStr().startsWith(expectStr(requireArg(args, 0))));
            case "endswith" -> new Val.Bool(val.asStr().endsWith(expectStr(requireArg(args, 0))));
            case "list" -> toList(val);
            case "first" -> val instanceof Val.Arr a && !a.v.isEmpty() ? a.v.getFirst() : Val.NONE;
            case "last" -> val instanceof Val.Arr a && !a.v.isEmpty() ? a.v.getLast() : Val.NONE;
            case "count" -> new Val.Int(length(val));
            case "capitalize" -> new Val.Str(capitalize(val.asStr()));
            case "replace" ->
                    new Val.Str(
                            val.asStr()
                                    .replace(
                                            expectStr(requireArg(args, 0)),
                                            expectStr(requireArg(args, 1))));
            case "selectattr" -> filterAttr(val, args, true);
            case "rejectattr" -> filterAttr(val, args, false);
            case "items" -> items(val);
            case "sort" -> sort(val, kwargs);
            case "safe" -> val; // autoescape marker: identity in this text-only engine
            case "min" -> extremum(val, true);
            case "max" -> extremum(val, false);
            case "float" -> new Val.Flt(Executor.toNum(val)); // 0.0 for no number, as in Jinja
            default -> throw unsupported("filter '" + name + "'");
        };
    }

    /** Jinja {@code min}/{@code max} over a sequence, by numeric value. */
    static Val extremum(Val v, boolean min) {
        if (!(v instanceof Val.Arr a) || a.v.isEmpty()) return Val.NONE;
        Val best = a.v.get(0);
        for (Val x : a.v) {
            if (min == (num(x) < num(best))) best = x;
        }
        return best;
    }

    private static double num(Val v) {
        return switch (v) {
            case Val.Int i -> i.v();
            case Val.Flt f -> f.v();
            default -> Double.parseDouble(v.asStr());
        };
    }

    /** Jinja 3.1 {@code items}: a mapping's (key, value) pairs; undefined renders empty. */
    static Val items(Val v) {
        if (v instanceof Val.Obj o) {
            var arr = new ArrayList<Val>();
            for (var e : o.v.entrySet()) {
                arr.add(new Val.Arr(List.of(new Val.Str(e.getKey()), e.getValue())));
            }
            return new Val.Arr(arr);
        }
        if (!v.isDefined() || v instanceof Val.None) return new Val.Arr(List.of());
        throw unsupported("items on non-mapping " + v.getClass().getSimpleName());
    }

    static long length(Val v) {
        return switch (v) {
            case Val.Str s -> s.v.length();
            case Val.Arr a -> a.v.size();
            case Val.Obj o -> o.v.size();
            default -> throw unsupported("length of " + v.asStr() + " (no len())");
        };
    }

    static String join(Val v, String sep) {
        if (v instanceof Val.Arr a) {
            var sb = new StringBuilder();
            for (int i = 0; i < a.v.size(); i++) {
                if (i > 0) sb.append(sep);
                sb.append(a.v.get(i).asStr());
            }
            return sb.toString();
        }
        return v.asStr();
    }

    static Val split(Val v, String delimiter) {
        String s = v.asStr();
        var parts = new ArrayList<Val>();
        for (String part : s.split(Pattern.quote(delimiter), -1)) parts.add(new Val.Str(part));
        return new Val.Arr(parts);
    }

    /** {@code list} filter: arrays pass through; strings explode into characters; scalars wrap. */
    static Val toList(Val v) {
        if (v instanceof Val.Arr) return v;
        if (v instanceof Val.Str s) {
            var chars = new ArrayList<Val>(s.v.length());
            for (int i = 0; i < s.v.length(); i++)
                chars.add(new Val.Str(String.valueOf(s.v.charAt(i))));
            return new Val.Arr(chars);
        }
        return new Val.Arr(new ArrayList<>(List.of(v)));
    }

    static String capitalize(String s) {
        return s.isEmpty()
                ? s
                : Character.toUpperCase(s.charAt(0)) + s.substring(1).toLowerCase(Locale.ROOT);
    }

    /**
     * {@code selectattr}/{@code rejectattr}: keep (or drop) items whose attribute passes a test.
     * Forms: {@code seq|selectattr('attr')} (truthy) and {@code seq|selectattr('attr', test, arg)}
     * (e.g. {@code 'equalto'}). Non-arrays pass through unchanged.
     */
    /**
     * Jinja's {@code sort(reverse=, attribute=)}: a new list, stably ordered by the items or by one
     * attribute of each, strings lexicographically and everything else numerically.
     */
    static Val sort(Val seq, Map<String, Val> kwargs) {
        if (!(seq instanceof Val.Arr a)) throw unsupported("filter 'sort' of " + seq.asStr());
        Val attribute = kwargs.getOrDefault("attribute", Val.NONE);
        String attr = attribute instanceof Val.None ? null : expectStr(attribute);
        Comparator<Val> order =
                (l, r) ->
                        Executor.compare(
                                attr != null && l instanceof Val.Obj o ? o.get(attr) : l,
                                attr != null && r instanceof Val.Obj o ? o.get(attr) : r);
        var out = new ArrayList<>(a.v());
        out.sort(kwargs.getOrDefault("reverse", Val.NONE).truthy() ? order.reversed() : order);
        return new Val.Arr(out);
    }

    static Val filterAttr(Val seq, List<Val> args, boolean keep) {
        if (!(seq instanceof Val.Arr a)) return seq;
        String attr = expectStr(requireArg(args, 0));
        String test = args.size() > 1 ? expectStr(args.get(1)) : null;
        Val cmp = args.size() > 2 ? args.get(2) : null;
        var out = new ArrayList<Val>();
        for (Val item : a.v()) {
            Val av = item instanceof Val.Obj o ? o.get(attr) : Val.NONE;
            boolean match = test == null ? av.truthy() : attrTest(test, av, cmp);
            if (match == keep) out.add(item);
        }
        return new Val.Arr(out);
    }

    static boolean attrTest(String test, Val v, Val cmp) {
        return switch (test) {
            case "equalto", "eq", "==" -> Executor.eq(v, cmp);
            case "ne", "!=" -> !Executor.eq(v, cmp);
            case "in" -> cmp != null && Executor.contains(cmp, v);
            default -> applyTest(test, v); // defined / none / string / number / ...
        };
    }

    private static final Set<String> JSON_KWARGS =
            Set.of("indent", "separators", "ensure_ascii", "sort_keys");

    /**
     * The {@code json.dumps} knobs the transformers {@code tojson} filter forwards. Python's
     * defaults: separators {@code (', ', ': ')} compact, {@code (',', ': ')} when indented;
     * transformers passes {@code ensure_ascii=False}, so non-ASCII stays literal unless asked.
     */
    private static final int MAX_JSON_INDENT = 64;

    private static final int MAX_JSON_INDENT_CHARS = 4096;
    private static final int MAX_RANGE_SIZE = 100_000;
    private static final int MAX_MACRO_DEPTH = 64;

    record JsonStyle(
            int indent, String itemSep, String keySep, boolean asciiOnly, boolean sortKeys) {
        static final JsonStyle COMPACT = new JsonStyle(-1, ", ", ": ", false, false);

        static JsonStyle of(Val indent, Map<String, Val> kwargs) {
            int level = indent.isNone() ? -1 : (int) Math.min(num(indent), MAX_JSON_INDENT + 1L);
            if (level > MAX_JSON_INDENT) {
                throw new IllegalArgumentException(
                        "[jinja] tojson indent exceeds maximum " + MAX_JSON_INDENT);
            }
            String itemSep = level < 0 ? ", " : ",";
            String keySep = ": ";
            if (kwargs.get("separators") instanceof Val.Arr seps && seps.v().size() == 2) {
                itemSep = seps.v().get(0).asStr();
                keySep = seps.v().get(1).asStr();
            }
            boolean ascii = kwargs.getOrDefault("ensure_ascii", Val.NONE).truthy();
            boolean sort = kwargs.getOrDefault("sort_keys", Val.NONE).truthy();
            return new JsonStyle(level, itemSep, keySep, ascii, sort);
        }
    }

    static Val tojson(Val v) {
        return tojson(v, JsonStyle.COMPACT);
    }

    static Val tojson(Val v, JsonStyle style) {
        StringBuilder sb = new StringBuilder();
        writeJson(sb, v, style, 0);
        return new Val.Str(sb.toString());
    }

    private static void writeJson(StringBuilder sb, Val v, JsonStyle style, int depth) {
        switch (v) {
            case Val.None __ -> sb.append("null");
            case Val.Bool b -> sb.append(b.v);
            case Val.Int i -> sb.append(i.v);
            case Val.Flt f -> sb.append(fmtDouble(f.v));
            case Val.Str s -> sb.append(jsonString(s.v, style));
            case Val.Arr a -> {
                sb.append('[');
                for (int i = 0; i < a.v.size(); i++) {
                    if (i > 0) sb.append(style.itemSep());
                    jsonBreak(sb, style, depth + 1);
                    writeJson(sb, a.v.get(i), style, depth + 1);
                }
                if (!a.v.isEmpty()) jsonBreak(sb, style, depth);
                sb.append(']');
            }
            case Val.Obj o -> {
                sb.append('{');
                boolean first = true;
                var keys = new ArrayList<>(o.v.keySet());
                if (style.sortKeys()) keys.sort(null);
                for (String key : keys) {
                    if (!first) sb.append(style.itemSep());
                    first = false;
                    jsonBreak(sb, style, depth + 1);
                    sb.append(jsonString(key, style));
                    sb.append(style.keySep());
                    writeJson(sb, o.v.get(key), style, depth + 1);
                }
                if (!o.v.isEmpty()) jsonBreak(sb, style, depth);
                sb.append('}');
            }
            case Val.Func f -> sb.append('"').append(f.name).append('"');
            case Val.Undef u -> sb.append("null");
            default -> sb.append("null");
        }
    }

    /** The line break and indent before a JSON item when pretty; nothing when compact. */
    private static void jsonBreak(StringBuilder sb, JsonStyle style, int depth) {
        if (style.indent() >= 0) {
            int spaces = (int) Math.min((long) style.indent() * depth, MAX_JSON_INDENT_CHARS);
            sb.append('\n').append(" ".repeat(spaces));
        }
    }

    /** A JSON string literal; with {@code ensure_ascii} every non-ASCII char is a \\u escape. */
    private static String jsonString(String s, JsonStyle style) {
        String quoted = Json.stringify(s);
        if (!style.asciiOnly()) return quoted;
        StringBuilder out = new StringBuilder(quoted.length());
        for (int i = 0; i < quoted.length(); i++) {
            char c = quoted.charAt(i); // UTF-16 units, exactly what Python's \\uXXXX escapes
            if (c < 0x80) out.append(c);
            else out.append(String.format("\\u%04x", (int) c));
        }
        return out.toString();
    }

    // ── Functions ────────────────────────────────────────────────

    static Val callFunction(String name, List<Val> args) {
        return switch (name) {
            // note: namespace(...) is handled in CallNode evaluation so its kwargs keep their
            // value types (this string-args path would coerce everything to strings).
            case "strftime_now" -> {
                String fmt = args.isEmpty() ? "%Y-%m-%d" : expectStr(requireArg(args, 0));
                yield new Val.Str(strftime(LocalDateTime.now(), fmt));
            }
            // chat templates call raise_exception(...) to reject malformed conversations: the
            // caller's argument is at fault, so the type says so and the message is the real one
            case "raise_exception" ->
                    throw new IllegalArgumentException(
                            "[jinja:raise] "
                                    + (args.isEmpty()
                                            ? "template raised an exception"
                                            : expectStr(requireArg(args, 0))));
            // range([start,] stop[, step]) -> list of ints (Python/Jinja semantics: stop exclusive)
            case "range" -> {
                long start = 0, stop, step = 1;
                if (args.size() == 1) {
                    stop = expectLong(requireArg(args, 0));
                } else {
                    start = expectLong(requireArg(args, 0));
                    stop = expectLong(requireArg(args, 1));
                    if (args.size() >= 3) step = expectLong(args.get(2));
                }
                if (step == 0) throw new RuntimeException("[jinja] range() step must not be zero");
                var out = new ArrayList<Val>();
                if (step > 0) {
                    if (start < stop) {
                        for (long i = start; ; ) {
                            if (out.size() >= MAX_RANGE_SIZE) {
                                throw new IllegalArgumentException(
                                        "[jinja] range() exceeds maximum " + MAX_RANGE_SIZE);
                            }
                            out.add(new Val.Int(i));
                            if (i >= stop - step) break;
                            i += step;
                        }
                    }
                } else {
                    if (start > stop) {
                        for (long i = start; ; ) {
                            if (out.size() >= MAX_RANGE_SIZE) {
                                throw new IllegalArgumentException(
                                        "[jinja] range() exceeds maximum " + MAX_RANGE_SIZE);
                            }
                            out.add(new Val.Int(i));
                            if (i <= stop - step) break;
                            i += step;
                        }
                    }
                }
                yield new Val.Arr(out);
            }
            default -> throw unsupported("function '" + name + "()'");
        };
    }

    /** Minimal C/Python strftime: handles the directives chat templates actually use. */
    static String strftime(LocalDateTime t, String fmt) {
        var sb = new StringBuilder();
        for (int i = 0; i < fmt.length(); i++) {
            char c = fmt.charAt(i);
            if (c != '%' || i + 1 >= fmt.length()) {
                sb.append(c);
                continue;
            }
            char d = fmt.charAt(++i);
            sb.append(
                    switch (d) {
                        case 'Y' -> String.format("%04d", t.getYear());
                        case 'y' -> String.format("%02d", t.getYear() % 100);
                        case 'm' -> String.format("%02d", t.getMonthValue());
                        case 'd' -> String.format("%02d", t.getDayOfMonth());
                        case 'H' -> String.format("%02d", t.getHour());
                        case 'I' ->
                                String.format(
                                        "%02d", (t.getHour() % 12 == 0) ? 12 : t.getHour() % 12);
                        case 'M' -> String.format("%02d", t.getMinute());
                        case 'S' -> String.format("%02d", t.getSecond());
                        case 'p' -> t.getHour() < 12 ? "AM" : "PM";
                        case 'j' -> String.format("%03d", t.getDayOfYear());
                        case 'B' -> t.getMonth().getDisplayName(TextStyle.FULL, Locale.ENGLISH);
                        case 'b' -> t.getMonth().getDisplayName(TextStyle.SHORT, Locale.ENGLISH);
                        case 'A' -> t.getDayOfWeek().getDisplayName(TextStyle.FULL, Locale.ENGLISH);
                        case 'a' ->
                                t.getDayOfWeek().getDisplayName(TextStyle.SHORT, Locale.ENGLISH);
                        case '%' -> "%";
                        default -> "%" + d;
                    });
        }
        return sb.toString();
    }

    // ── Tests ────────────────────────────────────────────────────

    static boolean applyTest(String test, Val val) {
        return switch (test) {
            case "defined" -> val.isDefined();
            case "undefined" -> !val.isDefined();
            case "none" -> val.isNone();
            case "string" -> val instanceof Val.Str;
            case "mapping" -> val instanceof Val.Obj;
            case "sequence" -> val instanceof Val.Arr;
            case "number" -> val instanceof Val.Int || val instanceof Val.Flt;
            case "boolean" -> val instanceof Val.Bool;
            case "callable" -> val instanceof Val.Func;
            case "iterable" -> val instanceof Val.Arr || val instanceof Val.Obj;
            case "true" -> val.truthy();
            case "false" -> !val.truthy();
            case "odd" -> (val instanceof Val.Int i && i.v % 2 != 0);
            case "even" -> (val instanceof Val.Int i && i.v % 2 == 0);
            case "integer" -> val instanceof Val.Int;
            case "float" -> val instanceof Val.Flt;
            default -> false;
        };
    }

    private static Val requireArg(List<Val> args, int idx) {
        if (idx < args.size()) return args.get(idx);
        throw new RuntimeException("missing argument at index " + idx);
    }

    private static String expectStr(Val v) {
        if (v instanceof Val.Str s) return s.v;
        return v.asStr();
    }

    private static long expectLong(Val v) {
        return switch (v) {
            case Val.Int i -> i.v();
            case Val.Flt f -> (long) f.v();
            case Val.Bool b -> b.v() ? 1 : 0;
            case Val.Str s -> Long.parseLong(s.v().trim());
            default -> throw new RuntimeException("[jinja] expected a number, got " + v.asStr());
        };
    }

    // ════════════════════════════════════════════════════════════════
    // TOKEN TYPES
    // ════════════════════════════════════════════════════════════════

    enum T {
        EOF,
        TEXT,
        RAW, // a {% raw %} body: output verbatim, never stripped by a neighbouring tag
        OPEN_STMT,
        CLOSE_STMT,
        OPEN_EXPR,
        CLOSE_EXPR,
        IDENT,
        STRING,
        INT,
        FLOAT,
        // Punctuation
        EQ,
        LP,
        RP,
        LB,
        RB,
        LC,
        RC,
        COMMA,
        DOT,
        COLON,
        PIPE,
        TILDE,
        // Operators
        PLUS,
        MINUS,
        STAR,
        SLASH,
        PCT,
        // Comparisons (single token: symbol + value string)
        CMP,
    }

    record Tok(
            T type, String val, int pos, boolean trimLeft, boolean trimRight, boolean lineStart) {
        Tok(T type, String val, int pos) {
            this(type, val, pos, false, false, false);
        }

        Tok(T type, String val, int pos, boolean trimLeft, boolean trimRight) {
            this(type, val, pos, trimLeft, trimRight, false);
        }
    }

    // ════════════════════════════════════════════════════════════════
    // LEXER
    // ════════════════════════════════════════════════════════════════

    private static final class Lexer {
        static final Pattern RAW_BEGIN = Pattern.compile("\\{%(-)?\\s*raw\\s*(-)?%}");
        static final Pattern RAW_END = Pattern.compile("\\{%(-)?\\s*endraw\\s*(-)?%}");

        final CharSequence cs;
        int i;
        int depth; // 0=text mode, >0 inside {{ or {%
        boolean stripNextText; // set when previous close tag had trimRight (explicit -%} / -}})
        boolean trimNextNewline; // set after a bare BLOCK close (trim_blocks): drop ONE leading
        // newline
        int braceDepth; // nested '{' inside {{ ... }} so '}}' in dicts doesn't close the expr
        List<Tok> toks; // set by tokenize()

        Lexer(CharSequence cs) {
            this.cs = cs;
        }

        char ch() {
            return i < cs.length() ? cs.charAt(i) : 0;
        }

        char ch(int off) {
            int p = i + off;
            return p < cs.length() ? cs.charAt(p) : 0;
        }

        void adv() {
            i++;
        }

        void adv(int n) {
            i += n;
        }

        int pos() {
            return i;
        }

        boolean eof() {
            return i >= cs.length();
        }

        List<Tok> tokenize() {
            toks = new ArrayList<Tok>();
            while (!eof()) {
                int p = pos();
                char c = ch();

                // Text mode: accumulate everything until {{
                if (depth == 0) {
                    if (c == '{' && (ch(1) == '%' || ch(1) == '{' || ch(1) == '#')) {
                        // Whitespace-control flags apply only to TEXT directly after the tag that
                        // set them; another tag starting here means there was no such text, so the
                        // flags die (jinja2 never trims across an intervening tag).
                        stripNextText = false;
                        trimNextNewline = false;
                        // Tag opener. Bare BLOCK tags ({% and {#, not {{) get HF's lstrip_blocks:
                        // whitespace from the line start up to the tag is stripped (explicit
                        // {%-/{#-
                        // already strip all preceding whitespace).
                        if (lexRaw()) {
                            // the raw body is one token; the lexer stays in text mode
                        } else if (matchTrim(T.OPEN_STMT, "{%-")) {
                            depth++;
                        } else if (matchStr("{%")) {
                            lstripLineToTag();
                            depth++;
                            toks.add(tok(T.OPEN_STMT, p));
                        } else if (matchTrim(T.OPEN_EXPR, "{{-")) {
                            depth++;
                        } else if (matchStr("{{")) {
                            depth++;
                            toks.add(tok(T.OPEN_EXPR, p));
                        } else if (matchStr("{#")) {
                            // Comments participate in whitespace control: {#- strips the trailing
                            // whitespace of the preceding text, -#} the leading whitespace after;
                            // a bare {# still gets lstrip_blocks / trim_blocks like any block tag.
                            if (ch() == '-') stripLastText();
                            else lstripLineToTag();
                            while (!eof() && !(ch() == '#' && ch(1) == '}')) adv();
                            boolean right = !eof() && i > 0 && cs.charAt(i - 1) == '-';
                            if (!eof()) adv(2);
                            if (right) stripNextText = true;
                            else trimNextNewline = true;
                        } else {
                            adv();
                        } // stray {
                    } else {
                        toks.add(readText(p));
                    }
                    continue;
                }

                // Inside {{ or {% - skip whitespace, tokenize individually
                if (Character.isWhitespace(c)) {
                    adv();
                    continue;
                }

                // Close tags (must check before other token types)
                if (matchTrim(T.CLOSE_STMT, "-%}")) {
                    depth--;
                    braceDepth = 0;
                    continue;
                }
                if (matchStr("%}")) {
                    depth--;
                    braceDepth = 0;
                    toks.add(tok(T.CLOSE_STMT, p));
                    trimNextNewline = true;
                    continue;
                }
                if (braceDepth == 0 && matchTrim(T.CLOSE_EXPR, "-}}")) {
                    depth--;
                    continue;
                }
                if (braceDepth == 0 && matchStr("}}")) {
                    depth--;
                    toks.add(tok(T.CLOSE_EXPR, p));
                    continue;
                }

                // Two-char comparisons
                if (matchStr("<=") || matchStr(">=") || matchStr("==") || matchStr("!=")) {
                    toks.add(new Tok(T.CMP, cs.subSequence(p, i).toString(), p));
                    continue;
                }
                if (c == '<' || c == '>') {
                    adv();
                    toks.add(new Tok(T.CMP, String.valueOf(c), p));
                    continue;
                }

                // Punctuation/operators
                switch (c) {
                    case '=' -> {
                        adv();
                        toks.add(new Tok(T.EQ, "=", p));
                    }
                    case '(' -> {
                        adv();
                        toks.add(new Tok(T.LP, "(", p));
                    }
                    case ')' -> {
                        adv();
                        toks.add(new Tok(T.RP, ")", p));
                    }
                    case '[' -> {
                        adv();
                        toks.add(new Tok(T.LB, "[", p));
                    }
                    case ']' -> {
                        adv();
                        toks.add(new Tok(T.RB, "]", p));
                    }
                    case '{' -> {
                        adv();
                        braceDepth++;
                        toks.add(new Tok(T.LC, "{", p));
                    }
                    case '}' -> {
                        adv();
                        if (braceDepth > 0) braceDepth--;
                        toks.add(new Tok(T.RC, "}", p));
                    }
                    case ',' -> {
                        adv();
                        toks.add(new Tok(T.COMMA, ",", p));
                    }
                    case '.' -> {
                        adv();
                        toks.add(new Tok(T.DOT, ".", p));
                    }
                    case ':' -> {
                        adv();
                        toks.add(new Tok(T.COLON, ":", p));
                    }
                    case '|' -> {
                        adv();
                        toks.add(new Tok(T.PIPE, "|", p));
                    }
                    case '~' -> {
                        adv();
                        toks.add(new Tok(T.TILDE, "~", p));
                    }
                    case '+' -> {
                        adv();
                        toks.add(new Tok(T.PLUS, "+", p));
                    }
                    case '-' -> {
                        adv();
                        toks.add(new Tok(T.MINUS, "-", p));
                    }
                    case '*' -> {
                        adv();
                        toks.add(new Tok(T.STAR, "*", p));
                    }
                    case '/' -> {
                        adv();
                        toks.add(new Tok(T.SLASH, "/", p));
                    }
                    case '%' -> {
                        adv();
                        toks.add(new Tok(T.PCT, "%", p));
                    }
                    default -> {}
                }
                if (i > p) continue; // token emitted

                // Number
                if (Character.isDigit(c) || (c == '.' && Character.isDigit(ch(1)))) {
                    toks.add(readNumber(p));
                    continue;
                }

                // String literal
                if (c == '"' || c == '\'') {
                    toks.add(readString(p, c));
                    continue;
                }

                // Identifier
                if (Character.isLetter(c) || c == '_') {
                    toks.add(readIdent(p));
                    continue;
                }

                // Stray char - treat as text
                toks.add(new Tok(T.TEXT, String.valueOf(c), p));
                adv();
            }
            toks.add(new Tok(T.EOF, "", i));
            return toks;
        }

        /**
         * {@code {% raw %}…{% endraw %}}: the body is emitted verbatim as one RAW token, never
         * lexed. Whitespace control as jinja2 applies it: each tag's own dashes strip,
         * lstrip_blocks applies to both tags, and trim_blocks only after {@code endraw} (the
         * newline after {@code {% raw %}} belongs to the body).
         */
        boolean lexRaw() {
            Matcher open = RAW_BEGIN.matcher(cs).region(i, cs.length());
            if (!open.lookingAt()) return false;
            Matcher close = RAW_END.matcher(cs).region(open.end(), cs.length());
            if (!close.find()) throw new RuntimeException("@" + i + ": unclosed {% raw %}");
            if (open.group(1) != null) stripLastText();
            else lstripLineToTag();
            String body = cs.subSequence(open.end(), close.start()).toString();
            if (open.group(2) != null) body = body.stripLeading();
            if (close.group(1) != null) {
                body = body.stripTrailing();
            } else { // lstrip_blocks before endraw: an indentation-only final line goes
                int nl = body.lastIndexOf('\n'), k = body.length();
                while (k > nl + 1 && (body.charAt(k - 1) == ' ' || body.charAt(k - 1) == '\t')) k--;
                if (nl >= 0 && k == nl + 1) body = body.substring(0, k);
            }
            // emitted even when empty: it fences the text before it from a later tag's stripping
            toks.add(new Tok(T.RAW, body, open.end()));
            i = close.end();
            if (close.group(2) != null) stripNextText = true;
            else trimNextNewline = true;
            return true;
        }

        boolean matchTrim(T type, String s) {
            // s is e.g. "{%-" or "-}}" - the FULL marker including trim dashes
            for (int j = 0; j < s.length(); j++) if (ch(j) != s.charAt(j)) return false;
            int save = pos();
            adv(s.length());
            // An OPEN marker's dash ({%- / {{-) strips the PRECEDING text; a CLOSE marker's
            // dash (-%} / -}}) strips the FOLLOWING text.
            boolean open = s.charAt(0) == '{';
            boolean left = open && s.endsWith("-");
            boolean right = !open && s.startsWith("-");
            if (left) stripLastText();
            if (right) stripNextText = true;
            toks.add(new Tok(type, "", save, left, right));
            return true;
        }

        /**
         * lstrip_blocks: if the last TEXT token's final line (after its last newline) is only
         * spaces/tabs AND that line start is reachable (a newline inside the token, or the token
         * opens the template), strip them - whitespace from the line start up to a block tag.
         * Whitespace following another tag on the same line is not at a line start. Leaves the
         * newline and any non-whitespace intact (so {@code abc} followed by a block tag keeps its
         * space).
         */
        void lstripLineToTag() {
            for (int j = toks.size() - 1; j >= 0; j--) {
                Tok pt = toks.get(j);
                if (pt.type != T.TEXT) {
                    if (pt.type == T.CLOSE_STMT || pt.type == T.CLOSE_EXPR || pt.type == T.RAW)
                        return; // tag-adjacent, no line text
                    continue;
                }
                String v = pt.val;
                int nl = v.lastIndexOf('\n');
                int k = v.length();
                while (k > nl + 1 && (v.charAt(k - 1) == ' ' || v.charAt(k - 1) == '\t')) k--;
                if (k == nl + 1 && k != v.length() && (nl >= 0 || pt.pos == 0 || pt.lineStart())) {
                    // the whole final line was whitespace AND its start is a real line start: an
                    // internal newline, the template start, OR a newline that trim_blocks already
                    // consumed (lineStart) - jinja2 composes trim_blocks + lstrip_blocks, so the
                    // whitespace after a trimmed newline is still line-start whitespace.
                    // (jinja2 keeps the space in "{{ a }} {% if b %}" - not at a line start)
                    toks.set(j, new Tok(T.TEXT, v.substring(0, k), pt.pos));
                }
                return;
            }
        }

        /** {@code {%-}: strip trailing whitespace from the text immediately before the tag. */
        void stripLastText() {
            if (toks.isEmpty()) return;
            int j = toks.size() - 1;
            Tok pt = toks.get(j);
            if (pt.type != T.TEXT) return; // an expression sits between: nothing adjacent to strip
            String stripped = pt.val.stripTrailing();
            if (!stripped.equals(pt.val)) toks.set(j, new Tok(T.TEXT, stripped, pt.pos));
        }

        boolean matchStr(String s) {
            for (int j = 0; j < s.length(); j++) if (ch(j) != s.charAt(j)) return false;
            adv(s.length());
            return true;
        }

        Tok tok(T type, int p) {
            return new Tok(type, "", p);
        }

        Tok readNumber(int p) {
            if (ch() == '-') adv();
            while (Character.isDigit(ch())) adv();
            boolean isFloat = ch() == '.' && Character.isDigit(ch(1));
            if (isFloat) {
                adv();
                while (Character.isDigit(ch())) adv();
            }
            String n = cs.subSequence(p, i).toString();
            return isFloat ? new Tok(T.FLOAT, n, p) : new Tok(T.INT, n, p);
        }

        Tok readString(int p, char q) {
            adv(); // opening quote
            var sb = new StringBuilder();
            while (!eof() && ch() != q) {
                if (ch() == '\\' && !eof()) {
                    adv(); // skip backslash
                    if (!eof()) {
                        sb.append(
                                switch (ch()) {
                                    case 'n' -> '\n';
                                    case 't' -> '\t';
                                    case 'r' -> '\r';
                                    case '\\' -> '\\';
                                    case '\'' -> '\'';
                                    case '"' -> '"';
                                    default -> {
                                        sb.append('\\');
                                        yield ch();
                                    }
                                });
                    }
                } else {
                    sb.append(ch());
                }
                adv();
            }
            if (!eof()) adv(); // closing quote
            return new Tok(T.STRING, sb.toString(), p);
        }

        Tok readIdent(int p) {
            int s = i;
            while (!eof() && (Character.isLetterOrDigit(ch()) || ch() == '_')) adv();
            return new Tok(T.IDENT, cs.subSequence(s, i).toString(), p);
        }

        Tok readText(int p) {
            int s = i;
            while (!eof()) {
                char c = ch();
                if (c == '{') {
                    char n = ch(1);
                    if (n == '%' || n == '{' || n == '#') break;
                }
                adv();
            }
            if (i == s) { // shouldn't happen - but guard against it
                if (eof()) return new Tok(T.EOF, "", s);
                adv(); // skip the { that triggered the stop
            }
            String val = cs.subSequence(s, i).toString();
            boolean lineStart = false;
            if (stripNextText) { // explicit -%} / -#} / -}}: strip all leading whitespace
                val = val.stripLeading();
                stripNextText = false;
                trimNextNewline = false;
            } else if (trimNextNewline) { // trim_blocks: drop exactly one leading newline
                if (val.startsWith("\r\n")) {
                    val = val.substring(2);
                    lineStart = true;
                } else if (val.startsWith("\n")) {
                    val = val.substring(1);
                    lineStart = true;
                }
                trimNextNewline = false;
            }
            // A newline consumed by trim_blocks still begins a new line, so whitespace up to a
            // following block tag stays line-start whitespace for lstrip_blocks to strip.
            return new Tok(T.TEXT, val, p, false, false, lineStart);
        }
    }

    // ════════════════════════════════════════════════════════════════
    // AST NODES
    // ════════════════════════════════════════════════════════════════

    // The AST and parser are intentionally package-private: this module's public surface is prompt
    // generation only (see compiler()), not a reusable Jinja parser.
    sealed interface Node {}

    record Prog(List<Node> body) implements Node {}

    record TextNode(String s) implements Node {}

    record OutputNode(Node expr) implements Node {}

    record IfNode(Node test, List<Node> body, List<Node> alt) implements Node {}

    record CondNode(Node test, Node then, Node orElse)
            implements Node {} // a if test else b (value-valued)

    record ForNode(
            String var, String var2, Node iterable, Node filter, List<Node> body, List<Node> orElse)
            implements Node {}

    record GenerationNode(List<Node> body)
            implements Node {} // {% generation %}…{% endgeneration %}: renders the body

    // transparently, records the assistant span

    record BreakNode() implements Node {}

    record ContinueNode() implements Node {}

    record SetNode(Node target, Node value) implements Node {}

    record BlockExpr(List<Node> body)
            implements Node {} // {% set x %}…{% endset %}: the body rendered to a string

    record MacroNode(String name, List<String> params, List<Node> defaults, List<Node> body)
            implements Node {}

    record FilterNode(Node operand, String name, List<Node> args) implements Node {}

    record BinNode(String op, Node left, Node right) implements Node {}

    record UnaNode(String op, Node arg) implements Node {}

    record MemberNode(Node obj, Node prop, boolean computed) implements Node {}

    record CallNode(Node callee, List<Node> args) implements Node {}

    record IdentNode(String name) implements Node {}

    record LitNode(Object val) implements Node {} // String, Long, Double, Boolean, Val.None

    record TestNode(String name, Node operand, boolean negate) implements Node {}

    record SliceNode(Node start, Node stop, Node step) implements Node {}

    // ════════════════════════════════════════════════════════════════
    // PARSER (token-based, like llama.cpp)
    // ════════════════════════════════════════════════════════════════

    /**
     * Parses the template source into the internal AST (the executable form behind a {@link
     * CompiledTemplate}; the public entry point is {@link #template(String)}).
     */
    static Prog parse(String source) {
        return new Parser(new Lexer(source).tokenize()).parseProgram();
    }

    /**
     * The module's public entry point: turns a Jinja chat-template source into a {@link
     * CompiledTemplate} prompt generator - parse once, render many times. Throws on source the
     * parser rejects - a syntax error or an unsupported feature - with a message naming the
     * offending construct; a template that cannot be compiled must never silently degrade to a
     * different prompt framing. The AST and parser behind the returned template stay internal -
     * callers only ever see a render-only template.
     */
    public static CompiledTemplate template(String source) {
        // jinja2 keep_trailing_newline=False (the default HF renders with): exactly one
        // trailing newline of the template source is dropped.
        if (source.endsWith("\r\n")) source = source.substring(0, source.length() - 2);
        else if (source.endsWith("\n")) source = source.substring(0, source.length() - 1);
        Prog program = parse(source);
        return vars -> render(program, vars);
    }

    private static final class Parser {
        final List<Tok> toks;
        int idx;
        int loopDepth; // enclosing for-bodies, so a stray {% break %} fails at compile time

        Parser(List<Tok> toks) {
            this.toks = toks;
        }

        Tok peek() {
            return idx < toks.size() ? toks.get(idx) : eofTok();
        }

        Tok peek(int off) {
            int p = idx + off;
            return p < toks.size() ? toks.get(p) : eofTok();
        }

        Tok next() {
            return toks.get(idx++);
        }

        boolean eof() {
            return idx >= toks.size() || peek().type == T.EOF;
        }

        static Tok eofTok() {
            return new Tok(T.EOF, "", 0);
        }

        Tok expect(T type) {
            Tok t = peek();
            if (t.type != type)
                throw err("expected " + type + ", got " + t.type + " '" + t.val + "'");
            idx++;
            return t;
        }

        void expectId(String name) {
            Tok t = peek();
            if (t.type != T.IDENT || !t.val.equals(name))
                throw err("expected identifier '" + name + "', got " + t);
            idx++;
        }

        boolean is(T type) {
            return peek().type == type;
        }

        boolean isId(String name) {
            return peek().type == T.IDENT && peek().val.equals(name);
        }

        boolean isStmt(String... names) {
            return peek().type == T.OPEN_STMT
                    && peek(1).type == T.IDENT
                    && List.of(names).contains(peek(1).val);
        }

        RuntimeException err(String msg) {
            Tok t = peek();
            return new RuntimeException("@" + t.pos + ": " + msg + " near: '" + t.val + "'");
        }

        Prog parseProgram() {
            var body = new ArrayList<Node>();
            while (!eof()) body.add(parseAny());
            return new Prog(body);
        }

        Node parseAny() {
            Tok t = peek();
            return switch (t.type) {
                case T.TEXT, T.RAW -> {
                    idx++;
                    yield new TextNode(t.val);
                }
                case T.OPEN_EXPR -> {
                    idx++;
                    Node e = parseExpr();
                    expect(T.CLOSE_EXPR);
                    yield new OutputNode(e);
                }
                case T.OPEN_STMT -> parseStatement();
                default -> {
                    idx++;
                    yield new TextNode(t.val);
                } // comment or stray
            };
        }

        Node parseStatement() {
            expect(T.OPEN_STMT);
            String kw = peek().type == T.IDENT ? next().val : "";
            Node result;
            switch (kw) {
                case "if" -> result = parseIf();
                case "for" -> result = parseFor();
                case "set" -> result = parseSet();
                case "macro" -> result = parseMacro();
                case "generation" -> result = parseGeneration();
                case "break", "continue" -> {
                    // jinja2's loopcontrols extension, which transformers renders with
                    if (loopDepth == 0) throw err("{% " + kw + " %} outside a loop");
                    expect(T.CLOSE_STMT);
                    result = kw.equals("break") ? new BreakNode() : new ContinueNode();
                }
                case "else", "elif", "endif", "endfor", "endmacro", "endgeneration", "end" ->
                        // an enclosing block consumes its own keywords before reaching here: this
                        // one has no block to close (Jinja: TemplateSyntaxError)
                        throw err("unexpected {% " + kw + " %}");
                default -> {
                    // a bare word is an unknown statement ({% endset %}, {% endcall %}, …), which
                    // would otherwise render as nothing
                    if (!kw.isEmpty() && is(T.CLOSE_STMT))
                        throw err("unknown statement {% " + kw + " %}");
                    // Expression statement: {% expr %}
                    // Back up the identifier so parseExpr picks it up
                    idx--;
                    Node expr = parseExpr();
                    expect(T.CLOSE_STMT);
                    result = new OutputNode(expr);
                }
            }
            return result;
        }

        // ── if ──

        Node parseIf() {
            Node test = parseExpr();
            expect(T.CLOSE_STMT);
            List<Node> body = parseBody("elif", "else", "endif");
            return new IfNode(test, body, parseIfTail());
        }

        /**
         * The chain after an {@code if}/{@code elif} body: each {@code elif} nests as the single
         * alternative of the previous branch (so they stay mutually exclusive and a trailing {@code
         * else} is preserved rather than clobbering the elifs), terminated by {@code endif}.
         */
        List<Node> parseIfTail() {
            if (isStmt("elif")) {
                expect(T.OPEN_STMT);
                expectId("elif");
                Node test = parseExpr();
                expect(T.CLOSE_STMT);
                List<Node> body = parseBody("elif", "else", "endif");
                return new ArrayList<>(List.of(new IfNode(test, body, parseIfTail())));
            }
            List<Node> alt = new ArrayList<>();
            if (isStmt("else")) {
                expect(T.OPEN_STMT);
                expectId("else");
                expect(T.CLOSE_STMT);
                alt = parseBody("endif");
            }
            expect(T.OPEN_STMT);
            expectId("endif");
            expect(T.CLOSE_STMT);
            return alt;
        }

        // ── for ──

        Node parseFor() {
            var loopVars = parseVarList();
            expectId("in");
            // the iterable NEVER takes an inline-if: `if` after it is Jinja's LOOP FILTER
            // ({% for x in xs if cond %}), so parse below the ternary layer
            skipText();
            Node iterable = parseOr();
            Node filter = null;
            if (isId("if")) {
                next();
                filter = parseExpr();
            }
            expect(T.CLOSE_STMT);
            loopDepth++;
            List<Node> body;
            try {
                body = parseBody("else", "endfor");
            } finally {
                loopDepth--;
            }
            List<Node> orElse = List.of(); // outside the loop: break here is not this loop's
            if (isStmt("else")) { // {% for %}...{% else %}: runs when the iterable is empty
                expect(T.OPEN_STMT);
                expectId("else");
                expect(T.CLOSE_STMT);
                orElse = parseBody("endfor");
            }
            expect(T.OPEN_STMT);
            expectId("endfor");
            expect(T.CLOSE_STMT);
            String v1 = loopVars.getFirst();
            String v2 = loopVars.size() > 1 ? loopVars.get(1) : null;
            return new ForNode(v1, v2, iterable, filter, body, orElse);
        }

        // ── generation (transformers assistant-span extension) ──

        Node parseGeneration() {
            expect(T.CLOSE_STMT);
            var body = parseBody("endgeneration");
            expect(T.OPEN_STMT);
            expectId("endgeneration");
            expect(T.CLOSE_STMT); // unclosed -> clear error, like for/if
            return new GenerationNode(body);
        }

        List<String> parseVarList() {
            var vars = new ArrayList<String>();
            vars.add(expect(T.IDENT).val);
            while (is(T.COMMA)) {
                next();
                vars.add(expect(T.IDENT).val);
            }
            return vars;
        }

        // ── set ──

        Node parseSet() {
            Node target = parseExpr();
            if (is(T.EQ)) { // {% set x = expr %}
                next();
                Node value = parseExpr();
                expect(T.CLOSE_STMT);
                return new SetNode(target, value);
            }
            expect(T.CLOSE_STMT); // {% set x %}…{% endset %}: capture the rendered body
            List<Node> body = parseBody("endset");
            expect(T.OPEN_STMT);
            expectId("endset");
            expect(T.CLOSE_STMT);
            return new SetNode(target, new BlockExpr(body));
        }

        // ── macro ──

        Node parseMacro() {
            String name = expect(T.IDENT).val;
            expect(T.LP);
            var params = new ArrayList<String>();
            var defaults = new ArrayList<Node>(); // parallel to params; null = no default
            while (!is(T.RP)) {
                params.add(expect(T.IDENT).val);
                defaults.add(is(T.EQ) ? consumeDefault() : null);
                if (is(T.COMMA)) next();
            }
            expect(T.RP);
            expect(T.CLOSE_STMT);
            int enclosingLoops = loopDepth;
            loopDepth = 0; // a macro body is a function: an enclosing loop is not its loop
            List<Node> body;
            try {
                body = parseBody("endmacro");
            } finally {
                loopDepth = enclosingLoops;
            }
            expect(T.OPEN_STMT);
            expectId("endmacro");
            expect(T.CLOSE_STMT);
            return new MacroNode(name, params, defaults, body);
        }

        private Node consumeDefault() {
            next(); // '='
            return parseExpr();
        }

        // ── body parsing ──

        List<Node> parseBody(String... stopKeywords) {
            var body = new ArrayList<Node>();
            while (!eof() && !isStmt(stopKeywords)) {
                body.add(parseAny());
            }
            return body;
        }

        // ── expressions ──

        Node parseExpr() {
            skipText();
            return parseTernary();
        }

        void skipText() {
            while (!eof() && is(T.TEXT)) idx++;
        }

        Node parseTernary() {
            Node thenVal = parseOr();
            if (isId("if")) {
                next(); // if
                Node test = parseOr();
                Node orElse = null; // omitted else -> undefined when the test is false
                if (isId("else")) {
                    next();
                    orElse = parseTernary();
                }
                return new CondNode(test, thenVal, orElse);
            }
            return thenVal;
        }

        Node parseOr() {
            Node left = parseAnd();
            while (isId("or")) {
                next();
                left = new BinNode("or", left, parseAnd());
            }
            return left;
        }

        Node parseAnd() {
            Node left = parseNot();
            while (isId("and")) {
                next();
                left = new BinNode("and", left, parseNot());
            }
            return left;
        }

        Node parseNot() {
            if (isId("not")) {
                next();
                return new UnaNode("not", parseNot());
            }
            return parseComp();
        }

        Node parseComp() {
            Node left = parseConcat();
            // is / is not
            if (isId("is")) {
                next();
                boolean neg = false;
                if (isId("not")) {
                    next();
                    neg = true;
                }
                String test = expect(T.IDENT).val;
                return new TestNode(test, left, neg);
            }
            // in / not in
            if (isId("in")) {
                next();
                return new BinNode("in", left, parseConcat());
            }
            if (isId("not") && peek(1).type == T.IDENT && peek(1).val.equals("in")) {
                next();
                next();
                return new BinNode("notin", left, parseConcat());
            }
            // comparison operators
            if (is(T.CMP)) {
                String op = next().val;
                return new BinNode(op, left, parseConcat());
            }
            return left;
        }

        /**
         * String concatenation with {@code ~}, left-associative and chainable (a ~ b ~ c), binding
         * tighter than comparisons but looser than +/-.
         */
        Node parseConcat() {
            Node left = parseAdd();
            while (is(T.TILDE)) {
                next();
                left = new BinNode("~", left, parseAdd());
            }
            return left;
        }

        Node parseAdd() {
            Node left = parseMul();
            while (true) {
                if (is(T.PLUS)) {
                    next();
                    left = new BinNode("+", left, parseMul());
                    continue;
                }
                if (is(T.MINUS)) {
                    next();
                    left = new BinNode("-", left, parseMul());
                    continue;
                }
                break;
            }
            return left;
        }

        Node parseMul() {
            Node left = parseUnary();
            while (true) {
                if (is(T.STAR)) {
                    next();
                    left = new BinNode("*", left, parseUnary());
                    continue;
                }
                if (is(T.SLASH)) {
                    next();
                    left = new BinNode("/", left, parseUnary());
                    continue;
                }
                if (is(T.PCT)) {
                    next();
                    left = new BinNode("%", left, parseUnary());
                    continue;
                }
                break;
            }
            return left;
        }

        Node parseUnary() {
            if (is(T.PLUS)) {
                next();
                return parseUnary();
            } // unary plus is no-op
            if (is(T.MINUS)) {
                next();
                return new BinNode("*", new LitNode(-1L), parseUnary());
            }
            return parseTestExpr();
        }

        Node parseTestExpr() {
            Node operand = parseFilter();
            if (isId("is")) {
                next();
                boolean neg = false;
                if (isId("not")) {
                    next();
                    neg = true;
                }
                String test = expect(T.IDENT).val;
                return new TestNode(test, operand, neg);
            }
            return operand;
        }

        Node parseFilter() {
            Node left = parseCall();
            while (is(T.PIPE)) {
                next(); // |
                String name = expect(T.IDENT).val;
                List<Node> args = new ArrayList<>();
                if (is(T.LP)) {
                    next();
                    if (!is(T.RP)) args = new ArrayList<>(parseArgList());
                    expect(T.RP);
                }
                left = new FilterNode(left, name, args);
            }
            return left;
        }

        Node parseCall() {
            Node node = parseAtom();
            while (true) {
                if (is(T.LP)) {
                    next();
                    var args = is(T.RP) ? new ArrayList<Node>() : new ArrayList<>(parseArgList());
                    expect(T.RP);
                    node = new CallNode(node, args);
                    continue;
                }
                if (is(T.DOT)) {
                    next();
                    String prop = expect(T.IDENT).val;
                    node = new MemberNode(node, new LitNode(prop), false);
                    continue;
                }
                if (is(T.LB)) {
                    next();
                    Node key;
                    if (is(T.COLON)) {
                        key = new LitNode(Val.NONE); // empty start for [:end]
                    } else {
                        key = parseExpr();
                    }
                    if (is(T.COLON)) {
                        next();
                        // an immediate ']' , ',' or ':' means the stop bound was omitted ([n:],
                        // [::s])
                        Node stop =
                                (is(T.RB) || is(T.COMMA) || is(T.COLON))
                                        ? new LitNode(Val.NONE)
                                        : parseExpr();
                        Node step = new LitNode(Val.NONE);
                        if (is(T.COLON)) {
                            next();
                            step = is(T.RB) ? new LitNode(Val.NONE) : parseExpr();
                        }
                        expect(T.RB);
                        node = new MemberNode(node, new SliceNode(key, stop, step), true);
                    } else {
                        expect(T.RB);
                        node = new MemberNode(node, key, true);
                    }
                    continue;
                }
                break;
            }
            return node;
        }

        Node parseAtom() {
            Tok t = next();
            return switch (t.type) {
                case T.IDENT -> {
                    Node id = new IdentNode(t.val);
                    if (is(T.LP)) {
                        next();
                        var args =
                                is(T.RP) ? new ArrayList<Node>() : new ArrayList<>(parseArgList());
                        expect(T.RP);
                        yield new CallNode(id, args);
                    }
                    yield id;
                }
                case T.STRING -> {
                    // adjacent string literals concatenate, like Python/Jinja2 ('a' 'b' -> 'ab')
                    StringBuilder sb = new StringBuilder(t.val);
                    while (is(T.STRING)) sb.append(next().val);
                    yield new LitNode(sb.toString());
                }
                case T.INT -> {
                    try {
                        yield new LitNode(Long.parseLong(t.val));
                    } catch (NumberFormatException e) {
                        yield new LitNode(0L);
                    }
                }
                case T.FLOAT -> {
                    try {
                        yield new LitNode(Double.parseDouble(t.val));
                    } catch (NumberFormatException e) {
                        yield new LitNode(0.0);
                    }
                }
                case T.LP -> {
                    Node e = parseExpr();
                    if (is(T.COMMA)) { // tuple literal -> treated as a list
                        var items = new ArrayList<Node>();
                        items.add(e);
                        while (is(T.COMMA)) {
                            next();
                            if (is(T.RP)) break;
                            items.add(parseExpr());
                        }
                        expect(T.RP);
                        yield new LitNode(items);
                    }
                    expect(T.RP);
                    yield e;
                }
                case T.LB -> {
                    if (is(T.RB)) {
                        next();
                        yield new LitNode(new ArrayList<Node>());
                    }
                    var items = new ArrayList<Node>();
                    items.add(parseExpr());
                    while (is(T.COMMA)) {
                        next();
                        if (is(T.RB)) break;
                        items.add(parseExpr());
                    }
                    expect(T.RB);
                    yield new LitNode(items);
                }
                case T.LC -> {
                    yield parseDictExpr();
                }
                default -> throw err("unexpected token " + t.type);
            };
        }

        Node parseDictExpr() {
            // { already consumed
            if (is(T.RC)) {
                next();
                return new LitNode(new LinkedHashMap<String, Node>());
            }
            var map = new LinkedHashMap<String, Node>();
            while (true) {
                Node key = parseExpr();
                expect(T.COLON);
                Node val = parseExpr();
                // string-literal and identifier keys are the common forms; fall back to the
                // literal's value for number keys
                String k =
                        key instanceof IdentNode i
                                ? i.name()
                                : key instanceof LitNode lit
                                        ? String.valueOf(lit.val())
                                        : key.toString();
                map.put(k, val);
                if (is(T.COMMA)) {
                    next();
                    if (is(T.RC)) break;
                } else break;
            }
            expect(T.RC);
            return new LitNode(map);
        }

        List<Node> parseArgList() {
            var args = new ArrayList<Node>();
            while (true) {
                args.add(parseExpr());
                // Keyword argument: name=value
                if (is(T.EQ)) {
                    // Replace the last arg (the name) with a BinNode wrapper
                    Node name = args.removeLast();
                    next(); // consume =
                    args.add(new BinNode("kwarg", name, parseExpr()));
                }
                if (is(T.COMMA)) {
                    next();
                    continue;
                }
                break;
            }
            return args;
        }
    }

    // ════════════════════════════════════════════════════════════════
    // TEMPLATE EXECUTOR
    // ════════════════════════════════════════════════════════════════

    static String render(Prog program, Map<String, Object> context) {
        var ctx = new Frame();
        for (var e : context.entrySet()) ctx.set(e.getKey(), Val.of(e.getValue()));
        return new Executor(ctx, new ArrayList<>()).execute(program);
    }

    static String render(String template, Map<String, Object> context) {
        return render(parse(template), context);
    }

    /**
     * Render result carrying the {@code {% generation %}} assistant spans as (start,end) char
     * offsets into {@code text}.
     */
    public record Rendered(String text, List<int[]> generationSpans) {}

    /**
     * Like {@link #render(String, Map)} but also returns the recorded {@code {% generation %}}
     * assistant spans.
     */
    public static Rendered renderWithSpans(String template, Map<String, Object> context) {
        var ctx = new Frame();
        for (var e : context.entrySet()) ctx.set(e.getKey(), Val.of(e.getValue()));
        return new Executor(ctx, new ArrayList<>()).executeWithSpans(parse(template));
    }

    static final class Frame {
        final LinkedHashMap<String, Val> vars = new LinkedHashMap<>();
        // macro definitions live on the (shared) root frame so calls can bind params by name,
        // honoring defaults and keyword arguments - see Executor.CallNode handling
        final Map<String, MacroNode> macros = new HashMap<>();

        Val get(String name) {
            Val v = vars.get(name);
            if (v != null) return v;
            if (name.equals("loop")) {
                Val loop = vars.get("__loop__");
                return loop != null ? loop : new Val.Undef("loop");
            }
            // Jinja2 accepts both capitalized and lowercase literals
            if (name.equals("True") || name.equals("true")) return new Val.Bool(true);
            if (name.equals("False") || name.equals("false")) return new Val.Bool(false);
            if (name.equals("None") || name.equals("none") || name.equals("null")) return Val.NONE;
            return new Val.Undef(name);
        }

        void set(String name, Val val) {
            vars.put(name, val);
        }
    }

    static final class Executor {
        final Frame frame;
        final List<Frame> stack;
        final int macroDepth;

        final List<int[]> generationSpans =
                new ArrayList<>(); // (start,end) char offsets of {% generation %} bodies

        Executor(Frame root, List<Frame> stack) {
            this(root, stack, 0);
        }

        Executor(Frame root, List<Frame> stack, int macroDepth) {
            this.frame = root;
            this.stack = stack;
            this.macroDepth = macroDepth;
        }

        String execute(Prog prog) {
            return executeWithSpans(prog).text();
        }

        Rendered executeWithSpans(Prog prog) {
            var out = new StringBuilder();
            for (Node n : prog.body()) exec(n, out);
            return new Rendered(out.toString(), generationSpans);
        }

        void exec(Node node, StringBuilder out) {
            switch (node) {
                case TextNode t -> out.append(t.s());
                case OutputNode o -> out.append(eval(o.expr()).asStr());
                case IfNode i -> {
                    if (eval(i.test()).truthy()) execAll(i.body(), out);
                    else execAll(i.alt(), out);
                }
                case ForNode f -> {
                    Val iter = eval(f.iterable());
                    List<Val> items =
                            switch (iter) {
                                case Val.Arr a -> a.v();
                                case Val.Obj o -> {
                                    // `for x in dict` iterates KEYS (Python/Jinja); pairs come from
                                    // dict.items(), which yields [key, value] Arrs unpacked via
                                    // var2.
                                    var arr = new ArrayList<Val>();
                                    for (String k : o.v.keySet()) arr.add(new Val.Str(k));
                                    yield arr;
                                }
                                case Val.Str s -> // by character, as Python iterates a str
                                        s.v().codePoints()
                                                .mapToObj(
                                                        c ->
                                                                (Val)
                                                                        new Val.Str(
                                                                                Character.toString(
                                                                                        c)))
                                                .toList();
                                case Val.None __ -> List.of(); // a null binding (tools) is empty
                                case Val.Undef __ -> List.of();
                                default -> throw unsupported("iteration over " + iter.asStr());
                            };
                    if (f.filter() != null) {
                        // Jinja's loop filter: applied BEFORE iteration, so loop.length /
                        // loop.last / previtem see only the kept items
                        var kept = new ArrayList<Val>(items.size());
                        for (Val item : items) {
                            var ff = new Frame();
                            bindLoopVars(ff, f, item);
                            stack.addLast(ff);
                            try {
                                if (eval(f.filter()).truthy()) kept.add(item);
                            } finally {
                                stack.removeLast();
                            }
                        }
                        items = kept;
                    }
                    if (items.isEmpty()) execAll(f.orElse(), out);
                    for (int idx = 0; idx < items.size(); idx++) {
                        Val item = items.get(idx);
                        var lf = new Frame();
                        bindLoopVars(lf, f, item);
                        var loop = new LinkedHashMap<String, Val>();
                        loop.put("index0", new Val.Int(idx));
                        loop.put("index", new Val.Int(idx + 1));
                        loop.put("first", new Val.Bool(idx == 0));
                        loop.put("last", new Val.Bool(idx == items.size() - 1));
                        loop.put("length", new Val.Int(items.size()));
                        loop.put(
                                "previtem",
                                idx > 0 ? items.get(idx - 1) : new Val.Undef("loop.previtem"));
                        loop.put(
                                "nextitem",
                                idx < items.size() - 1
                                        ? items.get(idx + 1)
                                        : new Val.Undef("loop.nextitem"));
                        lf.set("__loop__", new Val.Obj(loop, false));
                        try {
                            stack.addLast(lf);
                            execAll(f.body(), out);
                        } catch (LoopSignal signal) {
                            if (signal == LoopSignal.BREAK) break;
                        } finally {
                            stack.removeLast();
                        }
                    }
                }
                case SetNode s -> {
                    Val v = eval(s.value());
                    if (s.target() instanceof IdentNode id) scope().set(id.name(), v);
                    else if (s.target() instanceof MemberNode mm) {
                        Val obj = eval(mm.obj());
                        if (obj instanceof Val.Obj o && mm.prop() instanceof LitNode lp) {
                            o.set(String.valueOf(lp.val()), v);
                        }
                    }
                }
                case MacroNode m -> {
                    // register for name-based calls (with kwargs/defaults) ...
                    frame.macros.put(m.name(), m);
                    // ... and expose a positional Func value so `macro is defined` / passing it
                    // around still works
                    scope().set(
                                    m.name(),
                                    new Val.Func(m.name(), args -> invokeMacro(m, args, Map.of())));
                }
                case GenerationNode g -> { // transparent render + record the assistant span
                    int start = out.length();
                    execAll(g.body(), out);
                    generationSpans.add(new int[] {start, out.length()});
                }
                case BreakNode __ -> throw LoopSignal.BREAK;
                case ContinueNode __ -> throw LoopSignal.CONTINUE;
                default -> {}
            }
        }

        /** For-loop var binding: an Arr of >= 2 destructures into (var, var2), else single. */
        private static void bindLoopVars(Frame frame, ForNode f, Val item) {
            if (f.var2() != null && item instanceof Val.Arr a && a.v.size() >= 2) {
                frame.set(f.var(), a.v.get(0));
                frame.set(f.var2(), a.v.get(1));
            } else {
                frame.set(f.var(), item);
            }
        }

        /**
         * {@code {% break %}}/{@code {% continue %}} unwinding to the innermost for-loop. The
         * parser admits them only inside a loop body, so one always has a loop to land in.
         * Stackless singletons: control flow, not an error.
         */
        private static final class LoopSignal extends RuntimeException {
            static final LoopSignal BREAK = new LoopSignal(), CONTINUE = new LoopSignal();

            private LoopSignal() {
                super(null, null, false, false);
            }
        }

        /**
         * Invoke a macro, binding each parameter from (in priority order) a positional argument, a
         * keyword argument, its default expression, or undefined.
         */
        Val invokeMacro(MacroNode m, List<Val> args, Map<String, Val> kwargs) {
            if (macroDepth >= MAX_MACRO_DEPTH) {
                throw new IllegalArgumentException(
                        "[jinja] maximum macro recursion depth (" + MAX_MACRO_DEPTH + ") exceeded");
            }
            var mf = new Frame();
            for (int i = 0; i < m.params().size(); i++) {
                String p = m.params().get(i);
                Val v;
                if (i < args.size()) v = args.get(i);
                else if (kwargs.containsKey(p)) v = kwargs.get(p);
                else if (m.defaults().get(i) != null) v = eval(m.defaults().get(i));
                else v = new Val.Undef(p); // jinja2: `p is defined` is False, `{{ p }}` is empty
                mf.set(p, v);
            }
            var ms = new ArrayList<Frame>();
            ms.add(mf);
            return new Executor(frame, ms, macroDepth + 1).evalExprBlock(m.body());
        }

        void execAll(List<Node> nodes, StringBuilder out) {
            for (Node n : nodes) exec(n, out);
        }

        Val evalExprBlock(List<Node> nodes) {
            var out = new StringBuilder();
            execAll(nodes, out);
            return new Val.Str(out.toString());
        }

        Frame scope() {
            return stack.isEmpty() ? frame : stack.getLast();
        }

        Val eval(Node expr) {
            return switch (expr) {
                case BlockExpr b -> evalExprBlock(b.body()); // {% set x %}…{% endset %} body
                case LitNode l -> {
                    // list/dict/tuple literals carry element Nodes - evaluate them here
                    if (l.val() instanceof List<?> li) {
                        var out = new ArrayList<Val>(li.size());
                        for (Object e : li) out.add(e instanceof Node n ? eval(n) : Val.of(e));
                        yield new Val.Arr(out);
                    }
                    if (l.val() instanceof Map<?, ?> mp) {
                        var out = new LinkedHashMap<String, Val>();
                        for (var e : mp.entrySet())
                            out.put(
                                    String.valueOf(e.getKey()),
                                    e.getValue() instanceof Node n
                                            ? eval(n)
                                            : Val.of(e.getValue()));
                        yield new Val.Obj(out); // a dict literal has .items()/.keys()/.get() too
                    }
                    yield Val.of(l.val());
                }
                case IdentNode id -> lookup(id.name());
                case BinNode b -> {
                    // and/or short-circuit like Python: `x is defined and x | length > 0` must
                    // never evaluate the right side on an undefined x
                    Val l = eval(b.left());
                    if (b.op().equals("and")) yield l.truthy() ? eval(b.right()) : l;
                    if (b.op().equals("or")) yield l.truthy() ? l : eval(b.right());
                    yield evalBin(b.op(), l, eval(b.right()));
                }
                case UnaNode u -> evalUnary(u.op(), eval(u.arg()));
                case FilterNode f -> {
                    Val v = eval(f.operand());
                    var a = new ArrayList<Val>();
                    var kw = new LinkedHashMap<String, Val>();
                    for (Node n : f.args()) {
                        if (n instanceof BinNode b && "kwarg".equals(b.op())) {
                            String k =
                                    b.left() instanceof IdentNode id
                                            ? id.name()
                                            : eval(b.left()).asStr();
                            kw.put(k, eval(b.right()));
                        } else {
                            a.add(eval(n));
                        }
                    }
                    yield applyFilter(f.name(), v, a, kw);
                }
                case MemberNode m -> evalMember(eval(m.obj()), m);
                case CallNode c -> {
                    Val callee = eval(c.callee());
                    var args = new ArrayList<Val>();
                    var kwargs = new LinkedHashMap<String, Val>();
                    for (Node n : c.args()) {
                        if (n instanceof BinNode b && "kwarg".equals(b.op())) {
                            String k =
                                    b.left() instanceof IdentNode id
                                            ? id.name()
                                            : eval(b.left()).asStr();
                            kwargs.put(k, eval(b.right()));
                        } else {
                            args.add(eval(n));
                        }
                    }
                    String calleeName = c.callee() instanceof IdentNode id ? id.name() : null;
                    // user macros bind by name so defaults and keyword arguments work
                    if (calleeName != null && frame.macros.containsKey(calleeName))
                        yield invokeMacro(frame.macros.get(calleeName), args, kwargs);
                    // namespace(...) keeps its kwargs as a typed object, so numeric/boolean fields
                    // survive (e.g. `{% set ns = namespace(count=0) %}` stays an int, letting
                    // `ns.count + 1` add rather than concatenate "0" + "1").
                    if (!(callee instanceof Val.Func) && "namespace".equals(calleeName))
                        yield new Val.Obj(new LinkedHashMap<>(kwargs), false);
                    // Other callables take kwargs as trailing "name=value" strings (legacy shape).
                    for (var e : kwargs.entrySet())
                        args.add(new Val.Str(e.getKey() + "=" + e.getValue().asStr()));
                    if (callee instanceof Val.Func f) {
                        yield f.fn().call(args);
                    }
                    if (calleeName != null) {
                        yield callFunction(calleeName, args);
                    }
                    // calling a value that is not a function (string/array methods with
                    // parentheses, `s.strip()`, dispatch before this and work; the paren-less
                    // `s.strip` is a function VALUE and renders as one)
                    throw unsupported("call of a non-function value");
                }
                case TestNode t -> {
                    Val v = eval(t.operand());
                    boolean r = applyTest(t.name(), v);
                    yield new Val.Bool(t.negate() ? !r : r);
                }
                case OutputNode o -> eval(o.expr());
                // ternary: yields the chosen branch's VALUE (not its rendered text); a missing
                // else yields undefined, per Jinja
                case CondNode c ->
                        eval(c.test()).truthy()
                                ? eval(c.then())
                                : (c.orElse() == null ? new Val.Undef("") : eval(c.orElse()));
                case IfNode i ->
                        eval(i.test()).truthy() ? evalBlockExpr(i.body()) : evalBlockExpr(i.alt());
                default -> Val.NONE;
            };
        }

        Val evalBlockExpr(List<Node> nodes) {
            var out = new StringBuilder();
            execAll(nodes, out);
            return new Val.Str(out.toString());
        }

        Val lookup(String name) {
            for (int i = stack.size() - 1; i >= 0; i--) {
                Frame f = stack.get(i);
                // a name BOUND to undefined (a macro parameter the call left out) shadows the
                // globals like any other binding; only an absent name falls through
                if (f.vars.containsKey(name)) return f.vars.get(name);
                Val v = f.get(name);
                if (!(v instanceof Val.Undef)) return v;
            }
            return frame.get(name);
        }

        Val evalBin(String op, Val l, Val r) {
            return switch (op) {
                case "+" -> {
                    if (l.isString() || r.isString()) yield new Val.Str(l.asStr() + r.asStr());
                    if (l instanceof Val.Arr a && r instanceof Val.Arr b) {
                        var joined = new ArrayList<Val>(a.v());
                        joined.addAll(b.v());
                        yield new Val.Arr(joined); // list concatenation, the ns.items + [x] idiom
                    }
                    yield arith(l, r, Long::sum, Double::sum);
                }
                case "-" -> arith(l, r, (a, b) -> a - b, (a, b) -> a - b);
                case "*" -> arith(l, r, (a, b) -> a * b, (a, b) -> a * b);
                case "/" -> new Val.Flt(toNum(l) / toNum(r)); // true division, a float in Python 3
                case "%" ->
                        arith(
                                l,
                                r,
                                Math::floorMod,
                                (a, b) -> a - b * Math.floor(a / b)); // Python's sign rule
                case "~" -> new Val.Str(l.asStr() + r.asStr());
                case "==" -> new Val.Bool(eq(l, r));
                case "!=" -> new Val.Bool(!eq(l, r));
                case "<" -> new Val.Bool(compare(l, r) < 0);
                case ">" -> new Val.Bool(compare(l, r) > 0);
                case "<=" -> new Val.Bool(compare(l, r) <= 0);
                case ">=" -> new Val.Bool(compare(l, r) >= 0);
                // and/or return an OPERAND (Python/Jinja semantics), not a coerced bool - this is
                // what makes the common `x or 'default'` / `a.get('k') or fallback` idiom work.
                case "and" -> l.truthy() ? r : l;
                case "or" -> l.truthy() ? l : r;
                case "in" -> new Val.Bool(contains(r, l));
                case "notin" -> new Val.Bool(!contains(r, l));
                default -> Val.NONE;
            };
        }

        /** Two strings order lexicographically ({@code '10' < '9'}); anything else numerically. */
        static int compare(Val l, Val r) {
            if (l instanceof Val.Str a && r instanceof Val.Str b) return a.v.compareTo(b.v);
            double x = toNum(l), y = toNum(r); // not Double.compare: -0.0 equals 0.0 here
            return x < y ? -1 : x > y ? 1 : 0;
        }

        Val evalUnary(String op, Val arg) {
            if ("not".equals(op)) return new Val.Bool(!arg.truthy());
            return arg;
        }

        Val evalMember(Val obj, MemberNode mm) {
            if (mm.computed()) {
                if (mm.prop() instanceof SliceNode s) {
                    return slice(obj, eval(s.start()), eval(s.stop()), eval(s.step()));
                }
                Val key = eval(mm.prop());
                // integer subscript into a sequence/string (Python-style, negatives allowed)
                if ((obj instanceof Val.Arr || obj instanceof Val.Str) && isIntIndex(key))
                    return index(obj, (int) toNum(key));
                return access(obj, key.asStr());
            }
            String prop =
                    mm.prop() instanceof LitNode l
                            ? String.valueOf(l.val())
                            : eval(mm.prop()).asStr();
            return access(obj, prop);
        }

        static boolean isIntIndex(Val v) {
            return v instanceof Val.Int
                    || (v instanceof Val.Flt f
                            && f.v == Math.floor(f.v)
                            && !Double.isInfinite(f.v));
        }

        /** {@code seq[i]} with Python negative indexing; out-of-range yields undefined. */
        Val index(Val obj, int i) {
            if (obj instanceof Val.Arr a) {
                int n = a.v.size(), j = i < 0 ? i + n : i;
                return j >= 0 && j < n ? a.v.get(j) : new Val.Undef("index " + i);
            }
            String str = ((Val.Str) obj).v;
            int n = str.length(), j = i < 0 ? i + n : i;
            return j >= 0 && j < n
                    ? new Val.Str(String.valueOf(str.charAt(j)))
                    : new Val.Undef("index " + i);
        }

        Val access(Val obj, String prop) {
            return switch (obj) {
                case Val.Obj o -> o.get(prop);
                case Val.Str s -> dispatchStrMethod(s, prop);
                case Val.Arr a -> dispatchArrMethod(a, prop);
                default -> new Val.Undef(prop);
            };
        }

        /**
         * String methods resolve to callables so the standard {@code s.strip()} form works (and
         * they can take arguments, e.g. {@code s.startswith(x)}, {@code s.split(',')}).
         */
        Val dispatchStrMethod(Val.Str s, String m) {
            return switch (m) {
                // strip/split have method-specific no-arg behavior, so they stay bespoke ...
                // strip(chars): Python strips only those characters, and only from its own side(s)
                case "strip" -> new Val.Func("strip", a -> new Val.Str(strip(s.v, a, true, true)));
                case "lstrip" ->
                        new Val.Func("lstrip", a -> new Val.Str(strip(s.v, a, true, false)));
                case "rstrip" ->
                        new Val.Func("rstrip", a -> new Val.Str(strip(s.v, a, false, true)));
                case "split" -> new Val.Func("split", a -> pySplit(s.v, a));
                // ... the rest share their implementation with the identically-named filter
                case "lower", "upper", "capitalize", "startswith", "endswith", "replace" ->
                        new Val.Func(m, a -> applyFilter(m, s, a));
                case "title" -> new Val.Func("title", a -> new Val.Str(titleCase(s.asStr())));
                // unknown member: undefined (lenient, like Jinja) so `x.attr is defined` guards
                // work
                default -> new Val.Undef(m);
            };
        }

        /**
         * Python {@code str.strip/lstrip/rstrip([chars])}: trim any of {@code chars} from the
         * chosen end(s); no argument (or None) trims whitespace.
         */
        static String strip(String s, List<Val> args, boolean left, boolean right) {
            String chars = args.isEmpty() || args.get(0).isNone() ? null : expectStr(args.get(0));
            int a = 0, b = s.length();
            while (left && a < b && stripped(s.charAt(a), chars)) a++;
            while (right && b > a && stripped(s.charAt(b - 1), chars)) b--;
            return s.substring(a, b);
        }

        private static boolean stripped(char c, String chars) {
            return chars == null ? Character.isWhitespace(c) : chars.indexOf(c) >= 0;
        }

        /**
         * Python {@code str.split(sep=None, maxsplit=-1)}: with a separator, at most {@code
         * maxsplit} cuts and empty fields kept; without one, runs of whitespace separate and the
         * leading run is dropped (the unsplit remainder keeps its trailing whitespace).
         */
        static Val pySplit(String s, List<Val> args) {
            Val sep = args.isEmpty() ? Val.NONE : args.get(0);
            int max = args.size() > 1 ? (int) expectLong(args.get(1)) : -1;
            var parts = new ArrayList<Val>();
            if (!sep.isNone()) {
                String d = expectStr(sep);
                if (d.isEmpty()) throw new RuntimeException("[jinja] split: empty separator");
                for (String p : s.split(Pattern.quote(d), max < 0 ? -1 : max + 1))
                    parts.add(new Val.Str(p));
                return new Val.Arr(parts);
            }
            int i = 0, n = s.length();
            while (true) {
                while (i < n && Character.isWhitespace(s.charAt(i))) i++;
                if (i == n) break;
                if (max >= 0 && parts.size() == max) {
                    parts.add(new Val.Str(s.substring(i)));
                    break;
                }
                int j = i;
                while (j < n && !Character.isWhitespace(s.charAt(j))) j++;
                parts.add(new Val.Str(s.substring(i, j)));
                i = j;
            }
            return new Val.Arr(parts);
        }

        Val dispatchArrMethod(Val.Arr a, String m) {
            return switch (m) {
                // list.pop([index]): a CALLABLE, so naming it (`xs.pop`) mutates nothing and
                // `xs.pop()` / `xs.pop(0)` / `xs.pop(-1)` remove as Python does
                case "pop" ->
                        new Val.Func(
                                "pop",
                                args -> {
                                    int n = a.v.size();
                                    long i = args.isEmpty() ? -1 : expectLong(args.get(0));
                                    long j = i < 0 ? i + n : i;
                                    if (j < 0 || j >= n)
                                        throw new RuntimeException(
                                                "[jinja] pop index " + i + " out of range");
                                    return a.v.remove((int) j);
                                });
                // integer indexing is handled in evalMember; unknown members are undefined
                // (lenient)
                default -> new Val.Undef(m);
            };
        }

        /**
         * Python-style {@code seq[start:stop:step]} over an array or string; any bound may be
         * omitted (None) and step may be negative (e.g. {@code [::-1]} reverses).
         */
        Val slice(Val v, Val s, Val sp, Val st) {
            boolean isArr = v instanceof Val.Arr;
            List<Val> src = isArr ? ((Val.Arr) v).v : null;
            String str = isArr ? null : v.asStr();
            int len = isArr ? src.size() : str.length();
            int step = !st.isDefined() || st.isNone() ? 1 : (int) toNum(st);
            if (step == 0) throw unsupported("slice with step 0");
            boolean noStart = !s.isDefined() || s.isNone();
            boolean noStop = !sp.isDefined() || sp.isNone();
            int start = noStart ? (step > 0 ? 0 : len - 1) : sliceBound((int) toNum(s), len, step);
            int stop = noStop ? (step > 0 ? len : -1) : sliceBound((int) toNum(sp), len, step);
            // single pass straight into the result (no intermediate list of boxed indices)
            var out = isArr ? new ArrayList<Val>() : null;
            var sb = isArr ? null : new StringBuilder();
            for (int i = start; step > 0 ? i < stop : i > stop; i += step) {
                if (i < 0 || i >= len) continue;
                if (isArr) out.add(src.get(i));
                else sb.append(str.charAt(i));
            }
            return isArr ? new Val.Arr(out) : new Val.Str(sb.toString());
        }

        /**
         * Normalize a slice bound (add len if negative, then clamp per Python: [0,len] for a
         * forward step, [-1,len-1] for a backward step).
         */
        static int sliceBound(int i, int len, int step) {
            if (i < 0) i += len;
            return step > 0 ? Math.clamp(i, 0, len) : Math.clamp(i, -1, len - 1);
        }

        static boolean eq(Val a, Val b) {
            // Python: a string equals only an equal string; numbers and booleans compare by
            // value across int/float/bool (1 == 1.0, True == 1); None equals None only
            if (a instanceof Val.Str || b instanceof Val.Str)
                return a instanceof Val.Str sa && b instanceof Val.Str sb && sa.v.equals(sb.v);
            Double na = number(a), nb = number(b);
            if (na != null && nb != null) return na.doubleValue() == nb.doubleValue();
            if (a instanceof Val.None && b instanceof Val.None) return true;
            if (a instanceof Val.None || b instanceof Val.None) return false;
            return a.asStr().equals(b.asStr());
        }

        private static Double number(Val v) {
            if (v instanceof Val.Int i) return (double) i.v;
            if (v instanceof Val.Flt f) return f.v;
            if (v instanceof Val.Bool b) return b.v ? 1.0 : 0.0;
            return null;
        }

        static boolean contains(Val container, Val item) {
            if (container instanceof Val.Str s) return s.v.contains(item.asStr());
            if (container instanceof Val.Arr a) {
                for (Val v : a.v()) if (eq(v, item)) return true;
            }
            if (container instanceof Val.Obj o) return o.v.containsKey(item.asStr());
            return false;
        }

        /** Python's numeric tower in miniature: two ints stay an int, anything else is a float. */
        static Val arith(Val l, Val r, LongBinaryOperator ints, DoubleBinaryOperator floats) {
            if (l instanceof Val.Int a && r instanceof Val.Int b) {
                return new Val.Int(ints.applyAsLong(a.v(), b.v()));
            }
            return new Val.Flt(floats.applyAsDouble(toNum(l), toNum(r)));
        }

        static double toNum(Val v) {
            return switch (v) {
                case Val.Int i -> (double) i.v;
                case Val.Flt f -> f.v;
                case Val.Bool b -> b.v ? 1.0 : 0.0;
                default -> {
                    try {
                        yield Double.parseDouble(v.asStr());
                    } catch (NumberFormatException __) {
                        yield 0.0;
                    }
                }
            };
        }
    }

    /** Python str.title(): each letter run starts uppercase, the rest lowercase. */
    private static String titleCase(String text) {
        StringBuilder b = new StringBuilder(text.length());
        boolean start = true;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            b.append(start ? Character.toUpperCase(c) : Character.toLowerCase(c));
            start = !Character.isLetter(c);
        }
        return b.toString();
    }
}

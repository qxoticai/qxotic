package com.qxotic.jinfer.chat;

import com.qxotic.format.json.Json;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The one place the external JSON library meets the engine's value model: {@code Json.NULL} maps to
 * Java {@code null}, and decimals to {@code double}.
 */
public final class JsonCodec {
    private static final Json.ParseOptions OPTIONS =
            Json.ParseOptions.defaults().decimalsAsBigDecimal(false);
    private static final Json.ParseOptions STRICT_OPTIONS =
            Json.ParseOptions.defaults().decimalsAsBigDecimal(false).failOnDuplicateKeys(true);

    private JsonCodec() {}

    /**
     * Parses JSON into deeply unmodifiable maps (in document order) and lists, with Java {@code
     * null} for JSON null. Integers are {@link Long} when they fit the signed 64-bit range,
     * otherwise {@link java.math.BigInteger}; decimals are {@link Double}.
     */
    public static Object parse(String text) {
        return JsonValues.freeze(fromLibrary(Json.parse(text, OPTIONS)));
    }

    /**
     * As {@link #parse(String)}, rejecting duplicate object keys and leaving the parsed maps and
     * lists mutable for server request decoding.
     */
    public static Object parseStrictMutable(String text) {
        return fromLibrary(Json.parse(text, STRICT_OPTIONS));
    }

    /**
     * Serializes an engine value; a Java {@code null} inside a map or list is JSON {@code null}.
     */
    public static String stringify(Object value) {
        return Json.stringify(toLibrary(value));
    }

    /**
     * As {@link #stringify(Object)}; {@code pretty} writes a member or an element a line, indented
     * by two spaces - the JSON a model reads when a value is put to it as text.
     */
    public static String stringify(Object value, boolean pretty) {
        return Json.stringify(toLibrary(value), pretty);
    }

    /** Json.NULL -> Java null, in place (the parser's containers are mutable). */
    private static Object fromLibrary(Object value) {
        if (value == Json.NULL) {
            return null;
        }
        if (value instanceof Map<?, ?> map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> object = (Map<String, Object>) map;
            for (Map.Entry<String, Object> entry : object.entrySet()) {
                entry.setValue(fromLibrary(entry.getValue()));
            }
        } else if (value instanceof List<?> list) {
            @SuppressWarnings("unchecked")
            List<Object> array = (List<Object>) list;
            array.replaceAll(JsonCodec::fromLibrary);
        }
        return value;
    }

    /** Java null -> Json.NULL, plus the lenient coercions the previous printer had. */
    private static Object toLibrary(Object value) {
        if (value == null) {
            return Json.NULL;
        }
        if (value instanceof String || value instanceof Number || value instanceof Boolean) {
            return value;
        }
        if (value instanceof Map<?, ?> map) {
            Map<String, Object> object = LinkedHashMap.newLinkedHashMap(map.size());
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                object.put(String.valueOf(entry.getKey()), toLibrary(entry.getValue()));
            }
            return object;
        }
        if (value instanceof Iterable<?> iterable) {
            List<Object> array = new ArrayList<>();
            for (Object item : iterable) {
                array.add(toLibrary(item));
            }
            return array;
        }
        return String.valueOf(value);
    }
}

package com.qxotic.jinfer.server;

import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Server JSON entry points delegating parsing/serialization to {@link
 * com.qxotic.jinfer.chat.JsonCodec}.
 */
final class JsonCodec {

    private JsonCodec() {}

    static Object parse(String text) {
        return com.qxotic.jinfer.chat.JsonCodec.parseStrictMutable(text);
    }

    static Object parse(byte[] bytes) {
        try {
            String text =
                    StandardCharsets.UTF_8
                            .newDecoder()
                            .onMalformedInput(CodingErrorAction.REPORT)
                            .onUnmappableCharacter(CodingErrorAction.REPORT)
                            .decode(ByteBuffer.wrap(bytes))
                            .toString();
            return parse(text);
        } catch (CharacterCodingException e) {
            throw new IllegalArgumentException("request body is not valid UTF-8");
        }
    }

    /** A JSON object whose keys serialize in the order written, unlike {@code Map.of}'s. */
    static Map<String, Object> object(Object... keysAndValues) {
        Map<String, Object> object = new LinkedHashMap<>();
        for (int i = 0; i < keysAndValues.length; i += 2)
            object.put((String) keysAndValues[i], keysAndValues[i + 1]);
        return object;
    }

    static String stringify(Object value) {
        return com.qxotic.jinfer.chat.JsonCodec.stringify(value);
    }
}

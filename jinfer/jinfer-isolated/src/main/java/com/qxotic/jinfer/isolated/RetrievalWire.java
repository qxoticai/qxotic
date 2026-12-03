package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.util.ArrayList;
import java.util.List;

/** The {@code llm} service's embedding and reranking payloads (see {@link ChatWire}). */
final class RetrievalWire {

    private RetrievalWire() {}

    /** What the parent learns of a loaded embedder. */
    record EmbedderInfo(
            String name,
            int dimension,
            int minimumDimension,
            int contextCapacity,
            String queryPrefix,
            String documentPrefix,
            List<String> modalities) {}

    static void writeInfo(Wire.Writer w, EmbedderInfo info) {
        w.string(info.name())
                .i32(info.dimension())
                .i32(info.minimumDimension())
                .i32(info.contextCapacity())
                .string(info.queryPrefix())
                .string(info.documentPrefix())
                .i32(info.modalities().size());
        info.modalities().forEach(w::string);
    }

    static EmbedderInfo readEmbedderInfo(Wire.Reader r) {
        String name = r.string();
        int dimension = r.i32();
        int minimum = r.i32();
        int capacity = r.i32();
        String query = r.string();
        String document = r.string();
        int n = r.i32();
        List<String> modalities = new ArrayList<>(n);
        for (int i = 0; i < n; i++) modalities.add(r.string());
        return new EmbedderInfo(
                name, dimension, minimum, capacity, query, document, List.copyOf(modalities));
    }

    /** What the parent learns of a loaded reranker. */
    record RerankerInfo(
            String name,
            int contextCapacity,
            String defaultInstruction,
            boolean hasInstructionSlot) {}

    static void writeInfo(Wire.Writer w, RerankerInfo info) {
        w.string(info.name())
                .i32(info.contextCapacity())
                .string(info.defaultInstruction())
                .bool(info.hasInstructionSlot());
    }

    static RerankerInfo readRerankerInfo(Wire.Reader r) {
        return new RerankerInfo(r.string(), r.i32(), r.string(), r.bool());
    }

    /** One input of text ({@link String}) and media ({@link Media}) parts, in order. */
    static void writeParts(Wire.Writer w, List<?> parts) {
        w.i32(parts.size());
        for (Object part : parts) {
            switch (part) {
                case String text -> w.i32(0).string(text);
                case Media media -> {
                    w.i32(1);
                    ChatWire.writeMedia(w, media);
                }
                default ->
                        throw new IllegalArgumentException(
                                "an embedding part is a String or a Media, not "
                                        + (part == null ? "null" : part.getClass().getName()));
            }
        }
    }

    static List<Object> readParts(Wire.Reader r) {
        int n = r.i32();
        if (n < 0) throw new IllegalArgumentException("negative count " + n);
        List<Object> parts = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            parts.add(
                    switch (r.i32()) {
                        case 0 -> r.string();
                        case 1 -> ChatWire.readMedia(r);
                        default -> throw new IllegalArgumentException("unknown part tag");
                    });
        }
        return parts;
    }

    static void writeStrings(Wire.Writer w, List<String> values) {
        w.i32(values.size());
        for (String s : values) w.string(s);
    }

    static List<String> readStrings(Wire.Reader r) {
        int n = r.i32();
        if (n < 0) throw new IllegalArgumentException("negative count " + n);
        List<String> values = new ArrayList<>(n);
        for (int i = 0; i < n; i++) values.add(r.string());
        return values;
    }
}

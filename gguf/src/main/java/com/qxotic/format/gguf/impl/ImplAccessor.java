package com.qxotic.format.gguf.impl;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import java.io.IOException;
import java.nio.channels.ReadableByteChannel;
import java.nio.channels.WritableByteChannel;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class ImplAccessor {
    private static final Pattern SPLIT_PART =
            Pattern.compile("(.+)-(\\d{5})-of-(\\d{5})(\\.gguf)", Pattern.CASE_INSENSITIVE);

    public static List<String> splitNames(String fileName) {
        Objects.requireNonNull(fileName, "fileName");
        int slash = Math.max(fileName.lastIndexOf('/'), fileName.lastIndexOf('\\'));
        String prefix = slash < 0 ? "" : fileName.substring(0, slash + 1);
        String base = slash < 0 ? fileName : fileName.substring(slash + 1);
        Matcher match = SPLIT_PART.matcher(base);
        if (!match.matches()) {
            return List.of(fileName);
        }
        int no = Integer.parseInt(match.group(2));
        int count = Integer.parseInt(match.group(3));
        if (count < 1 || no < 1 || no > count) {
            return List.of(fileName);
        }
        List<String> names = new ArrayList<>(count);
        for (int i = 1; i <= count; i++) {
            names.add(
                    prefix
                            + match.group(1)
                            + "-"
                            + String.format("%05d", i)
                            + "-of-"
                            + match.group(3)
                            + match.group(4));
        }
        return Collections.unmodifiableList(names);
    }

    public static List<Path> splitPaths(Path path) {
        Objects.requireNonNull(path, "path");
        Path fileName = path.getFileName();
        if (fileName == null) {
            return List.of(path);
        }
        String base = fileName.toString();
        List<String> names = splitNames(base);
        if (names.size() == 1 && names.get(0).equals(base)) {
            return List.of(path);
        }
        List<Path> paths = new ArrayList<>(names.size());
        for (String name : names) {
            paths.add(path.resolveSibling(name));
        }
        return Collections.unmodifiableList(paths);
    }

    public static Builder newBuilder() {
        return new BuilderImpl();
    }

    public static Builder newBuilder(GGUF gguf) {
        return BuilderImpl.fromExisting(gguf);
    }

    public static int defaultAlignment() {
        return ReaderImpl.ALIGNMENT_DEFAULT_VALUE;
    }

    public static String alignmentKey() {
        return ReaderImpl.ALIGNMENT_KEY;
    }

    public static GGUF read(ReadableByteChannel byteChannel) throws IOException {
        return new ReaderImpl().readImpl(byteChannel);
    }

    public static void write(GGUF gguf, WritableByteChannel byteChannel) throws IOException {
        WriterImpl.write(gguf, byteChannel);
    }

    public static void write(GGUF gguf, Path path) throws IOException {
        WriterImpl.write(gguf, path);
    }

    public static String toString(GGUF gguf, boolean showKeys, boolean showTensors) {
        return GGUFFormatter.toString(gguf, showKeys, showTensors);
    }

    public static String toString(
            GGUF gguf,
            boolean showKeys,
            boolean showTensors,
            int maxArrayElements,
            int maxStringLength) {
        return GGUFFormatter.toString(
                gguf, showKeys, showTensors, maxArrayElements, maxStringLength);
    }
}

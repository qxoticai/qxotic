package com.qxotic.jinfer;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * The invariant that makes ownership mean anything: <b>a State allocates only from the arena it was
 * given</b> ({@code memoryArena()}). Ownership is decided by the {@code newState} flavor and
 * implemented once in the boundary, so a family cannot get the FREEING wrong - but a family that
 * quietly allocated a buffer from an arena of its own would leave memory alive after {@code
 * close()}, and no ownership rule would catch it. That is not hypothetical: {@code
 * FlashAttention.Buffers}' decode scratch was on {@code ofAuto} in the old tree and survived every
 * state close until it was found.
 *
 * <p>So: no arena creation anywhere inside a State class body. Models, loaders and kernel scratch
 * holders may create arenas - they have their own lifetimes and their own reviews - which is why
 * this scans State bodies rather than whole files, and only the reactor's main sources.
 */
final class StateArenaDisciplineTest {

    private static final Pattern CLASS_DECL = Pattern.compile("\\bclass\\s+(\\w+)\\b([^{]*)\\{");
    private static final Pattern EXTENDS_STATE =
            Pattern.compile("\\bextends\\s+(?:ContextState|RuntimeState)\\b");
    private static final Pattern CREATES_ARENA =
            Pattern.compile(
                    "(?:Arena\\s*\\.\\s*(?:of\\w+|global)|Arenas\\s*\\.\\s*new\\w+)\\s*\\(");

    @Test
    void noStateCreatesItsOwnArena() throws IOException {
        List<Path> sources = mainSources();
        assertFalse(sources.isEmpty(), "sources not found above the working directory");

        List<String> offenders = new ArrayList<>();
        int scanned = 0;
        for (Path source : sources) {
            String code = stripCommentsAndLiterals(Files.readString(source));
            Matcher declaration = CLASS_DECL.matcher(code);
            while (declaration.find()) {
                String name = declaration.group(1);
                String header = stripTypeParameters(declaration.group(2));
                if (!name.endsWith("State") && !EXTENDS_STATE.matcher(header).find()) continue;
                scanned++;
                String body = classBody(code, declaration.end() - 1);
                Matcher creation = CREATES_ARENA.matcher(body);
                if (creation.find()) {
                    offenders.add(
                            source.getFileName()
                                    + " -> class "
                                    + name
                                    + " creates "
                                    + creation.group());
                }
            }
        }
        assertTrue(scanned > 1, "expected to scan several State classes, saw " + scanned);
        assertTrue(
                offenders.isEmpty(),
                "a State must allocate only from the arena it was given, so that close() frees"
                        + " everything it allocated:\n  "
                        + String.join("\n  ", offenders));
    }

    /**
     * Removes generic type parameters {@code <...>} so bounds like {@code <S extends ContextState>}
     * do not look like a superclass clause.
     */
    private static String stripTypeParameters(String header) {
        StringBuilder out = new StringBuilder(header.length());
        int depth = 0;
        for (int i = 0; i < header.length(); i++) {
            char c = header.charAt(i);
            if (c == '<') depth++;
            else if (c == '>' && depth > 0) depth--;
            else if (depth == 0) out.append(c);
        }
        return out.toString();
    }

    /**
     * Replaces comments, strings, text blocks and char literals with spaces so braces and calls
     * match code only.
     */
    private static String stripCommentsAndLiterals(String text) {
        StringBuilder out = new StringBuilder(text.length());
        int n = text.length();
        for (int i = 0; i < n; ) {
            char c = text.charAt(i);
            char next = i + 1 < n ? text.charAt(i + 1) : 0;
            if (c == '/' && next == '/') {
                while (i < n && text.charAt(i) != '\n') {
                    out.append(' ');
                    i++;
                }
            } else if (c == '/' && next == '*') {
                out.append("  ");
                i += 2;
                while (i < n
                        && !(text.charAt(i) == '*' && i + 1 < n && text.charAt(i + 1) == '/')) {
                    out.append(text.charAt(i) == '\n' ? '\n' : ' ');
                    i++;
                }
                if (i + 1 < n) {
                    out.append("  ");
                    i += 2;
                }
            } else if (c == '"'
                    && i + 2 < n
                    && text.charAt(i + 1) == '"'
                    && text.charAt(i + 2) == '"') {
                out.append("   ");
                i += 3;
                while (i < n) {
                    if (text.charAt(i) == '\\' && i + 1 < n) {
                        out.append("  ");
                        i += 2;
                    } else if (text.charAt(i) == '"'
                            && i + 2 < n
                            && text.charAt(i + 1) == '"'
                            && text.charAt(i + 2) == '"') {
                        out.append("   ");
                        i += 3;
                        break;
                    } else {
                        out.append(text.charAt(i) == '\n' ? '\n' : ' ');
                        i++;
                    }
                }
            } else if (c == '"' || c == '\'') {
                char quote = c;
                out.append(' ');
                i++;
                while (i < n) {
                    char ch = text.charAt(i);
                    out.append(ch == '\n' ? '\n' : ' ');
                    i++;
                    if (ch == '\\' && i < n) {
                        out.append(' ');
                        i++;
                    } else if (ch == quote) {
                        break;
                    }
                }
            } else {
                out.append(c);
                i++;
            }
        }
        return out.toString();
    }

    /** The source text between the brace at {@code open} and its match. */
    private static String classBody(String text, int open) {
        int depth = 0;
        for (int i = open; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '{') depth++;
            else if (c == '}' && --depth == 0) return text.substring(open, i + 1);
        }
        return text.substring(open);
    }

    /** The reactor's main sources. */
    private static List<Path> mainSources() throws IOException {
        for (Path dir = Path.of("").toAbsolutePath(); dir != null; dir = dir.getParent()) {
            Path core = dir.resolve("jinfer-core/src/main/java");
            if (Files.isDirectory(core)) {
                try (Stream<Path> tree = Files.walk(dir)) {
                    return tree.filter(p -> p.toString().endsWith(".java"))
                            .filter(p -> slashed(p).contains("/src/main/java/"))
                            .filter(p -> !slashed(p).contains("/target/"))
                            .toList();
                }
            }
        }
        return List.of();
    }

    /** The path with '/' separators, so the filters read the same on Windows. */
    private static String slashed(Path path) {
        return path.toString().replace('\\', '/');
    }
}

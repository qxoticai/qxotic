package com.qxotic.toknroll.hf;

import static java.nio.charset.StandardCharsets.UTF_8;

import com.qxotic.jinfer.fetch.Transport;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Pattern;

final class RepositoryArtifactCache {
    private static final String ROOT_PROPERTY = "toknroll.cache.root";
    private static final String ROOT_ENV = "TOKNROLL_CACHE_ROOT";

    private static final String HF_TOKEN_PROPERTY = "toknroll.huggingface.token";
    private static final String HF_TOKEN_ENV = "HF_TOKEN";
    private static final String MODELSCOPE_TOKEN_PROPERTY = "toknroll.modelscope.token";
    private static final String MODELSCOPE_TOKEN_ENV = "MODELSCOPE_TOKEN";
    private static final String DEFAULT_CACHE_DIR = "cache";
    private static final String HUGGINGFACE_ENDPOINT = "https://huggingface.co";
    private static final Pattern COMMIT_SHA = Pattern.compile("[0-9a-f]{40}");

    private static final Duration DEFAULT_DOWNLOAD_TIMEOUT =
            Duration.ofSeconds(Long.getLong("toknroll.downloadTimeoutSeconds", 300));

    private final Path cacheRoot;
    private final Transport transport;
    private final Duration downloadTimeout;
    private final String huggingFaceEndpoint;

    private RepositoryArtifactCache(
            Path cacheRoot,
            Duration downloadTimeout,
            String huggingFaceEndpoint,
            Transport transport) {
        this.cacheRoot = cacheRoot;
        this.downloadTimeout = downloadTimeout;
        this.huggingFaceEndpoint = huggingFaceEndpoint;
        this.transport = transport;
    }

    /**
     * The cache under the configured root, fetching through {@code transport}: the system's, or
     * offline.
     */
    static RepositoryArtifactCache create(Transport transport) {
        return new RepositoryArtifactCache(
                resolveCacheRoot(), DEFAULT_DOWNLOAD_TIMEOUT, HUGGINGFACE_ENDPOINT, transport);
    }

    static RepositoryArtifactCache create(Path cacheRoot) {
        return create(cacheRoot, DEFAULT_DOWNLOAD_TIMEOUT);
    }

    static RepositoryArtifactCache create(Path cacheRoot, Duration downloadTimeout) {
        return new RepositoryArtifactCache(
                cacheRoot.toAbsolutePath().normalize(),
                downloadTimeout,
                HUGGINGFACE_ENDPOINT,
                Transport.system());
    }

    /** Test seam: Hugging Face files resolve against {@code huggingFaceEndpoint}. */
    static RepositoryArtifactCache create(Path cacheRoot, Transport transport) {
        return new RepositoryArtifactCache(
                cacheRoot.toAbsolutePath().normalize(),
                DEFAULT_DOWNLOAD_TIMEOUT,
                HUGGINGFACE_ENDPOINT,
                transport);
    }

    static RepositoryArtifactCache create(Path cacheRoot, String huggingFaceEndpoint) {
        return new RepositoryArtifactCache(
                cacheRoot.toAbsolutePath().normalize(),
                DEFAULT_DOWNLOAD_TIMEOUT,
                huggingFaceEndpoint,
                Transport.system());
    }

    Path fetchUrl(String url, Map<String, List<String>> headers, boolean forceRefresh)
            throws IOException {
        Objects.requireNonNull(url, "url");
        String key = sha256(url);
        Path target =
                cacheRoot.resolve("repository-artifacts").resolve("url").resolve(key + ".bin");
        return fetchToPath("url", url, target, false, headers, forceRefresh);
    }

    /** Fetches and caches one file from a Hugging Face repository revision. */
    Path fetchHuggingFace(
            String user, String repository, String revision, String file, boolean forceRefresh)
            throws IOException {
        String resolvedRevision = normalizeRevision(revision);
        String url =
                huggingFaceEndpoint
                        + "/"
                        + requireSegment(user, "user")
                        + "/"
                        + requireSegment(repository, "repository")
                        + "/resolve/"
                        + resolvedRevision
                        + "/"
                        + normalizeFilePath(file);

        Path target =
                cacheRoot
                        .resolve("repository-artifacts")
                        .resolve("huggingface")
                        .resolve(requireSegment(user, "user"))
                        .resolve(requireSegment(repository, "repository"))
                        .resolve(resolvedRevision);
        target = appendRelative(target, normalizeFilePath(file));

        return fetchToPath(
                "huggingface",
                url,
                target,
                isImmutable(resolvedRevision),
                authHeaders(resolveToken(HF_TOKEN_PROPERTY, HF_TOKEN_ENV)),
                forceRefresh);
    }

    /**
     * Fetches and caches one file from a ModelScope repository revision.
     *
     * <p>When {@code revision} is {@code null}, ModelScope defaults to {@code master}. Explicit
     * revision strings (including {@code main}) are not rewritten.
     */
    Path fetchModelScope(
            String user, String repository, String revision, String file, boolean forceRefresh)
            throws IOException {
        String resolvedRevision = normalizeModelScopeRevision(revision);
        String url =
                "https://www.modelscope.cn/models/"
                        + requireSegment(user, "user")
                        + "/"
                        + requireSegment(repository, "repository")
                        + "/resolve/"
                        + resolvedRevision
                        + "/"
                        + normalizeFilePath(file);

        Path target =
                cacheRoot
                        .resolve("repository-artifacts")
                        .resolve("modelscope")
                        .resolve(requireSegment(user, "user"))
                        .resolve(requireSegment(repository, "repository"))
                        .resolve(resolvedRevision);
        target = appendRelative(target, normalizeFilePath(file));

        return fetchToPath(
                "modelscope",
                url,
                target,
                isImmutable(resolvedRevision),
                authHeaders(resolveToken(MODELSCOPE_TOKEN_PROPERTY, MODELSCOPE_TOKEN_ENV)),
                forceRefresh);
    }

    /**
     * Fetches {@code url} into {@code target}. Throws {@link FileNotFoundException} on HTTP 404 and
     * {@link NoSuchFileException} on a miss while offline (the transport's refusal). A 404 is
     * remembered only when {@code immutable} (a commit SHA): under a branch the file may appear
     * later.
     */
    private Path fetchToPath(
            String source,
            String url,
            Path target,
            boolean immutable,
            Map<String, List<String>> headers,
            boolean forceRefresh)
            throws IOException {
        Path normalizedTarget = target.toAbsolutePath().normalize();
        if (!forceRefresh && Files.exists(normalizedTarget)) {
            return normalizedTarget;
        }
        Path notFoundMarker =
                normalizedTarget.resolveSibling(
                        normalizedTarget.getFileName().toString() + ".notfound");
        if (immutable && !forceRefresh && Files.exists(notFoundMarker)) {
            throw new FileNotFoundException("[" + source + "] HTTP 404 (cached): " + url);
        }

        Files.createDirectories(normalizedTarget.getParent());
        Map<String, String> requestHeaders = new LinkedHashMap<>();
        if (headers != null) {
            for (Map.Entry<String, List<String>> e : headers.entrySet()) {
                if (e.getValue() != null
                        && !e.getValue().isEmpty()
                        && e.getValue().get(0) != null) {
                    requestHeaders.put(e.getKey(), e.getValue().get(0));
                }
            }
        }

        Path partial = staging(normalizedTarget);
        try (Transport.Response response =
                Transport.deadline(
                        transport.follow(URI.create(url), requestHeaders, downloadTimeout),
                        downloadTimeout)) {
            int status = response.status();
            if (status < 200 || status >= 300) {
                String message =
                        "[" + source + "] Failed to download " + url + " (HTTP " + status + ")";
                if (status == 404) {
                    if (immutable) {
                        Files.write(notFoundMarker, new byte[0]);
                    }
                    throw new FileNotFoundException(message);
                }
                throw new IOException(message);
            }
            Files.copy(response.body(), partial, StandardCopyOption.REPLACE_EXISTING);

            Files.deleteIfExists(notFoundMarker);
            Files.move(
                    partial,
                    normalizedTarget,
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
            return normalizedTarget;
        } finally {
            Files.deleteIfExists(partial);
        }
    }

    private static final AtomicLong STAGED = new AtomicLong();

    /**
     * The target's staging file, next to it: its pid and a count, which only a stale file of an
     * earlier process with the same pid can hold, and that one is overwritten. No random name: a
     * SecureRandom is the security providers, in a native image. The pid is read at use, as a
     * static would be the image builder's.
     */
    private static Path staging(Path target) {
        return target.resolveSibling(
                target.getFileName()
                        + "."
                        + ProcessHandle.current().pid()
                        + "-"
                        + STAGED.incrementAndGet()
                        + ".partial");
    }

    private static Map<String, List<String>> authHeaders(String token) {
        if (token == null || token.isBlank()) {
            return Map.of();
        }
        Map<String, List<String>> headers = new LinkedHashMap<>();
        headers.put("Authorization", List.of("Bearer " + token));
        return headers;
    }

    private static Path resolveCacheRoot() {
        String configured =
                firstNonBlank(System.getProperty(ROOT_PROPERTY), System.getenv(ROOT_ENV));
        if (configured != null) {
            return Path.of(configured).toAbsolutePath().normalize();
        }

        String home = System.getProperty("user.home", ".");
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            String localAppData = System.getenv("LOCALAPPDATA");
            if (localAppData != null && !localAppData.isBlank()) {
                return Path.of(localAppData, "qxotic", "toknroll", DEFAULT_CACHE_DIR);
            }
            return Path.of(home, "AppData", "Local", "qxotic", "toknroll", DEFAULT_CACHE_DIR);
        }
        if (os.contains("mac")) {
            return Path.of(home, "Library", "Caches", "qxotic", "toknroll", DEFAULT_CACHE_DIR);
        }
        String xdg = System.getenv("XDG_CACHE_HOME");
        if (xdg != null && !xdg.isBlank()) {
            return Path.of(xdg, "qxotic", "toknroll", DEFAULT_CACHE_DIR);
        }
        return Path.of(home, ".cache", "qxotic", "toknroll", DEFAULT_CACHE_DIR);
    }

    private static boolean isImmutable(String revision) {
        return COMMIT_SHA.matcher(revision).matches();
    }

    private static String normalizeRevision(String revision) {
        return revision == null ? "main" : requireSegment(revision, "revision");
    }

    /**
     * Normalizes a ModelScope revision.
     *
     * <p>{@code null -> master}. Blank or invalid path segments are rejected.
     */
    private static String normalizeModelScopeRevision(String revision) {
        return revision == null ? "master" : requireSegment(revision, "revision");
    }

    private static String requireSegment(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        if (value.equals(".")
                || value.contains("/")
                || value.contains("\\")
                || value.contains("..")
                || value.contains("?")
                || value.contains("#")
                || value.contains(":")) {
            throw new IllegalArgumentException(
                    name + " contains invalid path characters: " + value);
        }
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c <= 0x20 || c == 0x7F) {
                throw new IllegalArgumentException(
                        name + " contains invalid path characters: " + value);
            }
        }
        return value;
    }

    private static String normalizeFilePath(String file) {
        if (file == null || file.isBlank()) {
            throw new IllegalArgumentException("file must not be blank");
        }
        String normalized = file.replace('\\', '/');
        if (normalized.startsWith("/") || normalized.contains("..")) {
            throw new IllegalArgumentException("file contains invalid path segments: " + file);
        }
        return normalized;
    }

    private static Path appendRelative(Path root, String relativeFilePath) {
        Path out = root;
        for (String segment : relativeFilePath.split("/")) {
            if (segment.isEmpty() || ".".equals(segment) || "..".equals(segment)) {
                throw new IllegalArgumentException(
                        "Invalid file path segment: " + relativeFilePath);
            }
            out = out.resolve(segment);
        }
        return out;
    }

    private static String resolveToken(String propertyKey, String envKey) {
        return firstNonBlank(System.getProperty(propertyKey), System.getenv(envKey));
    }

    private static String firstNonBlank(String... values) {
        for (String value : values) {
            if (value != null && !value.isBlank()) {
                return value;
            }
        }
        return null;
    }

    private static String sha256(String input) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] bytes = digest.digest(input.getBytes(UTF_8));
            StringBuilder sb = new StringBuilder(bytes.length * 2);
            for (byte b : bytes) {
                sb.append(Character.forDigit((b >>> 4) & 0xF, 16));
                sb.append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 not available", e);
        }
    }
}

package com.qxotic.toknroll.gguf;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.fetch.Transport;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.ReadableByteChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

final class GGUFMetadataCache {
    private static final String ROOT_PROPERTY = "toknroll.cache.root";
    private static final String ROOT_ENV = "TOKNROLL_CACHE_ROOT";
    private static final String DEFAULT_CACHE_DIR = "cache";

    private static final String HF_TOKEN_PROPERTY = "toknroll.huggingface.token";
    private static final String HF_TOKEN_ENV = "HF_TOKEN";
    private static final String MODELSCOPE_TOKEN_PROPERTY = "toknroll.modelscope.token";
    private static final String MODELSCOPE_TOKEN_ENV = "MODELSCOPE_TOKEN";

    /**
     * The one Range request a header is read with, stopped where the header ends, so the ceiling
     * costs nothing: 32 MB holds every header on record (Gemma 4's 262k vocabulary is 16 MB).
     */
    private static final int MAX_RANGE_BYTES =
            Integer.getInteger("toknroll.gguf.maxMetadataBytes", 32 << 20);

    private static final Duration DEFAULT_DOWNLOAD_TIMEOUT =
            Duration.ofSeconds(Long.getLong("toknroll.downloadTimeoutSeconds", 300));

    private final Path cacheRoot;
    private final Transport transport;
    private final Duration downloadTimeout;

    private GGUFMetadataCache(Path cacheRoot, Transport transport) {
        this(cacheRoot, DEFAULT_DOWNLOAD_TIMEOUT, transport);
    }

    private GGUFMetadataCache(Path cacheRoot, Duration downloadTimeout, Transport transport) {
        this.cacheRoot = cacheRoot;
        this.downloadTimeout = downloadTimeout;
        this.transport = transport;
    }

    /**
     * The cache under the configured root, fetching through {@code transport}: the system's, or
     * offline.
     */
    static GGUFMetadataCache create(Transport transport) {
        return new GGUFMetadataCache(resolveCacheRoot(), transport);
    }

    static GGUFMetadataCache create(Path cacheRoot) {
        return create(cacheRoot, Transport.system());
    }

    static GGUFMetadataCache create(Path cacheRoot, Transport transport) {
        return new GGUFMetadataCache(cacheRoot.toAbsolutePath().normalize(), transport);
    }

    static GGUFMetadataCache create(Path cacheRoot, Duration downloadTimeout) {
        return new GGUFMetadataCache(
                cacheRoot.toAbsolutePath().normalize(), downloadTimeout, Transport.system());
    }

    Path fetchHuggingFace(
            String user, String repository, String revision, String ggufPath, boolean forceRefresh)
            throws IOException {
        String resolvedRevision = normalizeHuggingFaceRevision(revision);
        String normalizedFile = normalizeFilePath(ggufPath);
        String url =
                "https://huggingface.co/"
                        + requireSegment(user, "user")
                        + "/"
                        + requireSegment(repository, "repository")
                        + "/resolve/"
                        + resolvedRevision
                        + "/"
                        + normalizedFile;
        Path base =
                cacheRoot
                        .resolve("gguf-metadata")
                        .resolve("huggingface")
                        .resolve(requireSegment(user, "user"))
                        .resolve(requireSegment(repository, "repository"))
                        .resolve(resolvedRevision);
        Path target = metadataFilePath(base, normalizedFile);
        String token = resolveToken(HF_TOKEN_PROPERTY, HF_TOKEN_ENV);
        return fetchPartialMetadata("huggingface", url, target, token, forceRefresh);
    }

    Path fetchModelScope(
            String user, String repository, String revision, String ggufPath, boolean forceRefresh)
            throws IOException {
        String resolvedRevision = normalizeModelScopeRevision(revision);
        String normalizedFile = normalizeFilePath(ggufPath);
        String url =
                "https://www.modelscope.cn/models/"
                        + requireSegment(user, "user")
                        + "/"
                        + requireSegment(repository, "repository")
                        + "/resolve/"
                        + resolvedRevision
                        + "/"
                        + normalizedFile;
        Path base =
                cacheRoot
                        .resolve("gguf-metadata")
                        .resolve("modelscope")
                        .resolve(requireSegment(user, "user"))
                        .resolve(requireSegment(repository, "repository"))
                        .resolve(resolvedRevision);
        Path target = metadataFilePath(base, normalizedFile);
        String token = resolveToken(MODELSCOPE_TOKEN_PROPERTY, MODELSCOPE_TOKEN_ENV);
        return fetchPartialMetadata("modelscope", url, target, token, forceRefresh);
    }

    Path fetchPartialMetadata(
            String source, String url, Path target, String bearerToken, boolean forceRefresh)
            throws IOException {
        Path normalizedTarget = target.toAbsolutePath().normalize();
        if (!forceRefresh && Files.exists(normalizedTarget)) {
            if (hasGgufMagic(normalizedTarget)) return normalizedTarget;
            // a corrupt cache file is fetched again, as tiktoken refetches on a bad hash
            Files.deleteIfExists(normalizedTarget);
        }

        Files.createDirectories(normalizedTarget.getParent());

        Map<String, String> headers =
                bearerToken != null && !bearerToken.isBlank()
                        ? Map.of(
                                "Authorization",
                                "Bearer " + bearerToken,
                                "Range",
                                "bytes=0-" + (MAX_RANGE_BYTES - 1))
                        : Map.of("Range", "bytes=0-" + (MAX_RANGE_BYTES - 1));
        Transport.Response response =
                Transport.deadline(
                        transport.follow(URI.create(url), headers, downloadTimeout),
                        downloadTimeout);

        try (response) {
            int status = response.status();
            if (status < 200 || status >= 300) {
                throw new IOException(
                        "[" + source + "] Failed to download " + url + " (HTTP " + status + ")");
            }

            Path partial = staging(normalizedTarget);
            try {
                InputStream body = new BufferedInputStream(response.body(), 1 << 16);
                try (OutputStream tap =
                        new BufferedOutputStream(Files.newOutputStream(partial), 1 << 16)) {
                    ReadableByteChannel sourceChannel = Channels.newChannel(body);
                    TeeReadableByteChannel teeChannel =
                            new TeeReadableByteChannel(sourceChannel, tap, MAX_RANGE_BYTES);

                    GGUF.read(teeChannel);
                }

                Files.move(
                        partial,
                        normalizedTarget,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
                return normalizedTarget;
            } catch (RuntimeException e) {
                throw new IOException(
                        "[" + source + "] Failed to parse GGUF metadata from " + url, e);
            } finally {
                Files.deleteIfExists(partial);
            }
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

    /** Whether the file starts with "GGUF": a cached header without it fails at its magic. */
    private static boolean hasGgufMagic(Path file) throws IOException {
        try (InputStream in = Files.newInputStream(file)) {
            return Arrays.equals(in.readNBytes(4), new byte[] {'G', 'G', 'U', 'F'});
        }
    }

    static final class TeeReadableByteChannel implements ReadableByteChannel {
        private final ReadableByteChannel source;
        private final OutputStream tap;
        private final long maxBytes;
        private long totalBytes;
        private volatile boolean open = true;

        TeeReadableByteChannel(ReadableByteChannel source, OutputStream tap, long maxBytes) {
            this.source = source;
            this.tap = tap;
            this.maxBytes = maxBytes;
        }

        @Override
        public int read(ByteBuffer dst) throws IOException {
            int pos = dst.position();
            int n = source.read(dst);
            if (n > 0) {
                totalBytes += n;
                if (totalBytes > maxBytes) {
                    throw new IOException(
                            "GGUF metadata exceeds maximum size of " + maxBytes + " bytes");
                }
                byte[] copy = new byte[n];
                dst.position(pos);
                dst.get(copy);
                tap.write(copy);
            }
            return n;
        }

        @Override
        public boolean isOpen() {
            return open;
        }

        @Override
        public void close() throws IOException {
            open = false;
        }
    }

    private static String resolveToken(String propertyKey, String envKey) {
        String property = System.getProperty(propertyKey);
        if (property != null && !property.isBlank()) {
            return property;
        }
        String env = System.getenv(envKey);
        if (env != null && !env.isBlank()) {
            return env;
        }
        return null;
    }

    private static Path resolveCacheRoot() {
        String configured =
                firstNonBlank(System.getProperty(ROOT_PROPERTY), System.getenv(ROOT_ENV));
        if (configured != null) {
            return Path.of(configured).toAbsolutePath().normalize();
        }

        String home = System.getProperty("user.home", ".");
        String os = System.getProperty("os.name", "").toLowerCase();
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

    private static String firstNonBlank(String... values) {
        for (String value : values) {
            if (value != null && !value.isBlank()) {
                return value;
            }
        }
        return null;
    }

    private static String normalizeHuggingFaceRevision(String revision) {
        return revision == null ? "main" : requireSegment(revision, "revision");
    }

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
            throw new IllegalArgumentException("ggufPath must not be blank");
        }
        String normalized = file.replace('\\', '/');
        if (normalized.startsWith("/") || normalized.contains("..")) {
            throw new IllegalArgumentException("ggufPath contains invalid path segments: " + file);
        }
        if (!normalized.toLowerCase().endsWith(".gguf")) {
            throw new IllegalArgumentException("ggufPath must point to a .gguf file: " + file);
        }
        return normalized;
    }

    private static Path metadataFilePath(Path base, String ggufRelativePath) {
        Path out = base;
        for (String segment : (ggufRelativePath + ".metadata").split("/")) {
            if (segment.isEmpty() || ".".equals(segment) || "..".equals(segment)) {
                throw new IllegalArgumentException("Invalid ggufPath segment: " + ggufRelativePath);
            }
            out = out.resolve(segment);
        }
        return out;
    }
}

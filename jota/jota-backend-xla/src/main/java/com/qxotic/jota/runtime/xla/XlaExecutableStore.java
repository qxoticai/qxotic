package com.qxotic.jota.runtime.xla;

import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.stream.Stream;

/**
 * Serialized executables on disk ({@code PJRT_Executable_Serialize}), one file per program key. The
 * format belongs to the plugin build, so the directory is named after a fingerprint of the plugin
 * (path, size, modification time, C API and platform versions): another plugin never reads these
 * files. I/O failures only disable the store for the rest of the run.
 *
 * <p>The cache is bounded: once the files under the root (all plugin fingerprints together) exceed
 * {@code maxBytes}, the least recently used ones are deleted (a load refreshes a file's
 * modification time) down to 90% of the limit, keeping the file just written; emptied fingerprint
 * directories and temporary files left by an interrupted write (older than an hour) go too. The
 * size is tracked incrementally, so the directory is only scanned when the limit may be exceeded.
 */
final class XlaExecutableStore {

    private static final Logger LOG = Logger.getLogger(XlaExecutableStore.class.getName());

    /** Default bound of the whole cache root: 1 GiB. */
    static final long DEFAULT_MAX_BYTES = 1L << 30;

    private static final String SUFFIX = ".xlaexe";
    private static final long STALE_TMP_MILLIS = 3_600_000;

    private final Path root;
    private final Path dir;
    private final long maxBytes;
    private volatile boolean enabled;

    /** Bytes under the root, -1 until the first scan; guarded by {@code this}. */
    private long knownBytes = -1;

    /** Files deleted to respect the bound, for tests and diagnostics. */
    private long evictions;

    /** A store under {@code root} bounded to {@link #DEFAULT_MAX_BYTES}. */
    XlaExecutableStore(Path root, String pluginFingerprint) {
        this(root, pluginFingerprint, DEFAULT_MAX_BYTES);
    }

    /** A store under {@code root}, or a disabled one when {@code root} is null. */
    XlaExecutableStore(Path root, String pluginFingerprint, long maxBytes) {
        if (maxBytes <= 0) {
            throw new IllegalArgumentException("maxBytes must be positive: " + maxBytes);
        }
        this.root = root;
        this.dir = root == null ? null : root.resolve(pluginFingerprint);
        this.maxBytes = maxBytes;
        this.enabled = root != null;
    }

    static XlaExecutableStore disabled() {
        return new XlaExecutableStore(null, "");
    }

    long maxBytes() {
        return maxBytes;
    }

    synchronized long evictions() {
        return evictions;
    }

    /**
     * A byte count: a number with an optional {@code k}, {@code m} or {@code g} suffix (powers of
     * 1024), e.g. {@code 512m}.
     */
    static long parseSize(String text) {
        String t = text.strip().toLowerCase(Locale.ROOT);
        long unit = 1;
        if (t.endsWith("k") || t.endsWith("m") || t.endsWith("g")) {
            unit =
                    switch (t.charAt(t.length() - 1)) {
                        case 'k' -> 1L << 10;
                        case 'm' -> 1L << 20;
                        default -> 1L << 30;
                    };
            t = t.substring(0, t.length() - 1).strip();
        }
        try {
            long value = Math.multiplyExact(Long.parseLong(t), unit);
            if (value <= 0) {
                throw new NumberFormatException();
            }
            return value;
        } catch (NumberFormatException | ArithmeticException e) {
            throw new IllegalArgumentException(
                    "invalid size '" + text + "' (expected e.g. 1073741824, 512m or 1g)");
        }
    }

    boolean isEnabled() {
        return enabled;
    }

    Path directory() {
        return dir;
    }

    Optional<byte[]> load(String key) {
        if (!enabled) {
            return Optional.empty();
        }
        Path file = file(key);
        if (!Files.isRegularFile(file)) {
            return Optional.empty();
        }
        try {
            byte[] bytes = Files.readAllBytes(file);
            touch(file);
            return Optional.of(bytes);
        } catch (IOException e) {
            disable("cannot read " + file, e);
            return Optional.empty();
        }
    }

    void store(String key, byte[] bytes) {
        if (!enabled) {
            return;
        }
        Path file = file(key);
        try {
            Files.createDirectories(dir);
            Path tmp = Files.createTempFile(dir, key, ".tmp");
            Files.write(tmp, bytes);
            try {
                Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException e) {
            disable("cannot write " + file, e);
            return;
        }
        added(file, bytes.length);
    }

    /** Marks a file as recently used (best effort: a failure only weakens the LRU order). */
    private static void touch(Path file) {
        try {
            Files.setLastModifiedTime(file, FileTime.fromMillis(System.currentTimeMillis()));
        } catch (IOException e) {
            // read-only cache: entries are still usable
        }
    }

    /** Accounts for a new file and prunes when the bound may be exceeded. */
    private synchronized void added(Path newest, long size) {
        if (knownBytes >= 0) {
            knownBytes += size; // an overwrite over-counts: corrected by the next scan
            if (knownBytes <= maxBytes) {
                return;
            }
        }
        prune(newest);
    }

    /**
     * Scans the root and deletes the least recently used files down to 90% of the bound, keeping
     * {@code keep}; drops stale temporary files and emptied fingerprint directories.
     */
    synchronized void prune(Path keep) {
        if (!enabled) {
            return;
        }
        if (!Files.isDirectory(root)) {
            knownBytes = 0; // nothing stored yet
            return;
        }
        record Entry(Path file, long size, long lastUsed) {}
        List<Entry> entries = new ArrayList<>();
        long total = 0;
        long now = System.currentTimeMillis();
        try (Stream<Path> dirs = Files.list(root)) {
            for (Path d : dirs.filter(Files::isDirectory).toList()) {
                try (Stream<Path> files = Files.list(d)) {
                    for (Path f : files.filter(Files::isRegularFile).toList()) {
                        long size;
                        long lastUsed;
                        try {
                            size = Files.size(f);
                            lastUsed = Files.getLastModifiedTime(f).toMillis();
                        } catch (NoSuchFileException gone) {
                            continue; // removed meanwhile (another process pruning)
                        }
                        String name = f.getFileName().toString();
                        if (name.endsWith(".tmp")) {
                            if (now - lastUsed > STALE_TMP_MILLIS) {
                                Files.deleteIfExists(f);
                            }
                            continue;
                        }
                        if (name.endsWith(SUFFIX)) {
                            entries.add(new Entry(f, size, lastUsed));
                            total += size;
                        }
                    }
                }
            }
        } catch (IOException e) {
            disable("cannot scan " + root, e);
            return;
        }
        if (total > maxBytes) {
            long target = maxBytes / 10 * 9;
            entries.sort(Comparator.comparingLong(Entry::lastUsed));
            for (Entry entry : entries) {
                if (total <= target) {
                    break;
                }
                if (entry.file().equals(keep)) {
                    continue;
                }
                try {
                    Files.deleteIfExists(entry.file());
                    total -= entry.size();
                    evictions++;
                } catch (IOException e) {
                    disable("cannot delete " + entry.file(), e);
                    return;
                }
            }
            deleteEmptyDirectories();
        }
        knownBytes = total;
    }

    private void deleteEmptyDirectories() {
        try (Stream<Path> dirs = Files.list(root)) {
            for (Path d : dirs.filter(Files::isDirectory).toList()) {
                if (d.equals(dir)) {
                    continue;
                }
                try (Stream<Path> files = Files.list(d)) {
                    if (files.findAny().isPresent()) {
                        continue;
                    }
                }
                Files.deleteIfExists(d);
            }
        } catch (IOException e) {
            // another process may be writing there: leave it
        }
    }

    /** Removes an entry the plugin refused to load. */
    void delete(String key) {
        if (!enabled) {
            return;
        }
        try {
            Files.deleteIfExists(file(key));
        } catch (IOException e) {
            disable("cannot delete " + file(key), e);
        }
    }

    void disable(String reason, Throwable cause) {
        if (enabled) {
            enabled = false;
            LOG.log(Level.WARNING, "XLA executable disk cache disabled: " + reason, cause);
        }
    }

    private Path file(String key) {
        return dir.resolve(key + SUFFIX);
    }

    /**
     * The disk key of program {@code programKey} compiled for {@code device}: its id (the compile
     * options name it) and its kind, the device model ({@code "cpu"}, {@code "NVIDIA H100 80GB
     * HBM3"}...), since a GPU executable is compiled for one GPU model; a machine whose device 0 is
     * another model then misses instead of loading code built for the wrong one.
     */
    static String deviceKey(String programKey, PjrtDevice device) {
        return programKey + "-d" + device.id() + "-" + kindTag(device.kind());
    }

    /** {@code kind} lower-cased, with runs of other characters than letters and digits as one _. */
    static String kindTag(String kind) {
        String tag =
                kind.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "_").replaceAll("^_|_$", "");
        if (tag.isEmpty()) {
            return "unknown";
        }
        return tag.length() <= 48 ? tag : tag.substring(0, 48);
    }

    /** A short stable fingerprint of the plugin build and its C API / platform versions. */
    static String fingerprint(Path library, String apiVersion, String platformVersion) {
        StringBuilder sb = new StringBuilder();
        Path abs = library.toAbsolutePath().normalize();
        sb.append(abs).append('\n').append(apiVersion).append('\n').append(platformVersion);
        try {
            sb.append('\n')
                    .append(Files.size(abs))
                    .append('\n')
                    .append(Files.getLastModifiedTime(abs).toMillis());
        } catch (IOException e) {
            // the plugin was loaded from this path: size / time are a bonus, not required
        }
        try {
            byte[] digest =
                    MessageDigest.getInstance("SHA-256")
                            .digest(sb.toString().getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest, 0, 8);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}

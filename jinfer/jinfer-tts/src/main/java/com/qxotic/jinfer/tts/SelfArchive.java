package com.qxotic.jinfer.tts;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.channels.ReadableByteChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;
import org.apache.commons.compress.archivers.zip.ZipArchiveEntry;
import org.apache.commons.compress.archivers.zip.ZipFile;

/** Reads uncompressed entries from the ZIP overlay appended to an executable. */
final class SelfArchive implements AutoCloseable {
    private static final int MAX_SYMLINK_DEPTH = 8;
    private static final int MAX_SYMLINK_BYTES = 4096;
    private static final Pattern SAFE_SUFFIX = Pattern.compile("^\\.[A-Za-z0-9._-]{1,16}$");

    private final Path path;
    private final ZipFile zip;
    private final FileChannel channel;

    private SelfArchive(Path path, ZipFile zip, FileChannel channel) {
        this.path = path;
        this.zip = zip;
        this.channel = channel;
    }

    static SelfArchive open() throws IOException {
        Path self =
                ProcessHandle.current()
                        .info()
                        .command()
                        .map(Path::of)
                        .orElseThrow(() -> new IOException("cannot find the current executable"));
        return open(self);
    }

    static SelfArchive open(Path file) throws IOException {
        FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
        try {
            return new SelfArchive(file, new ZipFile.Builder().setPath(file).get(), channel);
        } catch (Throwable failure) {
            try {
                channel.close();
            } catch (IOException closeError) {
                failure.addSuppressed(closeError);
            }
            throw failure;
        }
    }

    /** The archive file itself: the executable, or the file named on the command line. */
    Path path() {
        return path;
    }

    FileChannel fileChannel() {
        return channel;
    }

    record Entry(String name, long offset, long size) {}

    Entry entry(String name) throws IOException {
        return resolve(name, name, new HashSet<>());
    }

    private Entry resolve(String name, String as, Set<String> seen) throws IOException {
        if (!seen.add(name)) throw new IOException("symlink cycle at " + name);
        if (seen.size() > MAX_SYMLINK_DEPTH) throw new IOException("symlinks too deep at " + name);
        ZipArchiveEntry entry = zip.getEntry(name);
        if (entry == null) throw new IOException("entry not found: " + name);
        if (entry.isDirectory()) throw new IOException("entry is a directory: " + name);
        if (entry.isUnixSymlink()) {
            String target;
            try (InputStream in = zip.getInputStream(entry)) {
                byte[] bytes = in.readNBytes(MAX_SYMLINK_BYTES + 1);
                if (bytes.length > MAX_SYMLINK_BYTES) {
                    throw new IOException("symlink target too long: " + name);
                }
                target = new String(bytes, StandardCharsets.UTF_8).trim();
            }
            String resolved = normalizeEntryPath(name, target);
            return resolve(resolved, as, seen);
        }
        if (entry.getMethod() != ZipArchiveEntry.STORED)
            throw new IOException("entry must be STORED to be mapped: " + name);
        long offset = entry.getDataOffset();
        long size = entry.getSize();
        long fileSize = channel.size();
        if (offset < 0 || size < 0 || offset > fileSize || size > fileSize - offset) {
            throw new IOException("entry out of archive bounds: " + name);
        }
        return new Entry(as, offset, size);
    }

    /** Pure POSIX {@code /} path resolver: identical on POSIX and Windows, never escapes root. */
    static String normalizeEntryPath(String fromEntry, String target) throws IOException {
        if (target.isEmpty() || target.indexOf('\0') >= 0 || target.indexOf('\\') >= 0) {
            throw new IOException("invalid symlink target: " + fromEntry + " -> " + target);
        }
        Deque<String> parts = new ArrayDeque<>();
        if (!target.startsWith("/")) {
            int lastSlash = fromEntry.lastIndexOf('/');
            if (lastSlash > 0) {
                for (String seg : fromEntry.substring(0, lastSlash).split("/", -1)) {
                    if (!seg.isEmpty() && !seg.equals(".")) {
                        if (seg.equals("..")) {
                            if (parts.isEmpty()) {
                                throw new IOException("invalid archive entry path: " + fromEntry);
                            }
                            parts.removeLast();
                        } else {
                            parts.addLast(seg);
                        }
                    }
                }
            }
        }
        for (String seg : target.split("/", -1)) {
            if (seg.isEmpty() || seg.equals(".")) continue;
            if (seg.equals("..")) {
                if (parts.isEmpty()) {
                    throw new IOException(
                            "symlink escapes archive: " + fromEntry + " -> " + target);
                }
                parts.removeLast();
            } else {
                parts.addLast(seg);
            }
        }
        if (parts.isEmpty()) {
            throw new IOException("invalid symlink target: " + fromEntry + " -> " + target);
        }
        return String.join("/", parts);
    }

    List<Entry> entries() {
        List<Entry> usable = new ArrayList<>();
        for (Enumeration<ZipArchiveEntry> entries = zip.getEntries(); entries.hasMoreElements(); ) {
            String name = entries.nextElement().getName();
            try {
                usable.add(entry(name));
            } catch (IOException ignored) {
                // Listings omit entries that cannot be mapped.
            }
        }
        usable.sort(Comparator.comparing(Entry::name));
        return usable;
    }

    /** A bounded, positional view of an entry that does not move or close the archive channel. */
    ReadableByteChannel channel(Entry entry) {
        return new ReadableByteChannel() {
            private long position;
            private boolean open = true;

            @Override
            public int read(ByteBuffer destination) throws IOException {
                if (!open) throw new IOException("entry channel is closed");
                if (position == entry.size()) return -1;
                int oldLimit = destination.limit();
                int count = (int) Math.min(destination.remaining(), entry.size() - position);
                destination.limit(destination.position() + count);
                try {
                    int read =
                            SelfArchive.this.channel.read(destination, entry.offset() + position);
                    if (read < 0)
                        throw new IOException("archive ended inside entry " + entry.name());
                    position += read;
                    return read;
                } finally {
                    destination.limit(oldLimit);
                }
            }

            @Override
            public boolean isOpen() {
                return open;
            }

            @Override
            public void close() {
                open = false;
            }
        };
    }

    Path extract(Entry entry) throws IOException {
        int slash = entry.name().lastIndexOf('/');
        String fileName = slash >= 0 ? entry.name().substring(slash + 1) : entry.name();
        int dot = fileName.lastIndexOf('.');
        String suffix = ".bin";
        if (dot >= 0) {
            String candidate = fileName.substring(dot);
            if (SAFE_SUFFIX.matcher(candidate).matches() && !candidate.contains("..")) {
                suffix = candidate;
            }
        }
        Path target = Files.createTempFile("jinfer-tts-", suffix);
        try (ReadableByteChannel source = channel(entry)) {
            Files.copy(
                    Channels.newInputStream(source), target, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            Files.deleteIfExists(target);
            throw e;
        }
        if (Files.size(target) != entry.size()) {
            Files.deleteIfExists(target);
            throw new IOException("short archive entry: " + entry.name());
        }
        return target;
    }

    @Override
    public void close() throws IOException {
        try (zip;
                channel) {
            // Both resources close even if the first close fails.
        }
    }
}

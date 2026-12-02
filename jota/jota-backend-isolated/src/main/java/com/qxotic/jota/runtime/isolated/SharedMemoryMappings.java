package com.qxotic.jota.runtime.isolated;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Keeps the files the other side created (through a {@link SharedMemoryPool}) mapped between calls,
 * so a reused file is not mapped again.
 *
 * <p>Every {@link #open} checks the file's identity (inode, or creation time where the file system
 * has no file key) and size: a path that now names another file is mapped again, never served from
 * a stale mapping. A mapping in use is never unmapped; least recently used ones beyond the
 * capacity, and ones whose file was deleted, are unmapped once no call uses them.
 */
public final class SharedMemoryMappings implements AutoCloseable {

    private final int capacity;
    private final Map<Path, Entry> entries = new LinkedHashMap<>(16, 0.75f, true);
    private long mapped;
    private long hits;

    private static final class Entry {
        final SharedMemoryFile file;
        final Object identity;
        int users;
        boolean dropped;

        Entry(SharedMemoryFile file, Object identity) {
            this.file = file;
            this.identity = identity;
        }
    }

    public SharedMemoryMappings(int capacity) {
        if (capacity < 0) {
            throw new IllegalArgumentException("capacity < 0");
        }
        this.capacity = capacity;
    }

    /** Maps {@code path}, or reuses its mapping; close the lease when the call is done. */
    public Lease open(Path path) {
        Objects.requireNonNull(path, "path");
        BasicFileAttributes attributes = attributes(path);
        Object identity = identity(attributes);
        synchronized (this) {
            Entry entry = entries.get(path);
            if (entry != null
                    && (!entry.identity.equals(identity)
                            || entry.file.size() != attributes.size())) {
                drop(path, entry);
                entry = null;
            }
            if (entry == null) {
                entry = new Entry(SharedMemoryFile.open(path), identity);
                entries.put(path, entry);
                mapped++;
                trim(path);
            } else {
                hits++;
            }
            entry.users++;
            return new Lease(entry);
        }
    }

    private static BasicFileAttributes attributes(Path path) {
        try {
            return Files.readAttributes(path, BasicFileAttributes.class);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Object identity(BasicFileAttributes attributes) {
        Object key = attributes.fileKey();
        return key != null ? key : attributes.creationTime();
    }

    /** Drops mappings beyond the capacity and those whose file is gone, except {@code keep}. */
    private void trim(Path keep) {
        List<Path> gone = new ArrayList<>();
        for (Path p : entries.keySet()) {
            if (!p.equals(keep) && !Files.exists(p)) {
                gone.add(p);
            }
        }
        gone.forEach(p -> drop(p, entries.get(p)));
        Iterator<Map.Entry<Path, Entry>> eldest = entries.entrySet().iterator();
        while (entries.size() > capacity && eldest.hasNext()) {
            Map.Entry<Path, Entry> e = eldest.next();
            if (e.getKey().equals(keep)) {
                continue;
            }
            eldest.remove();
            e.getValue().dropped = true;
            closeIfUnused(e.getValue());
        }
    }

    private void drop(Path path, Entry entry) {
        entries.remove(path);
        entry.dropped = true;
        closeIfUnused(entry);
    }

    private static void closeIfUnused(Entry entry) {
        if (entry.dropped && entry.users == 0) {
            entry.file.close();
        }
    }

    /** Files mapped so far. */
    public synchronized long mapped() {
        return mapped;
    }

    /** Opens served by an existing mapping. */
    public synchronized long hits() {
        return hits;
    }

    /** Mappings currently kept. */
    public synchronized int size() {
        return entries.size();
    }

    /** Unmaps everything not in use; the rest is unmapped when its lease is closed. */
    @Override
    public synchronized void close() {
        for (Entry e : List.copyOf(entries.values())) {
            e.dropped = true;
            closeIfUnused(e);
        }
        entries.clear();
    }

    /** One call's use of a mapping. */
    public final class Lease implements AutoCloseable {
        private final Entry entry;
        private boolean released;

        private Lease(Entry entry) {
            this.entry = entry;
        }

        /** The whole mapped file; valid until this lease is closed. */
        public MemorySegment segment() {
            return entry.file.segment();
        }

        @Override
        public void close() {
            synchronized (SharedMemoryMappings.this) {
                if (!released) {
                    released = true;
                    entry.users--;
                    closeIfUnused(entry);
                }
            }
        }
    }
}

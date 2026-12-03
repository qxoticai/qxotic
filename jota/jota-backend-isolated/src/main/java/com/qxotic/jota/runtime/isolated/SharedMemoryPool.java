package com.qxotic.jota.runtime.isolated;

import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Iterator;
import java.util.Objects;

/**
 * Reusable {@link SharedMemoryFile}s for the side that creates them (the parent), so a large call
 * does not pay a file creation, a truncate and a fresh mapping (page faults on every page) each
 * time.
 *
 * <p>Sizes are rounded up to a size class (multiples of an eighth of the size's power of two, and
 * of 1 MiB: at most 12.5% or 1 MiB is wasted); a released file goes back to an idle list bounded by
 * a file count and a byte total, the oldest idle files are closed (unmapped and deleted) first. A
 * lease is used by one call at a time; the contents of a reused file are whatever the last call
 * left there.
 *
 * <p>A call that failed must {@link Lease#discard()} its file: after a timeout or a cancel the
 * other side may still be writing into it, so it must never be handed to the next call.
 *
 * <p>The other side keeps its mappings in a {@link SharedMemoryMappings}, which notices a recycled
 * path by the file's identity.
 */
public final class SharedMemoryPool implements AutoCloseable {

    /** Smallest file the pool creates. */
    public static final long MIN_FILE_SIZE = 1L << 20;

    private final Path directory;
    private final int maxIdleFiles;
    private final long maxIdleBytes;
    private final Deque<SharedMemoryFile> idle = new ArrayDeque<>();
    private long idleBytes;
    private boolean closed;
    private long created;
    private long reused;

    /**
     * @param directory where the files are created
     * @param maxIdleFiles idle files kept for reuse
     * @param maxIdleBytes total size of the idle files kept; a larger file is closed on release
     */
    public SharedMemoryPool(Path directory, int maxIdleFiles, long maxIdleBytes) {
        this.directory = Objects.requireNonNull(directory, "directory");
        if (maxIdleFiles < 0 || maxIdleBytes < 0) {
            throw new IllegalArgumentException("negative limit");
        }
        this.maxIdleFiles = maxIdleFiles;
        this.maxIdleBytes = maxIdleBytes;
        // files of an earlier process killed before it could delete them would hold RAM forever
        SharedMemoryFile.deleteOrphans(directory);
    }

    /** In the default shared directory, keeping up to 4 idle files and 1 GiB. */
    public SharedMemoryPool() {
        this(SharedMemoryFile.defaultDirectory(), 4, 1L << 30);
    }

    /** The size of the file the pool uses for a request of {@code size} bytes. */
    public static long sizeClass(long size) {
        if (size <= 0) {
            throw new IllegalArgumentException("size must be > 0: " + size);
        }
        if (size <= MIN_FILE_SIZE) {
            return MIN_FILE_SIZE;
        }
        long granule = Math.max(MIN_FILE_SIZE, Long.highestOneBit(size) >>> 3);
        return Math.ceilDiv(size, granule) * granule;
    }

    /**
     * A file of at least {@code size} bytes, reused when one fits; close the lease to return it.
     */
    public Lease acquire(long size) {
        long wanted = sizeClass(size);
        synchronized (this) {
            if (closed) {
                throw new IllegalStateException("pool closed");
            }
            // the smallest idle file of the same class or up to a quarter bigger
            SharedMemoryFile best = null;
            for (SharedMemoryFile f : idle) {
                if (f.size() >= wanted
                        && f.size() <= wanted + wanted / 4
                        && (best == null || f.size() < best.size())) {
                    best = f;
                }
            }
            if (best != null) {
                idle.remove(best);
                idleBytes -= best.size();
                reused++;
                return new Lease(best);
            }
            created++;
        }
        return new Lease(SharedMemoryFile.create(directory, wanted));
    }

    private void release(SharedMemoryFile file, boolean reusable) {
        synchronized (this) {
            if (reusable && !closed && maxIdleFiles > 0 && file.size() <= maxIdleBytes) {
                idle.addFirst(file);
                idleBytes += file.size();
                // drop the least recently released files beyond the limits
                Iterator<SharedMemoryFile> oldest = idle.descendingIterator();
                while ((idle.size() > maxIdleFiles || idleBytes > maxIdleBytes)
                        && oldest.hasNext()) {
                    SharedMemoryFile f = oldest.next();
                    if (f == file) {
                        break;
                    }
                    oldest.remove();
                    idleBytes -= f.size();
                    f.close();
                }
                return;
            }
        }
        file.close();
    }

    /** Files created so far. */
    public synchronized long created() {
        return created;
    }

    /** Acquisitions served by an idle file. */
    public synchronized long reused() {
        return reused;
    }

    /** Idle files kept for reuse. */
    public synchronized int idleFiles() {
        return idle.size();
    }

    /** Closes (unmaps and deletes) the idle files; leases still out are closed on release. */
    @Override
    public void close() {
        synchronized (this) {
            closed = true;
            idle.forEach(SharedMemoryFile::close);
            idle.clear();
            idleBytes = 0;
        }
    }

    /** One call's use of a pooled file. */
    public final class Lease implements AutoCloseable {
        private final SharedMemoryFile file;
        private boolean released;

        private Lease(SharedMemoryFile file) {
            this.file = file;
        }

        public SharedMemoryFile file() {
            return file;
        }

        /** Closes (unmaps and deletes) the file instead of returning it: the call failed. */
        public void discard() {
            if (!released) {
                released = true;
                release(file, false);
            }
        }

        /** Returns the file to the pool, unless {@link #discard()} was called. Idempotent. */
        @Override
        public void close() {
            if (!released) {
                released = true;
                release(file, true);
            }
        }
    }
}

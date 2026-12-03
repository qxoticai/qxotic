package com.qxotic.jota.runtime.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SharedMemoryPoolTest {

    private static final long MIB = 1L << 20;

    @TempDir Path dir;

    @Test
    void sizeClassesWasteAtMostAnEighthOrOneMiB() {
        assertEquals(MIB, SharedMemoryPool.sizeClass(1));
        assertEquals(MIB, SharedMemoryPool.sizeClass(MIB));
        assertEquals(2 * MIB, SharedMemoryPool.sizeClass(MIB + 1));
        assertEquals(9 * MIB, SharedMemoryPool.sizeClass(8 * MIB + 1));
        assertEquals(1152 * MIB, SharedMemoryPool.sizeClass(1024 * MIB + 1));
        for (long s = 1; s < (1L << 40); s = s * 3 + 7) {
            long size = s;
            long c = SharedMemoryPool.sizeClass(size);
            assertTrue(c >= size);
            assertTrue(c - size < Math.max(MIB, size / 8 + 1), () -> size + " -> " + c);
        }
        assertThrows(IllegalArgumentException.class, () -> SharedMemoryPool.sizeClass(0));
    }

    @Test
    void releasedFilesAreReused() {
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 4, 64 * MIB)) {
            try (SharedMemoryPool.Lease a = pool.acquire(3 * MIB)) {
                Path first = a.file().path();
                // a second call at the same time gets its own file
                try (SharedMemoryPool.Lease b = pool.acquire(3 * MIB)) {
                    assertNotEquals(first, b.file().path());
                }
            }
            try (SharedMemoryPool.Lease c = pool.acquire(3 * MIB - 100)) {
                assertEquals(1, pool.idleFiles());
            }
            assertEquals(2, pool.created());
            assertEquals(1, pool.reused());
            // a much smaller request does not take a big file
            try (SharedMemoryPool.Lease d = pool.acquire(10)) {
                assertEquals(MIB, d.file().size());
            }
            assertEquals(3, pool.created());
        }
        assertEquals(0, countFiles(), "closing the pool deletes its files");
    }

    @Test
    void idleFilesAreBounded() {
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 2, 64 * MIB)) {
            SharedMemoryPool.Lease[] leases = new SharedMemoryPool.Lease[4];
            for (int i = 0; i < leases.length; i++) {
                leases[i] = pool.acquire(MIB);
            }
            for (SharedMemoryPool.Lease lease : leases) {
                lease.close();
            }
            assertEquals(2, pool.idleFiles());
            assertEquals(2, countFiles());
        }
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 4, 2 * MIB)) {
            pool.acquire(3 * MIB).close(); // bigger than the idle budget
            assertEquals(0, pool.idleFiles());
            assertEquals(0, countFiles());
        }
    }

    @Test
    void aDiscardedFileIsNeverReused() {
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 4, 64 * MIB)) {
            Path path;
            try (SharedMemoryPool.Lease lease = pool.acquire(MIB)) {
                path = lease.file().path();
                lease.discard(); // the call failed: the other side may still write into it
            }
            assertFalse(Files.exists(path));
            assertEquals(0, pool.idleFiles());
        }
    }

    @Test
    void mappingsAreReusedAndNoticeARecycledPath() throws Exception {
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 4, 64 * MIB);
                SharedMemoryMappings mappings = new SharedMemoryMappings(4)) {
            SharedMemoryPool.Lease lease = pool.acquire(MIB);
            Path path = lease.file().path();
            lease.file().segment().set(ValueLayout.JAVA_INT, 0, 42);
            try (SharedMemoryMappings.Lease m = mappings.open(path)) {
                assertEquals(42, m.segment().get(ValueLayout.JAVA_INT, 0));
                m.segment().set(ValueLayout.JAVA_INT, 4, 7); // the other side writes
            }
            assertEquals(7, lease.file().segment().get(ValueLayout.JAVA_INT, 4));
            try (SharedMemoryMappings.Lease m = mappings.open(path)) {
                assertEquals(42, m.segment().get(ValueLayout.JAVA_INT, 0));
            }
            assertEquals(1, mappings.mapped());
            assertEquals(1, mappings.hits());

            // the file goes away and another one appears under the same path
            lease.discard();
            try (SharedMemoryFile other = SharedMemoryFile.create(dir, MIB)) {
                Files.move(other.path(), path);
                other.segment().set(ValueLayout.JAVA_INT, 0, 99);
                try (SharedMemoryMappings.Lease m = mappings.open(path)) {
                    assertEquals(99, m.segment().get(ValueLayout.JAVA_INT, 0));
                }
                assertEquals(2, mappings.mapped());
                Files.deleteIfExists(path);
            }
        }
    }

    @Test
    void aMappingInUseIsNotUnmappedByEviction() {
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 8, 64 * MIB);
                SharedMemoryMappings mappings = new SharedMemoryMappings(1)) {
            SharedMemoryPool.Lease a = pool.acquire(MIB);
            SharedMemoryPool.Lease b = pool.acquire(MIB);
            SharedMemoryMappings.Lease inUse = mappings.open(a.file().path());
            try (SharedMemoryMappings.Lease other = mappings.open(b.file().path())) {
                assertEquals(1, mappings.size()); // a was evicted from the cache...
            }
            inUse.segment().set(ValueLayout.JAVA_LONG, 8, 5L); // ...but is still mapped
            assertEquals(5L, a.file().segment().get(ValueLayout.JAVA_LONG, 8));
            inUse.close();
            try (SharedMemoryMappings.Lease again = mappings.open(a.file().path())) {
                assertSame(SharedMemoryMappings.Lease.class, again.getClass());
            }
            assertEquals(3, mappings.mapped());
            a.close();
            b.close();
        }
    }

    @Test
    void filesOfADeadCreatorAreDeleted() throws Exception {
        long dead = deadPid();
        Path orphan = Files.createFile(dir.resolve("jota-shm-" + dead + "-123.bin"));
        Path mine = SharedMemoryFile.create(dir, 16).path();
        Path unrelated = Files.createFile(dir.resolve("other-" + dead + ".bin"));
        assertEquals(dead, SharedMemoryFile.creatorPid(orphan.getFileName().toString()));
        assertEquals(-1, SharedMemoryFile.creatorPid("jota-shm-x-1.bin"));
        try (SharedMemoryPool pool = new SharedMemoryPool(dir, 4, 64 * MIB)) {
            assertFalse(Files.exists(orphan));
            assertTrue(Files.exists(mine)); // this process is alive
            assertTrue(Files.exists(unrelated));
        }
        Files.delete(mine);
        Files.delete(unrelated);
    }

    /** The pid of a process that has exited. */
    private static long deadPid() throws Exception {
        Process p = new ProcessBuilder("true").start();
        p.waitFor();
        long pid = p.pid();
        assertTrue(ProcessHandle.of(pid).isEmpty());
        return pid;
    }

    private long countFiles() {
        try (var files = Files.list(dir)) {
            return files.count();
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }
}

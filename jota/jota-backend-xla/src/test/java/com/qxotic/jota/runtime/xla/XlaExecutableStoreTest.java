package com.qxotic.jota.runtime.xla;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class XlaExecutableStoreTest {

    @TempDir Path dir;

    @Test
    void storesLoadsAndDeletes() {
        XlaExecutableStore store = new XlaExecutableStore(dir, "abc");
        assertTrue(store.load("k").isEmpty());
        store.store("k", new byte[] {1, 2, 3});
        assertArrayEquals(new byte[] {1, 2, 3}, store.load("k").orElseThrow());
        assertEquals(dir.resolve("abc"), store.directory());
        store.store("k", new byte[] {4});
        assertArrayEquals(new byte[] {4}, store.load("k").orElseThrow());
        store.delete("k");
        assertTrue(store.load("k").isEmpty());
        assertTrue(store.isEnabled());
    }

    @Test
    void disabledStoreKeepsNothing() {
        XlaExecutableStore store = XlaExecutableStore.disabled();
        store.store("k", new byte[] {1});
        assertTrue(store.load("k").isEmpty());
        assertFalse(store.isEnabled());
    }

    @Test
    void unwritableDirectoryDisablesTheStore() throws IOException {
        Path file = Files.writeString(dir.resolve("not-a-dir"), "x");
        XlaExecutableStore store = new XlaExecutableStore(file, "abc");
        store.store("k", new byte[] {1});
        assertFalse(store.isEnabled());
    }

    @Test
    void fingerprintDependsOnPluginAndVersions() throws IOException {
        Path a = Files.writeString(dir.resolve("a.so"), "a");
        Path b = Files.writeString(dir.resolve("b.so"), "b");
        String fa = XlaExecutableStore.fingerprint(a, "0.81", "cpu");
        assertEquals(fa, XlaExecutableStore.fingerprint(a, "0.81", "cpu"));
        assertEquals(16, fa.length());
        assertNotEquals(fa, XlaExecutableStore.fingerprint(b, "0.81", "cpu"));
        assertNotEquals(fa, XlaExecutableStore.fingerprint(a, "0.82", "cpu"));
        assertNotEquals(fa, XlaExecutableStore.fingerprint(a, "0.81", "cpu 2"));
    }

    @Test
    void diskKeyNamesDeviceIdAndModel() {
        var h100 = new PjrtDevice(MemorySegment.NULL, 0, 0, "NVIDIA H100 80GB HBM3");
        var a100 = new PjrtDevice(MemorySegment.NULL, 0, 0, "NVIDIA A100-SXM4-40GB");
        assertEquals("p-d0-nvidia_h100_80gb_hbm3", XlaExecutableStore.deviceKey("p", h100));
        assertNotEquals(
                XlaExecutableStore.deviceKey("p", h100), XlaExecutableStore.deviceKey("p", a100));
        assertEquals(
                "p-d3-cpu",
                XlaExecutableStore.deviceKey("p", new PjrtDevice(MemorySegment.NULL, 3, 3, "cpu")));
        assertEquals("unknown", XlaExecutableStore.kindTag(" -- "));
        assertEquals(48, XlaExecutableStore.kindTag("x".repeat(100)).length());
    }

    /** Sets a file's last use {@code ageMillis} in the past. */
    private static void age(Path file, long ageMillis) throws IOException {
        Files.setLastModifiedTime(
                file, FileTime.fromMillis(System.currentTimeMillis() - ageMillis));
    }

    @Test
    void boundedCacheEvictsLeastRecentlyUsed() throws IOException {
        XlaExecutableStore store = new XlaExecutableStore(dir, "abc", 1000);
        store.store("a", new byte[300]);
        store.store("b", new byte[300]);
        store.store("c", new byte[300]);
        Path files = dir.resolve("abc");
        age(files.resolve("a.xlaexe"), 30_000);
        age(files.resolve("b.xlaexe"), 20_000);
        age(files.resolve("c.xlaexe"), 10_000);
        assertTrue(store.load("a").isPresent()); // a is now the most recently used
        store.store("d", new byte[300]); // 1200 > 1000: prune to 900
        assertTrue(store.load("a").isPresent(), "recently loaded entry kept");
        assertTrue(store.load("b").isEmpty(), "least recently used entry evicted");
        assertTrue(store.load("c").isPresent());
        assertTrue(store.load("d").isPresent(), "the new entry is kept");
        assertEquals(1, store.evictions());
        assertTrue(store.isEnabled());
    }

    @Test
    void anOversizedEntryIsKeptAlone() {
        XlaExecutableStore store = new XlaExecutableStore(dir, "abc", 100);
        store.store("a", new byte[50]);
        store.store("big", new byte[500]);
        assertTrue(store.load("big").isPresent(), "the entry just written survives");
        assertTrue(store.load("a").isEmpty());
    }

    @Test
    void boundCoversOtherPluginBuildsAndCleansUp() throws IOException {
        XlaExecutableStore old = new XlaExecutableStore(dir, "old", 1000);
        old.store("x", new byte[600]);
        age(dir.resolve("old").resolve("x.xlaexe"), 86_400_000);
        Path staleTmp = Files.write(dir.resolve("old").resolve("y123.tmp"), new byte[10]);
        age(staleTmp, 2 * 3_600_000);
        Path freshTmp = Files.write(dir.resolve("old").resolve("z123.tmp"), new byte[10]);

        XlaExecutableStore current = new XlaExecutableStore(dir, "new", 1000);
        current.store("k", new byte[600]); // 1200 > 1000: the other build's old file goes
        assertTrue(current.load("k").isPresent());
        assertFalse(Files.exists(dir.resolve("old").resolve("x.xlaexe")));
        assertFalse(Files.exists(staleTmp), "stale temporary file removed");
        assertTrue(Files.exists(freshTmp), "a write in progress is left alone");
    }

    @Test
    void emptiedDirectoriesOfOtherBuildsAreRemoved() throws IOException {
        XlaExecutableStore old = new XlaExecutableStore(dir, "old", 1000);
        old.store("x", new byte[600]);
        age(dir.resolve("old").resolve("x.xlaexe"), 86_400_000);
        XlaExecutableStore current = new XlaExecutableStore(dir, "new", 1000);
        current.store("k", new byte[600]);
        assertFalse(Files.exists(dir.resolve("old")));
        assertTrue(Files.isDirectory(dir.resolve("new")));
    }

    @Test
    void parsesSizes() {
        assertEquals(1000, XlaExecutableStore.parseSize("1000"));
        assertEquals(512L << 20, XlaExecutableStore.parseSize("512m"));
        assertEquals(2L << 30, XlaExecutableStore.parseSize(" 2G "));
        assertEquals(64L << 10, XlaExecutableStore.parseSize("64k"));
        assertThrows(IllegalArgumentException.class, () -> XlaExecutableStore.parseSize("0"));
        assertThrows(IllegalArgumentException.class, () -> XlaExecutableStore.parseSize("-1"));
        assertThrows(IllegalArgumentException.class, () -> XlaExecutableStore.parseSize("lots"));
    }
}

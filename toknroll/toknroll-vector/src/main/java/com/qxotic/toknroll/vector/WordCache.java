package com.qxotic.toknroll.vector;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.AtomicBoolean;
import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorSpecies;

/**
 * The token ids of the words a tokenizer has encoded, so a repeat costs a probe instead of a merge.
 * One cache per tokenizer, read and written by every thread that encodes with it.
 *
 * <p>A word of up to {@link #MAX_BYTES} bytes is its own key, packed with its length across two
 * longs ({@code lo} and {@code hi}), so a hit is exact by construction; longer words, and words of
 * more than {@link #MAX_IDS} ids, are not cached. Each 4-long slot sits inside a single 32-byte
 * half-cache-line, with no separate tag array and no lock.
 *
 * <p>A lookup reads the published {@code hi} key word with acquire semantics before reading the
 * rest of the 4-long slot. A writer claims an {@link #EMPTY} slot by CASing {@code hi} to {@link
 * #BUSY}, writes the payload, and publishes {@code hi | (count << 60)} with a release store. Since
 * every valid key has length {@code 1..15} in bits {@code 56..59}, {@link #EMPTY} ({@code 0L}) and
 * {@link #BUSY} ({@code 1L}) can never match a lookup.
 */
final class WordCache {
    static final int MAX_BYTES = 15;
    static final int MAX_IDS = 4;

    private static final int FIRST_SLOTS = 1 << 16;
    private static final int WINDOW_SLOTS = 8;
    static final long EMPTY = 0L;
    static final long BUSY = 1L;
    static final long KEY_HI_MASK = 0x0FFF_FFFF_FFFF_FFFFL;

    private static final VectorSpecies<Long> L128 = LongVector.SPECIES_128;
    private static final VarHandle LONGS =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    static final VarHandle LONG_ELEM = MethodHandles.arrayElementVarHandle(long[].class);

    static final long[] MASK_LO_M1 = {
        0x0000_0000_0000_00FFL,
        0x0000_0000_0000_FFFFL,
        0x0000_0000_00FF_FFFFL,
        0x0000_0000_FFFF_FFFFL,
        0x0000_00FF_FFFF_FFFFL,
        0x0000_FFFF_FFFF_FFFFL,
        0x00FF_FFFF_FFFF_FFFFL,
        -1L,
        -1L,
        -1L,
        -1L,
        -1L,
        -1L,
        -1L,
        -1L
    };
    static final long[] MASK_HI_M1 = {
        0L,
        0L,
        0L,
        0L,
        0L,
        0L,
        0L,
        0L,
        0x0000_0000_0000_00FFL,
        0x0000_0000_0000_FFFFL,
        0x0000_0000_00FF_FFFFL,
        0x0000_0000_FFFF_FFFFL,
        0x0000_00FF_FFFF_FFFFL,
        0x0000_FFFF_FFFF_FFFFL,
        0x00FF_FFFF_FFFF_FFFFL
    };

    private final int maxSlots;
    private volatile Table table;
    private final AtomicBoolean replacing = new AtomicBoolean();

    /** A cache that starts at 2 MB ({@link #FIRST_SLOTS}) and grows up to {@code maxSlots}. */
    WordCache(int maxSlots) {
        this.maxSlots = Integer.highestOneBit(Math.min(Math.max(4, maxSlots), 1 << 27));
        int start = Math.max(4, Integer.highestOneBit(Math.min(FIRST_SLOTS, this.maxSlots)));
        this.table = new Table(start);
    }

    static final class Table {
        final int bucketMask;
        final int bucketShift;

        /**
         * Four longs per slot: {@code [kLo, kHi|count, w2, w3]}. A {@code long[]} starts 16 bytes
         * into its cache line, so two leading padding longs keep every 32-byte slot inside one
         * line.
         */
        final long[] slots;

        int homeless; // words that found their window full: counted loosely, a race loses a few

        Table(int slotCount) {
            int entries = Math.max(4, Integer.highestOneBit(slotCount));
            this.bucketMask = entries - 1;
            this.bucketShift = 64 - Integer.numberOfTrailingZeros(entries);
            this.slots = new long[(entries << 2) + 2];
        }
    }

    /** What one call keeps of the cache: its table view and last miss. */
    static final class Probe {
        private Table table;
        private long lo;
        private long hi;
        private int slot; // index of an EMPTY slot in table.slots, or -1 when the window is full

        Table table() {
            return table;
        }

        void clearTable() {
            this.table = null;
        }
    }

    /** A probe of the current table; {@link #refresh} it to follow a replacement. */
    Probe probe() {
        Probe p = new Probe();
        p.table = table;
        return p;
    }

    void refresh(Probe p) {
        p.table = table;
    }

    /**
     * Single-pass leaf lookup loop: handles cached {@code 1..15B} pieces inline and stops on the
     * first miss or non-cacheable piece. Returns {@code ((long) nextIdx << 32) | (size &
     * 0xFFFFFFFFL)}.
     */
    static long runFast(
            byte[] text, int[] ends, int k, int n, int cursor, int[] ids, int size, Table t) {
        if (k < 0
                || n <= k
                || n > ends.length
                || text.length < 16
                || size < 0
                || size > ids.length) {
            return ((long) k << 32) | (size & 0xFFFFFFFFL);
        }
        int safeCount = (ids.length - size) >>> 2;
        int limit = k + Math.min(n - k, safeCount);
        if (limit <= k) {
            return ((long) k << 32) | (size & 0xFFFFFFFFL);
        }
        long[] slots = t.slots;
        int bucketShift = t.bucketShift;
        if (bucketShift == 44 && slots.length >= (1 << 22) + 2) {
            return runFast1WayShift44(text, ends, k, limit, cursor, ids, size, slots);
        }
        int bucketMask = t.bucketMask;
        int textLimit = text.length - 16;
        if (slots.length < 6
                || bucketMask < 0
                || bucketMask > ((slots.length - 6) >>> 2)
                || bucketShift < 1
                || bucketShift > 63) {
            return ((long) k << 32) | (size & 0xFFFFFFFFL);
        }
        for (; k < limit; k++) {
            int e = ends[k];
            int length = e - cursor;
            int lm1 = length - 1;
            if (Integer.compareUnsigned(lm1, MAX_BYTES) >= 0 || cursor < 0 || cursor > textLimit) {
                break;
            }
            long lo = (long) LONGS.get(text, cursor) & MASK_LO_M1[lm1];
            long hi =
                    ((long) LONGS.get(text, cursor + 8) & MASK_HI_M1[lm1]) | ((long) length << 56);
            long h = (lo + Long.rotateRight(hi, 29)) * 0x9E3779B97F4A7C15L;
            int b = (((int) (h >>> bucketShift) & bucketMask) << 2) + 2;
            long k0Hi = (long) LONG_ELEM.getAcquire(slots, b + 1);
            long k0Lo = slots[b];
            if (((k0Lo ^ lo) | ((k0Hi ^ hi) << 4)) != 0L) {
                break;
            }
            LongVector.fromArray(L128, slots, b + 2).reinterpretAsInts().intoArray(ids, size);
            size += (int) (k0Hi >>> 60);
            cursor = e;
        }
        return ((long) k << 32) | (size & 0xFFFFFFFFL);
    }

    private static long runFast1WayShift44(
            byte[] text,
            int[] ends,
            int k,
            int limit,
            int cursor,
            int[] ids,
            int size,
            long[] slots) {
        int textLimit = text.length - 16;
        if (k < 0
                || limit <= k
                || limit > ends.length
                || textLimit < 0
                || size < 0
                || size > ids.length
                || (limit - k) > ((ids.length - size) >>> 2)
                || slots.length < (1 << 22) + 2) {
            return ((long) k << 32) | (size & 0xFFFFFFFFL);
        }
        for (; k < limit; k++) {
            int e = ends[k];
            int length = e - cursor;
            int lm1 = length - 1;
            if (Integer.compareUnsigned(lm1, MAX_BYTES) >= 0 || cursor < 0 || cursor > textLimit) {
                break;
            }
            long lo = (long) LONGS.get(text, cursor) & MASK_LO_M1[lm1];
            long hi =
                    ((long) LONGS.get(text, cursor + 8) & MASK_HI_M1[lm1]) | ((long) length << 56);
            long h = (lo + Long.rotateRight(hi, 29)) * 0x9E3779B97F4A7C15L;
            int b = ((int) (h >>> 44) << 2) + 2;
            long k0Hi = (long) LONG_ELEM.getAcquire(slots, b + 1);
            long k0Lo = slots[b];
            if (((k0Lo ^ lo) | ((k0Hi ^ hi) << 4)) != 0L) {
                break;
            }
            LongVector.fromArray(L128, slots, b + 2).reinterpretAsInts().intoArray(ids, size);
            size += (int) (k0Hi >>> 60);
            cursor = e;
        }
        return ((long) k << 32) | (size & 0xFFFFFFFFL);
    }

    /** Slow-path probe for a cacheable {@code 1..15B} piece that stopped {@link #runFast}. */
    static int probeSlow(byte[] text, int cursor, int length, Table t, int[] ids, int at, Probe p) {
        int lm1 = length - 1;
        long lo = (long) LONGS.get(text, cursor) & MASK_LO_M1[lm1];
        long hi = ((long) LONGS.get(text, cursor + 8) & MASK_HI_M1[lm1]) | ((long) length << 56);
        int bucket = bucketIndex(lo, hi, t.bucketShift);
        int b = (bucket << 2) + 2;
        long[] slots = t.slots;
        long k0Hi = (long) LONG_ELEM.getAcquire(slots, b + 1);
        long k0Lo = slots[b];
        if (((k0Lo ^ lo) | ((k0Hi ^ hi) << 4)) == 0L) {
            return emit(slots, b, k0Hi, ids, at);
        }
        return probeOverflow(t, bucket, b, lo, hi, k0Hi, ids, at, p);
    }

    static int probeOverflow(
            Table t,
            int bucket,
            int homeB,
            long lo,
            long hi,
            long k0Hi,
            int[] ids,
            int at,
            Probe p) {
        if (k0Hi == EMPTY) {
            p.lo = lo;
            p.hi = hi;
            p.slot = homeB;
            return 0;
        }
        int bucketMask = t.bucketMask;
        long[] slots = t.slots;
        for (int step = 1; step < WINDOW_SLOTS; step++) {
            int nb = (((bucket + step) & bucketMask) << 2) + 2;
            long w0Hi = (long) LONG_ELEM.getAcquire(slots, nb + 1);
            if (w0Hi == EMPTY) {
                p.lo = lo;
                p.hi = hi;
                p.slot = nb;
                return 0;
            }
            if (((slots[nb] ^ lo) | ((w0Hi ^ hi) << 4)) == 0L) {
                return emit(slots, nb, w0Hi, ids, at);
            }
        }
        p.lo = lo;
        p.hi = hi;
        p.slot = -1;
        return 0;
    }

    private static int emit(long[] slots, int w, long counted, int[] ids, int at) {
        LongVector.fromArray(L128, slots, w + 2).reinterpretAsInts().intoArray(ids, at);
        return (int) (counted >>> 60);
    }

    /** Records a single-byte piece using the key and slot left in {@code p}. */
    void insertSingle(int id, Probe p) {
        insertEntry(id & 0xFFFFFFFFL, 0L, 1, p);
    }

    /**
     * Records the word of the probe's last lookup as the {@code count} ids at {@code ids[first]}.
     */
    void insert(int[] ids, int first, int count, Probe p) {
        long w2 = (ids[first] & 0xFFFFFFFFL) | (count > 1 ? (long) ids[first + 1] << 32 : 0L);
        long w3 =
                count > 2
                        ? (ids[first + 2] & 0xFFFFFFFFL)
                                | (count > 3 ? (long) ids[first + 3] << 32 : 0L)
                        : 0L;
        insertEntry(w2, w3, count, p);
    }

    private void insertEntry(long w2, long w3, int count, Probe p) {
        Table t = p.table;
        int slot = p.slot;
        if (slot < 0) {
            int slotsCount = t.bucketMask + 1;
            if (++t.homeless > (slotsCount < maxSlots ? slotsCount >>> 6 : slotsCount)) {
                replace(t);
            }
            return;
        }
        long[] s = t.slots;
        if (!LONG_ELEM.compareAndSet(s, slot + 1, EMPTY, BUSY)) {
            return; // another thread took the slot first
        }
        s[slot] = p.lo;
        s[slot + 2] = w2;
        s[slot + 3] = w3;
        LONG_ELEM.setRelease(s, slot + 1, p.hi | ((long) count << 60));
    }

    /**
     * A table instead of {@code full}: twice its size with its words while under the cap, else an
     * empty one. One thread replaces at a time; the others go on with the table they have.
     */
    private void replace(Table full) {
        int slotsCount = full.bucketMask + 1;
        boolean grow = slotsCount < maxSlots;
        if (!replacing.compareAndSet(false, true)) {
            return;
        }
        try {
            if (table != full) {
                return;
            }
            if (!grow) {
                table = new Table(slotsCount);
                return;
            }
            Table next = new Table(slotsCount << 1);
            long[] oldSlots = full.slots;
            int oldEntries = full.bucketMask + 1;
            for (int entry = 0; entry < oldEntries; entry++) {
                copyIfPresent(oldSlots, (entry << 2) + 2, next);
            }
            table = next; // volatile write: the copy is out before the table is
        } finally {
            replacing.set(false);
        }
    }

    private static void copyIfPresent(long[] oldSlots, int s, Table next) {
        long counted = (long) LONG_ELEM.getAcquire(oldSlots, s + 1);
        if ((counted >>> 56) == 0L) {
            return; // EMPTY or BUSY
        }
        long lo = oldSlots[s];
        long hi = counted & KEY_HI_MASK;
        int toBucket = bucketIndex(lo, hi, next.bucketShift);
        long[] ns = next.slots;
        for (int step = 0; step < WINDOW_SLOTS; step++) {
            int nb = (((toBucket + step) & next.bucketMask) << 2) + 2;
            if (ns[nb + 1] == EMPTY) {
                copySlot(oldSlots, s, ns, nb, counted);
                return;
            }
        }
    }

    private static void copySlot(long[] src, int from, long[] dst, int to, long counted) {
        dst[to] = src[from];
        dst[to + 1] = counted;
        dst[to + 2] = src[from + 2];
        dst[to + 3] = src[from + 3];
    }

    private static int bucketIndex(long lo, long hi, int bucketShift) {
        long h = (lo + Long.rotateRight(hi, 29)) * 0x9E3779B97F4A7C15L;
        return (int) (h >>> bucketShift);
    }
}

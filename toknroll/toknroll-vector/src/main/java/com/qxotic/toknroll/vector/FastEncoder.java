package com.qxotic.toknroll.vector;

import static com.qxotic.toknroll.vector.PairMap.id;
import static com.qxotic.toknroll.vector.PairMap.rank;

import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.spi.DirectIntBuffer;
import com.qxotic.toknroll.spi.TiktokenEngine;
import com.qxotic.toknroll.spi.TiktokenTables;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReferenceArray;

/**
 * A tiktoken model behind one regex, encoded fast: the text as UTF-8, cut by {@link BitSplit} a
 * batch of pieces at a time, each piece from the {@link WordCache} or merged.
 *
 * <p>A cache hit and a single byte write their ids straight into the output array, in a loop of
 * their own ({@link WordCache#runFast}); only a miss leaves it. A miss is a token as it is when the
 * merge loop would give it back whole ({@link ExactLookup}), else merged: by hand up to three
 * bytes, by a scan over flat arrays up to {@link #LARGE} bytes, by a heap beyond. A merge starts
 * from the word's bytes, or from whole characters where the {@link Seeds} proved the ids the same.
 *
 * <p>One {@link WordCache} serves every thread that encodes with this encoder, of at most {@code
 * -Dtoknroll.wordCache} megabytes ({@link #DEFAULT_CACHE_MB} by default, 0 for none), and goes when
 * the tokenizer does. A call's working memory, its {@link Scratch}, is kept for a later call unless
 * a giant word grew it.
 */
final class FastEncoder implements TiktokenEngine.Encoder, TiktokenEngine.WordEncoder {

    /** Readable bytes past a word, so it can be loaded eight at a time. */
    static final int PADDING = 16;

    /** Piece ends per batch. */
    static final int BATCH = 1024;

    /** Words of this many bytes and more merge with the heap. */
    private static final int LARGE = 96;

    static final int DEFAULT_CACHE_MB = 32;

    /**
     * The slots of a word cache: a power of two, as many as fit the megabytes asked for at 32 bytes
     * a slot. 32 is a million words, which a corpus of 100 MB still fills: half of that encodes
     * enwik8 a third slower.
     */
    static final int CACHE_SLOTS =
            cacheSlots(Integer.getInteger("toknroll.wordCache", DEFAULT_CACHE_MB));

    private static final int NO_TOKEN = -1;
    private static final int NO_INDEX = -1;

    private final BitSplit split; // null when it encodes words only
    private final PairMap merges;
    private final int[] singleByte;
    private final Seeds seeds; // null when the model lets no character start whole
    private final ExactLookup exact;
    private final WordCache cache = CACHE_SLOTS > 0 ? new WordCache(CACHE_SLOTS) : null;

    /**
     * Scratches kept between calls, at least two slots per processor: a power of two, sized when
     * the encoder is made. A slot is every {@link #SPREAD}th entry, a cache line apart, or the
     * threads taking and giving back their scratches on every call contend for one line.
     */
    private final AtomicReferenceArray<Scratch> spares =
            new AtomicReferenceArray<>(
                    Integer.highestOneBit(4 * Runtime.getRuntime().availableProcessors() - 1)
                            * SPREAD);

    /** References per 64-byte cache line, compressed. */
    private static final int SPREAD = 16;

    FastEncoder(TiktokenTables model, BitSplit split) {
        this.split = split;
        this.merges = new PairMap(model);
        this.singleByte = singleByteTokens(model);
        byte[][] tokenBytes = new byte[model.tokenCount()][];
        for (int id = 0; id < tokenBytes.length; id++) {
            tokenBytes[id] = model.tokenBytes(id);
        }
        this.seeds = Seeds.prove(model, tokenBytes, merges, singleByte);
        // Last, since proving which tokens fold runs the merge loop.
        this.exact =
                new ExactLookup(tokenBytes, model.ignoreMerges() ? null : provenFolds(tokenBytes));
    }

    /** The token of each byte value: the lowest id of the one-byte tokens. */
    private static int[] singleByteTokens(TiktokenTables model) {
        int[] map = new int[256];
        Arrays.fill(map, NO_TOKEN);
        for (int id = model.tokenCount() - 1; id >= 0; id--) {
            byte[] bytes = model.tokenBytes(id);
            if (bytes != null && bytes.length == 1) {
                map[bytes[0] & 0xFF] = id;
            }
        }
        for (int b = 0; b < 256; b++) {
            if (map[b] == NO_TOKEN) {
                throw new IllegalArgumentException("no token for the byte " + b);
            }
        }
        return map;
    }

    /**
     * Which tokens the merge loop gives back whole from their own bytes: those a word can be taken
     * for without merging. Proven by merging each once, so the lookup never disagrees with the
     * loop.
     */
    private boolean[] provenFolds(byte[][] tokenBytes) {
        boolean[] folds = new boolean[tokenBytes.length];
        Scratch s = new Scratch(null);
        IdBuffer out = new IdBuffer(64);
        for (int id = 0; id < folds.length; id++) {
            byte[] bytes = tokenBytes[id];
            if (bytes == null || bytes.length == 0) {
                continue;
            }
            if (bytes.length == 1) {
                folds[id] = id == singleByte[bytes[0] & 0xFF];
                continue;
            }
            if (bytes.length == 2) {
                long m = merges.get(singleByte[bytes[0] & 0xFF], singleByte[bytes[1] & 0xFF]);
                folds[id] = m != PairMap.NONE && id(m) == id;
                continue;
            }
            out.size(0);
            merge(bytes, 0, bytes.length, out, s);
            folds[id] = out.size() == 1 && out.array()[0] == id;
        }
        return folds;
    }

    @Override
    public void encode(CharSequence text, int start, int end, IntSequence.Builder out) {
        byte[] utf8 = Utf8.encode(text, start, end, PADDING);
        encodeUtf8(utf8, 0, utf8.length - PADDING, out);
    }

    @Override
    public void encodeUtf8(byte[] utf8, int start, int end, IntSequence.Builder out) {
        int slot = slot();
        Scratch s = take(slot);
        try {
            encode(utf8, start, end, out, s);
        } finally {
            give(slot, s);
        }
    }

    @Override
    public void encodeWords(
            byte[] utf8, int start, int[] ends, int count, IntSequence.Builder out) {
        if (count <= 0) {
            return;
        }
        int slot = slot();
        Scratch s = take(slot);
        try {
            encodeWords(utf8, start, ends, count, out, s);
        } finally {
            give(slot, s);
        }
    }

    /**
     * The calling thread's slot in {@link #spares}: a call's scratch is kept for its thread's next
     * call, so many short texts allocate none. The thread's id picks the slot.
     */
    private int slot() {
        int slots = spares.length() / SPREAD;
        int slot = (int) (Thread.currentThread().threadId() * 0x9E3779B97F4A7C15L >>> 32);
        return (slot & (slots - 1)) * SPREAD;
    }

    /** The slot's scratch, or a new one when another thread holds it. */
    private Scratch take(int slot) {
        Scratch s = spares.getAndSet(slot, null);
        return s != null ? s : new Scratch(cache);
    }

    /** Keeps {@code s} for the slot's next call, unless a giant word left it large. */
    private void give(int slot, Scratch s) {
        if (s.probe != null) {
            s.probe.clearTable();
        }
        if (s.kept()) {
            // the next take's getAndSet acquires it, so a release store does, without set's fence
            spares.setRelease(slot, s);
        }
    }

    private static int cacheSlots(int megabytes) {
        long bytes = Math.max(0, megabytes) * (1L << 20);
        long slots = Long.highestOneBit(bytes / 32);
        return (int) Math.min(slots, 1 << 30);
    }

    /** {@code text[start, end)} a batch of pieces at a time. */
    private void encode(byte[] text, int start, int end, IntSequence.Builder out, Scratch s) {
        for (int cursor = start; cursor < end; ) {
            int n = split.split(text, cursor, end, s.pieceEnds, s.registers);
            cursor = encodeWords(text, cursor, s.pieceEnds, n, out, s);
        }
    }

    /**
     * The words of {@code text} that end at {@code ends[0, n)}, from {@code cursor}, into {@code
     * out} in one copy; returns the last end. Words are read eight bytes at a time, so those ending
     * within {@link #PADDING} bytes of the array's end are encoded from a padded copy.
     */
    private int encodeWords(
            byte[] text, int cursor, int[] ends, int n, IntSequence.Builder out, Scratch s) {
        if (n <= 0) {
            return cursor;
        }
        WordCache cache = s.probe != null ? this.cache : null;
        int last = ends[n - 1];
        int inPlace = inPlace(text, ends, n);
        if (out instanceof DirectIntBuffer direct) {
            encodeWordsDirect(text, cursor, ends, inPlace, n, last, cache, direct, s);
        } else {
            IdBuffer ids = s.ids;
            ids.size(0);
            encodeWordsDirect(text, cursor, ends, inPlace, n, last, cache, ids, s);
            out.addAll(IntSequence.wrap(ids.array()).subSequence(0, ids.size()));
        }
        return last;
    }

    private void encodeWordsDirect(
            byte[] text,
            int cursor,
            int[] ends,
            int inPlace,
            int n,
            int last,
            WordCache cache,
            DirectIntBuffer out,
            Scratch s) {
        int at = encodeBatch(text, cursor, ends, inPlace, n, cache, out, s);
        if (inPlace < n) {
            int tailCount = n - inPlace;
            // into the scratch's ends, which may be ends itself: each read is at or past its write
            int[] tailEnds = tailCount <= s.pieceEnds.length ? s.pieceEnds : new int[tailCount];
            for (int k = inPlace; k < n; k++) {
                tailEnds[k - inPlace] = ends[k] - at;
            }
            byte[] tail = paddedTail(text, at, last, s);
            encodeBatch(tail, 0, tailEnds, tailCount, tailCount, cache, out, s);
        }
    }

    /**
     * One batch: the first {@code count} pieces of {@code ends}, from {@code cursor}; returns the
     * cursor after them. A method of its own, called once per batch, so that the JIT compiles it
     * early and on a profile with every path in it: the text-sized loop above runs a handful of
     * times per process, and a compile taken mid-way through it speculated wrong and cost a third
     * of a pass.
     */
    private static final VarHandle LONGS =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);

    private int encodeBatch(
            byte[] text,
            int cursor,
            int[] ends,
            int count,
            int n,
            WordCache cache,
            DirectIntBuffer out,
            Scratch s) {
        if (cache == null) {
            return encodeBatchExact(text, cursor, ends, count, n, out, s);
        }
        cache.refresh(s.probe);
        WordCache.Table t = s.probe.table();
        int[] ids = out.reserveDirect(Math.multiplyExact(Math.min(n, BATCH), WordCache.MAX_IDS));
        int size = out.size();
        int textLimit = text.length - 16;
        int k = 0;
        while (k < count) {
            long ran = WordCache.runFast(text, ends, k, count, cursor, ids, size, t);
            int next = (int) (ran >>> 32);
            size = (int) ran;
            if (next > k) {
                cursor = ends[next - 1];
                k = next;
            }
            if (k == count) {
                break;
            }
            if (size > ids.length - WordCache.MAX_IDS) {
                out.setSizeDirect(size);
                ids =
                        out.reserveDirect(
                                Math.multiplyExact(Math.min(n - k, BATCH), WordCache.MAX_IDS));
                size = out.size();
                continue;
            }
            int e = ends[k];
            int length = e - cursor;
            if (length <= 0) {
                cursor = e;
                k++;
                continue;
            }
            if (length <= WordCache.MAX_BYTES && cursor >= 0 && cursor <= textLimit) {
                int hit = WordCache.probeSlow(text, cursor, length, t, ids, size, s.probe);
                if (hit > 0) {
                    size += hit;
                    cursor = e;
                    k++;
                    continue;
                }
                if (length == 1) {
                    int id = singleByte[text[cursor] & 0xFF];
                    ids[size++] = id;
                    cache.insertSingle(id, s.probe);
                    cursor = e;
                    k++;
                    continue;
                }
                out.setSizeDirect(size);
                encodeMiss(text, cursor, e, out, s, cache);
                ids =
                        out.reserveDirect(
                                Math.multiplyExact(Math.min(n - k, BATCH), WordCache.MAX_IDS));
                size = out.size();
            } else {
                out.setSizeDirect(size);
                encodeMiss(text, cursor, e, out, s, null);
                ids =
                        out.reserveDirect(
                                Math.multiplyExact(Math.min(n - k, BATCH), WordCache.MAX_IDS));
                size = out.size();
            }
            cursor = e;
            k++;
        }
        out.setSizeDirect(size);
        return cursor;
    }

    private int encodeBatchExact(
            byte[] text, int cursor, int[] ends, int count, int n, DirectIntBuffer out, Scratch s) {
        int[] ids = out.reserveDirect(Math.multiplyExact(Math.min(n, BATCH), WordCache.MAX_IDS));
        int size = out.size();
        int k = 0;
        while (k < count) {
            if (size > ids.length - WordCache.MAX_IDS) {
                out.setSizeDirect(size);
                ids =
                        out.reserveDirect(
                                Math.multiplyExact(Math.min(n - k, BATCH), WordCache.MAX_IDS));
                size = out.size();
            }
            int limit = Math.min(count, k + (ids.length - size));
            long ran = runExactOnly(text, ends, k, limit, cursor, ids, size, singleByte, exact);
            int next = (int) (ran >>> 32);
            size = (int) ran;
            if (next > k) {
                cursor = ends[next - 1];
                k = next;
            }
            if (k == count) {
                break;
            }
            if (size > ids.length - WordCache.MAX_IDS) {
                continue;
            }
            int e = ends[k];
            int length = e - cursor;
            if (length == 1) {
                ids[size++] = singleByte[text[cursor] & 0xFF];
            } else if (length > 1) {
                out.setSizeDirect(size);
                encodeMiss(text, cursor, e, out, s, null);
                ids =
                        out.reserveDirect(
                                Math.multiplyExact(Math.min(n - k, BATCH), WordCache.MAX_IDS));
                size = out.size();
            }
            cursor = e;
            k++;
        }
        out.setSizeDirect(size);
        return cursor;
    }

    /** Fallback loop when {@code WordCache} is disabled ({@code -Dtoknroll.wordCache=0}). */
    private static long runExactOnly(
            byte[] text,
            int[] ends,
            int k,
            int n,
            int cursor,
            int[] ids,
            int size,
            int[] singleByte,
            ExactLookup exact) {
        for (; k < n; k++) {
            int e = ends[k];
            int length = e - cursor;
            if (length <= 0) {
                cursor = e;
                continue;
            }
            if (length == 1) {
                ids[size++] = singleByte[text[cursor] & 0xFF];
            } else if (length < 8) {
                long lo =
                        ((long) LONGS.get(text, cursor) & ((1L << (length << 3)) - 1))
                                | ((long) length << 56);
                int id = exact.findShort(lo);
                if (id < 0) {
                    break;
                }
                ids[size++] = id;
            } else if (length <= WordCache.MAX_BYTES) {
                long lo = (long) LONGS.get(text, cursor);
                long hi =
                        ((long) LONGS.get(text, cursor + 8) & ((1L << ((length - 8) << 3)) - 1))
                                | ((long) length << 56);
                int id = exact.findLong(lo, hi);
                if (id < 0) {
                    break;
                }
                ids[size++] = id;
            } else {
                break;
            }
            cursor = e;
        }
        return ((long) k << 32) | size;
    }

    /** How many of the batch's pieces can be read where they are: all but a text's last few. */
    private static int inPlace(byte[] text, int[] ends, int n) {
        int limit = text.length - PADDING;
        int k = n;
        while (k > 0 && ends[k - 1] > limit) {
            k--;
        }
        return k;
    }

    /** {@code text[cursor, end)} in the scratch, followed by readable zero bytes. */
    private static byte[] paddedTail(byte[] text, int cursor, int end, Scratch s) {
        int length = end - cursor;
        byte[] tail = s.tail(length + PADDING);
        System.arraycopy(text, cursor, tail, 0, length);
        Arrays.fill(tail, length, length + PADDING, (byte) 0);
        return tail;
    }

    /**
     * A word of two bytes or more that {@code cache} (if any) was just probed for and does not
     * hold: a token as it is, else merged; then cached when it takes few enough ids.
     */
    private void encodeMiss(
            byte[] text, int start, int end, DirectIntBuffer out, Scratch s, WordCache cache) {
        int length = end - start;
        if (length <= 0) {
            return;
        }
        int first = out.size();
        int token;
        if (length <= WordCache.MAX_BYTES) {
            byte[] src = text;
            int off = start;
            if (start < 0 || start > text.length - PADDING) {
                byte[] padded = new byte[PADDING];
                System.arraycopy(text, start, padded, 0, length);
                src = padded;
                off = 0;
            }
            if (length < 8) {
                long shortKey =
                        ((long) LONGS.get(src, off) & ((1L << (length << 3)) - 1))
                                | ((long) length << 56);
                token = exact.findShort(shortKey);
            } else {
                long lo = (long) LONGS.get(src, off);
                long hi =
                        ((long) LONGS.get(src, off + 8) & ((1L << ((length - 8) << 3)) - 1))
                                | ((long) length << 56);
                token = exact.findLong(lo, hi);
            }
        } else {
            token = exact.findExtra(text, start, length);
        }
        if (token >= 0) {
            out.addDirect(token);
        } else {
            merge(text, start, end, out, s);
        }
        int count = out.size() - first;
        if (cache != null && count > 0 && count <= WordCache.MAX_IDS) {
            cache.insert(out.arrayDirect(), first, count, s.probe);
        }
    }

    /** The merge loop for a word of {@code text[start, end)}, by its length. */
    void merge(byte[] text, int start, int end, DirectIntBuffer out, Scratch s) {
        int length = end - start;
        if (length <= 3) {
            mergeTiny(text, start, length, out);
        } else if (length < LARGE) {
            mergeSmall(text, start, length, out, s);
        } else {
            mergeLarge(text, start, length, out, s);
        }
    }

    /**
     * The tokens the merge of {@code bytes[off, off + length)} starts from, into {@code tokens}:
     * one per byte, or a seeded character's where the {@link Seeds} allow; returns how many.
     */
    private int seed(byte[] bytes, int off, int length, int[] tokens) {
        if (seeds != null && !Seeds.ascii(bytes, off, length)) {
            return seeds.fill(bytes, off, length, tokens);
        }
        // by four, which the JIT does not do for this loop by itself
        int i = 0;
        for (; i < (length & ~3); i += 4) {
            tokens[i + 3] = singleByte[bytes[off + i + 3] & 0xFF];
            tokens[i + 2] = singleByte[bytes[off + i + 2] & 0xFF];
            tokens[i + 1] = singleByte[bytes[off + i + 1] & 0xFF];
            tokens[i] = singleByte[bytes[off + i] & 0xFF];
        }
        for (; i < length; i++) {
            tokens[i] = singleByte[bytes[off + i] & 0xFF];
        }
        return length;
    }

    // ---- up to three bytes ----

    private void mergeTiny(byte[] bytes, int off, int length, DirectIntBuffer out) {
        int t0 = singleByte[bytes[off] & 0xFF];
        if (length == 1) {
            out.addDirect(t0);
            return;
        }
        int t1 = singleByte[bytes[off + 1] & 0xFF];
        if (length == 2) {
            long merged = merges.get(t0, t1);
            if (merged != PairMap.NONE) {
                out.addDirect(id(merged));
            } else {
                out.addDirect(t0);
                out.addDirect(t1);
            }
            return;
        }
        int t2 = singleByte[bytes[off + 2] & 0xFF];
        long m01 = merges.get(t0, t1);
        long m12 = merges.get(t1, t2);
        if (m01 == PairMap.NONE && m12 == PairMap.NONE) {
            out.addDirect(t0);
            out.addDirect(t1);
            out.addDirect(t2);
            return;
        }
        if (m12 == PairMap.NONE || (m01 != PairMap.NONE && rank(m01) <= rank(m12))) {
            long m012 = merges.get(id(m01), t2);
            if (m012 != PairMap.NONE) {
                out.addDirect(id(m012));
            } else {
                out.addDirect(id(m01));
                out.addDirect(t2);
            }
            return;
        }
        long m012 = merges.get(t0, id(m12));
        if (m012 != PairMap.NONE) {
            out.addDirect(id(m012));
        } else {
            out.addDirect(t0);
            out.addDirect(id(m12));
        }
    }

    // ---- small words: a scan over flat arrays ----

    private void mergeSmall(byte[] bytes, int off, int length, DirectIntBuffer out, Scratch s) {
        s.ensureSmall(length);
        int[] tokens = s.tokens;
        long[] pairs = s.pairs; // the merge of tokens[i] and tokens[i + 1], or NONE
        int size = seed(bytes, off, length, tokens);
        for (int i = 0; i + 1 < size; i++) {
            pairs[i] = merges.get(tokens[i], tokens[i + 1]);
        }
        while (size >= 2) {
            // The lowest rank and its position in one long, so the scan has no branch per pair.
            // A pair without a merge scores the maximum.
            long best = Long.MAX_VALUE;
            for (int scan = 0; scan < size - 1; scan++) {
                long rank = (int) pairs[scan];
                best = Math.min(best, rank < 0 ? Long.MAX_VALUE : (rank << 32) | scan);
            }
            if (best == Long.MAX_VALUE) {
                break;
            }
            int at = (int) best;
            tokens[at] = id(pairs[at]);
            int tail = size - at - 2;
            if (tail > 0) {
                System.arraycopy(tokens, at + 2, tokens, at + 1, tail);
                System.arraycopy(pairs, at + 1, pairs, at, tail);
            }
            size--;
            if (at > 0) {
                pairs[at - 1] = merges.get(tokens[at - 1], tokens[at]);
            }
            if (at < size - 1) {
                pairs[at] = merges.get(tokens[at], tokens[at + 1]);
            }
        }
        int[] ids = out.reserveDirect(size);
        System.arraycopy(tokens, 0, ids, out.size(), size);
        out.setSizeDirect(out.size() + size);
    }

    // ---- large words: a linked list and a heap of candidates ----

    private void mergeLarge(byte[] bytes, int off, int length, DirectIntBuffer out, Scratch s) {
        s.ensureLarge(length);
        int[] token = s.token;
        int[] prev = s.prev;
        int[] next = s.next;
        int[] edgeStamp = s.edgeStamp;
        int n = seed(bytes, off, length, token);
        for (int i = 0; i < n; i++) {
            prev[i] = i - 1;
            next[i] = i + 1;
            edgeStamp[i] = 0;
        }
        next[n - 1] = NO_INDEX;

        s.stamp = 0; // every edge's stamp is 0 now, none live
        s.heapSize = 0;
        for (int left = 0; left + 1 < n; left++) {
            refreshEdge(left, s);
        }
        int count = n;
        while (count > 1 && popMinCandidate(s)) {
            int left = s.popLeft;
            int right = next[left];
            if (right == NO_INDEX) {
                continue;
            }
            int leftPrev = prev[left];
            int rightNext = next[right];
            token[left] = s.popMergeId;
            next[left] = rightNext;
            if (rightNext != NO_INDEX) {
                prev[rightNext] = left;
            }
            // Detach the right node, so stale candidates that still name it are passed over.
            prev[right] = NO_INDEX;
            next[right] = NO_INDEX;
            edgeStamp[right] = 0;
            count--;
            if (leftPrev != NO_INDEX) {
                refreshEdge(leftPrev, s);
            }
            refreshEdge(left, s);
        }
        int[] ids = out.reserveDirect(count);
        int at = out.size();
        for (int i = 0; i != NO_INDEX; i = next[i]) {
            ids[at++] = token[i];
        }
        out.setSizeDirect(at);
    }

    /** Pushes the merge of the node at {@code left} and its successor, if it has one. */
    private void refreshEdge(int left, Scratch s) {
        int right = s.next[left];
        if (right == NO_INDEX) {
            s.edgeStamp[left] = 0;
            return;
        }
        long merged = merges.get(s.token[left], s.token[right]);
        if (merged == PairMap.NONE) {
            s.edgeStamp[left] = 0;
            return;
        }
        int rank = rank(merged);
        int mergeId = id(merged);
        if (s.edgeStamp[left] != 0
                && s.edgeRight[left] == right
                && s.edgeRank[left] == rank
                && s.edgeMergeId[left] == mergeId) {
            return;
        }
        int stamp = s.nextStamp();
        s.edgeStamp[left] = stamp;
        s.edgeRight[left] = right;
        s.edgeRank[left] = rank;
        s.edgeMergeId[left] = mergeId;
        heapPush(rank, left, stamp, s);
    }

    /** The live candidate of lowest rank, leftmost first, into {@code s.pop*}; false if none. */
    private static boolean popMinCandidate(Scratch s) {
        while (s.heapSize > 0) {
            long node = s.heapNode[0];
            int left = (int) (node >>> 32);
            int stamp = (int) node;
            int last = --s.heapSize;
            if (last > 0) {
                s.heapRank[0] = s.heapRank[last];
                s.heapNode[0] = s.heapNode[last];
                heapifyDown(s, 0);
            }
            if (s.edgeStamp[left] != stamp) {
                continue;
            }
            s.popLeft = left;
            s.popMergeId = s.edgeMergeId[left];
            return true;
        }
        return false;
    }

    private static void heapPush(int rank, int left, int stamp, Scratch s) {
        s.ensureHeap(s.heapSize + 1);
        int i = s.heapSize++;
        long node = ((long) left << 32) | (stamp & 0xFFFFFFFFL);
        while (i > 0) {
            int parent = (i - 1) >>> 1;
            if (!less(rank, node, s.heapRank[parent], s.heapNode[parent])) {
                break;
            }
            s.heapRank[i] = s.heapRank[parent];
            s.heapNode[i] = s.heapNode[parent];
            i = parent;
        }
        s.heapRank[i] = rank;
        s.heapNode[i] = node;
    }

    private static void heapifyDown(Scratch s, int i) {
        int rank = s.heapRank[i];
        long node = s.heapNode[i];
        int half = s.heapSize >>> 1;
        while (i < half) {
            int child = 2 * i + 1;
            if (child + 1 < s.heapSize
                    && less(
                            s.heapRank[child + 1],
                            s.heapNode[child + 1],
                            s.heapRank[child],
                            s.heapNode[child])) {
                child++;
            }
            if (!less(s.heapRank[child], s.heapNode[child], rank, node)) {
                break;
            }
            s.heapRank[i] = s.heapRank[child];
            s.heapNode[i] = s.heapNode[child];
            i = child;
        }
        s.heapRank[i] = rank;
        s.heapNode[i] = node;
    }

    /** Lower rank first, then the leftmost node. */
    private static boolean less(int rankA, long nodeA, int rankB, long nodeB) {
        return rankA != rankB ? rankA < rankB : (int) (nodeA >>> 32) < (int) (nodeB >>> 32);
    }

    /** What one call works with: the piece ends, its view of the cache, the merge arrays. */
    static final class Scratch {
        /** The most elements an array of a scratch kept in {@link FastEncoder#spares} may have. */
        private static final int KEPT = 1 << 16;

        final int[] pieceEnds = new int[BATCH];
        final IdBuffer ids = new IdBuffer(BATCH * WordCache.MAX_IDS); // a batch's, then flushed
        final BitSplit.Registers registers = new BitSplit.Registers();
        final WordCache.Probe probe;
        private byte[] tail = new byte[0];
        int[] tokens = new int[0];
        long[] pairs = new long[0];
        int[] token = new int[0];
        int[] prev = new int[0];
        int[] next = new int[0];
        int[] edgeStamp = new int[0];
        int[] edgeRight = new int[0];
        int[] edgeRank = new int[0];
        int[] edgeMergeId = new int[0];
        int stamp; // the last edge stamp handed out
        int[] heapRank = new int[0];
        long[] heapNode = new long[0];
        int heapSize;
        int popLeft;
        int popMergeId;

        Scratch(WordCache cache) {
            this.probe = cache != null ? cache.probe() : null;
        }

        byte[] tail(int needed) {
            if (tail.length < needed) {
                tail = new byte[grow(tail.length, needed)];
            }
            return tail;
        }

        void ensureSmall(int length) {
            if (tokens.length < length) {
                tokens = new int[grow(tokens.length, length)];
                pairs = new long[tokens.length];
            }
        }

        void ensureLarge(int n) {
            if (token.length < n) {
                int capacity = grow(token.length, n);
                token = new int[capacity];
                prev = new int[capacity];
                next = new int[capacity];
                edgeStamp = new int[capacity];
                edgeRight = new int[capacity];
                edgeRank = new int[capacity];
                edgeMergeId = new int[capacity];
            }
        }

        void ensureHeap(int needed) {
            if (heapRank.length < needed) {
                int capacity = grow(heapRank.length, needed);
                heapRank = Arrays.copyOf(heapRank, capacity);
                heapNode = Arrays.copyOf(heapNode, capacity);
            }
        }

        /** A stamp no live edge has: from 1 per merge, at most three a byte, so it never wraps. */
        int nextStamp() {
            return ++stamp;
        }

        /** Whether it is small enough to keep for another call: a giant word's arrays are not. */
        boolean kept() {
            return tail.length <= KEPT
                    && token.length <= KEPT
                    && heapRank.length <= KEPT
                    && ids.array().length <= KEPT;
        }

        private static final int MAX_ARRAY_SIZE = Integer.MAX_VALUE - 8;

        private static int grow(int current, int needed) {
            if (needed > MAX_ARRAY_SIZE) {
                throw new OutOfMemoryError("Required scratch size too large: " + needed);
            }
            long c = Math.max(8, current);
            while (c < needed) {
                c += c >>> 1;
            }
            return (int) Math.min(c, MAX_ARRAY_SIZE);
        }
    }

    /**
     * The tokens a word may be taken for whole, found with one probe. A word of up to seven bytes
     * is its own key, packed into a long with its length; a longer one is keyed by a hash and
     * confirmed against the token's bytes. The slot comes from the key's high bits after a
     * multiply.
     */
    private static final class ExactLookup {
        private static final int INLINE_BYTES = 7;
        private static final int MAX_CACHED_BYTES = WordCache.MAX_BYTES;
        private static final VarHandle LONGS =
                MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
        private static final int LOAD_PCT =
                Math.clamp(Integer.getInteger("toknroll.exactLoad", 50), 25, 85);

        /** Interleaved `[lo, id]` pairs for 2..7B tokens (`shortEntries[slot] == 0L` is empty). */
        final long[] shortEntries;

        final int shortShift;
        final int shortMask;

        /**
         * Interleaved `[lo, hi, id, 0]` quads for 8..15B tokens (`longEntries[slot+1] == 0L` is
         * empty).
         */
        final long[] longEntries;

        final int longShift;
        final int longMask;

        /** Fallback hashed table for tokens > 15B (null when none exist). */
        private final long[] extraKeys;

        private final int[] extraIds;
        private final int extraShift;
        private final int maxTokenBytes;
        private final byte[][] tokenBytes;

        /** Every token >= 2B, or with {@code include} only those it says. */
        ExactLookup(byte[][] tokenBytes, boolean[] include) {
            this.tokenBytes = tokenBytes;
            int shortCount = 0;
            int longCount = 0;
            int extraCount = 0;
            int maxLen = 0;
            for (int id = 0; id < tokenBytes.length; id++) {
                byte[] bytes = tokenBytes[id];
                if (bytes == null || bytes.length < 2 || (include != null && !include[id])) {
                    continue;
                }
                int len = bytes.length;
                maxLen = Math.max(maxLen, len);
                if (len <= INLINE_BYTES) {
                    shortCount++;
                } else if (len <= MAX_CACHED_BYTES) {
                    longCount++;
                } else {
                    extraCount++;
                }
            }
            this.maxTokenBytes = maxLen;

            int sSlots = tableSlots(shortCount);
            this.shortEntries = new long[sSlots << 1];
            this.shortShift = Long.numberOfLeadingZeros(sSlots) + 1;
            this.shortMask = (sSlots << 1) - 1;

            int lSlots = tableSlots(longCount);
            this.longEntries = new long[lSlots << 2];
            this.longShift = Long.numberOfLeadingZeros(lSlots) + 1;
            this.longMask = (lSlots << 2) - 1;

            if (extraCount > 0) {
                int eSlots = tableSlots(extraCount);
                this.extraKeys = new long[eSlots];
                this.extraIds = new int[eSlots];
                this.extraShift = Long.numberOfLeadingZeros(eSlots) + 1;
            } else {
                this.extraKeys = null;
                this.extraIds = null;
                this.extraShift = 0;
            }

            byte[] scratch = new byte[Math.max(16, maxLen + 8)];
            for (int id = 0; id < tokenBytes.length; id++) {
                byte[] bytes = tokenBytes[id];
                if (bytes == null || bytes.length < 2 || (include != null && !include[id])) {
                    continue;
                }
                int len = bytes.length;
                System.arraycopy(bytes, 0, scratch, 0, len);
                Arrays.fill(scratch, len, Math.min(scratch.length, len + 8), (byte) 0);
                if (len <= INLINE_BYTES) {
                    long lo =
                            ((long) LONGS.get(scratch, 0) & ((1L << (len << 3)) - 1))
                                    | ((long) len << 56);
                    int slot = ((int) ((lo * 0x9E3779B97F4A7C15L) >>> shortShift)) << 1;
                    while (shortEntries[slot] != 0L) {
                        if (shortEntries[slot] == lo) {
                            break; // the same bytes twice: the first id stays
                        }
                        slot = (slot + 2) & shortMask;
                    }
                    if (shortEntries[slot] == 0L) {
                        shortEntries[slot] = lo;
                        shortEntries[slot + 1] = id;
                    }
                } else if (len <= MAX_CACHED_BYTES) {
                    long lo = (long) LONGS.get(scratch, 0);
                    long hi =
                            ((long) LONGS.get(scratch, 8) & ((1L << ((len - 8) << 3)) - 1))
                                    | ((long) len << 56);
                    int slot = ((int) (longHash(lo, hi) >>> longShift)) << 2;
                    while (longEntries[slot + 1] != 0L) {
                        if (longEntries[slot + 1] == hi && longEntries[slot] == lo) {
                            break;
                        }
                        slot = (slot + 4) & longMask;
                    }
                    if (longEntries[slot + 1] == 0L) {
                        longEntries[slot] = lo;
                        longEntries[slot + 1] = hi;
                        longEntries[slot + 2] = id;
                    }
                } else {
                    long key = fnvKey(bytes, 0, len);
                    int mask = extraKeys.length - 1;
                    int slot = (int) ((key * 0x9E3779B97F4A7C15L) >>> extraShift);
                    while (extraKeys[slot] != 0L) {
                        if (extraKeys[slot] == key
                                && Arrays.equals(tokenBytes[extraIds[slot]], bytes)) {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    if (extraKeys[slot] == 0L) {
                        extraKeys[slot] = key;
                        extraIds[slot] = id;
                    }
                }
            }
        }

        private static int tableSlots(int count) {
            long slots = 16;
            while (slots * LOAD_PCT < (long) count * 100L) {
                slots <<= 1;
                if (slots > (1L << 28)) {
                    throw new OutOfMemoryError("ExactLookup table too large");
                }
            }
            return (int) slots;
        }

        int findShort(long lo) {
            long[] entries = shortEntries;
            int slot = ((int) ((lo * 0x9E3779B97F4A7C15L) >>> shortShift)) << 1;
            long ek = entries[slot];
            if (ek == lo) {
                return (int) entries[slot + 1];
            }
            return ek != 0L ? findShortTail(entries, shortMask, slot, lo) : NO_TOKEN;
        }

        static int findShortTail(long[] shortEntries, int shortMask, int slot, long lo) {
            while (true) {
                slot = (slot + 2) & shortMask;
                long ek = shortEntries[slot];
                if (ek == 0L) {
                    return NO_TOKEN;
                }
                if (ek == lo) {
                    return (int) shortEntries[slot + 1];
                }
            }
        }

        int findLong(long lo, long hi) {
            int slot = ((int) (longHash(lo, hi) >>> longShift)) << 2;
            long[] entries = longEntries;
            int mask = longMask;
            for (; ; slot = (slot + 4) & mask) {
                long eHi = entries[slot + 1];
                if (eHi == 0L) {
                    return NO_TOKEN;
                }
                if (eHi == hi && entries[slot] == lo) {
                    return (int) entries[slot + 2];
                }
            }
        }

        int findExtra(byte[] bytes, int off, int length) {
            if (extraKeys == null || length > maxTokenBytes) {
                return NO_TOKEN;
            }
            long key = fnvKey(bytes, off, length);
            long[] keys = this.extraKeys;
            int mask = keys.length - 1;
            for (int slot = (int) ((key * 0x9E3779B97F4A7C15L) >>> extraShift);
                    ;
                    slot = (slot + 1) & mask) {
                long k = keys[slot];
                if (k == 0L) {
                    return NO_TOKEN;
                }
                if (k == key) {
                    int id = extraIds[slot];
                    if (tokenBytes[id].length == length
                            && Arrays.equals(tokenBytes[id], 0, length, bytes, off, off + length)) {
                        return id;
                    }
                }
            }
        }

        private static long longHash(long lo, long hi) {
            return (lo * 0x9E3779B97F4A7C15L) ^ (hi * 0xC2B2AE3D27D4EB4FL);
        }

        private static long fnvKey(byte[] bytes, int off, int length) {
            long h = 0xCBF29CE484222325L ^ length;
            for (int i = 0; i < length; i++) {
                h = (h ^ (bytes[off + i] & 0xFF)) * 0x100000001B3L;
            }
            return h == 0L ? 1L : h;
        }
    }
}

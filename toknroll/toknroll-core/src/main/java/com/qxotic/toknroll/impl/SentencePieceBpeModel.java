package com.qxotic.toknroll.impl;

import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.Vocabulary;
import java.io.ByteArrayOutputStream;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * SentencePiece-flavored BPE model.
 *
 * <p>Strict vocabulary/merge consumption - callers must apply metaspace normalization externally.
 *
 * <p>Dual merge strategy:
 *
 * <ul>
 *   <li>Short sequences (≤128 tokens): simple O(n²) scan-and-shift.
 *   <li>Long sequences: O(n log n) with an intrusive linked list, edge-cached merge candidates, and
 *       a primitive binary min-heap.
 * </ul>
 */
final class SentencePieceBpeModel extends AbstractTokenizationModel {

    private static final String BYTE_00_TOKEN = "<0x00>";
    private static final int BMP_SIZE = 1 << 16;
    private static final int BYTE_FALLBACK_SIZE = 256;

    /** Words up to this many symbols merge by the simple O(n²) scan, longer ones by the heap. */
    private static final int FAST_MERGE_THRESHOLD = 128;

    private static final int NO_INDEX = -1;

    private final int[] byteTokenIds;
    private final String[] tokensById;
    private final Map<String, Integer> tokenToId;
    private final LongLongMap packedMerges;
    private final int[] bmpSingletonIds;
    private final boolean[] isByteToken;
    private final byte[][] tokenBytesById;

    /**
     * Words to ids in flat arrays, one slot per hash, shared by every thread without a lock and
     * with no object per word, so a text of a million new words leaves the collector nothing to
     * trace. A word of up to {@link #WORD_CHARS} chars and {@link #WORD_IDS} ids is cached; the
     * rest merge every time. Made on first use, so a model that encodes no word keeps none, and by
     * one thread, the one that sets {@link #building}: the others merge until it is there, rather
     * than each allocating its 24 MB at a first batch and dropping all but one.
     */
    private final AtomicReference<WordCache> cache = new AtomicReference<>();

    private final AtomicBoolean building = new AtomicBoolean();

    private static final int WORD_CHARS = 12; // three longs of four chars
    private static final int WORD_IDS = 4;
    private static final int CACHE_BITS = 19; // 512 Ki slots, 48 bytes each: 24 MB
    private static final VarHandle HEADS = MethodHandles.arrayElementVarHandle(long[].class);

    /**
     * Slot i: {@code heads[i]} the version (odd while a thread writes) above the word's length and
     * id count, {@code keys[3i..3i+2]} its chars four to a long, {@code ids[4i..4i+3]} its ids. A
     * reader takes a slot's words only if its head reads the same before and after, so a slot being
     * rewritten is a miss, never a mix of two words.
     */
    private static final class WordCache {
        final long[] heads = new long[1 << CACHE_BITS];
        final long[] keys = new long[3 << CACHE_BITS];
        final int[] ids = new int[4 << CACHE_BITS];
    }

    private SentencePieceBpeModel(
            Vocabulary vocabulary,
            int[] byteTokenIds,
            String[] tokensById,
            Map<String, Integer> tokenToId,
            LongLongMap packedMerges,
            int[] bmpSingletonIds,
            boolean[] isByteToken,
            byte[][] tokenBytesById,
            float expectedTokensPerChar) {
        super(vocabulary, expectedTokensPerChar);
        this.byteTokenIds = byteTokenIds;
        this.tokensById = tokensById;
        this.tokenToId = tokenToId;
        this.packedMerges = packedMerges;
        this.bmpSingletonIds = bmpSingletonIds;
        this.isByteToken = isByteToken;
        this.tokenBytesById = tokenBytesById;
    }

    static SentencePieceBpeModel fromVocabularyAndMerges(
            Vocabulary vocabulary, LongLongMap directMerges) {
        return create(vocabulary, Objects.requireNonNull(directMerges, "directMerges"), null);
    }

    /**
     * Constructs a SentencePiece BPE model from vocabulary and per-token scores, deriving merge
     * ranks by sorting scores in descending order.
     *
     * <p>Used when explicit merge rules are unavailable (e.g. older GGUF files).
     */
    static SentencePieceBpeModel fromVocabulary(Vocabulary vocabulary, float[] scores) {
        Objects.requireNonNull(vocabulary, "vocabulary");
        Objects.requireNonNull(scores, "scores");

        int maxId = -1;
        for (Map.Entry<String, Integer> e : vocabulary) {
            if (e.getValue() != null && e.getValue() > maxId) {
                maxId = e.getValue();
            }
        }
        if (maxId < 0) {
            return create(vocabulary, new LongLongMap(new long[0], new long[0]), null);
        }
        if (scores.length <= maxId) {
            throw new IllegalArgumentException(
                    "scores length "
                            + scores.length
                            + " must be greater than max token id "
                            + maxId);
        }

        return create(vocabulary, new LongLongMap(new long[0], new long[0]), scores);
    }

    private static SentencePieceBpeModel create(
            Vocabulary vocabulary, LongLongMap directMerges, float[] tokenScores) {
        Objects.requireNonNull(vocabulary, "vocabulary");

        int size = vocabulary.size();
        String[] tokensById;
        Map<String, Integer> tokenToId;
        if (vocabulary instanceof VocabularyImpl) {
            tokensById = ((VocabularyImpl) vocabulary).tokens;
            tokenToId = ((VocabularyImpl) vocabulary).tokenToId;
        } else {
            tokensById = new String[size];
            tokenToId = new HashMap<>(Math.max(16, size * 2));
            for (Map.Entry<String, Integer> entry : vocabulary) {
                String token = entry.getKey();
                Integer id = entry.getValue();
                if (token != null && id != null) {
                    tokenToId.put(token, id);
                    if (id >= 0 && id < size) {
                        tokensById[id] = token;
                    }
                }
            }
        }

        boolean[] isByteToken = new boolean[size];
        int[] byteTokenIds = new int[BYTE_FALLBACK_SIZE];
        Arrays.fill(byteTokenIds, -1);
        for (int i = 0; i < size; i++) {
            String token = tokensById[i];
            isByteToken[i] = isByteToken(vocabulary, i, token);
            if (isByteToken[i]) {
                int byteValue = tryParseByteTokenValue(token);
                if (byteValue >= 0) {
                    byteTokenIds[byteValue] = i;
                }
            }
        }

        int[] bmpSingletonIds = new int[BMP_SIZE];
        Arrays.fill(bmpSingletonIds, -1);
        for (Map.Entry<String, Integer> entry : tokenToId.entrySet()) {
            String token = entry.getKey();
            int id = entry.getValue();
            if (isNonMergeable(vocabulary, isByteToken, id)) {
                continue;
            }
            if (token.codePointCount(0, token.length()) == 1) {
                int cp = token.codePointAt(0);
                if (cp >= 0 && cp < bmpSingletonIds.length) {
                    bmpSingletonIds[cp] = id;
                }
            }
        }

        LongLongMap packedMerges =
                tokenScores == null
                        ? directMerges
                        : buildPackedMergesFromScores(
                                vocabulary, isByteToken, tokenToId, tokenScores);

        if (tokenToId.containsKey(BYTE_00_TOKEN) && byteTokenIds[0] < 0) {
            throw new IllegalArgumentException("Token <0x00> exists but is not marked as BYTE");
        }
        validateByteFallbackTable(byteTokenIds);

        byte[][] tokenBytesById = new byte[size][];
        for (int i = 0; i < size; i++) {
            String token = tokensById[i];
            if (token == null) {
                continue;
            }
            if (isByteToken[i]) {
                tokenBytesById[i] = new byte[] {parseByteToken(token)};
            } else {
                tokenBytesById[i] = token.getBytes(StandardCharsets.UTF_8);
            }
        }

        for (int i = 0; i < size; i++) {
            if (isByteToken[i] || tokensById[i] == null) {
                continue;
            }
            byte[] encoded = tokenBytesById[i];
            if (encoded != null && encoded.length == 1) {
                int ubyte = encoded[0] & 0xFF;
                if (byteTokenIds[ubyte] < 0) {
                    byteTokenIds[ubyte] = i;
                }
            }
        }

        return new SentencePieceBpeModel(
                vocabulary,
                byteTokenIds,
                tokensById,
                tokenToId,
                packedMerges,
                bmpSingletonIds,
                isByteToken,
                tokenBytesById,
                estimateTokensPerChar(vocabulary.size()));
    }

    private static boolean isNonMergeable(Vocabulary vocabulary, boolean[] isByteToken, int id) {
        return isByteToken[id] || vocabulary.isTokenOfType(id, StandardTokenType.CONTROL);
    }

    private static LongLongMap buildPackedMergesFromScores(
            Vocabulary vocabulary,
            boolean[] isByteToken,
            Map<String, Integer> tokenToId,
            float[] tokenScores) {
        Objects.requireNonNull(tokenToId, "tokenToId");
        Objects.requireNonNull(tokenScores, "tokenScores");

        Map<Long, Integer> pairToMergedId = new LinkedHashMap<>();
        for (Map.Entry<String, Integer> entry : tokenToId.entrySet()) {
            String merged = entry.getKey();
            Integer mergedIdObj = entry.getValue();
            if (merged == null || mergedIdObj == null || merged.length() < 2) {
                continue;
            }
            int mergedId = mergedIdObj;
            if (isNonMergeable(vocabulary, isByteToken, mergedId)) {
                continue;
            }
            float mergedScore = tokenScores[mergedId];
            if (!Float.isFinite(mergedScore)) {
                continue;
            }

            int split = Character.charCount(merged.codePointAt(0));
            while (split < merged.length()) {
                Integer leftId = tokenToId.get(merged.substring(0, split));
                Integer rightId = tokenToId.get(merged.substring(split));
                if (leftId != null
                        && rightId != null
                        && !isNonMergeable(vocabulary, isByteToken, leftId)
                        && !isNonMergeable(vocabulary, isByteToken, rightId)) {
                    long pair = IntPair.of(leftId, rightId);
                    pairToMergedId.putIfAbsent(pair, mergedId);
                }
                split += Character.charCount(merged.codePointAt(split));
            }
        }

        if (pairToMergedId.isEmpty()) {
            return new LongLongMap(new long[0], new long[0]);
        }

        long[] keys = new long[pairToMergedId.size()];
        int[] mergedIds = new int[pairToMergedId.size()];
        int write = 0;
        for (Map.Entry<Long, Integer> entry : pairToMergedId.entrySet()) {
            keys[write] = entry.getKey();
            mergedIds[write] = entry.getValue();
            write++;
        }

        Integer[] order = new Integer[mergedIds.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(
                order,
                (a, b) -> {
                    float as = tokenScores[mergedIds[a]];
                    float bs = tokenScores[mergedIds[b]];
                    int cmp = Float.compare(bs, as);
                    if (cmp != 0) {
                        return cmp;
                    }
                    return Integer.compare(mergedIds[a], mergedIds[b]);
                });

        int[] ranks = new int[mergedIds.length];
        int rank = -1;
        int prevBits = 0;
        boolean first = true;
        for (int idx : order) {
            int bits = Float.floatToRawIntBits(tokenScores[mergedIds[idx]]);
            if (first || bits != prevBits) {
                rank++;
                prevBits = bits;
                first = false;
            }
            ranks[idx] = rank;
        }

        long[] values = new long[mergedIds.length];
        for (int i = 0; i < mergedIds.length; i++) {
            values[i] = packMerge(ranks[i], mergedIds[i]);
        }

        return new LongLongMap(keys, values);
    }

    private static float estimateTokensPerChar(int vocabSize) {
        // Conservative heuristic for SP-BPE corpora token density.
        if (vocabSize <= 50000) {
            return 0.31f;
        } else if (vocabSize <= 150000) {
            return 0.29f;
        } else {
            return 0.28f;
        }
    }

    /** Packs a merge rank and merged token ID into a single long. */
    static long packMerge(int rank, int mergedId) {
        return ((long) rank << 32) | (mergedId & 0xFFFFFFFFL);
    }

    /** Extracts the merge rank from a packed merge value. */
    private static int unpackRank(long packed) {
        return (int) (packed >>> 32);
    }

    /** Extracts the merged token ID from a packed merge value. */
    private static int unpackMergedId(long packed) {
        return (int) packed;
    }

    @Override
    protected IntSequence encodeImpl(CharSequence text) {
        IntSequence.Builder out =
                IntSequence.newBuilder(estimateInitialTokenCapacity(text.length()));
        encodeImplInto(text, out);
        return out.build();
    }

    @Override
    protected void encodeImplInto(CharSequence text, IntSequence.Builder out) {
        encodeImplInto(text, 0, text.length(), out);
    }

    /** The word {@code text[start, end)}: from the cache when it holds it, else merged. */
    @Override
    protected void encodeImplInto(CharSequence text, int start, int end, IntSequence.Builder out) {
        int length = end - start;
        if (length > WORD_CHARS) {
            addAll(merged(text, start, end), out);
            return;
        }
        WordCache c = cache.get();
        if (c == null) {
            if (!building.compareAndSet(false, true)) { // another thread is making it
                addAll(merged(text, start, end), out);
                return;
            }
            try {
                cache.set(c = new WordCache());
            } catch (OutOfMemoryError e) {
                building.set(false); // made by the next word instead
                throw e;
            }
        }
        long k0 = 0;
        long k1 = 0;
        long k2 = 0;
        int hash = 0;
        for (int i = 0; i < length; i++) {
            char ch = text.charAt(start + i);
            hash = 31 * hash + ch;
            long bits = (long) ch << ((i & 3) << 4);
            if (i < 4) {
                k0 |= bits;
            } else if (i < 8) {
                k1 |= bits;
            } else {
                k2 |= bits;
            }
        }
        int slot = (hash * 0x9E3779B9) >>> (32 - CACHE_BITS); // Fibonacci hashing
        long head = (long) HEADS.getAcquire(c.heads, slot);
        int k = 3 * slot;
        if (((head >>> 16) & 1) == 0
                && ((head >>> 8) & 0xFF) == length
                && c.keys[k] == k0
                && c.keys[k + 1] == k1
                && c.keys[k + 2] == k2) {
            int i = 4 * slot;
            int count = (int) (head & 0xFF);
            int a = c.ids[i];
            int b = c.ids[i + 1];
            int d = c.ids[i + 2];
            int e = c.ids[i + 3];
            VarHandle.acquireFence();
            if ((long) HEADS.getOpaque(c.heads, slot) == head) {
                if (count > 0) {
                    out.add(a);
                }
                if (count > 1) {
                    out.add(b);
                }
                if (count > 2) {
                    out.add(d);
                }
                if (count > 3) {
                    out.add(e);
                }
                return;
            }
        }
        int[] ids = merged(text, start, end);
        addAll(ids, out);
        long version = head >>> 16;
        if (ids.length <= WORD_IDS
                && (version & 1) == 0
                && HEADS.compareAndSet(c.heads, slot, head, (version + 1) << 16)) {
            c.keys[k] = k0;
            c.keys[k + 1] = k1;
            c.keys[k + 2] = k2;
            System.arraycopy(ids, 0, c.ids, 4 * slot, ids.length);
            HEADS.setRelease(
                    c.heads, slot, ((version + 2) << 16) | ((long) length << 8) | ids.length);
        }
    }

    private static void addAll(int[] ids, IntSequence.Builder out) {
        for (int id : ids) {
            out.add(id);
        }
    }

    /** The ids of {@code text[start, end)}: each code point's token, else its bytes', merged. */
    private int[] merged(CharSequence text, int start, int end) {
        int[] ids = new int[Math.max(16, end - start)];
        int size = 0;

        for (int pos = start; pos < end; ) {
            char ch = text.charAt(pos);
            int cp = ch;
            if (Character.isHighSurrogate(ch)
                    && pos + 1 < end
                    && Character.isLowSurrogate(text.charAt(pos + 1))) {
                cp = Character.toCodePoint(ch, text.charAt(pos + 1));
            }
            int charCount = Character.charCount(cp);
            Integer id = resolveCodePointTokenId(text, pos, cp, charCount);

            if (id != null) {
                ids = ensureCapacity(ids, size + 1);
                ids[size++] = id;
            } else {
                byte[] utf8 =
                        text.subSequence(pos, pos + charCount)
                                .toString()
                                .getBytes(StandardCharsets.UTF_8);
                ids = ensureCapacity(ids, size + utf8.length);
                for (byte b : utf8) {
                    ids[size++] = resolveByteTokenId(Byte.toUnsignedInt(b));
                }
            }
            pos += charCount;
        }

        return mergeGreedy(ids, size);
    }

    private int[] mergeGreedy(int[] ids, int length) {
        if (length < 2) {
            return Arrays.copyOf(ids, length);
        }
        return length <= FAST_MERGE_THRESHOLD
                ? mergeGreedySimple(ids, length)
                : mergeGreedyFast(ids, length);
    }

    /**
     * Simple merge path: an O(n) scan per merge over the pairs' remembered merges, picking the
     * lowest rank and shifting left; only the two pairs beside a merge are looked up again.
     */
    private int[] mergeGreedySimple(int[] ids, int length) {
        int[] work = ids;
        int len = length;
        long[] pairs = new long[len]; // pairs[i]: the merge of work[i] and work[i + 1], or NONE
        for (int i = 0; i + 1 < len; i++) {
            pairs[i] = packedMerges.getPair(work[i], work[i + 1]);
        }

        while (true) {
            int bestPos = -1;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i + 1 < len; i++) { // the lowest rank, leftmost among equals
                if (pairs[i] != IntPair.NONE && unpackRank(pairs[i]) < bestRank) {
                    bestRank = unpackRank(pairs[i]);
                    bestPos = i;
                }
            }
            if (bestPos < 0) {
                break;
            }

            work[bestPos] = unpackMergedId(pairs[bestPos]);
            System.arraycopy(work, bestPos + 2, work, bestPos + 1, len - bestPos - 2);
            System.arraycopy(pairs, bestPos + 1, pairs, bestPos, len - bestPos - 2);
            len--;
            // only the pairs beside the merge changed
            if (bestPos > 0) {
                pairs[bestPos - 1] = packedMerges.getPair(work[bestPos - 1], work[bestPos]);
            }
            if (bestPos + 1 < len) {
                pairs[bestPos] = packedMerges.getPair(work[bestPos], work[bestPos + 1]);
            }
        }

        return Arrays.copyOf(work, len);
    }

    // ---- Fast merge path: edge-cached linked list + min-heap ----

    /**
     * Fast O(n log n) merge path.
     *
     * <p>Intrusive doubly-linked list over primitive arrays, per-node edge cache, and a binary
     * min-heap. Stale heap entries are skipped on pop.
     */
    private int[] mergeGreedyFast(int[] ids, int length) {
        Scratch s = new Scratch();
        return mergeGreedyFastImpl(ids, length, s);
    }

    private int[] mergeGreedyFastImpl(int[] ids, int length, Scratch s) {
        s.ensureNodes(length);

        int[] tokenIds = s.tokenIds;
        int[] next = s.next;
        int[] prev = s.prev;
        int[] edgeStamp = s.edgeStamp;
        int[] edgeRank = s.edgeRank;
        int[] edgeMergedId = s.edgeMergedId;

        // Initialize linked list and tokens.
        System.arraycopy(ids, 0, tokenIds, 0, length);
        for (int i = 0; i < length; i++) {
            prev[i] = i - 1;
            next[i] = i + 1;
            edgeStamp[i] = 0;
        }
        next[length - 1] = NO_INDEX;

        // Build initial edge cache and heap.
        s.heapSize = 0;
        for (int left = 0; left + 1 < length; left++) {
            refreshEdge(left, tokenIds, next, edgeStamp, edgeRank, edgeMergedId, s);
        }

        int tokenCount = length;
        while (tokenCount > 1 && popMinCandidate(edgeStamp, edgeMergedId, s)) {
            int left = s.popLeft;
            int mergedId = s.popMergedId;

            int right = next[left];
            if (right == NO_INDEX) {
                continue;
            }
            int leftPrev = prev[left];
            int rightNext = next[right];

            // Apply merge: left absorbs right.
            tokenIds[left] = mergedId;
            next[left] = rightNext;
            if (rightNext != NO_INDEX) {
                prev[rightNext] = left;
            }

            // Detach right node.
            prev[right] = NO_INDEX;
            next[right] = NO_INDEX;
            edgeStamp[right] = 0;
            tokenCount--;

            // Refresh affected edges.
            if (leftPrev != NO_INDEX) {
                refreshEdge(leftPrev, tokenIds, next, edgeStamp, edgeRank, edgeMergedId, s);
            }
            refreshEdge(left, tokenIds, next, edgeStamp, edgeRank, edgeMergedId, s);
        }

        // Compact: walk linked list to build result.
        int[] result = new int[tokenCount];
        int outPos = 0;
        for (int idx = 0; idx != NO_INDEX; idx = next[idx]) {
            result[outPos++] = tokenIds[idx];
        }
        return result;
    }

    /**
     * Recomputes the edge cache for the pair (left, next[left]) and pushes to the heap if valid.
     */
    private void refreshEdge(
            int left,
            int[] tokenIds,
            int[] next,
            int[] edgeStamp,
            int[] edgeRank,
            int[] edgeMergedId,
            Scratch s) {
        int right = next[left];
        if (right == NO_INDEX) {
            edgeStamp[left] = 0;
            return;
        }
        long packed = packedMerges.getPair(tokenIds[left], tokenIds[right]);
        if (packed == IntPair.NONE) {
            edgeStamp[left] = 0;
            return;
        }

        int rank = unpackRank(packed);
        int merged = unpackMergedId(packed);

        // Skip heap push if edge is unchanged (same rank and merged id).
        if (edgeStamp[left] != 0 && edgeRank[left] == rank && edgeMergedId[left] == merged) {
            return;
        }

        int stamp = s.nextStamp(edgeStamp);
        edgeStamp[left] = stamp;
        edgeRank[left] = rank;
        edgeMergedId[left] = merged;
        heapPush(rank, left, stamp, s);
    }

    /** Pops the minimum-rank candidate from the heap, skipping stale entries. */
    private static boolean popMinCandidate(int[] edgeStamp, int[] edgeMergedId, Scratch s) {
        while (s.heapSize > 0) {
            int rank = s.heapRank[0];
            long node = s.heapNode[0];
            int left = (int) (node >>> 32);
            int stamp = (int) node;

            int last = --s.heapSize;
            if (last > 0) {
                s.heapRank[0] = s.heapRank[last];
                s.heapNode[0] = s.heapNode[last];
                heapifyDown(s, 0);
            }

            if (edgeStamp[left] != stamp) {
                continue; // stale entry
            }

            edgeStamp[left] = 0; // popped: refreshEdge must re-enqueue even on identical rank/id
            s.popLeft = left;
            s.popMergedId = edgeMergedId[left];
            return true;
        }
        return false;
    }

    /** Pushes a merge candidate onto the min-heap. */
    private static void heapPush(int rank, int left, int stamp, Scratch s) {
        if (s.heapSize == s.heapRank.length) {
            s.ensureHeapSize(s.heapSize + 1);
        }
        int idx = s.heapSize++;
        long node = (((long) left) << 32) | (stamp & 0xFFFFFFFFL);

        // Sift up using copy-down.
        while (idx > 0) {
            int parent = (idx - 1) >>> 1;
            if (!heapLess(rank, node, s.heapRank[parent], s.heapNode[parent])) {
                break;
            }
            s.heapRank[idx] = s.heapRank[parent];
            s.heapNode[idx] = s.heapNode[parent];
            idx = parent;
        }

        s.heapRank[idx] = rank;
        s.heapNode[idx] = node;
    }

    /** Restores the min-heap invariant by sinking the element at {@code idx}. Copy-down style. */
    private static void heapifyDown(Scratch s, int idx) {
        int rank = s.heapRank[idx];
        long node = s.heapNode[idx];

        int half = s.heapSize >>> 1;
        while (idx < half) {
            int child = (idx << 1) + 1;
            int rightChild = child + 1;

            if (rightChild < s.heapSize
                    && heapLess(
                            s.heapRank[rightChild],
                            s.heapNode[rightChild],
                            s.heapRank[child],
                            s.heapNode[child])) {
                child = rightChild;
            }
            if (!heapLess(s.heapRank[child], s.heapNode[child], rank, node)) {
                break;
            }

            s.heapRank[idx] = s.heapRank[child];
            s.heapNode[idx] = s.heapNode[child];
            idx = child;
        }

        s.heapRank[idx] = rank;
        s.heapNode[idx] = node;
    }

    // ---- Scratch buffer pool ----

    /** Reusable working memory for the fast merge path. Not thread-safe. */
    private static final class Scratch {
        int[] tokenIds = new int[0];
        int[] prev = new int[0];
        int[] next = new int[0];
        int[] edgeStamp = new int[0];
        int[] edgeRank = new int[0];
        int[] edgeMergedId = new int[0];
        int stampCounter = 1;

        int[] heapRank = new int[0];
        long[] heapNode = new long[0];
        int heapSize;

        int popLeft;
        int popMergedId;

        void ensureNodes(int needed) {
            if (tokenIds.length < needed) {
                int cap = grow(tokenIds.length, needed);
                tokenIds = new int[cap];
                prev = new int[cap];
                next = new int[cap];
                edgeStamp = new int[cap];
                edgeRank = new int[cap];
                edgeMergedId = new int[cap];
            }
            ensureHeapSize(Math.max(8, needed * 4));
        }

        /** Increments the stamp counter, resetting the array on overflow. */
        int nextStamp(int[] stampArray) {
            int s = ++stampCounter;
            if (s == 0) {
                Arrays.fill(stampArray, 0);
                stampCounter = 1;
                return 1;
            }
            return s;
        }

        void ensureHeapSize(int needed) {
            if (heapRank.length < needed) {
                int cap = grow(heapRank.length, needed);
                heapRank = Arrays.copyOf(heapRank, cap);
                heapNode = Arrays.copyOf(heapNode, cap);
            }
        }

        /** Grows a capacity value by 1.5× until it meets {@code needed}. */
        private static int grow(int current, int needed) {
            int c = Math.max(8, current);
            while (c < needed) {
                c = c + (c >>> 1);
            }
            return c;
        }
    }

    // ---- Decode methods ----

    @Override
    public String decode(IntSequence tokens) {
        Objects.requireNonNull(tokens, "tokens");
        StringBuilder sb = new StringBuilder();
        ByteArrayOutputStream byteRun = new ByteArrayOutputStream();

        for (int i = 0; i < tokens.length(); i++) {
            int tokenId = tokens.intAt(i);
            if (tokenId < 0 || tokenId >= tokensById.length || tokensById[tokenId] == null) {
                throw new IllegalArgumentException("Unknown token id: " + tokenId);
            }
            if (isByteTokenId(tokenId)) {
                byteRun.write(tokenBytesById[tokenId][0]);
            } else {
                if (byteRun.size() > 0) {
                    sb.append(byteRun.toString(StandardCharsets.UTF_8));
                    byteRun.reset();
                }
                sb.append(tokensById[tokenId]);
            }
        }

        if (byteRun.size() > 0) {
            sb.append(byteRun.toString(StandardCharsets.UTF_8));
        }
        return sb.toString();
    }

    @Override
    public int decodeBytesInto(IntSequence tokens, int tokenStartIndex, ByteBuffer out) {
        Objects.requireNonNull(tokens, "tokens");
        Objects.requireNonNull(out, "out");

        int length = tokens.length();
        if (tokenStartIndex < 0 || tokenStartIndex > length) {
            throw new IndexOutOfBoundsException("tokenStartIndex: " + tokenStartIndex);
        }
        if (tokenStartIndex == length) {
            return 0;
        }

        int index = tokenStartIndex;
        boolean wroteAny = false;

        while (index < length) {
            int tokenId = tokens.intAt(index);
            if (tokenId < 0
                    || tokenId >= tokenBytesById.length
                    || tokenBytesById[tokenId] == null) {
                throw new IllegalArgumentException("Unknown token id: " + tokenId);
            }

            byte[] piece = tokenBytesById[tokenId];
            if (piece.length > out.remaining()) {
                if (!wroteAny) {
                    throw new IllegalArgumentException("Not enough output space");
                }
                break;
            }

            out.put(piece);
            wroteAny = true;
            index++;
        }

        return index - tokenStartIndex;
    }

    @Override
    public int countBytes(IntSequence tokens) {
        Objects.requireNonNull(tokens, "tokens");
        int total = 0;
        for (int i = 0; i < tokens.length(); i++) {
            int id = tokens.intAt(i);
            if (id < 0 || id >= tokenBytesById.length || tokenBytesById[id] == null) {
                throw unknownToken(id);
            }
            total += tokenBytesById[id].length;
        }
        return total;
    }

    private static NoSuchElementException unknownToken(int tokenId) {
        return new NoSuchElementException("Unknown token id: " + tokenId);
    }

    // ---- Utilities ----

    private static int[] ensureCapacity(int[] array, int needed) {
        if (needed <= array.length) {
            return array;
        }
        int next = array.length;
        while (next < needed) {
            next <<= 1;
        }
        return Arrays.copyOf(array, next);
    }

    /**
     * Resolves a single codepoint to its token id.
     *
     * <p>BMP codepoints use the flat {@code bmpSingletonIds} array. Supplementary codepoints fall
     * back to the {@code tokenToId} HashMap (which allocates a temporary String).
     */
    private Integer resolveCodePointTokenId(
            CharSequence text, int pos, int codePoint, int charCount) {
        if (codePoint < bmpSingletonIds.length) {
            int sid = bmpSingletonIds[codePoint];
            return sid >= 0 ? sid : null;
        }
        return tokenToId.get(text.subSequence(pos, pos + charCount).toString());
    }

    private boolean isByteTokenId(int tokenId) {
        return tokenId >= 0 && tokenId < isByteToken.length && isByteToken[tokenId];
    }

    private int resolveByteTokenId(int unsignedByte) {
        int id = byteTokenIds[unsignedByte];
        if (id < 0) {
            throw new IllegalArgumentException(
                    String.format("Missing byte token <0x%02X>", unsignedByte));
        }
        return id;
    }

    private static boolean isByteToken(Vocabulary vocabulary, int tokenId, String token) {
        return token != null
                && token.length() == 6
                && token.startsWith("<0x")
                && token.endsWith(">")
                && vocabulary.isTokenOfType(tokenId, StandardTokenType.BYTE);
    }

    private static void validateByteFallbackTable(int[] byteTokenIds) {
        int byteTokenCount = 0;
        boolean hasNonZeroByteToken = false;
        for (int i = 0; i < byteTokenIds.length; i++) {
            if (byteTokenIds[i] >= 0) {
                byteTokenCount++;
                if (i != 0) {
                    hasNonZeroByteToken = true;
                }
            }
        }
        if (hasNonZeroByteToken || byteTokenCount > 1) {
            for (int i = 0; i < byteTokenIds.length; i++) {
                if (byteTokenIds[i] < 0) {
                    throw new IllegalArgumentException(
                            String.format("Byte fallback table is partial, missing <0x%02X>", i));
                }
            }
        }
    }

    private static byte parseByteToken(String token) {
        return (byte) Integer.parseInt(token.substring(3, 5), 16);
    }

    private static int tryParseByteTokenValue(String token) {
        if (token == null
                || token.length() != 6
                || !token.startsWith("<0x")
                || !token.endsWith(">")) {
            return -1;
        }
        try {
            return Integer.parseInt(token.substring(3, 5), 16);
        } catch (NumberFormatException e) {
            return -1;
        }
    }
}

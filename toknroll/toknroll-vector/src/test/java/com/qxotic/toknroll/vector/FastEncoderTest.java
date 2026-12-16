package com.qxotic.toknroll.vector;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.spi.TiktokenEngine;
import com.qxotic.toknroll.spi.TiktokenTables;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.Test;

class FastEncoderTest {

    /** The 256 bytes and nothing merged: a word encodes as its bytes. */
    private static final TiktokenTables BYTES =
            new TiktokenTables() {
                @Override
                public int tokenCount() {
                    return 256;
                }

                @Override
                public byte[] tokenBytes(int id) {
                    return new byte[] {(byte) id};
                }

                @Override
                public int mergeCount() {
                    return 0;
                }

                @Override
                public int mergeLeft(int merge) {
                    throw new IndexOutOfBoundsException();
                }

                @Override
                public int mergeRight(int merge) {
                    throw new IndexOutOfBoundsException();
                }

                @Override
                public int mergeResult(int merge) {
                    throw new IndexOutOfBoundsException();
                }

                @Override
                public int mergeRank(int merge) {
                    throw new IndexOutOfBoundsException();
                }

                @Override
                public boolean ignoreMerges() {
                    return false;
                }
            };

    /** The bytes and one merge, "aa" as 256. */
    private static final TiktokenTables AA =
            new TiktokenTables() {
                @Override
                public int tokenCount() {
                    return 257;
                }

                @Override
                public byte[] tokenBytes(int id) {
                    return id == 256 ? new byte[] {'a', 'a'} : new byte[] {(byte) id};
                }

                @Override
                public int mergeCount() {
                    return 1;
                }

                @Override
                public int mergeLeft(int merge) {
                    return 'a';
                }

                @Override
                public int mergeRight(int merge) {
                    return 'a';
                }

                @Override
                public int mergeResult(int merge) {
                    return 256;
                }

                @Override
                public int mergeRank(int merge) {
                    return 0;
                }

                @Override
                public boolean ignoreMerges() {
                    return false;
                }
            };

    /** A scratch lives on across calls, so its edge stamps may have counted up to anything. */
    @Test
    void aLargeMergeIsTheSameWhateverStampTheScratchReached() {
        FastEncoder encoder = new FastEncoder(AA, BitSplit.forRules(TiktokenEngine.CL100K));
        byte[] word = "a".repeat(200).getBytes(StandardCharsets.UTF_8);
        int[] expected = new int[100];
        Arrays.fill(expected, 256);
        for (int stamp : new int[] {1, -50, -1, Integer.MAX_VALUE - 50}) {
            FastEncoder.Scratch s = new FastEncoder.Scratch(null);
            s.stamp = stamp;
            IdBuffer out = new IdBuffer(16);
            encoder.merge(word, 0, word.length, out, s);
            assertArrayEquals(expected, Arrays.copyOf(out.array(), out.size()), "from " + stamp);
        }
    }

    @Test
    void manyThreadsAtOnceGetTheSameIds() throws Exception {
        FastEncoder encoder = new FastEncoder(BYTES, BitSplit.forRules(TiktokenEngine.CL100K));
        String text = "the cat sat on the mat, and the dog sat on the log. ".repeat(2000);
        int[] expected = ids(text);
        try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
            List<Future<int[]>> calls = new ArrayList<>();
            for (int i = 0; i < 64 * Runtime.getRuntime().availableProcessors(); i++) {
                calls.add(
                        threads.submit(
                                () -> {
                                    IntSequence.Builder out = IntSequence.newBuilder(16);
                                    encoder.encode(text, 0, text.length(), out);
                                    return out.build().toArray();
                                }));
            }
            for (Future<int[]> call : calls) {
                assertArrayEquals(expected, call.get());
            }
        }
    }

    @Test
    void aGiantWordLeavesTheEncoderWorking() {
        FastEncoder encoder = new FastEncoder(BYTES, BitSplit.forRules(TiktokenEngine.CL100K));
        String giant = "x".repeat(1 << 20);
        for (String text : new String[] {"a few words", giant, "a few words"}) {
            IntSequence.Builder out = IntSequence.newBuilder(16);
            encoder.encode(text, 0, text.length(), out);
            assertArrayEquals(ids(text), out.build().toArray());
        }
    }

    @Test
    void emptyPiecesAndLargeTailEmitExactIds() {
        FastEncoder encoder = new FastEncoder(BYTES, BitSplit.forRules(TiktokenEngine.CL100K));
        byte[] utf8 = "hello".getBytes(StandardCharsets.UTF_8);
        int[] ends = {0, 2, 2, 5, 5};
        IntSequence.Builder out = IntSequence.newBuilder(16);
        encoder.encodeWords(utf8, 0, ends, ends.length, out);
        assertArrayEquals(ids("hello"), out.build().toArray());

        int[] manyTailEnds = new int[FastEncoder.BATCH + 10];
        manyTailEnds[0] = utf8.length;
        Arrays.fill(manyTailEnds, 1, manyTailEnds.length, utf8.length);
        IntSequence.Builder tailOut = IntSequence.newBuilder(16);
        encoder.encodeWords(utf8, 0, manyTailEnds, manyTailEnds.length, tailOut);
        assertArrayEquals(ids("hello"), tailOut.build().toArray());
    }

    @Test
    void encodeWordsHandlesZeroCountAndUnpaddedTailFallback() {
        FastEncoder encoder = new FastEncoder(BYTES, BitSplit.forRules(TiktokenEngine.CL100K));
        byte[] utf8 = "0123456789abcdefghij".getBytes(StandardCharsets.UTF_8);

        IntSequence.Builder emptyOut = IntSequence.newBuilder(8);
        encoder.encodeWords(utf8, 0, new int[0], 0, emptyOut);
        assertArrayEquals(new int[0], emptyOut.build().toArray());

        // Non-monotonic end leaves an earlier piece starting past text.length - PADDING in place.
        int[] ends = {15, 17, 2};
        IntSequence.Builder out = IntSequence.newBuilder(8);
        encoder.encodeWords(utf8, 0, ends, ends.length, out);
        assertArrayEquals(ids("0123456789abcdefg"), out.build().toArray());
    }

    @Test
    void bitSplitClearsRetainedInputTextReference() throws ReflectiveOperationException {
        BitSplit split = BitSplit.forRules(TiktokenEngine.CL100K);
        BitSplit.Registers regs = new BitSplit.Registers();
        byte[] text = "hello world".getBytes(StandardCharsets.UTF_8);
        int[] ends = new int[16];
        split.split(text, 0, text.length, ends, regs);
        assertNotNull(regs.cachedRun);
        Field textField =
                ((Object) regs.cachedRun).getClass().getSuperclass().getDeclaredField("text");
        textField.setAccessible(true);
        assertNull(textField.get(regs.cachedRun));
    }

    @Test
    void idBufferReserveRejectsNegativeAndOverflow() {
        IdBuffer buf = new IdBuffer(8);
        assertThrows(IllegalArgumentException.class, () -> buf.reserve(-1));
        buf.add(42);
        assertThrows(OutOfMemoryError.class, () -> buf.reserve(Integer.MAX_VALUE));
    }

    private static int[] ids(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        int[] ids = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            ids[i] = bytes[i] & 0xFF;
        }
        return ids;
    }
}

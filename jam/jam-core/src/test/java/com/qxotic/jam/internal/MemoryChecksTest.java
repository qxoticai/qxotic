package com.qxotic.jam.internal;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

class MemoryChecksTest {

    @Test
    void nativeRequirementRejectsHeapSegments() {
        try (Arena arena = Arena.ofConfined()) {
            assertDoesNotThrow(() -> MemoryChecks.requireNative(arena.allocate(1), "operand"));
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            MemoryChecks.requireNative(
                                    MemorySegment.ofArray(new byte[1]), "operand"));
        }
    }

    @Test
    void nativeRequirementRejectsClosedSegments() {
        Arena arena = Arena.ofConfined();
        MemorySegment segment = arena.allocate(1);
        arena.close();

        assertThrows(
                IllegalStateException.class, () -> MemoryChecks.requireNative(segment, "operand"));
    }

    @Test
    void nativeRequirementRejectsCrossThreadConfinedSegments() throws Exception {
        CountDownLatch allocated = new CountDownLatch(1);
        CountDownLatch done = new CountDownLatch(1);
        AtomicReference<MemorySegment> foreign = new AtomicReference<>();
        Thread owner =
                Thread.ofPlatform()
                        .start(
                                () -> {
                                    try (Arena confined = Arena.ofConfined()) {
                                        foreign.set(confined.allocate(16));
                                        allocated.countDown();
                                        done.await();
                                    } catch (InterruptedException e) {
                                        Thread.currentThread().interrupt();
                                    }
                                });
        try {
            allocated.await();
            assertThrows(
                    WrongThreadException.class,
                    () -> MemoryChecks.requireNative(foreign.get(), "operand"));
        } finally {
            done.countDown();
            owner.join();
        }
    }

    @Test
    void writableRequirementRejectsReadOnlySegments() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rw = arena.allocate(16);
            assertDoesNotThrow(() -> MemoryChecks.requireWritable(rw, "result R"));
            assertThrows(
                    UnsupportedOperationException.class,
                    () -> MemoryChecks.requireWritable(rw.asReadOnly(), "result R"));
        }
    }

    @Test
    void everyDtypeAcceptsOnlyAnInBoundsSpan() {
        try (Arena arena = Arena.ofConfined()) {
            int rows = 3;
            long offset = 7;
            for (GGMLType type : GGMLType.values()) {
                int rowElements = type.elementsPerBlock();
                int stride = 2 * rowElements;
                long required = type.spanBytes(rows, stride, rowElements);
                MemorySegment exact = arena.allocate(offset + required);

                assertDoesNotThrow(
                        () ->
                                MemoryChecks.checkSegment(
                                        type.name(),
                                        exact,
                                        offset,
                                        type.code(),
                                        stride,
                                        rows,
                                        rowElements));
                assertThrows(
                        IndexOutOfBoundsException.class,
                        () ->
                                MemoryChecks.checkSegment(
                                        type.name(),
                                        exact,
                                        offset + 1,
                                        type.code(),
                                        stride,
                                        rows,
                                        rowElements));
                assertThrows(
                        IndexOutOfBoundsException.class,
                        () ->
                                MemoryChecks.checkSegment(
                                        type.name(),
                                        exact,
                                        -1,
                                        type.code(),
                                        stride,
                                        rows,
                                        rowElements));
                assertThrows(
                        IndexOutOfBoundsException.class,
                        () ->
                                MemoryChecks.checkSegment(
                                        type.name(),
                                        exact,
                                        Long.MAX_VALUE,
                                        type.code(),
                                        stride,
                                        rows,
                                        rowElements));
            }
        }
    }

    @Test
    void spanCheckBoundsAnyByteCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(16, 8);
            MemoryChecks.checkSpan("blob", segment, 0, 16);
            MemoryChecks.checkSpan("blob", segment, 16, 0);
            for (long[] bad : new long[][] {{0, 17}, {1, 16}, {-1, 1}, {17, 0}}) {
                IndexOutOfBoundsException e =
                        assertThrows(
                                IndexOutOfBoundsException.class,
                                () -> MemoryChecks.checkSpan("blob", segment, bad[0], bad[1]));
                assertTrue(e.getMessage().contains("blob"), e.getMessage());
            }
        }
    }

    @Test
    void rejectsByteSpanOverflow() {
        try (Arena arena = Arena.ofConfined()) {
            assertThrows(
                    IndexOutOfBoundsException.class,
                    () ->
                            MemoryChecks.checkSegment(
                                    "operand",
                                    arena.allocate(1),
                                    0,
                                    GGMLType.F32.code(),
                                    Integer.MAX_VALUE,
                                    Integer.MAX_VALUE,
                                    1));
        }
    }
}

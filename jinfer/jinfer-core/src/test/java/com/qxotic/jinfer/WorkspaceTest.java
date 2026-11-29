package com.qxotic.jinfer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import org.junit.jupiter.api.Test;

class WorkspaceTest {

    @Test
    void reusesTheHighWaterBuffersAfterRewind() {
        try (Arena arena = Arena.ofShared()) {
            var workspace = new Workspace(MemoryAllocators.ofArena(arena));
            Memory<MemorySegment> first = workspace.allocateMemory(64, 64);
            Memory<MemorySegment> second = workspace.allocateMemory(128, 64);

            workspace.rewind();
            assertSame(first, workspace.allocateMemory(32, 64));
            assertSame(second, workspace.allocateMemory(128, 64));

            workspace.rewind();
            Memory<MemorySegment> grown = workspace.allocateMemory(65, 64);
            assertEquals(65, grown.byteSize());
            workspace.rewind();
            assertSame(grown, workspace.allocateMemory(65, 64));
        }
    }

    @Test
    void floatsAtLeastReusesAnyLargeEnoughArray() {
        try (Arena arena = Arena.ofShared()) {
            var workspace = new Workspace(MemoryAllocators.ofArena(arena));
            float[] first = workspace.floatsAtLeast(100);
            float[] second = workspace.floatsAtLeast(10);
            assertEquals(2, workspace.heapAllocations());

            workspace.rewind();
            assertSame(first, workspace.floatsAtLeast(40)); // smaller: same array
            assertSame(second, workspace.floatsAtLeast(10));
            assertEquals(2, workspace.heapAllocations());

            workspace.rewind();
            float[] grown = workspace.floatsAtLeast(101); // larger: replaced once
            assertEquals(101, grown.length);
            workspace.rewind();
            assertSame(grown, workspace.floatsAtLeast(101));
            assertEquals(3, workspace.heapAllocations());
        }
    }

    @Test
    void alternatingSizeAndAlignmentStabilizesAtHighWaterMark() {
        try (Arena arena = Arena.ofShared()) {
            var workspace = new Workspace(MemoryAllocators.ofArena(arena));
            workspace.allocateMemory(128, 8);
            assertEquals(1, workspace.backingAllocations());

            workspace.rewind();
            Memory<MemorySegment> upgraded = workspace.allocateMemory(32, 64);
            assertEquals(128, upgraded.byteSize());
            assertEquals(2, workspace.backingAllocations());

            for (int i = 0; i < 4; i++) {
                workspace.rewind();
                assertSame(upgraded, workspace.allocateMemory(128, 8));
                workspace.rewind();
                assertSame(upgraded, workspace.allocateMemory(32, 64));
            }
            assertEquals(2, workspace.backingAllocations());
        }
    }
}

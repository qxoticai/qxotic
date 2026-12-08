package com.qxotic.jota.runtime.xla;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryAccess;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryDomains;
import com.qxotic.jota.memory.MemoryOperations;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Objects;

/**
 * Host memory standing for an XLA device (phase A of the plan): tensors of the {@code xla} device
 * live in host {@link MemorySegment}s, and every execution copies its inputs to the PJRT device and
 * its result back. Element access and bulk operations are the host ones, except that an {@link
 * XlaMemory} that is only read (element reads, the source of a copy) is passed as its {@link
 * XlaMemory#reader() reader}, so its device mirror survives the read.
 *
 * <p>Allocations are GC-managed ({@link Arena#ofAuto()}): a memory is freed once unreachable.
 */
final class XlaMemoryDomain implements MemoryDomain<MemorySegment> {

    /** Host-side services (access, operations); the global arena is never allocated from here. */
    private static final MemoryDomain<MemorySegment> HOST =
            MemoryDomains.of(MemoryAllocators.ofArena(Arena.global()));

    private final Device device;
    private final MemoryAllocator<MemorySegment> allocator;
    private final MemoryAccess<MemorySegment> access = new Access(HOST.directAccess());
    private final MemoryOperations<MemorySegment> operations =
            new Operations(HOST.memoryOperations());

    XlaMemoryDomain(Device device) {
        this.device = Objects.requireNonNull(device, "device");
        this.allocator = new Allocator(device);
    }

    /** The memory to give a host operation that only reads it. */
    static Memory<MemorySegment> forRead(Memory<MemorySegment> memory) {
        return memory instanceof XlaMemory xla ? xla.reader() : memory;
    }

    @Override
    public Device device() {
        return device;
    }

    @Override
    public MemoryAllocator<MemorySegment> memoryAllocator() {
        return allocator;
    }

    @Override
    public MemoryAccess<MemorySegment> directAccess() {
        return access;
    }

    @Override
    public MemoryOperations<MemorySegment> memoryOperations() {
        return operations;
    }

    @Override
    public void close() {}

    /** Host element access; reads keep device mirrors, writes go through {@code base()}. */
    private record Access(MemoryAccess<MemorySegment> host) implements MemoryAccess<MemorySegment> {

        @Override
        public byte readByte(Memory<MemorySegment> memory, long byteOffset) {
            return host.readByte(forRead(memory), byteOffset);
        }

        @Override
        public short readShort(Memory<MemorySegment> memory, long byteOffset) {
            return host.readShort(forRead(memory), byteOffset);
        }

        @Override
        public int readInt(Memory<MemorySegment> memory, long byteOffset) {
            return host.readInt(forRead(memory), byteOffset);
        }

        @Override
        public float readFloat(Memory<MemorySegment> memory, long byteOffset) {
            return host.readFloat(forRead(memory), byteOffset);
        }

        @Override
        public long readLong(Memory<MemorySegment> memory, long byteOffset) {
            return host.readLong(forRead(memory), byteOffset);
        }

        @Override
        public double readDouble(Memory<MemorySegment> memory, long byteOffset) {
            return host.readDouble(forRead(memory), byteOffset);
        }

        @Override
        public void writeByte(Memory<MemorySegment> memory, long byteOffset, byte value) {
            host.writeByte(memory, byteOffset, value);
        }

        @Override
        public void writeShort(Memory<MemorySegment> memory, long byteOffset, short value) {
            host.writeShort(memory, byteOffset, value);
        }

        @Override
        public void writeInt(Memory<MemorySegment> memory, long byteOffset, int value) {
            host.writeInt(memory, byteOffset, value);
        }

        @Override
        public void writeFloat(Memory<MemorySegment> memory, long byteOffset, float value) {
            host.writeFloat(memory, byteOffset, value);
        }

        @Override
        public void writeLong(Memory<MemorySegment> memory, long byteOffset, long value) {
            host.writeLong(memory, byteOffset, value);
        }

        @Override
        public void writeDouble(Memory<MemorySegment> memory, long byteOffset, double value) {
            host.writeDouble(memory, byteOffset, value);
        }
    }

    /** Host bulk operations; copy sources keep device mirrors, destinations drop them. */
    private record Operations(MemoryOperations<MemorySegment> host)
            implements MemoryOperations<MemorySegment> {

        @Override
        public void copy(
                Memory<MemorySegment> src,
                long srcByteOffset,
                Memory<MemorySegment> dst,
                long dstByteOffset,
                long byteSize) {
            host.copy(forRead(src), srcByteOffset, dst, dstByteOffset, byteSize);
        }

        @Override
        public void copyFromNative(
                Memory<MemorySegment> src,
                long srcByteOffset,
                Memory<MemorySegment> dst,
                long dstByteOffset,
                long byteSize) {
            host.copyFromNative(forRead(src), srcByteOffset, dst, dstByteOffset, byteSize);
        }

        @Override
        public void copyToNative(
                Memory<MemorySegment> src,
                long srcByteOffset,
                Memory<MemorySegment> dst,
                long dstByteOffset,
                long byteSize) {
            host.copyToNative(forRead(src), srcByteOffset, dst, dstByteOffset, byteSize);
        }

        @Override
        public void fillByte(Memory<MemorySegment> memory, long byteOffset, long byteSize, byte v) {
            host.fillByte(memory, byteOffset, byteSize, v);
        }

        @Override
        public void fillShort(
                Memory<MemorySegment> memory, long byteOffset, long byteSize, short v) {
            host.fillShort(memory, byteOffset, byteSize, v);
        }

        @Override
        public void fillInt(Memory<MemorySegment> memory, long byteOffset, long byteSize, int v) {
            host.fillInt(memory, byteOffset, byteSize, v);
        }

        @Override
        public void fillLong(Memory<MemorySegment> memory, long byteOffset, long byteSize, long v) {
            host.fillLong(memory, byteOffset, byteSize, v);
        }

        @Override
        public void fillFloat(
                Memory<MemorySegment> memory, long byteOffset, long byteSize, float v) {
            host.fillFloat(memory, byteOffset, byteSize, v);
        }

        @Override
        public void fillDouble(
                Memory<MemorySegment> memory, long byteOffset, long byteSize, double v) {
            host.fillDouble(memory, byteOffset, byteSize, v);
        }
    }

    private record Allocator(Device device) implements MemoryAllocator<MemorySegment> {

        @Override
        public Memory<MemorySegment> allocateMemory(long byteSize, long byteAlignment) {
            if (byteSize < 0) {
                throw new IllegalArgumentException("invalid byteSize, must be >= 0");
            }
            if (byteAlignment <= 0 || (byteAlignment & (byteAlignment - 1)) != 0) {
                throw new IllegalArgumentException("invalid byteAlignment, not a power of 2");
            }
            return new XlaMemory(
                    device, Arena.ofAuto().allocate(byteSize, Math.max(byteAlignment, 64)));
        }

        @Override
        public long defaultByteAlignment() {
            return 64;
        }

        @Override
        public long memoryGranularity() {
            return Byte.BYTES;
        }

        @Override
        public boolean supportsDataType(DataType dataType) {
            return XlaDataTypes.isSupported(dataType);
        }
    }
}

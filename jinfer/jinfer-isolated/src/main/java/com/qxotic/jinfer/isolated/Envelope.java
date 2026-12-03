package com.qxotic.jinfer.isolated;

import com.qxotic.jota.runtime.isolated.SharedMemoryMappings;
import com.qxotic.jota.runtime.isolated.SharedMemoryPool;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;

/**
 * How a large call travels: a request body above the inline limit (media, a big batch of texts) is
 * written into a pooled shared memory file instead of the message frame, and an output known in
 * advance and above the limit (embedding vectors) gets a region of the same file for the child to
 * write into. Small calls stay inline.
 *
 * <p>Envelope: {@code bool shared}; inline: {@code bytes body}; shared: {@code string path, i64
 * bodyLength, i64 outputOffset, i64 outputBytes} (the body at offset 0, no output region when
 * {@code outputBytes == 0}).
 */
final class Envelope {

    /** Parent side: bodies and outputs above this many bytes go through shared memory. */
    static final String INLINE_LIMIT_PROPERTY = "jinfer.isolated.inlineLimitBytes";

    static final long DEFAULT_INLINE_LIMIT = 1L << 20;

    private Envelope() {}

    static long inlineLimit() {
        return Long.getLong(INLINE_LIMIT_PROPERTY, DEFAULT_INLINE_LIMIT);
    }

    /** Parent side: one call's envelope and the shared memory it holds until the call ends. */
    static final class Outgoing implements AutoCloseable {
        private final byte[] bytes;
        private final SharedMemoryPool.Lease lease;
        private final long outputOffset;
        private final long outputBytes;
        private boolean failed;

        private Outgoing(
                byte[] bytes, SharedMemoryPool.Lease lease, long outputOffset, long outputBytes) {
            this.bytes = bytes;
            this.lease = lease;
            this.outputOffset = outputOffset;
            this.outputBytes = outputBytes;
        }

        /**
         * Wraps {@code body}, reserving {@code outputBytes} for the answer when it is above the
         * limit; {@code pool} is only used then.
         */
        static Outgoing wrap(byte[] body, long outputBytes, long inlineLimit, Pool pool) {
            boolean sharedOutput = outputBytes > inlineLimit;
            if (body.length <= inlineLimit && !sharedOutput) {
                return new Outgoing(
                        Wire.writer().bool(false).bytes(body).toByteArray(), null, 0, 0);
            }
            long offset = sharedOutput ? align(body.length) : 0;
            long reserved = sharedOutput ? outputBytes : 0;
            SharedMemoryPool.Lease lease = pool.get().acquire(Math.max(1, offset + reserved));
            MemorySegment shm = lease.file().segment();
            MemorySegment.copy(body, 0, shm, ValueLayout.JAVA_BYTE, 0, body.length);
            byte[] envelope =
                    Wire.writer()
                            .bool(true)
                            .string(lease.file().path().toString())
                            .i64(body.length)
                            .i64(offset)
                            .i64(reserved)
                            .toByteArray();
            return new Outgoing(envelope, lease, offset, reserved);
        }

        byte[] bytes() {
            return bytes;
        }

        /** The output region the child wrote into, or null when the answer is inline. */
        MemorySegment output() {
            return outputBytes == 0
                    ? null
                    : lease.file().segment().asSlice(outputOffset, outputBytes);
        }

        /** The call failed or was abandoned: the child may still write, never reuse the file. */
        void failed() {
            failed = true;
        }

        @Override
        public void close() {
            if (lease == null) {
                return;
            }
            if (failed) {
                lease.discard();
            } else {
                lease.close();
            }
        }
    }

    /** A lazily created pool, closed with its owner. */
    static final class Pool implements AutoCloseable {
        private SharedMemoryPool pool;
        private boolean closed;

        synchronized SharedMemoryPool get() {
            if (closed) {
                throw new IllegalStateException("closed");
            }
            if (pool == null) {
                pool = new SharedMemoryPool();
            }
            return pool;
        }

        @Override
        public synchronized void close() {
            closed = true;
            if (pool != null) {
                pool.close();
            }
        }
    }

    /** Child side: the body to read and the output region, if any, mapped for this call. */
    static final class Incoming implements AutoCloseable {
        private final Wire.Reader body;
        private final SharedMemoryMappings.Lease lease;
        private final MemorySegment output;

        private Incoming(Wire.Reader body, SharedMemoryMappings.Lease lease, MemorySegment output) {
            this.body = body;
            this.lease = lease;
            this.output = output;
        }

        static Incoming open(byte[] envelope, SharedMemoryMappings mappings) {
            Wire.Reader r = Wire.reader(envelope);
            if (!r.bool()) {
                return new Incoming(Wire.reader(r.bytes()), null, null);
            }
            Path path = Path.of(r.string());
            long bodyLength = r.i64();
            long outputOffset = r.i64();
            long outputBytes = r.i64();
            SharedMemoryMappings.Lease lease = mappings.open(path);
            try {
                MemorySegment shm = lease.segment();
                byte[] body = shm.asSlice(0, bodyLength).toArray(ValueLayout.JAVA_BYTE);
                MemorySegment output =
                        outputBytes == 0 ? null : shm.asSlice(outputOffset, outputBytes);
                return new Incoming(Wire.reader(body), lease, output);
            } catch (RuntimeException e) {
                lease.close();
                throw e;
            }
        }

        Wire.Reader body() {
            return body;
        }

        /** Where the answer's bulk goes, or null to answer inline. */
        MemorySegment output() {
            return output;
        }

        @Override
        public void close() {
            if (lease != null) {
                lease.close();
            }
        }
    }

    private static long align(long n) {
        return (n + 63) & ~63L;
    }
}

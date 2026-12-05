package com.qxotic.jota.distributed.session;

import com.qxotic.jota.memory.MemoryView;

/**
 * One sequence whose state (KV cache) lives on the worker ranks. Owned by one caller at a time;
 * micro-batches come back in submission order.
 */
public interface RemoteSequence extends AutoCloseable {

    long id();

    int contextCapacity();

    /**
     * Sends the input activation of {@code batch} into the pipeline without waiting; blocks only
     * when {@code queueDepth} micro-batches of the pipeline are already in flight.
     */
    void submit(MemoryView<?> input, MicroBatch batch);

    /**
     * Waits for the oldest submitted micro-batch and copies its output activation into {@code
     * output}.
     *
     * @return the micro-batch that came back
     */
    MicroBatch receive(MemoryView<?> output);

    /** {@link #submit} then {@link #receive}. */
    default MicroBatch forward(MemoryView<?> input, MicroBatch batch, MemoryView<?> output) {
        submit(input, batch);
        return receive(output);
    }

    /** Micro-batches submitted and not yet received. */
    int inFlight();

    /** Frees the sequence's state on every rank. */
    @Override
    void close();
}

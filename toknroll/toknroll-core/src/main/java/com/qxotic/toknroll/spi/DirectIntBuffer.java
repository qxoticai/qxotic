package com.qxotic.toknroll.spi;

/**
 * Optional capability for {@link com.qxotic.toknroll.IntSequence.Builder} implementations backed by
 * a growable {@code int[]} that fast encoders can write directly into without an intermediate
 * buffer copy.
 */
public interface DirectIntBuffer {

    /**
     * Ensures room for at least {@code extra} elements past {@link #size()} and returns the array.
     */
    int[] reserveDirect(int extra);

    /** Returns the backing array whose valid prefix has length {@link #size()}. */
    int[] arrayDirect();

    /** Returns the current element count in the backing array. */
    int size();

    /** Sets the element count after writing within a range obtained from {@link #reserveDirect}. */
    void setSizeDirect(int newSize);

    /** Appends a single element directly to the backing array. */
    default void addDirect(int value) {
        int pos = size();
        reserveDirect(1)[pos] = value;
        setSizeDirect(pos + 1);
    }
}

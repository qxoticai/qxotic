package com.qxotic.toknroll.vector;

import com.qxotic.toknroll.spi.DirectIntBuffer;
import java.util.Arrays;

/**
 * Token ids as an array the encoder writes into directly: it reserves room, writes past the size
 * and sets the size.
 */
final class IdBuffer implements DirectIntBuffer {
    private static final int MAX_ARRAY_SIZE = Integer.MAX_VALUE - 8;

    private int[] array;
    private int size;

    IdBuffer(int capacity) {
        this.array = new int[Math.max(capacity, 8)];
    }

    /** The array, with room for at least {@code extra} ids past the size. */
    int[] reserve(int extra) {
        if (extra < 0) {
            throw new IllegalArgumentException("negative extra: " + extra);
        }
        long needed = (long) size + extra;
        if (needed > MAX_ARRAY_SIZE) {
            throw new OutOfMemoryError("Required IdBuffer size too large: " + needed);
        }
        if (needed > array.length) {
            long grown = array.length + (array.length >>> 1);
            int next = (int) Math.min(MAX_ARRAY_SIZE, Math.max(needed, grown));
            array = Arrays.copyOf(array, next);
        }
        return array;
    }

    void add(int id) {
        reserve(1)[size++] = id;
    }

    /** The array as it is now; ids at and past the size mean nothing. */
    int[] array() {
        return array;
    }

    @Override
    public int size() {
        return size;
    }

    /** Sets the size, after the ids up to it were written within a {@link #reserve}. */
    void size(int size) {
        if (size < 0 || size > array.length) {
            throw new IllegalArgumentException("size " + size + " of " + array.length);
        }
        this.size = size;
    }

    @Override
    public int[] reserveDirect(int extra) {
        return reserve(extra);
    }

    @Override
    public int[] arrayDirect() {
        return array;
    }

    @Override
    public void setSizeDirect(int newSize) {
        size(newSize);
    }

    @Override
    public void addDirect(int value) {
        add(value);
    }
}

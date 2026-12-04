package com.qxotic.jinfer.models.qwen4exp;

/**
 * The {@code k} largest of {@code n} scores, as {@code ggml_top_k} picks them on the CPU backend:
 * {@code std::partial_sort} under {@code data[a] > data[b]} (ggml-cpu/ops.cpp:8906). Equal scores
 * at the cut - pools whose every indexer head scored below zero all tie at 0 - are kept or dropped
 * by the heap's own moves, so this replays libstdc++'s {@code __partial_sort}: a heap of the first
 * {@code k} indices, then each later index replaces the heap's smallest when strictly larger.
 */
final class Qwen4ExpTopK {
    private Qwen4ExpTopK() {}

    /** Fills {@code heap[0, k)} with the picked indices, in heap order. Requires {@code k <= n}. */
    static void select(float[] score, int n, int k, int[] heap) {
        for (int i = 0; i < k; i++) heap[i] = i;
        if (k >= 2)
            for (int parent = (k - 2) / 2; parent >= 0; parent--)
                adjust(score, heap, parent, k, heap[parent]);
        for (int i = k; i < n; i++)
            if (k > 0 && score[i] > score[heap[0]]) adjust(score, heap, 0, k, i); // __pop_heap
    }

    /** libstdc++ {@code __adjust_heap}: sink the hole to a leaf, then {@code __push_heap}. */
    private static void adjust(float[] score, int[] heap, int hole, int len, int value) {
        int top = hole, child = hole;
        while (child < (len - 1) / 2) {
            child = 2 * (child + 1);
            if (score[heap[child]] > score[heap[child - 1]]) child--;
            heap[hole] = heap[child];
            hole = child;
        }
        if ((len & 1) == 0 && child == (len - 2) / 2) {
            child = 2 * (child + 1);
            heap[hole] = heap[child - 1];
            hole = child - 1;
        }
        int parent = (hole - 1) / 2;
        while (hole > top && score[heap[parent]] > score[value]) {
            heap[hole] = heap[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        heap[hole] = value;
    }
}

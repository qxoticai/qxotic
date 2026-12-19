package com.qxotic.jinfer.models.nanbeige;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

final class NanbeigeDecoderTest {

    private static final int DIM = 4;
    private static final int PHYS_LAYERS = 2;
    private static final int HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final int HEAD_SIZE = 2; // queryDim = 8 != dim, kvDim = 4
    private static final int FF = 6;
    private static final int VOCAB = 8;

    private static Nanbeige.Configuration config(int numLoops, boolean skipLoopFinalNorm) {
        return new Nanbeige.Configuration(
                DIM,
                PHYS_LAYERS,
                numLoops,
                skipLoopFinalNorm,
                HEADS,
                KV_HEADS,
                HEAD_SIZE,
                FF,
                VOCAB,
                16,
                1e-5f,
                1.0f / (float) Math.sqrt(HEAD_SIZE),
                10_000d,
                HEAD_SIZE);
    }

    @Test
    void batchedIncrementalAndResetAgreeOnLoopedNonSquareAttention() {
        try (Arena arena = Arena.ofConfined()) {
            Nanbeige model = model(MemoryAllocators.ofArena(arena), config(2, false));
            int[] prompt = {1, 3, 5, 2};
            float[][] batched = new float[prompt.length][];

            try (Nanbeige.State state = model.newState(16, prompt.length)) {
                model.ingest(state, Batch.score(prompt));
                for (int i = 0; i < prompt.length; i++) {
                    batched[i] = logits(model, state, i);
                }
                assertArrayEquals(batched[0], logits(model, state, 0));
            }

            try (Nanbeige.State state = model.newState(16, prompt.length)) {
                model.ingest(state, Batch.prefill(prompt));
                float[] prefilled = logits(model, state, 0);
                assertArrayEquals(batched[prompt.length - 1], prefilled, 1e-4f, "prefill");
                assertArrayEquals(prefilled, logits(model, state, 0), "repeated prefill logits");

                state.reset();
                model.ingest(state, Batch.prefill(new int[] {prompt[0], prompt[1]}));
                model.ingest(state, Batch.prefill(new int[] {prompt[2], prompt[3]}));
                assertArrayEquals(
                        batched[prompt.length - 1],
                        logits(model, state, 0),
                        1e-4f,
                        "chunked prefill");

                int nextToken = 4;
                model.ingest(state, Batch.step(nextToken));
                float[] afterStep = logits(model, state, 0);
                try (Nanbeige.State ref = model.newState(16, prompt.length + 1)) {
                    model.ingest(ref, Batch.score(new int[] {1, 3, 5, 2, nextToken}));
                    assertArrayEquals(
                            logits(model, ref, prompt.length),
                            afterStep,
                            1e-4f,
                            "step after prefill");
                }
            }

            try (Nanbeige.State state = model.newState(16, 1)) {
                for (int i = 0; i < prompt.length; i++) {
                    model.ingest(state, Batch.step(prompt[i]));
                    assertArrayEquals(batched[i], logits(model, state, 0), 1e-4f, "step " + i);
                }
                state.reset();
                for (int token : prompt) model.ingest(state, Batch.step(token));
                assertArrayEquals(batched[prompt.length - 1], logits(model, state, 0), 1e-4f);
            }
        }
    }

    @Test
    void loopCountAndInterLoopNormAffectOutputs() {
        try (Arena arena = Arena.ofConfined()) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            int[] prompt = {1, 4, 2};
            float[] oneLoop = run(model(memory, config(1, false)), prompt);
            float[] twoLoopsNormed = run(model(memory, config(2, false)), prompt);
            float[] twoLoopsSkipped = run(model(memory, config(2, true)), prompt);

            assertFalse(Arrays.equals(oneLoop, twoLoopsNormed));
            assertFalse(Arrays.equals(twoLoopsNormed, twoLoopsSkipped));
        }
    }

    @Test
    void checkpointCodecRoundTripsAllLogicalLoopLayers() {
        try (Arena arena = Arena.ofConfined()) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Nanbeige model = model(memory, config(2, false));
            CheckpointCodec<Nanbeige.State> codec = model.checkpointCodec().orElseThrow();
            assertEquals(4, model.configuration().numberOfLayers());

            MemorySegment blob;
            long kvBytesPerLayer = (long) 3 * model.configuration().kvDim() * Short.BYTES;
            MemorySegment[] capturedK = new MemorySegment[model.configuration().numberOfLayers()];
            MemorySegment[] capturedV = new MemorySegment[model.configuration().numberOfLayers()];
            try (Nanbeige.State src = model.newState(16, 4)) {
                model.ingest(src, Batch.prefill(new int[] {1, 2, 3}));
                blob = arena.allocate(codec.byteSize(3));
                codec.capture(src, 0, 3, blob);
                for (int l = 0; l < capturedK.length; l++) {
                    capturedK[l] = arena.allocate(kvBytesPerLayer);
                    capturedV[l] = arena.allocate(kvBytesPerLayer);
                    MemorySegment.copy(
                            src.keyCache[l].memory().base(), 0, capturedK[l], 0, kvBytesPerLayer);
                    MemorySegment.copy(
                            src.valueCache[l].memory().base(), 0, capturedV[l], 0, kvBytesPerLayer);
                }
            }

            try (Nanbeige.State dst = model.newState(16, 2)) {
                // Dirty every KV cache slot first so restore proves full overwrite across all 4
                // logical layers.
                for (int l = 0; l < model.configuration().numberOfLayers(); l++) {
                    dst.keyCache[l].memory().base().fill((byte) 0x5A);
                    dst.valueCache[l].memory().base().fill((byte) 0xA5);
                }
                codec.restore(dst, 0, 3, blob);
                for (int l = 0; l < capturedK.length; l++) {
                    assertEquals(
                            -1L,
                            MemorySegment.mismatch(
                                    capturedK[l],
                                    0,
                                    kvBytesPerLayer,
                                    dst.keyCache[l].memory().base(),
                                    0,
                                    kvBytesPerLayer));
                    assertEquals(
                            -1L,
                            MemorySegment.mismatch(
                                    capturedV[l],
                                    0,
                                    kvBytesPerLayer,
                                    dst.valueCache[l].memory().base(),
                                    0,
                                    kvBytesPerLayer));
                }
            }
        }
    }

    @Test
    void guardsInvalidInputsAndClosedWeights() {
        Nanbeige closedModel;
        Nanbeige.State activeState;
        try (Arena weightsArena = Arena.ofConfined()) {
            closedModel = model(MemoryAllocators.ofArena(weightsArena), config(2, false));
            activeState = closedModel.newState(8, 2);
            assertThrows(
                    IllegalArgumentException.class, () -> closedModel.newState(17, 1), "maxCtx");
            assertThrows(
                    IllegalArgumentException.class,
                    () -> closedModel.ingest(activeState, Batch.prefill(new int[] {0, 1, 2})));
            assertThrows(
                    IllegalArgumentException.class,
                    () -> closedModel.ingest(activeState, Batch.step(VOCAB)));
            closedModel.ingest(activeState, Batch.step(0));
            assertThrows(IllegalArgumentException.class, () -> closedModel.logits(activeState, 1));
        }
        try (activeState) {
            assertThrows(
                    IllegalStateException.class,
                    () -> closedModel.ingest(activeState, Batch.step(1)));
            assertThrows(IllegalStateException.class, () -> closedModel.logits(activeState, 0));
        }
    }

    private static float[] run(Nanbeige model, int[] prompt) {
        try (Nanbeige.State state = model.newState(16, prompt.length)) {
            model.ingest(state, Batch.prefill(prompt));
            return logits(model, state, 0);
        }
    }

    private static float[] logits(Nanbeige model, Nanbeige.State state, int output) {
        return Views.toFloatArray(
                Views.castToSegmentBacked(model.logits(state, output), "logits"), "logits");
    }

    private static Nanbeige model(
            MemoryAllocator<MemorySegment> memory, Nanbeige.Configuration cfg) {
        Random rng = new Random(42);
        Nanbeige.LayerWeights[] layers = new Nanbeige.LayerWeights[cfg.physicalLayers()];
        for (int i = 0; i < layers.length; i++) {
            layers[i] =
                    new Nanbeige.LayerWeights(
                            normWeight(memory, DIM, rng),
                            matrix(memory, cfg.queryDim(), DIM, rng),
                            matrix(memory, cfg.kvDim(), DIM, rng),
                            matrix(memory, cfg.kvDim(), DIM, rng),
                            matrix(memory, DIM, cfg.queryDim(), rng),
                            normWeight(memory, DIM, rng),
                            matrix(memory, FF, DIM, rng),
                            matrix(memory, FF, DIM, rng),
                            matrix(memory, DIM, FF, rng));
        }
        Nanbeige.Weights weights =
                new Nanbeige.Weights(
                        matrix(memory, VOCAB, DIM, rng),
                        normWeight(memory, DIM, rng),
                        matrix(memory, VOCAB, DIM, rng),
                        layers,
                        RoPE.plain(cfg.ropeDimensionCount(), cfg.ropeTheta()));
        return new Nanbeige(cfg, null, weights);
    }

    private static MemoryView<MemorySegment> matrix(
            MemoryAllocator<MemorySegment> memory, int rows, int cols, Random rng) {
        float[] data = new float[rows * cols];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) ((rng.nextDouble() - 0.5) * 0.4);
        }
        MemoryView<MemorySegment> view = Views.allocateF32(memory, rows, cols);
        Views.copyFromArray(view, 0, data, 0, data.length, "matrix");
        return view;
    }

    private static MemoryView<MemorySegment> normWeight(
            MemoryAllocator<MemorySegment> memory, int size, Random rng) {
        float[] data = new float[size];
        for (int i = 0; i < size; i++) {
            data[i] = 0.8f + rng.nextFloat() * 0.4f;
        }
        return Views.fromFloatArray(memory, data);
    }
}

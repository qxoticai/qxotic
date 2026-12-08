package com.qxotic.jinfer.models.qwen3;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen3.Qwen3HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.RandomWeights;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Validation step 9 for Qwen3: {@link KvCheckpoints} writes the layout of {@code
 * Qwen3CheckpointCodec}, so a checkpoint moves between the Java model and a runner either way and
 * both continue alike.
 */
class Qwen3HloCheckpointTest {

    private static final int CONTEXT = 32;
    private static final int[] PROMPT = {3, 1, 4, 1, 5, 9, 2};
    private static final int[] NEXT = {6, 5, 3};

    @Test
    void checkpointsMoveBothWays() {
        Qwen3.Configuration c = Qwen3HloParityTest.config(8);
        ExportedModel exported =
                Qwen3HloExporter.export(c, new Qwen3HloExporter.Options(CONTEXT, 8, 1));
        Map<String, float[]> w = RandomWeights.of(exported.manifest().weights(), new Random(42));
        KvCheckpoints hlo = KvCheckpoints.ofLayers(c.numberOfLayers());
        try (Arena arena = Arena.ofShared();
                HloRunner runner = new InterpreterHloRunner(exported)) {
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            for (Slot s : exported.manifest().weights()) {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, w.get(s.name()))
                                .view(Shape.flat(s.type().dims())));
            }
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            Qwen3 model = new Qwen3(c, null, Qwen3.loadWeights(tensors, c));
            CheckpointCodec<Qwen3.State> codec = model.checkpointCodec().orElseThrow();
            int p = PROMPT.length;
            for (int n : new int[] {0, 1, p, CONTEXT}) {
                assertEquals(codec.byteSize(n), hlo.byteSize(runner, n), "positions " + n);
            }
            MemorySegment blob = arena.allocate(codec.byteSize(p));

            Qwen3.State state = model.newState(CONTEXT, 16);
            model.ingest(state, Batch.prefill(PROMPT));
            codec.capture(state, 0, p, blob);
            hlo.restore(runner, 0, p, blob);
            runner.resumeAt(p);
            continueBoth("java -> runner", model, state, runner);

            runner.reset();
            runner.forward(PROMPT);
            blob.fill((byte) 0);
            hlo.capture(runner, 0, p, blob);
            Qwen3.State restored = model.newState(CONTEXT, 16);
            codec.restore(restored, 0, p, blob);
            restored.resumeAt(p);
            continueBoth("runner -> java", model, restored, runner);
        }
    }

    private static void continueBoth(
            String label, Qwen3 model, Qwen3.State state, HloRunner runner) {
        for (int token : NEXT) {
            model.ingest(state, Batch.step(token));
            @SuppressWarnings("unchecked")
            float[] expected =
                    Views.toFloatArray(
                            (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
            float[] actual = runner.forward(token);
            System.out.printf(
                    "qwen3 checkpoint %s, token %d: logits max abs err %.2e%n",
                    label, token, Hlo.maxAbsErr(expected, actual));
            assertClose(expected, actual, 2e-4, 1e-3);
        }
    }
}

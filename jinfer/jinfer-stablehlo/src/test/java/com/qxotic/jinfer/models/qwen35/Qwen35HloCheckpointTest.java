package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloCheckpoints;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.HostData;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Plan §8.4: {@link Qwen35HloCheckpoints} reads and writes jinfer's own Qwen3.5 checkpoint layout,
 * so a checkpoint moves between the Java model and a runner either way and both continue alike.
 */
class Qwen35HloCheckpointTest {

    private static final int CONTEXT = 32;
    private static final int[] PROMPT = {3, 1, 4, 1, 5, 9, 2};
    private static final int[] NEXT = {6, 5, 3};

    @Test
    void byteSizeMatchesTheJavaCodec() {
        for (Qwen35.Configuration c :
                new Qwen35.Configuration[] {
                    Qwen35HloParityTest.config(), Qwen35HloParityTest.moeConfig()
                }) {
            Qwen35HloCheckpoints hlo = new Qwen35HloCheckpoints(c);
            CheckpointCodec<Qwen35.State> java = new Qwen35CheckpointCodec(c);
            for (int n : new int[] {0, 1, 7, 32}) {
                assertEquals(java.byteSize(n), hlo.byteSize(n), "positions " + n);
            }
        }
    }

    @Test
    void interpreter() {
        roundTrips(InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        roundTrips(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    private static void roundTrips(Function<ExportedModel, HloRunner> open) {
        Qwen35.Configuration c = Qwen35HloParityTest.config();
        ExportedModel exported =
                Qwen35HloExporter.export(c, new Qwen35HloExporter.Options(CONTEXT, 8, 1));
        Map<String, float[]> w =
                Qwen35HloParityTest.weights(exported.manifest().weights(), new Random(42));
        Qwen35HloCheckpoints hlo = new Qwen35HloCheckpoints(c);
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            runner.bindWeights(
                    (slot, a) ->
                            HostData.fromFloats(a, slot.type().elementType(), w.get(slot.name())));
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
            for (Slot s : exported.manifest().weights()) {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, w.get(s.name()))
                                .view(Shape.flat(s.type().dims())));
            }
            Qwen35 model = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            CheckpointCodec<Qwen35.State> codec = model.checkpointCodec().orElseThrow();
            int p = PROMPT.length;
            MemorySegment blob = arena.allocate(codec.byteSize(p));

            // Java -> runner
            Qwen35.State state = model.newState(CONTEXT, 16);
            model.ingest(state, Batch.prefill(PROMPT));
            codec.capture(state, 0, p, blob);
            hlo.restore(runner, 0, p, blob);
            runner.resumeAt(p);
            continueBoth("java -> " + runner.getClass().getSimpleName(), model, state, runner);

            // runner -> Java
            runner.reset();
            runner.forward(PROMPT);
            blob.fill((byte) 0);
            hlo.capture(runner, 0, p, blob);
            Qwen35.State restored = model.newState(CONTEXT, 16);
            codec.restore(restored, 0, p, blob);
            restored.resumeAt(p);
            continueBoth(runner.getClass().getSimpleName() + " -> java", model, restored, runner);
        }
    }

    private static void continueBoth(
            String label, Qwen35 model, Qwen35.State state, HloRunner runner) {
        for (int token : NEXT) {
            model.ingest(state, Batch.step(token));
            @SuppressWarnings("unchecked")
            float[] expected =
                    Views.toFloatArray(
                            (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
            float[] actual = runner.forward(token);
            System.out.printf(
                    "qwen35 checkpoint %s, token %d at %d: logits max abs err %.2e%n",
                    label,
                    token,
                    runner.position() - 1,
                    com.qxotic.jinfer.stablehlo.testing.Hlo.maxAbsErr(expected, actual));
            assertClose(expected, actual, 1.5e-3, 1e-3);
        }
    }
}

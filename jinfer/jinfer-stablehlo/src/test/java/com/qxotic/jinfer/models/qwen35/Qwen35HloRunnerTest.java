package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.HostData;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The tiny dense and MoE Qwen3.5 of {@link Qwen35HloParityTest} through each {@link HloRunner}
 * (entry selection, padding, splitting of long prompts, state kept by the runner) against the Java
 * model: the interpreter always, XLA when a PJRT plugin is configured ({@code jota.xla.plugin}),
 * IREE when its compiler and runtime libraries are ({@code jota.iree.compiler.lib}, {@code
 * jota.iree.runtime.lib} or the packaged runtime).
 */
class Qwen35HloRunnerTest {

    private static final int CONTEXT = 32;

    /** A prompt longer than the largest bucket (split 8 + 2), then a short one, then decodes. */
    private static final int[][] CALLS = {{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, {5, 8, 9}, {7}, {9}, {3}};

    @Test
    void interpreterDense() {
        check(Qwen35HloParityTest.config(), InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoe() {
        check(Qwen35HloParityTest.moeConfig(), InterpreterHloRunner::new);
    }

    @Test
    void xlaDense() {
        check(Qwen35HloParityTest.config(), xla());
    }

    @Test
    void xlaMoe() {
        check(Qwen35HloParityTest.moeConfig(), xla());
    }

    @Test
    void ireeDense() {
        check(Qwen35HloParityTest.config(), iree());
    }

    @Test
    void ireeMoe() {
        check(Qwen35HloParityTest.moeConfig(), iree());
    }

    private static Function<ExportedModel, HloRunner> xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(
                XlaPlugin.configured(config).isPresent(),
                "no PJRT plugin: " + config.describeLookup(XlaConfig.PLUGIN));
        return m -> new XlaHloRunner(m, XlaPlugin.load(config), null);
    }

    private static Function<ExportedModel, HloRunner> iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        return m -> new IreeHloRunner(m, config);
    }

    private static void check(Qwen35.Configuration c, Function<ExportedModel, HloRunner> open) {
        ExportedModel exported =
                Qwen35HloExporter.export(c, new Qwen35HloExporter.Options(CONTEXT, 8, 1));
        Map<String, float[]> w =
                Qwen35HloParityTest.weights(exported.manifest().weights(), new Random(42));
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
            Qwen35.State state = model.newState(CONTEXT, 16);

            for (int[] tokens : CALLS) {
                model.ingest(
                        state, tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                @SuppressWarnings("unchecked")
                float[] expected =
                        Views.toFloatArray(
                                (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                int pos = runner.position();
                float[] actual = runner.forward(tokens);
                System.out.printf(
                        "qwen35 %s %s, %d tokens at %d: logits max abs err %.2e%n",
                        runner.getClass().getSimpleName(),
                        c.expertCount() > 0 ? "moe" : "dense",
                        tokens.length,
                        pos,
                        Hlo.maxAbsErr(expected, actual));
                assertClose(expected, actual, 1.5e-3, 1e-3);
                compareState(c, state, runner.state());
            }
        }
    }

    private static void compareState(Qwen35.Configuration c, Qwen35.State s, List<float[]> hlo) {
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isFullAttention()[l]) {
                assertClose(Hlo.f16ToFloats(s.keyCache[l]), hlo.get(i++), 2e-3, 2e-3);
                assertClose(Hlo.f16ToFloats(s.valueCache[l]), hlo.get(i++), 2e-3, 2e-3);
            } else {
                assertClose(Views.toFloatArray(s.convState[l], "conv"), hlo.get(i++), 1e-4, 1e-3);
                assertClose(
                        Views.toFloatArray(s.recurrentState[l], "ssm"), hlo.get(i++), 1e-4, 1e-3);
            }
        }
    }
}

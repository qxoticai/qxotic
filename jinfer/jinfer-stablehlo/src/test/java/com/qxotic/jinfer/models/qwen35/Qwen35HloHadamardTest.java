package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.PrismRotation;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.HostData;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Constructor;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;

/**
 * Plan §8.3: a Prism (Hadamard-folded) checkpoint. The same {@code prism.hadamard.*} metadata is
 * read by jinfer's {@code Hadamard.read} (for the Java model) and by {@link PrismRotation#read}
 * (for the export); the program rotates the folded projections' inputs and the embedding rows as
 * the Java model does.
 */
class Qwen35HloHadamardTest {

    private static final int CONTEXT = 32;
    private static final int BLOCK = 8;
    private static final int[][] CALLS = {{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, {5, 8}, {7}, {9}};

    /** Prism metadata for {@code c}: explicit random signs per input width. */
    static GGUF prism(Qwen35.Configuration c, boolean grouped, Random r) {
        List<String> folded = new ArrayList<>();
        for (int i = 0; i < c.numberOfLayers(); i++) {
            String[] kinds =
                    c.isFullAttention()[i]
                            ? new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}
                            : new String[] {"attn_qkv", "attn_gate", "ssm_out"};
            for (String k : kinds) {
                folded.add("blk." + i + "." + k + ".weight");
            }
            for (String k : new String[] {"ffn_gate", "ffn_up", "ffn_down"}) {
                folded.add("blk." + i + "." + k + ".weight");
            }
        }
        Set<Integer> widthSet = new java.util.LinkedHashSet<>();
        widthSet.add(c.embeddingLength());
        widthSet.add(c.numberOfHeads() * c.headSize());
        widthSet.add(c.ssmInnerSize());
        widthSet.add(c.hiddenDim());
        int[] widths = widthSet.stream().mapToInt(Integer::intValue).toArray();
        int total = widthSet.stream().mapToInt(Integer::intValue).sum();
        int[] values = new int[total];
        for (int i = 0; i < total; i++) {
            values[i] = r.nextBoolean() ? 1 : -1;
        }
        Builder b =
                Builder.newBuilder()
                        .putInteger("prism.hadamard.version", 2)
                        .putBoolean("prism.hadamard.tied_output", true)
                        .putString(
                                "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
                        .putString("prism.hadamard.axis", "input-last-dimension")
                        .putInteger("prism.hadamard.block_size", BLOCK)
                        .putArrayOfString(
                                "prism.hadamard.weight_names", folded.toArray(String[]::new))
                        .putArrayOfString(
                                "prism.hadamard.inverse_weight_names",
                                new String[] {"token_embd.weight"})
                        .putString("prism.hadamard.sign_mode", "explicit")
                        .putArrayOfInteger("prism.hadamard.sign_widths", widths)
                        .putArrayOfInteger("prism.hadamard.sign_values", values)
                        .putBoolean("prism.hadamard.gdn_v_grouped", grouped);
        return b.build();
    }

    @Test
    void plainCheckpointHasNoRotation() {
        GGUF none = Builder.newBuilder().putString("general.name", "plain").build();
        assertNull(PrismRotation.read(none, Qwen35HloParityTest.config(), Set.of()));
    }

    @Test
    void untiedOutputIsRefusedLikeTheJavaReader() {
        Qwen35.Configuration c = Qwen35HloParityTest.config();
        GGUF g = prism(c, false, new Random(1));
        assertThrows(
                IllegalArgumentException.class,
                () -> PrismRotation.read(g, c, Set.of("output.weight")));
        assertThrows(
                IllegalArgumentException.class, () -> Hadamard.read(g, c, Set.of("output.weight")));
    }

    @Test
    void groupedDeltaOut() throws Exception {
        check(true);
    }

    @Test
    void tiledDeltaOut() throws Exception {
        check(false);
    }

    private static void check(boolean grouped) throws Exception {
        Qwen35.Configuration c = Qwen35HloParityTest.config();
        GGUF gguf = prism(c, grouped, new Random(grouped ? 5 : 6));
        Set<String> names = new HashSet<>(List.of("token_embd.weight"));
        PrismRotation rotation = PrismRotation.read(gguf, c, names);
        assertEquals(grouped ? c.ssmTimeStepRank() / c.ssmGroupCount() : 1, rotation.repeats());
        Hadamard javaRotation = Hadamard.read(gguf, c, names);

        Qwen35HloExporter.Options options =
                new Qwen35HloExporter.Options(CONTEXT, 8, 1).withRotation(rotation);
        ExportedModel exported = Qwen35HloExporter.export(c, options);
        Hlo.assertVerifies(exported.program());
        Map<String, float[]> w =
                Qwen35HloParityTest.weights(exported.manifest().weights(), new Random(42));
        try (Arena arena = Arena.ofShared();
                HloRunner runner = new InterpreterHloRunner(exported)) {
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
            // the constructor taking a rotation is private: loadModel reaches it from a GGUF file
            Constructor<Qwen35> ctor =
                    Qwen35.class.getDeclaredConstructor(
                            Qwen35.Configuration.class,
                            Tokenizer.class,
                            Qwen35.Weights.class,
                            com.qxotic.jinfer.media.MediaProjector.class,
                            Hadamard.class);
            ctor.setAccessible(true);
            Qwen35 model =
                    ctor.newInstance(c, null, Qwen35.loadWeights(tensors, c), null, javaRotation);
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
                        "qwen35 prism (%s), %d tokens at %d: logits max abs err %.2e%n",
                        grouped ? "grouped" : "tiled",
                        tokens.length,
                        pos,
                        Hlo.maxAbsErr(expected, actual));
                assertClose(expected, actual, 1.5e-3, 1e-3);
            }
        }
    }
}

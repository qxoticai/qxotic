package com.qxotic.jam.vector;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jam.JAM;
import com.qxotic.jam.scalar.ScalarJAM;
import java.io.IOException;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.CodeElement;
import java.lang.classfile.CodeModel;
import java.lang.classfile.MethodModel;
import java.lang.classfile.instruction.InvokeInstruction;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * Structural and behavioral guard for {@code VectorSupport.vectorSegment} routing in {@code
 * jam-vector}.
 *
 * <p>Under GraalVM native image, a {@code *Vector.fromMemorySegment} directly on an unrouted caller
 * {@code MemorySegment} whose base merges heap and native types miscompiles to a GP fault (see
 * {@link VectorSupport#vectorSegment}). Routing weight segments once inside {@link BandGemm}
 * eliminates the per-kernel boilerplate; this test pins that contract and exercises sliced NVFP4
 * weights against {@link ScalarJAM}.
 */
final class VectorSegmentRoutingTest {

    @Test
    void rowDequantReceivesAlreadyRoutedWeightSegmentAndBase() throws Exception {
        Method deq =
                BandGemm.RowDequant.class.getDeclaredMethod(
                        "dequantize",
                        MemorySegment.class,
                        long.class,
                        long.class,
                        int.class,
                        MemorySegment.class,
                        long.class);
        assertTrue(deq != null);
    }

    @Test
    void noBandDequantKernelCallsVectorSegmentManually() throws IOException {
        Path root = Path.of("target", "classes", "com", "qxotic", "jam", "vector").toAbsolutePath();
        assertTrue(Files.isDirectory(root), "compiled classes missing at " + root);

        List<String> offenders = new ArrayList<>();
        int checkedKernels = 0;

        try (Stream<Path> files = Files.list(root)) {
            for (Path file : files.sorted().toList()) {
                String name = file.getFileName().toString();
                if (!name.endsWith("Kernel.class")) continue;
                checkedKernels++;
                ClassModel cls = ClassFile.of().parse(file);
                for (MethodModel method : cls.methods()) {
                    if (!method.methodName().stringValue().startsWith("dequantize")) continue;
                    CodeModel code = method.code().orElse(null);
                    if (code == null) continue;
                    for (CodeElement el : code.elementList()) {
                        if (el instanceof InvokeInstruction inv
                                && inv.owner()
                                        .asInternalName()
                                        .equals("com/qxotic/jam/vector/VectorSupport")
                                && (inv.name().stringValue().equals("vectorSegment")
                                        || inv.name().stringValue().equals("vectorBase"))) {
                            offenders.add(
                                    name.replace(".class", "")
                                            + "."
                                            + method.methodName().stringValue());
                        }
                    }
                }
            }
        }

        assertTrue(checkedKernels >= 10, "expected >= 10 *Kernel classes, found " + checkedKernels);
        assertTrue(
                offenders.isEmpty(),
                () ->
                        "BandGemm routes w once; RowDequant kernels must use the passed (ws, wb)"
                                + " instead of re-routing: "
                                + offenders);
    }

    @Test
    void nvfp4WithNonZeroWeightOffsetMatchesScalar() {
        Assumptions.assumeTrue(VectorSupport.F_SPECIES.vectorBitSize() >= 128);
        int m = 16, n = 4, k = 256;
        long prefixBytes = 19; // deliberately unaligned prefix before the weight slice
        Random rng = new Random(77);
        JAM vector = new VectorJAM(JAM.Parallel.INLINE);
        JAM scalar = new ScalarJAM(JAM.Parallel.INLINE);

        try (Arena arena = Arena.ofConfined()) {
            QuantWeights.Weight raw = QuantWeights.encode(JAM.NVFP4, m, k, arena, rng);
            MemorySegment paddedW = arena.allocate(prefixBytes + raw.seg().byteSize(), 64);
            MemorySegment.copy(raw.seg(), 0, paddedW, prefixBytes, raw.seg().byteSize());

            float[] av = QuantWeights.gaussians(n * k, rng);
            MemorySegment a = arena.allocate((long) av.length * Float.BYTES, 64);
            for (int i = 0; i < av.length; i++) a.set(JAVA_FLOAT_UNALIGNED, i * 4L, av[i]);

            MemorySegment ov = arena.allocate((long) n * m * Float.BYTES, 64);
            MemorySegment os = arena.allocate((long) n * m * Float.BYTES, 64);

            assertEquals(
                    JAM.OK,
                    vector.mm(
                            paddedW,
                            prefixBytes,
                            JAM.NVFP4,
                            k,
                            a,
                            0,
                            JAM.F32,
                            k,
                            ov,
                            0,
                            JAM.F32,
                            m,
                            m,
                            n,
                            k));
            assertEquals(
                    JAM.OK,
                    scalar.mm(
                            paddedW,
                            prefixBytes,
                            JAM.NVFP4,
                            k,
                            a,
                            0,
                            JAM.F32,
                            k,
                            os,
                            0,
                            JAM.F32,
                            m,
                            m,
                            n,
                            k));
            for (int i = 0; i < n * m; i++) {
                float expected = os.get(JAVA_FLOAT_UNALIGNED, i * 4L);
                float actual = ov.get(JAVA_FLOAT_UNALIGNED, i * 4L);
                assertEquals(expected, actual, 1e-3f + 1e-4f * Math.abs(expected), "idx " + i);
            }
        }
    }
}

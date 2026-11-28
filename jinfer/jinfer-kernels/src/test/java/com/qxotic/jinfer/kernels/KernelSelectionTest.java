package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Segments;
import com.sun.management.HotSpotDiagnosticMXBean;
import java.lang.management.ManagementFactory;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Pins the kernel selection this JVM runs under to the properties it was started with.
 *
 * <p>Every kernel picks its implementation from a static constant read once at class initialization
 * ({@code -Djinfer.convTile}, {@code -Djinfer.vector.width}, {@code -Djinfer.vector.gdn}, {@code
 * -Djinfer.vector.mamba2*}, the JAM rungs on the classpath), so the only way to run the suite
 * against a non-default implementation is a JVM started with that property. {@code
 * jinfer-kernels/pom.xml} does exactly that: one surefire execution per selection, each re-running
 * the whole suite. This test is what makes a misspelled or silently ignored property fail loudly
 * instead of re-testing the default.
 *
 * <p>Run one selection by hand with {@code mvn test -pl jinfer-kernels -Dkernels.execution=<id>}.
 */
class KernelSelectionTest {

    @Test
    void convTileFollowsTheProperty() {
        int expected =
                switch (System.getProperty("jinfer.convTile", "auto")) {
                    case "4x1" -> 0;
                    case "4x2" -> 1;
                    case "4x4" -> 2;
                    case "auto" -> {
                        String architecture = System.getProperty("os.arch", "");
                        yield architecture.equalsIgnoreCase("aarch64")
                                        || architecture.equalsIgnoreCase("arm64")
                                ? 2
                                : 0;
                    }
                    default -> throw new AssertionError("class init accepted a bad convTile");
                };
        assertEquals(expected, Convolutions.tileCode(), "jinfer.convTile");
    }

    @Test
    void aMisspelledConvTileFailsNamingThePropertyAndTheChoices() {
        assertEquals(0, Convolutions.selectTileCode("4x1", "aarch64"));
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> Convolutions.selectTileCode("4X4", "amd64"));
        assertEquals("jinfer.convTile: auto, 4x1, 4x2 or 4x4, not '4X4'", e.getMessage());
    }

    @Test
    void automaticConvTileRecognizesArmArchitectureAliases() {
        assertEquals(2, Convolutions.selectTileCode("auto", "aarch64"));
        assertEquals(2, Convolutions.selectTileCode("auto", "ARM64"));
        assertEquals(0, Convolutions.selectTileCode("auto", "amd64"));
    }

    @Test
    void vectorWidthFollowsTheProperty() {
        Integer requested = Integer.getInteger("jinfer.vector.width");
        if (requested != null) {
            assertEquals(requested.intValue(), Segments.vectorBits(), "jinfer.vector.width");
        } else {
            assertTrue(Segments.vectorBits() > 0, "the default selects the Vector API");
        }
        assertEquals(Segments.vectorBits() != 0, Segments.USE_VECTOR_API);
    }

    @Test
    void vectorJitFollowsThePropertyOrTheDetection() {
        String knob = System.getProperty("jinfer.vector.jit", "auto");
        boolean trusted =
                switch (knob) {
                    case "fast" -> true;
                    case "slow" -> false;
                    default -> Segments.vectorJitDetected();
                };
        assertEquals(
                Segments.USE_VECTOR_API && trusted, Segments.FAST_VECTOR_JIT, "jinfer.vector.jit");
    }

    @Test
    void detectionReadsTheCompilerOption() throws Exception {
        // the rule from the port: java.vm.version says "jvmci" on GraalVM even under
        // -XX:-UseJVMCICompiler, so the VM option is the only honest source; a JDK without JVMCI
        // (Temurin) has no such option at all, which the detection reads as C2
        boolean jvmci;
        try {
            jvmci =
                    Boolean.parseBoolean(
                            ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean.class)
                                    .getVMOption("UseJVMCICompiler")
                                    .getValue());
        } catch (IllegalArgumentException noJvmci) {
            jvmci = false;
        }
        assertEquals(jvmci, Segments.vectorJitDetected());
        assertFalse(Segments.IN_NATIVE_IMAGE, "JVM test runs are not native images");
    }

    @Test
    void recurrenceSwitchesFollowTheProperties() {
        assertEquals(
                Boolean.parseBoolean(System.getProperty("jinfer.vector.gdn", "true")),
                VectorGatedDeltaNet.enabled(),
                "jinfer.vector.gdn");
        assertEquals(
                Boolean.parseBoolean(System.getProperty("jinfer.vector.mamba2", "true")),
                VectorMamba2.scanEnabled(),
                "jinfer.vector.mamba2");
        assertEquals(
                Boolean.parseBoolean(System.getProperty("jinfer.vector.mamba2Norm", "true")),
                VectorMamba2.normEnabled(),
                "jinfer.vector.mamba2Norm");
    }

    @Test
    void jamRungsMatchTheClasspath() {
        // the default executions exclude every jam-* jar, so the Java floor is what runs;
        // jam-parity puts jam-vector back and asserts the rung itself
        List<String> rungs = MatMul.jamRungs();
        String expected = System.getProperty("jinfer.kernels.expectJam", "");
        assertEquals(
                expected.isEmpty() ? List.of() : List.of(expected.split(",")),
                rungs,
                "jinfer.kernels.expectJam");
    }
}

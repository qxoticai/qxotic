package com.qxotic.jota.runtime.xla;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBufferType;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import com.qxotic.jota.runtime.xla.pjrt.PjrtException;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.tir.TirConversion;
import com.qxotic.jota.stablehlo.tir.TirToStableHlo;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.tensor.Tensor;
import com.qxotic.jota.tensor.TracedGraphs;
import com.qxotic.jota.tensor.Tracer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * Drives a real PJRT plugin through the FFM bindings. Skipped unless a plugin is configured ({@code
 * -Djota.xla.plugin=...}, {@code JOTA_XLA_PLUGIN}, or a jota.properties file; see {@link
 * XlaConfig}).
 */
class PjrtSmokeTest {

    private static PjrtApi api;
    private static PjrtClient client;

    @BeforeAll
    static void open() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(
                XlaPlugin.configured(config).isPresent(),
                "no PJRT plugin configured: " + config.describeLookup(XlaConfig.PLUGIN));
        api = XlaPlugin.load(config);
        client = PjrtClient.create(api);
    }

    @AfterAll
    static void close() {
        if (client != null) {
            client.close();
        }
    }

    @Test
    void describesPluginAndDevices() {
        assertEquals(PjrtApi.MAJOR, api.majorVersion());
        assertTrue(api.supports("PJRT_Client_Compile"));
        assertFalse(client.platformName().isEmpty());
        assertFalse(client.devices().isEmpty());
        System.out.println(
                api
                        + ", platform "
                        + client.platformName()
                        + " "
                        + client.platformVersion()
                        + ", "
                        + client.devices().size()
                        + " device(s) of kind "
                        + client.devices().get(0).kind());
        api.attributes()
                .forEach((k, v) -> System.out.println("  " + k + " = " + PjrtApi.format(v)));
    }

    @Test
    void createsClientWithOptions() {
        // cpu_device_count: the one option the XLA CPU plugin reads (from both the pinned wheel
        // and current openxla builds); other plugins refuse it, with the plugin's message
        assumeTrue("cpu".equals(client.platformName()), "not the CPU plugin");
        try (PjrtClient two = PjrtClient.create(api, Map.of("cpu_device_count", 2L))) {
            assertEquals(2, two.devices().size());
        }
        // no wrong-typed option here: the pinned 0.0.1 wheel does not check types and aborts the
        // process (std::bad_variant_access); XlaClientOptions refuses those before the plugin
        assertThrows(
                IllegalArgumentException.class,
                () -> PjrtClient.create(api, Map.of("cpu_device_count", 2)),
                "Integer is not one of the value types");
    }

    @Test
    void uploadsWithByteStrides() {
        // a 3x2 transposed view of the row-major 2x3 [[1,2,3],[4,5,6]]: element (i, j) at 4*(i +
        // 3j)
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment host = arena.allocate(JAVA_FLOAT, 6);
            host.copyFrom(MemorySegment.ofArray(new float[] {1, 2, 3, 4, 5, 6}));
            try (PjrtBuffer b =
                    client.bufferFromHost(
                            host,
                            PjrtBufferType.F32,
                            new long[] {3, 2},
                            new long[] {4, 12},
                            client.devices().get(0))) {
                assertArrayEquals(
                        new float[] {1, 4, 2, 5, 3, 6}, b.toHost(arena).toArray(JAVA_FLOAT));
            }
        }
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        client.bufferFromHost(
                                MemorySegment.NULL,
                                PjrtBufferType.F32,
                                new long[] {3, 2},
                                new long[] {4},
                                client.devices().get(0)));
    }

    @Test
    void resultsAreRowMajorOnTheDevice() {
        // jota reads every result as row-major (an explicit host layout), whatever the device
        // layout; a plugin choosing another layout only makes each read transpose. Checked here
        // so that a GPU plugin's choice shows up in this test's output.
        assumeTrue(api.supports("PJRT_Buffer_GetMemoryLayout"), "no PJRT_Buffer_GetMemoryLayout");
        String text =
                """
                func.func @main(%a: tensor<2x3x4xf32>) -> (tensor<2x3x4xf32>, tensor<4x3x2xf32>) {
                  %0 = stablehlo.add %a, %a : tensor<2x3x4xf32>
                  %1 = stablehlo.transpose %a, dims = [2, 1, 0] : (tensor<2x3x4xf32>) -> tensor<4x3x2xf32>
                  return %0, %1 : tensor<2x3x4xf32>, tensor<4x3x2xf32>
                }
                """;
        try (Arena arena = Arena.ofConfined();
                PjrtLoadedExecutable exe =
                        client.compile(
                                text.getBytes(StandardCharsets.UTF_8),
                                XlaPrograms.PJRT_FORMAT,
                                CompileOptions.singleDevice());
                PjrtBuffer in =
                        client.bufferFromHost(
                                arena.allocate(JAVA_FLOAT, 24),
                                PjrtBufferType.F32,
                                new long[] {2, 3, 4},
                                client.devices().get(0))) {
            assertArrayEquals(new long[] {2, 1, 0}, in.deviceMinorToMajor(), "argument");
            List<PjrtBuffer> results = exe.execute(List.of(in));
            try {
                for (PjrtBuffer r : results) {
                    long[] m = r.deviceMinorToMajor();
                    System.out.println(
                            client.platformName()
                                    + " result layout minor_to_major "
                                    + java.util.Arrays.toString(m));
                    assertTrue(m != null && PjrtBuffer.isRowMajor(m), "row-major result");
                }
            } finally {
                results.forEach(PjrtBuffer::close);
            }
        }
    }

    @Test
    void runsHandWrittenStableHlo() {
        String text =
                """
                func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
                  %0 = stablehlo.add %a, %b : tensor<2x2xf32>
                  %1 = stablehlo.multiply %0, %b : tensor<2x2xf32>
                  return %1 : tensor<2x2xf32>
                }
                """;
        float[] out =
                run(
                        text.getBytes(StandardCharsets.UTF_8),
                        new float[][] {{1, 2, 3, 4}, {10, 20, 30, 40}},
                        new long[] {2, 2});
        assertArrayEquals(new float[] {110, 440, 990, 1760}, out);
    }

    @Test
    void closedExecutableLivesWhileRetained() {
        String text =
                """
                func.func @main(%a: tensor<3xf32>) -> tensor<3xf32> {
                  %0 = stablehlo.add %a, %a : tensor<3xf32>
                  return %0 : tensor<3xf32>
                }
                """;
        PjrtLoadedExecutable exe =
                client.compile(
                        text.getBytes(StandardCharsets.UTF_8),
                        XlaPrograms.PJRT_FORMAT,
                        CompileOptions.singleDevice());
        assertTrue(exe.retain());
        exe.close(); // e.g. evicted from a cache while another thread runs it
        assertTrue(exe.isClosed());
        assertFalse(exe.retain(), "no new reference after close");
        // the holder of the reference can still run it
        float[] out = run(exe, new float[][] {{1, 2, 3}}, new long[][] {{3}});
        assertArrayEquals(new float[] {2, 4, 6}, out);
        exe.release(); // last reference: destroyed now
        assertThrows(IllegalStateException.class, () -> exe.execute(List.of()));
        assertThrows(IllegalStateException.class, exe::release);
        exe.close(); // idempotent
    }

    @Test
    void dispatchedExecutionsChainWithoutWaiting() {
        int n = 1 << 20;
        String text =
                """
                func.func @main(%a: tensor<Nxf32>) -> tensor<Nxf32> {
                  %0 = stablehlo.add %a, %a : tensor<Nxf32>
                  return %0 : tensor<Nxf32>
                }
                """
                        .replace("N", Integer.toString(n));
        float[] input = new float[n];
        for (int i = 0; i < n; i++) {
            input[i] = i % 1000;
        }
        int steps = 20;
        PjrtLoadedExecutable exe =
                client.compile(
                        text.getBytes(StandardCharsets.UTF_8),
                        XlaPrograms.PJRT_FORMAT,
                        CompileOptions.singleDevice());
        try (Arena arena = Arena.ofConfined()) {
            PjrtBuffer current =
                    client.bufferFromHost(
                            arena.allocateFrom(JAVA_FLOAT, input),
                            PjrtBufferType.F32,
                            new long[] {n},
                            client.devices().get(0));
            long awaits = PjrtApi.EVENT_AWAITS.get();
            for (int step = 0; step < steps; step++) {
                PjrtBuffer next = exe.dispatch(List.of(current)).getFirst();
                current.close(); // safe while the dispatched execution still reads it
                current = next;
            }
            exe.close(); // safe while the last executions still run
            assertEquals(
                    awaits, PjrtApi.EVENT_AWAITS.get(), "dispatch should not wait for the device");
            try (PjrtBuffer result = current) {
                result.awaitReady();
                float[] out = result.toHost(arena).toArray(JAVA_FLOAT);
                for (int i = 0; i < n; i += 4099) {
                    assertEquals(input[i] * (1 << steps), out[i], "element " + i);
                }
                assertEquals(input[n - 1] * (1 << steps), out[n - 1]);
            }
        }
    }

    @Test
    void bufferClosedWhileInUseIsDestroyedAfterTheCall() throws Exception {
        String text =
                """
                func.func @main(%a: tensor<1024xf32>) -> tensor<1024xf32> {
                  %0 = stablehlo.add %a, %a : tensor<1024xf32>
                  return %0 : tensor<1024xf32>
                }
                """;
        float[] input = new float[1024];
        for (int i = 0; i < input.length; i++) {
            input[i] = i;
        }
        PjrtDevice device = client.devices().get(0);
        try (PjrtLoadedExecutable exe =
                        client.compile(
                                text.getBytes(StandardCharsets.UTF_8),
                                XlaPrograms.PJRT_FORMAT,
                                CompileOptions.singleDevice());
                Arena arena = Arena.ofShared()) {
            MemorySegment host = arena.allocateFrom(JAVA_FLOAT, input);
            for (int round = 0; round < 20; round++) {
                PjrtBuffer shared =
                        client.bufferFromHost(host, PjrtBufferType.F32, new long[] {1024}, device);
                AtomicInteger ok = new AtomicInteger();
                AtomicInteger refused = new AtomicInteger();
                CountDownLatch start = new CountDownLatch(1);
                List<Thread> threads = new ArrayList<>();
                List<Throwable> failures = Collections.synchronizedList(new ArrayList<>());
                for (int t = 0; t < 4; t++) {
                    threads.add(
                            Thread.ofPlatform()
                                    .start(
                                            () -> {
                                                try {
                                                    start.await();
                                                    for (int k = 0; k < 10; k++) {
                                                        try {
                                                            useShared(exe, shared, input);
                                                            ok.incrementAndGet();
                                                        } catch (IllegalStateException e) {
                                                            refused.incrementAndGet();
                                                        }
                                                    }
                                                } catch (Throwable e) {
                                                    failures.add(e);
                                                }
                                            }));
                }
                threads.add(
                        Thread.ofPlatform()
                                .start(
                                        () -> {
                                            try {
                                                start.await();
                                                Thread.sleep(0, 200_000);
                                                shared.close();
                                            } catch (Throwable e) {
                                                failures.add(e);
                                            }
                                        }));
                start.countDown();
                for (Thread t : threads) {
                    t.join();
                }
                assertTrue(failures.isEmpty(), () -> "failures: " + failures);
                assertEquals(40, ok.get() + refused.get());
                assertTrue(shared.isClosed());
                assertThrows(IllegalStateException.class, shared::dimensions);
                shared.close(); // idempotent
            }
        }
    }

    private static void useShared(PjrtLoadedExecutable exe, PjrtBuffer shared, float[] input) {
        float[] read;
        try (Arena arena = Arena.ofConfined()) {
            read = shared.toHost(arena).toArray(JAVA_FLOAT);
        }
        assertArrayEquals(input, read);
        List<PjrtBuffer> outs = exe.execute(List.of(shared));
        try (PjrtBuffer out = outs.getFirst();
                Arena arena = Arena.ofConfined()) {
            float[] doubled = out.toHost(arena).toArray(JAVA_FLOAT);
            assertEquals(2 * input[1023], doubled[1023]);
        }
    }

    @Test
    void serializedExecutablesLoadAgain() {
        assumeTrue(api.supports("PJRT_Executable_Serialize"), "plugin cannot serialize");
        String text =
                """
                func.func @main(%a: tensor<3xf32>) -> tensor<3xf32> {
                  %0 = stablehlo.multiply %a, %a : tensor<3xf32>
                  return %0 : tensor<3xf32>
                }
                """;
        byte[] serialized;
        try (PjrtLoadedExecutable exe =
                client.compile(
                        text.getBytes(StandardCharsets.UTF_8),
                        XlaPrograms.PJRT_FORMAT,
                        CompileOptions.singleDevice())) {
            serialized = exe.serialize();
        }
        assertTrue(serialized.length > 0);
        try (PjrtLoadedExecutable loaded =
                client.deserialize(serialized, CompileOptions.singleDevice())) {
            float[] out = run(loaded, new float[][] {{1, -2, 3}}, new long[][] {{3}});
            assertArrayEquals(new float[] {1, 4, 9}, out);
        }
    }

    @Test
    void compileErrorsBecomeExceptions() {
        PjrtException e =
                assertThrows(
                        PjrtException.class,
                        () ->
                                client.compile(
                                        "this is not mlir".getBytes(StandardCharsets.UTF_8),
                                        XlaPrograms.PJRT_FORMAT,
                                        CompileOptions.singleDevice()));
        assertEquals("PJRT_Client_Compile", e.function());
        assertFalse(e.getMessage().isBlank());
    }

    @ParameterizedTest
    @EnumSource(XlaPrograms.Format.class)
    void runsExportedJotaGraphs(XlaPrograms.Format format) {
        StableHloVersion target = XlaPrograms.target(api);
        Tensor x = Tensor.of(new float[] {-3f, -0.5f, 0f, 0.75f, 4f, 1.25f}, Shape.of(2, 3));
        Tensor w = Tensor.of(new float[] {0.5f, 1f, -1f, 2f, 1.5f, -0.5f}, Shape.of(3, 2));
        check(format, target, List.of(x, w), t -> t.get(0).matmul(t.get(1)).tanh());
        check(
                format,
                target,
                List.of(x),
                t -> t.get(0).gelu().add(t.get(0).silu()).add(t.get(0).sigmoid()));
        check(
                format,
                target,
                List.of(x),
                t -> t.get(0).transpose(0, 1).exp().sum(DataType.FP32, 1));
    }

    private void check(
            XlaPrograms.Format format,
            StableHloVersion target,
            List<Tensor> inputs,
            Function<List<Tensor>, Tensor> fn) {
        Tensor traced = Tracer.trace(inputs, fn);
        Program program = TirToStableHlo.export(TracedGraphs.graphOf(traced));
        byte[] code = XlaPrograms.encode(program, format, target);
        float[][] in = new float[inputs.size()][];
        long[][] dims = new long[inputs.size()][];
        for (int i = 0; i < inputs.size(); i++) {
            in[i] = floats(inputs.get(i));
            dims[i] = inputs.get(i).shape().flattenModes().toArray();
        }
        float[] expected = floats(traced);
        float[] actual = run(code, in, dims);
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(
                    expected[i],
                    actual[i],
                    1e-5f * Math.max(1f, Math.abs(expected[i])),
                    format
                            + " element "
                            + i
                            + "\n"
                            + new String(
                                    XlaPrograms.encode(program, XlaPrograms.Format.TEXT, target),
                                    StandardCharsets.UTF_8));
        }
    }

    private float[] run(byte[] code, float[][] inputs, long[] dims) {
        long[][] all = new long[inputs.length][];
        java.util.Arrays.fill(all, dims);
        return run(code, inputs, all);
    }

    private float[] run(byte[] code, float[][] inputs, long[][] dims) {
        try (PjrtLoadedExecutable exe =
                client.compile(code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice())) {
            return run(exe, inputs, dims);
        }
    }

    private float[] run(PjrtLoadedExecutable exe, float[][] inputs, long[][] dims) {
        PjrtDevice device = client.devices().get(0);
        try (Arena arena = Arena.ofConfined()) {
            assertEquals(1, exe.numOutputs());
            List<PjrtBuffer> args = new ArrayList<>();
            try {
                for (int i = 0; i < inputs.length; i++) {
                    MemorySegment host = arena.allocateFrom(JAVA_FLOAT, inputs[i]);
                    args.add(client.bufferFromHost(host, PjrtBufferType.F32, dims[i], device));
                }
                List<PjrtBuffer> outs = exe.execute(args);
                try (PjrtBuffer out = outs.get(0)) {
                    assertEquals(PjrtBufferType.F32, out.type());
                    return out.toHost(arena).toArray(JAVA_FLOAT);
                }
            } finally {
                args.forEach(PjrtBuffer::close);
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static float[] floats(Tensor t) {
        DenseElementsAttr d =
                TirConversion.toDense(
                        (MemoryView<MemorySegment>) t.materialize(),
                        TensorType.of(FloatType.F32, t.shape().flattenModes().toArray()));
        float[] out = new float[(int) d.numElements()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) d.getDouble(i);
        }
        return out;
    }
}

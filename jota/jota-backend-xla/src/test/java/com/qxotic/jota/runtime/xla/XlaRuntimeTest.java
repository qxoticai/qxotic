package com.qxotic.jota.runtime.xla;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.DeviceType;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.Stride;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.spi.RuntimeProbeStatus;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.tir.TirConversion;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.tensor.Tensor;
import com.qxotic.jota.tensor.Tracer;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The {@code xla} device through jota's runtime registry. The plugin-free tests always run; the
 * execution tests need a configured plugin (see {@link XlaConfig}).
 */
class XlaRuntimeTest {

    private static final Device XLA = XlaRuntimeProvider.XLA.deviceIndex(0);
    private static final Device PANAMA = DeviceType.PANAMA.deviceIndex(0);

    @Test
    void compileOptionsWireFormat() {
        // CompileOptionsProto{executable_build_options{num_replicas: 1, num_partitions: 1}}
        assertArrayEquals(new byte[] {0x1A, 4, 0x20, 1, 0x28, 1}, CompileOptions.singleDevice());
        // ... plus device_assignment{replica_count: 1, computation_count: 1,
        //     computation_devices{replica_device_ids: 3}}
        assertArrayEquals(
                new byte[] {
                    0x1A, 14, 0x20, 1, 0x28, 1, 0x4A, 8, 0x08, 1, 0x10, 1, 0x1A, 2, 0x08, 3
                },
                CompileOptions.singleDevice(3));
    }

    @Test
    void unavailableWithoutPlugin() {
        assumeFalse(XlaBackend.isConfigured(), "a PJRT plugin is configured");
        var probe = new XlaRuntimeProvider().probe();
        assertEquals(RuntimeProbeStatus.MISSING_SOFTWARE, probe.status());
        assertTrue(probe.hint().contains("JOTA_XLA_PLUGIN"), probe.hint());
        assertEquals(List.of(), new XlaRuntimeProvider().availableDevices());
    }

    @Test
    void runsTensorProgramsOnXla() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        assertTrue(
                Environment.hasRuntimeFor(XLA), () -> Environment.runtimeDiagnostics().toString());

        Tensor x = Tensor.of(new float[] {-3f, -0.5f, 0f, 0.75f, 4f, 1.25f}, Shape.of(2, 3));
        Tensor w = Tensor.of(new float[] {0.5f, 1f, -1f, 2f, 1.5f, -0.5f}, Shape.of(3, 2));
        agree(List.of(x, w), t -> t.get(0).matmul(t.get(1)).tanh());
        agree(List.of(x), t -> t.get(0).gelu().add(t.get(0).silu()).multiply(Tensor.scalar(2f)));
        agree(List.of(x), t -> t.get(0).sum(DataType.FP32, 1).add(t.get(0).max(1)));
        // a strided (transposed) input: copied to row-major before the upload
        agree(List.of(x.transpose(0, 1)), t -> t.get(0).exp());
        // chaining: the result of one XLA execution feeds the next
        agree(List.of(x, w), t -> t.get(0).matmul(t.get(1)).matmul(t.get(0)).sqrt().abs());
    }

    @Test
    void chainedResultsStayOnDevice() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, Shape.of(2, 3));
        Tensor result =
                Environment.with(
                        Environment.withDefaultDevice(XLA),
                        () -> {
                            Tensor a = x.to(XLA);
                            long uploads = XlaMemory.UPLOADS.get();
                            long reuses = XlaMemory.REUSES.get();
                            long downloads = XlaMemory.DOWNLOADS.get();
                            Tensor t = a.exp();
                            t.materialize();
                            long exportsAfterFirst = 0;
                            long awaits = PjrtApi.EVENT_AWAITS.get();
                            long loopUploads = XlaMemory.UPLOADS.get();
                            for (int i = 0; i < 4; i++) {
                                t = t.add(t).multiply(Tensor.scalar(0.5f)).sqrt();
                                t.materialize();
                                if (i == 0) {
                                    exportsAfterFirst = XlaComputeEngine.EXPORTS.get();
                                }
                            }
                            // executions are dispatched: the host waits at most for uploads
                            // (unless jota.xla.sync asks to wait for each one)
                            assertTrue(
                                    XlaBackend.get().sync()
                                            || PjrtApi.EVENT_AWAITS.get() - awaits
                                                    <= XlaMemory.UPLOADS.get() - loopUploads,
                                    "chained executions should not wait for the device");
                            assertEquals(
                                    exportsAfterFirst,
                                    XlaComputeEngine.EXPORTS.get(),
                                    "repeated graphs should not be exported again");
                            System.out.printf(
                                    "chain: uploads %d, device reuses %d, downloads %d%n",
                                    XlaMemory.UPLOADS.get() - uploads,
                                    XlaMemory.REUSES.get() - reuses,
                                    XlaMemory.DOWNLOADS.get() - downloads);
                            assertTrue(
                                    XlaMemory.REUSES.get() - reuses > 0,
                                    "results should feed the next execution on device");
                            assertEquals(
                                    downloads,
                                    XlaMemory.DOWNLOADS.get(),
                                    "nothing should be copied back before the host reads");
                            return t;
                        });
        long downloads = XlaMemory.DOWNLOADS.get();
        float[] values = floats(result);
        assertEquals(downloads + 1, XlaMemory.DOWNLOADS.get());
        // each step is sqrt((t + t) * 0.5) = sqrt(t): four steps give exp(x)^(1/16)
        for (int i = 0; i < values.length; i++) {
            double expected = Math.pow(Math.exp(i + 1), 1.0 / 16);
            assertEquals(expected, values[i], 1e-5 * expected, "element " + i);
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void readOnlyHostAccessKeepsDeviceMirror() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f}, Shape.of(4));
        Environment.with(
                Environment.withDefaultDevice(XLA),
                () -> {
                    Tensor r = x.to(XLA).multiply(Tensor.scalar(2f));
                    MemoryView<MemorySegment> view = (MemoryView<MemorySegment>) r.materialize();
                    XlaMemory memory = (XlaMemory) view.memory();
                    MemoryDomain<MemorySegment> domain =
                            (MemoryDomain<MemorySegment>)
                                    Environment.runtimeFor(XLA).memoryDomain();

                    // reads: one download, mirror kept
                    long downloads = XlaMemory.DOWNLOADS.get();
                    assertArrayEquals(new float[] {2f, 4f, 6f, 8f}, floats(r));
                    assertEquals(4f, domain.directAccess().readFloat(memory, 4));
                    assertEquals(downloads + 1, XlaMemory.DOWNLOADS.get());
                    assertTrue(memory.hasDeviceMirror(), "a read must keep the mirror");

                    // the read result feeds the next execution without an upload
                    long uploads = XlaMemory.UPLOADS.get();
                    long reuses = XlaMemory.REUSES.get();
                    Tensor s = r.add(r);
                    s.materialize();
                    assertEquals(uploads, XlaMemory.UPLOADS.get());
                    assertTrue(XlaMemory.REUSES.get() > reuses);
                    assertArrayEquals(new float[] {4f, 8f, 12f, 16f}, floats(s));

                    // a host write drops the mirror: the next execution sees the new value
                    domain.directAccess().writeFloat(memory, 0, 10f);
                    assertTrue(!memory.hasDeviceMirror(), "a write must drop the mirror");
                    Tensor u = r.add(r);
                    assertArrayEquals(new float[] {20f, 8f, 12f, 16f}, floats(u));
                    return null;
                });
    }

    @Test
    @SuppressWarnings("unchecked")
    void uploadIsKeptAsDeviceCopy() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor h = Tensor.of(new float[] {1f, 2f, 3f, 4f}, Shape.of(4));
        Environment.with(
                Environment.withDefaultDevice(XLA),
                () -> {
                    Tensor x = h.to(XLA); // host memory only
                    XlaMemory memory = (XlaMemory) x.materialize().memory();
                    assertTrue(!memory.hasDeviceMirror());
                    long uploads = XlaMemory.UPLOADS.get();
                    long reuses = XlaMemory.REUSES.get();

                    Tensor a = x.multiply(Tensor.scalar(2f));
                    a.materialize();
                    assertEquals(uploads + 1, XlaMemory.UPLOADS.get(), "first use uploads");
                    assertTrue(memory.hasDeviceMirror(), "the upload is kept");
                    assertTrue(!memory.isHostStale(), "and the host copy is still current");
                    Tensor b = x.add(Tensor.scalar(1f));
                    b.materialize();
                    assertEquals(uploads + 1, XlaMemory.UPLOADS.get(), "second use reuses it");
                    assertEquals(reuses + 1, XlaMemory.REUSES.get());
                    assertArrayEquals(new float[] {2f, 4f, 6f, 8f}, floats(a));
                    assertArrayEquals(new float[] {2f, 3f, 4f, 5f}, floats(b));

                    // a host write drops the kept upload: the next execution uploads the new value
                    MemoryDomain<MemorySegment> domain =
                            (MemoryDomain<MemorySegment>)
                                    Environment.runtimeFor(XLA).memoryDomain();
                    domain.directAccess().writeFloat(memory, 0, 10f);
                    assertTrue(!memory.hasDeviceMirror(), "a write must drop the mirror");
                    assertArrayEquals(
                            new float[] {11f, 3f, 4f, 5f}, floats(x.add(Tensor.scalar(1f))));
                    assertEquals(uploads + 2, XlaMemory.UPLOADS.get());
                    return null;
                });
    }

    @Test
    void verifierRejectsInvalidPrograms() {
        String bad =
                """
                func.func @main(%a: tensor<2xf32>, %b: tensor<3xf32>) -> tensor<2xf32> {
                  %0 = stablehlo.add %a, %b : (tensor<2xf32>, tensor<3xf32>) -> tensor<2xf32>
                  return %0 : tensor<2xf32>
                }
                """;
        IllegalStateException e =
                assertThrows(
                        IllegalStateException.class,
                        () -> XlaComputeEngine.verify("bad", MlirParser.parse(bad, "bad")));
        assertTrue(e.getMessage().contains("stablehlo.add"), e.getMessage());
    }

    @Test
    void exportedProgramsAreVerifiedInTests() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        assumeTrue(Boolean.getBoolean(XlaConfig.VERIFY), "jota.xla.verify not set");
        long verified = XlaComputeEngine.VERIFIED.get();
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f}, Shape.of(3));
        Tensor y =
                Environment.with(
                        Environment.withDefaultDevice(XLA),
                        () -> Tracer.trace(x.to(XLA), t -> t.multiply(t).add(t).negate()));
        assertArrayEquals(new float[] {-2f, -6f, -12f}, floats(y));
        assertTrue(XlaComputeEngine.VERIFIED.get() > verified, "export should be verified");
    }

    @Test
    void reshapedAndPartialViewsStayOnDevice() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, Shape.of(2, 3));
        Environment.with(
                Environment.withDefaultDevice(XLA),
                () -> {
                    Tensor r = x.to(XLA).multiply(Tensor.scalar(2f));
                    r.materialize();
                    long uploads = XlaMemory.UPLOADS.get();
                    long downloads = XlaMemory.DOWNLOADS.get();
                    long views = XlaComputeEngine.DEVICE_VIEWS.get();
                    long reuses = XlaMemory.REUSES.get();

                    // eager / traced views of a lazy result are computations (run on the
                    // device): only a raw view of the memory reaches the engine as such
                    MemoryView<?> base = r.materialize();
                    Tensor flatIn =
                            Tensor.of(
                                    MemoryView.of(
                                            base.memory(),
                                            0,
                                            DataType.FP32,
                                            Layout.rowMajor(Shape.of(6))));
                    Tensor rowIn =
                            Tensor.of(
                                    MemoryView.of(
                                            base.memory(),
                                            3 * Float.BYTES,
                                            DataType.FP32,
                                            Layout.rowMajor(Shape.of(1, 3))));
                    Tensor lastIn =
                            Tensor.of(
                                    MemoryView.of(
                                            base.memory(),
                                            5 * Float.BYTES,
                                            DataType.FP32,
                                            Layout.rowMajor(Shape.scalar())));
                    Tensor flat = flatIn.add(Tensor.scalar(1f)); // whole memory, new dims
                    flat.materialize();
                    Tensor row = rowIn.add(Tensor.scalar(1f)); // contiguous part
                    row.materialize();
                    Tensor one = lastIn.add(Tensor.scalar(1f)); // one element
                    one.materialize();
                    System.out.printf(
                            "views: uploads %d, device views %d, reuses %d, downloads %d%n",
                            XlaMemory.UPLOADS.get() - uploads,
                            XlaComputeEngine.DEVICE_VIEWS.get() - views,
                            XlaMemory.REUSES.get() - reuses,
                            XlaMemory.DOWNLOADS.get() - downloads);

                    assertEquals(uploads, XlaMemory.UPLOADS.get(), "no upload");
                    assertEquals(downloads, XlaMemory.DOWNLOADS.get(), "no download");
                    assertEquals(views + 3, XlaComputeEngine.DEVICE_VIEWS.get());
                    assertArrayEquals(new float[] {3f, 5f, 7f, 9f, 11f, 13f}, floats(flat));
                    assertArrayEquals(new float[] {9f, 11f, 13f}, floats(row));
                    assertArrayEquals(new float[] {13f}, floats(one));
                    return null;
                });
    }

    @Test
    void stridedViewsStayOnDevice() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, Shape.of(2, 3));
        Environment.with(
                Environment.withDefaultDevice(XLA),
                () -> {
                    Tensor r = x.to(XLA).multiply(Tensor.scalar(2f)); // 2 4 6 / 8 10 12
                    MemoryView<?> base = r.materialize();
                    long uploads = XlaMemory.UPLOADS.get();
                    long downloads = XlaMemory.DOWNLOADS.get();
                    long views = XlaComputeEngine.DEVICE_VIEWS.get();

                    Tensor transposed = strided(base, 0, Shape.of(3, 2), Stride.flat(1, 3));
                    Tensor stepped = strided(base, Float.BYTES, Shape.of(2, 2), Stride.flat(3, -1));
                    Tensor broadcast =
                            strided(base, 2 * Float.BYTES, Shape.of(2, 3), Stride.flat(3, 0));
                    Tensor windows = strided(base, 0, Shape.of(4, 3), Stride.flat(1, 1));
                    Tensor t = transposed.add(Tensor.scalar(1f));
                    Tensor s = stepped.add(Tensor.scalar(1f));
                    Tensor b = broadcast.add(Tensor.scalar(1f));
                    Tensor w = windows.add(Tensor.scalar(1f));
                    List.of(t, s, b, w).forEach(Tensor::materialize);

                    assertEquals(uploads, XlaMemory.UPLOADS.get(), "no upload");
                    assertEquals(downloads, XlaMemory.DOWNLOADS.get(), "no download");
                    assertEquals(views + 4, XlaComputeEngine.DEVICE_VIEWS.get());
                    assertArrayEquals(new float[] {3f, 9f, 5f, 11f, 7f, 13f}, floats(t));
                    assertArrayEquals(new float[] {5f, 3f, 11f, 9f}, floats(s));
                    assertArrayEquals(new float[] {7f, 7f, 7f, 13f, 13f, 13f}, floats(b));
                    assertArrayEquals(
                            new float[] {3f, 5f, 7f, 5f, 7f, 9f, 7f, 9f, 11f, 9f, 11f, 13f},
                            floats(w));
                    return null;
                });
    }

    @Test
    void stridedHostViewsUploadWithByteStrides() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
        Tensor x = Tensor.of(new float[] {2f, 4f, 6f, 8f, 10f, 12f}, Shape.of(2, 3));
        Environment.with(
                Environment.withDefaultDevice(XLA),
                () -> {
                    // an xla memory written from the host: no device copy yet
                    MemoryView<?> base = x.to(XLA).materialize();
                    long strided = XlaComputeEngine.STRIDED_UPLOADS.get();
                    long views = XlaComputeEngine.DEVICE_VIEWS.get();
                    Tensor transposed = strided(base, 0, Shape.of(3, 2), Stride.flat(1, 3));
                    Tensor column = strided(base, Float.BYTES, Shape.of(2), Stride.flat(3));
                    Tensor windows = strided(base, 0, Shape.of(4, 3), Stride.flat(1, 1));
                    // negative and zero strides: the row-major host copy
                    Tensor stepped = strided(base, Float.BYTES, Shape.of(2, 2), Stride.flat(3, -1));
                    Tensor broadcast =
                            strided(base, 2 * Float.BYTES, Shape.of(2, 3), Stride.flat(3, 0));
                    Tensor t = transposed.add(Tensor.scalar(1f));
                    Tensor c = column.add(Tensor.scalar(1f));
                    Tensor w = windows.add(Tensor.scalar(1f));
                    Tensor s = stepped.add(Tensor.scalar(1f));
                    Tensor b = broadcast.add(Tensor.scalar(1f));
                    List.of(t, c, w, s, b).forEach(Tensor::materialize);

                    assertEquals(views, XlaComputeEngine.DEVICE_VIEWS.get(), "no device copy");
                    assertEquals(strided + 3, XlaComputeEngine.STRIDED_UPLOADS.get());
                    assertArrayEquals(new float[] {3f, 9f, 5f, 11f, 7f, 13f}, floats(t));
                    assertArrayEquals(new float[] {5f, 11f}, floats(c));
                    assertArrayEquals(
                            new float[] {3f, 5f, 7f, 5f, 7f, 9f, 7f, 9f, 11f, 9f, 11f, 13f},
                            floats(w));
                    assertArrayEquals(new float[] {5f, 3f, 11f, 9f}, floats(s));
                    assertArrayEquals(new float[] {7f, 7f, 7f, 13f, 13f, 13f}, floats(b));
                    return null;
                });
    }

    private static Tensor strided(MemoryView<?> base, long byteOffset, Shape shape, Stride stride) {
        return Tensor.of(
                MemoryView.of(base.memory(), byteOffset, DataType.FP32, Layout.of(shape, stride)));
    }

    /** Runs {@code fn} on panama and on xla with the same inputs, and compares. */
    private static void agree(List<Tensor> inputs, Function<List<Tensor>, Tensor> fn) {
        float[] expected = floats(onDevice(PANAMA, inputs, fn));
        Tensor onXla = onDevice(XLA, inputs, fn);
        assertEquals(XLA, onXla.device());
        float[] actual = floats(onXla);
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            if (Float.isNaN(expected[i])) {
                assertTrue(Float.isNaN(actual[i]), "element " + i);
                continue;
            }
            assertEquals(
                    expected[i],
                    actual[i],
                    1e-5f * Math.max(1f, Math.abs(expected[i])),
                    "element " + i);
        }
    }

    private static Tensor onDevice(
            Device device, List<Tensor> inputs, Function<List<Tensor>, Tensor> fn) {
        return Environment.with(
                Environment.withDefaultDevice(device),
                () -> {
                    List<Tensor> moved = inputs.stream().map(t -> t.to(device)).toList();
                    Tensor result = fn.apply(moved);
                    result.materialize();
                    return result;
                });
    }

    @SuppressWarnings("unchecked")
    private static float[] floats(Tensor t) {
        Tensor host = t.to(PANAMA);
        DenseElementsAttr d =
                TirConversion.toDense(
                        (MemoryView<MemorySegment>) host.materialize(),
                        TensorType.of(FloatType.F32, host.shape().flattenModes().toArray()));
        float[] out = new float[(int) d.numElements()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) d.getDouble(i);
        }
        return out;
    }
}

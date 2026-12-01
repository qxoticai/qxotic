package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.jota.runtime.xla.XlaPrograms;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBufferType;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Random;
import java.util.function.BiFunction;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin): one Q4_K matrix-vector product on XLA in
 * several forms — f32 weights, in-program dequant then {@code dot_general}, dequant fused into a
 * multiply + reduce, and the dequant alone — to see what the {@code RAW} mode costs per call.
 */
class QuantXlaBench {

    private static final int N = 9216, K = 2560, RUNS = 20;

    @Test
    void q4kGemv() {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        Quant.Format f = Quant.Format.Q4_K;
        byte[] raw =
                QuantTest.randomBlocks(
                        f, (long) N * K / f.elementsPerBlock(), new Random(1), 0.03f);
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            MemorySegment rawSeg =
                    arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
            MemorySegment f32 = arena.allocate(4L * N * K, 64);
            MemorySegment x = arena.allocate(4L * K, 64);
            PjrtBuffer wRaw =
                    client.bufferFromHost(
                            rawSeg, PjrtBufferType.S8, Quant.storage(f, N, K).dims(), device);
            PjrtBuffer wF32 =
                    client.bufferFromHost(f32, PjrtBufferType.F32, new long[] {N, K}, device);
            PjrtBuffer xb = client.bufferFromHost(x, PjrtBufferType.F32, new long[] {1, K}, device);

            TensorType rawT = Quant.storage(f, N, K);
            TensorType f32T = TensorType.of(FloatType.F32, N, K);
            time(api, client, device, "f32 dot", f32T, wF32, xb, (b, w) -> w, true);
            MemorySegment bf16 = arena.allocate(2L * N * K, 64);
            PjrtBuffer wBf16 =
                    client.bufferFromHost(bf16, PjrtBufferType.BF16, new long[] {N, K}, device);
            time(
                    api,
                    client,
                    device,
                    "bf16 -> f32 dot",
                    TensorType.of(FloatType.BF16, N, K),
                    wBf16,
                    xb,
                    (b, w) -> w,
                    true);
            time(api, client, device, "dequant + dot", rawT, wRaw, xb, deq(f), true);
            time(
                    api,
                    client,
                    device,
                    "dequant | barrier | dot",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> b.optimizationBarrier(Quant.dequant(b, f, w)).get(0),
                    true);
            time(
                    api,
                    client,
                    device,
                    "bf16 | barrier | dot",
                    TensorType.of(FloatType.BF16, N, K),
                    wBf16,
                    xb,
                    (b, w) -> b.optimizationBarrier(b.convert(w, FloatType.F32)).get(0),
                    true);
            time(
                    api,
                    client,
                    device,
                    "dot over decoded blocks",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequantBlocks(b, f, w),
                    false);
            time(
                    api,
                    client,
                    device,
                    "dequant alone (sum of W)",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequant(b, f, w),
                    null);
            time(
                    api,
                    client,
                    device,
                    "decoded blocks alone",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequantBlocks(b, f, w),
                    null);
        }
    }

    private static BiFunction<HloBuilder, Value, Value> deq(Quant.Format f) {
        return (b, w) -> Quant.dequant(b, f, w);
    }

    /**
     * {@code dot}: true dot_general, false over decoded blocks, null: reduce of the weight alone.
     */
    private static void time(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            String label,
            TensorType wType,
            PjrtBuffer w,
            PjrtBuffer x,
            BiFunction<HloBuilder, Value, Value> weight,
            Boolean dot) {
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value wv = fn.arg("w", wType);
        Value xv = fn.arg("x", TensorType.of(FloatType.F32, 1, K));
        HloBuilder b = fn.body();
        Value dense = weight.apply(b, wv);
        Value y =
                dot == null
                        ? b.reduceSum(
                                dense,
                                java.util.stream.LongStream.range(1, HloBuilder.type(dense).rank())
                                        .toArray())
                        : dot ? Linear.apply(b, xv, dense) : Linear.applyBlocks(b, xv, dense);
        fn.returns(y);
        byte[] code =
                XlaPrograms.encode(m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
        try (PjrtLoadedExecutable exe =
                client.compile(
                        code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice(device.id()))) {
            List<PjrtBuffer> args = List.of(w, x);
            exe.execute(args).forEach(PjrtBuffer::close);
            long t0 = System.nanoTime();
            for (int i = 0; i < RUNS; i++) {
                try (Arena a = Arena.ofConfined()) {
                    for (PjrtBuffer out : exe.execute(args)) {
                        out.toHost(a);
                        out.close();
                    }
                }
            }
            System.out.printf(
                    "xla q4_k %dx%d %-26s %8.2f ms%n",
                    N, K, label, (System.nanoTime() - t0) / 1e6 / RUNS);
        }
    }
}

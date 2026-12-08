package com.qxotic.jinfer.stablehlo.runtime;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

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
import java.util.List;
import org.junit.jupiter.api.Test;

/** What {@link XlaHloRunner} relies on from PJRT (needs a plugin, {@code jota.xla.plugin}). */
class XlaHloRunnerTest {

    /**
     * An argument marked {@code tf.aliasing_output} is donated: PJRT writes the aliased result into
     * its buffer and deletes the input, so state updates (KV caches) happen in place, with no new
     * allocation per call and no copy.
     */
    @Test
    void aliasedArgumentsAreDonated() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        HloModule m = new HloModule("donation");
        HloFunction f = m.function("main");
        Value a = f.arg("a", TensorType.of(FloatType.F32, 4), List.of(HloFunction.aliasOutput(0)));
        f.returns(f.body().addScalar(a, 1));
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            byte[] code =
                    XlaPrograms.encode(
                            m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
            try (PjrtLoadedExecutable exe =
                            client.compile(
                                    code,
                                    XlaPrograms.PJRT_FORMAT,
                                    CompileOptions.singleDevice(device.id()));
                    PjrtBuffer in =
                            client.bufferFromHost(
                                    HostData.fromFloats(
                                            arena, FloatType.F32, new float[] {1, 2, 3, 4}),
                                    PjrtBufferType.F32,
                                    new long[] {4},
                                    device)) {
                List<PjrtBuffer> out = exe.execute(List.of(in));
                try (PjrtBuffer result = out.get(0)) {
                    assertArrayEquals(
                            new float[] {2, 3, 4, 5},
                            HostData.toFloats(FloatType.F32, result.toHost(arena)));
                }
                assertThrows(RuntimeException.class, () -> in.toHost(arena), "input donated");
            }
        }
    }
}

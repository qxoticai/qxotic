package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.iree.compiler.IreeCompiler;
import com.qxotic.jota.runtime.iree.runtime.HostTensor;
import com.qxotic.jota.runtime.iree.runtime.IreeDevice;
import com.qxotic.jota.runtime.iree.runtime.IreeElementType;
import com.qxotic.jota.runtime.iree.runtime.IreeModule;
import com.qxotic.jota.runtime.iree.runtime.IreeRuntimeException;
import com.qxotic.jota.runtime.iree.runtime.IreeRuntimeLibrary;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs an exported model with IREE ({@code jota-backend-iree}'s public compiler and runtime
 * classes): the whole program, every entry function, is compiled once into one {@code .vmfb}
 * (target and flags from {@link IreeConfig}: {@code llvm-cpu} for the host CPU by default), loaded
 * on the configured HAL driver and called as {@code <module>.<entry>}.
 *
 * <p>{@link #vmfb()} is the ahead-of-time artifact: with the {@link
 * com.qxotic.jinfer.stablehlo.program.ProgramManifest} and the weights it runs without jinfer.
 *
 * <p>Limit of the runtime API used ({@code IreeModule.call} on host tensors): weights and state
 * cross host ↔ device on every call. Correct, slow for large models.
 */
public final class IreeHloRunner extends HloRunner {

    private final byte[] vmfb;
    private final IreeDevice device;
    private final IreeModule module;
    private final String prefix;
    private final Arena weightArena = Arena.ofShared();
    private final HostTensor[] weights;
    private List<HostTensor> state = new ArrayList<>();

    /** Compiles {@code model} with the flags of {@code config} and loads it on its driver. */
    public IreeHloRunner(ExportedModel model, IreeConfig config) {
        super(model);
        this.vmfb =
                IreeCompiler.fromConfig(config)
                        .compile(
                                MlirPrinter.print(model.program()).getBytes(StandardCharsets.UTF_8))
                        .vmfb();
        IreeRuntimeLibrary lib =
                IreeRuntimeLibrary.open(
                        config.runtimeLibrary()
                                .orElseThrow(
                                        () ->
                                                new IreeRuntimeException(
                                                        "no IREE runtime library: "
                                                                + IreeConfig
                                                                        .runtimeInstallHint())));
        this.device = IreeDevice.create(lib, config.driver());
        this.module = device.load(vmfb);
        this.prefix = model.program().name().orElse("module") + ".";
        this.weights = new HostTensor[manifest.weights().size()];
        resetState();
    }

    /** The compiled module. */
    public byte[] vmfb() {
        return vmfb.clone();
    }

    static int elementType(ElementType t) {
        if (t.equals(FloatType.F32)) {
            return IreeElementType.FLOAT_32;
        }
        if (t.equals(FloatType.F16)) {
            return IreeElementType.FLOAT_16;
        }
        if (t.equals(FloatType.BF16)) {
            return IreeElementType.BFLOAT_16;
        }
        if (t.equals(IntegerType.I32)) {
            return IreeElementType.SINT_32;
        }
        if (t.equals(IntegerType.I8)) {
            return IreeElementType.SINT_8;
        }
        throw new UnsupportedOperationException("element type " + t.mlir());
    }

    @Override
    protected void bindWeight(int index, Slot slot, MemorySegment data) {
        MemorySegment copy = weightArena.allocate(Math.max(1, data.byteSize()), 64);
        copy = copy.asSlice(0, data.byteSize()).copyFrom(data);
        weights[index] =
                new HostTensor(elementType(slot.type().elementType()), slot.type().dims(), copy);
    }

    @Override
    protected void resetState() {
        List<HostTensor> zeros = new ArrayList<>();
        for (Slot s : manifest.state()) {
            long bytes = HostData.byteSize(s.type());
            MemorySegment data = Arena.ofAuto().allocate(Math.max(1, bytes), 64).asSlice(0, bytes);
            zeros.add(new HostTensor(elementType(s.type().elementType()), s.type().dims(), data));
        }
        state = zeros;
    }

    @Override
    protected float[] invoke(EntryPoint entry, int[] tokens, int pos, int count) {
        List<HostTensor> args = new ArrayList<>();
        for (int i = 0; i < weights.length; i++) {
            if (weights[i] == null) {
                throw new IllegalStateException(
                        "weight " + manifest.weights().get(i).name() + " is not bound");
            }
            args.add(weights[i]);
        }
        args.addAll(state);
        try (Arena arena = Arena.ofConfined()) {
            args.add(
                    new HostTensor(
                            IreeElementType.SINT_32,
                            new long[] {tokens.length},
                            HostData.fromInts(arena, tokens)));
            args.add(
                    new HostTensor(
                            IreeElementType.SINT_32,
                            new long[0],
                            HostData.fromInts(arena, new int[] {pos})));
            if (entry.padded()) {
                args.add(
                        new HostTensor(
                                IreeElementType.SINT_32,
                                new long[0],
                                HostData.fromInts(arena, new int[] {count})));
            }
            List<HostTensor> out = module.call(prefix + entry.function(), args);
            state = new ArrayList<>(out.subList(1, out.size()));
            return HostData.toFloats(FloatType.F32, out.get(0).data());
        }
    }

    @Override
    protected MemorySegment stateBytes(int index, Arena arena) {
        MemorySegment data = state.get(index).data();
        return arena.allocate(Math.max(1, data.byteSize()), 64)
                .asSlice(0, data.byteSize())
                .copyFrom(data);
    }

    @Override
    protected void setState(int index, Slot slot, MemorySegment data) {
        MemorySegment copy =
                Arena.ofAuto()
                        .allocate(Math.max(1, data.byteSize()), 64)
                        .asSlice(0, data.byteSize())
                        .copyFrom(data);
        state.set(
                index,
                new HostTensor(elementType(slot.type().elementType()), slot.type().dims(), copy));
    }

    @Override
    public List<float[]> state() {
        List<float[]> out = new ArrayList<>();
        for (int i = 0; i < state.size(); i++) {
            out.add(
                    HostData.toFloats(
                            manifest.state().get(i).type().elementType(), state.get(i).data()));
        }
        return out;
    }

    @Override
    public void close() {
        module.close();
        device.close();
        weightArena.close();
    }
}

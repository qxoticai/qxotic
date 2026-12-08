package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;

/** Feed-forward blocks. Mirrors {@code Activations.siluMultiplyRows} + {@code MatMul.gemm}. */
public final class Ffn {

    private Ffn() {}

    /** SwiGLU: {@code down(silu(gate(x)) · up(x))}. */
    public static Value swiglu(HloBuilder b, Value x, Value gate, Value up, Value down) {
        Value g = Linear.apply(b, x, gate);
        Value u = Linear.apply(b, x, up);
        return Linear.apply(b, b.mul(b.silu(g), u), down);
    }
}

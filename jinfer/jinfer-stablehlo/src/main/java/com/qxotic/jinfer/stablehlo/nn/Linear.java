package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;

/** Dense projections. Mirrors {@code com.qxotic.jinfer.kernels.MatMul.gemm / gemv}. */
public final class Linear {

    private Linear() {}

    /**
     * {@code y = x · Wᵀ}: {@code x} is {@code [..., in]}, {@code w} is {@code [out, in]} (the GGUF
     * / jinfer weight layout) → {@code [..., out]}. A weight stored in another float type (bf16,
     * f16) is converted to the activation type first.
     */
    public static Value apply(HloBuilder b, Value x, Value w) {
        Value wx = b.convert(w, HloBuilder.type(x).elementType());
        int last = HloBuilder.type(x).rank() - 1;
        return b.dotGeneral(x, wx, new long[0], new long[0], new long[] {last}, new long[] {1});
    }

    /**
     * {@code x · Wᵀ} for a weight decoded in block form ({@code Quant.dequantBlocks}: {@code [out,
     * nb, blockShape...]}): {@code x} ({@code [..., in]}) is reshaped to {@code [..., nb,
     * blockShape...]} and contracted over all those axes, so no reshape of the (large) weight
     * stands between its element-wise decode and the {@code dot_general}.
     */
    public static Value applyBlocks(HloBuilder b, Value x, Value wBlocks) {
        long[] xd = HloBuilder.dims(x);
        long[] wd = HloBuilder.dims(wBlocks);
        int tail = wd.length - 1;
        long[] xs = java.util.Arrays.copyOf(xd, xd.length - 1 + tail);
        System.arraycopy(wd, 1, xs, xd.length - 1, tail);
        long[] lc = new long[tail], rc = new long[tail];
        for (int i = 0; i < tail; i++) {
            lc[i] = xd.length - 1 + i;
            rc[i] = 1 + i;
        }
        return b.dotGeneral(b.reshape(x, xs), wBlocks, new long[0], new long[0], lc, rc);
    }

    /** {@code x · Wᵀ + bias}, {@code bias} is {@code [out]}. */
    public static Value apply(HloBuilder b, Value x, Value w, Value bias) {
        Value y = apply(b, x, w);
        return b.add(
                y,
                b.broadcastTo(
                        b.convert(bias, HloBuilder.type(y).elementType()), HloBuilder.dims(y)));
    }
}

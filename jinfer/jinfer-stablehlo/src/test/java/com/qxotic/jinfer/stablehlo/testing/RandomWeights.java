package com.qxotic.jinfer.stablehlo.testing;

import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/** Random f32 weights for any exported model, scaled from GGUF names so activations stay O(1). */
public final class RandomWeights {

    private RandomWeights() {}

    /**
     * One array per slot (its logical element count): norms {@code 1 + 0.2g}, matrices {@code
     * g/sqrt(in)}, Gated DeltaNet {@code ssm_a} negative, other vectors {@code g}.
     */
    public static Map<String, float[]> of(List<Slot> slots, Random r) {
        Map<String, float[]> w = new LinkedHashMap<>();
        for (Slot s : slots) {
            long[] d = s.type().dims();
            int n = Math.toIntExact(s.type().numElements());
            String name = s.name();
            float[] a = new float[n];
            for (int i = 0; i < n; i++) {
                double g = r.nextGaussian();
                double v;
                if (name.endsWith("norm.weight")) {
                    v = 1 + 0.2 * g;
                } else if (name.endsWith("ssm_a")) {
                    v = -Math.exp(0.5 * g);
                } else if (name.endsWith("ssm_dt.bias") || name.endsWith("ssm_conv1d.weight")) {
                    v = 0.5 * g;
                } else if (d.length >= 2) {
                    v = g / Math.sqrt(d[d.length - 1]);
                } else if (name.endsWith("gate_inp_shexp.weight")) {
                    v = g / Math.sqrt(d[0]);
                } else {
                    v = g;
                }
                a[i] = (float) v;
            }
            w.put(name, a);
        }
        return w;
    }
}

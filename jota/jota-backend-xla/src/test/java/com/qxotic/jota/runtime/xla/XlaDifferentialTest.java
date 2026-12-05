package com.qxotic.jota.runtime.xla;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.DeviceType;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.tir.TirConversion;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.tensor.Tensor;
import com.qxotic.jota.tensor.Tracer;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Differential tests: the same traced graph on panama and on xla, over seeded random inputs drawn
 * from a domain suited to each operation, compared element by element with a per-operation
 * tolerance {@code |xla - panama| <= atol + rtol * |panama|}.
 *
 * <p>Tolerances follow where the two backends legitimately differ: XLA CPU evaluates transcendental
 * functions with its own vectorized approximations ({@code xla/codegen/intrinsic}) where panama
 * uses {@link Math}, and reassociates reductions and dot products (tree / vectorized accumulation)
 * where panama accumulates in order. Exact operations (arithmetic, min / max, abs, negate) must
 * match exactly in f32 / f64. f16 / bf16 cases round the f32 differences once more. The measured
 * maximum errors are printed after the run.
 */
class XlaDifferentialTest {

    private static final Device PANAMA = DeviceType.PANAMA.deviceIndex(0);
    private static final Device XLA = XlaRuntimeProvider.XLA.deviceIndex(0);
    private static final int N = 4096;

    /** op / dtype -> "max abs err, max rel err" */
    private static final Map<String, String> MEASURED = new TreeMap<>();

    @BeforeAll
    static void requirePlugin() {
        assumeTrue(XlaBackend.isConfigured(), "no PJRT plugin configured");
    }

    @AfterAll
    static void report() {
        if (!MEASURED.isEmpty()) {
            StringBuilder b = new StringBuilder("panama vs xla, max |diff| and max relative diff:");
            MEASURED.forEach((k, v) -> b.append("\n  ").append(k).append(": ").append(v));
            System.out.println(b);
        }
    }

    /** One differential case. */
    record Case(
            String name,
            int arity,
            double lo,
            double hi,
            Function<List<Tensor>, Tensor> fn,
            double atol,
            double rtol) {}

    private static Case unary(
            String name,
            double lo,
            double hi,
            Function<Tensor, Tensor> f,
            double atol,
            double rtol) {
        return new Case(name, 1, lo, hi, t -> f.apply(t.get(0)), atol, rtol);
    }

    private static Case binary(
            String name,
            double lo,
            double hi,
            java.util.function.BinaryOperator<Tensor> f,
            double atol,
            double rtol) {
        return new Case(name, 2, lo, hi, t -> f.apply(t.get(0), t.get(1)), atol, rtol);
    }

    /** The accumulator jota accepts for {@code t}: f64 for f64, f32 otherwise. */
    private static DataType acc(Tensor t) {
        return t.dataType() == DataType.FP64 ? DataType.FP64 : DataType.FP32;
    }

    /** f32 cases; inputs are N values (shape 64 x 64). */
    static List<Case> f32Cases() {
        return List.of(
                // exact
                unary("negate", -100, 100, Tensor::negate, 0, 0),
                unary("abs", -100, 100, Tensor::abs, 0, 0),
                unary("square", -100, 100, Tensor::square, 0, 0),
                unary("relu", -100, 100, Tensor::relu, 0, 0),
                binary("add", -100, 100, Tensor::add, 0, 0),
                binary("subtract", -100, 100, Tensor::subtract, 0, 0),
                binary("multiply", -100, 100, Tensor::multiply, 0, 0),
                binary("divide", 0.5, 100, Tensor::divide, 0, 0),
                binary("min", -100, 100, Tensor::min, 0, 0),
                binary("max", -100, 100, Tensor::max, 0, 0),
                unary("sqrt", 0, 1e4, Tensor::sqrt, 0, 0),
                // approximated by XLA
                unary("reciprocal", 0.01, 100, Tensor::reciprocal, 0, 1e-6),
                unary("rsqrt", 0.01, 1e4, Tensor::rsqrt, 0, 1e-6),
                unary("exp", -80, 80, Tensor::exp, 0, 1e-6),
                unary("log", 1e-6, 1e6, Tensor::log, 1e-6, 1e-6),
                unary("sin", -100, 100, Tensor::sin, 1e-6, 0),
                unary("cos", -100, 100, Tensor::cos, 1e-6, 0),
                unary("tanh", -10, 10, Tensor::tanh, 1e-6, 1e-6),
                unary("sigmoid", -30, 30, Tensor::sigmoid, 1e-6, 1e-6),
                unary("silu", -30, 30, Tensor::silu, 1e-6, 1e-6),
                unary("gelu", -10, 10, Tensor::gelu, 1e-6, 1e-6),
                // reductions / contractions: reassociated by XLA
                new Case("sum(axis 1)", 1, -1, 1, t -> t.get(0).sum(acc(t.get(0)), 1), 1e-5, 1e-5),
                new Case("sum(all)", 1, -1, 1, t -> t.get(0).sum(acc(t.get(0))), 1e-4, 1e-5),
                new Case("mean(axis 0)", 1, -1, 1, t -> t.get(0).mean(0), 1e-6, 1e-5),
                new Case("max(axis 1)", 1, -100, 100, t -> t.get(0).max(1), 0, 0),
                new Case("argmax(axis 1)", 1, -100, 100, t -> t.get(0).argmax(1), 0, 0),
                new Case(
                        "product(axis 1, near 1)",
                        1,
                        0.99,
                        1.01,
                        t -> t.get(0).product(acc(t.get(0)), 1),
                        0,
                        1e-5),
                new Case("matmul 64x64", 2, -1, 1, t -> t.get(0).matmul(t.get(1)), 1e-5, 1e-5),
                new Case(
                        "softmax(axis 1)",
                        1,
                        -20,
                        20,
                        t -> {
                            Tensor x = t.get(0);
                            Tensor e = x.subtract(x.max(true, 1).expand(x.shape())).exp();
                            Tensor s = e.sum(acc(e), true, 1).cast(e.dataType());
                            return e.divide(s.expand(e.shape()));
                        },
                        1e-7,
                        1e-5),
                new Case(
                        "layer norm(axis 1)",
                        1,
                        -10,
                        10,
                        t -> {
                            Tensor x = t.get(0);
                            Tensor c = x.subtract(x.mean(true, 1).expand(x.shape()));
                            Tensor var = c.square().mean(true, 1).add(1e-5f);
                            return c.multiply(var.rsqrt().expand(c.shape()));
                        },
                        1e-5,
                        1e-5));
    }

    @TestFactory
    Stream<DynamicTest> f32() {
        return cases(f32Cases(), DataType.FP32, 1, 1);
    }

    @TestFactory
    Stream<DynamicTest> f64() {
        // f64 arithmetic is exact on both sides; XLA's f64 transcendentals are close to libm
        return cases(f32Cases(), DataType.FP64, 1e-3, 1e-3);
    }

    @TestFactory
    Stream<DynamicTest> f16() {
        // one f16 rounding (2^-11) on top of the f32 difference
        return cases(lowPrecision(f32Cases()), DataType.FP16, 1, 1);
    }

    @TestFactory
    Stream<DynamicTest> bf16() {
        // one bf16 rounding (2^-8) on top of the f32 difference
        return cases(lowPrecision(f32Cases()), DataType.BF16, 1, 1);
    }

    /** The cases that fit the f16 range, with an extra ulp of the result type allowed. */
    private static List<Case> lowPrecision(List<Case> cases) {
        List<Case> out = new ArrayList<>();
        for (Case c : cases) {
            if (c.name().startsWith("exp")
                    || c.name().startsWith("square")
                    || c.name().startsWith("multiply")
                    || c.name().startsWith("matmul")
                    || c.name().startsWith("sum(all)")
                    || c.name().startsWith("product")
                    || c.name().startsWith("log")
                    || c.name().startsWith("rsqrt")
                    || c.name().startsWith("sqrt")
                    || c.name().startsWith("layer")) {
                continue; // overflows f16 or needs an f32 accumulator to be meaningful
            }
            out.add(c);
        }
        return out;
    }

    private Stream<DynamicTest> cases(List<Case> cases, DataType dt, double atolScale, double r) {
        return cases.stream()
                .map(
                        c ->
                                DynamicTest.dynamicTest(
                                        c.name() + " " + dt, () -> run(c, dt, atolScale, r)));
    }

    private static void run(Case c, DataType dt, double atolScale, double rtolScale) {
        Random random = new Random(c.name().hashCode() * 31L + dt.hashCode());
        List<Tensor> inputs = new ArrayList<>();
        for (int i = 0; i < c.arity(); i++) {
            double[] values = new double[N];
            for (int k = 0; k < N; k++) {
                values[k] = c.lo() + (c.hi() - c.lo()) * random.nextDouble();
            }
            // rounded once to dt on the host: both devices read the same bits
            inputs.add(
                    Environment.with(
                            Environment.withDefaultDevice(PANAMA),
                            () -> {
                                Tensor t = Tensor.of(values, Shape.of(64, 64)).cast(dt);
                                t.materialize();
                                return t;
                            }));
        }
        double[] expected = doubles(onDevice(PANAMA, inputs, c.fn()));
        double[] actual = doubles(onDevice(XLA, inputs, c.fn()));
        assertEquals(expected.length, actual.length);

        double ulp = unitRoundoff(dt);
        double atol = c.atol() * atolScale + (ulp > 0x1p-24 ? ulp : 0);
        double rtol = c.rtol() * rtolScale + (ulp > 0x1p-24 ? 2 * ulp : 0);
        double maxAbs = 0;
        double maxRel = 0;
        String first = null;
        for (int i = 0; i < expected.length; i++) {
            double y = expected[i];
            double x = actual[i];
            if (Double.isNaN(x) && Double.isNaN(y) || x == y) {
                continue;
            }
            double diff = Math.abs(x - y);
            maxAbs = Math.max(maxAbs, diff);
            if (y != 0) {
                maxRel = Math.max(maxRel, diff / Math.abs(y));
            }
            if (!(diff <= atol + rtol * Math.abs(y)) && first == null) {
                first = "element " + i + ": xla " + x + ", panama " + y + " (|diff| " + diff + ")";
            }
        }
        synchronized (MEASURED) {
            MEASURED.put(
                    String.format("%-26s %s", c.name(), dt),
                    String.format("%.3g, %.3g", maxAbs, maxRel));
        }
        if (first != null) {
            throw new AssertionError(
                    c.name()
                            + " "
                            + dt
                            + " exceeds atol "
                            + atol
                            + " + rtol "
                            + rtol
                            + ": "
                            + first);
        }
    }

    /** Half the distance between 1 and the next value of {@code dt}. */
    private static double unitRoundoff(DataType dt) {
        if (dt == DataType.FP16) {
            return 0x1p-11;
        }
        if (dt == DataType.BF16) {
            return 0x1p-8;
        }
        return 0;
    }

    private static Tensor onDevice(
            Device device, List<Tensor> inputs, Function<List<Tensor>, Tensor> fn) {
        return Environment.with(
                Environment.withDefaultDevice(device),
                () -> {
                    List<Tensor> moved = inputs.stream().map(t -> t.to(device)).toList();
                    Tensor result = Tracer.trace(moved, fn);
                    result.materialize();
                    return result;
                });
    }

    @SuppressWarnings("unchecked")
    private static double[] doubles(Tensor t) {
        Tensor host =
                Environment.with(
                        Environment.withDefaultDevice(PANAMA),
                        () -> {
                            Tensor h = t.to(PANAMA);
                            Tensor d = h.dataType() == DataType.FP64 ? h : h.cast(DataType.FP64);
                            d.materialize();
                            return d;
                        });
        DenseElementsAttr d =
                TirConversion.toDense(
                        (MemoryView<MemorySegment>) host.materialize(),
                        TensorType.of(FloatType.F64, host.shape().flattenModes().toArray()));
        double[] out = new double[(int) d.numElements()];
        for (int i = 0; i < out.length; i++) {
            out[i] = d.getDouble(i);
        }
        return out;
    }
}

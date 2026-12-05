package com.qxotic.jota.stablehlo.tir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.ir.tir.BinaryOp;
import com.qxotic.jota.ir.tir.BinaryOperator;
import com.qxotic.jota.ir.tir.ReductionOp;
import com.qxotic.jota.ir.tir.ReductionOperator;
import com.qxotic.jota.ir.tir.TIRGraph;
import com.qxotic.jota.ir.tir.TIRNode;
import com.qxotic.jota.ir.tir.TensorInput;
import com.qxotic.jota.ir.tir.UnaryOp;
import com.qxotic.jota.ir.tir.UnaryOperator;
import java.time.Duration;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

class TirGraphKeyTest {

    private static TensorInput input(int id, long... dims) {
        return new TensorInput(id, DataType.FP32, Layout.rowMajor(Shape.flat(dims)));
    }

    private static TirGraphKey key(Function<TensorInput, TIRNode> body, long... dims) {
        TensorInput in = input(0, dims);
        return TirGraphKey.of(new TIRGraph(List.of(in), body.apply(in)));
    }

    @Test
    void separatelyBuiltEqualGraphsHaveEqualKeys() {
        Function<TensorInput, TIRNode> f =
                x ->
                        new UnaryOp(
                                UnaryOperator.EXP,
                                new BinaryOp(
                                        BinaryOperator.ADD, x, new UnaryOp(UnaryOperator.SQRT, x)));
        TirGraphKey a = key(f, 2, 3);
        TirGraphKey b = key(f, 2, 3);
        assertEquals(a, b);
        assertEquals(a.hashCode(), b.hashCode());
    }

    @Test
    void anyDifferenceChangesTheKey() {
        TirGraphKey base = key(x -> new UnaryOp(UnaryOperator.EXP, x), 2, 3);
        assertNotEquals(base, key(x -> new UnaryOp(UnaryOperator.LOG, x), 2, 3));
        assertNotEquals(base, key(x -> new UnaryOp(UnaryOperator.EXP, x), 3, 2));
        TensorInput i64 = new TensorInput(0, DataType.I64, Layout.rowMajor(Shape.of(2, 3)));
        assertNotEquals(
                base,
                TirGraphKey.of(new TIRGraph(List.of(i64), new UnaryOp(UnaryOperator.EXP, i64))));
    }

    @Test
    void arraysAreComparedByContent() {
        Function<int[], TirGraphKey> sum =
                axes ->
                        key(
                                x ->
                                        new ReductionOp(
                                                ReductionOperator.SUM,
                                                x,
                                                axes,
                                                false,
                                                DataType.FP32),
                                2,
                                3);
        assertEquals(sum.apply(new int[] {1}), sum.apply(new int[] {1}));
        assertNotEquals(sum.apply(new int[] {0}), sum.apply(new int[] {1}));
    }

    @Test
    void sharingIsPartOfTheKey() {
        // x + x with one shared input node vs. two distinct inputs: different programs
        TensorInput x = input(0, 4);
        TensorInput y = input(1, 4);
        TirGraphKey shared =
                TirGraphKey.of(new TIRGraph(List.of(x), new BinaryOp(BinaryOperator.ADD, x, x)));
        TirGraphKey distinct =
                TirGraphKey.of(new TIRGraph(List.of(x, y), new BinaryOp(BinaryOperator.ADD, x, y)));
        assertNotEquals(shared, distinct);
    }

    @Test
    void linearOnDeeplySharedGraphs() {
        // 60 levels of t = t + t: the record hashCode would visit 2^60 nodes
        Function<TensorInput, TIRNode> deep =
                x -> {
                    TIRNode t = x;
                    for (int i = 0; i < 60; i++) {
                        t = new BinaryOp(BinaryOperator.ADD, t, t);
                    }
                    return t;
                };
        assertTimeoutPreemptively(
                Duration.ofSeconds(5), () -> assertEquals(key(deep, 8), key(deep, 8)));
    }

    @Test
    void deepChainsDoNotOverflowTheStack() {
        Function<TensorInput, TIRNode> chain =
                x -> {
                    TIRNode t = x;
                    for (int i = 0; i < 100_000; i++) {
                        t = new UnaryOp(UnaryOperator.NEGATE, t);
                    }
                    return t;
                };
        TirGraphKey a = key(chain, 4);
        assertEquals(a.hashCode(), key(chain, 4).hashCode());
    }
}

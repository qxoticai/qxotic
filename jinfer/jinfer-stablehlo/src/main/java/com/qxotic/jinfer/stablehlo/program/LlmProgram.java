package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * The calling contract every exported language model follows, so that one runner ({@code
 * HloRunner}) drives any of them:
 *
 * <pre>
 * {@code @decode}     (weights…, state…, tokens: tensor<1xi32>, pos: tensor<i32>)               → (logits [1, V], state'…)
 * {@code @prefill_N}  (weights…, state…, tokens: tensor<Nxi32>, pos: tensor<i32>, count: tensor<i32>) → (logits of row count−1, state'…)
 * </pre>
 *
 * Every state argument is aliased to its result ({@code tf.aliasing_output}, donated by PJRT). A
 * model exporter supplies its weight and state slots and a {@link Body} that computes the logits
 * from an {@link Entry}, replacing in {@link Entry#state} each state value it updates.
 */
public final class LlmProgram {

    private LlmProgram() {}

    /**
     * What a body gets for one entry function: the builder, the weights, the state values by slot
     * name (to be replaced by their updated values), the token ids {@code [rows]}, the start
     * position (rank-0 i32) and, for a padded prefill, the number of real rows (rank-0 i32, else
     * {@code null}).
     */
    public record Entry(
            HloBuilder b,
            WeightValues weights,
            Map<String, Value> state,
            Value tokens,
            Value pos,
            Value count,
            int rows) {

        /** {@code pos + i} for each row, {@code [rows]} i32. */
        public Value positions() {
            return b.add(
                    b.iota(IntegerType.I32, 0, rows), b.broadcastInDim(pos, new long[0], rows));
        }

        /**
         * The last real row of {@code x} ({@code [rows, d]}): row {@code count − 1}, {@code [1,
         * d]}.
         */
        public Value lastRow(Value x) {
            long d = HloBuilder.dims(x)[1];
            return count == null
                    ? b.sliceAxis(x, 0, rows - 1, rows)
                    : b.dynamicSlice(
                            x, List.of(b.addScalar(count, -1), b.scalar(IntegerType.I32, 0)), 1, d);
        }
    }

    /** One entry function's computation: returns the logits {@code [1, V]} (f32). */
    @FunctionalInterface
    public interface Body {
        Value logits(Entry entry);
    }

    /** The weight slot {@code name} of logical {@code dims} in its storage format. */
    public static Slot weightSlot(
            Function<String, Quant.Format> format, String name, long... dims) {
        return new Slot(name, Quant.storage(format.apply(name), dims));
    }

    /**
     * The program (module {@code architecture}) with {@code @decode} for a row count of 1 and a
     * padded {@code @prefill_N} for each other count, and its manifest.
     */
    public static ExportedModel export(
            String architecture,
            int contextCapacity,
            int[] rowCounts,
            List<Slot> weights,
            List<Slot> state,
            Function<String, Quant.Format> format,
            Body body) {
        HloModule module = new HloModule(architecture);
        List<EntryPoint> entries = new ArrayList<>();
        for (int rows : rowCounts) {
            boolean padded = rows > 1;
            String name = padded ? "prefill_" + rows : "decode";
            entries.add(new EntryPoint(name, rows, padded));
            function(module.function(name), weights, state, format, rows, body);
        }
        return new ExportedModel(
                module.build(),
                new ProgramManifest(architecture, contextCapacity, weights, state, entries));
    }

    private static void function(
            HloFunction f,
            List<Slot> weightSlots,
            List<Slot> stateSlots,
            Function<String, Quant.Format> format,
            int rows,
            Body body) {
        Map<String, Value> args = new HashMap<>();
        for (Slot s : weightSlots) {
            args.put(s.name(), f.arg(s.name(), s.type()));
        }
        Map<String, Value> state = new LinkedHashMap<>();
        for (int i = 0; i < stateSlots.size(); i++) {
            Slot s = stateSlots.get(i);
            state.put(s.name(), f.arg(s.name(), s.type(), List.of(HloFunction.aliasOutput(1 + i))));
        }
        Value tokens = f.arg("tokens", TensorType.of(IntegerType.I32, rows));
        Value pos = f.arg("pos", TensorType.of(IntegerType.I32));
        Value count = rows > 1 ? f.arg("count", TensorType.of(IntegerType.I32)) : null;
        HloBuilder b = f.body();
        Entry entry =
                new Entry(b, new WeightValues(b, args, format), state, tokens, pos, count, rows);
        Value logits = body.logits(entry);
        List<Value> results = new ArrayList<>();
        results.add(logits);
        for (Slot s : stateSlots) {
            results.add(state.get(s.name()));
        }
        f.returns(results);
    }
}

package com.qxotic.jota.stablehlo.tir;

import com.qxotic.jota.ir.tir.TIRGraph;
import com.qxotic.jota.ir.tir.TIRNode;
import java.lang.reflect.Array;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.RecordComponent;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * An exact structural key of a {@link TIRGraph}, computed in time linear in the number of distinct
 * nodes: two graphs with equal keys export to the same StableHLO program.
 *
 * <p>The record {@code equals} / {@code hashCode} of TIR nodes recurse into children and are
 * exponential on DAGs with shared sub-graphs; this key numbers each distinct node (by identity) in
 * post-order and describes it by its record class and components, with children replaced by their
 * numbers and arrays compared by content. Leaf values (shapes, layouts, data types, enums, view
 * operations) keep their own {@code equals}: no lossy rendering, so no false match. Graphs that
 * differ only in sharing get different keys, which only costs a cache miss.
 */
public final class TirGraphKey {

    private static final Map<Class<?>, RecordComponent[]> COMPONENTS = new ConcurrentHashMap<>();

    private final List<Object> rows;
    private final int hash;

    private TirGraphKey(List<Object> rows) {
        this.rows = rows;
        this.hash = rows.hashCode();
    }

    public static TirGraphKey of(TIRGraph graph) {
        Map<TIRNode, Integer> ids = new IdentityHashMap<>();
        List<Object> rows = new ArrayList<>();
        List<TIRNode> roots = new ArrayList<>(graph.inputs());
        roots.addAll(graph.outputs());
        for (TIRNode root : roots) {
            number(root, ids, rows);
        }
        List<Integer> inputs = new ArrayList<>();
        graph.inputs().forEach(n -> inputs.add(ids.get(n)));
        List<Integer> outputs = new ArrayList<>();
        graph.outputs().forEach(n -> outputs.add(ids.get(n)));
        rows.add(List.of("inputs", inputs, "outputs", outputs));
        return new TirGraphKey(List.copyOf(rows));
    }

    /** Numbers {@code root} and every node below it in post-order, without recursion. */
    private static void number(TIRNode root, Map<TIRNode, Integer> ids, List<Object> rows) {
        if (ids.containsKey(root)) {
            return;
        }
        Deque<TIRNode> stack = new ArrayDeque<>();
        Map<TIRNode, Boolean> expanded = new IdentityHashMap<>();
        stack.push(root);
        while (!stack.isEmpty()) {
            TIRNode node = stack.peek();
            if (ids.containsKey(node)) {
                stack.pop();
                continue;
            }
            if (expanded.put(node, Boolean.TRUE) == null) {
                List<TIRNode> children = new ArrayList<>();
                for (RecordComponent c : components(node.getClass())) {
                    collectNodes(read(c, node), children);
                }
                for (int i = children.size() - 1; i >= 0; i--) {
                    if (!ids.containsKey(children.get(i))) {
                        stack.push(children.get(i));
                    }
                }
                continue;
            }
            stack.pop();
            List<Object> row = new ArrayList<>();
            row.add(node.getClass());
            for (RecordComponent c : components(node.getClass())) {
                row.add(canonical(read(c, node), ids));
            }
            ids.put(node, ids.size());
            rows.add(row);
        }
    }

    private static void collectNodes(Object value, List<TIRNode> out) {
        if (value instanceof TIRNode n) {
            out.add(n);
        } else if (value instanceof Collection<?> c) {
            c.forEach(v -> collectNodes(v, out));
        }
    }

    /** A component value with child nodes replaced by their numbers and arrays by contents. */
    private static Object canonical(Object value, Map<TIRNode, Integer> ids) {
        if (value instanceof TIRNode n) {
            Integer id = ids.get(n);
            if (id == null) {
                throw new IllegalStateException("child numbered after its parent: " + n);
            }
            return new NodeRef(id);
        }
        if (value instanceof Collection<?> c) {
            List<Object> list = new ArrayList<>(c.size());
            c.forEach(v -> list.add(canonical(v, ids)));
            return list;
        }
        if (value != null && value.getClass().isArray()) {
            return new ArrayValue(value);
        }
        return value;
    }

    private static RecordComponent[] components(Class<?> type) {
        return COMPONENTS.computeIfAbsent(
                type,
                t -> {
                    if (!t.isRecord()) {
                        throw new IllegalArgumentException("not a record TIR node: " + t);
                    }
                    RecordComponent[] cs = t.getRecordComponents();
                    for (RecordComponent c : cs) {
                        c.getAccessor().setAccessible(true);
                    }
                    return cs;
                });
    }

    private static Object read(RecordComponent c, Object record) {
        try {
            return c.getAccessor().invoke(record);
        } catch (IllegalAccessException | InvocationTargetException e) {
            throw new IllegalStateException("cannot read " + c, e);
        }
    }

    private record NodeRef(int id) {}

    /** An array compared by content (any element type, nested arrays included). */
    private static final class ArrayValue {
        private final Object array;

        ArrayValue(Object array) {
            this.array = array;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof ArrayValue other
                    && array.getClass() == other.array.getClass()
                    && Arrays.deepEquals(new Object[] {array}, new Object[] {other.array});
        }

        @Override
        public int hashCode() {
            return Arrays.deepHashCode(new Object[] {array});
        }

        @Override
        public String toString() {
            return array.getClass().getComponentType() + "[" + Array.getLength(array) + "]";
        }
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof TirGraphKey other && hash == other.hash && rows.equals(other.rows);
    }

    @Override
    public int hashCode() {
        return hash;
    }
}

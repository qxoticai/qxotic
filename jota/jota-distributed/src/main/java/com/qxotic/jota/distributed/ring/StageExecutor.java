package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.SegmentRange;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.SegmentSpec;
import com.qxotic.jota.distributed.program.Step;
import com.qxotic.jota.distributed.program.StepContext;
import com.qxotic.jota.distributed.program.StepKernel;
import com.qxotic.jota.distributed.program.ViewExpr;
import com.qxotic.jota.memory.Memories;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryDomains;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Runs the segments of one stage on the host: allocates activation and workspace buffers once (at
 * the largest micro-batch), state buffers per open sequence, and executes the steps in order for a
 * micro-batch. Not thread-safe: called from the stage's compute thread only.
 */
public final class StageExecutor implements AutoCloseable {

    private final List<SegmentSpec> segments;
    private final PlanOptions options;
    private final Map<String, MemoryView<?>> weights;
    private final Map<String, StepKernel> kernels = new HashMap<>();
    private final Map<String, BufferSpec> shared = new LinkedHashMap<>();
    private final Map<String, BufferSpec> states = new LinkedHashMap<>();
    private final Map<String, Memory<MemorySegment>> sharedMemory = new HashMap<>();
    private final Map<Long, Sequence> sequences = new HashMap<>();
    private final Arena arena = Arena.ofShared();
    private final MemoryDomain<MemorySegment> domain =
            MemoryDomains.of(MemoryAllocators.ofArena(arena));
    private final String input;
    private final String output;

    private record Sequence(Arena arena, Map<String, Memory<MemorySegment>> memory) {}

    public StageExecutor(
            ModelProgram program,
            List<SegmentRange> ranges,
            Map<String, MemoryView<?>> weights,
            StepRegistry registry,
            PlanOptions options) {
        Objects.requireNonNull(program, "program");
        this.options = Objects.requireNonNull(options, "options");
        this.weights = Map.copyOf(weights);
        List<SegmentSpec> list = new ArrayList<>();
        for (SegmentRange r : ranges) {
            list.addAll(program.range(r.from(), r.to()));
        }
        this.segments = List.copyOf(list);
        this.input = segments.isEmpty() ? null : segments.getFirst().input();
        this.output = segments.isEmpty() ? null : segments.getLast().output();
        DimBindings capacity = DimBindings.capacity(options.maxTokens(), options.contextCapacity());
        for (SegmentSpec s : segments) {
            for (BufferSpec b : s.buffers()) {
                switch (b.kind()) {
                    case WEIGHT -> {
                        if (!this.weights.containsKey(b.name())) {
                            throw new IllegalStateException(
                                    s.name() + ": weight '" + b.name() + "' was not loaded");
                        }
                    }
                    case STATE -> declare(states, s, b);
                    case ACTIVATION, WORKSPACE -> declare(shared, s, b);
                }
            }
            for (Step step : s.steps()) {
                switch (step) {
                    case Step.KernelStep k ->
                            kernels.computeIfAbsent(k.kernel(), registry::require);
                    case Step.GraphStep g ->
                            kernels.computeIfAbsent(g.kernelName(), registry::require);
                    case Step.CopyStep c -> {}
                    case Step.ViewStep v -> {}
                }
            }
        }
        for (BufferSpec b : shared.values()) {
            sharedMemory.put(
                    b.name(), Memories.of(arena.allocate(Math.max(1, b.byteSize(capacity)), 64)));
        }
    }

    private static void declare(Map<String, BufferSpec> into, SegmentSpec s, BufferSpec b) {
        BufferSpec previous = into.putIfAbsent(b.name(), b);
        if (previous != null && !previous.equals(b)) {
            throw new IllegalStateException(
                    s.name()
                            + ": buffer '"
                            + b.name()
                            + "' declared as "
                            + b
                            + " but earlier as "
                            + previous);
        }
    }

    /** True when the stage runs no segment and only forwards activations. */
    public boolean isPassThrough() {
        return segments.isEmpty();
    }

    /** Allocates (zeroed) state for a sequence. */
    public void open(long sequenceId) {
        if (sequences.containsKey(sequenceId)) {
            throw new IllegalStateException("sequence " + sequenceId + " is already open");
        }
        DimBindings capacity = DimBindings.capacity(options.maxTokens(), options.contextCapacity());
        Arena seqArena = Arena.ofShared();
        Map<String, Memory<MemorySegment>> memory = new HashMap<>();
        for (BufferSpec b : states.values()) {
            memory.put(
                    b.name(),
                    Memories.of(seqArena.allocate(Math.max(1, b.byteSize(capacity)), 64)));
        }
        sequences.put(sequenceId, new Sequence(seqArena, memory));
    }

    public void close(long sequenceId) {
        Sequence s = sequences.remove(sequenceId);
        if (s != null) {
            s.arena().close();
        }
    }

    public int openSequences() {
        return sequences.size();
    }

    /**
     * Runs every segment for one micro-batch. {@code incoming} holds the input activation (it is
     * used in place of the stage's own input buffer).
     *
     * @return the output activation, shaped for this micro-batch
     */
    public MemoryView<?> run(long sequenceId, DimBindings bindings, MemoryView<?> incoming) {
        Sequence sequence = sequences.get(sequenceId);
        if (sequence == null) {
            throw new IllegalStateException(
                    "sequence " + sequenceId + " is not open on this stage");
        }
        Map<String, MemoryView<?>> aliases = new HashMap<>();
        aliases.put(input, incoming);
        for (SegmentSpec segment : segments) {
            Context ctx = new Context(segment, sequenceId, bindings, sequence, aliases);
            for (Step step : segment.steps()) {
                switch (step) {
                    case Step.KernelStep k -> {
                        ctx.attributes = k.attributes();
                        kernels.get(k.kernel()).run(ctx);
                    }
                    case Step.GraphStep g -> {
                        ctx.attributes = Map.of();
                        kernels.get(g.kernelName()).run(ctx);
                    }
                    case Step.CopyStep c -> copy(ctx, c);
                    case Step.ViewStep v ->
                            aliases.put(v.alias(), slice(ctx.view(v.source()), v.view(), bindings));
                }
            }
        }
        return new Context(segments.getLast(), sequenceId, bindings, sequence, aliases)
                .view(output);
    }

    /** A view of the input activation buffer for a micro-batch (where a receiver may read into). */
    public MemoryView<?> inputBuffer(DimBindings bindings) {
        BufferSpec spec = shared.get(input);
        return shape(sharedMemory.get(input), spec, bindings);
    }

    @SuppressWarnings("unchecked")
    private void copy(Context ctx, Step.CopyStep c) {
        MemoryView<MemorySegment> src =
                (MemoryView<MemorySegment>)
                        slice(ctx.view(c.source()), c.sourceView(), ctx.bindings);
        MemoryView<MemorySegment> dst =
                (MemoryView<MemorySegment>)
                        slice(ctx.view(c.destination()), c.destinationView(), ctx.bindings);
        if (!src.shape().equals(dst.shape())) {
            throw new IllegalStateException(
                    ctx.segment.name()
                            + ": copy "
                            + c.source()
                            + src.shape()
                            + " -> "
                            + c.destination()
                            + dst.shape()
                            + " shapes differ");
        }
        domain.copy(src, dst);
    }

    private static MemoryView<?> slice(MemoryView<?> view, ViewExpr expr, DimBindings bindings) {
        if (expr.isWhole()) {
            return view;
        }
        long start = expr.start().resolve(bindings);
        long length = expr.length().resolve(bindings);
        long size = view.shape().flatAt(expr.axis());
        if (start + length > size) {
            throw new IllegalStateException(
                    "view "
                            + expr
                            + " = ["
                            + start
                            + ", "
                            + (start + length)
                            + ") exceeds axis size "
                            + size);
        }
        return view.slice(expr.axis(), start, start + length);
    }

    private static MemoryView<MemorySegment> shape(
            Memory<MemorySegment> memory, BufferSpec spec, DimBindings bindings) {
        Shape s = spec.shape().resolve(bindings);
        return MemoryView.of(memory, 0, spec.dataType(), Layout.rowMajor(s));
    }

    @Override
    public void close() {
        sequences.values().forEach(s -> s.arena().close());
        sequences.clear();
        arena.close();
    }

    private final class Context implements StepContext {
        private final SegmentSpec segment;
        private final long sequenceId;
        private final DimBindings bindings;
        private final Sequence sequence;
        private final Map<String, MemoryView<?>> aliases;
        private Map<String, String> attributes = Map.of();

        Context(
                SegmentSpec segment,
                long sequenceId,
                DimBindings bindings,
                Sequence sequence,
                Map<String, MemoryView<?>> aliases) {
            this.segment = segment;
            this.sequenceId = sequenceId;
            this.bindings = bindings;
            this.sequence = sequence;
            this.aliases = aliases;
        }

        @Override
        public MemoryView<?> view(String name) {
            MemoryView<?> alias = aliases.get(name);
            if (alias != null) {
                return alias;
            }
            BufferSpec state = states.get(name);
            if (state != null) {
                return shape(sequence.memory().get(name), state, bindings);
            }
            BufferSpec buffer = shared.get(name);
            if (buffer != null) {
                return shape(sharedMemory.get(name), buffer, bindings);
            }
            MemoryView<?> weight = weights.get(name);
            if (weight != null) {
                return weight;
            }
            throw new IllegalStateException(segment.name() + ": unknown buffer '" + name + "'");
        }

        @Override
        public DimBindings bindings() {
            return bindings;
        }

        @Override
        public long sequenceId() {
            return sequenceId;
        }

        @Override
        public Map<String, String> attributes() {
            return attributes;
        }

        @Override
        public String segment() {
            return segment.name();
        }
    }
}

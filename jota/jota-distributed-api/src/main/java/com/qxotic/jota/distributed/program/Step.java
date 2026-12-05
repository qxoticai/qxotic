package com.qxotic.jota.distributed.program;

import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** One operation of a segment over its named buffers, run on the stage's device. */
public sealed interface Step {

    /**
     * Calls a {@link StepKernel} by name: a native kernel (jinfer, jam) or any host code.
     *
     * @param attributes string attributes passed to the kernel (serializable)
     */
    record KernelStep(
            String kernel,
            List<String> inputs,
            List<String> outputs,
            Map<String, String> attributes)
            implements Step {
        public KernelStep {
            Objects.requireNonNull(kernel, "kernel");
            inputs = List.copyOf(inputs);
            outputs = List.copyOf(outputs);
            attributes = Map.copyOf(attributes);
        }
    }

    /**
     * Runs a graph carried as bytes in a declared {@code format} (for example a portable StableHLO
     * artifact exported from a TIR trace). The runtime looks up a {@link StepKernel} named {@code
     * "graph:" + format}; nothing in this API depends on TIR.
     */
    record GraphStep(String format, byte[] graph, List<String> inputs, String output)
            implements Step {
        public GraphStep {
            Objects.requireNonNull(format, "format");
            graph = graph.clone();
            inputs = List.copyOf(inputs);
            Objects.requireNonNull(output, "output");
        }

        @Override
        public byte[] graph() {
            return graph.clone();
        }

        /** Kernel name the runtime looks up for this step. */
        public String kernelName() {
            return "graph:" + format;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof GraphStep g
                    && format.equals(g.format)
                    && Arrays.equals(graph, g.graph)
                    && inputs.equals(g.inputs)
                    && output.equals(g.output);
        }

        @Override
        public int hashCode() {
            return Objects.hash(format, Arrays.hashCode(graph), inputs, output);
        }

        @Override
        public String toString() {
            String head = HexFormat.of().formatHex(graph, 0, Math.min(8, graph.length));
            return "GraphStep["
                    + format
                    + ", "
                    + graph.length
                    + " bytes "
                    + head
                    + "…, "
                    + inputs
                    + " -> "
                    + output
                    + "]";
        }
    }

    /** Copies a view of {@code source} into a view of {@code destination} (e.g. KV append). */
    record CopyStep(
            String source, ViewExpr sourceView, String destination, ViewExpr destinationView)
            implements Step {
        public CopyStep {
            Objects.requireNonNull(source, "source");
            Objects.requireNonNull(sourceView, "sourceView");
            Objects.requireNonNull(destination, "destination");
            Objects.requireNonNull(destinationView, "destinationView");
        }
    }

    /**
     * Names a view of a buffer (e.g. the valid prefix of a KV cache, or a part of a packed output).
     */
    record ViewStep(String source, ViewExpr view, String alias) implements Step {
        public ViewStep {
            Objects.requireNonNull(source, "source");
            Objects.requireNonNull(view, "view");
            Objects.requireNonNull(alias, "alias");
        }
    }
}

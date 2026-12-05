package com.qxotic.jota.distributed.program;

import com.qxotic.jota.memory.MemoryView;
import java.util.Map;

/** What a {@link StepKernel} sees while it runs one step for one micro-batch. */
public interface StepContext {

    /**
     * The buffer or alias {@code name}, shaped for this micro-batch (row dimensions resolved
     * against {@link #bindings()}).
     */
    MemoryView<?> view(String name);

    /** Run-time dimensions of this micro-batch. */
    DimBindings bindings();

    /** The sequence this micro-batch belongs to. */
    long sequenceId();

    /** The step's attributes. */
    Map<String, String> attributes();

    /** Name of the segment the step belongs to. */
    String segment();
}

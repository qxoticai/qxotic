package com.qxotic.jota.distributed.program;

/**
 * Code run by a {@link Step.KernelStep} (or a {@link Step.GraphStep}, under the name {@code
 * "graph:<format>"}). Registered with the runtime, or found with {@link java.util.ServiceLoader}.
 * Called from the stage's single compute thread; a kernel may use its own thread pool inside.
 */
public interface StepKernel {

    String name();

    /** Runs the step; inputs and outputs are read from and written to {@link StepContext#view}. */
    void run(StepContext context);
}

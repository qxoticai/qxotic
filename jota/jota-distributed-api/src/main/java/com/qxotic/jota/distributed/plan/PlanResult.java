package com.qxotic.jota.distributed.plan;

import java.util.List;

/** Either a program that fits, or why none does. */
public sealed interface PlanResult {

    record Feasible(DistributedProgram program, PlanReport report) implements PlanResult {}

    /**
     * @param reasons what does not fit, most specific first
     * @param missingBytes memory missing in total, 0 when the failure is not about the total
     * @param minimumWorkers lower bound of worker ranks of the largest usable size that would fit
     */
    record Infeasible(List<String> reasons, long missingBytes, int minimumWorkers)
            implements PlanResult {
        public Infeasible {
            reasons = List.copyOf(reasons);
        }

        @Override
        public String toString() {
            return "infeasible: " + String.join("; ", reasons);
        }
    }

    /** The program, or an {@link IllegalStateException} with the reasons. */
    default DistributedProgram orElseThrow() {
        return switch (this) {
            case Feasible f -> f.program();
            case Infeasible i -> throw new IllegalStateException(i.toString());
        };
    }
}

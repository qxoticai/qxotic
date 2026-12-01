package com.qxotic.jota.distributed.plan;

import java.util.List;

/**
 * Human-readable summary of a plan: one line per rank and per link, plus warnings.
 *
 * @param bottleneckSeconds slowest stage or link per row, as the cost model sees it
 */
public record PlanReport(List<String> lines, List<String> warnings, double bottleneckSeconds) {

    public PlanReport {
        lines = List.copyOf(lines);
        warnings = List.copyOf(warnings);
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        lines.forEach(l -> sb.append(l).append('\n'));
        warnings.forEach(w -> sb.append("warning: ").append(w).append('\n'));
        return sb.toString();
    }
}

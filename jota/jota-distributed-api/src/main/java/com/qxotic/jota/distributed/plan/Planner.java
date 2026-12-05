package com.qxotic.jota.distributed.plan;

import com.qxotic.jota.distributed.cluster.ClusterSpec;
import com.qxotic.jota.distributed.program.ModelProgram;

/**
 * Cuts a model program into stages for a cluster. Must be deterministic: the same inputs give the
 * same program (and hash) on every JVM.
 */
public interface Planner {

    PlanResult plan(ModelProgram program, ClusterSpec cluster, PlanOptions options);
}

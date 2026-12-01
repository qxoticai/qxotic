package com.qxotic.jota.distributed.plan;

/** What the planner optimizes among the plans that fit in memory. */
public enum Objective {
    /** Minimize the slowest stage or link: best pipeline throughput. */
    MIN_BOTTLENECK,
    /** Use as few worker ranks as possible (the others pass activations through). */
    MIN_STAGES,
    /** First plan that fits, filling ranks in order. */
    FIT_ONLY
}

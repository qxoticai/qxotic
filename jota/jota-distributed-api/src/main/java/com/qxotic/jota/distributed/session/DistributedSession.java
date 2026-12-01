package com.qxotic.jota.distributed.session;

import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.PlanReport;
import com.qxotic.jota.distributed.program.BufferSpec;

/**
 * The driver's handle on a running pipeline: rank 0, after rendezvous and planning, with every
 * worker ready. Thread-safe: sequences may be used from different threads.
 */
public interface DistributedSession extends AutoCloseable {

    DistributedProgram program();

    PlanReport report();

    /** What {@link RemoteSequence#submit} sends: the input activation of the first layer. */
    BufferSpec inputActivation();

    /** What {@link RemoteSequence#receive} returns: the output activation of the last layer. */
    BufferSpec outputActivation();

    /** Opens a sequence on every worker. Fails when all state slots are in use. */
    RemoteSequence open();

    /** True until a rank fails or the session is closed. */
    boolean isHealthy();

    /**
     * Rings this session has run, minus one: 0 for a session that never rebuilds its ring. A
     * session that rebuilds after a failure counts up, so a caller can tell a sequence opened on an
     * earlier ring (its context is lost) from a current outage.
     */
    default long generation() {
        return 0;
    }

    /** Shuts the ring down: every worker stops serving and closes its channels. */
    @Override
    void close();
}

/**
 * Pipeline-parallel execution of a model over several nodes, without any change to TIR.
 *
 * <p>A model is described as an ordered list of {@linkplain
 * com.qxotic.jota.distributed.program.SegmentSpec segments} (embedding, layers, head), each a list
 * of steps over named buffers on one device. A {@linkplain com.qxotic.jota.distributed.plan.Planner
 * planner} cuts the layer segments into contiguous stages from the memory of the nodes of a
 * {@linkplain com.qxotic.jota.distributed.cluster.ClusterSpec cluster}; the same model gives
 * different {@linkplain com.qxotic.jota.distributed.plan.DistributedProgram programs} for different
 * clusters. Stages exchange activations through a {@linkplain
 * com.qxotic.jota.distributed.transport.Transport transport}; the driver (rank 0) talks to the
 * pipeline through a {@linkplain com.qxotic.jota.distributed.session.DistributedSession session}.
 *
 * <p>Packages: {@code cluster} (what is available), {@code program} (what the model needs), {@code
 * plan} (the cut), {@code transport} (send/receive SPI), {@code session} (what the driver calls).
 * The implementation lives in the {@code jota-distributed} module.
 */
package com.qxotic.jota.distributed;

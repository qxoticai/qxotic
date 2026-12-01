package com.qxotic.jota.distributed.plan;

/** Turns a program into bytes and back, so the driver can send it to every worker. */
public interface DistributedProgramCodec {

    byte[] encode(DistributedProgram program);

    DistributedProgram decode(byte[] bytes);

    /** Hex digest of the encoding of {@code program} with its hash field ignored. */
    String hash(DistributedProgram program);
}

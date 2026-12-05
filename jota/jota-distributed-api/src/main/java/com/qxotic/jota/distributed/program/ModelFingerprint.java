package com.qxotic.jota.distributed.program;

import java.util.Objects;

/**
 * Identifies the model every rank must load: the driver rejects a worker reporting another one.
 *
 * @param name human-readable name (architecture, file name)
 * @param digest hex digest of what defines the model (e.g. the model file's header and tensor
 *     table)
 */
public record ModelFingerprint(String name, String digest) {

    public ModelFingerprint {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(digest, "digest");
    }
}

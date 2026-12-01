package com.qxotic.jota.distributed.program;

import com.qxotic.jota.memory.MemoryView;
import java.util.Collection;
import java.util.Map;

/**
 * Loads the weights a stage owns, and only those (e.g. a filtered read of a model file's tensor
 * table). Called once per stage after planning.
 */
@FunctionalInterface
public interface WeightSource {

    /** Views of the named weights; each must match its {@link BufferSpec}. */
    Map<String, MemoryView<?>> load(Collection<String> weightNames);
}

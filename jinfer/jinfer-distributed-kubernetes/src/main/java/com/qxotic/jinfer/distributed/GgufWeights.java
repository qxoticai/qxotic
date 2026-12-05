package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jota.distributed.program.WeightSource;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Loads a subset of a GGUF's tensors: only those named are packed and paged in ({@link
 * ModelLoader#loadTensors(FileChannel, long, Collection, Arena)} with a filtered table), so a stage
 * that owns layers {@code [a, b)} touches only their bytes.
 */
public final class GgufWeights implements WeightSource {

    private final FileChannel channel;
    private final GGUF gguf;
    private final Arena arena;

    /**
     * @param arena holds the mappings and packed weights; must outlive every use of the views
     */
    public GgufWeights(FileChannel channel, GGUF gguf, Arena arena) {
        this.channel = channel;
        this.gguf = gguf;
        this.arena = arena;
    }

    @Override
    public Map<String, MemoryView<?>> load(Collection<String> weightNames) {
        return new HashMap<>(loadSegments(weightNames));
    }

    /** As {@link #load}, typed for jinfer kernels. */
    public Map<String, MemoryView<MemorySegment>> loadSegments(Collection<String> weightNames) {
        Set<String> wanted = new LinkedHashSet<>(weightNames);
        List<TensorEntry> entries = new ArrayList<>();
        for (TensorEntry e : gguf.getTensors()) {
            if (wanted.remove(e.name())) {
                entries.add(e);
            }
        }
        if (!wanted.isEmpty()) {
            throw new IllegalArgumentException("tensors not in the checkpoint: " + wanted);
        }
        if (entries.isEmpty()) {
            return Map.of();
        }
        try {
            return ModelLoader.loadTensors(channel, gguf.getTensorDataOffset(), entries, arena);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot load " + weightNames.size() + " tensors", e);
        }
    }
}

package com.qxotic.jinfer.isolated;

import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.lang.foreign.ValueLayout;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * An embedding model ({@code LoadedEmbedder}) running in a supervised child JVM, over one state of
 * {@link #contextCapacity()} positions there; a native crash fails the calls in flight instead of
 * killing this JVM, and the next call restarts the child and loads the model again.
 *
 * <p>Large batches do not travel in the message frame: when the vectors are above {@code
 * jinfer.isolated.inlineLimitBytes} (1 MiB), the child writes them into a pooled shared memory
 * file, and so does the parent with a large request.
 *
 * <p>As with {@code LoadedEmbedder}, the retrieval framing is the caller's: prepend {@link
 * #queryPrefix()} or {@link #documentPrefix()} to the texts when the card prescribes one.
 */
public final class IsolatedEmbedder extends IsolatedModel<RetrievalWire.EmbedderInfo> {

    /**
     * Loads {@code spec} (an embedding GGUF; {@link LoadSpec#contextCapacity()}: the state's
     * positions, null = default) in a child started from {@code config}, allowing {@code
     * maxRestarts} crashes within {@code window}.
     */
    public static IsolatedEmbedder open(
            LoadSpec spec, IsolationConfig config, int maxRestarts, Duration window) {
        return new IsolatedEmbedder(supervisor(config, maxRestarts, window), spec, true);
    }

    /** As {@link #open(LoadSpec, IsolationConfig, int, Duration)}: 3 crashes within 5 minutes. */
    public static IsolatedEmbedder open(LoadSpec spec) {
        return open(spec, IsolationConfig.defaults(), 3, Duration.ofMinutes(5));
    }

    /** Over a supervisor the caller owns; {@link #close()} unloads the model only. */
    public IsolatedEmbedder(IsolatedSupervisor supervisor, LoadSpec spec) {
        this(supervisor, spec, false);
    }

    private IsolatedEmbedder(IsolatedSupervisor supervisor, LoadSpec spec, boolean owns) {
        super(supervisor, spec, owns, Kind.EMBEDDER);
    }

    @Override
    RetrievalWire.EmbedderInfo readInfo(Wire.Reader r) {
        return RetrievalWire.readEmbedderInfo(r);
    }

    public String name() {
        return info().name();
    }

    /** The native embedding width. */
    public int dimension() {
        return info().dimension();
    }

    /** Equal to {@link #dimension()} for a fixed-width model; below it, Matryoshka. */
    public int minimumDimension() {
        return info().minimumDimension();
    }

    public boolean supportsCustomDimensions() {
        return minimumDimension() < dimension();
    }

    /** Positions of the child's state: the longest text, and the packing budget. */
    public int contextCapacity() {
        return info().contextCapacity();
    }

    public String queryPrefix() {
        return info().queryPrefix();
    }

    public String documentPrefix() {
        return info().documentPrefix();
    }

    /** {@code "text"}, and the media {@link #embed} takes ({@code "image"}, ...). */
    public List<String> modalities() {
        return info().modalities();
    }

    /** One vector per text at the native width, in order. */
    public List<float[]> embedAll(List<String> texts) {
        List<float[]> vectors = new ArrayList<>(texts.size());
        embedAll(texts, dimension(), vectors::add);
        return vectors;
    }

    /**
     * As {@code LoadedEmbedder.embedAll}: one caller-owned vector of {@code dimension} per text, in
     * order, to {@code sink} (on the calling thread, after the child answered); returns the framed
     * input-token count.
     */
    public int embedAll(List<String> texts, int dimension, Consumer<float[]> sink) {
        Objects.requireNonNull(texts, "texts");
        Objects.requireNonNull(sink, "sink");
        if (dimension < minimumDimension() || dimension > dimension()) {
            throw new IllegalArgumentException(
                    "dimension "
                            + dimension
                            + " out of "
                            + minimumDimension()
                            + ".."
                            + dimension());
        }
        if (texts.isEmpty()) {
            return 0;
        }
        Wire.Writer w = body().i32(dimension);
        RetrievalWire.writeStrings(w, texts);
        long outputBytes = (long) texts.size() * dimension * Float.BYTES;
        return call(
                "embedAll",
                w,
                outputBytes,
                (r, output) -> {
                    int tokens = r.i32();
                    int count = r.i32();
                    boolean shared = r.bool();
                    for (int i = 0; i < count; i++) {
                        if (shared) {
                            long at = (long) i * dimension * Float.BYTES;
                            sink.accept(
                                    output.asSlice(at, (long) dimension * Float.BYTES)
                                            .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
                        } else {
                            sink.accept(ChatWire.readFloats(r));
                        }
                    }
                    return tokens;
                });
    }

    /** One input of text ({@link String}) and media parts at the native width. */
    public float[] embed(List<?> parts) {
        float[][] vector = new float[1][];
        embed(parts, dimension(), v -> vector[0] = v);
        return vector[0];
    }

    /**
     * As {@code LoadedEmbedder.embed}: ONE input interleaving text ({@link String}) and media
     * ({@link com.qxotic.jinfer.media.Media}); returns the positions it took. A model without media
     * refuses with {@link UnsupportedOperationException}.
     */
    public int embed(List<?> parts, int dimension, Consumer<float[]> sink) {
        Objects.requireNonNull(parts, "parts");
        Objects.requireNonNull(sink, "sink");
        Wire.Writer w = body().i32(dimension);
        RetrievalWire.writeParts(w, parts);
        return call(
                "embed",
                w,
                0,
                (r, output) -> {
                    int tokens = r.i32();
                    sink.accept(ChatWire.readFloats(r));
                    return tokens;
                });
    }
}

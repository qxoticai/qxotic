package com.qxotic.jinfer.isolated;

import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.time.Duration;
import java.util.List;
import java.util.Objects;
import java.util.function.DoubleConsumer;

/**
 * A reranker ({@code LoadedReranker}) running in a supervised child JVM, over one state of {@link
 * #contextCapacity()} positions there; a native crash fails the calls in flight instead of killing
 * this JVM, and the next call restarts the child and loads the model again.
 */
public final class IsolatedReranker extends IsolatedModel<RetrievalWire.RerankerInfo> {

    /** Loads {@code spec} (a reranking GGUF) in a child started from {@code config}. */
    public static IsolatedReranker open(
            LoadSpec spec, IsolationConfig config, int maxRestarts, Duration window) {
        return new IsolatedReranker(supervisor(config, maxRestarts, window), spec, true);
    }

    /** As {@link #open(LoadSpec, IsolationConfig, int, Duration)}: 3 crashes within 5 minutes. */
    public static IsolatedReranker open(LoadSpec spec) {
        return open(spec, IsolationConfig.defaults(), 3, Duration.ofMinutes(5));
    }

    /** Over a supervisor the caller owns; {@link #close()} unloads the model only. */
    public IsolatedReranker(IsolatedSupervisor supervisor, LoadSpec spec) {
        this(supervisor, spec, false);
    }

    private IsolatedReranker(IsolatedSupervisor supervisor, LoadSpec spec, boolean owns) {
        super(supervisor, spec, owns, Kind.RERANKER);
    }

    @Override
    RetrievalWire.RerankerInfo readInfo(Wire.Reader r) {
        return RetrievalWire.readRerankerInfo(r);
    }

    public String name() {
        return info().name();
    }

    public int contextCapacity() {
        return info().contextCapacity();
    }

    /** The family's own instruction, used when a call passes none. */
    public String defaultInstruction() {
        return info().defaultInstruction();
    }

    /** Whether the family's frame reads an instruction at all. */
    public boolean hasInstructionSlot() {
        return info().hasInstructionSlot();
    }

    /** One relevance score per document, in order, with the default instruction. */
    public double[] score(String query, List<String> documents) {
        double[] scores = new double[documents.size()];
        int[] at = {0};
        score(null, query, documents, s -> scores[at[0]++] = s);
        return scores;
    }

    /**
     * As {@code LoadedReranker.scoreAll}: one score per document, in order, to {@code sink} (on the
     * calling thread); {@code instruction} null = {@link #defaultInstruction()}. Returns the token
     * count; no documents costs nothing.
     */
    public int score(
            String instruction, String query, List<String> documents, DoubleConsumer sink) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(documents, "documents");
        Objects.requireNonNull(sink, "sink");
        if (documents.isEmpty()) {
            return 0;
        }
        Wire.Writer w = body().string(instruction).string(query);
        RetrievalWire.writeStrings(w, documents);
        return call(
                "score",
                w,
                0,
                (r, output) -> {
                    int tokens = r.i32();
                    int n = r.i32();
                    for (int i = 0; i < n; i++) sink.accept(r.f64());
                    return tokens;
                });
    }
}

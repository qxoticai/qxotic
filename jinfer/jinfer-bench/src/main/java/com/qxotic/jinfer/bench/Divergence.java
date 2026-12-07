package com.qxotic.jinfer.bench;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;

/**
 * Grades a model's next-token distributions against llama.cpp's on the same file and the same text:
 * perplexity of both, the KL divergence from llama.cpp's distribution at every position and how
 * often the two pick the same token. Teacher-forced over thousands of positions, so the figures
 * hold still where a free-running comparison of one prompt does not.
 *
 * <pre>
 * llama-perplexity -m model.gguf -f text.txt -c 512 --chunks 40 --kl-divergence-base base.bin
 * java --add-modules jdk.incubator.vector -cp jinfer-bench.jar \
 *   com.qxotic.jinfer.bench.Divergence -m model.gguf --base base.bin
 * </pre>
 *
 * <p>The base file is llama-perplexity's (tools/perplexity/perplexity.cpp): {@code _logits_}, the
 * context length, the vocabulary size, the chunk count, every chunk's tokens, then for the second
 * half of each chunk one record per position: a scale and an offset as two floats, and the
 * log-probability of every token in 16 bits. The statistics are llama-perplexity's own ({@code
 * --kl-divergence}), so its report on another file reads side by side with this one.
 */
public final class Divergence {
    private static final ValueLayout.OfInt INT =
            ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat FLOAT =
            ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfShort SHORT =
            ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    public static void main(String[] args) throws Exception {
        Path model = null, base = null;
        int chunks = Integer.MAX_VALUE;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "-m", "--model" -> model = Path.of(args[++i]);
                case "--base" -> base = Path.of(args[++i]);
                case "--chunks" -> chunks = Integer.parseInt(args[++i]);
                case "-t", "--threads" -> System.setProperty("jinfer.threads", args[++i]);
                default -> throw new IllegalArgumentException("unknown option: " + args[i]);
            }
        }
        if (model == null || base == null) {
            System.err.println(
                    "usage: Divergence -m model.gguf --base llama-perplexity's"
                            + " --kl-divergence-base file [--chunks n] [-t threads]");
            System.exit(2);
        }
        try (Arena arena = Arena.ofShared();
                FileChannel channel = FileChannel.open(base)) {
            MemorySegment file =
                    channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size(), arena);
            if (!"_logits_".equals(new String(file.asSlice(0, 8).toArray(ValueLayout.JAVA_BYTE))))
                throw new IllegalArgumentException(base + " is not a llama-perplexity logits file");
            @SuppressWarnings("unchecked")
            LoadedModel<ContextState> loaded =
                    (LoadedModel<ContextState>) Models.load(model, arena, Map.of());
            grade(loaded.model(), bos(model), file, chunks);
        }
    }

    /** The token llama.cpp puts first in every chunk, or -1: the file's {@code add_bos_token}. */
    static int bos(Path model) throws Exception {
        GGUF gguf = GGUF.read(GGUF.splitPaths(model).getFirst());
        return gguf.getValueOrDefault(Boolean.class, "tokenizer.ggml.add_bos_token", false)
                ? gguf.getValue(Number.class, "tokenizer.ggml.bos_token_id").intValue()
                : -1;
    }

    private static <S extends ContextState> void grade(
            LanguageModel<?, ?, S> model, int bos, MemorySegment file, int limit) {
        int context = file.get(INT, 8), vocab = file.get(INT, 12);
        int chunks = Math.min(limit, file.get(INT, 16));
        if (vocab != model.configuration().vocabularySize())
            throw new IllegalArgumentException(
                    "the base file's vocabulary is "
                            + vocab
                            + " tokens, the model's "
                            + model.configuration().vocabularySize());
        int first = context / 2, scored = context - 1 - first;
        long recordBytes = (2L * ((vocab + 1) / 2) + 4) * Short.BYTES;
        long tokensAt = 20,
                recordsAt = tokensAt + (long) file.get(INT, 16) * context * Integer.BYTES;
        float[] logits = new float[vocab];
        double[] kl = new double[chunks * scored];
        double nll = 0, nllBase = 0;
        int n = 0, sameTop = 0;
        try (S state = model.newState(context, context)) {
            for (int chunk = 0; chunk < chunks; chunk++) {
                int[] tokens =
                        file.asSlice(tokensAt + (long) chunk * context * Integer.BYTES)
                                .asSlice(0, (long) context * Integer.BYTES)
                                .toArray(INT);
                int[] input = tokens.clone();
                if (bos >= 0) input[0] = bos;
                state.reset();
                model.ingest(state, Batch.score(input));
                for (int j = first; j < context - 1; j++, n++) {
                    Views.copyToArray(
                            Views.castToSegmentBacked(model.logits(state, j), "logits"),
                            0,
                            logits,
                            0,
                            vocab,
                            "logits");
                    long at = recordsAt + ((long) chunk * scored + (j - first)) * recordBytes;
                    float scale = file.get(FLOAT, at), offset = file.get(FLOAT, at + 4);
                    int top = 0, topBase = 0;
                    for (int i = 1; i < vocab; i++) if (logits[i] > logits[top]) top = i;
                    double sum = 0;
                    for (int i = 0; i < vocab; i++) sum += Math.exp(logits[i] - logits[top]);
                    double norm = logits[top] + Math.log(sum);
                    double divergence = 0;
                    int best = -1;
                    for (int i = 0; i < vocab; i++) {
                        int level = Short.toUnsignedInt(file.get(SHORT, at + 8 + 2L * i));
                        if (level > best) {
                            best = level;
                            topBase = i;
                        }
                        double logBase = scale * level + offset;
                        // llama-perplexity's own cut: what the base gives under e^-16 adds nothing
                        if (logBase > -16)
                            divergence += Math.exp(logBase) * (logBase - (logits[i] - norm));
                    }
                    int next = tokens[j + 1];
                    nll += norm - logits[next];
                    nllBase -=
                            scale * Short.toUnsignedInt(file.get(SHORT, at + 8 + 2L * next))
                                    + offset;
                    kl[n] = divergence;
                    if (top == topBase) sameTop++;
                }
                System.err.printf(
                        "chunk %d of %d: perplexity %.4f, llama.cpp %.4f%n",
                        chunk + 1, chunks, Math.exp(nll / n), Math.exp(nllBase / n));
            }
        }
        double mean = Arrays.stream(kl).sum() / n;
        double variance = Arrays.stream(kl).map(v -> (v - mean) * (v - mean)).sum() / (n - 1);
        Arrays.sort(kl);
        System.out.printf("positions        %d (%d chunks of %d tokens)%n", n, chunks, context);
        System.out.printf(
                "perplexity       %.4f, llama.cpp %.4f%n",
                Math.exp(nll / n), Math.exp(nllBase / n));
        System.out.printf("ln(ppl / llama)  %+.5f%n", (nll - nllBase) / n);
        System.out.printf("KL mean          %.6f ± %.6f%n", mean, Math.sqrt(variance / n));
        System.out.printf(
                "KL median        %.6f, 99%% %.6f, max %.6f%n",
                kl[n / 2], kl[(int) (0.99 * (n - 1))], kl[n - 1]);
        System.out.printf("same top token   %.3f%%%n", 100.0 * sameTop / n);
    }
}

package com.qxotic.jinfer.bench;

import com.qxotic.format.json.Json;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.bench.QualityMetrics.PairedMetric;
import com.qxotic.jinfer.bench.QualityMetrics.PairedSummary;
import com.qxotic.jinfer.bench.QualityMetrics.PerRowMetrics;
import com.qxotic.jinfer.bench.QualityMetrics.ProjectionData;
import com.qxotic.jinfer.bench.QualityMetrics.RoleFilter;
import com.qxotic.jinfer.bench.QualityMetrics.RowProjection;
import com.qxotic.jinfer.bench.QualityMetrics.Summary;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Quality Suite v2 harness: measures KL divergence, top-1 agreement, and perplexity ratio against a
 * stored BF16 {@code .safetensors} reference with conversation-level bootstrap error bars and
 * optional paired A/B comparison.
 */
public final class QualityBench {

    private static final int DEFAULT_MAX_CONTEXT = 5120;
    private static final int DEFAULT_BATCH = 512;
    private static final int DEFAULT_BOOT = 2000;
    private static final long DEFAULT_SEED = 0L;

    enum EvalPath {
        DECODE("decode"),
        PREFILL("prefill");

        private final String label;

        EvalPath(String label) {
            this.label = label;
        }

        String label() {
            return label;
        }

        static EvalPath parse(String s) {
            Objects.requireNonNull(s, "path");
            return switch (s) {
                case "decode" -> DECODE;
                case "prefill" -> PREFILL;
                default ->
                        throw new IllegalArgumentException(
                                "path must be decode or prefill, got: " + s);
            };
        }
    }

    record Options(
            Path modelPath,
            Map<String, Path> companions,
            Path refPath,
            boolean smoke,
            RoleFilter role,
            EvalPath evalPath,
            int maxContext,
            int batchCapacity,
            int boot,
            int threads,
            Path dumpPath,
            Path inputPath,
            Path comparePath,
            Path jsonPath,
            double gateKld,
            double gateTop1) {

        void validate() {
            if (refPath == null) {
                throw new IllegalArgumentException("--ref <ref.safetensors> is required");
            }
            if ((modelPath == null) == (inputPath == null)) {
                throw new IllegalArgumentException(
                        "specify either --model <model.gguf> or --input <test.bin>");
            }
            if (maxContext <= 0) {
                throw new IllegalArgumentException("max-context must be > 0, got: " + maxContext);
            }
            if (batchCapacity <= 0) {
                throw new IllegalArgumentException("batch must be > 0, got: " + batchCapacity);
            }
            if (boot < 0) {
                throw new IllegalArgumentException("boot must be >= 0, got: " + boot);
            }
            if (!Double.isNaN(gateKld) && gateKld < 0.0) {
                throw new IllegalArgumentException("--gate-kld must be >= 0, got: " + gateKld);
            }
            if (!Double.isNaN(gateTop1) && (gateTop1 < 0.0 || gateTop1 > 1.0)) {
                throw new IllegalArgumentException(
                        "--gate-top1 must be in [0, 1], got: " + gateTop1);
            }
        }
    }

    private QualityBench() {}

    public static void main(String[] args) throws Exception {
        Path modelPath = null;
        Map<String, Path> companions = new LinkedHashMap<>();
        Path refPath = null;
        boolean smoke = false;
        RoleFilter role = RoleFilter.ASSISTANT;
        EvalPath evalPath = EvalPath.DECODE;
        int maxContext = DEFAULT_MAX_CONTEXT;
        int batchCapacity = DEFAULT_BATCH;
        int boot = DEFAULT_BOOT;
        int threads = 0;
        Path dumpPath = null;
        Path inputPath = null;
        Path comparePath = null;
        Path jsonPath = null;
        double gateKld = Double.NaN;
        double gateTop1 = Double.NaN;

        Options opts;
        try {
            for (int i = 0; i < args.length; i++) {
                switch (args[i]) {
                    case "-m", "--model" -> modelPath = Path.of(requireValue(args, i++, "--model"));
                    case "--with" -> {
                        String kvArg = requireValue(args, i++, "--with");
                        String[] kv = kvArg.split("=", 2);
                        if (kv.length != 2) {
                            System.err.println("--with expects capability=path, got: " + kvArg);
                            System.exit(2);
                        }
                        companions.put(kv[0], Path.of(kv[1]));
                    }
                    case "--ref" -> refPath = Path.of(requireValue(args, i++, "--ref"));
                    case "--smoke" -> smoke = true;
                    case "--role" -> role = RoleFilter.parse(requireValue(args, i++, "--role"));
                    case "--path" -> evalPath = EvalPath.parse(requireValue(args, i++, "--path"));
                    case "--max-context" ->
                            maxContext = Integer.parseInt(requireValue(args, i++, "--max-context"));
                    case "-b", "--batch" ->
                            batchCapacity = Integer.parseInt(requireValue(args, i++, "--batch"));
                    case "--boot" -> boot = Integer.parseInt(requireValue(args, i++, "--boot"));
                    case "-t", "--threads" ->
                            threads = Integer.parseInt(requireValue(args, i++, "--threads"));
                    case "--dump" -> dumpPath = Path.of(requireValue(args, i++, "--dump"));
                    case "--input" -> inputPath = Path.of(requireValue(args, i++, "--input"));
                    case "--compare" -> comparePath = Path.of(requireValue(args, i++, "--compare"));
                    case "--json" -> jsonPath = Path.of(requireValue(args, i++, "--json"));
                    case "--gate-kld" ->
                            gateKld = Double.parseDouble(requireValue(args, i++, "--gate-kld"));
                    case "--gate-top1" ->
                            gateTop1 = Double.parseDouble(requireValue(args, i++, "--gate-top1"));
                    case "-h", "--help" -> {
                        usage(System.out);
                        return;
                    }
                    default -> {
                        System.err.println("unknown option: " + args[i]);
                        usage(System.err);
                        System.exit(2);
                    }
                }
            }

            opts =
                    new Options(
                            modelPath,
                            companions,
                            refPath,
                            smoke,
                            role,
                            evalPath,
                            maxContext,
                            batchCapacity,
                            boot,
                            threads,
                            dumpPath,
                            inputPath,
                            comparePath,
                            jsonPath,
                            gateKld,
                            gateTop1);
            opts.validate();
        } catch (IllegalArgumentException e) {
            System.err.println("error: " + e.getMessage());
            usage(System.err);
            System.exit(2);
            return;
        }

        int code = run(opts);
        if (code != 0) {
            System.exit(code);
        }
    }

    private static String requireValue(String[] args, int idx, String flag) {
        if (idx + 1 >= args.length) {
            throw new IllegalArgumentException("missing value for " + flag);
        }
        return args[idx + 1];
    }

    static int run(Options opts) throws IOException {
        opts.validate();
        if (opts.threads() > 0) {
            System.setProperty("jinfer.threads", Integer.toString(opts.threads()));
        }

        QualityReference ref = QualityReference.read(opts.refPath());
        QualityReference.Selection sel = ref.selectConversations(opts.smoke(), opts.maxContext());
        int[] convIndices = sel.convIndices();
        if (convIndices.length == 0) {
            throw new IllegalArgumentException(
                    "no conversations selected from "
                            + opts.refPath()
                            + " (skipped "
                            + sel.skippedCount()
                            + " exceeding max-context "
                            + opts.maxContext()
                            + ")");
        }

        ProjectionData proj;
        long loadNanos = 0;
        long evalNanos = 0;
        String sourceName;
        String headerLine;

        if (opts.inputPath() != null) {
            sourceName = opts.inputPath().getFileName().toString();
            headerLine = "quality-suite (offline: " + sourceName + ")";
            long t0 = System.nanoTime();
            proj = QualityMetrics.readProjection(opts.inputPath(), ref, convIndices);
            evalNanos = System.nanoTime() - t0;
        } else {
            sourceName = opts.modelPath().getFileName().toString();
            headerLine =
                    JinferBench.header(opts.threads() > 0) + " | path: " + opts.evalPath().label();
            // When writing a dump, evaluate every stored row so the binary file works with any
            // later --role filter or Basalt score.py invocation.
            RoleFilter evalRole = opts.dumpPath() != null ? RoleFilter.ALL : opts.role();
            Arena arena = Arenas.newCrossThread();
            try {
                long tLoad = System.nanoTime();
                LoadedModel<?> loaded = Models.load(opts.modelPath(), arena, opts.companions());
                loadNanos = System.nanoTime() - tLoad;
                System.err.printf(
                        Locale.ROOT,
                        "loaded %s in %.2f s (%d conversations selected, %d skipped)%n",
                        sourceName,
                        loadNanos / 1e9,
                        convIndices.length,
                        sel.skippedCount());
                long tEval = System.nanoTime();
                proj =
                        evaluate(
                                loaded.model(),
                                ref,
                                convIndices,
                                evalRole,
                                opts.evalPath(),
                                opts.maxContext(),
                                opts.batchCapacity(),
                                System.err);
                evalNanos = System.nanoTime() - tEval;
            } finally {
                Arenas.close(arena);
            }
            if (opts.dumpPath() != null) {
                QualityMetrics.writeProjection(opts.dumpPath(), proj);
                System.err.println("wrote projection dump to " + opts.dumpPath());
            }
        }

        PerRowMetrics prA = QualityMetrics.scoreRows(ref, proj);
        Summary summary = QualityMetrics.summarize(prA, opts.role(), opts.boot(), DEFAULT_SEED);

        PairedSummary paired = null;
        if (opts.comparePath() != null) {
            ProjectionData projB =
                    QualityMetrics.readProjection(opts.comparePath(), ref, convIndices);
            PerRowMetrics prB = QualityMetrics.scoreRows(ref, projB);
            paired = QualityMetrics.comparePaired(prA, prB, opts.role(), opts.boot(), DEFAULT_SEED);
        }

        printReport(
                System.out,
                headerLine,
                sourceName,
                ref,
                opts,
                sel.skippedCount(),
                loadNanos,
                evalNanos,
                summary,
                paired);

        if (opts.jsonPath() != null) {
            String json =
                    toJson(
                            sourceName,
                            ref,
                            opts,
                            sel.skippedCount(),
                            loadNanos,
                            evalNanos,
                            summary,
                            paired);
            Files.writeString(opts.jsonPath(), json + System.lineSeparator());
            System.err.println("wrote JSON report to " + opts.jsonPath());
        }

        return evaluateGates(opts, summary, System.out);
    }

    static <S extends ContextState> ProjectionData evaluate(
            LanguageModel<?, ?, S> model,
            QualityReference ref,
            int[] convIndices,
            RoleFilter evalRole,
            EvalPath evalPath,
            int maxContext,
            int batchCapacity,
            PrintStream progress) {
        int vocabSize = model.configuration().vocabularySize();
        int modelMaxCtx = model.configuration().maxContextLength();
        int maxConvLen = 1;
        for (int c : convIndices) {
            int len = ref.convLength(c);
            if (len > modelMaxCtx) {
                throw new IllegalArgumentException(
                        "conversation "
                                + c
                                + " length "
                                + len
                                + " exceeds model maxContextLength "
                                + modelMaxCtx);
            }
            if (len > maxConvLen) {
                maxConvLen = len;
            }
        }
        int stateCtx = Math.min(maxContext, maxConvLen);
        int stateBatch = Math.max(1, Math.min(batchCapacity, stateCtx));

        ProjectionData proj = QualityMetrics.allocateProjection(ref, convIndices);
        int[] projRows = proj.rows();
        byte[] projRoles = proj.roles();
        int[] projRowK = proj.rowK();
        int[] projRowStarts = proj.rowStarts();
        float[] testLp = proj.testLp();
        float[] testLeft = proj.testLeftover();
        int[] testTop1 = proj.testTop1();

        int[] tokens = ref.tokens();
        int[] topkIds = ref.topkIds();
        float[] logitsBuf = new float[vocabSize];

        int cursor = 0;
        int lpOffset = 0;

        try (S state = model.newState(stateCtx, stateBatch)) {
            for (int ci = 0; ci < convIndices.length; ci++) {
                int c = convIndices[ci];
                int a = ref.convStart(c);
                int b = ref.convEnd(c);
                for (int i = a; i < b; i++) {
                    int tok = tokens[i];
                    if (tok < 0 || tok >= vocabSize) {
                        throw new IllegalArgumentException(
                                "conversation "
                                        + c
                                        + " token "
                                        + tok
                                        + " out of vocab [0, "
                                        + vocabSize
                                        + ")");
                    }
                }
                int firstPos = ref.firstScoredPos(c, evalRole);
                int lastPos = ref.lastScoredPos(c, evalRole);
                if (firstPos < 0) {
                    while (cursor < projRows.length && projRows[cursor] < b) {
                        lpOffset += projRowK[cursor];
                        cursor++;
                    }
                    continue;
                }

                // Skip any stored rows in this conversation before firstPos (e.g. role mismatch).
                while (cursor < projRows.length && projRows[cursor] < a + firstPos) {
                    lpOffset += projRowK[cursor];
                    cursor++;
                }

                state.reset();
                if (evalPath == EvalPath.DECODE) {
                    if (firstPos > 0) {
                        int[] prefix = Arrays.copyOfRange(tokens, a, a + firstPos);
                        for (Batch batch :
                                Batch.prepare(List.of(Batch.prefill(prefix)), stateBatch)) {
                            model.ingest(state, batch);
                        }
                    }
                    for (int p = firstPos; p <= lastPos; p++) {
                        model.ingest(state, Batch.step(tokens[a + p]));
                        int globalRow = a + p;
                        if (cursor < projRows.length && projRows[cursor] == globalRow) {
                            if (evalRole.matches(projRoles[cursor])) {
                                Views.copyToArray(
                                        Views.castToSegmentBacked(model.logits(state), "logits"),
                                        0,
                                        logitsBuf,
                                        0,
                                        vocabSize,
                                        "logits");
                                RowProjection rp =
                                        QualityMetrics.projectRow(
                                                logitsBuf,
                                                vocabSize,
                                                topkIds,
                                                projRowStarts[cursor],
                                                projRowK[cursor],
                                                testLp,
                                                lpOffset);
                                testLeft[cursor] = rp.leftover();
                                testTop1[cursor] = rp.top1();
                            }
                            lpOffset += projRowK[cursor];
                            cursor++;
                        }
                    }
                } else {
                    for (int chunkStart = 0; chunkStart <= lastPos; chunkStart += stateBatch) {
                        int chunkEnd = Math.min(lastPos + 1, chunkStart + stateBatch);
                        boolean anyScored =
                                chunkHasScoredRow(
                                        projRows,
                                        projRoles,
                                        cursor,
                                        a + chunkStart,
                                        a + chunkEnd,
                                        evalRole);
                        int[] chunk = Arrays.copyOfRange(tokens, a + chunkStart, a + chunkEnd);
                        if (!anyScored) {
                            model.ingest(state, Batch.prefill(chunk));
                            while (cursor < projRows.length && projRows[cursor] < a + chunkEnd) {
                                lpOffset += projRowK[cursor];
                                cursor++;
                            }
                        } else {
                            model.ingest(state, Batch.score(chunk));
                            for (int p = chunkStart; p < chunkEnd; p++) {
                                int globalRow = a + p;
                                if (cursor < projRows.length && projRows[cursor] == globalRow) {
                                    if (evalRole.matches(projRoles[cursor])) {
                                        Views.copyToArray(
                                                Views.castToSegmentBacked(
                                                        model.logits(state, p - chunkStart),
                                                        "logits"),
                                                0,
                                                logitsBuf,
                                                0,
                                                vocabSize,
                                                "logits");
                                        RowProjection rp =
                                                QualityMetrics.projectRow(
                                                        logitsBuf,
                                                        vocabSize,
                                                        topkIds,
                                                        projRowStarts[cursor],
                                                        projRowK[cursor],
                                                        testLp,
                                                        lpOffset);
                                        testLeft[cursor] = rp.leftover();
                                        testTop1[cursor] = rp.top1();
                                    }
                                    lpOffset += projRowK[cursor];
                                    cursor++;
                                }
                            }
                        }
                    }
                }

                // Advance past any trailing stored rows after lastPos in this conversation.
                while (cursor < projRows.length && projRows[cursor] < b) {
                    lpOffset += projRowK[cursor];
                    cursor++;
                }

                if (progress != null && ((ci + 1) % 10 == 0 || ci + 1 == convIndices.length)) {
                    progress.printf(
                            Locale.ROOT,
                            "  quality %d/%d conversations (conv %d, len=%d)%n",
                            ci + 1,
                            convIndices.length,
                            c,
                            b - a);
                }
            }
        }
        return proj;
    }

    private static boolean chunkHasScoredRow(
            int[] projRows,
            byte[] projRoles,
            int cursor,
            int globalStart,
            int globalEnd,
            RoleFilter evalRole) {
        for (int idx = cursor; idx < projRows.length && projRows[idx] < globalEnd; idx++) {
            if (projRows[idx] >= globalStart && evalRole.matches(projRoles[idx])) {
                return true;
            }
        }
        return false;
    }

    private static int evaluateGates(Options opts, Summary summary, PrintStream out) {
        boolean failed = false;
        if (!Double.isNaN(opts.gateKld())) {
            boolean ok = Double.isFinite(summary.kldMean()) && summary.kldMean() <= opts.gateKld();
            out.printf(
                    Locale.ROOT,
                    "gate kld <= %.6f: %s (measured %.6f)%n",
                    opts.gateKld(),
                    ok ? "PASS" : "FAIL",
                    summary.kldMean());
            if (!ok) failed = true;
        }
        if (!Double.isNaN(opts.gateTop1())) {
            boolean ok = Double.isFinite(summary.top1()) && summary.top1() >= opts.gateTop1();
            out.printf(
                    Locale.ROOT,
                    "gate top1 >= %.4f: %s (measured %.4f)%n",
                    opts.gateTop1(),
                    ok ? "PASS" : "FAIL",
                    summary.top1());
            if (!ok) failed = true;
        }
        return failed ? 1 : 0;
    }

    private static void printReport(
            PrintStream out,
            String headerLine,
            String sourceName,
            QualityReference ref,
            Options opts,
            int skippedConvs,
            long loadNanos,
            long evalNanos,
            Summary s,
            PairedSummary paired) {
        out.println(headerLine);
        String refModel =
                ref.modelName().isEmpty()
                        ? opts.refPath().getFileName().toString()
                        : ref.modelName();
        out.printf(
                Locale.ROOT,
                "model=%s  ref=%s  rows=%d conversations=%d (skipped=%d) role=%s  (+- ="
                        + " conversation bootstrap, %d resamples)%n",
                sourceName,
                refModel,
                s.nRows(),
                s.nConvs(),
                skippedConvs,
                s.role().label(),
                s.boot());
        if (loadNanos > 0 || evalNanos > 0) {
            out.printf(
                    Locale.ROOT,
                    "timing: load=%.2fs  eval=%.2fs%n",
                    loadNanos / 1e9,
                    evalNanos / 1e9);
        }
        out.println("====== KL divergence statistics (top-K + leftover bucket) ======");
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f   (per-token naive +- %.6f)%n",
                "Mean KLD",
                s.kldMean(),
                s.kldSe(),
                s.kldNaiveSe());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "median", s.kldMedian());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "p90", s.kldP90());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "p95", s.kldP95());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "p99", s.kldP99());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "p99.9", s.kldP999());
        out.printf(Locale.ROOT, "  %-8s KLD %12.6f%n", "max", s.kldMax());
        out.println("====== Token statistics ======");
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f %%%n",
                "Same top p",
                s.top1() * 100.0,
                s.top1Se() * 100.0);
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f %%%n",
                "Mean dp (top)",
                s.dpMean() * 100.0,
                s.dpMeanSe() * 100.0);
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f %%%n",
                "RMS dp (top)",
                s.dpRms() * 100.0,
                s.dpRmsSe() * 100.0);
        out.println("====== Perplexity (rows whose next token is in the stored top-K) ======");
        out.printf(Locale.ROOT, "%-16s %12.6f +- %.6f%n", "PPL(Q)", s.pplQ(), s.pplQSe());
        out.printf(Locale.ROOT, "%-16s %12.6f +- %.6f%n", "PPL(base)", s.pplBase(), s.pplBaseSe());
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f%n",
                "ln(PPL Q/base)",
                s.lnPplRatio(),
                s.lnPplRatioSe());
        out.printf(
                Locale.ROOT,
                "%-16s %12.6f +- %.6f%n",
                "PPL(Q)/PPL(base)",
                s.pplRatio(),
                s.pplRatioSe());
        out.printf(
                Locale.ROOT,
                "rows with next token outside top-K (excluded from PPL): %d%n",
                s.rowsTargetOutsideTopk());

        if (paired != null) {
            out.println("====== Paired A (candidate) vs B (compare), same positions ======");
            printPairedLine(out, "KLD", paired.kld());
            printPairedLine(out, "top1", paired.top1());
            printPairedLine(out, "ln_ppl_ratio", paired.lnPplRatio());
            printPairedLine(out, "ppl_ratio", paired.pplRatio());
        }
    }

    private static void printPairedLine(PrintStream out, String name, PairedMetric m) {
        out.printf(
                Locale.ROOT,
                "%s: A=%.6f+-%.6f  B=%.6f+-%.6f  A-B=%.6f  paired +-%.6f  unpaired +-%.6f  (ratio"
                        + " %.2fx)%n",
                name,
                m.a(),
                m.aSe(),
                m.b(),
                m.bSe(),
                m.diff(),
                m.pairedSe(),
                m.unpairedSe(),
                m.ratio());
    }

    static String toJson(
            String sourceName,
            QualityReference ref,
            Options opts,
            int skippedConvs,
            long loadNanos,
            long evalNanos,
            Summary s,
            PairedSummary paired) {
        Map<String, Object> root = new LinkedHashMap<>();
        root.put("model", sourceName);
        root.put("ref", opts.refPath().toString());
        root.put("ref_model", ref.modelName());
        root.put("smoke", opts.smoke());
        root.put("path", opts.inputPath() != null ? "offline" : opts.evalPath().label());
        root.put("max_context", opts.maxContext());
        root.put("load_s", loadNanos / 1e9);
        root.put("eval_s", evalNanos / 1e9);

        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("KLD", List.of(jsonNum(s.kldMean()), jsonNum(s.kldSe())));
        stats.put("top1", List.of(jsonNum(s.top1()), jsonNum(s.top1Se())));
        stats.put("dp_mean", List.of(jsonNum(s.dpMean()), jsonNum(s.dpMeanSe())));
        stats.put("dp_rms", List.of(jsonNum(s.dpRms()), jsonNum(s.dpRmsSe())));
        stats.put("ln_ppl_ratio", List.of(jsonNum(s.lnPplRatio()), jsonNum(s.lnPplRatioSe())));
        stats.put("ppl_ratio", List.of(jsonNum(s.pplRatio()), jsonNum(s.pplRatioSe())));
        stats.put("ppl_q", List.of(jsonNum(s.pplQ()), jsonNum(s.pplQSe())));
        stats.put("ppl_base", List.of(jsonNum(s.pplBase()), jsonNum(s.pplBaseSe())));

        Map<String, Object> pct = new LinkedHashMap<>();
        pct.put("median", jsonNum(s.kldMedian()));
        pct.put("p90", jsonNum(s.kldP90()));
        pct.put("p95", jsonNum(s.kldP95()));
        pct.put("p99", jsonNum(s.kldP99()));
        pct.put("p99.9", jsonNum(s.kldP999()));
        pct.put("max", jsonNum(s.kldMax()));

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("role", s.role().label());
        info.put("boot", s.boot());
        info.put("n_rows", s.nRows());
        info.put("n_convs", s.nConvs());
        info.put("n_convs_skipped", skippedConvs);
        info.put("kld_naive_se", jsonNum(s.kldNaiveSe()));
        info.put("kld_pct", pct);
        info.put("rows_target_outside_topk", s.rowsTargetOutsideTopk());

        Map<String, Object> single = new LinkedHashMap<>();
        single.put("stats", stats);
        single.put("info", info);
        root.put("single", single);

        if (paired != null) {
            Map<String, Object> pMap = new LinkedHashMap<>();
            pMap.put("KLD", pairedToMap(paired.kld()));
            pMap.put("top1", pairedToMap(paired.top1()));
            pMap.put("ln_ppl_ratio", pairedToMap(paired.lnPplRatio()));
            pMap.put("ppl_ratio", pairedToMap(paired.pplRatio()));
            root.put("paired", pMap);
        }
        return Json.stringify(root, true);
    }

    private static Map<String, Object> pairedToMap(PairedMetric m) {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("A", jsonNum(m.a()));
        map.put("A_se", jsonNum(m.aSe()));
        map.put("B", jsonNum(m.b()));
        map.put("B_se", jsonNum(m.bSe()));
        map.put("diff", jsonNum(m.diff()));
        map.put("diff_paired_se", jsonNum(m.pairedSe()));
        map.put("diff_unpaired_se", jsonNum(m.unpairedSe()));
        map.put("ratio", jsonNum(m.ratio()));
        return map;
    }

    private static Object jsonNum(double v) {
        return Double.isFinite(v) ? v : Json.NULL;
    }

    private static void usage(PrintStream out) {
        out.println(
                """
                QualityBench - Quality Suite v2 (KLD / top-1 / PPL against a BF16 reference)

                usage: QualityBench --ref <ref.safetensors> (-m <model.gguf> | --input <a.bin>) [options]
                  -m, --model <path>       GGUF model to evaluate
                      --with <cap=path>    attach a companion file (repeatable)
                      --ref <path>         stored BF16 .safetensors reference
                      --smoke              evaluate the fixed smoke slice (every 20th conv < 5000 tokens)
                      --role <role>        rows to score: assistant (default), other, or all
                      --path <mode>        evaluation path: decode (default, step-by-step) or prefill (batched)
                      --max-context <N>    skip conversations longer than N tokens (default 5120)
                  -b, --batch <N>          chunk width for prefill / Batch.score (default 512)
                      --boot <B>           conversation-bootstrap resamples, seed 0 (default 2000)
                  -t, --threads <N>        compute threads (default: engine default)
                      --dump <out.bin>     save per-row projections in Basalt test.bin format
                      --input <a.bin>      score an existing test.bin file instead of loading a model
                      --compare <b.bin>    paired A/B comparison against baseline b.bin
                      --json <out.json>    write machine-readable JSON report
                      --gate-kld <max>     exit 1 if mean KLD > max
                      --gate-top1 <min>    exit 1 if top-1 agreement fraction in [0, 1] < min\
                """);
    }
}

package com.qxotic.jinfer.bench;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.SplittableRandom;

/**
 * Projection math, binary projection I/O ({@code test.bin}), per-row KLD / top-1 / dp / PPL
 * scoring, and conversation-level bootstrap error bars for Quality Suite v2.
 */
final class QualityMetrics {

    private QualityMetrics() {}

    enum RoleFilter {
        ASSISTANT("assistant"),
        OTHER("other"),
        ALL("all");

        private final String label;

        RoleFilter(String label) {
            this.label = label;
        }

        String label() {
            return label;
        }

        boolean matches(byte role) {
            return switch (this) {
                case ASSISTANT -> role == 1;
                case OTHER -> role == 2;
                case ALL -> (role & 0xFF) > 0;
            };
        }

        static RoleFilter parse(String s) {
            Objects.requireNonNull(s, "role");
            return switch (s) {
                case "assistant" -> ASSISTANT;
                case "other" -> OTHER;
                case "all" -> ALL;
                default ->
                        throw new IllegalArgumentException(
                                "role must be assistant, other, or all, got: " + s);
            };
        }
    }

    record RowProjection(float leftover, int top1) {}

    record ProjectionData(
            int[] rows,
            int[] convs,
            byte[] roles,
            int[] rowK,
            int[] rowStarts,
            float[] testLp,
            float[] testLeftover,
            int[] testTop1) {}

    record PerRowMetrics(
            int[] rows,
            int[] convs,
            byte[] roles,
            double[] kld,
            double[] same,
            double[] dp,
            boolean[] hasTarget,
            double[] nllb,
            double[] nllq) {}

    record Summary(
            RoleFilter role,
            int boot,
            int nRows,
            int nConvs,
            long rowsTargetOutsideTopk,
            double kldMean,
            double kldSe,
            double kldNaiveSe,
            double kldMedian,
            double kldP90,
            double kldP95,
            double kldP99,
            double kldP999,
            double kldMax,
            double top1,
            double top1Se,
            double dpMean,
            double dpMeanSe,
            double dpRms,
            double dpRmsSe,
            double lnPplRatio,
            double lnPplRatioSe,
            double pplRatio,
            double pplRatioSe,
            double pplQ,
            double pplQSe,
            double pplBase,
            double pplBaseSe) {}

    record PairedMetric(
            double a,
            double aSe,
            double b,
            double bSe,
            double diff,
            double pairedSe,
            double unpairedSe,
            double ratio) {}

    record PairedSummary(
            PairedMetric kld, PairedMetric top1, PairedMetric lnPplRatio, PairedMetric pplRatio) {}

    /**
     * Projects raw vocabulary {@code logits[0..vocabSize)} onto the {@code k} reference token IDs
     * starting at {@code topkIds[r0]}, writing log-probabilities into {@code outLp[outOff..]} and
     * returning the leftover probability mass and greedy top-1 token ID.
     */
    static RowProjection projectRow(
            float[] logits,
            int vocabSize,
            int[] topkIds,
            int r0,
            int k,
            float[] outLp,
            int outOff) {
        if (vocabSize <= 0 || logits.length < vocabSize) {
            throw new IllegalArgumentException("invalid vocabSize: " + vocabSize);
        }
        double maxLogit = Double.NEGATIVE_INFINITY;
        int top1 = 0;
        boolean anyFinite = false;
        for (int v = 0; v < vocabSize; v++) {
            float x = logits[v];
            if (Float.isFinite(x) && (!anyFinite || x > maxLogit)) {
                maxLogit = x;
                top1 = v;
                anyFinite = true;
            }
        }
        if (!anyFinite) {
            float uniformLp = (float) -Math.log(vocabSize);
            double sumQ = 0.0;
            for (int j = 0; j < k; j++) {
                int id = topkIds[r0 + j];
                if (id < 0 || id >= vocabSize) {
                    throw new IllegalArgumentException(
                            "reference token id " + id + " out of vocab [0, " + vocabSize + ")");
                }
                outLp[outOff + j] = uniformLp;
                sumQ += Math.exp(uniformLp);
            }
            return new RowProjection((float) Math.max(0.0, 1.0 - sumQ), 0);
        }
        double sumExp = 0.0;
        for (int v = 0; v < vocabSize; v++) {
            float x = logits[v];
            if (Float.isFinite(x)) {
                sumExp += Math.exp((double) x - maxLogit);
            }
        }
        double lse = maxLogit + Math.log(sumExp);
        double sumQ = 0.0;
        for (int j = 0; j < k; j++) {
            int id = topkIds[r0 + j];
            if (id < 0 || id >= vocabSize) {
                throw new IllegalArgumentException(
                        "reference token id " + id + " out of vocab [0, " + vocabSize + ")");
            }
            float x = logits[id];
            float lp = Float.isFinite(x) ? (float) ((double) x - lse) : Float.NEGATIVE_INFINITY;
            outLp[outOff + j] = lp;
            if (Float.isFinite(lp)) {
                sumQ += Math.exp(lp);
            }
        }
        float left = (float) Math.max(0.0, 1.0 - sumQ);
        return new RowProjection(left, top1);
    }

    /** Allocates an empty {@link ProjectionData} skeleton aligned to {@code convIndices}. */
    static ProjectionData allocateProjection(QualityReference ref, int[] convIndices) {
        int[] rows = ref.selectedRows(convIndices);
        int n = rows.length;
        int[] convs = new int[n];
        byte[] roles = new byte[n];
        int[] rowK = new int[n];
        int[] rowStarts = new int[n];
        long[] convOff = ref.convOff();
        long[] rowOff = ref.rowOff();
        byte[] refRoles = ref.roles();
        int totalEntries = 0;
        int cIdx = 0;
        for (int r = 0; r < n; r++) {
            int row = rows[r];
            while (cIdx + 1 < convIndices.length && row >= convOff[convIndices[cIdx] + 1]) {
                cIdx++;
            }
            convs[r] = convIndices[cIdx];
            long convEnd = convOff[convIndices[cIdx] + 1];
            roles[r] = row + 1 < convEnd ? refRoles[row + 1] : 0;
            int start = Math.toIntExact(rowOff[row]);
            int k = Math.toIntExact(rowOff[row + 1] - rowOff[row]);
            rowStarts[r] = start;
            rowK[r] = k;
            totalEntries = Math.addExact(totalEntries, k);
        }
        return new ProjectionData(
                rows,
                convs,
                roles,
                rowK,
                rowStarts,
                new float[totalEntries],
                new float[n],
                new int[n]);
    }

    /** Writes {@code proj} in Basalt's binary {@code test.bin} layout (little-endian). */
    static void writeProjection(Path path, ProjectionData proj) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(proj, "proj");
        int[] rowK = proj.rowK();
        float[] testLp = proj.testLp();
        float[] testLeft = proj.testLeftover();
        int[] testTop1 = proj.testTop1();
        int n = rowK.length;
        try (FileChannel ch =
                FileChannel.open(
                        path,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING,
                        StandardOpenOption.WRITE)) {
            ByteBuffer buf = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN);
            int lpOff = 0;
            for (int r = 0; r < n; r++) {
                int k = rowK[r];
                int rowBytes = (k + 2) * Float.BYTES;
                if (rowBytes > buf.capacity()) {
                    buf.flip();
                    while (buf.hasRemaining()) ch.write(buf);
                    buf = ByteBuffer.allocate(rowBytes).order(ByteOrder.LITTLE_ENDIAN);
                } else if (buf.remaining() < rowBytes) {
                    buf.flip();
                    while (buf.hasRemaining()) ch.write(buf);
                    buf.clear();
                }
                for (int j = 0; j < k; j++) {
                    buf.putFloat(testLp[lpOff++]);
                }
                buf.putFloat(testLeft[r]);
                buf.putInt(testTop1[r]);
            }
            buf.flip();
            while (buf.hasRemaining()) ch.write(buf);
        }
    }

    /** Reads a Basalt {@code test.bin} projection file aligned with {@code convIndices}. */
    static ProjectionData readProjection(Path path, QualityReference ref, int[] convIndices)
            throws IOException {
        Objects.requireNonNull(path, "path");
        ProjectionData proj = allocateProjection(ref, convIndices);
        int[] rowK = proj.rowK();
        long expectedBytes = 0;
        for (int k : rowK) {
            expectedBytes += (k + 2L) * 4L;
        }
        long fileSize = Files.size(path);
        if (fileSize != expectedBytes) {
            throw new IllegalArgumentException(
                    path + ": projection file size " + fileSize + " != expected " + expectedBytes);
        }
        float[] testLp = proj.testLp();
        float[] testLeft = proj.testLeftover();
        int[] testTop1 = proj.testTop1();
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer buf = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN);
            buf.limit(0);
            int lpOff = 0;
            for (int r = 0; r < rowK.length; r++) {
                int k = rowK[r];
                int rowBytes = (k + 2) * 4;
                if (rowBytes > buf.capacity()) {
                    ByteBuffer bigger =
                            ByteBuffer.allocate(rowBytes).order(ByteOrder.LITTLE_ENDIAN);
                    bigger.put(buf);
                    bigger.flip();
                    buf = bigger;
                }
                while (buf.remaining() < rowBytes) {
                    buf.compact();
                    int read = ch.read(buf);
                    buf.flip();
                    if (read < 0 && buf.remaining() < rowBytes) {
                        throw new EOFException(path + ": unexpected EOF");
                    }
                }
                for (int j = 0; j < k; j++) {
                    testLp[lpOff++] = buf.getFloat();
                }
                testLeft[r] = buf.getFloat();
                testTop1[r] = buf.getInt();
            }
        }
        return proj;
    }

    /** Computes per-row KLD, top-1 agreement, dp, and target NLL against {@code ref}. */
    static PerRowMetrics scoreRows(QualityReference ref, ProjectionData proj) {
        int[] rows = proj.rows();
        int n = rows.length;
        double[] kld = new double[n];
        double[] same = new double[n];
        double[] dp = new double[n];
        boolean[] hasTarget = new boolean[n];
        double[] nllb = new double[n];
        double[] nllq = new double[n];

        int[] topkIds = ref.topkIds();
        float[] topkLp = ref.topkLp();
        float[] leftover = ref.leftover();
        int[] tokens = ref.tokens();
        long[] convOff = ref.convOff();

        int[] rowK = proj.rowK();
        int[] rowStarts = proj.rowStarts();
        float[] testLp = proj.testLp();
        float[] testLeft = proj.testLeftover();
        int[] testTop1 = proj.testTop1();

        int off = 0;
        for (int r = 0; r < n; r++) {
            int row = rows[r];
            int r0 = rowStarts[r];
            int k = rowK[r];
            double kl = 0.0;
            for (int j = 0; j < k; j++) {
                double rlp = topkLp[r0 + j];
                double tlp = testLp[off + j];
                double p = Math.exp(rlp);
                if (p > 0.0) {
                    kl += p * (rlp - tlp);
                }
            }
            double lp = leftover[row];
            if (lp > 0.0) {
                double lq = Math.max(testLeft[r], 1e-12);
                kl += lp * Math.log(lp / lq);
            }
            kld[r] = kl;
            same[r] = topkIds[r0] == testTop1[r] ? 1.0 : 0.0;
            dp[r] = Math.exp(testLp[off]) - Math.exp(topkLp[r0]);

            if (row + 1 < convOff[proj.convs()[r] + 1]) {
                int tgt = tokens[row + 1];
                for (int j = 0; j < k; j++) {
                    if (topkIds[r0 + j] == tgt) {
                        hasTarget[r] = true;
                        nllb[r] = -(double) topkLp[r0 + j];
                        nllq[r] = -(double) testLp[off + j];
                        break;
                    }
                }
            }
            off += k;
        }
        return new PerRowMetrics(
                rows, proj.convs(), proj.roles(), kld, same, dp, hasTarget, nllb, nllq);
    }

    private static final class ConvAccum {
        double kl, same, dp, dp2, has, dn, nq, nb, one;

        void add(ConvAccum o) {
            kl += o.kl;
            same += o.same;
            dp += o.dp;
            dp2 += o.dp2;
            has += o.has;
            dn += o.dn;
            nq += o.nq;
            nb += o.nb;
            one += o.one;
        }
    }

    /** Aggregates per-row metrics with conversation-level bootstrap standard errors. */
    static Summary summarize(PerRowMetrics pr, RoleFilter role, int boot, long seed) {
        Map<Integer, ConvAccum> byConv = new LinkedHashMap<>();
        int totalRows = pr.rows().length;
        double[] kldBuf = new double[totalRows];
        int matched = 0;
        long outsideTopk = 0;

        for (int i = 0; i < totalRows; i++) {
            if (!role.matches(pr.roles()[i])) continue;
            double kl = pr.kld()[i];
            kldBuf[matched++] = kl;
            ConvAccum a = byConv.computeIfAbsent(pr.convs()[i], ignored -> new ConvAccum());
            a.kl += kl;
            a.same += pr.same()[i];
            double dp = pr.dp()[i];
            a.dp += dp;
            a.dp2 += dp * dp;
            a.one += 1.0;
            if (pr.hasTarget()[i]) {
                a.has += 1.0;
                a.dn += pr.nllq()[i] - pr.nllb()[i];
                a.nq += pr.nllq()[i];
                a.nb += pr.nllb()[i];
            } else {
                outsideTopk++;
            }
        }
        if (matched == 0) {
            throw new IllegalArgumentException("no scored rows match role '" + role.label() + "'");
        }
        double[] kldVals = Arrays.copyOf(kldBuf, matched);
        ConvAccum[] convs = byConv.values().toArray(new ConvAccum[0]);
        int mConvs = convs.length;
        ConvAccum tot = new ConvAccum();
        for (ConvAccum c : convs) tot.add(c);

        double kldMean = tot.kl / tot.one;
        double top1 = tot.same / tot.one;
        double dpMean = tot.dp / tot.one;
        double dpRms = Math.sqrt(tot.dp2 / tot.one);
        double lnPplRatio = tot.has > 0.0 ? tot.dn / tot.has : Double.NaN;
        double pplRatio = tot.has > 0.0 ? Math.exp(lnPplRatio) : Double.NaN;
        double pplQ = tot.has > 0.0 ? Math.exp(tot.nq / tot.has) : Double.NaN;
        double pplBase = tot.has > 0.0 ? Math.exp(tot.nb / tot.has) : Double.NaN;

        double kldNaiveSe = matched >= 2 ? sampleStd(kldVals) / Math.sqrt(matched) : 0.0;
        Arrays.sort(kldVals);
        double kldMedian = percentileSorted(kldVals, 50.0);
        double kldP90 = percentileSorted(kldVals, 90.0);
        double kldP95 = percentileSorted(kldVals, 95.0);
        double kldP99 = percentileSorted(kldVals, 99.0);
        double kldP999 = percentileSorted(kldVals, 99.9);
        double kldMax = kldVals[kldVals.length - 1];

        double kldSe = 0.0, top1Se = 0.0, dpMeanSe = 0.0, dpRmsSe = 0.0;
        double lnPplRatioSe = 0.0, pplRatioSe = 0.0, pplQSe = 0.0, pplBaseSe = 0.0;
        if (boot >= 2 && mConvs >= 2) {
            SplittableRandom rng = new SplittableRandom(seed);
            double[] bKld = new double[boot];
            double[] bTop1 = new double[boot];
            double[] bDp = new double[boot];
            double[] bDpr = new double[boot];
            double[] bLnr = new double[boot];
            double[] bPr = new double[boot];
            double[] bPq = new double[boot];
            double[] bPb = new double[boot];
            for (int bi = 0; bi < boot; bi++) {
                ConvAccum s = new ConvAccum();
                for (int j = 0; j < mConvs; j++) {
                    s.add(convs[rng.nextInt(mConvs)]);
                }
                bKld[bi] = s.kl / s.one;
                bTop1[bi] = s.same / s.one;
                bDp[bi] = s.dp / s.one;
                bDpr[bi] = Math.sqrt(s.dp2 / s.one);
                if (s.has > 0.0) {
                    bLnr[bi] = s.dn / s.has;
                    bPr[bi] = Math.exp(bLnr[bi]);
                    bPq[bi] = Math.exp(s.nq / s.has);
                    bPb[bi] = Math.exp(s.nb / s.has);
                } else {
                    bLnr[bi] = Double.NaN;
                    bPr[bi] = Double.NaN;
                    bPq[bi] = Double.NaN;
                    bPb[bi] = Double.NaN;
                }
            }
            kldSe = sampleStd(bKld);
            top1Se = sampleStd(bTop1);
            dpMeanSe = sampleStd(bDp);
            dpRmsSe = sampleStd(bDpr);
            lnPplRatioSe = sampleStd(bLnr);
            pplRatioSe = sampleStd(bPr);
            pplQSe = sampleStd(bPq);
            pplBaseSe = sampleStd(bPb);
        }

        return new Summary(
                role,
                boot,
                matched,
                mConvs,
                outsideTopk,
                kldMean,
                kldSe,
                kldNaiveSe,
                kldMedian,
                kldP90,
                kldP95,
                kldP99,
                kldP999,
                kldMax,
                top1,
                top1Se,
                dpMean,
                dpMeanSe,
                dpRms,
                dpRmsSe,
                lnPplRatio,
                lnPplRatioSe,
                pplRatio,
                pplRatioSe,
                pplQ,
                pplQSe,
                pplBase,
                pplBaseSe);
    }

    /** Computes paired A - B statistics and paired vs unpaired conversation-bootstrap SEs. */
    static PairedSummary comparePaired(
            PerRowMetrics a, PerRowMetrics b, RoleFilter role, int boot, long seed) {
        if (!Arrays.equals(a.rows(), b.rows())) {
            int nConvsA = countUniqueConvs(a.convs());
            int nConvsB = countUniqueConvs(b.convs());
            throw new IllegalArgumentException(
                    "A and B cover different rows/conversations ("
                            + nConvsA
                            + " and "
                            + nConvsB
                            + "): pair runs of the same conversations");
        }
        Map<Integer, ConvAccum[]> byConv = new LinkedHashMap<>();
        for (int i = 0; i < a.rows().length; i++) {
            if (!role.matches(a.roles()[i])) continue;
            ConvAccum[] pair =
                    byConv.computeIfAbsent(
                            a.convs()[i],
                            ignored -> new ConvAccum[] {new ConvAccum(), new ConvAccum()});
            addRow(pair[0], a, i);
            addRow(pair[1], b, i);
        }
        if (byConv.isEmpty()) {
            throw new IllegalArgumentException("no scored rows match role '" + role.label() + "'");
        }
        ConvAccum[][] convs = byConv.values().toArray(new ConvAccum[0][]);
        int mConvs = convs.length;
        ConvAccum totA = new ConvAccum();
        ConvAccum totB = new ConvAccum();
        for (ConvAccum[] c : convs) {
            totA.add(c[0]);
            totB.add(c[1]);
        }

        boolean useBoot = boot >= 2 && mConvs >= 2;
        int bootLen = useBoot ? boot : 0;
        double[] aKld = new double[bootLen];
        double[] bKld = new double[bootLen];
        double[] dKld = new double[bootLen];
        double[] aTop1 = new double[bootLen];
        double[] bTop1 = new double[bootLen];
        double[] dTop1 = new double[bootLen];
        double[] aLnr = new double[bootLen];
        double[] bLnr = new double[bootLen];
        double[] dLnr = new double[bootLen];
        double[] aPr = new double[bootLen];
        double[] bPr = new double[bootLen];
        double[] dPr = new double[bootLen];

        if (useBoot) {
            SplittableRandom rng = new SplittableRandom(seed);
            for (int bi = 0; bi < boot; bi++) {
                ConvAccum sa = new ConvAccum();
                ConvAccum sb = new ConvAccum();
                for (int j = 0; j < mConvs; j++) {
                    ConvAccum[] c = convs[rng.nextInt(mConvs)];
                    sa.add(c[0]);
                    sb.add(c[1]);
                }
                aKld[bi] = sa.kl / sa.one;
                bKld[bi] = sb.kl / sb.one;
                dKld[bi] = aKld[bi] - bKld[bi];

                aTop1[bi] = sa.same / sa.one;
                bTop1[bi] = sb.same / sb.one;
                dTop1[bi] = aTop1[bi] - bTop1[bi];

                if (sa.has > 0.0 && sb.has > 0.0) {
                    aLnr[bi] = sa.dn / sa.has;
                    bLnr[bi] = sb.dn / sb.has;
                    dLnr[bi] = aLnr[bi] - bLnr[bi];
                    aPr[bi] = Math.exp(aLnr[bi]);
                    bPr[bi] = Math.exp(bLnr[bi]);
                    dPr[bi] = aPr[bi] - bPr[bi];
                } else {
                    aLnr[bi] = bLnr[bi] = dLnr[bi] = Double.NaN;
                    aPr[bi] = bPr[bi] = dPr[bi] = Double.NaN;
                }
            }
        }

        PairedMetric kldMetric =
                makePairedMetric(totA.kl / totA.one, totB.kl / totB.one, aKld, bKld, dKld, useBoot);
        PairedMetric top1Metric =
                makePairedMetric(
                        totA.same / totA.one, totB.same / totB.one, aTop1, bTop1, dTop1, useBoot);

        double lnrA = totA.has > 0.0 ? totA.dn / totA.has : Double.NaN;
        double lnrB = totB.has > 0.0 ? totB.dn / totB.has : Double.NaN;
        PairedMetric lnrMetric = makePairedMetric(lnrA, lnrB, aLnr, bLnr, dLnr, useBoot);

        double prA = totA.has > 0.0 ? Math.exp(lnrA) : Double.NaN;
        double prB = totB.has > 0.0 ? Math.exp(lnrB) : Double.NaN;
        PairedMetric prMetric = makePairedMetric(prA, prB, aPr, bPr, dPr, useBoot);

        return new PairedSummary(kldMetric, top1Metric, lnrMetric, prMetric);
    }

    private static PairedMetric makePairedMetric(
            double aVal,
            double bVal,
            double[] aBoot,
            double[] bBoot,
            double[] dBoot,
            boolean useBoot) {
        double aSe = useBoot ? sampleStd(aBoot) : 0.0;
        double bSe = useBoot ? sampleStd(bBoot) : 0.0;
        double pairedSe = useBoot ? sampleStd(dBoot) : 0.0;
        double unpairedSe = Math.hypot(aSe, bSe);
        double ratio = unpairedSe / Math.max(pairedSe, 1e-12);
        return new PairedMetric(aVal, aSe, bVal, bSe, aVal - bVal, pairedSe, unpairedSe, ratio);
    }

    private static void addRow(ConvAccum dst, PerRowMetrics pr, int i) {
        dst.kl += pr.kld()[i];
        dst.same += pr.same()[i];
        dst.dp += pr.dp()[i];
        dst.dp2 += pr.dp()[i] * pr.dp()[i];
        dst.one += 1.0;
        if (pr.hasTarget()[i]) {
            dst.has += 1.0;
            dst.dn += pr.nllq()[i] - pr.nllb()[i];
            dst.nq += pr.nllq()[i];
            dst.nb += pr.nllb()[i];
        }
    }

    private static int countUniqueConvs(int[] convs) {
        int[] copy = convs.clone();
        Arrays.sort(copy);
        int count = 0;
        int prev = Integer.MIN_VALUE;
        for (int c : copy) {
            if (count == 0 || c != prev) {
                count++;
                prev = c;
            }
        }
        return count;
    }

    static double percentileSorted(double[] sorted, double p) {
        if (sorted.length == 0) return 0.0;
        if (sorted.length == 1) return sorted[0];
        double idx = (p / 100.0) * (sorted.length - 1);
        int lo = (int) Math.floor(idx);
        int hi = Math.min(sorted.length - 1, lo + 1);
        double frac = idx - lo;
        return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    }

    static double sampleStd(double[] values) {
        if (values.length < 2) return 0.0;
        double mean = 0.0;
        for (double v : values) {
            if (!Double.isFinite(v)) return Double.NaN;
            mean += v;
        }
        mean /= values.length;
        double s2 = 0.0;
        for (double v : values) {
            double d = v - mean;
            s2 += d * d;
        }
        return Math.sqrt(s2 / (values.length - 1));
    }
}

package com.qxotic.jinfer.bench;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.json.Json;
import com.qxotic.format.safetensors.Builder;
import com.qxotic.format.safetensors.DType;
import com.qxotic.format.safetensors.Safetensors;
import com.qxotic.format.safetensors.TensorEntry;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.bench.QualityBench.EvalPath;
import com.qxotic.jinfer.bench.QualityMetrics.PairedSummary;
import com.qxotic.jinfer.bench.QualityMetrics.PerRowMetrics;
import com.qxotic.jinfer.bench.QualityMetrics.ProjectionData;
import com.qxotic.jinfer.bench.QualityMetrics.RoleFilter;
import com.qxotic.jinfer.bench.QualityMetrics.RowProjection;
import com.qxotic.jinfer.bench.QualityMetrics.Summary;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class QualitySuiteTest {

    // Mirrors Basalt's test_score.py toy reference: two conversations [2,10,11,12] and [2,10,13].
    private static final int[] TOKENS = {2, 10, 11, 12, 2, 10, 13};
    private static final byte[] ROLES = {0, 1, 1, 1, 0, 1, 1};
    private static final long[] CONV_OFF = {0, 4, 7};
    private static final long[] ROW_OFF = {0, 2, 4, 6, 6, 8, 10, 10};
    private static final int[] TOPK_IDS = {10, 11, 10, 11, 10, 11, 10, 11, 10, 11};
    private static final float[] REF_P = {0.6f, 0.3f};
    private static final float REF_LEFT = 0.1f;

    @TempDir Path tempDir;

    private static QualityReference toyReference() {
        float[] topkLp = new float[TOPK_IDS.length];
        for (int i = 0; i < TOPK_IDS.length; i++) {
            topkLp[i] = (float) Math.log(REF_P[i % 2]);
        }
        float[] leftover = {REF_LEFT, REF_LEFT, REF_LEFT, 0f, REF_LEFT, REF_LEFT, 0f};
        return new QualityReference(
                CONV_OFF,
                ROW_OFF,
                TOKENS,
                ROLES,
                TOPK_IDS,
                topkLp,
                leftover,
                Map.of("model", "toy-bf16"));
    }

    private static ProjectionData makeProjection(
            QualityReference ref, double[][] probs, double[] left, int[] top1) {
        int[] convIndices = {0, 1};
        ProjectionData proj = QualityMetrics.allocateProjection(ref, convIndices);
        int off = 0;
        for (int r = 0; r < proj.rows().length; r++) {
            for (int j = 0; j < probs[r].length; j++) {
                proj.testLp()[off++] = (float) Math.log(probs[r][j]);
            }
            proj.testLeftover()[r] = (float) left[r];
            proj.testTop1()[r] = top1[r];
        }
        return proj;
    }

    private static double kld(double[] p, double leftP, double[] q, double leftQ) {
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            sum += p[i] * Math.log(p[i] / q[i]);
        }
        if (leftP > 0.0) {
            sum += leftP * Math.log(leftP / leftQ);
        }
        return sum;
    }

    @Test
    void referenceRoundTripAndDtypeConversions() throws IOException {
        QualityReference ref = toyReference();
        Path p = tempDir.resolve("ref.safetensors");
        QualityReference.write(p, ref);

        QualityReference loaded = QualityReference.read(p);
        assertArrayEquals(ref.convOff(), loaded.convOff());
        assertArrayEquals(ref.rowOff(), loaded.rowOff());
        assertArrayEquals(ref.tokens(), loaded.tokens());
        assertArrayEquals(ref.roles(), loaded.roles());
        assertArrayEquals(ref.topkIds(), loaded.topkIds());
        assertArrayEquals(ref.topkLp(), loaded.topkLp(), 1e-7f);
        assertArrayEquals(ref.leftover(), loaded.leftover(), 1e-7f);
        assertEquals("toy-bf16", loaded.modelName());

        // Write an alternate variant with I32 offsets, I64 ids/tokens/roles, and F16 log-probs.
        Path alt = tempDir.resolve("ref_alt.safetensors");
        Builder b = Builder.newBuilder().setAlignment(8).putMetadataKey("model", "alt-f16");
        long off = 0;
        off = put(b, "conv_off", DType.I32, CONV_OFF.length, off);
        off = put(b, "row_off", DType.I32, ROW_OFF.length, off);
        off = put(b, "tokens", DType.I64, TOKENS.length, off);
        off = put(b, "roles", DType.I64, ROLES.length, off);
        off = put(b, "topk_ids", DType.I64, TOPK_IDS.length, off);
        off = put(b, "topk_lp", DType.F16, TOPK_IDS.length, off);
        put(b, "leftover", DType.F16, TOKENS.length, off);
        Safetensors st = b.build();
        try (FileChannel ch =
                FileChannel.open(
                        alt,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING,
                        StandardOpenOption.WRITE)) {
            Safetensors.write(st, ch);
            ByteBuffer buf = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN);
            for (long v : CONV_OFF) buf.putInt((int) v);
            for (long v : ROW_OFF) buf.putInt((int) v);
            for (int v : TOKENS) buf.putLong(v);
            for (byte v : ROLES) buf.putLong(v);
            for (int v : TOPK_IDS) buf.putLong(v);
            for (float v : ref.topkLp()) buf.putShort(Float.floatToFloat16(v));
            for (float v : ref.leftover()) buf.putShort(Float.floatToFloat16(v));
            buf.flip();
            while (buf.hasRemaining()) ch.write(buf);
        }

        QualityReference altLoaded = QualityReference.read(alt);
        assertEquals("alt-f16", altLoaded.modelName());
        assertArrayEquals(CONV_OFF, altLoaded.convOff());
        assertArrayEquals(TOKENS, altLoaded.tokens());
        assertArrayEquals(ROLES, altLoaded.roles());
        for (int i = 0; i < ref.topkLp().length; i++) {
            assertEquals(ref.topkLp()[i], altLoaded.topkLp()[i], 1e-3f);
        }
    }

    private static long put(Builder b, String name, DType dtype, int len, long off) {
        TensorEntry entry = TensorEntry.create(name, dtype, new long[] {len}, off);
        b.putTensor(entry);
        return off + entry.byteSize();
    }

    @Test
    void referenceValidationRejectsMalformedFiles() throws IOException {
        // Non-monotonic conv_off
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new QualityReference(
                                new long[] {0, 5, 4, 7},
                                ROW_OFF,
                                TOKENS,
                                ROLES,
                                TOPK_IDS,
                                toyReference().topkLp(),
                                toyReference().leftover(),
                                Map.of()));
        // Non-monotonic row_off
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new QualityReference(
                                CONV_OFF,
                                new long[] {0, 2, 1, 6, 6, 8, 10, 10},
                                TOKENS,
                                ROLES,
                                TOPK_IDS,
                                toyReference().topkLp(),
                                toyReference().leftover(),
                                Map.of()));
        // Mismatched roles length
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new QualityReference(
                                CONV_OFF,
                                ROW_OFF,
                                TOKENS,
                                new byte[] {0, 1},
                                TOPK_IDS,
                                toyReference().topkLp(),
                                toyReference().leftover(),
                                Map.of()));
        // Missing tensor in safetensors file
        Path incomplete = tempDir.resolve("incomplete.safetensors");
        Builder b =
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("conv_off", DType.I64, new long[] {2}, 0));
        Safetensors st = b.build();
        try (FileChannel ch =
                FileChannel.open(
                        incomplete,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING,
                        StandardOpenOption.WRITE)) {
            Safetensors.write(st, ch);
            ByteBuffer buf = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            buf.putLong(0).putLong(0).flip();
            ch.write(buf);
        }
        IllegalArgumentException missing =
                assertThrows(
                        IllegalArgumentException.class, () -> QualityReference.read(incomplete));
        assertTrue(missing.getMessage().contains("row_off"));
    }

    @Test
    void smokeSliceAndMaxContextSelection() {
        // 42 conversations: 0..40 of len 100, conv 41 of len 6000 (stride=20 -> 0, 20, 40).
        int nConvs = 42;
        long[] convOff = new long[nConvs + 1];
        int totalTok = 0;
        for (int c = 0; c < nConvs; c++) {
            int len = (c == 41) ? 6000 : 100;
            totalTok += len;
            convOff[c + 1] = totalTok;
        }
        long[] rowOff = new long[totalTok + 1];
        int[] tokens = new int[totalTok];
        byte[] roles = new byte[totalTok];
        float[] leftover = new float[totalTok];
        QualityReference ref =
                new QualityReference(
                        convOff,
                        rowOff,
                        tokens,
                        roles,
                        new int[0],
                        new float[0],
                        leftover,
                        Map.of());

        QualityReference.Selection smoke = ref.selectConversations(true, 5120);
        assertArrayEquals(new int[] {0, 20, 40}, smoke.convIndices());
        assertEquals(0, smoke.skippedCount());

        QualityReference.Selection full = ref.selectConversations(false, 5120);
        assertEquals(41, full.convIndices().length);
        assertEquals(1, full.skippedCount());

        QualityReference.Selection tight = ref.selectConversations(true, 50);
        assertEquals(0, tight.convIndices().length);
        assertEquals(3, tight.skippedCount());
    }

    @Test
    void identicalModelHasZeroKldAndFullTop1() {
        QualityReference ref = toyReference();
        double[][] probs = {{0.6, 0.3}, {0.6, 0.3}, {0.6, 0.3}, {0.6, 0.3}, {0.6, 0.3}};
        double[] left = {0.1, 0.1, 0.1, 0.1, 0.1};
        int[] top1 = {10, 10, 10, 10, 10};
        ProjectionData proj = makeProjection(ref, probs, left, top1);

        PerRowMetrics pr = QualityMetrics.scoreRows(ref, proj);
        Summary s = QualityMetrics.summarize(pr, RoleFilter.ASSISTANT, 50, 0L);

        assertEquals(5, s.nRows());
        assertEquals(2, s.nConvs());
        assertEquals(0.0, s.kldMean(), 1e-6);
        assertEquals(1.0, s.top1(), 1e-9);
        assertEquals(1.0, s.pplRatio(), 1e-6);
        assertEquals(0.0, s.dpMean(), 1e-6);
    }

    @Test
    void knownKldTop1DpAndPplRatio() {
        QualityReference ref = toyReference();
        double[][] q = {{0.5, 0.3}, {0.5, 0.3}, {0.5, 0.3}, {0.6, 0.25}, {0.6, 0.25}};
        double[] left = {0.2, 0.2, 0.2, 0.15, 0.15};
        int[] top1 = {10, 10, 11, 10, 10}; // ref top1 is 10: 4 of 5 agree
        ProjectionData proj = makeProjection(ref, q, left, top1);

        PerRowMetrics pr = QualityMetrics.scoreRows(ref, proj);
        Summary s = QualityMetrics.summarize(pr, RoleFilter.ASSISTANT, 50, 0L);

        double[] wantKld = new double[5];
        for (int i = 0; i < 5; i++) {
            wantKld[i] = kld(new double[] {0.6, 0.3}, 0.1, q[i], left[i]);
            assertEquals(wantKld[i], pr.kld()[i], 1e-6);
        }
        double meanWant = Arrays.stream(wantKld).average().orElseThrow();
        assertEquals(meanWant, s.kldMean(), 1e-6);
        assertEquals(0.8, s.top1(), 1e-9);

        // Targets are 10, 11, 12, 10, 13 -> rows 0, 1, 3 are inside {10, 11}.
        assertArrayEquals(new boolean[] {true, true, false, true, false}, pr.hasTarget());
        assertEquals(2L, s.rowsTargetOutsideTopk());
        double wantLn = (Math.log(0.6 / 0.5) + Math.log(0.3 / 0.3) + Math.log(0.6 / 0.6)) / 3.0;
        assertEquals(wantLn, s.lnPplRatio(), 1e-6);
        assertEquals(Math.exp(wantLn), s.pplRatio(), 1e-6);
        assertEquals(0.5 - 0.6, pr.dp()[0], 1e-6);
        assertEquals(wantKld[0], s.kldMedian(), 1e-6);
    }

    @Test
    void binaryProjectionRoundTripAndSizeCheck() throws IOException {
        QualityReference ref = toyReference();
        double[][] q = {{0.5, 0.3}, {0.5, 0.3}, {0.5, 0.3}, {0.6, 0.25}, {0.6, 0.25}};
        double[] left = {0.2, 0.2, 0.2, 0.15, 0.15};
        int[] top1 = {10, 10, 11, 10, 10};
        ProjectionData orig = makeProjection(ref, q, left, top1);

        Path bin = tempDir.resolve("test.bin");
        QualityMetrics.writeProjection(bin, orig);
        assertEquals(5L * (2 + 2) * 4L, Files.size(bin));

        ProjectionData readBack = QualityMetrics.readProjection(bin, ref, new int[] {0, 1});
        assertArrayEquals(orig.rows(), readBack.rows());
        assertArrayEquals(orig.testLp(), readBack.testLp(), 1e-7f);
        assertArrayEquals(orig.testLeftover(), readBack.testLeftover(), 1e-7f);
        assertArrayEquals(orig.testTop1(), readBack.testTop1());

        Path truncated = tempDir.resolve("bad.bin");
        byte[] bytes = Files.readAllBytes(bin);
        Files.write(truncated, Arrays.copyOf(bytes, bytes.length - 4));
        assertThrows(
                IllegalArgumentException.class,
                () -> QualityMetrics.readProjection(truncated, ref, new int[] {0, 1}));
    }

    @Test
    void pairedComparisonExactAndMismatchedRowsRefused() throws IOException {
        QualityReference ref = toyReference();
        ProjectionData a =
                makeProjection(
                        ref,
                        new double[][] {{0.5, 0.3}, {0.5, 0.3}, {0.5, 0.3}, {0.5, 0.3}, {0.5, 0.3}},
                        new double[] {0.2, 0.2, 0.2, 0.2, 0.2},
                        new int[] {10, 10, 10, 10, 10});
        ProjectionData b =
                makeProjection(
                        ref,
                        new double[][] {
                            {0.55, 0.3}, {0.55, 0.3}, {0.55, 0.3}, {0.55, 0.3}, {0.55, 0.3}
                        },
                        new double[] {0.15, 0.15, 0.15, 0.15, 0.15},
                        new int[] {10, 10, 10, 11, 11});

        PerRowMetrics mA = QualityMetrics.scoreRows(ref, a);
        PerRowMetrics mB = QualityMetrics.scoreRows(ref, b);
        PairedSummary paired = QualityMetrics.comparePaired(mA, mB, RoleFilter.ASSISTANT, 200, 0L);

        assertEquals(paired.kld().a() - paired.kld().b(), paired.kld().diff(), 1e-12);
        assertEquals(1.0, paired.top1().a(), 1e-9);
        assertEquals(0.6, paired.top1().b(), 1e-9);
        assertEquals(0.4, paired.top1().diff(), 1e-9);

        // Correlated conversations: A and B share identical per-conversation KLD variation, so
        // paired SE is near zero while unpaired SE reflects between-conversation variance.
        QualityReference corrRef =
                new QualityReference(
                        new long[] {0, 3, 6},
                        new long[] {0, 2, 4, 4, 6, 8, 8},
                        new int[] {2, 10, 11, 2, 10, 11},
                        new byte[] {0, 1, 1, 0, 1, 1},
                        new int[] {10, 11, 10, 11, 10, 11, 10, 11},
                        new float[] {
                            (float) Math.log(0.6), (float) Math.log(0.3),
                            (float) Math.log(0.6), (float) Math.log(0.3),
                            (float) Math.log(0.6), (float) Math.log(0.3),
                            (float) Math.log(0.6), (float) Math.log(0.3)
                        },
                        new float[] {0.1f, 0.1f, 0f, 0.1f, 0.1f, 0f},
                        Map.of());
        ProjectionData corrA =
                makeProjection(
                        corrRef,
                        new double[][] {{0.59, 0.3}, {0.59, 0.3}, {0.2, 0.2}, {0.2, 0.2}},
                        new double[] {0.11, 0.11, 0.6, 0.6},
                        new int[] {10, 10, 10, 10});
        ProjectionData corrB =
                makeProjection(
                        corrRef,
                        new double[][] {{0.58, 0.3}, {0.58, 0.3}, {0.19, 0.2}, {0.19, 0.2}},
                        new double[] {0.12, 0.12, 0.61, 0.61},
                        new int[] {10, 10, 10, 10});
        PairedSummary corrPaired =
                QualityMetrics.comparePaired(
                        QualityMetrics.scoreRows(corrRef, corrA),
                        QualityMetrics.scoreRows(corrRef, corrB),
                        RoleFilter.ASSISTANT,
                        500,
                        0L);
        assertTrue(corrPaired.kld().pairedSe() < corrPaired.kld().unpairedSe());

        // Mismatched row sets must be refused.
        ProjectionData subsetB =
                QualityMetrics.readProjection(writeTempBin(ref, new int[] {0}), ref, new int[] {0});
        PerRowMetrics mSubB = QualityMetrics.scoreRows(ref, subsetB);
        assertThrows(
                IllegalArgumentException.class,
                () -> QualityMetrics.comparePaired(mA, mSubB, RoleFilter.ASSISTANT, 50, 0L));
    }

    private Path writeTempBin(QualityReference ref, int[] convs) throws IOException {
        ProjectionData p = QualityMetrics.allocateProjection(ref, convs);
        Path path = tempDir.resolve("sub.bin");
        QualityMetrics.writeProjection(path, p);
        return path;
    }

    @Test
    void roleFilteringAssistantOtherAll() {
        // Conversation tokens: [BOS(0), user(2), user_end(2), asst1(1), asst2(1)]
        long[] convOff = {0, 5};
        long[] rowOff = {0, 2, 4, 6, 8, 8};
        int[] tokens = {0, 10, 11, 12, 13};
        byte[] roles = {0, 2, 2, 1, 1};
        int[] topkIds = {10, 11, 10, 11, 10, 11, 10, 11};
        float[] topkLp = new float[8];
        for (int i = 0; i < 8; i++) topkLp[i] = (float) Math.log(i % 2 == 0 ? 0.6 : 0.3);
        float[] leftover = {0.1f, 0.1f, 0.1f, 0.1f, 0f};
        QualityReference ref =
                new QualityReference(
                        convOff, rowOff, tokens, roles, topkIds, topkLp, leftover, Map.of());

        ProjectionData proj = QualityMetrics.allocateProjection(ref, new int[] {0});
        // Give role 2 rows worse predictions than role 1 rows so counts and means distinguish them.
        double[][] probs = {{0.2, 0.2}, {0.2, 0.2}, {0.6, 0.3}, {0.6, 0.3}};
        double[] left = {0.6, 0.6, 0.1, 0.1};
        int[] top1 = {11, 11, 10, 10};
        int off = 0;
        for (int r = 0; r < 4; r++) {
            proj.testLp()[off++] = (float) Math.log(probs[r][0]);
            proj.testLp()[off++] = (float) Math.log(probs[r][1]);
            proj.testLeftover()[r] = (float) left[r];
            proj.testTop1()[r] = top1[r];
        }
        PerRowMetrics pr = QualityMetrics.scoreRows(ref, proj);

        Summary asst = QualityMetrics.summarize(pr, RoleFilter.ASSISTANT, 0, 0L);
        assertEquals(2, asst.nRows());
        assertEquals(0.0, asst.kldMean(), 1e-6);
        assertEquals(1.0, asst.top1(), 1e-9);

        Summary other = QualityMetrics.summarize(pr, RoleFilter.OTHER, 0, 0L);
        assertEquals(2, other.nRows());
        assertTrue(other.kldMean() > 0.5);
        assertEquals(0.0, other.top1(), 1e-9);

        Summary all = QualityMetrics.summarize(pr, RoleFilter.ALL, 0, 0L);
        assertEquals(4, all.nRows());
        assertEquals(0.5, all.top1(), 1e-9);
    }

    @Test
    void scoreRowsAndComparePairedHandleNegInfAndDisabledBootstrap() {
        long[] convOff = {0, 3};
        long[] rowOff = {0, 2, 2, 2};
        int[] tokens = {2, 10, 11};
        byte[] roles = {0, 1, 1};
        int[] topkIds = {10, 11};
        float[] topkLp = {0.0f, Float.NEGATIVE_INFINITY};
        float[] leftover = {0.0f, 0.0f, 0.0f};
        QualityReference ref =
                new QualityReference(
                        convOff, rowOff, tokens, roles, topkIds, topkLp, leftover, Map.of());

        ProjectionData proj = QualityMetrics.allocateProjection(ref, new int[] {0});
        proj.testLp()[0] = 0.0f;
        proj.testLp()[1] = Float.NEGATIVE_INFINITY;
        proj.testLeftover()[0] = 0.0f;
        proj.testTop1()[0] = 10;

        PerRowMetrics pr = QualityMetrics.scoreRows(ref, proj);
        assertEquals(0.0, pr.kld()[0], 1e-12);
        assertTrue(Double.isFinite(pr.kld()[0]));

        PairedSummary paired = QualityMetrics.comparePaired(pr, pr, RoleFilter.ASSISTANT, 0, 0L);
        assertEquals(0.0, paired.kld().diff(), 1e-12);
        assertEquals(0.0, paired.kld().pairedSe(), 1e-12);
        assertEquals(0.0, paired.top1().diff(), 1e-12);
    }

    @Test
    void logSoftmaxHandlesLargeAndNegativeLogits() {
        float[] logits = {1000.0f, 999.0f, -1000.0f, Float.NEGATIVE_INFINITY};
        int[] topkIds = {0, 1, 2, 3};
        float[] outLp = new float[4];
        RowProjection rp = QualityMetrics.projectRow(logits, 4, topkIds, 0, 4, outLp, 0);

        assertEquals(0, rp.top1());
        assertTrue(Float.isFinite(outLp[0]));
        assertTrue(Float.isFinite(outLp[1]));
        assertTrue(Float.isFinite(outLp[2]));
        assertEquals(Float.NEGATIVE_INFINITY, outLp[3]);
        assertFalse(Float.isNaN(rp.leftover()));
        double sumP = Math.exp(outLp[0]) + Math.exp(outLp[1]) + Math.exp(outLp[2]);
        assertEquals(1.0, sumP, 1e-6);
        assertEquals(0.0f, rp.leftover(), 1e-6f);
    }

    @Test
    void liveEvaluateDecodeAndPrefillMatchWithStubModel() throws IOException {
        // Multi-chunk conversations: conv 0 len=7 (other prefix then assistant), conv 1 len=5.
        long[] convOff = {0, 7, 12};
        long[] rowOff = {0, 0, 2, 4, 6, 8, 10, 10, 12, 14, 16, 18, 18};
        int[] tokens = {0, 1, 2, 3, 4, 5, 6, 0, 7, 3, 2, 1};
        byte[] roles = {0, 2, 2, 1, 1, 1, 1, 0, 2, 1, 1, 1};
        int nRows = 9;
        int[] topkIds = new int[nRows * 2];
        float[] topkLp = new float[nRows * 2];
        for (int r = 0; r < nRows; r++) {
            topkIds[r * 2] = 3;
            topkIds[r * 2 + 1] = 4;
            topkLp[r * 2] = (float) Math.log(0.7);
            topkLp[r * 2 + 1] = (float) Math.log(0.2);
        }
        float[] leftover = new float[tokens.length];
        for (int i = 0; i < tokens.length; i++) {
            if (rowOff[i + 1] > rowOff[i]) leftover[i] = 0.1f;
        }
        QualityReference ref =
                new QualityReference(
                        convOff,
                        rowOff,
                        tokens,
                        roles,
                        topkIds,
                        topkLp,
                        leftover,
                        Map.of("model", "stub"));
        Path refPath = tempDir.resolve("stub_ref.safetensors");
        QualityReference.write(refPath, ref);

        StubModel model = new StubModel(16, 32);
        int[] convIndices = {0, 1};

        // Evaluate with batchCapacity = 3 so every conversation spans multiple chunks.
        ProjectionData decAll =
                QualityBench.evaluate(
                        model, ref, convIndices, RoleFilter.ALL, EvalPath.DECODE, 32, 3, null);
        ProjectionData preAll =
                QualityBench.evaluate(
                        model, ref, convIndices, RoleFilter.ALL, EvalPath.PREFILL, 32, 3, null);

        assertArrayEquals(decAll.rows(), preAll.rows());
        assertArrayEquals(decAll.testLp(), preAll.testLp(), 1e-6f);
        assertArrayEquals(decAll.testLeftover(), preAll.testLeftover(), 1e-6f);
        assertArrayEquals(decAll.testTop1(), preAll.testTop1());

        // Assistant-only evaluation skips early role=2 rows yet matches assistant rows exactly.
        ProjectionData decAsst =
                QualityBench.evaluate(
                        model,
                        ref,
                        convIndices,
                        RoleFilter.ASSISTANT,
                        EvalPath.DECODE,
                        32,
                        3,
                        null);
        ProjectionData preAsst =
                QualityBench.evaluate(
                        model,
                        ref,
                        convIndices,
                        RoleFilter.ASSISTANT,
                        EvalPath.PREFILL,
                        32,
                        3,
                        null);
        Summary sumDecAll =
                QualityMetrics.summarize(
                        QualityMetrics.scoreRows(ref, decAll), RoleFilter.ASSISTANT, 50, 0L);
        Summary sumDecAsst =
                QualityMetrics.summarize(
                        QualityMetrics.scoreRows(ref, decAsst), RoleFilter.ASSISTANT, 50, 0L);
        Summary sumPreAsst =
                QualityMetrics.summarize(
                        QualityMetrics.scoreRows(ref, preAsst), RoleFilter.ASSISTANT, 50, 0L);
        assertEquals(sumDecAll.kldMean(), sumDecAsst.kldMean(), 1e-9);
        assertEquals(sumDecAll.kldMean(), sumPreAsst.kldMean(), 1e-9);
        assertEquals(sumDecAll.top1(), sumPreAsst.top1(), 1e-9);

        // Verify --dump + offline --input + --compare + --json round trip cleanly.
        Path dumpBin = tempDir.resolve("dump.bin");
        QualityMetrics.writeProjection(dumpBin, decAll);
        Path jsonOut = tempDir.resolve("report.json");
        int code =
                QualityBench.run(
                        new QualityBench.Options(
                                null,
                                Map.of(),
                                refPath,
                                false,
                                RoleFilter.ASSISTANT,
                                EvalPath.DECODE,
                                32,
                                3,
                                50,
                                0,
                                null,
                                dumpBin,
                                dumpBin,
                                jsonOut,
                                10.0,
                                0.0));
        assertEquals(0, code);
        Map<String, Object> parsed = Json.parseMap(Files.readString(jsonOut));
        assertTrue(parsed.containsKey("single"));
        assertTrue(parsed.containsKey("paired"));
    }

    private record StubConfig(int vocabularySize, int maxContextLength)
            implements ContextConfiguration {}

    private static final class StubState extends ContextState {
        final MemoryView<MemorySegment> logits;
        final int vocabSize;
        final float[] scratch;

        StubState(
                int contextCapacity,
                int batchCapacity,
                int vocabSize,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            this.vocabSize = vocabSize;
            this.logits = Views.allocateF32(arena, batchCapacity, vocabSize);
            this.scratch = new float[vocabSize];
        }

        @Override
        protected void clearHistory() {}

        void advance(int count, Batch.Outputs outputs) {
            advanceContext(count, outputs);
        }
    }

    private static final class StubModel implements LanguageModel<StubConfig, Object, StubState> {
        private final StubConfig config;

        StubModel(int vocabSize, int maxContext) {
            this.config = new StubConfig(vocabSize, maxContext);
        }

        @Override
        public StubConfig configuration() {
            return config;
        }

        @Override
        public Object weights() {
            return this;
        }

        @Override
        public StubState newState(int contextCapacity, int batchCapacity) {
            return Arenas.createOwned(
                    arena ->
                            new StubState(
                                    contextCapacity,
                                    batchCapacity,
                                    config.vocabularySize(),
                                    arena,
                                    true));
        }

        @Override
        public StubState newState(
                int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
            return new StubState(
                    contextCapacity, batchCapacity, config.vocabularySize(), arena, false);
        }

        @Override
        public void ingest(StubState state, Batch batch) {
            state.exclusively(
                    () -> {
                        int[] ids = ((Batch.Input.Tokens) batch.input()).ids();
                        int basePos = state.position();
                        boolean all = batch.outputs() == Batch.Outputs.ALL;
                        int startOut = all ? 0 : ids.length - 1;
                        int vocab = state.vocabSize;
                        for (int idx = startOut; idx < ids.length; idx++) {
                            int pos = basePos + idx;
                            int tok = ids[idx];
                            for (int v = 0; v < vocab; v++) {
                                state.scratch[v] = ((tok * 13 + pos * 7 + v * 3) % 17) * 0.25f;
                            }
                            int outSlot = all ? idx : 0;
                            Views.copyFromArray(
                                    state.logits,
                                    (long) outSlot * vocab,
                                    state.scratch,
                                    0,
                                    vocab,
                                    "stub_logits");
                        }
                        state.advance(ids.length, batch.outputs());
                    });
        }

        @Override
        public MemoryView<?> logits(StubState state, int output) {
            return state.exclusively(
                    () -> {
                        if (output < 0 || output >= state.outputCount()) {
                            throw new IllegalArgumentException("invalid output index: " + output);
                        }
                        return state.logits
                                .slice(0, output, output + 1)
                                .view(Shape.flat(state.vocabSize));
                    });
        }
    }
}

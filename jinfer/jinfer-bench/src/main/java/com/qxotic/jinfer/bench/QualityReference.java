package com.qxotic.jinfer.bench;

import com.qxotic.format.safetensors.Builder;
import com.qxotic.format.safetensors.DType;
import com.qxotic.format.safetensors.Safetensors;
import com.qxotic.format.safetensors.TensorEntry;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;

/**
 * Stored BF16 reference file ({@code .safetensors}) for Quality Suite v2.
 *
 * <p>Layout matches Basalt's {@code tools/quality_suite/extract.py} and {@code
 * src/program/quality_suite.cpp}: 1D tensors {@code conv_off}, {@code row_off}, {@code tokens},
 * {@code roles}, {@code topk_ids}, {@code topk_lp}, and {@code leftover}. Row {@code i} holds the
 * reference distribution over {@code tokens[i + 1]} given prefix {@code tokens[convStart .. i]}.
 */
final class QualityReference {

    record Selection(int[] convIndices, int skippedCount) {}

    private final long[] convOff;
    private final long[] rowOff;
    private final int[] tokens;
    private final byte[] roles;
    private final int[] topkIds;
    private final float[] topkLp;
    private final float[] leftover;
    private final Map<String, String> metadata;

    QualityReference(
            long[] convOff,
            long[] rowOff,
            int[] tokens,
            byte[] roles,
            int[] topkIds,
            float[] topkLp,
            float[] leftover,
            Map<String, String> metadata) {
        this.convOff = Objects.requireNonNull(convOff, "convOff");
        this.rowOff = Objects.requireNonNull(rowOff, "rowOff");
        this.tokens = Objects.requireNonNull(tokens, "tokens");
        this.roles = Objects.requireNonNull(roles, "roles");
        this.topkIds = Objects.requireNonNull(topkIds, "topkIds");
        this.topkLp = Objects.requireNonNull(topkLp, "topkLp");
        this.leftover = Objects.requireNonNull(leftover, "leftover");
        this.metadata = metadata == null ? Map.of() : Map.copyOf(metadata);
        validate(
                "<memory>",
                this.convOff,
                this.rowOff,
                this.tokens,
                this.roles,
                this.topkIds,
                this.topkLp,
                this.leftover);
    }

    long[] convOff() {
        return convOff;
    }

    long[] rowOff() {
        return rowOff;
    }

    int[] tokens() {
        return tokens;
    }

    byte[] roles() {
        return roles;
    }

    int[] topkIds() {
        return topkIds;
    }

    float[] topkLp() {
        return topkLp;
    }

    float[] leftover() {
        return leftover;
    }

    Map<String, String> metadata() {
        return metadata;
    }

    String modelName() {
        return metadata.getOrDefault("model", "");
    }

    int numConvs() {
        return convOff.length - 1;
    }

    int convStart(int convIdx) {
        return Math.toIntExact(convOff[convIdx]);
    }

    int convEnd(int convIdx) {
        return Math.toIntExact(convOff[convIdx + 1]);
    }

    int convLength(int convIdx) {
        return convEnd(convIdx) - convStart(convIdx);
    }

    /**
     * Selects conversations to evaluate, matching Basalt's {@code smoke_convs} (every 20th
     * conversation shorter than 5000 tokens) and {@code maxContext} filter.
     */
    Selection selectConversations(boolean smoke, int maxContext) {
        if (maxContext <= 0) {
            throw new IllegalArgumentException("maxContext must be > 0, got: " + maxContext);
        }
        int nConvs = numConvs();
        int[] buf = new int[nConvs];
        int count = 0;
        int skipped = 0;
        for (int c = 0; c < nConvs; c++) {
            int len = convLength(c);
            if (smoke && (c % 20 != 0 || len >= 5000)) {
                continue;
            }
            if (len > maxContext) {
                skipped++;
                continue;
            }
            buf[count++] = c;
        }
        return new Selection(Arrays.copyOf(buf, count), skipped);
    }

    /**
     * First relative position {@code i - a} in conversation {@code convIdx} that has a stored
     * reference row matching {@code role}, or {@code -1} if none.
     */
    int firstScoredPos(int convIdx, QualityMetrics.RoleFilter role) {
        int a = convStart(convIdx);
        int b = convEnd(convIdx);
        for (int i = a; i < b; i++) {
            if (rowOff[i + 1] <= rowOff[i]) continue;
            if (i + 1 < b && role.matches(roles[i + 1])) {
                return i - a;
            }
        }
        return -1;
    }

    /**
     * Last relative position {@code i - a} in conversation {@code convIdx} that has a stored
     * reference row matching {@code role}, or {@code -1} if none.
     */
    int lastScoredPos(int convIdx, QualityMetrics.RoleFilter role) {
        int a = convStart(convIdx);
        int b = convEnd(convIdx);
        for (int i = b - 1; i >= a; i--) {
            if (rowOff[i + 1] <= rowOff[i]) continue;
            if (i + 1 < b && role.matches(roles[i + 1])) {
                return i - a;
            }
        }
        return -1;
    }

    /** Global row indices {@code i} with stored top-K entries across {@code convIndices}. */
    int[] selectedRows(int[] convIndices) {
        int total = 0;
        for (int c : convIndices) {
            int a = convStart(c);
            int b = convEnd(c);
            for (int i = a; i < b; i++) {
                if (rowOff[i + 1] > rowOff[i]) total++;
            }
        }
        int[] rows = new int[total];
        int p = 0;
        for (int c : convIndices) {
            int a = convStart(c);
            int b = convEnd(c);
            for (int i = a; i < b; i++) {
                if (rowOff[i + 1] > rowOff[i]) rows[p++] = i;
            }
        }
        return rows;
    }

    static QualityReference read(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        Safetensors st = Safetensors.read(path);
        String source = path.toString();
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long fileSize = ch.size();
            long[] convOff = readLongTensor(ch, st, fileSize, source, "conv_off");
            long[] rowOff = readLongTensor(ch, st, fileSize, source, "row_off");
            int[] tokens = readIntTensor(ch, st, fileSize, source, "tokens");
            byte[] roles = readByteTensor(ch, st, fileSize, source, "roles");
            int[] topkIds = readIntTensor(ch, st, fileSize, source, "topk_ids");
            float[] topkLp = readFloatTensor(ch, st, fileSize, source, "topk_lp");
            float[] leftover = readFloatTensor(ch, st, fileSize, source, "leftover");
            validate(source, convOff, rowOff, tokens, roles, topkIds, topkLp, leftover);
            return new QualityReference(
                    convOff, rowOff, tokens, roles, topkIds, topkLp, leftover, st.getMetadata());
        }
    }

    static void write(Path path, QualityReference ref) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(ref, "ref");
        Builder b = Builder.newBuilder().setAlignment(8);
        for (Map.Entry<String, String> entry : ref.metadata().entrySet()) {
            b.putMetadataKey(entry.getKey(), entry.getValue());
        }
        long offset = 0;
        offset = addTensor(b, "conv_off", DType.I64, ref.convOff().length, offset);
        offset = addTensor(b, "row_off", DType.I64, ref.rowOff().length, offset);
        offset = addTensor(b, "tokens", DType.I32, ref.tokens().length, offset);
        offset = addTensor(b, "topk_ids", DType.I32, ref.topkIds().length, offset);
        offset = addTensor(b, "topk_lp", DType.F32, ref.topkLp().length, offset);
        offset = addTensor(b, "leftover", DType.F32, ref.leftover().length, offset);
        addTensor(b, "roles", DType.U8, ref.roles().length, offset);

        Safetensors st = b.build();
        try (FileChannel ch =
                FileChannel.open(
                        path,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.TRUNCATE_EXISTING,
                        StandardOpenOption.WRITE)) {
            Safetensors.write(st, ch);
            writeLongs(ch, ref.convOff());
            writeLongs(ch, ref.rowOff());
            writeInts(ch, ref.tokens());
            writeInts(ch, ref.topkIds());
            writeFloats(ch, ref.topkLp());
            writeFloats(ch, ref.leftover());
            writeAll(ch, ByteBuffer.wrap(ref.roles()));
        }
    }

    private static long addTensor(Builder b, String name, DType dtype, int len, long offset) {
        TensorEntry entry = TensorEntry.create(name, dtype, new long[] {len}, offset);
        b.putTensor(entry);
        return Math.addExact(offset, entry.byteSize());
    }

    private static void validate(
            String source,
            long[] convOff,
            long[] rowOff,
            int[] tokens,
            byte[] roles,
            int[] topkIds,
            float[] topkLp,
            float[] leftover) {
        int nTok = tokens.length;
        if (convOff.length < 2 || convOff[0] != 0 || convOff[convOff.length - 1] != nTok) {
            throw new IllegalArgumentException(source + ": invalid conv_off bounds");
        }
        for (int i = 1; i < convOff.length; i++) {
            if (convOff[i] < convOff[i - 1]) {
                throw new IllegalArgumentException(source + ": conv_off is not monotonic");
            }
        }
        if (roles.length != nTok || leftover.length != nTok) {
            throw new IllegalArgumentException(
                    source + ": roles or leftover length does not match tokens");
        }
        if (rowOff.length != nTok + 1
                || rowOff[0] != 0
                || rowOff[rowOff.length - 1] != topkIds.length
                || topkLp.length != topkIds.length) {
            throw new IllegalArgumentException(source + ": invalid row_off or topk tensor sizes");
        }
        for (int i = 1; i < rowOff.length; i++) {
            if (rowOff[i] < rowOff[i - 1]) {
                throw new IllegalArgumentException(source + ": row_off is not monotonic");
            }
        }
    }

    private static ByteBuffer readTensorBytes(
            FileChannel ch,
            Safetensors st,
            long fileSize,
            String source,
            String name,
            TensorEntry[] outEntry)
            throws IOException {
        TensorEntry entry =
                st.findTensor(name)
                        .orElseThrow(
                                () ->
                                        new IllegalArgumentException(
                                                source
                                                        + ": reference missing tensor '"
                                                        + name
                                                        + "'"));
        if (entry.shape().length != 1) {
            throw new IllegalArgumentException(
                    source
                            + ": tensor '"
                            + name
                            + "': expected 1D, got rank "
                            + entry.shape().length);
        }
        long nbytes = entry.byteSize();
        long absStart = st.absoluteOffset(entry);
        if (absStart < 0 || nbytes < 0 || absStart > fileSize - nbytes) {
            throw new IllegalArgumentException(
                    source + ": tensor '" + name + "': data offsets exceed file size");
        }
        int len = Math.toIntExact(nbytes);
        ByteBuffer buf = ByteBuffer.allocate(len).order(ByteOrder.LITTLE_ENDIAN);
        long pos = absStart;
        while (buf.hasRemaining()) {
            int n = ch.read(buf, pos);
            if (n < 0) {
                throw new EOFException(source + ": truncated tensor '" + name + "'");
            }
            pos += n;
        }
        buf.flip();
        outEntry[0] = entry;
        return buf;
    }

    private static long[] readLongTensor(
            FileChannel ch, Safetensors st, long fileSize, String source, String name)
            throws IOException {
        TensorEntry[] holder = new TensorEntry[1];
        ByteBuffer buf = readTensorBytes(ch, st, fileSize, source, name, holder);
        TensorEntry entry = holder[0];
        int n = Math.toIntExact(entry.totalNumberOfElements());
        long[] out = new long[n];
        if (entry.dtype() == DType.I64) {
            for (int i = 0; i < n; i++) out[i] = buf.getLong();
        } else if (entry.dtype() == DType.I32) {
            for (int i = 0; i < n; i++) out[i] = buf.getInt();
        } else {
            throw new IllegalArgumentException(
                    source + ": tensor '" + name + "': expected I64 or I32, got " + entry.dtype());
        }
        return out;
    }

    private static int[] readIntTensor(
            FileChannel ch, Safetensors st, long fileSize, String source, String name)
            throws IOException {
        TensorEntry[] holder = new TensorEntry[1];
        ByteBuffer buf = readTensorBytes(ch, st, fileSize, source, name, holder);
        TensorEntry entry = holder[0];
        int n = Math.toIntExact(entry.totalNumberOfElements());
        int[] out = new int[n];
        if (entry.dtype() == DType.I32) {
            for (int i = 0; i < n; i++) out[i] = buf.getInt();
        } else if (entry.dtype() == DType.I64) {
            for (int i = 0; i < n; i++) out[i] = Math.toIntExact(buf.getLong());
        } else {
            throw new IllegalArgumentException(
                    source + ": tensor '" + name + "': expected I32 or I64, got " + entry.dtype());
        }
        return out;
    }

    private static byte[] readByteTensor(
            FileChannel ch, Safetensors st, long fileSize, String source, String name)
            throws IOException {
        TensorEntry[] holder = new TensorEntry[1];
        ByteBuffer buf = readTensorBytes(ch, st, fileSize, source, name, holder);
        TensorEntry entry = holder[0];
        int n = Math.toIntExact(entry.totalNumberOfElements());
        byte[] out = new byte[n];
        if (entry.dtype() == DType.U8) {
            buf.get(out);
        } else if (entry.dtype() == DType.I32) {
            for (int i = 0; i < n; i++) out[i] = (byte) buf.getInt();
        } else if (entry.dtype() == DType.I64) {
            for (int i = 0; i < n; i++) out[i] = (byte) buf.getLong();
        } else {
            throw new IllegalArgumentException(
                    source
                            + ": tensor '"
                            + name
                            + "': expected U8, I32 or I64, got "
                            + entry.dtype());
        }
        return out;
    }

    private static float[] readFloatTensor(
            FileChannel ch, Safetensors st, long fileSize, String source, String name)
            throws IOException {
        TensorEntry[] holder = new TensorEntry[1];
        ByteBuffer buf = readTensorBytes(ch, st, fileSize, source, name, holder);
        TensorEntry entry = holder[0];
        int n = Math.toIntExact(entry.totalNumberOfElements());
        float[] out = new float[n];
        if (entry.dtype() == DType.F32) {
            for (int i = 0; i < n; i++) out[i] = buf.getFloat();
        } else if (entry.dtype() == DType.F16) {
            for (int i = 0; i < n; i++) out[i] = Float.float16ToFloat(buf.getShort());
        } else {
            throw new IllegalArgumentException(
                    source + ": tensor '" + name + "': expected F32 or F16, got " + entry.dtype());
        }
        return out;
    }

    private static void writeLongs(FileChannel ch, long[] values) throws IOException {
        ByteBuffer buf =
                ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (long v : values) buf.putLong(v);
        buf.flip();
        writeAll(ch, buf);
    }

    private static void writeInts(FileChannel ch, int[] values) throws IOException {
        ByteBuffer buf =
                ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int v : values) buf.putInt(v);
        buf.flip();
        writeAll(ch, buf);
    }

    private static void writeFloats(FileChannel ch, float[] values) throws IOException {
        ByteBuffer buf =
                ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) buf.putFloat(v);
        buf.flip();
        writeAll(ch, buf);
    }

    private static void writeAll(FileChannel ch, ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            ch.write(buf);
        }
    }
}

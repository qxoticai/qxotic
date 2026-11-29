package com.qxotic.jam.vector;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED;

import com.oracle.svm.shared.AlwaysInline;
import com.qxotic.jam.JAM;
import java.lang.foreign.MemorySegment;
import java.lang.management.ManagementFactory;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/**
 * Shared Vector API support for jam-vector's kernels: the float species, fp16/int8 decode, the
 * tuning knobs ({@code -Djam.vector.*}), a prefill {@code parallelFor}, and the JVM/CPU-aware wide
 * band-tile gate ({@link #WIDE_TILE}).
 */
final class VectorSupport {

    private VectorSupport() {}

    /**
     * A {@code jam.vector.*} knob, read uniformly: {@code -Djam.vector.NAME} wins, else env {@code
     * JAM_VECTOR_NAME} (dots→underscores, upper-cased), else {@code def}. So every tunable below
     * works as a system property OR an environment variable.
     */
    static String jamProp(String name, String def) {
        String v = System.getProperty(name);
        if (v == null) v = System.getenv(name.toUpperCase(Locale.ROOT).replace('.', '_'));
        return v != null ? v : def;
    }

    /** Integer {@link #jamProp}. */
    static int jamPropInt(String name, int def) {
        String v = jamProp(name, null);
        if (v == null || v.isBlank())
            return def; // a build may pass the property through unset as ""
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(name + "=" + v + " is not an integer", e);
        }
    }

    /**
     * Float vector species; the JVM's preferred width unless pinned with {@code -Djam.vector.width}
     * / {@code JAM_VECTOR_WIDTH}.
     */
    static final VectorSpecies<Float> F_SPECIES =
            VectorShape.forBitSize(
                            vectorWidth(
                                    jamProp("jam.vector.width", null),
                                    FloatVector.SPECIES_PREFERRED.vectorBitSize()))
                    .withLanes(float.class);

    /**
     * The requested width, or {@code preferred} when unset. Exactly 128, 256 or 512: {@code
     * VectorShape.forBitSize} clamps 1024 to 512 without a word, and 64 has no half-width species.
     */
    static int vectorWidth(String requested, int preferred) {
        if (requested == null || requested.isBlank()) return preferred;
        return switch (requested.strip()) {
            case "128", "256", "512" -> Integer.parseInt(requested.strip());
            default ->
                    throw new IllegalArgumentException(
                            "jam.vector.width must be 128, 256 or 512, not '" + requested + "'");
        };
    }

    static final boolean IS_512 = F_SPECIES.vectorBitSize() == 512;

    // ---- width-generic k-quant/FP4 decode: a 16-byte SPECIES_128 chunk fans out into 16/F_LEN F32
    // stores
    //      (1 at 512-bit, 2 at 256, 4 at 128). castShape part p maps input byte-lanes [p*F_LEN,
    // (p+1)*F_LEN). ----
    static final int F_LEN = F_SPECIES.length();
    static final int DECODE_PARTS =
            ByteVector.SPECIES_128.length() / F_LEN; // constant-folded: 1 | 2 | 4

    /**
     * Affine decode of a 16-quant byte chunk into scratch bytes at {@code offBytes}: value =
     * q*scale + neg, any vector width.
     */
    @AlwaysInline("hot Vector API helper: a FloatVector must not cross a call in the image")
    static void storeAffine(
            ByteVector q, FloatVector scale, FloatVector neg, MemorySegment dst, long offBytes) {
        for (int p = 0; p < DECODE_PARTS; p++)
            ((FloatVector) q.castShape(F_SPECIES, p))
                    .fma(scale, neg)
                    .intoMemorySegment(
                            dst, offBytes + (long) p * F_LEN * 4, ByteOrder.LITTLE_ENDIAN);
    }

    /**
     * Scaled decode of a 16-quant byte chunk into scratch bytes at {@code offBytes}: value =
     * q*scale, any vector width.
     */
    @AlwaysInline("hot Vector API helper: a FloatVector must not cross a call in the image")
    static void storeScaled(ByteVector q, FloatVector scale, MemorySegment dst, long offBytes) {
        for (int p = 0; p < DECODE_PARTS; p++)
            ((FloatVector) q.castShape(F_SPECIES, p))
                    .mul(scale)
                    .intoMemorySegment(
                            dst, offBytes + (long) p * F_LEN * 4, ByteOrder.LITTLE_ENDIAN);
    }

    /**
     * True under native image (build- or run-time init both see the property; constant-folds in the
     * image). The wide 512-bit tiles (4x4/2x8/8x2) crash Graal's AOT backend: their register
     * pressure allocates a VEX-only op to xmm16+ and {@code AMD64Assembler$VexOp.checkVex} fails
     * the build. The narrow 3x2 tile compiles and runs correctly, so it is the native-image shape.
     */
    static final boolean IN_NATIVE_IMAGE =
            System.getProperty("org.graalvm.nativeimage.imagecode") != null;

    /**
     * Wide 512-bit tiles (16+ live vector accumulators) are compilable by the compiler in play:
     * always on the JVM; under native image only with an explicit build-time opt-in ({@code
     * -Djam.vector.wideTiles=true} on the image builder), because stock Graal's AOT backend fails
     * their VEX encoding at xmm16+ - a Graal with 32-ZMM AVX-512 support (GR-13757) compiles them
     * fine. Build-time initialized, so the flag constant-folds into the image.
     */
    static final boolean WIDE_TILES_COMPILABLE =
            !IN_NATIVE_IMAGE || Boolean.getBoolean("jam.vector.wideTiles");

    /**
     * Whether the ACTIVE top-tier JIT is Graal (jvmci), as opposed to C2. GraalVM runs Graal by
     * default and plain OpenJDK runs C2; an explicit {@code -XX:(+|-)UseJVMCICompiler} on the
     * command line overrides. Needed because Graal's register allocator uses only zmm0-15 (wide
     * register tiles spill), while C2 uses all 32. ({@code java.vm.version} contains "jvmci" on
     * GraalVM even when C2 is active, so it is not sufficient on its own.)
     */
    static final boolean GRAAL_JIT = detectGraalJit();

    private static boolean detectGraalJit() {
        try {
            String args =
                    String.join(" ", ManagementFactory.getRuntimeMXBean().getInputArguments());
            if (args.contains("-XX:-UseJVMCICompiler")) return false;
            if (args.contains("-XX:+UseJVMCICompiler")) return true;
        } catch (Throwable noManagement) {
            // java.management absent (requires static): fall through to the vendor heuristic
        }
        String version = System.getProperty("java.vm.version", "");
        String vendor = System.getProperty("java.vm.vendor", "");
        return version.contains("jvmci") || vendor.contains("GraalVM");
    }

    /**
     * MEASURED gate for the {@link BandGemm} 4x4 default. The 4x4 band holds 16 accumulators and
     * needs all 32 zmm registers: GraalVM 25.4, CE and Oracle, is the first Graal JIT to allocate
     * zmm16-31, and there 4x4 beats 3x3 on every band dtype (9-36% kernel, 16-23% pp512 on Gemma 4
     * E2B, Qwen3.5-4B and LFM2.5-2.6B Q8_0, Zen 5 16T; Oracle 25.4.4 +15 to +30% kernel); older
     * Graal JITs spill it (Oracle 25.2.4: -58%). OpenJDK 27 C2 loses 14-24% with 4x4 on every
     * dtype, so C2 takes 3x3. Native-image keeps the wide-tile compilability opt-in.
     */
    static final boolean WIDE_TILE = bandWideDefault();

    private static boolean bandWideDefault() {
        if (IN_NATIVE_IMAGE) return WIDE_TILES_COMPILABLE;
        return wideBand(GRAAL_JIT, System.getProperty("java.vendor.version", ""));
    }

    /** A 4x4 band only under a Graal JIT that allocates all 32 zmm: GraalVM 25.4 or newer. */
    static boolean wideBand(boolean graalJit, String vendorVersion) {
        if (!graalJit) return false;
        Matcher m =
                Pattern.compile("GraalVM (?:CE )?(\\d{1,4})\\.(\\d{1,4})").matcher(vendorVersion);
        if (!m.find()) return false;
        int major = Integer.parseInt(m.group(1)), minor = Integer.parseInt(m.group(2));
        return major > 25 || (major == 25 && minor >= 4);
    }

    /**
     * All-of-memory segment for absolute addressing: one exact segment type so vector accesses fold
     * bounds and liveness checks and compile cleanly under Graal Native Image.
     */
    static final MemorySegment GLOBAL = makeGlobalSegment();

    private static MemorySegment makeGlobalSegment() {
        try {
            return MemorySegment.NULL.reinterpret(Long.MAX_VALUE);
        } catch (Throwable t) {
            return null;
        }
    }

    static void putFloat(long address, float value) {
        GLOBAL.set(JAVA_FLOAT_UNALIGNED, address, value);
    }

    /**
     * Weight-read routing for the tile kernels: with {@link #GLOBAL}, access {@code
     * (vectorSegment(w), vectorBase(w) + byteOffset)} uses ONE compile-time-constant segment with
     * absolute addresses, exactly as jinfer's FloatTensor. Besides folding the bounds/liveness
     * checks, this is REQUIRED under native image: Graal's Vector API expansion mis-addresses a
     * vector load whose segment base object is a runtime value of merged heap/native types (a null
     * native base is decoded as the compressed-reference heap base, producing a non-canonical
     * address and a GP fault). The constant GLOBAL folds the base to a known null, which compiles
     * to correct absolute addressing.
     */
    static MemorySegment vectorSegment(MemorySegment seg) {
        return GLOBAL != null ? GLOBAL : seg;
    }

    static long vectorBase(MemorySegment seg) {
        return GLOBAL != null ? seg.address() : 0L;
    }

    /** Read the signed int8 at byte offset {@code off} in {@code seg} (Q8_0 quant). */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    static byte readByte(MemorySegment seg, long off) {
        return GLOBAL != null
                ? GLOBAL.get(JAVA_BYTE, seg.address() + off)
                : seg.get(JAVA_BYTE, off);
    }

    /**
     * Read the raw IEEE half (16-bit) at byte offset {@code off} in {@code seg} (the block scale).
     */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    static short readShort(MemorySegment seg, long off) {
        return GLOBAL != null
                ? GLOBAL.get(JAVA_SHORT_UNALIGNED, seg.address() + off)
                : seg.get(JAVA_SHORT_UNALIGNED, off);
    }

    /** Read the little-endian int32 at byte offset {@code off} (k-quant packed scales). */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    static int readInt(MemorySegment seg, long off) {
        return GLOBAL != null
                ? GLOBAL.get(JAVA_INT_UNALIGNED, seg.address() + off)
                : seg.get(JAVA_INT_UNALIGNED, off);
    }

    /** Read the little-endian int64 at byte offset {@code off} (k-quant packed scales). */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    static long readLong(MemorySegment seg, long off) {
        return GLOBAL != null
                ? GLOBAL.get(JAVA_LONG_UNALIGNED, seg.address() + off)
                : seg.get(JAVA_LONG_UNALIGNED, off);
    }

    /** A contiguous {@code [lo, hi)} slice of work handed to one parallel task. */
    @FunctionalInterface
    interface ChunkConsumer {
        void accept(int lo, int hi);
    }

    /**
     * Split {@code [0, count)} into at most {@code 4 x width} contiguous slices and run them on
     * {@code parallel}: for register-tile bodies that are cheap per item, so the pool balances
     * slices rather than items.
     */
    static void parallelChunks(JAM.Parallel parallel, int count, ChunkConsumer body) {
        if (count <= 0) return;
        int chunks = (int) Math.min(count, 4L * parallel.width());
        parallel.run(
                chunks,
                (chunk, slot) -> {
                    int lo = (int) ((long) count * chunk / chunks);
                    int hi = (int) ((long) count * (chunk + 1) / chunks);
                    body.accept(lo, hi);
                });
    }

    /**
     * Decode the IEEE half at byte offset {@code off} in {@code seg} to float (JDK-exact, as
     * jinfer).
     */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    static float readFloat16(MemorySegment seg, long off) {
        return Float.float16ToFloat(readShort(seg, off));
    }
}

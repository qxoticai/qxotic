package com.qxotic.jota.runtime.xla;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Interpreter;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.type.ComplexType;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * The {@code stablehlo/testdata} corpus run directly through PJRT, independent of the TIR export:
 * each program (inputs and expected values embedded as constants) is parsed by jota-stablehlo, its
 * {@code check.expect_*} custom calls removed, encoded in the backend's format ({@code
 * jota.xla.format}, portable artifact by default; a program with CHLO operations, which VHLO cannot
 * hold, is sent as plain bytecode) and compiled and run by the plugin; every result of
 * {@code @main} is compared with the matching value of {@code @expected}, evaluated by the
 * jota-stablehlo interpreter.
 *
 * <p>Runs the samples bundled with jota-stablehlo, or the whole corpus with {@code
 * -Dstablehlo.repo=/path/to/openxla/stablehlo}. Programs the plugin refuses to compile are skipped
 * (counted by reason in the summary); a program jota cannot parse or encode, or a wrong value,
 * fails.
 */
class PjrtCorpusTest {

    private static final Path BUNDLED =
            Path.of("../jota-stablehlo/src/test/resources/stablehlo-samples/text/testdata");

    private static PjrtApi api;
    private static PjrtClient client;
    private static XlaPrograms.Format format;
    private static StableHloVersion target;

    private static final Map<String, Integer> OUTCOMES = new ConcurrentHashMap<>();

    @BeforeAll
    static void open() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(
                XlaPlugin.configured(config).isPresent(),
                "no PJRT plugin configured: " + config.describeLookup(XlaConfig.PLUGIN));
        api = XlaPlugin.load(config);
        client = PjrtClient.create(api);
        format = XlaPrograms.Format.parse(config.get(XlaConfig.FORMAT, "portable"));
        target = XlaPrograms.target(api);
    }

    @AfterAll
    static void close() {
        if (client != null) {
            client.close();
        }
        if (!OUTCOMES.isEmpty()) {
            System.out.println("PJRT corpus (" + format + "): " + new TreeMap<>(OUTCOMES));
        }
    }

    static List<Path> corpus() {
        String repo = System.getProperty("stablehlo.repo", "");
        Path dir = repo.isBlank() ? BUNDLED : Path.of(repo, "stablehlo", "testdata");
        try (Stream<Path> files = Files.list(dir)) {
            return files.filter(f -> f.toString().endsWith(".mlir")).sorted().toList();
        } catch (IOException e) {
            throw new UncheckedIOException("cannot list " + dir.toAbsolutePath(), e);
        }
    }

    @TestFactory
    Stream<DynamicTest> testdataThroughPjrt() {
        return corpus().stream()
                .map(f -> DynamicTest.dynamicTest(f.getFileName().toString(), () -> run(f)));
    }

    private static void run(Path file) throws IOException {
        String text = withoutChecks(Files.readString(file));
        Program program = MlirParser.parse(text, file.getFileName().toString());
        if (program.function("expected").isEmpty()) {
            skip("no @expected", "no @expected function");
        }
        List<DenseElementsAttr> expected;
        try {
            expected =
                    Interpreter.run(program, "expected").stream()
                            .map(v -> ((com.qxotic.jota.stablehlo.interpret.Tensor) v).toDense())
                            .toList();
        } catch (RuntimeException e) {
            skip("expected not interpretable", e.getMessage());
            return;
        }
        String passed = "pass";
        byte[] code;
        try {
            code = XlaPrograms.encode(program, format, target);
        } catch (RuntimeException e) {
            // VHLO has no CHLO: XLA's own serializer decomposes CHLO into StableHLO first
            // (ChloLegalizeToStablehloPass), jota does not; TIR exports never contain CHLO.
            if (format != XlaPrograms.Format.PORTABLE
                    || e.getMessage() == null
                    || !e.getMessage().startsWith("no VHLO form for operation chlo.")) {
                throw e;
            }
            code = XlaPrograms.encode(program, XlaPrograms.Format.BYTECODE, target);
            passed = "pass as bytecode (CHLO, no VHLO form)";
        }
        PjrtLoadedExecutable exe;
        try {
            exe = client.compile(code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice());
        } catch (RuntimeException e) {
            skip("plugin refused: " + firstLine(e.getMessage()), e.getMessage());
            return;
        }
        try (exe) {
            List<PjrtBuffer> results = exe.execute(List.of());
            try {
                if (results.size() != expected.size()) {
                    count("FAIL");
                    throw new AssertionError(
                            results.size() + " results, " + expected.size() + " expected");
                }
                for (int i = 0; i < results.size(); i++) {
                    String mismatch = compare(results.get(i), expected.get(i));
                    if (mismatch != null) {
                        count("FAIL");
                        throw new AssertionError("result " + i + ": " + mismatch);
                    }
                }
            } finally {
                results.forEach(PjrtBuffer::close);
            }
        }
        count(passed);
    }

    /** The program without its {@code check.expect_*} custom calls (unknown to XLA). */
    static String withoutChecks(String text) {
        return text.lines()
                .filter(l -> !l.contains("stablehlo.custom_call @check."))
                .collect(Collectors.joining("\n", "", "\n"));
    }

    private static void skip(String reason, String detail) {
        count("skip: " + reason);
        Assumptions.abort(detail);
    }

    private static void count(String outcome) {
        OUTCOMES.merge(outcome, 1, Integer::sum);
    }

    private static String firstLine(String message) {
        if (message == null) {
            return "?";
        }
        String line = message.lines().findFirst().orElse("?");
        return line.length() > 60 ? line.substring(0, 60) : line;
    }

    /** Null when the PJRT result holds {@code want}'s values, else the first difference. */
    static String compare(PjrtBuffer buffer, DenseElementsAttr want) {
        TensorType type = want.type();
        byte[] bytes;
        try (Arena arena = Arena.ofConfined()) {
            bytes = buffer.toHost(arena).toArray(ValueLayout.JAVA_BYTE);
        }
        long expectedBytes = (long) want.elementBytes() * want.numElements();
        if (bytes.length != expectedBytes) {
            return "got " + bytes.length + " bytes, expected " + expectedBytes + " for " + type;
        }
        DenseElementsAttr got = new DenseElementsAttr(type, bytes, false);
        ElementType et = type.elementType();
        long n = want.numElements();
        for (long i = 0; i < n; i++) {
            String diff;
            if (et instanceof FloatType ft) {
                diff = close(got.getDouble(i), want.getDouble(i), tolerance(ft));
            } else if (et instanceof ComplexType ct) {
                diff = null;
                for (int part = 0; part < 2 && diff == null; part++) {
                    diff =
                            close(
                                    complexPart(got, i, part),
                                    complexPart(want, i, part),
                                    want.elementBytes() == 8 ? 1e-4 : 1e-9);
                }
            } else {
                diff =
                        got.rawBits(i) == want.rawBits(i)
                                ? null
                                : "got " + got.getLong(i) + ", expected " + want.getLong(i);
            }
            if (diff != null) {
                return "element " + i + " of " + type + ": " + diff;
            }
        }
        return null;
    }

    private static double tolerance(FloatType ft) {
        return switch (ft.format()) {
            case F16, BF16 -> 2e-2;
            case F32 -> 1e-4;
            case F64 -> 1e-9;
            default -> 0.13; // f8 / f6 / f4: one step of a 2-3 bit mantissa
        };
    }

    private static double complexPart(DenseElementsAttr d, long i, int part) {
        long bits = d.complexPartBits(i, part);
        return d.elementBytes() == 8
                ? Float.intBitsToFloat((int) bits)
                : Double.longBitsToDouble(bits);
    }

    private static String close(double x, double y, double tolerance) {
        if ((Double.isNaN(x) && Double.isNaN(y))
                || x == y
                || Math.abs(x - y) <= tolerance * Math.max(1, Math.abs(y))) {
            return null;
        }
        return "got " + x + ", expected " + y;
    }

    @TestFactory
    Stream<DynamicTest> bundledSamplesAreFound() {
        return Stream.of(
                DynamicTest.dynamicTest(
                        "corpus present",
                        () -> assertTrue(!corpus().isEmpty(), "no testdata program found")));
    }
}

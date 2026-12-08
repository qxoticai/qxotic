package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Interpreter;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Plan §5.4, opt-in ({@code -Dstablehlo.jax.python=…/jota-stablehlo/tools/jax-python.sh}): the
 * exported Qwen3.5 checked by StableHLO itself through a pinned jaxlib. jaxlib deserializes the
 * whole module as a portable artifact (VHLO 1.0.0), parses each entry function's text, compiles it
 * on its own XLA CPU backend and runs it; every output (logits, all states) is compared with the
 * jota interpreter on the same inputs.
 */
@EnabledIfSystemProperty(named = "stablehlo.jax.python", matches = ".+")
class Qwen35JaxlibTest {

    private static final String SCRIPT =
            """
            import json, sys, numpy as np, jax
            from jax.extend import mlir as jm
            from jax._src import xla_bridge as xb
            from jax._src.lib import xla_client as xc
            from jax._src.interpreters import mlir as jmlir
            from jax._src.lib.mlir import ir
            DTYPES = {'i8': np.int8, 'i32': np.int32, 'f16': np.float16, 'f32': np.float32}
            spec = json.load(open(sys.argv[1]))
            with jmlir.make_ir_context():
                jm.deserialize_portable_artifact(open(spec['artifact'], 'rb').read())
            backend = xb.get_backend('cpu')
            for case in spec['cases']:
                with jmlir.make_ir_context():
                    module = ir.Module.parse(open(case['program']).read())
                    exe = backend.compile_and_load(
                        str(module), backend.devices()[:1], xc.CompileOptions())
                args = [jax.device_put(np.fromfile(i['file'], DTYPES[i['dtype']]).reshape(i['shape']))
                        for i in case['inputs']]
                outs = exe.execute(args)
                for o, path in zip(outs, case['outputs']):
                    np.asarray(o).tofile(path)
            print('ok')
            """;

    @ParameterizedTest
    @ValueSource(strings = {"dense", "moe"})
    void jaxlibRunsTheExportedModel(String kind, @TempDir Path dir) throws Exception {
        Qwen35.Configuration c =
                kind.equals("moe") ? Qwen35HloParityTest.moeConfig() : Qwen35HloParityTest.config();
        ExportedModel exported =
                Qwen35HloExporter.export(c, new Qwen35HloExporter.Options(16, 8, 1));
        Map<String, float[]> w =
                Qwen35HloParityTest.weights(exported.manifest().weights(), new Random(42));

        Path artifact = dir.resolve("qwen35.vhlo");
        Files.write(
                artifact,
                PortableArtifact.serialize(exported.program(), StableHloVersion.parse("1.0.0")));

        List<Object> base = new ArrayList<>();
        List<String> inputs = new ArrayList<>();
        int n = 0;
        for (Slot s : exported.manifest().weights()) {
            Tensor t = Hlo.floats(s.type().elementType(), w.get(s.name()), s.type().dims());
            base.add(t);
            inputs.add(input(dir, "in" + n++, t));
        }
        Random r = new Random(9);
        for (Slot s : exported.manifest().state()) {
            // a non-trivial state: random caches and recurrent states, as after earlier calls
            float[] v = new float[Math.toIntExact(s.type().numElements())];
            for (int i = 0; i < v.length; i++) {
                v[i] = (float) (0.3 * r.nextGaussian());
            }
            Tensor t = Hlo.floats(s.type().elementType(), v, s.type().dims());
            base.add(t);
            inputs.add(input(dir, "in" + n++, t));
        }

        List<String> cases = new ArrayList<>();
        List<List<Object>> expected = new ArrayList<>();
        List<List<Path>> actualFiles = new ArrayList<>();
        for (EntryPoint e : exported.manifest().entryPoints()) {
            List<Object> args = new ArrayList<>(base);
            List<String> in = new ArrayList<>(inputs);
            int[] tokens = new int[e.rows()];
            for (int i = 0; i < tokens.length; i++) {
                tokens[i] = (7 * i + 3) % c.vocabularySize();
            }
            Tensor tok = Hlo.i32(tokens, tokens.length);
            Tensor pos = Hlo.i32(e.padded() ? 2 : 6);
            args.add(tok);
            args.add(pos);
            in.add(input(dir, e.function() + "_tokens", tok));
            in.add(input(dir, e.function() + "_pos", pos));
            if (e.padded()) {
                Tensor count = Hlo.i32(5);
                args.add(count);
                in.add(input(dir, e.function() + "_count", count));
            }
            List<Object> out = Interpreter.run(exported.program(), e.function(), args);
            expected.add(out);
            Path program = dir.resolve(e.function() + ".mlir");
            Files.writeString(program, MlirPrinter.print(exported.entryProgram(e.function())));
            List<Path> outFiles = new ArrayList<>();
            List<String> outJson = new ArrayList<>();
            for (int i = 0; i < out.size(); i++) {
                Path f = dir.resolve(e.function() + "_out" + i);
                outFiles.add(f);
                outJson.add(json(f.toString()));
            }
            actualFiles.add(outFiles);
            cases.add(
                    "{\"program\": "
                            + json(program.toString())
                            + ", \"inputs\": ["
                            + String.join(", ", in)
                            + "], \"outputs\": ["
                            + String.join(", ", outJson)
                            + "]}");
        }
        Path spec = dir.resolve("spec.json");
        Files.writeString(
                spec,
                "{\"artifact\": "
                        + json(artifact.toString())
                        + ", \"cases\": ["
                        + String.join(", ", cases)
                        + "]}");
        Path script = dir.resolve("run.py");
        Files.writeString(script, SCRIPT);
        Process p =
                new ProcessBuilder(
                                System.getProperty("stablehlo.jax.python"),
                                script.toString(),
                                spec.toString())
                        .redirectErrorStream(true)
                        .start();
        String log = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, p.waitFor(), log);

        List<EntryPoint> entries = exported.manifest().entryPoints();
        for (int e = 0; e < entries.size(); e++) {
            List<Object> out = expected.get(e);
            for (int i = 0; i < out.size(); i++) {
                Tensor t = (Tensor) out.get(i);
                TensorType type = t.type();
                byte[] bytes = Files.readAllBytes(actualFiles.get(e).get(i));
                float[] want = Hlo.toFloats(t);
                float[] got = Hlo.toFloats(Tensor.of(new DenseElementsAttr(type, bytes, false)));
                String what = kind + " " + entries.get(e).function() + " output " + i;
                System.out.printf(
                        "qwen35 jaxlib %s: max abs err %.2e%n", what, Hlo.maxAbsErr(want, got));
                Hlo.assertClose(want, got, 2e-3, 1e-3);
            }
        }
    }

    private static String input(Path dir, String name, Tensor t) throws Exception {
        DenseElementsAttr d = t.toDense();
        Path f = dir.resolve(name);
        byte[] raw = d.rawData();
        if (d.isSplat()) {
            byte[] full = new byte[Math.toIntExact(d.numElements()) * raw.length];
            for (int i = 0; i < d.numElements(); i++) {
                System.arraycopy(raw, 0, full, i * raw.length, raw.length);
            }
            raw = full;
        }
        Files.write(f, raw);
        String dtype = d.type().elementType().mlir();
        long[] dims = d.type().dims();
        StringBuilder shape = new StringBuilder("[");
        for (int i = 0; i < dims.length; i++) {
            shape.append(i > 0 ? ", " : "").append(dims[i]);
        }
        shape.append("]");
        return "{\"file\": "
                + json(f.toString())
                + ", \"dtype\": \""
                + dtype
                + "\", \"shape\": "
                + shape
                + "}";
    }

    private static String json(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }
}

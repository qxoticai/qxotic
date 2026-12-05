package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jota.stablehlo.attr.NamedAttribute;
import com.qxotic.jota.stablehlo.attr.StringAttr;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Region;
import com.qxotic.jota.stablehlo.op.FuncOp;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** An exported model: the StableHLO program and its {@link ProgramManifest}. */
public record ExportedModel(Program program, ProgramManifest manifest) {

    /**
     * Writes {@code program.mlir} (pretty text) and {@code program.vhlo.bc} (portable artifact for
     * {@code target}) into {@code dir}.
     */
    public void write(Path dir, StableHloVersion target) throws IOException {
        Files.createDirectories(dir);
        Files.writeString(dir.resolve("program.mlir"), MlirPrinter.print(program));
        PortableArtifact.serialize(program, target, dir.resolve("program.vhlo.bc"));
    }

    /**
     * The program reduced to one entry: {@code function} renamed {@code @main} (what PJRT
     * compiles), the private functions kept, the other public functions dropped. Shares the
     * function bodies with {@link #program()}.
     */
    public Program entryProgram(String function) {
        FuncOp entry =
                program.function(function)
                        .orElseThrow(
                                () -> new IllegalArgumentException("no function @" + function));
        Block body = new Block();
        for (Operation op : program.operations()) {
            if (op == entry.operation()) {
                body.addOperation(renamed(op, "main"));
            } else if (!op.name().equals("func.func") || isPrivate(op)) {
                body.addOperation(op);
            }
        }
        return new Program(
                Operation.create(
                        "builtin.module",
                        List.of(),
                        List.of(),
                        program.operation().properties(),
                        program.operation().attributes(),
                        List.of(Region.of(body))));
    }

    private static boolean isPrivate(Operation func) {
        return func.attribute("sym_visibility")
                .map(a -> ((StringAttr) a).value().equals("private"))
                .orElse(false);
    }

    private static Operation renamed(Operation func, String name) {
        List<NamedAttribute> props = new ArrayList<>();
        for (NamedAttribute a : func.properties()) {
            props.add(
                    a.name().equals("sym_name")
                            ? new NamedAttribute("sym_name", new StringAttr(name))
                            : a);
        }
        return Operation.create(
                "func.func", List.of(), List.of(), props, func.attributes(), func.regions());
    }
}

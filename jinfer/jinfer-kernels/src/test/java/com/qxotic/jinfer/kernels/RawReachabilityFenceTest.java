package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.CodeElement;
import java.lang.classfile.CodeModel;
import java.lang.classfile.MethodModel;
import java.lang.classfile.TypeKind;
import java.lang.classfile.instruction.ConstantInstruction;
import java.lang.classfile.instruction.FieldInstruction;
import java.lang.classfile.instruction.InvokeInstruction;
import java.lang.classfile.instruction.LoadInstruction;
import java.lang.constant.MethodTypeDesc;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * Every kernel method that strips a {@code MemoryView} (or {@code DecodeScratch}) down to a {@link
 * Raw} absolute address must keep that operand reachable via {@link
 * java.lang.ref.Reference#reachabilityFence} across the kernel body.
 *
 * <p>Under {@code Segments.GLOBAL_SEGMENT}, the raw accesses reference only the global segment and
 * a {@code long} address, so the GC cannot see the operand's backing {@code Arena.ofAuto()} (which
 * GraalVM native images use for all cross-thread arenas). Without a fence on every raw-extracted
 * operand, GC can unmap backing memory while the kernel is still reading or writing it.
 */
final class RawReachabilityFenceTest {

    private static final String RAW_OWNER = "com/qxotic/jinfer/kernels/Raw";
    private static final String FA_OWNER = "com/qxotic/jinfer/kernels/FlashAttention";
    private static final String SCRATCH_OWNER =
            "com/qxotic/jinfer/kernels/FlashAttention$DecodeScratch";
    private static final String REFERENCE_OWNER = "java/lang/ref/Reference";

    @Test
    void everyMethodExtractingRawFencesAllExtractedOperands() throws IOException {
        Path root =
                Path.of("target", "classes", "com", "qxotic", "jinfer", "kernels").toAbsolutePath();
        assertTrue(Files.isDirectory(root), "compiled classes missing at " + root);

        List<String> offenders = new ArrayList<>();
        int checkedMethods = 0;

        try (Stream<Path> files = Files.list(root)) {
            for (Path file : files.sorted().toList()) {
                String fileName = file.getFileName().toString();
                if (!fileName.endsWith(".class") || fileName.equals("Raw.class")) continue;

                ClassModel cls = ClassFile.of().parse(file);
                String className = cls.thisClass().asInternalName();
                for (MethodModel method : cls.methods()) {
                    String methodName = method.methodName().stringValue();
                    // Factory helpers that return Raw/Src/oRaw to their caller (the caller fences).
                    if (className.equals(FA_OWNER) && methodName.equals("src")) continue;
                    if (className.startsWith(FA_OWNER + "$")) continue;

                    CodeModel code = method.code().orElse(null);
                    if (code == null) continue;

                    List<CodeElement> elements = code.elementList();
                    Set<Integer> rawSlots = new LinkedHashSet<>();
                    Set<Integer> fencedSlots = new LinkedHashSet<>();
                    int rawInvocations = 0;

                    for (int i = 0; i < elements.size(); i++) {
                        if (!(elements.get(i) instanceof InvokeInstruction inv)) continue;
                        String owner = inv.owner().asInternalName();
                        String name = inv.name().stringValue();

                        if (isRawExtraction(owner, name)) {
                            rawInvocations++;
                            int slot = findFirstArgRefSlot(elements, i, inv);
                            if (slot >= 0) rawSlots.add(slot);
                        } else if (owner.equals(REFERENCE_OWNER)
                                && name.equals("reachabilityFence")) {
                            int slot = findFirstArgRefSlot(elements, i, inv);
                            if (slot >= 0) fencedSlots.add(slot);
                        }
                    }

                    if (rawInvocations == 0) continue;
                    checkedMethods++;

                    if (rawSlots.isEmpty()) {
                        if (fencedSlots.isEmpty()) {
                            offenders.add(shortName(className) + "." + methodName + " (no fences)");
                        }
                        continue;
                    }
                    for (int slot : rawSlots) {
                        if (!fencedSlots.contains(slot)) {
                            offenders.add(
                                    shortName(className)
                                            + "."
                                            + methodName
                                            + " (unfenced local slot #"
                                            + slot
                                            + ")");
                        }
                    }
                }
            }
        }

        assertTrue(
                checkedMethods >= 30,
                "expected at least 30 Raw-extracting kernel methods, found " + checkedMethods);
        assertTrue(
                offenders.isEmpty(),
                () ->
                        "kernel methods extracting Raw(GLOBAL_SEGMENT, long) without fencing every"
                                + " operand via Reference.reachabilityFence: "
                                + offenders);
    }

    private static boolean isRawExtraction(String owner, String name) {
        if (owner.equals(RAW_OWNER) && (name.equals("f32") || name.equals("of"))) return true;
        if (owner.equals(FA_OWNER) && name.equals("src")) return true;
        return owner.equals(SCRATCH_OWNER) && name.equals("oRaw");
    }

    /**
     * Walks backwards from {@code invokeIdx}, tracking operand stack depth until reaching the
     * instruction that pushed the first argument (or receiver, for instance invokes) of {@code
     * inv}. Handles arbitrary middle-argument expressions like {@code Raw.of(src, src.dataType(),
     * "src")} or {@code Raw.of(src, DataType.FP16, "src")}.
     */
    private static int findFirstArgRefSlot(
            List<CodeElement> elements, int invokeIdx, InvokeInstruction inv) {
        boolean isStatic = inv.opcode().name().equals("INVOKESTATIC");
        int depth = inv.typeSymbol().parameterCount() + (isStatic ? 0 : 1);
        for (int j = invokeIdx - 1; j >= 0 && depth > 0; j--) {
            CodeElement el = elements.get(j);
            if (el instanceof LoadInstruction load) {
                if (depth == 1) {
                    return load.typeKind() == TypeKind.REFERENCE ? load.slot() : -1;
                }
                depth--;
            } else if (el instanceof ConstantInstruction) {
                depth--;
            } else if (el instanceof FieldInstruction field) {
                String op = field.opcode().name();
                if (op.equals("GETSTATIC")) depth--;
                else if (op.equals("GETFIELD")) {
                    // pops receiver, pushes value -> net 0
                } else return -1;
            } else if (el instanceof InvokeInstruction nested) {
                MethodTypeDesc desc = nested.typeSymbol();
                int pops =
                        desc.parameterCount()
                                + (nested.opcode().name().equals("INVOKESTATIC") ? 0 : 1);
                int pushes = desc.returnType().descriptorString().equals("V") ? 0 : 1;
                depth = depth - pushes + pops;
            }
        }
        return -1;
    }

    private static String shortName(String internalName) {
        int slash = internalName.lastIndexOf('/');
        return slash >= 0 ? internalName.substring(slash + 1) : internalName;
    }
}

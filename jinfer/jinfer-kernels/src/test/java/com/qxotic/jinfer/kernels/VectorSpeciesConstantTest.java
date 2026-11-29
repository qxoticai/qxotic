package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Segments;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import jdk.incubator.vector.VectorSpecies;
import org.junit.jupiter.api.Test;

/**
 * A vector species must reach a kernel as a build-time constant ({@link Segments#F_SPECIES}), never
 * as a method parameter or a second kernel-class static.
 *
 * <p>A species that arrives as an argument is constant only while the JIT inlines the method. The
 * moment an unrelated caller makes the kernel hot enough to compile standalone, every {@code
 * FloatVector.broadcast(sp, ...)} in it de-intrinsifies into an allocating {@code
 * FloatSpecies.broadcastBits}, the vectors stop being scalar-replaced, and the loop silently
 * collapses. Measured on FlashAttention's pv tiles: one 512x512 image encode went from 11 MB and
 * 1.07 s to 162 GB and 5.3 s once a language-model prefill shared the same leaves - on Graal, and
 * always on C2. Performance that depends on an inlining decision another caller can spoil is not
 * performance, so this is a structural law and not a benchmark.
 */
final class VectorSpeciesConstantTest {

    @Test
    void kernelsUseTheCanonicalSpeciesConstant() {
        List<Class<?>> kernels = kernelClasses();
        assertFalse(
                kernels.isEmpty(),
                "found no kernel classes to check - this law must not pass vacuously");

        List<String> offenders = new ArrayList<>();
        for (Class<?> kernel : kernels) {
            for (Constructor<?> ctor : kernel.getDeclaredConstructors()) {
                for (Class<?> parameter : ctor.getParameterTypes()) {
                    if (VectorSpecies.class.isAssignableFrom(parameter)) {
                        offenders.add(kernel.getSimpleName() + ".<init>");
                    }
                }
            }
            for (Method method : kernel.getDeclaredMethods()) {
                for (Class<?> parameter : method.getParameterTypes()) {
                    if (VectorSpecies.class.isAssignableFrom(parameter)) {
                        offenders.add(kernel.getSimpleName() + "." + method.getName());
                    }
                }
            }
            for (Field field : kernel.getDeclaredFields()) {
                if (VectorSpecies.class.isAssignableFrom(field.getType())) {
                    offenders.add(kernel.getSimpleName() + "." + field.getName());
                }
            }
        }
        assertTrue(
                offenders.isEmpty(),
                () ->
                        "these kernels copy or take a VectorSpecies, so their vector ops"
                                + " de-intrinsify whenever the JIT compiles them standalone - read"
                                + " Segments.F_SPECIES in the body instead: "
                                + offenders);
    }

    @Test
    void runTimeInitializedNativeImageClassesExistAndHoldNoBuildTimeConstants() throws Exception {
        List<String> runTimeClasses =
                runTimeInitializedClasses(
                        "META-INF/native-image/com.qxotic/jinfer-kernels/native-image.properties");
        assertFalse(runTimeClasses.isEmpty(), "expected run-time-initialized classes");
        assertFalse(
                runTimeClasses.contains(FlashAttention.class.getName()),
                "FlashAttention must stay build-time-initialized (keep only its scratch holder"
                        + " run-time-initialized)");
        for (String name : runTimeClasses) {
            Class<?> cls =
                    Class.forName(name, false, VectorSpeciesConstantTest.class.getClassLoader());
            for (Field field : cls.getDeclaredFields()) {
                assertFalse(
                        VectorSpecies.class.isAssignableFrom(field.getType()),
                        () ->
                                "run-time-initialized class "
                                        + name
                                        + " must not hold VectorSpecies field "
                                        + field.getName());
                assertFalse(
                        field.getName().contains("NATIVE_IMAGE"),
                        () ->
                                "run-time-initialized class "
                                        + name
                                        + " must not hold build-time flag "
                                        + field.getName()
                                        + " - read Segments.IN_NATIVE_IMAGE instead");
            }
        }
        List<String> coreRunTime =
                runTimeInitializedClasses(
                        "META-INF/native-image/com.qxotic/jinfer-core/native-image.properties");
        assertFalse(
                coreRunTime.contains(Segments.class.getName()),
                "Segments must stay build-time-initialized so F_SPECIES and IN_NATIVE_IMAGE fold");
    }

    private static List<String> runTimeInitializedClasses(String resource) throws IOException {
        try (InputStream in =
                VectorSpeciesConstantTest.class.getClassLoader().getResourceAsStream(resource)) {
            assertTrue(in != null, "missing native-image resource: " + resource);
            Properties props = new Properties();
            props.load(in);
            String args = props.getProperty("Args", "");
            List<String> classes = new ArrayList<>();
            for (String token : args.split("\\s+")) {
                if (!token.startsWith("--initialize-at-run-time=")) continue;
                String list = token.substring("--initialize-at-run-time=".length());
                for (String entry : list.split(",")) {
                    String name = entry.strip();
                    if (!name.isEmpty()) classes.add(name);
                }
            }
            return classes;
        }
    }

    private static final Pattern ANONYMOUS_CLASS = Pattern.compile(".*\\$\\d+\\.class$");

    /**
     * Every kernel class (including named inner classes) in this package, auto-discovered off build
     * output.
     */
    private static List<Class<?>> kernelClasses() {
        Path root =
                classesRoot().resolve("com").resolve("qxotic").resolve("jinfer").resolve("kernels");
        if (!Files.isDirectory(root)) return List.of();
        List<Class<?>> classes = new ArrayList<>();
        try (Stream<Path> files = Files.list(root)) {
            for (Path file : files.sorted().toList()) {
                String name = file.getFileName().toString();
                if (!name.endsWith(".class") || ANONYMOUS_CLASS.matcher(name).matches()) continue;
                try {
                    classes.add(
                            Class.forName(
                                    "com.qxotic.jinfer.kernels."
                                            + name.substring(0, name.length() - ".class".length()),
                                    false,
                                    VectorSpeciesConstantTest.class.getClassLoader()));
                } catch (ClassNotFoundException | NoClassDefFoundError skip) {
                    // backend-gated class absent from this classpath
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return classes;
    }

    private static Path classesRoot() {
        try {
            Path location =
                    Path.of(
                            FlashAttention.class
                                    .getProtectionDomain()
                                    .getCodeSource()
                                    .getLocation()
                                    .toURI());
            if (Files.isDirectory(location)) return location;
        } catch (URISyntaxException | NullPointerException ignored) {
            // fall back to Maven's standard classes directory
        }
        return Path.of("target", "classes").toAbsolutePath();
    }
}

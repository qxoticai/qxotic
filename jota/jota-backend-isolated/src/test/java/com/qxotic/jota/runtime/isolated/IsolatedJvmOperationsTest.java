package com.qxotic.jota.runtime.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

/** Working directory, environment and log files of the child. */
@Timeout(value = 90, unit = TimeUnit.SECONDS)
class IsolatedJvmOperationsTest {

    @TempDir Path logs;

    private static String ask(IsolatedJvm jvm, String method, String name) {
        return Wire.reader(jvm.invoke("system", method, Wire.writer().string(name).toByteArray()))
                .string();
    }

    @Test
    void theChildRunsInTheParentsWorkingDirectoryWithItsEnvironment() {
        try (IsolatedJvm jvm =
                IsolatedJvm.start(
                        IsolatedJvmTest.testConfig()
                                .environment("JOTA_ISOLATED_TEST_VAR", "gpu-1")
                                .build())) {
            assertEquals(System.getProperty("user.dir"), ask(jvm, "property", "user.dir"));
            assertEquals("gpu-1", ask(jvm, "env", "JOTA_ISOLATED_TEST_VAR"));
            // the parent's environment is inherited
            String path = System.getenv("PATH");
            if (path != null) {
                assertEquals(path, ask(jvm, "env", "PATH"));
            }
        }
    }

    @Test
    void anExplicitChildDirectoryIsUsed(@TempDir Path dir) throws Exception {
        try (IsolatedJvm jvm =
                IsolatedJvm.start(IsolatedJvmTest.testConfig().childDirectory(dir).build())) {
            assertEquals(dir.toRealPath(), Path.of(ask(jvm, "property", "user.dir")).toRealPath());
        }
    }

    @Test
    void eachStartLogsToItsOwnFilesNamedByTheCrashReport() throws Exception {
        IsolationConfig config = IsolatedJvmTest.testConfig().logDirectory(logs).build();
        IsolatedJvm first = IsolatedJvm.start(config);
        IsolatedCrashException crash =
                assertThrows(
                        IsolatedCrashException.class,
                        () -> first.invoke("system", "halt", Wire.writer().i32(3).toByteArray()));
        IsolatedCrashException.CrashReport report = crash.report();
        Path err = report.stderrFile().orElseThrow();
        Path out = report.stdoutFile().orElseThrow();
        assertEquals(logs, err.getParent());
        assertTrue(Files.exists(err) && Files.exists(out));
        assertTrue(crash.getMessage().contains(err.toString()), crash.getMessage());
        // the private work directory held only the socket: gone with the child
        first.terminated().join();
        assertFalse(Files.exists(first.workDirectory()));

        try (IsolatedJvm second = IsolatedJvm.start(config)) {
            second.invoke("system", "ping", null);
        }
        // the restart did not overwrite the crashed child's logs
        assertTrue(Files.exists(err));
        assertEquals(2, count("child-", ".err"));
    }

    @Test
    void theFatalErrorLogGoesToTheLogDirectory() {
        IsolatedJvm jvm =
                IsolatedJvm.start(IsolatedJvmTest.testConfig().logDirectory(logs).build());
        IsolatedCrashException crash =
                assertThrows(
                        IsolatedCrashException.class, () -> jvm.invoke("system", "segv", null));
        Path hsErr = crash.report().hsErrFile().orElseThrow();
        assertEquals(logs, hsErr.getParent());
    }

    @Test
    void oldLogsAreRotated() throws Exception {
        IsolationConfig config =
                IsolatedJvmTest.testConfig().logDirectory(logs).maxLogFiles(2).build();
        for (int i = 0; i < 4; i++) {
            try (IsolatedJvm jvm = IsolatedJvm.start(config)) {
                jvm.invoke("system", "ping", null);
            }
        }
        assertEquals(2, count("child-", ".out"));
        assertEquals(2, count("child-", ".err"));
        for (int i = 0; i < 3; i++) {
            Files.writeString(logs.resolve("hs_err_pid" + (100 + i) + ".log"), "#");
            Files.setLastModifiedTime(
                    logs.resolve("hs_err_pid" + (100 + i) + ".log"),
                    java.nio.file.attribute.FileTime.fromMillis(1000L * (i + 1)));
        }
        IsolatedJvm.rotateLogs(logs, 2);
        assertEquals(List.of("hs_err_pid101.log", "hs_err_pid102.log"), list("hs_err_pid", ".log"));
    }

    @Test
    void aWorkDirectoryTooLongForASocketStillWorks(@TempDir Path base) throws Exception {
        Path deep = base.resolve("a-directory-name-long-enough-".repeat(4));
        assertFalse(IsolatedJvm.fitsSocketPath(deep.resolve("s.sock")));
        try (IsolatedJvm jvm =
                IsolatedJvm.start(IsolatedJvmTest.testConfig().workDirectory(deep).build())) {
            jvm.invoke("system", "ping", null);
            assertEquals(deep, jvm.workDirectory());
        }
    }

    @Test
    void aChildThatFailsToStartReportsItsStderr() {
        IsolatedCrashException e =
                assertThrows(
                        IsolatedCrashException.class,
                        () ->
                                IsolatedJvm.start(
                                        IsolatedJvmTest.testConfig()
                                                .logDirectory(logs)
                                                .mainClass("no.such.MainClass")
                                                .build()));
        assertTrue(e.report().stderrTail().contains("no.such.MainClass"), e.getMessage());
        assertTrue(e.report().stderrFile().isPresent());
    }

    private long count(String prefix, String suffix) throws Exception {
        return list(prefix, suffix).size();
    }

    private List<String> list(String prefix, String suffix) throws Exception {
        try (Stream<Path> files = Files.list(logs)) {
            return files.map(p -> p.getFileName().toString())
                    .filter(n -> n.startsWith(prefix) && n.endsWith(suffix))
                    .sorted()
                    .toList();
        }
    }
}

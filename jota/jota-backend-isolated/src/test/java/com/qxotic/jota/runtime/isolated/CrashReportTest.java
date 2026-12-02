package com.qxotic.jota.runtime.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.isolated.IsolatedCrashException.CrashReport;
import java.util.Optional;
import org.junit.jupiter.api.Test;

class CrashReportTest {

    private static Optional<String> unix(int code) {
        return CrashReport.decodeExitCode(code, false);
    }

    private static Optional<String> windows(int code) {
        return CrashReport.decodeExitCode(code, true);
    }

    @Test
    void unixExitCodesNameTheSignal() {
        assertEquals("SIGSEGV", unix(139).orElseThrow());
        assertEquals("SIGABRT", unix(134).orElseThrow());
        assertEquals("SIGKILL", unix(137).orElseThrow());
        assertEquals("signal 10", unix(138).orElseThrow());
        assertTrue(unix(1).isEmpty());
        assertTrue(unix(0).isEmpty());
        assertTrue(unix(255).isEmpty());
    }

    @Test
    void windowsExitCodesNameTheNtStatus() {
        // as Process.exitValue() returns them: negative ints
        assertEquals("0xC0000005 EXCEPTION_ACCESS_VIOLATION", windows(-1073741819).orElseThrow());
        assertEquals("0xC00000FD EXCEPTION_STACK_OVERFLOW", windows(0xC00000FD).orElseThrow());
        assertEquals(
                "0xC0000409 STATUS_STACK_BUFFER_OVERRUN (fail fast)",
                windows(0xC0000409).orElseThrow());
        assertEquals("0xC0001234 NTSTATUS", windows(0xC0001234).orElseThrow());
        assertEquals("abort()", windows(3).orElseThrow());
        assertTrue(windows(1).isEmpty());
        assertTrue(windows(139).isEmpty()); // no signals on Windows
    }
}

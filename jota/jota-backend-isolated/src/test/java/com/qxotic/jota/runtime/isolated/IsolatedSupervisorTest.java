package com.qxotic.jota.runtime.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.time.Duration;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@Timeout(value = 90, unit = TimeUnit.SECONDS)
class IsolatedSupervisorTest {

    private static void crash(IsolatedJvm jvm) {
        assertThrows(
                IsolatedCrashException.class,
                () -> jvm.invoke("system", "halt", Wire.writer().i32(9).toByteArray()));
    }

    @Test
    void restartsAfterACrashAndReplaysStartHooks() {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedJvmTest.testConfig().build(), 3, Duration.ofMinutes(1))) {
            AtomicInteger hookRuns = new AtomicInteger();
            // a "recipe": state every new child must have, e.g. a loaded model
            supervisor.onStart(
                    jvm -> {
                        hookRuns.incrementAndGet();
                        jvm.invoke("test", "increment", null);
                    });
            IsolatedJvm first = supervisor.get();
            assertEquals(1, hookRuns.get());
            assertEquals(2, Wire.reader(supervisor.invoke("test", "increment", null)).i64());

            crash(first);

            IsolatedJvm second = supervisor.get();
            assertNotEquals(first.pid(), second.pid());
            assertEquals(2, hookRuns.get());
            assertEquals(2, supervisor.starts());
            // state was replayed by the hook, not carried over
            assertEquals(2, Wire.reader(supervisor.invoke("test", "increment", null)).i64());
        }
    }

    @Test
    void givesUpAfterTooManyCrashes() {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedJvmTest.testConfig().build(), 1, Duration.ofMinutes(1))) {
            IsolatedJvm first = supervisor.get();
            crash(first);
            IsolatedJvm second = supervisor.get();
            crash(second); // one restart allowed
            supervisor.health(); // accounts the crash now (it is also done by a callback)
            // only the last crash keeps its logs
            assertFalse(java.nio.file.Files.exists(first.workDirectory()));
            assertTrue(java.nio.file.Files.exists(second.workDirectory().resolve("child.err")));
            IsolatedException e = assertThrows(IsolatedException.class, supervisor::get);
            assertEquals(IsolatedException.class, e.getClass());
            assertTrue(e.getMessage().contains("giving up"), e.getMessage());
            assertTrue(e.getCause() instanceof IsolatedCrashException, () -> e.toString());
            assertThrows(IsolatedException.class, supervisor::get); // stays open
            IsolatedSupervisor.Health health = supervisor.health();
            assertEquals(IsolatedSupervisor.State.GAVE_UP, health.state());
            assertEquals(2, health.crashes());
            assertEquals(2, health.starts());
        }
    }

    @Test
    void healthCountsStartsAndCrashesButNotCleanCloses() {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedJvmTest.testConfig().build(), 5, Duration.ofMinutes(1))) {
            IsolatedSupervisor.Health idle = supervisor.health();
            assertEquals(IsolatedSupervisor.State.IDLE, idle.state());
            assertEquals(-1, idle.pid());
            assertEquals(0, idle.starts());

            IsolatedJvm first = supervisor.get();
            IsolatedSupervisor.Health running = supervisor.health();
            assertEquals(IsolatedSupervisor.State.RUNNING, running.state());
            assertEquals(first.pid(), running.pid());
            assertTrue(running.uptime().isPresent());
            assertNull(running.lastCrash());

            crash(first);
            // counted when the child dies, before anyone asks for a new one
            IsolatedSupervisor.Health down = supervisor.health();
            assertEquals(IsolatedSupervisor.State.DOWN, down.state());
            assertEquals(1, down.crashes());
            assertEquals(1, down.recentCrashes());
            assertTrue(down.lastCrash() instanceof IsolatedCrashException);
            assertTrue(down.toString().contains("crashes 1"), down.toString());

            // a child closed by its user is restarted but is not a crash
            supervisor.get().close();
            IsolatedJvm third = supervisor.get();
            IsolatedSupervisor.Health health = supervisor.health();
            assertEquals(IsolatedSupervisor.State.RUNNING, health.state());
            assertEquals(third.pid(), health.pid());
            assertEquals(3, health.starts());
            assertEquals(1, health.crashes());
            assertEquals(0, health.startFailures());
        }
    }

    @Test
    void aFailingStartHookIsAStartFailureNotACrash() {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedJvmTest.testConfig().build(), 0, Duration.ofMinutes(1))) {
            AtomicInteger runs = new AtomicInteger();
            supervisor.onStart(
                    jvm -> {
                        if (runs.incrementAndGet() == 1) {
                            throw new IllegalStateException("model not found");
                        }
                    });
            assertThrows(IsolatedException.class, supervisor::get);
            // maxRestarts 0 would give up on a crash: a hook failure must not trip it
            IsolatedJvm jvm = supervisor.get();
            IsolatedSupervisor.Health health = supervisor.health();
            assertEquals(IsolatedSupervisor.State.RUNNING, health.state());
            assertEquals(jvm.pid(), health.pid());
            assertEquals(1, health.startFailures());
            assertEquals(0, health.crashes());
        }
    }

    /** Waits until the supervisor reports a ready spare, and returns its pid. */
    private static long awaitSpare(IsolatedSupervisor supervisor, long notPid) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
        while (System.nanoTime() < deadline) {
            long pid = supervisor.health().sparePid();
            if (pid >= 0 && pid != notPid) {
                return pid;
            }
            Thread.sleep(50);
        }
        throw new AssertionError("no warm spare: " + supervisor.health());
    }

    @Test
    void aWarmSpareTakesOverAfterACrashWithItsStateReplayed() throws Exception {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                                IsolatedJvmTest.testConfig().build(), 3, Duration.ofMinutes(1))
                        .enableWarmSpare()) {
            AtomicInteger hookRuns = new AtomicInteger();
            supervisor.onStart(
                    jvm -> {
                        hookRuns.incrementAndGet();
                        jvm.invoke("test", "increment", null); // e.g. load the model
                    });
            IsolatedJvm first = supervisor.get();
            long sparePid = awaitSpare(supervisor, -1);
            assertNotEquals(first.pid(), sparePid);
            assertEquals(2, hookRuns.get(), "hooks ran on the spare before it is needed");
            assertEquals(2, supervisor.starts());

            crash(first);
            IsolatedJvm second = supervisor.get();
            assertEquals(sparePid, second.pid(), "the spare took over");
            assertEquals(2, hookRuns.get(), "no hook on the critical path");
            // its state was prepared by the hook: the next increment gives 2
            assertEquals(2, Wire.reader(supervisor.invoke("test", "increment", null)).i64());

            // and a new spare is prepared for the next crash
            long next = awaitSpare(supervisor, sparePid);
            assertNotEquals(second.pid(), next);
            IsolatedSupervisor.Health health = supervisor.health();
            assertEquals(1, health.crashes());
            assertEquals(3, health.starts());
            assertTrue(health.toString().contains("spare pid " + next), health.toString());
        }
    }

    @Test
    void closingTheSupervisorStopsTheSpare() throws Exception {
        long sparePid;
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                                IsolatedJvmTest.testConfig().build(), 3, Duration.ofMinutes(1))
                        .enableWarmSpare()) {
            supervisor.get();
            sparePid = awaitSpare(supervisor, -1);
        }
        ProcessHandle spare = ProcessHandle.of(sparePid).orElse(null);
        if (spare != null) {
            spare.onExit().get(30, TimeUnit.SECONDS);
        }
    }

    @Test
    void aHookAddedLaterIsReplayedOnANewSpare() throws Exception {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                                IsolatedJvmTest.testConfig().build(), 3, Duration.ofMinutes(1))
                        .enableWarmSpare()) {
            IsolatedJvm first = supervisor.get();
            long oldSpare = awaitSpare(supervisor, -1);
            AtomicInteger late = new AtomicInteger();
            supervisor.onStart(jvm -> late.incrementAndGet());
            assertEquals(1, late.get()); // the current child
            long newSpare = awaitSpare(supervisor, oldSpare);
            assertEquals(2, late.get()); // the replacement spare
            crash(first);
            assertEquals(newSpare, supervisor.get().pid());
        }
    }
}

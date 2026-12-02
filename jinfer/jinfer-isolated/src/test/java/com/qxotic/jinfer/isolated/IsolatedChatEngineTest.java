package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.chat.Channel;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jota.runtime.isolated.IsolatedCrashException;
import com.qxotic.jota.runtime.isolated.IsolatedException;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@Timeout(120)
class IsolatedChatEngineTest {

    private static IsolatedChatEngine shared;

    @BeforeAll
    static void start() {
        shared = IsolatedChatEngine.open(spec(Map.of()));
    }

    @AfterAll
    static void stop() {
        if (shared != null) shared.close();
    }

    private static LoadSpec spec(Map<String, String> options) {
        return LoadSpec.of("test-model").withFactory(TestEngineFactory.class, options);
    }

    private static ChatEngine.Request request(int maxOutputTokens) {
        return ChatEngine.Request.builder(List.of(Message.user("hello")), Sampling.GREEDY)
                .maxOutputTokens(maxOutputTokens)
                .build();
    }

    @Test
    void completesInTheChildAndStreamsDeltasOnTheCallingThread() {
        StringBuilder streamed = new StringBuilder();
        Thread caller = Thread.currentThread();
        AtomicBoolean elsewhere = new AtomicBoolean();
        ChatEngine.Completion completion =
                shared.complete(
                        request(12),
                        ChatEngine.ReplySink.of(
                                delta -> {
                                    if (Thread.currentThread() != caller) elsewhere.set(true);
                                    assertSame(Channel.CONTENT, delta.channel());
                                    streamed.append(delta.text());
                                }));
        assertFalse(completion.cancelled());
        assertEquals("x".repeat(12), completion.reply().text());
        assertEquals(completion.reply().text(), streamed.toString());
        assertEquals(12, completion.result().completionTokens());
        assertTrue(completion.promptTokens() > 0);
        assertFalse(elsewhere.get(), "deltas must reach the sink on the calling thread");
        assertEquals("test-model", shared.modelName());
        assertEquals(0.7f, shared.samplingDefaults().temperature());
        assertEquals(40, shared.samplingDefaults().topK());
    }

    @Test
    void aCancelEndsTheGenerationAndReturnsTheCancelledCompletion() {
        try (IsolatedChatEngine slow = IsolatedChatEngine.open(spec(Map.of("tokenMillis", "5")))) {
            AtomicInteger deltas = new AtomicInteger();
            ChatEngine.Completion completion =
                    slow.complete(
                            request(10_000),
                            new ChatEngine.ReplySink() {
                                @Override
                                public void on(ChatEngine.Delta delta) {
                                    deltas.incrementAndGet();
                                }

                                @Override
                                public boolean cancelled() {
                                    return deltas.get() >= 3;
                                }
                            });
            assertTrue(completion.cancelled());
            assertTrue(deltas.get() < 1000, "deltas " + deltas.get());
            // the engine is still usable
            assertEquals("xx", slow.complete(request(2)).reply().text());
        }
    }

    @Test
    void aThrowingSinkFailsTheCallAndLeavesTheEngineUsable() {
        IllegalStateException e =
                assertThrows(
                        IllegalStateException.class,
                        () ->
                                shared.complete(
                                        request(50),
                                        ChatEngine.ReplySink.of(
                                                delta -> {
                                                    throw new IllegalStateException("sink");
                                                })));
        assertEquals("sink", e.getMessage());
        assertEquals("xxx", shared.complete(request(3)).reply().text());
    }

    @Test
    void aCrashFailsTheGenerationInFlightAndTheNextCallReloadsTheModel() {
        try (IsolatedChatEngine engine =
                IsolatedChatEngine.open(
                        spec(Map.of("tokenMillis", "5")),
                        IsolationConfig.defaults(),
                        3,
                        Duration.ofMinutes(5))) {
            long pid = engine.health().pid();
            AtomicBoolean killed = new AtomicBoolean();
            IsolatedCrashException crash =
                    assertThrows(
                            IsolatedCrashException.class,
                            () ->
                                    engine.complete(
                                            request(10_000),
                                            ChatEngine.ReplySink.of(
                                                    delta -> {
                                                        if (killed.compareAndSet(false, true)) {
                                                            ProcessHandle.of(pid)
                                                                    .orElseThrow()
                                                                    .destroyForcibly();
                                                        }
                                                    })));
            assertTrue(crash.getMessage().contains(String.valueOf(pid)), crash.getMessage());

            // restarted, model loaded again by the start hook
            assertEquals("xxxx", engine.complete(request(4)).reply().text());
            IsolatedSupervisor.Health health = engine.health();
            assertEquals(2, health.starts());
            assertEquals(1, health.crashes());
            assertTrue(health.pid() != pid);
        }
    }

    @Test
    void aFailingLoadFailsTheOpenAndStopsTheChild() {
        IsolatedException e =
                assertThrows(
                        IsolatedException.class,
                        () -> IsolatedChatEngine.open(spec(Map.of("fail", "on purpose"))));
        Throwable cause = e.getCause();
        assertInstanceOf(IsolatedException.class, cause);
        assertTrue(cause.getMessage().contains("load refused: on purpose"), cause.getMessage());
    }

    @Test
    void enginesOverASharedSupervisorUnloadOnClose() {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedChatEngine.childConfig(IsolationConfig.defaults()),
                        1,
                        Duration.ofMinutes(1))) {
            IsolatedChatEngine a = new IsolatedChatEngine(supervisor, spec(Map.of()));
            IsolatedChatEngine b = new IsolatedChatEngine(supervisor, spec(Map.of()));
            assertEquals("x", a.complete(request(1)).reply().text());
            a.close();
            IllegalStateException closed =
                    assertThrows(IllegalStateException.class, () -> a.complete(request(1)));
            assertTrue(closed.getMessage().contains("closed"));
            assertEquals("xx", b.complete(request(2)).reply().text());
            b.close();
            assertEquals(1, supervisor.health().starts());
        }
    }
}

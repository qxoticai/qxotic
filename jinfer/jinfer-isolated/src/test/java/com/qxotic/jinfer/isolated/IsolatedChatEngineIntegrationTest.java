package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jota.runtime.isolated.IsolatedCrashException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * A real GGUF chat model in the child. Run with {@code mvn verify -Dsurefire.excludedGroups=
 * -Dgroups=integration -Djinfer.isolated.test.model=/path/model.gguf}; skipped without the
 * property.
 */
@Tag("integration")
class IsolatedChatEngineIntegrationTest {

    private static Path model() {
        String path = System.getProperty("jinfer.isolated.test.model");
        assumeTrue(
                path != null && Files.isRegularFile(Path.of(path)),
                "no -Djinfer.isolated.test.model");
        return Path.of(path);
    }

    private static ChatEngine.Request ask(List<Message> messages, int tokens) {
        return ChatEngine.Request.builder(messages, Sampling.GREEDY)
                .maxOutputTokens(tokens)
                .build();
    }

    @Test
    void answersContinuesFromItsSessionAndSurvivesAKilledChild() {
        try (IsolatedChatEngine engine = IsolatedChatEngine.open(LoadSpec.of(model()))) {
            List<Message> first = List.of(Message.user("Name three primary colors, one line."));
            StringBuilder streamed = new StringBuilder();
            ChatEngine.Completion c =
                    engine.complete(
                            ask(first, 24),
                            ChatEngine.ReplySink.of(d -> streamed.append(d.text())));
            assertFalse(c.cancelled());
            assertFalse(c.reply().text().isBlank());
            assertTrue(streamed.length() > 0);

            // the reply's Verbatim record comes back: the child's retained session serves it
            ChatEngine.Completion next =
                    engine.complete(
                            ask(
                                    List.of(
                                            first.get(0),
                                            c.reply(),
                                            Message.user("And one secondary color?")),
                                    8));
            assertEquals(PromptCache.Tier.SESSION, next.tier());
            assertTrue(next.restoredTokens() > 0);

            long pid = engine.health().pid();
            AtomicBoolean killed = new AtomicBoolean();
            assertThrows(
                    IsolatedCrashException.class,
                    () ->
                            engine.complete(
                                    ask(List.of(Message.user("Count from 1 to 200.")), 400),
                                    ChatEngine.ReplySink.of(
                                            d -> {
                                                if (killed.compareAndSet(false, true)) {
                                                    ProcessHandle.of(pid)
                                                            .orElseThrow()
                                                            .destroyForcibly();
                                                }
                                            })));

            // restarted and reloaded; the session died with the child
            ChatEngine.Completion again = engine.complete(ask(first, 24));
            assertFalse(again.reply().text().isBlank());
            assertEquals(PromptCache.Tier.FRESH, again.tier());
            assertEquals(2, engine.health().starts());
            assertEquals(1, engine.health().crashes());
        }
    }
}

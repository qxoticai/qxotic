package com.qxotic.jinfer.spring.ai;

import com.qxotic.jinfer.testkit.TestModels;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.condition.EnabledIf;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.test.chat.client.advisor.AbstractToolCallingAdvisorIT;

/** Spring AI's advisor-level tool battery against {@link JinferChatModel} on Qwen 4 (Q4_K_M). */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@EnabledIf("com.qxotic.jinfer.spring.ai.Qwen4ToolCallingAdvisorIT#modelAvailable")
class Qwen4ToolCallingAdvisorIT extends AbstractToolCallingAdvisorIT {

    static final String REF = "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf";

    static boolean modelAvailable() {
        return TestModels.find(REF).isPresent();
    }

    private static JinferChatModel model;

    @BeforeAll
    static void load() {
        model =
                JinferChatModel.builder()
                        .modelPath(TestModels.require(REF))
                        .contextCapacity(8192)
                        .options(
                                JinferChatOptions.builder().maxTokens(512).temperature(0.0).build())
                        .build();
    }

    @AfterAll
    static void unload() {
        if (model != null) model.close();
    }

    @Override
    protected ChatModel getChatModel() {
        return model;
    }
}

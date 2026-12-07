package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.output.TokenUsage;
import dev.langchain4j.service.common.AbstractAiServiceIT;
import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.condition.EnabledIf;

/**
 * The langchain4j AiServices compliance kit against {@link JinferChatModel} on Qwen 4 (Q4_K_M),
 * thinking off.
 */
@Tag("integration")
@EnabledIf("com.qxotic.jinfer.langchain4j.Qwen4AiServiceIT#modelAvailable")
class Qwen4AiServiceIT extends AbstractAiServiceIT {

    static final String REF = "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf";

    static boolean modelAvailable() {
        return TestModels.find(REF).isPresent();
    }

    private static JinferChatModel model;

    @AfterAll
    void unload() {
        if (model != null) model.close();
    }

    static JinferChatModel shared() {
        if (model == null) {
            model =
                    JinferChatModel.builder()
                            .modelPath(TestModels.require(REF))
                            .contextCapacity(8192)
                            .maxOutputTokens(1024)
                            .temperature(0.0)
                            .seed(7L)
                            .build();
        }
        return model;
    }

    @Override
    protected List<ChatModel> models() {
        return List.of(TckShield.chat(shared()));
    }

    @Override
    protected Class<? extends TokenUsage> tokenUsageType(ChatModel chatModel) {
        return JinferTokenUsage.class;
    }
}

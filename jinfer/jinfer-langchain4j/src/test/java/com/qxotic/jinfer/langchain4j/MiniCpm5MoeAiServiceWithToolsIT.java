package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.service.common.AbstractAiServiceWithToolsIT;
import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.condition.EnabledIf;

/**
 * The langchain4j tools battery through AiServices ({@code AbstractAiServiceWithToolsIT}: POJO
 * parameters, nested POJOs, enums, lists, map parameters) against JinferChatModel on MiniCPM5 MoE:
 * argument typing on the high-level API, over the XML call codec {@code MiniCpm5MoeToolIT} drives
 * at the wire level.
 */
@Tag("integration")
@EnabledIf("com.qxotic.jinfer.langchain4j.MiniCpm5MoeAiServiceWithToolsIT#modelAvailable")
class MiniCpm5MoeAiServiceWithToolsIT extends AbstractAiServiceWithToolsIT {

    static final String REF = MiniCpm5MoeAiServiceIT.REF;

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
}

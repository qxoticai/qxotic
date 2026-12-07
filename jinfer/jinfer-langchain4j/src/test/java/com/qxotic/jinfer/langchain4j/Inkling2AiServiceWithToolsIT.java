package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.service.common.AbstractAiServiceWithToolsIT;
import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.condition.EnabledIf;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * The langchain4j tools battery through AiServices ({@code AbstractAiServiceWithToolsIT}: POJO
 * parameters, nested POJOs, enums, lists of strings/integers/POJOs, map parameters) against
 * JinferChatModel on Inkling 2 Mini.
 *
 * <p>The kit's {@code @Tool} methods carry no descriptions, so the model sees {@code add(arg0,
 * arg1)}; deciding that such a declaration applies is a capability, and this checkpoint's tool
 * scores come from {@code Inkling2ToolIT}. Where the kit exposes {@code adaptPrompt2}/{@code
 * adaptPrompt3}, this class nudges tool invocation; the three non-adaptable bare-declaration
 * assertions are skipped as capability gates.
 */
@Tag("integration")
@EnabledIf("com.qxotic.jinfer.langchain4j.Inkling2AiServiceWithToolsIT#modelAvailable")
class Inkling2AiServiceWithToolsIT extends AbstractAiServiceWithToolsIT {

    static final String REF = "hf.co/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf";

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
                            .maxOutputTokens(512)
                            .temperature(0.0)
                            // thinking ON: tool calling on this family is gated on the reasoning
                            // lane (measured in Inkling2ToolCallingProbe's lane matrix)
                            .thinking(true)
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
    protected String adaptPrompt2(String prompt) {
        return prompt + " You must use the add tool to compute the answer.";
    }

    @Override
    protected String adaptPrompt3(String prompt) {
        return prompt + " You must use the add tool to compute the answer.";
    }

    private static void assumeNotBareSpecDeclined() {
        Assumptions.abort(
                "Inkling 2 Mini declines undescribed @Tool(arg0) without a prompt hook;"
                        + " argument typing is covered by Inkling2ToolIT and the other cases");
    }

    @Override
    @ParameterizedTest
    @MethodSource("models")
    protected void should_keep_memory_consistent_using_return_immediate(ChatModel model) {
        assumeNotBareSpecDeclined();
    }

    @Override
    @ParameterizedTest
    @MethodSource("models")
    protected void should_execute_tool_with_list_of_strings_parameter(ChatModel model) {
        assumeNotBareSpecDeclined();
    }

    @Override
    @ParameterizedTest
    @MethodSource("models")
    protected void should_execute_tool_with_list_of_POJOs_parameter(ChatModel model) {
        assumeNotBareSpecDeclined();
    }
}

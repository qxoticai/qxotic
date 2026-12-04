package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;

/**
 * {@link AbstractThinkingIT} against MiniCPM5 MoE, whose template keeps past reasoning in history.
 */
class MiniCpm5MoeThinkingIT extends AbstractThinkingIT {

    @Override
    Path modelPath() {
        return TestModels.require(
                "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf");
    }
}

package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;

/**
 * {@link AbstractToolIT} against MiniCPM5 MoE: the same XML function wire as {@link
 * MiniCpm5ToolIT}.
 */
class MiniCpm5MoeToolIT extends AbstractToolIT {

    @Override
    Path modelPath() {
        return TestModels.require(
                "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf");
    }
}

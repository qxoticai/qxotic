package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;

/** {@link AbstractConstraintIT} against MiniCPM5 MoE (optional think span, then content). */
class MiniCpm5MoeConstraintIT extends AbstractConstraintIT {

    @Override
    Path modelPath() {
        return TestModels.require(
                "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf");
    }
}

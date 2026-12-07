package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;

/** {@link AbstractConstraintIT} against Qwen 4 (Q4_K_M). */
class Qwen4ConstraintIT extends AbstractConstraintIT {

    @Override
    Path modelPath() {
        return TestModels.require(
                "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf");
    }
}

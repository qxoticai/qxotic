package com.qxotic.jinfer.langchain4j;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;

/** {@link AbstractMediaIT} against Qwen 4 (Q4_K_M) with its mmproj attached. */
class Qwen4MediaIT extends AbstractMediaIT {

    @Override
    Path modelPath() {
        return TestModels.require(
                "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf");
    }

    @Override
    Path mediaCompanion() {
        return TestModels.require(
                "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/mmproj-Qwen4-35B-A3B-BF16.gguf");
    }
}

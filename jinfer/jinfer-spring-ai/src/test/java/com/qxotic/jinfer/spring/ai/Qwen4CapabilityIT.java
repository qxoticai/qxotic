package com.qxotic.jinfer.spring.ai;

/** Spring AI capability contract against Qwen 4 (Q4_K_M). */
class Qwen4CapabilityIT extends AbstractCapabilityIT {

    @Override
    String modelRef() {
        return "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf";
    }
}

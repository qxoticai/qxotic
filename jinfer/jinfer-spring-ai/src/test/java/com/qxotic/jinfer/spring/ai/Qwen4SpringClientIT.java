package com.qxotic.jinfer.spring.ai;

/**
 * Spring AI {@code ChatClient} application shapes (fluent API, structured output, streaming with
 * usage, advisor-chain tools, memory) against Qwen 4 (Q4_K_M).
 */
class Qwen4SpringClientIT extends AbstractSpringClientIT {

    @Override
    String modelRef() {
        return "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/Qwen4-35B-A3B-Q4_K_M.gguf";
    }

    @Override
    int maxTokens() {
        return 512; // Qwen 4 reasons by default: room for the span and the answer
    }
}

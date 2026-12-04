package com.qxotic.jinfer.spring.ai;

/** {@link AbstractSpringClientIT} against MiniCPM5 MoE, which reasons by default. */
class MiniCpm5MoeSpringClientIT extends AbstractSpringClientIT {

    @Override
    String modelRef() {
        return "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf";
    }

    @Override
    int maxTokens() {
        return 1024;
    }
}

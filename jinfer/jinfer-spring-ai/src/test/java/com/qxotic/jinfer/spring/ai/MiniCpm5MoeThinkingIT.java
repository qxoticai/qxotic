package com.qxotic.jinfer.spring.ai;

/** {@link MiniCpm5ThinkingIT} against MiniCPM5 MoE. */
class MiniCpm5MoeThinkingIT extends MiniCpm5ThinkingIT {

    @Override
    String modelRef() {
        return "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf";
    }
}

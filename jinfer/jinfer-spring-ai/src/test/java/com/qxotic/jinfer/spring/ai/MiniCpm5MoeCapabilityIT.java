package com.qxotic.jinfer.spring.ai;

/** {@link AbstractCapabilityIT} against MiniCPM5 MoE (XML call payloads, prompt-opened think). */
class MiniCpm5MoeCapabilityIT extends AbstractCapabilityIT {

    @Override
    String modelRef() {
        return "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf";
    }
}

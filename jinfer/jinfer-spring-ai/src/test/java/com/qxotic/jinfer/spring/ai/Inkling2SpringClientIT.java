package com.qxotic.jinfer.spring.ai;

/** {@link AbstractSpringClientIT} against Inkling 2 Mini. */
class Inkling2SpringClientIT extends AbstractSpringClientIT {

    @Override
    String modelRef() {
        return "hf.co/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf";
    }
}

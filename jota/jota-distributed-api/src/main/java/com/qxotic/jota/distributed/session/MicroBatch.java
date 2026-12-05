package com.qxotic.jota.distributed.session;

/**
 * One chunk of a sequence sent through the pipeline.
 *
 * @param startPos position of the first row in the sequence
 * @param tokens rows of the chunk
 * @param outputs rows that must come back (the last {@code outputs} rows of the chunk)
 */
public record MicroBatch(int startPos, int tokens, int outputs) {

    public MicroBatch {
        if (startPos < 0 || tokens <= 0 || outputs < 0 || outputs > tokens) {
            throw new IllegalArgumentException(
                    "bad micro-batch startPos="
                            + startPos
                            + " tokens="
                            + tokens
                            + " outputs="
                            + outputs);
        }
    }
}

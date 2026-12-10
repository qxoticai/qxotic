package com.qxotic.toknroll.gguf;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Specials;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.Tokenizer;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class MetaspacePrependSchemeTest {

    private static final int IM_START = 256;
    private static final int IM_END = 257;
    private static final int METASPACE_ID = 258;
    private static final int A_ID = 259;
    private static final int B_ID = 260;
    private static final int U_A_ID = 261;
    private static final int U_B_ID = 262;
    private static final int AB_ID = 263;
    private static final int U_AB_ID = 264;

    private static GGUF spmGguf(Boolean addSpacePrefix, String prependScheme) {
        List<String> tokens = new ArrayList<>();
        List<Float> scores = new ArrayList<>();
        List<Integer> types = new ArrayList<>();
        for (int b = 0; b < 256; b++) {
            tokens.add(String.format("<0x%02X>", b));
            scores.add(0f);
            types.add(StandardTokenType.BYTE.getId());
        }
        add(tokens, scores, types, "<|im_start|>", -1000f, StandardTokenType.CONTROL);
        add(tokens, scores, types, "<|im_end|>", -1000f, StandardTokenType.CONTROL);
        add(tokens, scores, types, "▁", 1f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "a", 1f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "b", 1f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "▁a", 5f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "▁b", 5f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "ab", 10f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "▁ab", 15f, StandardTokenType.NORMAL);

        Builder b =
                Builder.newBuilder()
                        .putString(GGUFMetadataKeys.MODEL, "llama")
                        .putString(GGUFMetadataKeys.PRE, "default")
                        .putArrayOfString(GGUFMetadataKeys.TOKENS, tokens.toArray(String[]::new))
                        .putArrayOfFloat(GGUFMetadataKeys.SCORES, toFloatArray(scores))
                        .putArrayOfInteger(
                                GGUFMetadataKeys.TOKEN_TYPE,
                                types.stream().mapToInt(Integer::intValue).toArray());
        if (addSpacePrefix != null) {
            b.putBoolean(GGUFMetadataKeys.ADD_SPACE_PREFIX, addSpacePrefix);
        }
        if (prependScheme != null) {
            b.putString(GGUFMetadataKeys.METASPACE_PREPEND_SCHEME, prependScheme);
        }
        return b.build();
    }

    private static void add(
            List<String> tokens,
            List<Float> scores,
            List<Integer> types,
            String token,
            float score,
            StandardTokenType type) {
        tokens.add(token);
        scores.add(score);
        types.add(type.getId());
    }

    private static float[] toFloatArray(List<Float> list) {
        float[] out = new float[list.size()];
        for (int i = 0; i < list.size(); i++) out[i] = list.get(i);
        return out;
    }

    private static Tokenizer load(Boolean addSpacePrefix, String prependScheme) {
        return GGUFTokenizerLoader.createBuilderWithBuiltins()
                .build()
                .fromGGUF(spmGguf(addSpacePrefix, prependScheme));
    }

    @Test
    void firstPrependsOnlyAtStartOfTextAndTrimsOnDecode() {
        Tokenizer tok = load(true, "first");
        Specials specials = Specials.of(tok);

        assertArrayEquals(new int[] {U_AB_ID, U_B_ID}, tok.encodeToArray("ab b"));
        assertArrayEquals(new int[] {U_AB_ID}, tok.encodeToArray(" ab"));
        assertArrayEquals(
                new int[] {IM_START, AB_ID, U_B_ID, IM_END},
                specials.encode(tok, "<|im_start|>ab b<|im_end|>").toArray());
        assertArrayEquals(
                new int[] {U_A_ID, IM_START, B_ID},
                specials.encode(tok, "a<|im_start|>b").toArray());
        assertEquals("ab b", tok.decode(IntSequence.of(U_AB_ID, U_B_ID)));
        assertEquals(
                "<|im_start|>ab b<|im_end|>",
                tok.decode(IntSequence.of(IM_START, AB_ID, U_B_ID, IM_END)));
    }

    @Test
    void neverAndDisabledSpacePrefixDoNotPrependOrStrip() {
        for (Tokenizer tok :
                List.of(load(true, "never"), load(false, "first"), load(false, null))) {
            Specials specials = Specials.of(tok);
            assertArrayEquals(new int[] {AB_ID, U_B_ID}, tok.encodeToArray("ab b"));
            assertArrayEquals(new int[] {U_AB_ID}, tok.encodeToArray(" ab"));
            assertArrayEquals(
                    new int[] {IM_START, AB_ID, IM_END},
                    specials.encode(tok, "<|im_start|>ab<|im_end|>").toArray());
        }
        Tokenizer never = load(true, "never");
        assertEquals(" ab b", never.decode(IntSequence.of(U_AB_ID, U_B_ID)));
    }

    @Test
    void alwaysAndAbsentDefaultKeepLeadingMetaspaceAfterSpecials() {
        for (Tokenizer tok : List.of(load(true, "always"), load(null, null))) {
            Specials specials = Specials.of(tok);
            assertArrayEquals(new int[] {U_AB_ID, U_B_ID}, tok.encodeToArray("ab b"));
            assertArrayEquals(new int[] {METASPACE_ID, U_AB_ID}, tok.encodeToArray(" ab"));
            assertArrayEquals(
                    new int[] {IM_START, U_AB_ID, IM_END},
                    specials.encode(tok, "<|im_start|>ab<|im_end|>").toArray());
        }
    }

    @Test
    void rejectsUnknownPrependScheme() {
        assertThrows(IllegalArgumentException.class, () -> load(true, "sometimes"));
    }
}

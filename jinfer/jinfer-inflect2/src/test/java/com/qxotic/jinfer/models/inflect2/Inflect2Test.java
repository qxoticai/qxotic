package com.qxotic.jinfer.models.inflect2;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Phonemizer;
import com.qxotic.jinfer.SpeechOptions;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.models.inflect2.frontend.TextNormalizer;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The frontend checks run everywhere; the model checks resolve their GGUF through {@link
 * TestModels} and SKIP when it is absent - {@code scripts/download-models.sh --only Inflect}
 * fetches it.
 */
class Inflect2Test {

    private static final String REF = "hf.co/remixerdec/Inflect-Nano-v2-GGUF:Q8_0";

    // ── frontend (no weights) ─────────────────────────────────────────────

    /** Symbol ids for IPA text, straight off the table - the test's own tiny phonemizer. */
    static int[] ids(String ipa) {
        return ipa.codePoints()
                .map(cp -> Inflect2.SYMBOLS.indexOf(Character.toString(cp)))
                .toArray();
    }

    @Test
    void symbolTableMatchesTheModelVocabulary() {
        assertEquals(178, Inflect2.SYMBOLS.size(), "the embedding table has 178 rows");
        assertEquals("_", Inflect2.SYMBOLS.get(0), "slot 0 is the pad");
        assertTrue(Inflect2.SYMBOLS.indexOf(" ") > 0, "the word separator is a symbol of its own");
        assertTrue(Inflect2.SYMBOLS.indexOf("a") > 0, "letters are in the table");
        assertEquals(-1, Inflect2.SYMBOLS.indexOf("#"), "not every code point is a symbol");
    }

    @Test
    void samplePriorIgnoresTrailingEntriesInPooledRepeatsArray() {
        Inflect2.Configuration cfg =
                new Inflect2.Configuration(
                        4,
                        2,
                        4,
                        4,
                        1,
                        1,
                        3,
                        24_000,
                        4,
                        new int[] {3},
                        new int[] {1},
                        new int[] {2},
                        new int[] {4});
        Inflect2 model = new Inflect2(cfg, null, 0, 0L);
        try (Arena arena = Arena.ofShared();
                Inflect2.State state = model.newState(MemoryAllocators.ofArena(arena))) {
            // stats for 2 tokens: [mean0, mean1, logStd0, logStd1] per token (2 * 2 * 2 = 8 floats)
            MemoryView<MemorySegment> stats = state.take(8);
            Views.copyFromArray(
                    stats, 0, new float[] {1f, 2f, 0f, 0f, 10f, 20f, 0f, 0f}, 0, 8, "stats");
            // Simulate a pooled repeats array from a longer prior utterance (length 6 > tokenCount
            // 2)
            int[] pooledRepeats = new int[] {1, 1, 99, 99, 99, 99};
            // frames=3: token 1 is the last real token and must cover remaining frames [1..3)
            MemoryView<MemorySegment> prior =
                    model.samplePrior(state, stats, pooledRepeats, 2, 3, 0f, 42L);
            assertArrayEquals(
                    new float[] {1f, 2f, 10f, 20f, 10f, 20f},
                    Views.toFloatArray(prior, "prior"),
                    1e-6f);
        }
    }

    @Test
    void dequantizeCachesVocoderTapsAcrossCalls() {
        Inflect2.Configuration cfg =
                new Inflect2.Configuration(
                        4,
                        2,
                        4,
                        4,
                        1,
                        1,
                        3,
                        24_000,
                        4,
                        new int[] {3},
                        new int[] {1},
                        new int[] {2},
                        new int[] {4});
        Inflect2 model = new Inflect2(cfg, null, 0, 0L);
        try (Arena arena = Arena.ofShared();
                Inflect2.State state = model.newState(MemoryAllocators.ofArena(arena))) {
            var mem = MemoryAllocators.ofArena(arena);
            float[] raw = {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f};
            var w = Views.fromFloatArray(mem, raw);
            var conv = new Inflect2.Conv(w, null, 2, 2, 2, false);
            float[] first = model.dequantize(state, conv);
            assertSame(first, model.dequantize(state, conv));
            assertArrayEquals(raw, first, 0f);
            float[] firstT = model.dequantizeTransposed(state, conv);
            assertSame(firstT, model.dequantizeTransposed(state, conv));
            assertArrayEquals(new float[] {1f, 5f, 2f, 6f, 3f, 7f, 4f, 8f}, firstT, 0f);
        }
    }

    @Test
    void tokensAreBlankInterspersed() {
        int[] tokens = InflectTTS.blankIntersperse(ids("ab"));
        // blank, a, blank, b, blank
        assertEquals(5, tokens.length);
        assertEquals(0, tokens[0]);
        assertEquals(Inflect2.SYMBOLS.indexOf("a"), tokens[1]);
        assertEquals(0, tokens[2]);
        assertEquals(Inflect2.SYMBOLS.indexOf("b"), tokens[3]);
        assertEquals(0, tokens[4]);
    }

    @Test
    void normalizerSpeaksNumbersAndAbbreviations() {
        assertAll(
                () -> assertEquals("three", TextNormalizer.normalize("3")),
                () -> assertEquals("twenty one", TextNormalizer.normalize("21")),
                () -> assertEquals("one thousand nine", TextNormalizer.normalize("1009")),
                () -> assertEquals("third", TextNormalizer.normalize("3rd")),
                () ->
                        assertEquals(
                                "five dollars and fifty cents", TextNormalizer.normalize("$5.50")),
                () -> assertEquals("doctor Smith", TextNormalizer.normalize("Dr. Smith")),
                () -> assertEquals("ay bee see", TextNormalizer.normalize("ABC")),
                () -> assertEquals("pie torch", TextNormalizer.normalize("PyTorch")));
    }

    @Test
    void normalizerSpellsNumbersTooBigForAnInt() {
        // these used to throw NumberFormatException and fail the whole utterance
        assertEquals(
                "two zero one two three four five six seven eight nine",
                TextNormalizer.normalize("20123456789"));
        assertTrue(
                TextNormalizer.normalize("Call 20123456789 now.").startsWith("Call two zero one"));
        assertTrue(
                TextNormalizer.normalize("$99999999999.99")
                        .endsWith("dollars and ninety nine cents"));
    }

    @Test
    void normalizerSaysAcronymsAndDottedAcronymsDifferently() {
        // a dotted acronym keeps bare letters (the phonemizer names a lone letter itself)
        assertEquals("U S A", TextNormalizer.normalize("U.S.A."));
        assertEquals("ay bee see", TextNormalizer.normalize("ABC"));
    }

    @Test
    void normalizerAppliesUserOverridesFirst() {
        assertEquals("pie torch two", TextNormalizer.normalize("PyTorch 2", Map.of()).trim());
        assertEquals("torchy", TextNormalizer.normalize("PyTorch", Map.of("PyTorch", "torchy")));
    }

    @Test
    void textSplitsIntoSentences() {
        assertEquals(
                List.of("Hello world.", "How are you?"),
                InflectTTS.split("Hello world.  How are you?"));
        // The model renders a chunk's last phoneme only when a mark closes it: unterminated,
        // the waveform stops at full level mid-word ("one two three four five" loses "five",
        // "Hello, GraalVM" loses the "em"). Text that ends without punctuation is ordinary,
        // so the frontend supplies the stop rather than clipping the word.
        assertEquals(List.of("No punctuation here."), InflectTTS.split("No punctuation here"));
        assertEquals(List.of("Already asked?"), InflectTTS.split("Already asked?"));
        assertEquals(List.of("\"Quoted.\""), InflectTTS.split("\"Quoted.\""));
    }

    @Test
    void everyChunkOfALongSentenceCanBeFinished() {
        // the same clipping hits each interior join, where it sounds like a swallowed word
        String sentence = "word ".repeat(120).trim();
        List<String> chunks = InflectTTS.split(sentence);
        assertTrue(chunks.size() > 1, "a 600-char sentence must be split");
        for (int i = 0; i < chunks.size(); i++) {
            String chunk = chunks.get(i);
            assertTrue(chunk.length() <= 280, "chunk over the model limit: " + chunk.length());
            // a full stop only at the end; an interior cut is mid-sentence and rests on a comma
            assertEquals(i == chunks.size() - 1 ? '.' : ',', chunk.charAt(chunk.length() - 1));
        }
    }

    @Test
    void anAbbreviationDoesNotEndASentence() {
        // the utterance is normalized before it is chunked: "Dr." is "doctor" by the time the
        // sentence split runs, so the title and the name stay in one breath
        assertEquals(
                List.of("doctor Smith is here.", "Fine."),
                InflectTTS.chunks("Dr. Smith is here. Fine.", Map.of()));
    }

    @Test
    void overlongSentenceBreaksAtAClause() {
        String sentence = "word ".repeat(40) + ", and " + "more ".repeat(40) + ".";
        List<String> chunks = InflectTTS.split(sentence);
        assertTrue(chunks.size() > 1, "a 400-char sentence must be split");
        for (String chunk : chunks)
            assertTrue(chunk.length() <= 280, "chunk over the model limit: " + chunk.length());
    }

    // ── model ─────────────────────────────────────────────────────────────

    /** "həloʊ wɜːld", blank-interspersed. */
    private static final int[] HELLO = InflectTTS.blankIntersperse(ids("həloʊ wɜːld"));

    private static Inflect2 model() throws IOException {
        return Inflect2.load(TestModels.require(REF), Arena.ofAuto());
    }

    /** One state per call: these tests are about the model, not about state reuse. */
    private static Media.Audio synthesize(
            Inflect2 model, int[] tokens, float lengthScale, float variation, long seed) {
        try (Inflect2.State state = model.newState()) {
            return model.synthesize(state, tokens, lengthScale, variation, seed);
        }
    }

    @Test
    @Tag("integration")
    void synthesizesPlausibleAudio() throws IOException {
        Inflect2 model = model();
        var audio = synthesize(model, HELLO, 1f, 0f, 1234);
        assertEquals(model.sampleRate(), audio.sampleRate());
        assertEquals(1, audio.channels());
        float[] pcm = audio.pcm();
        assertTrue(pcm.length > model.sampleRate() / 10, "at least 100ms of audio: " + pcm.length);
        float peak = 0;
        for (float sample : pcm) {
            assertTrue(Float.isFinite(sample), "non-finite sample");
            peak = Math.max(peak, Math.abs(sample));
        }
        assertTrue(peak > 0.01f && peak <= 1f, "peak out of range: " + peak);
    }

    @Test
    @Tag("integration")
    void lengthScaleStretchesTheWaveform() throws IOException {
        Inflect2 model = model();
        int fast = synthesize(model, HELLO, 1f, 0f, 1234).pcm().length;
        int slow = synthesize(model, HELLO, 1.5f, 0f, 1234).pcm().length;
        assertTrue(slow > fast, "lengthScale 1.5 must produce more samples than 1.0");
    }

    /**
     * Same tokens and seed twice. A tolerance, not equality, because the FIRST call in a JVM runs
     * partly interpreted and the Vector API accumulates differently there than once compiled -
     * measured convergence is at pass 2, and the divergence is ~1 LSB. Warm both passes and this
     * would be bit-exact.
     */
    @Test
    @Tag("integration")
    void repeatedSynthesisAgrees() throws IOException {
        Inflect2 model = model();
        float[] first = synthesize(model, HELLO, 1f, 0f, 1234).pcm();
        float[] second = synthesize(model, HELLO, 1f, 0f, 1234).pcm();
        assertEquals(first.length, second.length);
        double worst = 0;
        for (int i = 0; i < first.length; i++)
            worst = Math.max(worst, Math.abs(first[i] - second[i]));
        assertTrue(worst < 1e-3, "same seed diverged by " + worst);
    }

    @Test
    @Tag("integration")
    void seedChangesTheNoiseRealization() throws IOException {
        Inflect2 model = model();
        float[] one = synthesize(model, HELLO, 1f, 0.667f, 1).pcm();
        float[] two = synthesize(model, HELLO, 1f, 0.667f, 2).pcm();
        boolean differs = false;
        for (int i = 0; i < Math.min(one.length, two.length) && !differs; i++)
            differs = Math.abs(one[i] - two[i]) > 1e-3;
        assertTrue(differs, "a different seed must give different audio");
    }

    @Test
    @Tag("integration")
    void rejectsUnusableArguments() throws IOException {
        Inflect2 model = model();
        assertAll(
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, new int[0], 1f, 0f, 1),
                                "empty tokens"),
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, new int[] {999}, 1f, 0f, 1),
                                "token outside the vocabulary"),
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, HELLO, 0f, 0f, 1),
                                "zero lengthScale"),
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, HELLO, Float.NaN, 0f, 1),
                                "NaN lengthScale"),
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, HELLO, 1f, -1f, 1),
                                "negative variation"),
                () ->
                        assertThrows(
                                IllegalArgumentException.class,
                                () -> synthesize(model, HELLO, 1f, 1.01f, 1),
                                "variation above one"));
    }

    /**
     * The law: for one prepared chunk, the low-level door and the text door are the same samples.
     */
    @Test
    @Tag("integration")
    void phonemizeThenSynthesizeIsSpeak() throws IOException {
        InflectTTS tts = InflectTTS.load(TestModels.require(REF), Arena.ofAuto());
        String chunk = "Hello, world."; // normalized, one sentence, terminated: what speak feeds
        int[] phonemes = tts.phonemizer().phonemize(chunk);
        assertTrue(phonemes.length > 5, "the front end produced ids: " + phonemes.length);
        try (Inflect2.State state = tts.newState()) {
            // bit-stable only once the JIT has settled; a cold pass differs by an ulp
            for (int warm = 0; warm < 4; warm++)
                tts.synthesize(state, phonemes, SpeechOptions.NONE);
            Media.Audio low = tts.synthesize(state, phonemes, SpeechOptions.NONE);
            Media.Audio high = tts.speak(state, chunk, SpeechOptions.NONE);
            assertArrayEquals(low.pcm(), high.pcm());

            int[] outOfRange = {Inflect2.SYMBOLS.size()};
            assertThrows(
                    IllegalArgumentException.class,
                    () -> tts.synthesize(state, outOfRange, SpeechOptions.NONE));
            assertThrows(
                    IllegalArgumentException.class,
                    () -> tts.speak(state, "  ", SpeechOptions.NONE),
                    "blank text");
        }
        Phonemizer mine = text -> ids("həloʊ");
        assertSame(
                mine, tts.phonemizer(mine).phonemizer(), "a re-wrap is what phonemizer() returns");
    }

    @Test
    @Tag("integration")
    void textWithNoPhonemesIsRefusedByName() throws IOException {
        InflectTTS tts =
                InflectTTS.load(TestModels.require(REF), Arena.ofAuto())
                        .phonemizer(text -> new int[0]);
        try (Inflect2.State state = tts.newState()) {
            var e =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> tts.speak(state, "Hello. World.", SpeechOptions.NONE));
            assertEquals("text produced no supported phonemes", e.getMessage());
        }
    }

    @Test
    void aPhonemeRunPastTheLimitIsCutAtSpacesAndClosedWithCommas() {
        List<int[]> pieces = InflectTTS.pieces(ids("ab cd ef gh"), 5);
        assertEquals(2, pieces.size());
        assertArrayEquals(ids("ab cd,"), pieces.get(0), "the last space inside the limit");
        assertArrayEquals(ids("ef gh"), pieces.get(1), "the rest, the cutting space dropped");

        pieces = InflectTTS.pieces(ids("abcdefg"), 3);
        assertEquals(3, pieces.size(), "no space: hard cuts");
        assertArrayEquals(ids("abc,"), pieces.get(0));
        assertArrayEquals(ids("def,"), pieces.get(1));
        assertArrayEquals(ids("g"), pieces.get(2));

        pieces = InflectTTS.pieces(ids("ab cd"), 5);
        assertEquals(1, pieces.size(), "under the limit: untouched");
        assertArrayEquals(ids("ab cd"), pieces.get(0));
        assertTrue(InflectTTS.pieces(new int[0], 5).isEmpty(), "nothing to say, no piece");
    }

    @Test
    @Tag("integration")
    void aRunOfHexIsSpokenNotRefused() throws IOException {
        // 280 characters of hex are 1649 phonemes once every letter is spelled: cut on the text
        // alone the chunk needs 6937 frames at speed 1, over the model's ceiling, twice that at
        // half speed
        InflectTTS tts = InflectTTS.load(TestModels.require(REF), Arena.ofAuto());
        try (Inflect2.State state = tts.newState()) {
            String hex = "3f9a2c7be14d6058".repeat(19);
            Media.Audio audio = tts.speak(state, hex, SpeechOptions.speed(0.5));
            assertTrue(audio.pcm().length > 24000 * 60, "a minute of hex at least");
        }
    }

    @Test
    @Tag("integration")
    void aRunOfIdentifiersIsSpokenNotRefused() throws IOException {
        // 277 raw characters, 1174 once every digit is a word: chunked on the raw text the
        // whole run was one chunk and the model refused it over the frame ceiling, with no
        // audio at all for the sentences before it
        InflectTTS tts = InflectTTS.load(TestModels.require(REF), Arena.ofAuto());
        try (Inflect2.State state = tts.newState()) {
            String text = "Your reference number is " + "4829173650 ".repeat(23);
            Media.Audio audio = tts.speak(state, text.strip(), SpeechOptions.NONE);
            assertTrue(audio.pcm().length > 24000 * 30, "half a minute of digits at least");
        }
    }
}

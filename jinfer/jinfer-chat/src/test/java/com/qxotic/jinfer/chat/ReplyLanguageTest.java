package com.qxotic.jinfer.chat;

import static com.qxotic.jinfer.chat.ReplyLanguage.alt;
import static com.qxotic.jinfer.chat.ReplyLanguage.bytes;
import static com.qxotic.jinfer.chat.ReplyLanguage.call;
import static com.qxotic.jinfer.chat.ReplyLanguage.content;
import static com.qxotic.jinfer.chat.ReplyLanguage.free;
import static com.qxotic.jinfer.chat.ReplyLanguage.gbnf;
import static com.qxotic.jinfer.chat.ReplyLanguage.mark;
import static com.qxotic.jinfer.chat.ReplyLanguage.markId;
import static com.qxotic.jinfer.chat.ReplyLanguage.opt;
import static com.qxotic.jinfer.chat.ReplyLanguage.rep;
import static com.qxotic.jinfer.chat.ReplyLanguage.seq;
import static com.qxotic.jinfer.chat.ReplyLanguage.think;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.ReplyLanguage.Node;
import com.qxotic.jinfer.chat.ReplyLanguage.Selection;
import com.qxotic.jinfer.chat.ReplyLanguage.Walk;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.TokenType;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The region-tagged {@link ReplyLanguage.Walk} over synthetic families: one definition drives
 * parsing (the {@link ReplyParser} contract), constraining ({@code maskLogits} phases) and forcing
 * ({@code forcedPrefix}). The laws pinned here are the design's: the control rule ends the reply on
 * any unexpected control token (language-pinned NORMAL ids included), free holes stream unmasked
 * while authored scaffold never surfaces, calls are atomic with verbatim payload ids, same-opener
 * regions disambiguate through candidacy, close-less regions exit on payload acceptance, and every
 * structural ambiguity throws at build time.
 */
public final class ReplyLanguageTest {

    // ids 0..7: specials (<eot> decodes to NO bytes, like a real vocabulary's specials).
    // 8, 9: the halves of a split UTF-8 code point.  10+: single chars.
    static final String[] SPECIALS = {
        "<think>", "</think>", "<call>", "</call>", "<end>", "<odd>", "[ARGS]", "<eot>"
    };
    static final String CHARS = "abxy{}\":1,()f2[] \n";
    static final int THINK = 0, END_THINK = 1, CALL = 2, END_CALL = 3, END = 4, ODD = 5, ARGS = 6;
    static final int EOT = 7; // an empty-byte special: a grammar admits it wherever it accepts
    static final int HALF_1 = 8, HALF_2 = 9; // 0xC3, 0xA9: e-acute split across tokens
    static final int DOUBLE_SPACE = SPECIALS.length + 2 + CHARS.length();

    static int ch(char c) {
        int at = CHARS.indexOf(c);
        if (at < 0) throw new IllegalArgumentException("no token for " + c);
        return SPECIALS.length + 2 + at;
    }

    static final Tokenizer TOK = new FakeTokenizer();

    /** One call named f, arguments = the raw captured payload - the per-tool parser shape. */
    static final Function<String, List<Content.ToolCall>> ONE =
            text -> List.of(new Content.ToolCall("", "get_weather", Map.of("raw", text.strip())));

    /** The synthetic family: think? content call* end - the eight-of-nine shape. */
    static Node family() {
        return seq(
                opt(think(mark("<think>"), free(), mark("</think>"))),
                content(free()),
                rep(weatherCall(), 0, -1),
                mark("<end>"));
    }

    static Node weatherCall() {
        return call(
                ONE,
                mark("<call>"),
                bytes("{"),
                gbnf("root ::= \"\\\"a\\\":\" (\"1\" | \"1,1\")"),
                bytes("}"),
                mark("</call>"));
    }

    static int[] toks(String chars) {
        int[] out = new int[chars.length()];
        for (int i = 0; i < chars.length(); i++) out[i] = ch(chars.charAt(i));
        return out;
    }

    record Step(String fragment, boolean reasoning) {}

    static List<Step> run(Walk w, int... tokens) {
        List<Step> steps = new ArrayList<>();
        for (int t : tokens) {
            ReplyParser.Fragment f = w.feed(t);
            if (!f.text().isEmpty()) steps.add(new Step(f.text(), w.reasoning()));
        }
        return steps;
    }

    static boolean[] admitted(Walk w) {
        int n = TOK.vocabulary().size();
        MemoryView<MemorySegment> logits =
                Views.allocateF32(MemoryAllocators.ofArena(Arena.ofAuto()), n);
        w.maskLogits(logits);
        float[] values = Views.toFloatArray(logits, "logits");
        boolean[] ok = new boolean[n];
        for (int i = 0; i < n; i++) ok[i] = values[i] == 0f;
        return ok;
    }

    static Node statedHole() {
        return seq(
                opt(think(mark("<think>"), free(), mark("</think>"))),
                content(gbnf("root ::= \"{\\\"a\\\":1}\"")),
                opt(mark("<end>")));
    }

    /**
     * A free hole with a declared closer masks the END-TURN id alone: emitting it there abandons a
     * constrained reply mid-region - the E2E escape both structure fixes missed (EOS inside the
     * think span under a stated format: reasoning streamed, then no document). Other controls stay
     * admitted; they cut by the control rule as they always did - masking every control measurably
     * perturbed the reasoning distribution (empty-but-legal documents on LFM2).
     */
    @Test
    void aThinkHoleUnderAStatedFormatMasksTheEndTurnAlone() {
        Walk w = Selection.of(statedHole(), TOK).walk();
        w.sampler(Sampler.ARGMAX, ODD); // binds ODD as the end-turn id
        run(w, THINK, ch('a'));
        boolean[] ok = admitted(w);
        assertTrue(ok[ch('x')], "plain reasoning tokens stay free");
        assertTrue(ok[END_THINK], "the closer stays open");
        assertFalse(ok[ODD], "the end-turn id cannot abandon the reply mid-think");
        assertTrue(ok[END], "other controls stay admitted - they cut, as they always did");
        assertTrue(ok[CALL], "masking is surgical: only the abandonment token is taken away");
    }

    /**
     * After a stated format completes, only its terminator and the end of turn are admissible: any
     * other special would be cut by the control rule, but only after being sampled and fed to the
     * reply parser, where a call opener opened a span that surfaced as visible text (LFM2.5).
     */
    @Test
    void aCompletedStatedFormatAdmitsOnlyTheTerminatorAndTheEndTurn() {
        Walk w = Selection.of(statedHole(), TOK).walk();
        w.sampler(Sampler.ARGMAX, END); // binds <end> as the end-turn id
        run(w, toks("{\"a\":1}"));
        assertTrue(w.accepted(), "the grammar is complete");
        boolean[] ok = admitted(w);
        assertTrue(ok[END], "the terminator / end of turn");
        assertFalse(ok[CALL], "a call opener has no place after a finished document");
        assertFalse(ok[ODD], "nor any other special");
        assertFalse(ok[THINK], "nor a think opener");
        assertFalse(ok[ch('x')], "nor plain text");
        assertFalse(w.ended());
    }

    @Test
    void nullableRepeatTerminatesAndPaddedLogitsMaskTailWithoutAioob() {
        // Repeat(nullable, 0, -1) creates a SPLIT cycle that must terminate in closure computation
        Node cyclic = seq(rep(opt(mark("<odd>")), 0, -1), mark("<end>"));
        Walk w = Selection.of(cyclic, TOK).walk();
        // Padded LM head: 100 rows > TOK.vocabulary().size() (31)
        int padded = TOK.vocabulary().size() + 100;
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> logits =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), padded);
            assertTrue(w.maskLogits(logits));
            float[] values = Views.toFloatArray(logits, "logits");
            assertEquals(0f, values[END]);
            assertEquals(Float.NEGATIVE_INFINITY, values[padded - 1]);
        }
    }

    /**
     * A template's thinking-off seed ends in framing after the closed span ({@code
     * <think>\n\n</think>\n\n}); under a stated format that framing must not enter the grammar as
     * the first content token, which killed the walk before the model generated anything (Qwen 3.5,
     * every raw grammar, empty replies).
     */
    @Test
    void seedFramingAfterAClosedThinkSpanLeavesAStatedFormatAtItsEntry() {
        Walk w = Selection.of(statedHole(), TOK).walk();
        w.sampler(Sampler.ARGMAX, END);
        w.seed(IntSequence.of(THINK, ch('\n'), END_THINK, ch('\n')));
        assertFalse(w.ended(), "framing in the seed is not content");
        boolean[] ok = admitted(w);
        assertTrue(ok[ch('{')], "the stated format's entry is what comes next");
        assertFalse(ok[ch('\n')], "the format does not start with framing");
        List<Step> steps = run(w, toks("{\"a\":1}"));
        assertEquals("{\"a\":1}", steps.stream().map(Step::fragment).reduce("", String::concat));
        run(w, END);
        assertEquals("{\"a\":1}", w.finish().text());
    }

    /** A seed the language cannot parse is a codec bug: refused, not an empty reply. */
    @Test
    void aSeedOutsideTheLanguageIsRefused() {
        Node spans =
                seq(
                        opt(think(mark("<think>"), free(), mark("</think>"))),
                        content(free()),
                        opt(mark("<end>")));
        Walk bare = Selection.of(spans, TOK).walk();
        assertThrows(IllegalArgumentException.class, () -> bare.seed(IntSequence.of(END_THINK)));
        Walk closed = Selection.of(spans, TOK).walk();
        closed.seed(IntSequence.of(THINK, END_THINK));
        assertFalse(closed.ended());
        run(closed, ch('a'), END);
        assertEquals("a", closed.finish().text());
    }

    /**
     * A payload grammar admits every empty-byte token where it accepts (its "may stop now"); in a
     * reply language only the successor may follow - the exit here, since nothing but the
     * terminator is left. Same law at the entry of a grammar that accepts the empty string.
     */
    @Test
    void anAcceptingPayloadAdmitsNoControlButItsSuccessorOrTheExit() {
        Node optionalTail = seq(content(gbnf("root ::= \"a\" \"b\"?")), opt(mark("<end>")));
        Walk w = Selection.of(optionalTail, TOK).walk();
        w.sampler(Sampler.ARGMAX, END);
        run(w, ch('a'));
        boolean[] mid = admitted(w);
        assertTrue(mid[ch('b')], "the grammar's own continuation");
        assertTrue(mid[END], "the exit");
        assertFalse(mid[EOT], "an empty-byte special the grammar would admit as a stop");
        assertFalse(mid[CALL], "no call opener after a finished document");
        assertFalse(w.ended());

        Node maybeEmpty = seq(content(gbnf("root ::= \"a\" | \"\"")), opt(mark("<end>")));
        Walk e = Selection.of(maybeEmpty, TOK).walk();
        e.sampler(Sampler.ARGMAX, END);
        boolean[] start = admitted(e);
        assertTrue(start[ch('a')], "the grammar's first token");
        assertTrue(start[END], "an empty document ends the turn");
        assertFalse(start[EOT], "the entry set's empty-byte admissions are not exits");
        assertFalse(start[CALL]);
    }

    /**
     * The language's own terminator follows a finished document even where the bound end of turn is
     * another stop: MiniCPM5 ends its turn with {@code <|im_end|>} while its GGUF EOS is {@code
     * </s>}, and an unbounded grammar ({@code [0-9]+}) then ran to the token limit because the
     * terminator the model wanted was masked.
     */
    @Test
    void aFinishedDocumentAdmitsTheLanguagesTerminatorWhateverTheEndTurn() {
        Node digits = seq(content(gbnf("root ::= [12]+")), opt(mark("<end>")));
        Walk w = Selection.of(digits, TOK).walk();
        w.sampler(Sampler.ARGMAX, EOT); // the end of turn is NOT the language's terminator
        run(w, ch('1'), ch('2'));
        boolean[] ok = admitted(w);
        assertTrue(ok[END], "the terminator the language declares after the document");
        assertTrue(ok[EOT], "the end of turn");
        assertTrue(ok[ch('1')], "the grammar may go on");
        assertFalse(ok[CALL], "no call opener after a finished document");
        assertFalse(ok[ODD], "nor any other special");
        run(w, END);
        assertTrue(w.accepted());
        assertEquals("12", w.finish().text());
    }

    @Test
    void whitespacePreferringSamplerMustAdvanceIntoTheDocument() {
        Walk w =
                Selection.of(
                                seq(
                                        opt(think(mark("<think>"), free(), mark("</think>"))),
                                        content(gbnf("root ::= [ \\n]{0,8} \"{\\\"a\\\":1}\"")),
                                        opt(mark("<end>"))),
                                TOK)
                        .walk();
        Sampler sampler = w.sampler(Sampler.ARGMAX, END);
        try (Arena arena = Arena.ofConfined()) {
            float[] scores = new float[TOK.vocabulary().size()];
            scores[ch(' ')] = 100;
            scores[ch('\n')] = 90;
            scores[ch('{')] = 10;
            var logits = Views.allocateF32(MemoryAllocators.ofArena(arena), scores.length);
            for (int i = 0; i < 8; i++) {
                Views.copyFromArray(logits, 0, scores, 0, scores.length, "scores");
                assertEquals(ch(' '), sampler.sampleToken(logits));
            }
            Views.copyFromArray(logits, 0, scores, 0, scores.length, "scores");
            assertEquals(
                    ch('{'),
                    sampler.sampleToken(logits),
                    "whitespace cannot reset its grammar budget");
        }
        run(w, toks("\"a\":1}"));
        assertTrue(w.accepted());
    }

    @Test
    void boundedFramingKeepsToolsOpenAndDoesNotRechargeTheDocument() {
        Node document = content(gbnf("root ::= [ \\n]{0,2} \"{\\\"a\\\":1}\""));
        Node language =
                seq(
                        opt(think(mark("<think>"), free(), mark("</think>"))),
                        alt(document, weatherCall()),
                        opt(mark("<end>")));
        for (boolean useTool : List.of(false, true)) {
            Walk w = Selection.of(language, TOK).walk();
            w.seed(IntSequence.of(THINK, END_THINK, ch('\n'), ch('\n'), ch('\n')));
            run(w, ch(' '), ch('\n'));
            boolean[] ok = admitted(w);
            assertFalse(ok[ch(' ')]);
            assertFalse(ok[ch('\n')]);
            assertTrue(ok[CALL], "framing must not commit the document instead of a tool");
            assertTrue(ok[ch('{')]);
            if (useTool) run(w, CALL);
            run(w, toks("{\"a\":1}"));
            if (useTool) run(w, END_CALL);
            assertTrue(w.accepted());
            run(w, END);
            assertFalse(w.finish().content().isEmpty());
        }
    }

    @Test
    void framingIsMatchedInBytesAndKeepsRequiredWhitespaceConsumed() {
        Walk w =
                Selection.of(
                                seq(
                                        opt(think(mark("<think>"), free(), mark("</think>"))),
                                        content(gbnf("root ::= \"   \" \"a\"")),
                                        opt(mark("<end>"))),
                                TOK)
                        .walk();
        run(w, DOUBLE_SPACE);
        boolean[] ok = admitted(w);
        assertFalse(ok[DOUBLE_SPACE], "one whitespace byte remains, not one token");
        assertTrue(ok[ch(' ')]);
        assertFalse(ok[ch('a')], "required whitespace has not finished");
        run(w, ch(' '));
        assertTrue(admitted(w)[ch('a')]);
        run(w, ch('a'));
        assertTrue(w.accepted(), "entering the document must not replay its prefix from zero");
    }

    @Test
    void aWhitespaceOnlyGrammarCompletesRatherThanStayingAtDispatch() {
        Walk w =
                Selection.of(
                                seq(
                                        opt(think(mark("<think>"), free(), mark("</think>"))),
                                        content(gbnf("root ::= \" \"")),
                                        opt(mark("<end>"))),
                                TOK)
                        .walk();
        run(w, ch(' '));
        assertTrue(w.accepted());
        assertFalse(admitted(w)[ch(' ')]);
        assertTrue(admitted(w)[END]);
    }

    @Test
    void whitespaceAfterAThinkCloseIsFramingNotContent() {
        Walk w = Selection.of(family(), TOK).walk();
        List<Step> steps = new ArrayList<>();
        steps.addAll(run(w, THINK));
        steps.addAll(run(w, toks("ab")));
        steps.addAll(run(w, END_THINK));
        steps.addAll(run(w, ch('\n'), ch('\n'), ch(' ')));
        steps.addAll(run(w, toks("xy")));
        steps.addAll(run(w, END));
        assertEquals(
                List.of(
                        new Step("a", true),
                        new Step("b", true),
                        new Step("x", false),
                        new Step("y", false)),
                steps,
                "the frame after </think> streams nothing");
        Message m = w.finish();
        assertEquals("xy", ((Content.Text) m.content().get(1)).text());
    }

    @Test
    void thinkContentCallFlowWithAtomicCallAndVerbatim() {
        Walk w = Selection.of(family(), TOK).walk();
        List<Step> steps = new ArrayList<>();
        steps.addAll(run(w, THINK));
        steps.addAll(run(w, toks("ab")));
        steps.addAll(run(w, END_THINK));
        steps.addAll(run(w, toks("xy")));
        assertFalse(w.ended());
        steps.addAll(run(w, CALL));
        steps.addAll(run(w, toks("{\"a\":1}")));
        steps.addAll(run(w, END_CALL));
        assertFalse(w.accepted(), "this language mandates its terminator");
        steps.addAll(run(w, END));
        assertTrue(w.accepted(), "the terminator is the accept boundary");
        assertEquals(
                List.of(
                        new Step("a", true),
                        new Step("b", true),
                        new Step("x", false),
                        new Step("y", false)),
                steps,
                "free holes stream by region; the call region and every mark stay silent");

        Message m = w.finish();
        assertEquals(3, m.content().size(), m.toString());
        assertEquals("ab", ((Content.Reasoning) m.content().get(0)).text());
        Content.Text text = (Content.Text) m.content().get(1);
        assertEquals("xy", text.text());
        Content.ToolCall c = (Content.ToolCall) m.content().get(2);
        assertEquals("get_weather", c.name());
        assertEquals(Map.of("raw", "{\"a\":1}"), c.arguments());
    }

    @Test
    void theControlRuleEndsTheReplyOnAnyUnexpectedSpecial() {
        Walk w = Selection.of(family(), TOK).walk();
        run(w, toks("x"));
        w.feed(ODD);
        assertTrue(w.ended(), "a control token no mark expects ends the reply");
        assertFalse(w.accepted(), "ended by violation at a non-accepting state is a cut");
        assertEquals("", w.feed(ch('y')).text(), "later feeds are inert");
        assertEquals("x", w.finish().text(), "committed content survives");
    }

    @Test
    void anUnexpectedSpecialMidThinkEndsButStillFlushesReasoning() {
        Walk w = Selection.of(family(), TOK).walk();
        run(w, THINK);
        run(w, toks("a"));
        w.feed(CALL); // not the think closer: the reply ends (calls-inside-think not authored)
        assertTrue(w.ended());
        assertEquals("a", ((Content.Reasoning) w.finish().content().get(0)).text());
    }

    @Test
    void maskPhasesFollowTheRegions() {
        // no content region: the structure must MASK to its openers; free holes pass through
        Node required = seq(rep(weatherCall(), 1, -1), mark("<end>"));
        Walk w = Selection.of(required, TOK).walk();
        boolean[] atStart = admitted(w);
        for (int t = 0; t < atStart.length; t++) {
            assertEquals(t == CALL, atStart[t], "structure dispatch admits only the call opener");
        }
        // inside the payload the segment grammar masks: after {"a": only '1' continues
        for (int t : new int[] {CALL, ch('{'), ch('"'), ch('a'), ch('"'), ch(':')}) w.feed(t);
        boolean[] inPayload = admitted(w);
        for (int t = 0; t < inPayload.length; t++) {
            assertEquals(t == ch('1'), inPayload[t], "the payload grammar masks token " + t);
        }
        // the family() tree opens with free-opening content: pass-through, nothing masked
        boolean[] freeOpen = admitted(Selection.of(family(), TOK).walk());
        for (boolean ok : freeOpen) assertTrue(ok, "a free-opening dispatch point is unmasked");
    }

    @Test
    void forcedPrefixIsTheLeadingMarksAndTheMaskHoldsTheText() {
        Node required = seq(rep(weatherCall(), 1, -1), mark("<end>"));
        Selection sel = Selection.of(required, TOK);
        // <call> alone: the "{" after it is text, the model's to write under the mask
        assertEquals(List.of(CALL), IntSequence.of(sel.forcedPrefix()).toList());
        Walk w = sel.walk();
        for (int t : sel.forcedPrefix()) w.feed(t);
        assertFalse(w.ended());
        boolean[] ok = admitted(w);
        for (int t = 0; t < ok.length; t++) assertEquals(t == ch('{'), ok[t], "token " + t);
        w.feed(ch('{'));
        ok = admitted(w);
        assertTrue(ok[ch('"')] && !ok[ch('a')] && !ok[ch('1')]);
    }

    /**
     * A forced call's header is text the model writes in its own tokens, never a plain tokenization
     * of it: LFM3 spells {@code <function=} as one added token and derails when shown the bytes.
     * The merged token here is the double space; the alternatives are the offered names.
     */
    @Test
    void aForcedHeaderIsWrittenInTheModelsOwnTokensAndOnlyOfferedNamesSpell() {
        Node forced =
                seq(
                        call(
                                ONE,
                                mark("<call>"),
                                bytes("  "),
                                alt(bytes("ab"), bytes("xy")),
                                free(),
                                mark("</call>")),
                        mark("<end>"));
        Selection sel = Selection.of(forced, TOK);
        assertEquals(List.of(CALL), IntSequence.of(sel.forcedPrefix()).toList());
        Walk w = sel.walk();
        w.feed(CALL);
        boolean[] ok = admitted(w);
        assertTrue(ok[DOUBLE_SPACE] && ok[ch(' ')], "either spelling of the header's text");
        assertFalse(ok[ch('a')] || ok[ch('f')]);

        w.feed(DOUBLE_SPACE);
        ok = admitted(w);
        for (int t = 0; t < ok.length; t++) {
            assertEquals(t == ch('a') || t == ch('x'), ok[t], "only an offered name starts here");
        }
        run(w, toks("xy1"));
        w.feed(END_CALL);
        w.feed(END);
        assertTrue(w.accepted());
        assertEquals(
                List.of(new Content.ToolCall("", "get_weather", Map.of("raw", "xy1"))),
                w.finish().content());
    }

    @Test
    void closelessCallRegionExitsOnPayloadAcceptanceNotExhaustion() {
        // Mistral's shape with a whitespace-tolerant schema tail: after the balanced payload the
        // grammar ACCEPTS but is not exhausted (optional continuations pending) - the reply must
        // still be endable and the call must not be lost
        Node lang =
                seq(
                        content(free()),
                        opt(
                                call(
                                        text ->
                                                List.of(
                                                        new Content.ToolCall(
                                                                "",
                                                                "f",
                                                                Map.of("raw", text.strip()))),
                                        mark("<call>"),
                                        bytes("f"),
                                        mark("[ARGS]"),
                                        gbnf("root ::= \"(1)\" \",\"?"))),
                        mark("<end>"));
        Walk w = Selection.of(lang, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        run(w, toks("f"));
        run(w, ARGS);
        for (int t : toks("(1)")) w.feed(t);
        assertFalse(w.ended());
        w.feed(END); // accepting-but-not-exhausted payload: region exits, terminator consumed
        assertFalse(w.ended());
        assertTrue(w.accepted());
        Message m = w.finish();
        Content.ToolCall c = (Content.ToolCall) m.content().get(1);
        assertEquals("f", c.name());
        assertEquals(Map.of("raw", "f (1)"), c.arguments()); // [ARGS] = a word boundary
    }

    @Test
    void finishCommitsAnOpenAcceptingCloselessCall() {
        // generation ends (budget, driver stop) with the payload balanced but the region open:
        // a balanced close-less call at end of generation IS a call
        Node lang =
                seq(
                        content(free()),
                        opt(
                                call(
                                        text ->
                                                List.of(
                                                        new Content.ToolCall(
                                                                "",
                                                                "f",
                                                                Map.of("raw", text.strip()))),
                                        mark("<call>"),
                                        bytes("f"),
                                        mark("[ARGS]"),
                                        gbnf("root ::= \"(1)\" \",\"?"))),
                        mark("<end>"));
        Walk w = Selection.of(lang, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        run(w, toks("f"));
        run(w, ARGS);
        for (int t : toks("(1)")) w.feed(t);
        Message m = w.finish();
        assertEquals(2, m.content().size());
        assertEquals("f", ((Content.ToolCall) m.content().get(1)).name());
    }

    /** The Harmony shape: two region kinds behind ONE opening mark, split by scaffold bytes. */
    static Node harmonyish() {
        return seq(
                rep(
                        alt(
                                think(
                                        mark("<call>"),
                                        bytes("y"),
                                        mark("[ARGS]"),
                                        free(),
                                        mark("</call>")),
                                call(
                                        ONE,
                                        mark("<call>"),
                                        bytes("f("),
                                        gbnf("root ::= \"1\""),
                                        bytes(")"),
                                        mark("</call>"))),
                        0,
                        -1),
                mark("<end>"));
    }

    @Test
    void aDisabledCallIsNoWayOutOfASharedOpener() {
        Walk offered = Selection.of(harmonyish(), TOK).walk();
        offered.feed(CALL);
        assertTrue(admitted(offered)[ch('f')], "an offered call may follow the opener");
        Walk none = Selection.of(harmonyish(), TOK).walk();
        none.disableToolCalls();
        none.feed(CALL);
        boolean[] ok = admitted(none);
        assertTrue(ok[ch('y')], "the other region still opens");
        assertFalse(ok[ch('f')], "a call nobody offered does not");
    }

    @Test
    void sameOpenerRegionsDisambiguateThroughCandidacy() {
        Node harmonyish = harmonyish();
        // path A: the scaffold byte 'f' commits the CALL candidate
        Walk w = Selection.of(harmonyish, TOK).walk();
        run(w, CALL);
        assertNull(w.channel(), "candidacy is scaffold: no channel yet");
        run(w, toks("f("));
        run(w, toks("1)"));
        run(w, END_CALL);
        run(w, END);
        Message a = w.finish();
        assertEquals("get_weather", ((Content.ToolCall) a.content().get(0)).name());

        // path B: the scaffold byte 'y' commits the THINK candidate; 'y' itself never streams
        Walk v = Selection.of(harmonyish, TOK).walk();
        run(v, CALL);
        List<Step> steps = run(v, toks("y")); // authored scaffold: silent
        assertEquals(List.of(), steps);
        run(v, ARGS);
        steps = run(v, toks("ab"));
        assertEquals(List.of(new Step("a", true), new Step("b", true)), steps);
        run(v, END_CALL);
        run(v, END);
        assertEquals("ab", ((Content.Reasoning) v.finish().content().get(0)).text());
    }

    @Test
    void aSharedSpanRegionCarriesSeveralCalls() {
        // the LFM2 shape: one marker pair, several calls, comma-separated in one payload
        Function<String, List<Content.ToolCall>> both =
                text -> {
                    List<Content.ToolCall> out = new ArrayList<>();
                    String body = text.strip();
                    for (String piece : body.substring(1, body.length() - 1).split(",")) {
                        out.add(
                                new Content.ToolCall(
                                        "", piece.substring(0, 1), Map.of("raw", piece)));
                    }
                    return out;
                };
        Node lang =
                seq(
                        content(free()),
                        opt(
                                call(
                                        both,
                                        mark("<call>"),
                                        bytes("["),
                                        gbnf("root ::= \"f(1)\" (\",\" \"f(2)\")?"),
                                        bytes("]"),
                                        mark("</call>"))),
                        mark("<end>"));
        Walk w = Selection.of(lang, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        for (int t : toks("[f(1),f(2)]")) w.feed(t);
        run(w, END_CALL);
        run(w, END);
        Message m = w.finish();
        assertEquals(3, m.content().size());
        assertEquals("f", ((Content.ToolCall) m.content().get(1)).name());
        assertEquals(Map.of("raw", "f(2)"), ((Content.ToolCall) m.content().get(2)).arguments());
    }

    @Test
    void aDanglingPartialCodePointNeverPoisonsTheNextRegion() {
        Walk w = Selection.of(family(), TOK).walk();
        run(w, THINK);
        w.feed(ch('a'));
        w.feed(HALF_1); // the first byte of a two-byte code point, never completed
        run(w, END_THINK);
        List<Step> steps = run(w, toks("xy"));
        assertEquals(
                List.of(new Step("x", false), new Step("y", false)),
                steps,
                "content after the think region streams cleanly");
        run(w, END);
        Message m = w.finish();
        assertTrue(
                ((Content.Reasoning) m.content().get(0)).text().startsWith("a"),
                "the think text keeps its completed code points");
        assertEquals("xy", m.text());
    }

    @Test
    void aPinnedNormalIdIsControlEverywhere() {
        // the Gemma4 <eos> case: a terminator whose token the GGUF mistypes as NORMAL
        Node lang = seq(content(free()), markId("<eos>", ch('2')));
        Walk w = Selection.of(lang, TOK).walk();
        List<Step> steps = run(w, toks("x"));
        assertEquals(List.of(new Step("x", false)), steps);
        w.feed(ch('2')); // pinned: control, and here the expected terminator
        assertTrue(w.accepted());
        assertEquals("x", w.finish().text(), "the pinned id never streams as the text '2'");

        // and where it is NOT expected, the control rule ends the reply
        Node think =
                seq(
                        think(mark("<think>"), free(), mark("</think>")),
                        content(free()),
                        markId("<eos>", ch('2')));
        Walk v = Selection.of(think, TOK).walk();
        run(v, THINK);
        run(v, toks("a"));
        v.feed(ch('2'));
        assertTrue(v.ended(), "a pinned control id mid-hole is a boundary, not text");
    }

    @Test
    void aMarkerPairCallSpanClaimsInteriorControlTokensAsPayload() {
        // MiniCPM5's </param> closers and Gemma's quote token: the payload SYNTAX is specials,
        // and the parser must receive their spellings exactly as the old span parsers fed them
        Node spanFamily =
                seq(
                        content(free()),
                        rep(call(ONE, mark("<call>"), free(), mark("</call>")), 0, -1),
                        mark("<end>"));
        Walk w = Selection.of(spanFamily, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        w.feed(ch('{'));
        w.feed(ODD); // an interior special: payload, not a boundary
        w.feed(ch('}'));
        run(w, END_CALL);
        assertFalse(w.ended(), "interior specials never end a claimed span");
        run(w, END);
        Content.ToolCall c = (Content.ToolCall) w.finish().content().get(1);
        assertEquals(Map.of("raw", "{<odd>}"), c.arguments(), "the spelling reaches the parser");
    }

    @Test
    void aReopenedCallSpanSelfCloses() {
        // the old chained-span behavior: a second opener commits the first span (its partial
        // payload usually parses to no call) and starts the next
        Node spanFamily =
                seq(
                        content(free()),
                        rep(call(ONE, mark("<call>"), free(), mark("</call>")), 0, -1),
                        mark("<end>"));
        Walk w = Selection.of(spanFamily, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        w.feed(ch('{'));
        run(w, CALL); // re-open: self-close + re-enter
        assertFalse(w.ended());
        for (int t : toks("{\"a\":1}")) w.feed(t);
        run(w, END_CALL);
        run(w, END);
        Message m = w.finish();
        long calls = m.content().stream().filter(p -> p instanceof Content.ToolCall).count();
        assertEquals(2, calls, "both spans commit; the partial one is the parser's to judge");
    }

    @Test
    void theMessageKeepsTheEmissionOrder() {
        // text, a call, text again: the parts come out as the model wrote them, never calls last
        Node spanFamily =
                seq(
                        rep(
                                alt(
                                        content(free()),
                                        call(ONE, mark("<call>"), free(), mark("</call>"))),
                                0,
                                -1),
                        mark("<end>"));
        Walk w = Selection.of(spanFamily, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        for (int t : toks("{\"a\":1}")) w.feed(t);
        run(w, END_CALL);
        run(w, toks("y"));
        run(w, END);
        assertEquals(
                List.of(
                        new Content.Text("x"),
                        new Content.ToolCall("", "get_weather", Map.of("raw", "{\"a\":1}")),
                        new Content.Text("y")),
                w.finish().content());
    }

    @Test
    void finishDiscardsAnUnterminatedMarkerPairSpan() {
        // a span the generation never closed is no call - finish() must not commit the partial
        Node spanFamily =
                seq(
                        content(free()),
                        rep(call(ONE, mark("<call>"), free(), mark("</call>")), 0, -1),
                        mark("<end>"));
        Walk w = Selection.of(spanFamily, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        for (int t : toks("{\"a\"")) w.feed(t); // cut mid-payload, closer never arrives
        Message m = w.finish();
        assertTrue(
                m.content().stream().noneMatch(p -> p instanceof Content.ToolCall),
                "an unterminated marker-pair span commits nothing");
        assertEquals("x", m.text());
    }

    @Test
    void aByteBearingPinnedControlStillExitsAnAcceptingCloselessPayload() {
        // the rescue must read accepting() BEFORE tryAdvance walks the pinned token's bytes
        // into the payload grammar and kills the cursor (the mistyped-special class)
        Node lang =
                seq(
                        content(free()),
                        opt(
                                call(
                                        text -> List.of(new Content.ToolCall("", "f", Map.of())),
                                        mark("<call>"),
                                        bytes("f"),
                                        mark("[ARGS]"),
                                        gbnf("root ::= \"(1)\" \",\"?"))),
                        markId("<pin>", ch('2'))); // a NORMAL byte token pinned as the terminator
        Walk w = Selection.of(lang, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        run(w, toks("f"));
        run(w, ARGS);
        for (int t : toks("(1)")) w.feed(t);
        w.feed(ch('2')); // pinned control with REAL bytes: must exit + consume the terminator
        assertFalse(w.ended());
        assertTrue(w.accepted());
        assertEquals(
                1,
                w.finish().content().stream().filter(p -> p instanceof Content.ToolCall).count());
    }

    @Test
    void aCallRegionReportsTheToolCallChannel() {
        // ReplyLanes' unclaimed-call resurfacing keys on "tool-call" (both old parsers spoke it)
        Node spanFamily =
                seq(
                        content(free()),
                        rep(call(ONE, mark("<call>"), free(), mark("</call>")), 0, -1),
                        mark("<end>"));
        Walk w = Selection.of(spanFamily, TOK).walk();
        run(w, toks("x"));
        run(w, CALL);
        w.feed(ch('{'));
        assertEquals(Channel.TOOL_CALL, w.channel());
        assertFalse(w.outputChannels().contains(Channel.TOOL_CALL), "never an output channel");
    }

    @Test
    void unclaimedCallRegionsStayContent() {
        Node spanFamily =
                seq(
                        content(free()),
                        rep(call(ONE, mark("<call>"), free(), mark("</call>")), 0, -1),
                        mark("<end>"));
        Walk complete = Selection.of(spanFamily, TOK).walk();
        complete.disableToolCalls();
        run(complete, toks("x"));
        run(complete, CALL, ch('a'));
        assertEquals(Channel.CONTENT, complete.channel());
        ReplyParser.Fragment close = complete.feed(END_CALL);
        assertEquals("a", close.text());
        assertEquals(IntSequence.of(CALL, ch('a'), END_CALL), close.tokens());
        run(complete, END);
        Message completed = complete.finish();
        assertEquals("xa", completed.text());
        assertTrue(completed.content().stream().noneMatch(Content.ToolCall.class::isInstance));

        Walk partial = Selection.of(spanFamily, TOK).walk();
        partial.disableToolCalls();
        run(partial, toks("x"));
        run(partial, CALL, ch('a'));
        Message unfinished = partial.finish();
        assertEquals("xa", unfinished.text(), "an unfinished unclaimed call is not lost");

        Walk repeated =
                Selection.of(
                                seq(
                                        rep(
                                                call(ONE, mark("<call>"), free(), mark("</call>")),
                                                0,
                                                -1),
                                        mark("<end>")),
                                TOK)
                        .walk();
        repeated.disableToolCalls();
        run(repeated, CALL, ch('a'), END_CALL, CALL, ch('b'), END_CALL, END);
        Message calls = repeated.finish();
        assertEquals("ab", calls.text(), "each demoted call resets its capture before the next");
    }

    @Test
    void disablingCallsSkipsParsingAndPreservesInteriorWireMarks() {
        int[] parsed = {0};
        Node structured =
                seq(
                        call(
                                text -> {
                                    parsed[0]++;
                                    return ONE.apply(text);
                                },
                                mark("<call>"),
                                bytes("f"),
                                mark("[ARGS]"),
                                gbnf("root ::= \"(\" \"1\" \")\""),
                                mark("</call>")),
                        mark("<end>"));
        Walk walk = Selection.of(structured, TOK).walk();
        walk.disableToolCalls();

        ReplyParser.Fragment close = walk.feed(CALL);
        assertTrue(close.text().isEmpty());
        run(walk, ch('f'), ARGS, ch('('), ch('1'), ch(')'));
        close = walk.feed(END_CALL);
        walk.feed(END);

        assertEquals("f(1)", close.text(), "parser-only word-boundary spaces never leak");
        assertEquals(
                IntSequence.of(CALL, ch('f'), ARGS, ch('('), ch('1'), ch(')'), END_CALL),
                close.tokens());
        Message message = walk.finish();
        assertEquals("f(1)", message.text());
        assertEquals(0, parsed[0], "disabled calls are text, so payload parsing is unnecessary");
        assertTrue(message.content().stream().noneMatch(Content.ToolCall.class::isInstance));
    }

    @Test
    void disablingCallsAfterPromptSeedingStartsAVisibleGeneratedPayload() {
        Node spanFamily = seq(call(ONE, mark("<call>"), free(), mark("</call>")), mark("<end>"));
        Walk walk = Selection.of(spanFamily, TOK).walk();
        walk.seed(IntSequence.of(CALL));
        walk.disableToolCalls();

        assertEquals(Channel.CONTENT, walk.channel());
        assertEquals(List.of(new Step("a", false)), run(walk, ch('a'), END_CALL));
        run(walk, END);
        Message message = walk.finish();
        assertEquals("a", message.text(), "prompt-owned opener is not generated text");
    }

    @Test
    void disablingCallsIsIdempotentAndLifecycleBound() {
        Walk walk = Selection.of(family(), TOK).walk();
        walk.disableToolCalls();
        walk.disableToolCalls();
        walk.feed(ch('x'));
        assertThrows(IllegalStateException.class, walk::disableToolCalls);
        walk.finish();
        assertThrows(IllegalStateException.class, walk::disableToolCalls);
    }

    @Test
    void streamedAndOneShotAgree() {
        IntSequence.Builder reply = IntSequence.newBuilder();
        reply.add(THINK);
        for (int t : toks("ab")) reply.add(t);
        reply.add(END_THINK);
        for (int t : toks("xy")) reply.add(t);
        reply.add(CALL);
        for (int t : toks("{\"a\":1}")) reply.add(t);
        reply.add(END_CALL);
        reply.add(END);
        IntSequence tokens = reply.build();
        Walk streamed = Selection.of(family(), TOK).walk();
        tokens.forEachInt(streamed::feed);
        Message one = ReplyParser.parse(Selection.of(family(), TOK).walk(), tokens);
        assertEquals(streamed.finish().toString(), one.toString());
    }

    @Test
    void unresolvableMarksPruneTheirAlternativesOrRejectTheSelection() {
        Node degradable =
                seq(alt(call(ONE, mark("<missing|>"), bytes("f")), content(free())), mark("<end>"));
        Walk w = Selection.of(degradable, TOK).walk(); // the call alternative pruned away
        run(w, toks("x"));
        w.feed(END);
        assertEquals("x", w.finish().text());

        Node unservable = seq(call(ONE, mark("<missing|>"), bytes("f")));
        assertThrows(UnsupportedOperationException.class, () -> Selection.of(unservable, TOK));
    }

    @Test
    void authoringErrorsThrowAtSelectionNeverMidGeneration() {
        assertThrows(
                IllegalArgumentException.class,
                () -> Selection.of(seq(bytes("x")), TOK),
                "bytes at structure level");
        assertThrows(
                IllegalStateException.class,
                () -> Selection.of(seq(content(free()), content(free()), mark("<end>")), TOK),
                "two consecutive free-opening regions");
        assertThrows(
                IllegalStateException.class,
                () ->
                        Selection.of(
                                seq(
                                        think(mark("<think>"), free(), mark("</think>")),
                                        alt(content(free()), content(free())),
                                        mark("<end>")),
                                TOK),
                "an ambiguity DEEP in the tree still throws at build, not on a live request");
    }

    @Test
    void seedDropsScaffoldTextButKeepsTheParseState() {
        // a non-thinking scaffold seed (<think>a</think>) is PROMPT bytes: after seed the
        // finished reply carries none of it, and the streamed fragments equal the finished text
        Walk w = Selection.of(family(), TOK).walk();
        w.seed(IntSequence.of(THINK, ch('a'), END_THINK));
        StringBuilder streamed = new StringBuilder();
        for (int t : new int[] {ch('x'), ch('y'), END}) streamed.append(w.feed(t).text());
        Message m = w.finish();
        assertEquals("xy", m.text(), "seed scaffold must not lead the reply");
        assertEquals(streamed.toString(), m.text(), "streamed and finished must agree");
        assertTrue(
                m.content().stream().noneMatch(p -> p instanceof Content.Reasoning),
                "the seed's think text is not the reply's reasoning: " + m.content());
    }

    @Test
    void seedKeepsAnOpenSpanAndAForcedCallCapture() {
        // a prompt-OPENED think span stays open (state kept, seed text dropped): generated think
        // text still lands on the reasoning lane
        Walk w = Selection.of(family(), TOK).walk();
        w.seed(IntSequence.of(THINK, ch('a')));
        w.feed(ch('b'));
        w.feed(END_THINK);
        run(w, ch('x'), END);
        Message open = w.finish();
        assertEquals("b", ((Content.Reasoning) open.content().get(0)).text(), "seed 'a' dropped");
        assertEquals("x", open.text());

        // the forced-call exception: an open call capture survives the prompt seed
        Walk f = Selection.of(family(), TOK).walk();
        f.seed(IntSequence.of(ch('x'), CALL, ch('{')));
        run(f, ch('"'), ch('a'), ch('"'), ch(':'), ch('1'), ch('}'), END_CALL, END);
        Message forced = f.finish();
        List<Content.ToolCall> calls =
                forced.content().stream()
                        .filter(p -> p instanceof Content.ToolCall)
                        .map(p -> (Content.ToolCall) p)
                        .toList();
        assertEquals(1, calls.size(), "the seeded call must still commit: " + forced.content());
        assertEquals(
                "{\"a\":1}",
                calls.get(0).arguments().get("raw"),
                "the seed's opening brace stays in the payload");
    }

    /** Low-level composition exercise; ChatEngine request policy does not combine these modes. */
    static Node schemaFamily() {
        return seq(
                rep(
                        alt(
                                content(gbnf("root ::= \"{\" \"1\" (\",\" \"1\")? \"}\"")),
                                weatherCall()),
                        0,
                        -1),
                mark("<end>"));
    }

    @Test
    void aGbnfOpeningContentRegionConstrainsTheReplyAndStillAdmitsCalls() {
        Walk w = Selection.of(schemaFamily(), TOK).walk();
        boolean[] ok = admitted(w);
        assertTrue(ok[ch('{')], "the schema's entry token is admissible at dispatch");
        assertTrue(ok[CALL], "the call opener stays a first-class alternative");
        assertTrue(ok[END], "so does the terminator");
        assertFalse(ok[ch('x')], "a plain token outside the schema is unrepresentable");
        assertFalse(ok[ch('1')], "even schema bytes out of position");

        // content streams (a Gbnf payload is the MODEL'S text), the call commits atomically
        List<Step> steps = run(w, ch('{'), ch('1'), ch('}'));
        assertEquals("{1}", steps.stream().map(Step::fragment).reduce("", String::concat));
        run(w, CALL, ch('{'), ch('"'), ch('a'), ch('"'), ch(':'), ch('1'), ch('}'), END_CALL, END);
        Message m = w.finish();
        assertEquals("{1}", m.text());
        assertEquals(
                1,
                m.content().stream().filter(p -> p instanceof Content.ToolCall).count(),
                "the call still commits: " + m.content());
    }

    // ---- fixture -----------------------------------------------------------

    private static final class FakeTokenizer implements Tokenizer {
        private final Vocabulary vocab = new FakeVocabulary();

        @Override
        public Vocabulary vocabulary() {
            return vocab;
        }

        @Override
        public void encodeInto(CharSequence text, int start, int end, IntSequence.Builder out) {
            for (int i = start; i < end; i++) out.add(ch(text.charAt(i)));
        }

        @Override
        public int countTokens(CharSequence text, int start, int end) {
            return end - start;
        }

        @Override
        public int decodeBytesInto(IntSequence tokens, int tokenStartIndex, ByteBuffer out) {
            if (tokenStartIndex == tokens.length()) return 0;
            int id = tokens.intAt(tokenStartIndex);
            if (id == HALF_1) out.put((byte) 0xC3);
            else if (id == HALF_2) out.put((byte) 0xA9);
            else if (id == EOT) return 1; // no bytes
            else if (id == DOUBLE_SPACE) out.put(new byte[] {' ', ' '});
            else if (id < SPECIALS.length) out.put(SPECIALS[id].getBytes(StandardCharsets.UTF_8));
            else {
                out.put(
                        String.valueOf(CHARS.charAt(id - SPECIALS.length - 2))
                                .getBytes(StandardCharsets.UTF_8));
            }
            return 1;
        }
    }

    private static final class FakeVocabulary implements Vocabulary {
        @Override
        public int size() {
            return DOUBLE_SPACE + 1;
        }

        @Override
        public String token(int id) {
            if (id < SPECIALS.length) return SPECIALS[id];
            if (id == HALF_1 || id == HALF_2) return "<byte>";
            if (id == DOUBLE_SPACE) return "  ";
            return String.valueOf(CHARS.charAt(id - SPECIALS.length - 2));
        }

        @Override
        public int id(String text) {
            if (text.equals("  ")) return DOUBLE_SPACE;
            for (int i = 0; i < SPECIALS.length; i++) {
                if (SPECIALS[i].equals(text)) return i;
            }
            int at = text.length() == 1 ? CHARS.indexOf(text.charAt(0)) : -1;
            if (at < 0) throw new NoSuchElementException(text);
            return SPECIALS.length + 2 + at;
        }

        @Override
        public boolean contains(int id) {
            return id >= 0 && id < size();
        }

        @Override
        public boolean contains(String text) {
            try {
                id(text);
                return true;
            } catch (NoSuchElementException e) {
                return false;
            }
        }

        @Override
        public boolean isTokenOfType(int id, TokenType type) {
            if (!contains(id)) throw new NoSuchElementException("id " + id);
            boolean special = id < SPECIALS.length;
            if (type == StandardTokenType.NORMAL) return !special;
            if (type == StandardTokenType.CONTROL) return special;
            return false;
        }

        @Override
        public Iterator<Map.Entry<String, Integer>> iterator() {
            return Collections.emptyIterator();
        }
    }

    @Test
    void bytesFlushedByARegionExitAreStreamedUnderTheirLane() {
        // a dangling UTF-8 lead byte at </think> is flushed into the reasoning lane; it must
        // also be streamed (as reasoning), not appear only in the finished message
        Walk w = Selection.of(family(), TOK).walk();
        List<Step> steps = new ArrayList<>();
        steps.addAll(run(w, THINK));
        steps.addAll(run(w, HALF_1));
        steps.addAll(run(w, END_THINK));
        steps.addAll(run(w, toks("xy")));
        steps.addAll(run(w, END));
        assertEquals(3, steps.size(), steps.toString());
        assertTrue(steps.get(0).reasoning(), "the flushed byte belongs to the thought");
        assertEquals(new Step("x", false), steps.get(1));
    }

    /**
     * Tools offered together with a stated format: the model either writes the document or calls a
     * tool, never free text - the tool-round-then-structured-answer loop in one language.
     */
    @Test
    void aStatedFormatWithCallsAdmitsADocumentOrACallAndNothingElse() {
        Node withCalls =
                seq(
                        opt(think(mark("<think>"), free(), mark("</think>"))),
                        alt(content(gbnf("root ::= \"{\\\"a\\\":1}\"")), rep(weatherCall(), 1, -1)),
                        opt(mark("<end>")));
        Walk w = Selection.of(withCalls, TOK).walk();
        w.sampler(Sampler.ARGMAX, END);
        boolean[] start = admitted(w);
        assertTrue(start[ch('{')], "the document may begin");
        assertTrue(start[CALL], "or a call");
        assertTrue(start[THINK], "or reasoning first");
        assertFalse(start[ch('x')], "free text is not on offer");
        assertFalse(start[END], "an empty reply does not comply");

        Walk call = Selection.of(withCalls, TOK).walk();
        call.sampler(Sampler.ARGMAX, END);
        run(call, CALL, ch('{'), ch('"'), ch('a'), ch('"'), ch(':'), ch('1'), ch('}'), END_CALL);
        boolean[] afterCall = admitted(call);
        assertTrue(afterCall[CALL], "another call may follow");
        assertTrue(afterCall[END], "or the turn ends");
        assertFalse(afterCall[ch('{')], "a document after a call is not this loop's shape");
        Message m = call.finish();
        assertEquals(1, m.content().stream().filter(c -> c instanceof Content.ToolCall).count());
    }
}

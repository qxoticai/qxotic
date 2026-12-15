package com.qxotic.toknroll.vector;

import com.qxotic.toknroll.spi.CharClasses;
import com.qxotic.toknroll.spi.TiktokenEngine;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/**
 * The tiktoken family of pre-tokenization regexes as bitstream programs, 64 bytes per step.
 *
 * <p>A block of text becomes one bitmap per character class, a multi-byte character setting its
 * class on all of its bytes, and every rule of a regex becomes boolean algebra and
 * carry-propagating adds over those bitmaps: no branch per piece, no branch per character. What
 * reaches across a block edge is carried in a few scalars; the two questions that reach further (a
 * letter run's case, a whitespace run's last newline) are answered by looking ahead by hand, which
 * is rare. The result is a bitmap of piece starts, popped one trailing-zero count at a time.
 *
 * <p>Three grammars: r50k (GPT-2's byte level regex, alone or after a stage that cuts every digit
 * apart), the cl100k family (Llama 3, Qwen2) and the o200k family (gpt-4o, gpt-oss, Tekken). After
 * Hugging Face's {@code bitcannon}, rule for rule; the doc comments there say why each rule is
 * stated the way it is. Exactness is proven as the scalar scanner's is: against the regex, over a
 * fuzz corpus and all of enwik8.
 */
final class BitSplit {
    /** A block is 64 bytes, read as one, two or four of these vectors. */
    private static final VectorSpecies<Byte> BYTES =
            VectorSpecies.of(byte.class, VectorShape.forBitSize(Width.BITS));

    private static final int LANES = BYTES.length();

    private static final VectorSpecies<Integer> I256 = IntVector.SPECIES_256;
    private static final int[] POP_LUT = buildPopLut();

    private static int[] buildPopLut() {
        int[] lut = new int[256 * 8];
        for (int m = 0; m < 256; m++) {
            int base = m << 3;
            int idx = 0;
            int v = m;
            while (v != 0) {
                lut[base + idx++] = Integer.numberOfTrailingZeros(v);
                v &= v - 1;
            }
        }
        return lut;
    }

    /** Blocks of starts kept before they are popped: a piece boundary may move this far back. */
    private static final int RING = 64;

    /** Blocks classified ahead per vector batch to amortize vector constant reloads. */
    private static final int CHUNK = 8;

    // Contraction spellings: the lowercase letters, either ASCII case, or Unicode case folding,
    // which also admits the long s, U+017F.
    private static final int LOWER = 0;
    private static final int ASCII_BOTH = 1;
    private static final int FOLD = 2;

    private final int rules;

    private BitSplit(int rules) {
        this.rules = rules;
    }

    /** The engine for one of the rule sets of {@link TiktokenEngine}, or null. */
    static BitSplit forRules(int rules) {
        return rules >= TiktokenEngine.CL100K && rules <= TiktokenEngine.R50K_NUMBERS
                ? new BitSplit(rules)
                : null;
    }

    // ---- one block's class streams ----

    /** One 64-byte block's bitmaps, bit i for byte i of the block. */
    private static final class Block {
        long lead; // first byte of a character
        long cont; // continuation byte
        long lu; // \p{Lu} \p{Lt}
        long ll; // \p{Ll}
        long lc; // \p{Lm} \p{Lo}: caseless, in both of o200k's case classes
        long mark; // \p{M}
        long letters; // \p{L}
        long word; // [\p{L}\p{M}], o200k's letter
        long n; // \p{N}
        long nl; // [\r\n]
        long sp; // ' '
        long ws; // \s
        long oth; // [^\s\p{L}\p{M}\p{N}], the apostrophe included
        long other; // [^\s\p{L}\p{N}]
        long apo; // '
        long slash; // /
        int owed; // trailing continuation bytes owed past this block

        void clear() {
            lead = cont = lu = ll = lc = mark = letters = word = 0;
            n = nl = sp = ws = oth = other = apo = slash = 0;
            owed = 0;
        }
    }

    // A decoded character's class, beside CharClasses' bits: the literals the rules read.
    private static final int SPACE_CHAR = 1 << 8;
    private static final int APOSTROPHE = 1 << 9;
    private static final int SLASH = 1 << 10;

    /**
     * Classifies {@code blocks} consecutive 64-byte blocks starting at {@code baseStart} into
     * {@code dst[dstOff .. dstOff + blocks - 1]}, keeping vector constants live across the chunk.
     */
    private static int classifyChunk(
            byte[] text,
            int baseStart,
            int blocks,
            int textEnd,
            int seed,
            Block[] dst,
            int dstOff) {
        for (int b = 0; b < blocks; b++) {
            int base = baseStart + (b << 6);
            int len = Math.min(64, textEnd - base);
            Block out = dst[dstOff + b];
            long high = 0;
            long upper = 0;
            long lower = 0;
            long digits = 0;
            long nl = 0;
            long sp = 0;
            long blanks = 0;
            long apo = 0;
            long slash = 0;
            // a constant trip count, 64 / LANES: the JIT unrolls it, and no vector outlives its
            // step
            for (int i = 0; i < 64; i += LANES) {
                int at = base + i;
                ByteVector v =
                        at + LANES <= text.length
                                ? ByteVector.fromArray(BYTES, text, at)
                                : ByteVector.fromArray(
                                        BYTES, text, at, BYTES.indexInRange(at, text.length));
                high |= v.compare(VectorOperators.LT, (byte) 0).toLong() << i;
                upper |=
                        v.compare(VectorOperators.GE, (byte) 'A')
                                        .and(v.compare(VectorOperators.LE, (byte) 'Z'))
                                        .toLong()
                                << i;
                lower |=
                        v.compare(VectorOperators.GE, (byte) 'a')
                                        .and(v.compare(VectorOperators.LE, (byte) 'z'))
                                        .toLong()
                                << i;
                digits |=
                        v.compare(VectorOperators.GE, (byte) '0')
                                        .and(v.compare(VectorOperators.LE, (byte) '9'))
                                        .toLong()
                                << i;
                nl |=
                        v.compare(VectorOperators.EQ, (byte) '\n')
                                        .or(v.compare(VectorOperators.EQ, (byte) '\r'))
                                        .toLong()
                                << i;
                sp |= v.compare(VectorOperators.EQ, (byte) ' ').toLong() << i;
                blanks |=
                        v.compare(VectorOperators.GE, (byte) 0x9)
                                        .and(v.compare(VectorOperators.LE, (byte) 0xD))
                                        .toLong()
                                << i;
                apo |= v.compare(VectorOperators.EQ, (byte) '\'').toLong() << i;
                slash |= v.compare(VectorOperators.EQ, (byte) '/').toLong() << i;
            }
            long inside = len == 64 ? -1L : (1L << len) - 1;
            high &= inside;
            long ascii = ~high & inside;
            out.cont = 0;
            out.lu = upper & ascii;
            out.ll = lower & ascii;
            out.lc = 0;
            out.mark = 0;
            out.n = digits & ascii;
            out.nl = nl & ascii;
            out.sp = sp & ascii;
            out.ws = (sp | blanks) & ascii;
            out.apo = apo & ascii;
            out.slash = slash & ascii;
            out.oth = ascii & ~(out.lu | out.ll | out.n | out.ws);
            int owed = seed >>> 16;
            if ((high | owed) != 0) {
                seed = finishNonAscii(text, base, len, textEnd, seed, high, out);
            } else {
                seed = 0;
            }
            out.owed = seed >>> 16;
            out.lead = inside & ~out.cont;
            out.letters = out.lu | out.ll | out.lc;
            out.word = out.letters | out.mark;
            out.other = out.oth | out.mark;
        }
        return seed;
    }

    private static int finishNonAscii(
            byte[] text, int base, int len, int textEnd, int seed, long high, Block out) {
        long todo = high;
        int owed = seed >>> 16;
        int cls = seed & 0xFFFF;
        if (owed > 0) {
            // the rest of a character the previous block began
            int count = Math.min(owed, len);
            long covered = count == 64 ? -1L : (1L << count) - 1;
            cover(out, cls, covered, covered);
            todo &= ~covered;
            owed -= count;
        }
        while (todo != 0) {
            int p = Long.numberOfTrailingZeros(todo);
            int at = at(text, base + p, textEnd);
            int cp = at & 0x1FFFFF;
            cls = CharClasses.of(cp);
            if (cp == ' ') {
                cls |= SPACE_CHAR;
            } else if (cp == '\'') {
                cls |= APOSTROPHE;
            } else if (cp == '/') {
                cls |= SLASH;
            }
            int length = at >>> 24;
            int count = Math.min(length, len - p);
            long covered = ((1L << count) - 1) << p;
            cover(out, cls, covered, covered & ~(1L << p));
            todo &= ~covered;
            owed = length - count;
        }
        return cls | (owed << 16);
    }

    /**
     * Gives the bytes {@code covered} the class {@code cls}, {@code cont} of them continuations.
     */
    private static void cover(Block out, int cls, long covered, long cont) {
        long keep = ~covered;
        out.lu &= keep;
        out.ll &= keep;
        out.lc &= keep;
        out.mark &= keep;
        out.n &= keep;
        out.nl &= keep;
        out.sp &= keep;
        out.ws &= keep;
        out.oth &= keep;
        out.apo &= keep;
        out.slash &= keep;
        out.cont |= cont;
        if ((cls & CharClasses.LETTER) != 0) {
            boolean upper = (cls & CharClasses.UPPER) != 0;
            boolean lower = (cls & CharClasses.LOWER) != 0;
            if (upper && !lower) {
                out.lu |= covered;
            } else if (lower && !upper) {
                out.ll |= covered;
            } else {
                out.lc |= covered;
            }
        } else if ((cls & CharClasses.MARK) != 0) {
            out.mark |= covered;
        } else if ((cls & CharClasses.NUMBER) != 0) {
            out.n |= covered;
        } else if ((cls & CharClasses.SPACE) != 0) {
            out.ws |= covered;
            if ((cls & CharClasses.NEWLINE) != 0) {
                out.nl |= covered;
            } else if ((cls & SPACE_CHAR) != 0) {
                out.sp |= covered;
            }
        } else {
            out.oth |= covered;
            if ((cls & APOSTROPHE) != 0) {
                out.apo |= covered;
            } else if ((cls & SLASH) != 0) {
                out.slash |= covered;
            }
        }
    }

    /** The code point at {@code i} in the low 21 bits and its byte length above them. */
    static int at(byte[] text, int i, int end) {
        int b0 = text[i];
        if (b0 >= 0) {
            return (1 << 24) | b0;
        }
        if ((b0 & 0xE0) == 0xC0 && i + 1 < end) {
            int b1 = text[i + 1];
            if ((b1 & 0xC0) == 0x80) {
                int cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
                if (cp >= 0x80) {
                    return (2 << 24) | cp;
                }
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < end) {
            int b1 = text[i + 1], b2 = text[i + 2];
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                int cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                if (cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) {
                    return (3 << 24) | cp;
                }
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < end) {
            int b1 = text[i + 1], b2 = text[i + 2], b3 = text[i + 3];
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                int cp =
                        ((b0 & 0x07) << 18)
                                | ((b1 & 0x3F) << 12)
                                | ((b2 & 0x3F) << 6)
                                | (b3 & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    return (4 << 24) | cp;
                }
            }
        }
        return (1 << 24) | 0xFFFD;
    }

    // ---- bitstream primitives ----

    /** Markers of {@code m} moved past the run of {@code c} each sits in, landing excluded. */
    private static long scanthru(long m, long c) {
        return (m + c) & ~c;
    }

    /**
     * Whether a run of {@code c} reaching bit 63 carried a marker of {@code m} out of the block.
     */
    private static boolean carries(long m, long c) {
        return Long.compareUnsigned(m + c, m) < 0;
    }

    /** Markers advanced by one character: one byte, then through the continuation bytes. */
    private static long adv(long m, long cont) {
        return scanthru(m << 1, cont);
    }

    /** From each marker of {@code m}, the span forward to the end of its run of {@code c}. */
    private static long fillToLast(long m, long c) {
        return m == 0 ? 0 : (scanthru(m, c) - m) | m;
    }

    /**
     * Backward: is there a marker of {@code m} at or after this position, in the same run of {@code
     * c}?
     */
    private static long laterInRun(long m, long c) {
        return Long.reverse(fillToLast(Long.reverse(m), Long.reverse(c)));
    }

    /** The run of {@code x} that starts at bit 0. */
    private static long leadRun(long x, long valid) {
        long z = ~x & valid;
        return z == 0 ? valid : (z & -z) - 1;
    }

    /** The run of {@code x} that ends at bit {@code len - 1}, or 0. */
    private static long trailRun(long x, long valid, int len) {
        if ((x & (1L << (len - 1))) == 0) {
            return 0;
        }
        long z = ~x & valid;
        return z == 0 ? valid : valid & ~((1L << (64 - Long.numberOfLeadingZeros(z))) - 1);
    }

    private static long bit(boolean b) {
        return b ? 1 : 0;
    }

    /**
     * A split's blocks and its ring of starts, kept by a caller for its next split instead of
     * allocated per call: a thread's at a time.
     */
    static final class Registers {
        final Block[] chunk = new Block[CHUNK + 1];
        Block pv = new Block();
        final Block empty = new Block();
        final long[] starts = new long[RING];
        Object cachedOwner;
        Run cachedRun;

        Registers() {
            for (int i = 0; i < chunk.length; i++) {
                chunk[i] = new Block();
            }
            empty.clear();
        }
    }

    // ---- the programs ----

    /**
     * One split call's registers: the starts not yet popped and the cross-block carries every
     * grammar has. A grammar is a subclass with its own carries and its rule.
     */
    private abstract static class Run {
        byte[] text;
        int start;
        int end;
        final long[] starts;

        // carried across the block edge
        boolean digitsOpen; // a digit run continues into the next block
        int digitsSince; // digits of its current group consumed so far
        int retractable = -1; // a start a newline further on may retract, absolute, or -1
        long stealPatch; // a start of the previous block found by this one
        long contractionOpens; // bits of the next block a contraction ending in it opens
        long contractionInner; // bits of the next block inside a contraction

        Run(Registers r) {
            this.starts = r.starts;
        }

        void reset(byte[] text, int start, int end) {
            this.text = text;
            this.start = start;
            this.end = end;
            this.digitsOpen = false;
            this.digitsSince = 0;
            this.retractable = -1;
            this.stealPatch = 0;
            this.contractionOpens = 0;
            this.contractionInner = 0;
        }

        /**
         * The starts of the block in hand, the driver keeping the leads; the text's start is open.
         */
        abstract long rule(
                Block pv,
                Block cur,
                Block nx,
                int base,
                int len,
                long valid,
                long lead,
                long lb,
                long eof,
                boolean prevWs);

        // ---- shared rules

        /**
         * Each bit of {@code x} moved back to the lead byte of its character, at most three steps;
         * a character cut by the block edge lands its lead in {@link #stealPatch}, for the previous
         * block.
         */
        final long toLead(long x, long cont, long prevCont) {
            long hi = x;
            long lo = 0;
            for (int i = 0; i < 3; i++) {
                long mHi = hi & cont;
                long mLo = lo & prevCont;
                if ((mHi | mLo) == 0) {
                    break;
                }
                hi = (hi & ~cont) | (mHi >>> 1);
                lo = (lo & ~prevCont) | (mLo >>> 1) | (mHi << 63);
            }
            stealPatch = lo;
            return hi;
        }

        /** `\p{N}{1,cap}`: a group boundary every cap characters from the run's start. */
        final long digitGroups(int cap, Block pv, Block cur, long lead) {
            long n = cur.n;
            long cont = cur.cont;
            boolean prevIsDigit = pv.n < 0;
            long m = n & lead & ~((n << 1) | bit(prevIsDigit));
            if (digitsOpen && prevIsDigit) {
                long s = lead & -lead & n; // the block's first lead, when a digit
                for (int i = (cap - digitsSince % cap) % cap; i > 0; i--) {
                    s = adv(s, cont) & n & lead;
                }
                m |= s;
            }
            long groups = m;
            if ((n & cont) == 0) {
                // every digit is one byte: cap characters on is a shift, against a mask asking
                // that the skipped positions were digits too
                long nk = n;
                for (int i = 1; i < cap; i++) {
                    nk &= n << i;
                }
                while (m != 0) {
                    m = (m << cap) & nk;
                    groups |= m;
                }
            } else {
                while (m != 0) {
                    long e = m;
                    for (int i = 0; i < cap; i++) {
                        e = adv(e, cont) & n & lead;
                    }
                    if (e == 0) {
                        break;
                    }
                    groups |= e;
                    m = e;
                }
            }
            return groups;
        }

        /** Carries the digit run into the next block. */
        final void commitDigits(
                int cap, long groups, Block cur, Block nx, long valid, int len, long lead) {
            long tn = trailRun(cur.n, valid, len);
            digitsOpen = tn != 0 && (nx.n & 1) != 0;
            if (!digitsOpen) {
                digitsSince = 0;
                return;
            }
            long g = groups & tn;
            int counted;
            if (g == 0) {
                counted = digitsSince + Long.bitCount(cur.n & lead & tn);
            } else {
                long fromLastGroup = ~((1L << (63 - Long.numberOfLeadingZeros(g))) - 1);
                counted = Long.bitCount(cur.n & lead & tn & fromLastGroup);
            }
            digitsSince = counted % cap;
        }

        /**
         * `\s*[\r\n]+` versus `\s+(?!\S)`, the one backward rule: the first runs through a
         * whitespace run's last newline, so a piece opens right after it, but a newline arriving in
         * a later block moves which newline is last. Top of a block: a newline inside the run that
         * was open at the edge retracts the start committed for it.
         */
        final void retract(Block cur, long valid, boolean prevWs) {
            if (retractable >= 0
                    && prevWs
                    && (cur.ws & 1) != 0
                    && (cur.nl & leadRun(cur.ws, valid)) != 0) {
                int p = retractable - start;
                starts[(p >>> 6) & (RING - 1)] &= ~(1L << (p & 63));
                retractable = -1;
            }
        }

        /**
         * Bottom of a block: remembers the start a later newline could still retract. {@code
         * absorbed} is what an other-run's tail claimed; a start that tail made cannot be reached
         * back past, since the absorption cut the whitespace run.
         */
        final void commitRetractable(
                long afterNl,
                long absorbed,
                Block cur,
                Block nx,
                int base,
                int len,
                long valid,
                boolean prevWs) {
            long tws = trailRun(cur.ws, valid, len);
            if (tws != 0 && (nx.ws & 1) != 0) {
                long a = afterNl & tws & ~absorbed;
                if (a != 0) {
                    retractable = base + 63 - Long.numberOfLeadingZeros(a);
                } else if (!((tws & 1) != 0 && prevWs)) {
                    retractable = -1; // a fresh run with no newline yet
                }
            } else {
                retractable = -1;
            }
        }

        /**
         * The contraction alternative: `'s` is a piece of its own, so nothing inside it opens one
         * and the character after it does. Apostrophes are rare, so the literal is read at the few
         * marked positions rather than as a stream per letter. Chaining (`'re've`) needs no loop:
         * the character after a contraction is an apostrophe whose predecessor is a letter, a run
         * start already.
         */
        final long contractions(long st, int mode, Block cur, int base) {
            long opens = contractionOpens;
            long inner = contractionInner;
            contractionOpens = 0;
            contractionInner = 0;
            long a = st & cur.apo;
            while (a != 0) {
                int j = Long.numberOfTrailingZeros(a);
                a &= a - 1;
                int p = base + j;
                int k = contractionLength(text, p, end, mode);
                if (k == 0) {
                    continue;
                }
                int hi = j + k; // one past the literal
                if (j + 1 < 64) {
                    long up = hi >= 64 ? -1L : (1L << hi) - 1;
                    inner |= up & ~((1L << (j + 1)) - 1);
                }
                if (hi > 64) {
                    contractionInner |= (1L << (hi - 64)) - 1;
                }
                if (p + k < end) {
                    if (hi < 64) {
                        opens |= 1L << hi;
                    } else {
                        contractionOpens |= 1L << (hi - 64);
                    }
                }
            }
            return (st & ~inner) | opens;
        }
    }

    /** The byte length of the contraction at {@code i}, or 0: the letters decoded as characters. */
    private static int contractionLength(byte[] text, int i, int end, int mode) {
        int p1 = i + 1;
        if (p1 >= end) {
            return 0;
        }
        int a1 = at(text, p1, end);
        int c1 = a1 & 0x1FFFFF;
        if (is(c1, 's', mode) || is(c1, 't', mode) || is(c1, 'm', mode) || is(c1, 'd', mode)) {
            return p1 + (a1 >>> 24) - i;
        }
        int p2 = p1 + (a1 >>> 24);
        if (p2 >= end) {
            return 0;
        }
        int a2 = at(text, p2, end);
        int c2 = a2 & 0x1FFFFF;
        if ((is(c1, 'r', mode) && is(c2, 'e', mode))
                || (is(c1, 'v', mode) && is(c2, 'e', mode))
                || (is(c1, 'l', mode) && is(c2, 'l', mode))) {
            return p2 + (a2 >>> 24) - i;
        }
        return 0;
    }

    /** Whether {@code c} spells {@code lower} in a contraction under {@code mode}. */
    private static boolean is(int c, char lower, int mode) {
        if (c == lower) {
            return true;
        }
        switch (mode) {
            case ASCII_BOTH:
                return c == lower - ('a' - 'A');
            case FOLD:
                return c == lower - ('a' - 'A') || (c == 0x17F && lower == 's');
            default:
                return false;
        }
    }

    /**
     * r50k, GPT-2's byte level: {@code 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
     * ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+}. Every alternative but the contraction is ` ?X+` over a
     * class run, so a piece opens at each run start, pushed back one character when a space sits in
     * front of it. No newline rule: a newline is ordinary whitespace, and may be the stolen
     * character.
     */
    private static final class R50k extends Run {
        private final boolean numbers; // R50K_NUMBERS: a stage before it cut around every digit

        R50k(Registers r, boolean numbers) {
            super(r);
            this.numbers = numbers;
        }

        @Override
        long rule(
                Block pv,
                Block cur,
                Block nx,
                int base,
                int len,
                long valid,
                long lead,
                long lb,
                long eof,
                boolean prevWs) {
            // `\s+(?!\S)` hands the run's last blank to what follows, as a ` ?` prefix if it is a
            // space, else as a piece of its own: either way it opens one, unless it ends the text.
            // With the numbers cut apart, a number ends the text before it, and takes no blank.
            long bkLetters = (cur.letters << 1) | (pv.letters >>> 63);
            long bkOther = (cur.other << 1) | (pv.other >>> 63);
            long bkSp = (cur.sp << 1) | (pv.sp >>> 63);
            long bkWs = (cur.ws << 1) | (pv.ws >>> 63);
            long fwWs = (cur.ws >>> 1) | (nx.ws << 63);
            long ends = eof | (numbers ? (cur.n >>> 1) | (nx.n << 63) : 0);
            long steal = cur.ws & lb & ~ends & ~fwWs;
            if ((cur.cont | pv.cont) != 0) {
                steal = toLead(steal, cur.cont, pv.cont);
            } else {
                stealPatch = 0;
            }
            long nPart = numbers ? cur.n : cur.n & ~((cur.n << 1) | (pv.n >>> 63)) & ~bkSp;
            long st =
                    (cur.letters & ~bkLetters & ~bkSp)
                            | nPart
                            | (cur.other & ~bkOther & ~bkSp)
                            | (cur.ws & ~bkWs)
                            | steal;
            return contractions(st, LOWER, cur, base);
        }
    }

    /**
     * The cl100k family: {@code (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
     * ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+}, with one digit at a time for Qwen2.
     */
    private static final class Cl100k extends Run {
        private final int digitCap;
        private final int contraction;

        // carried across the block edge
        boolean nlRun; // an other-run's [\r\n]* tail is still open
        boolean prevOsf; // the last byte belonged to a piece-opening other char

        Cl100k(Registers r, int digitCap, int contraction) {
            super(r);
            this.digitCap = digitCap;
            this.contraction = contraction;
        }

        @Override
        void reset(byte[] text, int start, int end) {
            super.reset(text, start, end);
            this.nlRun = false;
            this.prevOsf = false;
        }

        @Override
        long rule(
                Block pv,
                Block cur,
                Block nx,
                int base,
                int len,
                long valid,
                long lead,
                long lb,
                long eof,
                boolean prevWs) {
            long curWs = cur.ws;
            long curNl = cur.nl;
            long curCont = cur.cont;
            long bkOther = (cur.other << 1) | (pv.other >>> 63);
            long bkSp = (cur.sp << 1) | (pv.sp >>> 63);
            long bkWs = (curWs << 1) | (pv.ws >>> 63);
            long bkNl = (curNl << 1) | (pv.nl >>> 63);
            long bkLetters = (cur.letters << 1) | (pv.letters >>> 63);
            long fwWs = (curWs >>> 1) | (nx.ws << 63);

            // ` ?[^\s\p{L}\p{N}]+` opens where an other char follows neither an other nor a space
            long oStart = cur.other & lead & ~bkOther & ~bkSp;
            long wsStart = curWs & lead & ~bkWs;
            // `\s+(?!\S)`: the run's last char opens a piece, unless it is a newline, which
            // `\s*[\r\n]+` has already swallowed
            long steal = curWs & ~curNl & lb & ~eof & ~fwWs;
            if ((curCont | pv.cont) != 0) {
                steal = toLead(steal, curCont, pv.cont);
            } else {
                stealPatch = 0;
            }
            // `\s*[\r\n]+` runs through the run's last newline: a piece opens right after it,
            // unless a further newline still follows inside the run
            long afterNl = bkNl & curWs & lead;
            if (afterNl != 0 && curNl != 0) {
                afterNl &= ~laterInRun(curNl, curWs);
            }

            // `[^\r\n\p{L}\p{N}]?\p{L}+`: a letter run right after a piece-opening other char is
            // one piece with it; osf smears each such start over its character's bytes, so "my
            // predecessor opened a piece" is a plain shift
            long carried = bit(prevOsf);
            long osf = fillToLast(((oStart << 1) | carried) & curCont, curCont) | oStart;
            long lStart =
                    cur.letters & lead & ~bkLetters & ~(bkWs & ~bkNl) & ~((osf << 1) | carried);

            // `\p{N}{1,cap}`
            long groups;
            if (cur.n == 0) {
                groups = 0L;
                digitsOpen = false;
                digitsSince = 0;
            } else {
                groups = digitGroups(digitCap, pv, cur, lead);
                commitDigits(digitCap, groups, cur, nx, valid, len, lead);
            }

            // the other-run's `[\r\n]*` tail swallows the newlines right behind it
            long nlM = (bkOther & curNl & lead) | bit(nlRun);
            long nlE = scanthru(nlM, curNl);
            boolean nlCarries = carries(nlM, curNl);
            long nlSpan = nlE - nlM;

            retract(cur, valid, prevWs);

            long st = groups | lStart | oStart | wsStart | afterNl | steal;
            st &= ~nlSpan;
            st |= nlE;

            // ---- carries
            nlRun = nlCarries;
            commitRetractable(afterNl, nlE, cur, nx, base, len, valid, prevWs);
            prevOsf = ((osf >>> (len - 1)) & 1) != 0;

            return contractions(st, contraction, cur, base);
        }
    }

    /**
     * The o200k family: {@code [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}
     * \p{Lo}\p{M}]+(?i:'s|...)?|} the same with {@code +} and {@code *} swapped {@code |\p{N}{1,3}|
     * ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+}. Tekken drops the contraction suffix and
     * takes one digit at a time. cl100k's skeleton; the letter half differs.
     */
    private static final class O200k extends Run {
        private final boolean suffix;
        private final int digitCap;

        // carried across the block edge
        boolean nlRun;
        boolean othEdge; // rule 4's effective oth at the last byte
        boolean letterEdge; // and the adjusted letter there
        boolean markOthOpen; // a mark stretch rule 4 took was still running at the edge
        boolean prevOsf;
        boolean prevAbsorbed; // the last byte was eaten by a [\r\n/]* tail
        boolean lcOpen; // a lowercase run was still open at the edge
        long sfxCarry; // bytes of a contraction suffix that spilled past the edge
        long force; // and the start it opens just past itself, if that landed past the edge
        // just past the last suffix: the apostrophe there is a prefix, not a second suffix, since
        // (?i:...)? applies once
        int sfxEnd = -1;

        // Where the last hand look of each kind stopped, absolute, and what it found there. A
        // later look starts further on: at or before that stop it would end there too.
        int lowerLookEnd = -1;
        boolean lowerFound;
        int caselessLookEnd = -1;
        boolean caselessFound;

        O200k(Registers r, boolean suffix, int digitCap) {
            super(r);
            this.suffix = suffix;
            this.digitCap = digitCap;
        }

        @Override
        void reset(byte[] text, int start, int end) {
            super.reset(text, start, end);
            this.nlRun = false;
            this.othEdge = false;
            this.letterEdge = false;
            this.markOthOpen = false;
            this.prevOsf = false;
            this.prevAbsorbed = false;
            this.lcOpen = false;
            this.sfxCarry = 0L;
            this.force = 0L;
            this.sfxEnd = -1;
            this.lowerLookEnd = -1;
            this.lowerFound = false;
            this.caselessLookEnd = -1;
            this.caselessFound = false;
        }

        @Override
        long rule(
                Block pv,
                Block cur,
                Block nx,
                int base,
                int len,
                long valid,
                long lead,
                long lb,
                long eof,
                boolean prevWs) {
            long cont = cur.cont;
            long curWs = cur.ws;
            long curNl = cur.nl;
            long bkSp = (cur.sp << 1) | (pv.sp >>> 63);
            long bkWs = (curWs << 1) | (pv.ws >>> 63);
            long bkNl = (curNl << 1) | (pv.nl >>> 63);
            long fwWs = (curWs >>> 1) | (nx.ws << 63);
            // Rule 4's `[\r\n/]*` tail: `/` is in both the `+` body and the tail, so one tail
            // run can collect several markers, which is what fillToLast is for.
            long tailCls = curNl | cur.slash;

            // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`. oth is a fixpoint: a mark is in both the letter
            // classes and rule 4's, so a mark rule 4 keeps joins its run, which can suppress a
            // later oStart and demote further marks. Monotone and bounded by the marks in the
            // block; with no marks it settles on the first pass.
            long oth = cur.oth;
            long oStart;
            long osf;
            long markOth;
            long nlE;
            long nlSpan;
            boolean nlCarries;
            long prevOsfBit = bit(prevOsf);
            long edge = bit(othEdge && !prevAbsorbed);
            while (true) {
                long bkOth = (oth << 1) | bit(othEdge);
                // the carried marker is not masked with the tail class: if bit 0 is not in it,
                // the tail landed there and that position opens a piece
                long nlM = (bkOth & curNl & lead) | bit(nlRun);
                nlE = scanthru(nlM, tailCls);
                nlCarries = carries(nlM, tailCls);
                nlSpan = fillToLast(nlM & tailCls, tailCls);
                // a char absorbed by a tail is not part of the `+` body, so an other after it
                // opens a fresh run
                long oPrev = oth & ~nlSpan;
                oStart = oth & lead & ~nlSpan & ~((oPrev << 1) | edge) & ~bkSp;
                // `[^\r\n\p{L}\p{N}]?` before a letter run, smeared across its character
                osf = fillToLast(((oStart << 1) | prevOsfBit) & cont, cont) | oStart;
                // Which arm claims a mark? Only one inside rule 4's `+` body is contested, and
                // the letter arm takes at most one char as its prefix, so it can only claim a
                // stretch right after the run's first char: `!́a` is one piece, `!!́a` is `!!́`
                // then `a`.
                long contested = fillToLast(((oPrev << 1) | edge) & cur.mark & lead, cur.mark);
                long claimed = fillToLast(((osf << 1) | prevOsfBit) & cur.mark & lead, cur.mark);
                markOth = contested & ~claimed;
                if (markOthOpen) {
                    // a stretch rule 4 already took, still running at the edge: its lead is in
                    // the previous block, out of contested's sight
                    markOth |= leadRun(cur.mark, valid);
                }
                long grown = cur.oth | markOth;
                if (grown == oth) {
                    break;
                }
                oth = grown;
            }
            long letter = cur.word & ~markOth;
            long bkLetter = (letter << 1) | bit(letterEdge);

            long wsStart = curWs & lead & ~bkWs;
            long steal = curWs & ~curNl & lb & ~eof & ~fwWs;
            if ((cont | pv.cont) != 0) {
                steal = toLead(steal, cont, pv.cont);
            } else {
                stealPatch = 0;
            }
            long afterNl = bkNl & curWs & lead;
            if (afterNl != 0 && curNl != 0) {
                afterNl &= ~laterInRun(curNl, curWs);
            }

            long lStart = letter & lead & ~bkLetter & ~(bkWs & ~bkNl) & ~((osf << 1) | prevOsfBit);

            // The contraction suffix `(?i:'s|...)?`, resolved first because its letters belong
            // to the piece before it.
            long sfx = sfxCarry;
            long sfxOpen = force;
            sfxCarry = 0;
            force = 0;
            if (suffix) {
                long a = cur.apo & lead & bkLetter;
                while (a != 0) {
                    int j = Long.numberOfTrailingZeros(a);
                    a &= a - 1;
                    int p = base + j;
                    if (p == sfxEnd) {
                        continue; // its predecessor is inside a suffix: `?` applies once
                    }
                    int k = contractionLength(text, p, end, FOLD);
                    if (k == 0) {
                        continue;
                    }
                    sfxEnd = p + k;
                    int hi = j + k;
                    long inb = hi >= 64 ? -1L : (1L << hi) - 1;
                    sfx |= inb & ~((1L << j) - 1);
                    if (hi > 64) {
                        sfxCarry |= (1L << (hi - 64)) - 1;
                    }
                    // the suffix ends its piece, so the next char opens one: nothing else would,
                    // since it sits mid-run
                    if (p + k < end) {
                        if (hi < 64) {
                            sfxOpen |= 1L << hi;
                        } else {
                            force |= 1L << (hi - 64);
                        }
                    }
                }
            }

            // The letter alternation `[UC]*[LC]+ | [UC]+[LC]*`: every piece is one maximal
            // uc-run followed by one maximal lc-run, so the phase inside a letter run flips at
            // its first strictly lowercase char, and an uppercase after one opens a new piece.
            // Every lowercase marker scanned through lc lands on exactly that uppercase.
            long lalt = letter & ~sfx;
            // the gate: a run splits only where an uppercase sits after a letter, so most text
            // skips the case algebra
            long caseGate = cur.lu & lead & bkLetter;
            long uc = lalt & ~cur.ll;
            long lc = lalt & ~cur.lu;
            long cm = (cur.lc | cur.mark) & lalt;
            long mm = (cur.ll & lalt) | bit(lcOpen);
            long f = scanthru(mm, lc);
            lcOpen = carries(mm, lc);
            long ltIn = f & lalt;
            // the one backtrack: the first arm needs a lowercase after `uc*`, so a uc-run that
            // ends the letter run cuts after its last caseless char (`ʰABC` is `ʰ`, `ABC`)
            long ltCut = 0;
            if (caseGate != 0) {
                long word = cur.word;
                long ucRaw = word & ~cur.ll;
                long la = laterInRun(cur.ll, word);
                long ca = laterInRun((cur.lc | cur.mark) & word, ucRaw);
                // a run leaving the block inherits the answer from what follows it
                if (word < 0 && laterLowercase(nx, base)) {
                    la |= trailRun(word, valid, len);
                }
                if (ucRaw < 0 && laterCaseless(nx, base)) {
                    ca |= trailRun(ucRaw, valid, len);
                }
                ltCut = uc & lead & ((cm << 1) | bit((pv.lc | pv.mark) < 0)) & ~ca & ~la;
            }

            long groups;
            if (cur.n == 0) {
                groups = 0L;
                digitsOpen = false;
                digitsSince = 0;
            } else {
                groups = digitGroups(digitCap, pv, cur, lead);
                commitDigits(digitCap, groups, cur, nx, valid, len, lead);
            }

            retract(cur, valid, prevWs);

            long st = groups | lStart | ltIn | ltCut | oStart | wsStart | afterNl | steal;
            st &= ~nlSpan;
            st |= nlE;
            st &= ~sfx; // nothing inside a contraction suffix opens a piece
            st |= sfxOpen;

            // ---- carries
            nlRun = nlCarries;
            prevAbsorbed = ((nlSpan >>> (len - 1)) & 1) != 0;
            commitRetractable(afterNl, nlE, cur, nx, base, len, valid, prevWs);
            prevOsf = ((osf >>> (len - 1)) & 1) != 0;
            othEdge = ((oth >>> (len - 1)) & 1) != 0;
            letterEdge = ((letter >>> (len - 1)) & 1) != 0;
            markOthOpen = ((markOth >>> (len - 1)) & 1) != 0;
            return st;
        }

        /** Whether the letter run going on at the next block's first byte has a lowercase in it. */
        private boolean laterLowercase(Block nx, int base) {
            if ((nx.word & 1) == 0) {
                return false;
            }
            if ((laterInRun(nx.ll, nx.word) & 1) != 0) {
                return true;
            }
            int nxLen = Math.min(64, end - base - 64);
            long nxValid = nxLen == 64 ? -1L : (1L << nxLen) - 1;
            if (leadRun(nx.word, nxValid) != nxValid) {
                return false;
            }
            // the run leaves the next block too: look by hand, past the character it ends in,
            // unless the last look went past there
            int i = base + 64 + nxLen + nx.owed;
            if (i <= lowerLookEnd) {
                return lowerFound;
            }
            boolean found = false;
            while (i < end) {
                int at = at(text, i, end);
                int cls = CharClasses.of(at & 0x1FFFFF);
                if ((cls & (CharClasses.LETTER | CharClasses.MARK)) == 0) {
                    break;
                }
                if ((cls & (CharClasses.LOWER | CharClasses.UPPER)) == CharClasses.LOWER) {
                    found = true;
                    break;
                }
                i += at >>> 24;
            }
            lowerLookEnd = i;
            lowerFound = found;
            return found;
        }

        /** Whether the uc-run going on at the next block's first byte has a caseless char in it. */
        private boolean laterCaseless(Block nx, int base) {
            long uc = nx.word & ~nx.ll;
            if ((uc & 1) == 0) {
                return false;
            }
            if ((laterInRun((nx.lc | nx.mark) & nx.word, uc) & 1) != 0) {
                return true;
            }
            int nxLen = Math.min(64, end - base - 64);
            long nxValid = nxLen == 64 ? -1L : (1L << nxLen) - 1;
            if (leadRun(uc, nxValid) != nxValid) {
                return false;
            }
            int i = base + 64 + nxLen + nx.owed;
            if (i <= caselessLookEnd) {
                return caselessFound;
            }
            boolean found = false;
            while (i < end) {
                int at = at(text, i, end);
                int cls = CharClasses.of(at & 0x1FFFFF);
                if ((cls & (CharClasses.LETTER | CharClasses.MARK)) == 0) {
                    break;
                }
                int cased = cls & (CharClasses.LOWER | CharClasses.UPPER);
                if (cased == CharClasses.LOWER) {
                    break; // a lowercase ends the uc-run
                }
                if (cased == (CharClasses.LOWER | CharClasses.UPPER)) {
                    found = true;
                    break;
                }
                i += at >>> 24;
            }
            caselessLookEnd = i;
            caselessFound = found;
            return found;
        }
    }

    private Run run(byte[] text, int start, int end, Registers r) {
        Run cached = r.cachedRun;
        if (r.cachedOwner != this || cached == null) {
            cached = createRun(r);
            r.cachedOwner = this;
            r.cachedRun = cached;
        }
        cached.reset(text, start, end);
        return cached;
    }

    private Run createRun(Registers r) {
        switch (rules) {
            case TiktokenEngine.CL100K:
                return new Cl100k(r, 3, FOLD);
            case TiktokenEngine.CL100K_ASCII:
                return new Cl100k(r, 3, ASCII_BOTH);
            case TiktokenEngine.QWEN2:
                return new Cl100k(r, 1, FOLD);
            case TiktokenEngine.QWEN2_ASCII:
                return new Cl100k(r, 1, ASCII_BOTH);
            case TiktokenEngine.R50K:
                return new R50k(r, false);
            case TiktokenEngine.R50K_NUMBERS:
                return new R50k(r, true);
            case TiktokenEngine.O200K:
                return new O200k(r, true, 3);
            case TiktokenEngine.TEKKEN:
                return new O200k(r, false, 1);
            default:
                throw new IllegalStateException("rules " + rules);
        }
    }

    // ---- driving the blocks and popping the pieces ----

    /** Whether the whitespace run open at {@code i} has a newline from there on. */
    private static boolean newlineInRun(byte[] text, int i, int end) {
        while (i < end) {
            int at = at(text, i, end);
            int cls = CharClasses.of(at & 0x1FFFFF);
            if ((cls & CharClasses.SPACE) == 0) {
                return false;
            }
            if ((cls & CharClasses.NEWLINE) != 0) {
                return true;
            }
            i += at >>> 24;
        }
        return false;
    }

    /**
     * Cuts pieces from {@code text[start, end)} into {@code ends}, each entry the end of one piece,
     * until the array is full or the text ends; returns how many. {@code start} must be a piece
     * boundary. The blocks are loaded whole, so bytes past {@code end} may be read, but they do not
     * affect the result. Works in the caller's {@code registers}, one split at a time.
     */
    int split(byte[] text, int start, int end, int[] ends, Registers registers) {
        if (end <= start) {
            return 0;
        }
        Run run = run(text, start, end, registers);
        try {
            Block[] chunk = registers.chunk;
            Block pv = registers.pv;
            pv.clear();
            Block empty = registers.empty;
            long[] starts = run.starts;
            int nblk = (end - start + 63) >>> 6;
            int seed = classifyChunk(text, start, 1, end, 0, chunk, 0);
            int n = 0;
            int popped = 0; // blocks whose starts are out
            for (int cStart = 0; cStart < nblk; ) {
                int cLen = Math.min(CHUNK, nblk - cStart);
                int nextToClassify = Math.min(cLen, nblk - 1 - cStart);
                if (nextToClassify > 0) {
                    seed =
                            classifyChunk(
                                    text,
                                    start + ((cStart + 1) << 6),
                                    nextToClassify,
                                    end,
                                    seed,
                                    chunk,
                                    1);
                }
                for (int j = 0; j < cLen; j++) {
                    int bi = cStart + j;
                    Block cur = chunk[j];
                    boolean last = bi == nblk - 1;
                    Block nx = last ? empty : chunk[j + 1];
                    int base = start + (bi << 6);
                    int len = Math.min(64, end - base);
                    long valid = len == 64 ? -1L : (1L << len) - 1;
                    long lead = cur.lead;
                    long eof = last ? 1L << (len - 1) : 0;
                    long fwLead = (lead >>> 1) | (nx.lead << 63);
                    long lb = (fwLead & valid) | eof;
                    boolean prevWs = pv.ws < 0;
                    long st = run.rule(pv, cur, nx, base, len, valid, lead, lb, eof, prevWs) & lead;
                    starts[bi & (RING - 1)] = st;
                    if (bi > 0) {
                        starts[(bi - 1) & (RING - 1)] |= run.stealPatch;
                    }
                    // A block's starts are final once the next block has run, except one a newline
                    // further on may still retract: nothing from it on is popped until it is
                    // decided.
                    if (run.retractable >= 0 && bi + 2 - popped > RING) {
                        // the whitespace run outgrew the ring: decide it by looking ahead by hand,
                        // from the first character that starts in the next block
                        int next = base + len + Long.numberOfTrailingZeros(~nx.cont);
                        if (newlineInRun(text, next, end)) {
                            int p = run.retractable - start;
                            starts[(p >>> 6) & (RING - 1)] &= ~(1L << (p & 63));
                        }
                        run.retractable = -1;
                        n = popStarts(starts, popped, bi, start, ends, n);
                        if (n == ends.length) {
                            return n;
                        }
                        popped = bi;
                    }
                    pv = cur;
                }
                int lastBi = cStart + cLen - 1;
                int limit = lastBi == nblk - 1 ? nblk : lastBi;
                if (run.retractable >= 0) {
                    limit = Math.min(limit, (run.retractable - start) >>> 6);
                }
                if (popped < limit) {
                    n = popStarts(starts, popped, limit, start, ends, n);
                    if (n == ends.length) {
                        return n;
                    }
                    popped = limit;
                }
                cStart += cLen;
                if (cStart < nblk) {
                    // Swap out the previous block (`chunk[cLen - 1]`) and bring the
                    // already-classified `chunk[cLen]` into `chunk[0]`, keeping `{registers.pv} U
                    // chunk[0..CHUNK]` disjoint.
                    Block oldPv = registers.pv;
                    registers.pv = pv;
                    chunk[cLen - 1] = oldPv;
                    Block nextCur = chunk[cLen];
                    chunk[cLen] = chunk[0];
                    chunk[0] = nextCur;
                }
            }
            if (n < ends.length) {
                ends[n++] = end;
            }
            return n;
        } finally {
            run.text = null;
        }
    }

    private static int popStarts(
            long[] starts, int popped, int limit, int start, int[] ends, int n) {
        int cap = ends.length;
        if (n < 0) {
            return n;
        }
        for (; popped < limit; popped++) {
            long bits = starts[popped & (RING - 1)];
            if (popped == 0) {
                bits &= ~1L; // the piece that is open at start
            }
            if (bits == 0L) {
                continue;
            }
            int at = start + (popped << 6);
            if (Width.BITS >= 256 && n + 64 <= cap) {
                IntVector vBase = IntVector.broadcast(I256, at);
                IntVector vStep = IntVector.broadcast(I256, 8);
                int m0 = (int) bits & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m0 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m0);
                vBase = vBase.add(vStep);
                int m1 = (int) (bits >>> 8) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m1 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m1);
                vBase = vBase.add(vStep);
                int m2 = (int) (bits >>> 16) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m2 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m2);
                vBase = vBase.add(vStep);
                int m3 = (int) (bits >>> 24) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m3 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m3);
                vBase = vBase.add(vStep);
                int m4 = (int) (bits >>> 32) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m4 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m4);
                vBase = vBase.add(vStep);
                int m5 = (int) (bits >>> 40) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m5 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m5);
                vBase = vBase.add(vStep);
                int m6 = (int) (bits >>> 48) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m6 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m6);
                vBase = vBase.add(vStep);
                int m7 = (int) (bits >>> 56) & 0xFF;
                IntVector.fromArray(I256, POP_LUT, m7 << 3).add(vBase).intoArray(ends, n);
                n += Integer.bitCount(m7);
                continue;
            }
            int bc = Long.bitCount(bits);
            if (n + bc <= cap) {
                int end4 = n + (bc & ~3);
                for (; n < end4; n += 4) {
                    int p0 = at + Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    int p1 = at + Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    int p2 = at + Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    int p3 = at + Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    ends[n] = p0;
                    ends[n + 1] = p1;
                    ends[n + 2] = p2;
                    ends[n + 3] = p3;
                }
                int rem = bc & 3;
                if (rem > 0) {
                    ends[n++] = at + Long.numberOfTrailingZeros(bits);
                    if (rem > 1) {
                        bits &= bits - 1;
                        ends[n++] = at + Long.numberOfTrailingZeros(bits);
                        if (rem > 2) {
                            bits &= bits - 1;
                            ends[n++] = at + Long.numberOfTrailingZeros(bits);
                        }
                    }
                }
                if (n == cap) {
                    return n;
                }
            } else {
                while (bits != 0) {
                    int pos = at + Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    if (n == cap) {
                        return n; // the caller comes back to the piece that is open
                    }
                    ends[n++] = pos;
                }
            }
        }
        return n;
    }
}

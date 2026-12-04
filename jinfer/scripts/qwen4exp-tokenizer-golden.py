#!/usr/bin/env python3
"""Writes jinfer-qwen4exp's tokenizer golden: llama.cpp's ids, special tokens parsed.

    python3 qwen4exp-tokenizer-golden.py <qwen4exp-oracle> <model.gguf> \
        ../jinfer-qwen4exp/src/test/resources/qwen4exp/tokenizer-golden.txt

qwen4exp-oracle.sh runs it; the oracle binary is qwen4exp-oracle.cpp's.
"""
import subprocess, sys, os, struct, tempfile
oracle, model, out = sys.argv[1:4]
cases = [
 "Hello, world!", "The quick brown fox jumps over the lazy dog.", " leading space", "trailing space ", "  two  spaces  ",
 "\ttab\tseparated\n", "line one\nline two\r\nline three\n\n\nend", "", " ", "\n", "\n\n", "a", "I'm, you're, they'll, we've, it's, I'd, DON'T",
 "x = 3.14159e-10; y = 0x1F; z = 1_000_000", "12345678901234567890", "3 + 4 = 7, 100% sure",
 "def f(x):\n    return [i ** 2 for i in range(x) if i % 2 == 0]\n", "#include <stdio.h>\nint main(void) { printf(\"%d\\n\", 42); return 0; }",
 "{\"name\": \"qwen\", \"values\": [1, 2.5, null, true]}", "SELECT * FROM t WHERE a <> 'b' -- comment", "https://example.com/path?q=1&r=two#frag",
 "café naïve résumé coöperate", "Straße Ångström ñandú", "é ä ô (combining)", "Διάφορα ελληνικά", "Привет, мир!",
 "你好，世界！今天天气怎么样？", "日本語のテキストです。カタカナもあります。", "한국어 문장입니다.", "مرحبا بالعالم", "שלום עולם", "สวัสดีชาวโลก", "नमस्ते दुनिया",
 "\U0001F600 \U0001F680\U0001F30D \U0001F468‍\U0001F469‍\U0001F467‍\U0001F466 \U0001F44D\U0001F3FD ❤️", "∑ ∫ ∞ ≠ ≤ → ± ½", "mixed 中文 and English 和 123 \U0001F389",
 "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi!<|im_end|>", "<|endoftext|><|im_start|><|im_end|><|vision_start|><|image_pad|><|vision_end|>",
 "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", "<think>reasoning</think> <tools></tools> <tool_response>ok</tool_response>",
 "<|im_start|> not special: <|im_start |> < |im_end|> <|unknown_token|>", "a" * 300, " " * 37, "\n" * 9 + "x", "ab cd ef​gh﻿ij", "Cumhuriyeti indivisibility antidisestablishmentarianism",
 "tabs\t\t\tand   spaces \n \n  \n", "!!!???...,,,;;;:::---___===+++***///\\\\\\|||~~~^^^", "\x00\x01\x02 control \x7f\x1b[0m",
]
with open(out, "w", encoding="utf-8") as f:
    f.write("# Token ids of llama.cpp (specials parsed) for the qwen4 tokenizer of Qwen4-35B-A3B.\n")
    f.write("# One case per line: the text as hex of its UTF-8 bytes, a tab, the ids.\n")
    f.write("# Regenerate with jinfer/scripts/qwen4exp-oracle.sh; never edit by hand.\n")
    for text in cases:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.txt")
        open(p, "wb").write(text.encode("utf-8"))
        subprocess.run([oracle, "tokens", model, p, d], check=True, capture_output=True)
        raw = open(os.path.join(d, "tokens.i32"), "rb").read()
        ids = struct.unpack("<%di" % (len(raw) // 4), raw)
        f.write(text.encode("utf-8").hex() + "\t" + " ".join(map(str, ids)) + "\n")
print(len(cases), "cases")

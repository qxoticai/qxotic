#!/usr/bin/env python3
"""Writes jinfer-qwen4exp's reply golden from the reference parser Qwen ships.

    python3 qwen4exp-reply-golden.py <Qwen/Qwen4-35B-A3B checkout> \
        > ../jinfer-qwen4exp/src/test/resources/qwen4exp/reply-golden.txt

Each line is one generated reply: whether the prompt left thinking open (1) or closed it (0), a
tab, the ids the model would emit after the prompt, a tab, and what encoding_qwen4.py's
parse_assistant_response_ids makes of them as JSON. Needs transformers, tiktoken and xgrammar.
"""
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
parse = sys.modules[type(tok).__module__.rsplit(".", 1)[0] + ".encoding_qwen4"].parse_assistant_response_ids


def call(name, **parameters):
    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % item for item in parameters.items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (name, body)


replies = [
    (1, "The user greets me.</think>Hello!<|im_end|>"),
    (1, "</think>Hi<|im_end|>"),
    (1, "\nLine one.\nLine two.\n</think>\n\nAnswer with spaces  \n<|im_end|>"),
    (0, "Four<|im_end|>"),
    (0, "  padded \n\n<|im_end|>"),
    (0, "Unicode ñ漢字 🙂 and <b>markup</b> stay text<|im_end|>"),
    (0, "no terminator"),
    (1, "Weather.</think>Checking." + call("get_weather", city="Paris") + "<|im_end|>"),
    (0, call("get_weather", city="São Paulo", days="[1, 2]") + "<|im_end|>"),
    (0, call("now") + "<|im_end|>"),
    (1, "Two lookups.</think>" + call("get_weather", city="Paris") + call("get_weather", city="Oslo") + "<|im_end|>"),
    (0, call("f", zip="75001", ratio="0.5", flag="true", none="null", text="hello world") + "<|im_end|>"),
    (0, call("f", obj='{"a": [1, {"b": null}], "c": "d"}', quoted='"already quoted"') + "<|im_end|>"),
    (0, call("f", code="def f(x):\n    return x\n\nprint(f(1))", padded="  two spaces  ") + "<|im_end|>"),
    (0, call("f", empty="") + "<|im_end|>"),
    (0, "Before." + call("a", x="1") + call("b", y="z") + "<|im_end|>"),
]
print("# What Qwen's reference parser (encoding_qwen4.py) makes of a generated reply:")
print("# thinking <TAB> reply ids <TAB> JSON. Regenerate with jinfer/scripts/qwen4exp-reply-golden.py.")
for thinking, text in replies:
    ids = tok.encode(text, allow_special_tokens=True)
    prefill = tok.encode("<think>" if thinking else "<think></think>", allow_special_tokens=True)
    parsed = parse(prefill + ids, tok)
    print("%d\t%s\t%s" % (thinking, " ".join(map(str, ids)), json.dumps(parsed, ensure_ascii=False)))

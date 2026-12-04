#!/usr/bin/env python3
"""Writes jinfer-qwen4exp's chat-template golden from a running llama-server.

    llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf --jinja --port 18431 &
    python3 qwen4exp-template-golden.py http://localhost:18431 \
        > ../jinfer-qwen4exp/src/test/resources/qwen4exp/template-golden.txt

Each line is one request (messages, tools, chat_template_kwargs) as JSON, a tab, and the ids
llama.cpp gives it: /apply-template renders the GGUF's Jinja, /tokenize parses special tokens.
"""
import json
import sys
import urllib.request

base = sys.argv[1]


def post(path, body):
    request = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    return json.load(urllib.request.urlopen(request))


weather = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": 'Get the weather for a city, e.g. "Paris"',
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}
# every tool states its parameters: the server adds an empty "parameters" to one that does not
now = {
    "type": "function",
    "function": {
        "name": "now",
        "description": "Current time, UTC",
        "parameters": {"type": "object", "properties": {}},
    },
}


def call(id, name, arguments):
    return {
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


user = {"role": "user", "content": "What is the weather in Paris?"}
plain = [
    [{"role": "user", "content": "Hello"}],
    [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Unicode ñ漢字 🙂"}],
    [
        {"role": "system", "content": "You are terse."},
        {"role": "developer", "content": "Answer in French."},
        {"role": "user", "content": "2+2?"},
    ],
    [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "Four"},
        {"role": "user", "content": "3+3?"},
    ],
    [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "The user wants a sum.", "content": "Four"},
        {"role": "user", "content": "3+3?"},
    ],
]
tooled = [
    [user],
    [{"role": "system", "content": "Use the tools."}, user],
    [
        user,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                call(
                    "a",
                    "get_weather",
                    {
                        "city": "Paris",
                        "days": 3,
                        "detail": True,
                        "ratio": 0.5,
                        "options": {"unit": "C", "hours": [6, 12]},
                        "note": 'line one\nline "two"',
                    },
                )
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "18C, sunny"},
    ],
    [
        user,
        {
            "role": "assistant",
            "reasoning_content": "Two lookups.",
            "content": "Let me check.",
            "tool_calls": [call("a", "get_weather", {"city": "Paris"}), call("b", "now", {})],
        },
        {"role": "tool", "tool_call_id": "b", "content": "12:00"},
        {"role": "tool", "tool_call_id": "a", "content": "18C, sunny"},
        {"role": "assistant", "content": "18C and noon."},
        {"role": "user", "content": "Thanks"},
    ],
]
requests = []
for kwargs in ({}, {"enable_thinking": False}, {"enable_thinking": True}):
    requests += [{"messages": m, "chat_template_kwargs": kwargs} for m in plain]
    requests += [
        {"messages": m, "tools": [weather, now], "chat_template_kwargs": kwargs} for m in tooled
    ]
for effort in ("xhigh", "high", "low", "off"):
    # the server always states enable_thinking, which the template refuses beside a contrary effort
    kwargs = {"reasoning_effort": effort, "enable_thinking": effort != "off"}
    requests.append({"messages": plain[4], "chat_template_kwargs": kwargs})
    requests.append({"messages": tooled[3], "tools": [weather], "chat_template_kwargs": kwargs})

print("# llama.cpp's ids for the GGUF chat template: request JSON <TAB> ids.")
print("# Regenerate with jinfer/scripts/qwen4exp-template-golden.py against llama-server --jinja.")
for request in requests:
    prompt = post("/apply-template", request)["prompt"]
    ids = post("/tokenize", {"content": prompt, "parse_special": True})["tokens"]
    print(json.dumps(request, ensure_ascii=False) + "\t" + " ".join(map(str, ids)))

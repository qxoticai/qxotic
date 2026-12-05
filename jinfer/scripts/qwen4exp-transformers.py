#!/usr/bin/env python3
"""Runs Hugging Face transformers' Qwen4 on the oracle prompts, as a second reference.

    python3 qwen4exp-transformers.py <Qwen/Qwen4-35B-A3B checkout> <test-fixtures/qwen4exp/oracle> \
        short long greedy-1 ...

For every prompt it reads <oracle>/Q8_0/<prompt>/tokens.i32, runs the forward in one batch and
writes <oracle>/HF/<prompt>: logits.f32, l_last-<layer>.t (the wide residual after each block) and
ffn_moe_topk-<layer>.t (the routed experts), in qwen4exp-oracle.cpp's formats. It then prints how
far llama.cpp's Q8_0 and Q4_K_M dumps sit from it.

    python3 qwen4exp-transformers.py <checkout> <llama-perplexity base file> perplexity <out> [chunks]

scores the chunks of a llama-perplexity --kl-divergence-base file instead and writes its own
distributions for them in that format, for llama-perplexity --kl-divergence and jinfer-bench's
Divergence to grade a quantized file against the checkpoint.

The checkpoint is 114 GB of BF16 and has to run in less RAM than that: the routed experts and the
n-gram table stay memory-mapped BF16 and are widened row by row as they are read, everything else
is widened to F32 up front. Activations are F32 throughout, so the only rounding is the weights'.
Needs transformers >= 5.26, torch, safetensors, and tiktoken + xgrammar for the tokenizer.
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

checkpoint, oracle, prompts = sys.argv[1], sys.argv[2], sys.argv[3:]
torch.set_grad_enabled(False)


class ShardedEmbedding(nn.Module):
    """The n-gram table as the checkpoint stores it: row shards, read where they lie."""

    def __init__(self, shards):
        super().__init__()
        self.shards = shards
        self.starts = torch.tensor(np.cumsum([0] + [s.shape[0] for s in shards]))
        self.weight = torch.zeros(1)  # what the caller asks the device of

    def forward(self, ids):
        shard = torch.searchsorted(self.starts, ids.flatten(), right=True) - 1
        rows = [self.shards[s][i - self.starts[s]] for s, i in zip(shard.tolist(), ids.flatten())]
        return torch.stack(rows).float().reshape(*ids.shape, -1)


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Qwen4MoeTextExperts.forward with the picked experts widened to F32."""
    out = torch.zeros_like(hidden_states)
    for expert in top_k_index.unique().tolist():
        token, slot = torch.where(top_k_index == expert)
        gate, up = (hidden_states[token] @ self.gate_up_proj[expert].float().T).chunk(2, dim=-1)
        down = (self.act_fn(gate) * up) @ self.down_proj[expert].float().T
        out.index_add_(0, token, down * top_k_weights[token, slot, None])
    return out


hf.Qwen4MoeTextExperts.forward = experts_forward


def load():
    config = AutoConfig.from_pretrained(checkpoint)
    with torch.device("meta"):
        model = hf.Qwen4MoeForConditionalGeneration(config)
    index = json.load(open(os.path.join(checkpoint, "model.safetensors.index.json")))["weight_map"]
    files = {name: safe_open(os.path.join(checkpoint, name), "pt") for name in set(index.values())}
    shards = {}
    for key, file in index.items():
        if key.startswith("mtp."):
            continue  # transformers ignores the draft block too
        tensor = files[file].get_tensor(key)
        if ".ngram_embedding.shard_" in key:
            prefix, _, rest = key.partition(".ngram_embedding.shard_")
            shards.setdefault(prefix, {})[int(rest.split(".")[0])] = tensor
            continue
        if not key.endswith(("experts.gate_up_proj", "experts.down_proj")) and tensor.is_floating_point():
            tensor = tensor.float()
        owner, _, name = key.rpartition(".")
        module = model.get_submodule(owner)
        if name in module._parameters:
            module._parameters[name] = nn.Parameter(tensor, requires_grad=False)
        else:
            module._buffers[name] = tensor
    for prefix, parts in shards.items():
        model.get_submodule(prefix).ngram_embedding = ShardedEmbedding([parts[i] for i in sorted(parts)])
    # what the checkpoint does not carry: the rotary tables
    text, vision = model.model.language_model, model.model.visual
    text.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config.text_config)
    vision.rotary_emb = hf.Qwen4MoeVisionRotaryEmbedding(config.vision_config)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    assert not left, left
    return model.eval()


def write_tensor(path, array):
    """qwen4exp-oracle.cpp's .t: ne[4] in ggml order (ne[0] fastest), then F32."""
    array = np.ascontiguousarray(array, dtype=np.float32)
    ne = list(reversed(array.shape)) + [1] * (4 - array.ndim)
    with open(path, "wb") as f:
        f.write(struct.pack("<4q", *ne))
        f.write(array.tobytes())


def read_tensor(path):
    raw = open(path, "rb").read()
    ne = struct.unpack("<4q", raw[:32])
    return np.frombuffer(raw[32:], dtype=np.float32).reshape(-1, ne[0])


def score(expected, actual):
    """Largest error relative to the reference's largest magnitude, and the worst row cosine."""
    cos = (expected * actual).sum(-1) / np.sqrt((expected**2).sum(-1) * (actual**2).sum(-1))
    return "maxRel %.2e minCos %.6f" % (np.abs(expected - actual).max() / np.abs(expected).max(), cos.min())


def perplexity_base(model, base, out, limit):
    """llama-perplexity's file: the header and tokens, then per scored position a scale, an offset
    and every token's log-probability in 16 bits, floored 16 under the largest."""
    with open(base, "rb") as f:
        assert f.read(8) == b"_logits_", base
        context, vocab, chunks = struct.unpack("<3i", f.read(12))
        chunks = min(chunks, limit)
        tokens = np.frombuffer(f.read(4 * context * chunks), dtype=np.int32).reshape(chunks, context)
    with open(out, "wb") as f:
        f.write(b"_logits_" + struct.pack("<3i", context, vocab, chunks) + tokens.tobytes())
        for chunk in tokens:
            logits = model(input_ids=torch.tensor(chunk[None].astype(np.int64)), use_cache=False).logits[0]
            logits = logits[context // 2 : context - 1].double()
            assert logits.shape[1] == vocab, logits.shape
            top = logits.max(-1, keepdim=True).values
            low = torch.maximum(logits.min(-1, keepdim=True).values, top - 16)
            scale = ((top - low) / 65535).float()
            offset = (low - torch.logsumexp(logits, -1, keepdim=True)).float()
            levels = torch.where(logits > low, torch.round((logits - low) / scale), 0.0).numpy().astype(np.uint16)
            for row in range(len(levels)):
                f.write(struct.pack("<2f", scale[row], offset[row]) + levels[row].tobytes() + b"\0\0" * (vocab % 2))
            f.flush()
            print("chunk done", flush=True)


model = load()
if prompts[0] == "perplexity":
    perplexity_base(model, oracle, prompts[1], int(prompts[2]) if len(prompts) > 2 else 1 << 30)
    sys.exit()
text = model.model.language_model
for prompt in prompts:
    tokens = np.fromfile(os.path.join(oracle, "Q8_0", prompt, "tokens.i32"), dtype=np.int32)
    out = os.path.join(oracle, "HF", prompt)
    os.makedirs(out, exist_ok=True)
    residual, routed, hooks = {}, {}, []
    for i, layer in enumerate(text.layers):
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: residual.__setitem__(i, o[0].unflatten(-1, (-1, m.mlp.gate.weight.shape[1])).numpy())))
        hooks.append(layer.mlp.gate.register_forward_hook(lambda m, a, o, i=i: routed.__setitem__(i, o[2].numpy())))
    logits = model(input_ids=torch.tensor(tokens[None].astype(np.int64)), use_cache=False).logits[0].numpy()
    for hook in hooks:
        hook.remove()
    tokens.tofile(os.path.join(out, "tokens.i32"))
    logits.astype(np.float32).tofile(os.path.join(out, "logits.f32"))
    for i in residual:
        write_tensor(os.path.join(out, "l_last-%d.t" % i), residual[i])
        write_tensor(os.path.join(out, "ffn_moe_topk-%d.t" % i), np.sort(routed[i], -1))
    top5 = np.argsort(-logits, -1)[:, :5]
    for quant in ("Q8_0", "Q4_K_M"):
        ref = os.path.join(oracle, quant, prompt)
        if not os.path.exists(os.path.join(ref, "logits.f32")):
            continue
        theirs = np.fromfile(os.path.join(ref, "logits.f32"), dtype=np.float32).reshape(logits.shape)
        same = (theirs.argmax(-1) == logits.argmax(-1)).sum()
        shared = np.mean([len(set(a) & set(b)) for a, b in zip(top5, np.argsort(-theirs, -1)[:, :5])])
        print("%s %s vs transformers: logits %s, same argmax %d of %d, top-5 shared %.2f"
              % (prompt, quant, score(logits, theirs), same, len(tokens), shared))
        misrouted, worst = 0, None
        for i in residual:
            if not os.path.exists(os.path.join(ref, "l_last-%d.t" % i)):
                break
            picks = read_tensor(os.path.join(ref, "ffn_moe_topk-%d.t" % i)).astype(np.int64)
            misrouted += sum(len(set(a) - set(b)) for a, b in zip(picks, routed[i]))
            worst = (i, score(residual[i].reshape(-1, residual[i].shape[-1]), read_tensor(os.path.join(ref, "l_last-%d.t" % i))))
            if i in (0, 1, 3, 19, 39):
                print("  l_last-%d %s" % worst)
        if worst:
            print("  misrouted experts %d of %d" % (misrouted, routed[0].size * len(residual)))

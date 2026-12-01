#!/usr/bin/env python3
"""Clipstral (Mistral Multimodal Embed): the official checkpoint as GGUFs, and the references
ClipstralParityTest holds the port to.

  gguf <official-dir> <out-dir> [F32|Q8_0|Q4_0]
        The official checkpoint (a snapshot of mistralai/Mistral-Multimodal-Embed-1B) in llama.cpp's
        two-file layout, as the converter of its clipstral branch writes it:
          Mistral-Multimodal-Embed-1B-<type>.gguf          the text tower, architecture clipstral,
              named as a text model (token_embd, blk.N.attn_q, ...), with tokenizer.json embedded
              as a Mistral Tekken vocabulary (tokenizer.ggml.pre = tekken)
          mmproj-Mistral-Multimodal-Embed-1B-<type>.gguf   the vision towers, architecture clip,
              clip.projector_type = clipstral, named as a clip encoder (v.blk.N, mm.patch_merger)
        Two things llama.cpp's converter leaves out, since llama.cpp computes neither: the
        temporal encoder for video (v.temporal.* in the mmproj) and the scale of the official
        logits (clipstral.logit_scale in the text file). Both files still load there.
        F32 (the default) keeps every tensor in F32. Q8_0 and Q4_0 pack the matrices in those
        blocks by plain rounding, uncalibrated, the two projection heads at Q8_0 either way.

  ref <official-dir> <out-dir> [weights.gguf ...]
        The references, from the official code in float32 on CPU: over the official weights, or
        over those of GGUFs decoded to float (a text file and its mmproj, or one file under the
        checkpoint's own names, AtomicChat's), which is what their quantization left of them.

  resize <out-file>
        OpenCV's INTER_AREA on small random images, for AreaResizeTest. Three lines of text per
        case: height, width, target height and target width; the source image; the resized one,
        both interleaved RGB.

ref writes cases.tsv (name, kind, payload: escaped text, an image file, or comma-separated frame
files) and per case <name>.emb (the L2-normalized vector, little-endian f32), <name>.act (every
tower stage: i32 name length, name, i32 rows, i32 width, f32 rows), for a text <name>.ids (i32) and
for an image <name>.pix (i32 height, i32 width, f32 CHW normalized pixels); logits.bin holds
logits_per_text (i32 texts, i32 media, f32 rows), media in cases.tsv order.

Needs torch, torchvision, transformers, safetensors, gguf, pillow, numpy and opencv-python-headless.
"""
import json, math, os, struct, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
IMAGES = os.path.join(ROOT, 'test-fixtures', 'lfm3', 'images')
FRAMES = os.path.join(ROOT, 'test-fixtures', 'lfm3', 'video')

TEXTS = {
    't-short': 'iconic windmill',
    't-cathedral': 'a gothic cathedral',
    't-cat': 'a photo of a cat sitting on a sofa',
    't-dice': 'colorful dice on a table',
    't-empty': '',
    't-space': '  leading and trailing spaces  ',
    't-german': 'Ein Kätzchen schläft friedlich auf dem Sofa, während es draußen regnet.',
    't-russian': 'синяя подарочная коробка',
    't-chinese': '一只猫坐在沙发上看着窗外的雨。',
    't-arabic': 'قطة صغيرة تنام على الأريكة',
    't-emoji': 'party time 🎉🎲 with dice & cats 🐈‍⬛!',
    't-code': 'def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n',
    't-lines': 'first line\r\nsecond line\n\n\tthird, indented\n',
    't-numbers': 'Order #12345 shipped on 2026-11-30 for $1,299.99 (3.5 kg).',
    't-long': ' '.join(
        'The quick brown fox jumps over the lazy dog near the old windmill by the river,'
        ' while a tabby cat watches six red dice roll across the wooden table.'
        for _ in range(24)),
}


# The checkpoint's parameter names in llama.cpp's: per tower, replacements applied in order. The
# text tower is a text model's, the vision tower a clip one's (it is Pixtral's encoder, which
# llama.cpp names so); the temporal encoder has no counterpart there and follows the clip pattern.
BLOCK = {'.self_attn.q_proj.': '.attn_q.', '.self_attn.k_proj.': '.attn_k.', '.self_attn.v_proj.': '.attn_v.',
         '.mlp.gate_proj.': '.ffn_gate.', '.mlp.up_proj.': '.ffn_up.', '.mlp.down_proj.': '.ffn_down.'}
RENAMES = {
    'text_model.': {
        'text_model.embed_tokens.': 'token_embd.', 'text_model.layers.': 'blk.',
        'text_model.norm.': 'output_norm.', 'text_model.text_projection.': 'dense_2.',
        '.input_layernorm.': '.attn_norm.', '.post_attention_layernorm.': '.ffn_norm.',
        '.self_attn.o_proj.': '.attn_output.', **BLOCK},
    'vision_model.': {
        'vision_model.patch_conv.': 'v.patch_embd.', 'vision_model.ln_pre.': 'v.pre_ln.',
        'vision_model.layers.': 'v.blk.', 'vision_model.pre_mm_projector_norm.': 'mm.input_norm.',
        'vision_model.patch_merger.merging_layer.': 'mm.patch_merger.',
        'vision_model.contrastive_pre_norm.': 'mm.post_norm.', 'vision_model.visual_projection.': 'mm.model.fc.',
        '.input_layernorm.': '.ln1.', '.post_attention_layernorm.': '.ln2.',
        '.self_attn.o_proj.': '.attn_out.', **BLOCK},
    'temporal_encoder.': {
        'temporal_encoder.blocks.': 'v.temporal.blk.', 'temporal_encoder.norm.': 'v.temporal.post_ln.',
        '.norm1.': '.ln1.', '.norm2.': '.ln2.', '.q_proj.': '.attn_q.', '.k_proj.': '.attn_k.',
        '.v_proj.': '.attn_v.', '.out_proj.': '.attn_out.', '.mlp.c_fc.': '.ffn_up.', '.mlp.c_proj.': '.ffn_down.'},
}

# image_transforms.py's IMAGE_MEAN and IMAGE_STD: the one part of the preprocessing no JSON states
IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def standard_name(name):
    """A checkpoint parameter's llama.cpp name; CheckpointNames.java reads the published files so."""
    for tower, rules in RENAMES.items():
        if name.startswith(tower):
            for old, new in rules.items():
                name = name.replace(old, new)
    return name


def text_parameters(w, c, logit_scale):
    """config.json's text tower under the keys llama.cpp gives a text model."""
    import gguf
    w.add_type(gguf.GGUFType.MODEL)
    w.add_block_count(c['text_num_hidden_layers'])
    # NOT a limit of the original model (rotary positions, none named): a practical one, as in
    # llama.cpp's converter. Vectors reflect a text's first few hundred tokens, and degrade past ~10k
    w.add_context_length(8192)
    w.add_embedding_length(c['text_dim'])
    w.add_feed_forward_length(c['text_intermediate_size'])
    w.add_head_count(c['text_num_attention_heads'])
    w.add_key_length(c['text_head_dim'])
    w.add_value_length(c['text_head_dim'])
    w.add_layer_norm_rms_eps(c['text_norm_eps'])
    w.add_rope_freq_base(c['text_rope_theta'])
    w.add_pooling_type(gguf.PoolingType.LAST)  # the </s> row
    w.add_embedding_length_out(c['projection_dim'])
    # what the official logits scale a cosine by: llama.cpp's key for a logit multiplier, which its
    # converter does not write for this model, since it computes no logits
    w.add_logit_scale(math.exp(logit_scale))


def vision_parameters(w, c, size):
    """config.json's vision tower under the keys llama.cpp gives a clip encoder, projector clipstral."""
    import gguf
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_clip_has_vision_encoder(True)
    w.add_clip_projector_type('clipstral')
    w.add_vision_projection_dim(c['projection_dim'])
    w.add_vision_image_size(size)
    w.add_vision_preproc_image_size(size)
    w.add_vision_patch_size(c['patch_size'])
    w.add_vision_spatial_merge_size(c['spatial_merge_size'])
    w.add_vision_embedding_length(c['vision_dim'])
    w.add_vision_feed_forward_length(c['vision_intermediate_size'])
    w.add_vision_block_count(c['vision_num_hidden_layers'])
    w.add_vision_head_count(c['vision_num_attention_heads'])
    w.add_vision_attention_layernorm_eps(c['vision_norm_eps'])
    w.add_vision_image_mean(IMAGE_MEAN)
    w.add_vision_image_std(IMAGE_STD)
    w.add_vision_use_silu(True)
    # the temporal encoder has no keys in llama.cpp: these two follow the clip ones
    w.add_uint32('clip.vision.temporal.block_count', c['temporal_num_hidden_layers'])
    w.add_uint32('clip.vision.temporal.attention.head_count', c['temporal_num_attention_heads'])


def convert(source, out, kind):
    import gguf
    from safetensors import safe_open
    with open(os.path.join(source, 'config.json'), encoding='utf-8') as f:
        config = json.load(f)
    with open(os.path.join(source, 'preprocessor_config.json'), encoding='utf-8') as f:
        size = json.load(f)['size']
    os.makedirs(out, exist_ok=True)
    name = f'Mistral-Multimodal-Embed-1B-{kind}.gguf'

    def writer(file, architecture):
        w = gguf.GGUFWriter(os.path.join(out, file), architecture)
        w.add_name('Mistral Multimodal Embed 1B')
        w.add_file_type(gguf.LlamaFileType['ALL_F32' if kind == 'F32' else 'MOSTLY_' + kind])
        w.add_quantization_version(gguf.GGML_QUANT_VERSION)
        w.add_license('apache-2.0')
        w.add_source_repo_url('https://huggingface.co/mistralai/mistral-multimodal-embed-1B')
        return w

    with safe_open(os.path.join(source, 'model.safetensors'), framework='pt', device='cpu') as t:
        text, vision = writer(name, 'clipstral'), writer('mmproj-' + name, 'clip')
        text_parameters(text, config, t.get_tensor('logit_scale').float().item())
        tokenizer(text, source)
        vision_parameters(vision, config, size)
        names = {parameter: standard_name(parameter) for parameter in t.keys()}
        assert len(set(names.values())) == len(names), 'two parameters under one name'
        for parameter in t.keys():
            if parameter == 'logit_scale':
                continue  # a key of the text file
            w = text if parameter.startswith('text_model.') else vision
            value = t.get_tensor(parameter).float().numpy()
            if kind == 'F32' or value.ndim != 2:
                w.add_tensor(names[parameter], value)
                continue
            # a projection head is one small matrix every vector passes through: 8 bits
            block = gguf.GGMLQuantizationType['Q8_0' if parameter.endswith('_projection.weight') else kind]
            # in slices of rows, so the token table's float scratch stays small
            packed = np.concatenate(
                [gguf.quants.quantize(value[at:at + 512], block) for at in range(0, len(value), 512)])
            w.add_tensor(names[parameter], packed, raw_dtype=block)
    for w in (text, vision):
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()


# Tekken's pre-tokenizer, as Mistral's tekken.json states it and llama.cpp names it "tekken"
TEKKEN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
          r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
          r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def tokenizer(w, source):
    """The checkpoint's tokenizer.json under the keys llama.cpp's converter writes for it (a BPE
    vocabulary it recognizes as Tekken): the control tokens first, then the byte-level pieces in
    rank order, the merges, and the pre-tokenizer by its name. Refuses a
    tokenizer.json that is not Tekken's shape rather than write keys that would read it wrong."""
    import gguf
    with open(os.path.join(source, 'tokenizer.json'), encoding='utf-8') as f:
        t = json.load(f)
    with open(os.path.join(source, 'special_tokens_map.json'), encoding='utf-8') as f:
        special = json.load(f)
    model, split, bytelevel = t['model'], *t['pre_tokenizer']['pretokenizers']
    assert model['type'] == 'BPE' and model['ignore_merges'] and t['normalizer'] is None, 'not Tekken BPE'
    assert split == {'type': 'Split', 'pattern': {'Regex': TEKKEN}, 'behavior': 'Isolated', 'invert': False}, \
        'not the Tekken pre-tokenizer'
    assert bytelevel['type'] == 'ByteLevel' and not bytelevel['add_prefix_space'], 'not byte-level'
    ids = model['vocab']
    tokens = sorted(ids, key=ids.get)
    assert [ids[token] for token in tokens] == list(range(len(tokens))), 'token ids have gaps'
    control = [a['id'] for a in t['added_tokens']]
    assert control == list(range(len(control))) and all(a['special'] for a in t['added_tokens']), \
        'control tokens are not the leading ids'
    # the official tokenizer frames a text itself: which of <s> and </s> its template adds
    framing = [part['SpecialToken']['id'] for part in t['post_processor']['single'] if 'SpecialToken' in part]

    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre('tekken')
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.CONTROL] * len(control)
                      + [gguf.TokenType.NORMAL] * (len(tokens) - len(control)))
    w.add_token_merges([' '.join(pair) for pair in model['merges']])
    w.add_bos_token_id(ids[special['bos_token']])
    w.add_eos_token_id(ids[special['eos_token']])
    w.add_unk_token_id(ids[special['unk_token']])
    w.add_pad_token_id(ids[special['pad_token']])
    w.add_add_bos_token(special['bos_token'] in framing)
    w.add_add_eos_token(special['eos_token'] in framing)
    w.add_add_sep_token(False)


def escape(text):
    return text.replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')


def ref(folder, out, *weights):
    import gguf
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    torch.manual_seed(0)
    os.makedirs(out, exist_ok=True)
    model = AutoModel.from_pretrained(folder, trust_remote_code=True, dtype=torch.float32).eval()
    if weights:
        tensors = {t.name: t for file in weights for t in gguf.GGUFReader(file).tensors}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name == 'logit_scale' and name not in tensors:
                    continue  # a key of the text file, and the official value either way
                t = tensors.get(standard_name(name)) or tensors[name]
                value = gguf.quants.dequantize(t.data, t.tensor_type)
                parameter.copy_(torch.from_numpy(np.array(value, dtype=np.float32)).reshape(parameter.shape))
    tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
    images = AutoImageProcessor.from_pretrained(folder, trust_remote_code=True)
    frames = AutoImageProcessor.from_pretrained(folder, trust_remote_code=True, size=224)

    acts = []

    def rows(x):
        if x.dim() == 4:  # the patch convolution: (B, dim, gh, gw)
            x = x.flatten(2).transpose(1, 2)
        return x.reshape(-1, x.shape[-1]).float().numpy()

    def watch(name, module):
        module.register_forward_hook(lambda m, i, o: acts.append((name, rows(o))))

    text, vision, temporal = model.text_model, model.vision_model, model.temporal_encoder
    for i, layer in enumerate(text.layers):
        watch(f'text.layer.{i}', layer)
    watch('text.norm', text.norm)
    watch('vision.patches', vision.patch_conv)
    watch('vision.ln_pre', vision.ln_pre)
    for i, layer in enumerate(vision.layers):
        watch(f'vision.layer.{i}', layer)
    watch('vision.pre_merge_norm', vision.pre_mm_projector_norm)
    watch('vision.merged', vision.patch_merger)
    watch('vision.pre_pool_norm', vision.contrastive_pre_norm)
    for i, block in enumerate(temporal.blocks):
        watch(f'temporal.block.{i}', block)
    watch('temporal.norm', temporal.norm)

    def dump(name, embedding):
        embedding[0].numpy().astype('<f4').tofile(os.path.join(out, name + '.emb'))
        with open(os.path.join(out, name + '.act'), 'wb') as f:
            for label, a in acts:
                f.write(struct.pack('<i', len(label)) + label.encode())
                f.write(struct.pack('<ii', *a.shape) + a.astype('<f4').tobytes())
        acts.clear()
        return embedding[0]

    cases, texts, media = [], [], []
    with torch.inference_mode():
        for name, value in TEXTS.items():
            tok = tokenizer([value], return_tensors='pt')
            tok.input_ids[0].numpy().astype('<i4').tofile(os.path.join(out, name + '.ids'))
            texts.append(dump(name, model.get_text_features(tok.input_ids, tok.attention_mask)))
            cases.append((name, 'text', escape(value)))
        for file in sorted(os.listdir(IMAGES)):
            name, path = 'i-' + os.path.splitext(file)[0], os.path.join(IMAGES, file)
            pixels = images([Image.open(path).convert('RGB')])['pixel_values']
            with open(os.path.join(out, name + '.pix'), 'wb') as f:
                f.write(struct.pack('<ii', *pixels[0].shape[1:]))
                f.write(pixels[0].numpy().astype('<f4').tobytes())
            media.append(dump(name, model.get_image_features(pixels)))
            cases.append((name, 'image', path))
        paths = [os.path.join(FRAMES, file) for file in sorted(os.listdir(FRAMES))]
        clip = torch.stack(frames([Image.open(p).convert('RGB') for p in paths])['pixel_values'])
        media.append(dump('v-clip', model.get_video_features([clip])))
        cases.append(('v-clip', 'video', ','.join(paths)))
        # one frame is still a video: the temporal encoder runs over its tokens alone
        media.append(dump('v-single', model.get_video_features([clip[:1]])))
        cases.append(('v-single', 'video', paths[0]))

        # right-padded batches give each text the vector it has alone
        tok = tokenizer(list(TEXTS.values()), padding=True, return_tensors='pt')
        batched = model.get_text_features(tok.input_ids, tok.attention_mask)
        acts.clear()
        worst = min(float(batched[i] @ texts[i]) for i in range(len(texts)))
        print(f'padded batch against single texts: worst cosine {worst:.9f}')

        logits = model.logit_scale.float().exp() * (torch.stack(texts) @ torch.stack(media).t())
    with open(os.path.join(out, 'logits.bin'), 'wb') as f:
        f.write(struct.pack('<ii', *logits.shape) + logits.numpy().astype('<f4').tobytes())
    with open(os.path.join(out, 'cases.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        for case in cases:
            f.write('\t'.join(case) + '\n')
    print(f'{len(cases)} cases, logit scale {model.logit_scale.detach().exp().item():.6f}')
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print(logits.numpy())


def resize(out):
    import cv2
    rng = np.random.default_rng(0)
    # whole-number shrink, fractional shrink, growth, one axis each way, the same size
    cases = [(14, 21, 7, 7), (11, 17, 7, 14), (5, 8, 14, 21), (10, 7, 7, 14), (6, 6, 6, 6)]
    with open(out, 'w', newline='\n') as f:
        for h, w, th, tw in cases:
            source = rng.random((h, w, 3), dtype=np.float32)
            resized = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
            f.write(f'{h} {w} {th} {tw}\n')
            for image in (source, resized):
                f.write(' '.join(repr(float(x)) for x in image.ravel()) + '\n')


if __name__ == '__main__':
    if len(sys.argv) in (4, 5) and sys.argv[1] == 'gguf' and (sys.argv[4:] or ['F32'])[0] in ('F32', 'Q8_0', 'Q4_0'):
        convert(sys.argv[2], sys.argv[3], (sys.argv[4:] or ['F32'])[0])
    elif len(sys.argv) >= 4 and sys.argv[1] == 'ref':
        ref(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == 'resize':
        resize(sys.argv[2])
    else:
        sys.exit(__doc__)

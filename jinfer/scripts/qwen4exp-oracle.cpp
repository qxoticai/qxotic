// llama.cpp oracle for the Qwen4 (qwen4exp) parity tests.
//
//   tokens <model.gguf> <text.txt> <out-dir>                  tokens.i32 of the text, specials parsed
//   text   <model.gguf> <prompt.txt> <out-dir>                one batch over the whole prompt
//   greedy <model.gguf> <prompt.txt> <n> <n_batch> <out-dir>  prompt in n_batch chunks, n greedy tokens
//   media  <model.gguf> <mmproj.gguf> <image> <out-dir>       one mtmd encode
//   mtp    <model.gguf> <mtp.gguf> <prompt.txt> <n> <out-dir> the draft block over the prompt, n drafts
//
// text writes tokens.i32, logits.f32 [n_tokens][n_vocab], and every float tensor the graph
// names as <name>.t: int64 ne[4], then F32 data, ne0 fastest (I32 tensors as floats too). The
// environment variable QWEN4_DUMP, a comma-separated list of names (hc_mixed: every layer's,
// hc_mixed-3: one layer's), narrows the dump and drops logits.f32;
// QWEN4_KV_F32 switches text and greedy to an F32 cache, QWEN4_FLASH_OFF turns greedy's flash
// attention off (perturbations to measure the model's sensitivity: llama.cpp against itself).
// greedy writes tokens.i32 (the prompt), gen.i32 [n], and top.i32 / top.f32 [n][8]: the eight
// best token ids and logits behind every generated token. Both run llama.cpp's defaults: an F16
// cache; text turns flash attention off so the scores stay F32.
// media writes embd.f32 [rows][n_embd] and the tower's tensors.
// mtp runs the prompt through the target, then through the sidecar's draft context as
// common/speculative.cpp's draft-mtp does (row p pairs token p with the target's h_nextn of row
// p - 1, zeros at row 0), and drafts n tokens greedily from the target's own next token. It writes
// tokens.i32, h_tgt.f32 [n_tokens][n_embd*hc], the draft graph's tensors of the prompt batch,
// mtp_logits.f32 [n_tokens][n_vocab], draft.i32 [n + 1] (the seed first) and draft.f32 [n]
// (the logit behind each drafted token).
//
// Build (from this directory, llama.cpp checked out next to qxotic):
//   L=../../../llama.cpp; g++ -O2 -std=c++17 qwen4exp-oracle.cpp -o qwen4exp-oracle -I$L/include \
//     -I$L/ggml/include -I$L/tools/mtmd -L$L/build/bin -lllama -lmtmd -lggml -lggml-base \
//     -Wl,-rpath,$L/build/bin
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::string out_dir;
static std::map<std::string, int> seen;
static std::vector<std::string> dump_only;

static void write_file(const std::string & name, const void * data, size_t bytes) {
    FILE * f = fopen((out_dir + "/" + name).c_str(), "wb");
    if (!f) { perror(name.c_str()); exit(1); }
    fwrite(data, 1, bytes, f);
    fclose(f);
}

static float element(const ggml_tensor * t, const uint8_t * data, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const uint8_t * p = data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
    switch (t->type) {
        case GGML_TYPE_F32: return *(const float *) p;
        case GGML_TYPE_F16: return ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
        case GGML_TYPE_I32: return (float) *(const int32_t *) p;
        default: return NAN;
    }
}

static bool dump_tensor(ggml_tensor * t, bool ask, void *);

// every float or index tensor once, under its graph name (a repeated name gets a #k suffix); the
// media input (inp_raw: pixels) is a leaf, so it is written when its first consumer runs
static bool dump_tensor(ggml_tensor * t, bool ask, void * user) {
    if (ask) return true;
    for (ggml_tensor * src : t->src)
        if (src && strcmp(src->name, "inp_raw") == 0 && seen.count("inp_raw") == 0) dump_tensor(src, false, user);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_I32) return true;
    if (t->name[0] == '\0') return true;
    std::string name = t->name;
    if (!dump_only.empty()) {
        bool wanted = false;
        for (const std::string & only : dump_only) {
            const char next = name.rfind(only, 0) == 0 ? name.c_str()[only.size()] : 'x';
            wanted = wanted || next == '\0' || next == '-';
        }
        if (!wanted) return true;
    }
    // attention scores, cache views and derived views (permuted, reshaped, ...): huge, or copies
    if (name.rfind("node_", 0) == 0 || name.rfind("kq-", 0) == 0 || name.rfind("kq_soft_max", 0) == 0 || name.rfind("cache_", 0) == 0 || name.find(" (") != std::string::npos)
        return true;
    for (char & c : name) if (c == '/' || c == ' ' || c == '(' || c == ')') c = '_';
    int k = seen[name]++;
    if (k > 0) name += "#" + std::to_string(k);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> out;
    out.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
                    out.push_back(element(t, raw.data(), i0, i1, i2, i3));
    std::vector<uint8_t> blob(4 * sizeof(int64_t) + out.size() * sizeof(float));
    memcpy(blob.data(), t->ne, 4 * sizeof(int64_t));
    memcpy(blob.data() + 4 * sizeof(int64_t), out.data(), out.size() * sizeof(float));
    write_file(name + ".t", blob.data(), blob.size());
    return true;
}

static int run_text(const char * model_path, const char * prompt_path) {
    std::ifstream in(prompt_path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::string prompt = buffer.str();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), tokens.data(), (int) tokens.size(),
                           llama_vocab_get_add_bos(vocab), true);
    if (n < 0) return 1;
    tokens.resize(n);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 16;
    cp.n_batch = cp.n_ubatch = n;
    if (getenv("QWEN4_KV_F32")) cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = dump_tensor;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = true;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) return 1;

    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<float> logits((size_t) n * n_vocab);
    for (int i = 0; i < n; i++) memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(ctx, i), n_vocab * sizeof(float));
    write_file("tokens.i32", tokens.data(), tokens.size() * sizeof(llama_token));
    if (dump_only.empty()) write_file("logits.f32", logits.data(), logits.size() * sizeof(float));
    fprintf(stderr, "text: %d tokens, %zu tensors\n", n, seen.size());
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

static int run_media(const char * model_path, const char * mmproj_path, const char * media_path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;

    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = false;
    p.warmup = false;
    p.cb_eval = dump_tensor;
    mtmd_context * ctx = mtmd_init_from_file(mmproj_path, model, p);
    if (!ctx) return 1;
    seen.clear();

    mtmd::bitmap bitmap(mtmd_helper_bitmap_init_from_file(ctx, media_path, false, mtmd_helper_init_opt_default()).bitmap);
    if (!bitmap.ptr) return 1;
    std::string text = mtmd_get_marker(ctx);
    mtmd_input_text input = {text.c_str(), text.size(), false, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_bitmap * bitmaps[] = {bitmap.ptr.get()};
    if (mtmd_tokenize(ctx, chunks.ptr.get(), &input, bitmaps, 1) != 0) return 1;
    for (size_t i = 0; i < chunks.size(); i++) {
        const mtmd_input_chunk * chunk = chunks[i];
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
        if (mtmd_encode_chunk(ctx, chunk) != 0) return 1;
        const size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
        const int n_embd = llama_model_n_embd(model);
        write_file("embd.f32", mtmd_get_output_embd(ctx), rows * n_embd * sizeof(float));
        fprintf(stderr, "media: %zu rows x %d, %zu tensors\n", rows, n_embd, seen.size());
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const char * path) {
    std::ifstream in(path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::string prompt = buffer.str();
    std::vector<llama_token> tokens(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), tokens.data(), (int) tokens.size(),
                           llama_vocab_get_add_bos(vocab), true);
    if (n < 0) exit(1);
    tokens.resize(n);
    return tokens;
}

static int run_tokens(const char * model_path, const char * text_path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    std::vector<llama_token> tokens = tokenize(llama_model_get_vocab(model), text_path);
    write_file("tokens.i32", tokens.data(), tokens.size() * sizeof(llama_token));
    fprintf(stderr, "tokens: %zu\n", tokens.size());
    llama_model_free(model);
    return 0;
}

static int run_greedy(const char * model_path, const char * prompt_path, int n_gen, int n_batch) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = tokenize(vocab, prompt_path);
    const int n = (int) tokens.size();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + n_gen + 16;
    cp.n_batch = cp.n_ubatch = n_batch;
    // llama.cpp against itself: QWEN4_FLASH_OFF and QWEN4_KV_F32 leave its defaults
    if (getenv("QWEN4_FLASH_OFF")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (getenv("QWEN4_KV_F32")) cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int top = 8;
    std::vector<llama_token> gen;
    std::vector<int32_t> top_ids;
    std::vector<float> top_logits;
    std::vector<int32_t> order(n_vocab);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    int pos = 0;
    llama_token next = -1;
    while ((int) gen.size() < n_gen) {
        batch.n_tokens = 0;
        if (pos < n) {
            for (; pos < n && batch.n_tokens < n_batch; pos++) {
                int i = batch.n_tokens++;
                batch.token[i] = tokens[pos];
                batch.pos[i] = pos;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = pos == n - 1;
            }
        } else {
            batch.token[0] = next;
            batch.pos[0] = pos++;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = true;
            batch.n_tokens = 1;
        }
        if (llama_decode(ctx, batch) != 0) return 1;
        if (pos < n) continue;
        const float * logits = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_vocab; i++) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + top, order.end(),
                          [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
        for (int i = 0; i < top; i++) {
            top_ids.push_back(order[i]);
            top_logits.push_back(logits[order[i]]);
        }
        next = order[0];
        gen.push_back(next);
    }
    write_file("tokens.i32", tokens.data(), tokens.size() * sizeof(llama_token));
    write_file("gen.i32", gen.data(), gen.size() * sizeof(llama_token));
    write_file("top.i32", top_ids.data(), top_ids.size() * sizeof(int32_t));
    write_file("top.f32", top_logits.data(), top_logits.size() * sizeof(float));
    fprintf(stderr, "greedy: %d prompt tokens, %zu generated\n", n, gen.size());
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

static int run_mtp(const char * model_path, const char * mtp_path, const char * prompt_path, int n_draft) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    mp.load_mtp = true;
    llama_model * side = llama_model_load_from_file(mtp_path, mp);
    if (!side) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = tokenize(vocab, prompt_path);
    const int n = (int) tokens.size();
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int wide = llama_model_n_embd_out(side);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + n_draft + 16;
    cp.n_batch = cp.n_ubatch = n;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf = true;
    llama_context * tgt = llama_init_from_model(model, cp);
    if (!tgt) return 1;
    llama_set_embeddings_nextn(tgt, true, /*masked*/ false);

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i == n - 1;
    }
    batch.n_tokens = n;
    if (llama_decode(tgt, batch) != 0) return 1;
    std::vector<float> h(llama_get_embeddings_nextn(tgt), llama_get_embeddings_nextn(tgt) + (size_t) n * wide);
    const float * last = llama_get_logits_ith(tgt, -1);
    llama_token seed = (llama_token) (std::max_element(last, last + n_vocab) - last);

    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = 0;
    cp.ctx_other = tgt;
    cp.cb_eval = dump_tensor;
    llama_context * dft = llama_init_from_model(side, cp);
    if (!dft) return 1;
    llama_set_embeddings_nextn(dft, true, /*masked*/ true);

    std::vector<float> zero(wide, 0.0f);
    llama_batch_ext * ext = llama_batch_ext_init(dft);
    for (int i = 0; i < n; i++) {
        int32_t idx = llama_batch_ext_add_token(ext, 0, tokens[i]);
        llama_pos pos = i;
        if (idx < 0 || !llama_batch_ext_set_pos(ext, idx, &pos) || !llama_batch_ext_set_output_logits(ext, idx, true)
            || !llama_batch_ext_set_embd_state(ext, idx, { i == 0 ? zero.data() : h.data() + (size_t) (i - 1) * wide, 1, (size_t) wide }))
            return 1;
    }
    if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, ext) != 0) return 1;
    std::vector<float> logits((size_t) n * n_vocab);
    for (int i = 0; i < n; i++) memcpy(&logits[(size_t) i * n_vocab], llama_get_logits_ith(dft, i), n_vocab * sizeof(float));

    // the draft: the seed pairs with the target's last row, each drafted token with the block's own
    std::vector<llama_token> draft = { seed };
    std::vector<float> draft_logit;
    std::vector<float> state(h.end() - wide, h.end());
    for (int i = 0; i < n_draft; i++) {
        llama_batch_ext_clear(ext);
        int32_t idx = llama_batch_ext_add_token(ext, 0, draft.back());
        llama_pos pos = n + i;
        if (idx < 0 || !llama_batch_ext_set_pos(ext, idx, &pos) || !llama_batch_ext_set_output_logits(ext, idx, true)
            || !llama_batch_ext_set_embd_state(ext, idx, { state.data(), 1, (size_t) wide }))
            return 1;
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, ext) != 0) return 1;
        const float * row = llama_get_logits_ith(dft, idx);
        llama_token next = (llama_token) (std::max_element(row, row + n_vocab) - row);
        draft.push_back(next);
        draft_logit.push_back(row[next]);
        const float * h_row = llama_get_embeddings_nextn_ith(dft, idx);
        state.assign(h_row, h_row + wide);
    }
    write_file("tokens.i32", tokens.data(), tokens.size() * sizeof(llama_token));
    write_file("h_tgt.f32", h.data(), h.size() * sizeof(float));
    write_file("mtp_logits.f32", logits.data(), logits.size() * sizeof(float));
    write_file("draft.i32", draft.data(), draft.size() * sizeof(llama_token));
    write_file("draft.f32", draft_logit.data(), draft_logit.size() * sizeof(float));
    fprintf(stderr, "mtp: %d prompt tokens, %d drafted\n", n, n_draft);
    llama_batch_ext_free(ext);
    llama_batch_free(batch);
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(side);
    llama_model_free(model);
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    if (const char * only = getenv("QWEN4_DUMP")) {
        std::stringstream list(only);
        for (std::string prefix; std::getline(list, prefix, ',');) dump_only.push_back(prefix);
    }
    if (argc == 5 && strcmp(argv[1], "tokens") == 0) {
        out_dir = argv[4];
        return run_tokens(argv[2], argv[3]);
    }
    if (argc == 5 && strcmp(argv[1], "text") == 0) {
        out_dir = argv[4];
        return run_text(argv[2], argv[3]);
    }
    if (argc == 7 && strcmp(argv[1], "greedy") == 0) {
        out_dir = argv[6];
        return run_greedy(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    }
    if (argc == 6 && strcmp(argv[1], "media") == 0) {
        out_dir = argv[5];
        return run_media(argv[2], argv[3], argv[4]);
    }
    if (argc == 7 && strcmp(argv[1], "mtp") == 0) {
        out_dir = argv[6];
        return run_mtp(argv[2], argv[3], argv[4], atoi(argv[5]));
    }
    fprintf(stderr, "usage: %s tokens|text <model> <file> <out> | greedy <model> <prompt> <n> <n_batch> <out> | media <model> <mmproj> <image> <out> | mtp <model> <mtp> <prompt> <n> <out>\n", argv[0]);
    return 2;
}

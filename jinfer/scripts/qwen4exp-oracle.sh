#!/usr/bin/env bash
# Regenerates every llama.cpp reference the jinfer-qwen4exp tests read.
#
#   jinfer/scripts/qwen4exp-oracle.sh [greedy|text|mtp|media|goldens ...]   (default: all)
#
# Needs llama.cpp checked out and built next to this repository (LLAMA, default ../llama.cpp,
# its build in $LLAMA/build), the five Qwen4-35B-A3B files of models.txt under $JINFER_MODELS,
# and the jinfer test media (make test-fixtures). Writes test-fixtures/qwen4exp (ignored by git:
# about 3 GB) and the two goldens under jinfer-qwen4exp/src/test/resources/qwen4exp.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
llama=$(realpath "${LLAMA:-$root/../llama.cpp}")
models=${JINFER_MODELS:?set JINFER_MODELS to the model cache}/hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old
out=$root/test-fixtures/qwen4exp
resources=$root/jinfer/jinfer-qwen4exp/src/test/resources/qwen4exp
oracle=$out/qwen4exp-oracle
steps=${*:-greedy text mtp media goldens}

mkdir -p "$out/prompts" "$out/oracle"
g++ -O2 -std=c++17 -w "$here/qwen4exp-oracle.cpp" -o "$oracle" \
    -I"$llama/include" -I"$llama/ggml/include" -I"$llama/tools/mtmd" -L"$llama/build/bin" \
    -lllama -lmtmd -lggml -lggml-base -Wl,-rpath,"$llama/build/bin"

# A prompt is the rendered chat template, special tokens spelled out; no trailing newline.
prompt() { # name, effort, generation prefix, then the turns after the preamble on stdin
    { printf '<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n' "$2"
      cat
      printf '<|im_start|>assistant\n%s' "$3"; } > "$out/prompts/$1.txt"
}
user() { printf '<|im_start|>user\n%s<|im_end|>\n' "$1"; }

user 'Name the three primary colors, then count from one to five in French.' \
    | prompt short off '<think></think>'
{ printf '<|im_start|>user\n'; cat "$root/LICENSE"
  printf '\nSummarize the license above in three sentences.<|im_end|>\n'; } \
    | prompt long off '<think></think>'
user 'Why is the sky blue? Answer in two sentences.' | prompt greedy-2 high '<think>'
{ printf '<|im_start|>system\nYou are a careful Java reviewer.<|im_end|>\n'
  user 'Write a Java method that reverses a string without using StringBuilder.'; } \
    | prompt greedy-3 off '<think></think>'
user "Traduce al español y al portugués: 'The library opens at nine and closes at half past five.' 然后用中文再说一遍。" \
    | prompt greedy-4 off '<think></think>'
{ user 'I have 3 apples and eat one.'
  printf '<|im_start|>assistant\n<think></think>You have 2 apples left.<|im_end|>\n'
  user 'Then a friend gives me 5 more and I split them all evenly with her. How many each?'; } \
    | prompt greedy-5 off '<think></think>'
user 'A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the arithmetic.' \
    | prompt greedy-7 low '<think>'
cat > "$out/prompts/greedy-6.txt" <<'PROMPT'
<|im_start|>system
Reasoning effort is set to high.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["city"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
What is the weather in Lisbon right now, in Celsius?<|im_end|>
<|im_start|>assistant
<think>
PROMPT
truncate -s -1 "$out/prompts/greedy-6.txt" # the heredoc's newline
cp "$out/prompts/short.txt" "$out/prompts/greedy-1.txt"
cp "$out/prompts/long.txt" "$out/prompts/greedy-8.txt" # generates past the dense prefix (2051)

run() { # the oracle's own log is llama.cpp's; its summary line, when a mode prints one, is kept
    echo "== $*" >&2
    "$oracle" "$@" > "$out/oracle.log" 2>&1 || { tail -20 "$out/oracle.log" >&2; exit 1; }
    grep -E '^(tokens|greedy|media|mtp):' "$out/oracle.log" >&2 || true
}

for quant in Q8_0 Q4_K_M; do
    model=$models/Qwen4-35B-A3B-$quant.gguf
    dir=$out/oracle/$quant
    for step in $steps; do
        case $step in
        text)
            mkdir -p "$dir/short" "$dir/long"
            run text "$model" "$out/prompts/short.txt" "$dir/short"
            QWEN4_DUMP=indexer_score,indexer_top_k,indexer_q,indexer_k_raw,indexer_pool_k_new,indexer_k,attn_pregate,attn_output,l_last-39,hc_mixed-3,hc_mixed-7,hc_mixed-11,hc_mixed-15,hc_mixed-19,hc_mixed-23,hc_mixed-27,hc_mixed-31,hc_mixed-35,hc_mixed-39 \
                run text "$model" "$out/prompts/long.txt" "$dir/long"
            ;;
        greedy)
            # the prompt in chunks of a different size per prompt, then one token at a time
            batch=(0 512 7 512 64 16 512 1 512)
            for i in 1 2 3 4 5 6 7 8; do
                mkdir -p "$dir/greedy-$i"
                run greedy "$model" "$out/prompts/greedy-$i.txt" 128 "${batch[$i]}" "$dir/greedy-$i"
                echo "${batch[$i]}" > "$dir/greedy-$i/n_batch.txt"
            done
            ;;
        mtp)
            mkdir -p "$dir/mtp"
            run mtp "$model" "$models/mtp-Qwen4-35B-A3B-$quant.gguf" "$out/prompts/short.txt" 8 "$dir/mtp"
            ;;
        esac
    done
done

model=$models/Qwen4-35B-A3B-Q4_K_M.gguf
for step in $steps; do
    case $step in
    media)
        for image in cat small wide; do
            mkdir -p "$out/oracle/media-$image"
            only=inp_raw,layer_out
            [ $image = wide ] && only=inp_raw # 500 MB of blocks
            QWEN4_DUMP=$only run media "$model" "$models/mmproj-Qwen4-35B-A3B-BF16.gguf" \
                "$root/test-fixtures/lfm3/images/$image.png" "$out/oracle/media-$image"
        done
        ;;
    goldens)
        python3 "$here/qwen4exp-tokenizer-golden.py" "$oracle" "$model" "$resources/tokenizer-golden.txt"
        port=18431
        "$llama/build/bin/llama-server" -m "$model" --jinja -c 4096 --port $port > "$out/llama-server.log" 2>&1 &
        server=$!
        trap 'kill $server' EXIT
        until curl -sf localhost:$port/health | grep -q ok; do sleep 2; done
        python3 "$here/qwen4exp-template-golden.py" http://localhost:$port > "$resources/template-golden.txt"
        ;;
    esac
done

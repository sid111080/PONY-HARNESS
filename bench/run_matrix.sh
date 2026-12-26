#!/bin/bash
# My Harness — Этап 0: замерочная матрица (llama.cpp / Metal, M2 Max 96GB)
# Usage: bash bench/run_matrix.sh [model_gguf_shard1]
set -u
export HOME=/Users/alexander
BIN=/Users/alexander/llama.cpp/build/bin
M="${1:-/Users/alexander/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
OUT="$(cd "$(dirname "$0")" && pwd)"
TS=$(date +%Y%m%d_%H%M)
LOG="$OUT/bench_$TS.log"
SUM="$OUT/results_$TS.txt"
PORT=8123
PROMPT="Write a detailed, step-by-step explanation of how mixture-of-experts routing works in modern LLMs. Cover the router, top-k selection, load balancing and the shared expert."

echo "model: $M" | tee "$SUM"
echo "date:  $(date)" | tee -a "$SUM"
echo "host:  $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.memsize) bytes RAM" | tee -a "$SUM"
echo | tee -a "$SUM"

bench () {
  local name="$1"; shift
  echo "### llama-bench [$name] $*" | tee -a "$LOG"
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -p 0 -n 128 -r 2 "$@" 2>>"$LOG" | grep -E "^\| (qwen|model|---)" | tee -a "$SUM"
  echo | tee -a "$SUM"
}

serve () {
  local name="$1"; shift
  echo "### llama-server [$name] $*" | tee -a "$LOG"
  "$BIN/llama-server" -m "$M" -ngl 99 -fa 1 -c 8192 -np 1 --host 127.0.0.1 --port $PORT "$@" \
      > "$OUT/srv_${name}.log" 2>&1 &
  local srv=$!
  for i in $(seq 1 180); do
    curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
    sleep 1
  done
  curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":160,\"temperature\":0,\"stream\":false}" \
    > "$OUT/resp_${name}.json"
  grep -E "eval time|prompt eval time|tokens per second|speed up|accept" "$OUT/srv_${name}.log" | tail -6 | tee -a "$SUM"
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
  echo | tee -a "$SUM"
}

bench "base_ngl99_fa1"
bench "ple_on_cpu"      -ot "ple_=CPU"
bench "ssm_on_cpu"      -ot "ssm_=CPU"

serve "spec_none"      --spec-type none
serve "spec_mtp_1"     --spec-type draft-mtp --spec-draft-n-max 1
serve "spec_mtp_2"     --spec-type draft-mtp --spec-draft-n-max 2
serve "spec_mtp_3"     --spec-type draft-mtp --spec-draft-n-max 3
serve "spec_ngram"     --spec-type ngram-mod --spec-draft-n-max 4

echo "log: $LOG" | tee -a "$SUM"
echo "DONE" | tee -a "$SUM"

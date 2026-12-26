#!/bin/bash
# Round 4: чистый A/B (mlock vs без) + тест 18k контекста с -c 32768
set -u
export HOME=/Users/alexander
BIN=/Users/alexander/llama.cpp/build/bin
M="/Users/alexander/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
OUT="/Users/alexander/my_hurness/bench"
SUM="$OUT/round4_result.txt"
PORT=8126
P="Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

echo "== round4 $(date) ==" | tee "$SUM"

run_case () {
  local name="$1"; shift
  echo "### [$name] $*" | tee -a "$SUM"
  memory_pressure 2>/dev/null | tail -1 | tee -a "$SUM"
  "$BIN/llama-server" -m "$M" -ngl 99 -fa 1 -c 32768 --host 127.0.0.1 --port $PORT "$@" \
      > "$OUT/srv4_${name}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 300); do
    curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
    sleep 1
  done
  curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}],\"max_tokens\":192,\"temperature\":0,\"stream\":false}" > /dev/null
  grep -E "eval time|prompt eval|draft acceptance" "$OUT/srv4_${name}.log" | tail -3 | tee -a "$SUM"
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 5
}

run_case "nomlock_mtp2" --spec-type draft-mtp --spec-draft-n-max 2
run_case "mlock_mtp2"   -lm mlock --spec-type draft-mtp --spec-draft-n-max 2
run_case "nomlock_none" --spec-type none

# 18k контекст (промпт ~17.9k токенов) + повтор префикса
run_case "ctx18k" --spec-type draft-mtp --spec-draft-n-max 2
python3 /Users/alexander/my_hurness/bench/make_longreq16k.py > /tmp/longreq18k.json
echo "-- 18k request 1 (cold prefill) --" | tee -a "$SUM"
curl -s -m 1800 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq18k.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv4_ctx18k.log" | tail -2 | tee -a "$SUM"
echo "-- 18k request 2 (prefix reuse) --" | tee -a "$SUM"
curl -s -m 1800 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq18k.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv4_ctx18k.log" | tail -2 | tee -a "$SUM"
kill $SRV 2>/dev/null
echo "DONE4" | tee -a "$SUM"

#!/bin/bash
# Round 3: DFlash2 drafter (Magnitude), residency, mid/long context decode
set -u
export HOME=/Users/alexander
BIN=/Users/alexander/llama.cpp/build/bin
M="/Users/alexander/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DF2="/Users/alexander/models/qwen4/Qwen4-35B-A3B-DFlash2-BF16.gguf"
OUT="/Users/alexander/my_hurness/bench"
SUM="$OUT/round3_result.txt"
PORT=8125
P="Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

echo "== round3 $(date) ==" | tee "$SUM"
echo "contending processes:" | tee -a "$SUM"
pgrep -fl "llama-server" | cut -c1-90 | tee -a "$SUM"

bench () {
  local name="$1"; shift
  echo "### llama-bench [$name] $*" | tee -a "$SUM"
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -p 0 -n 128 -r 3 "$@" 2>&1 | grep -E "^\| qwen" | tee -a "$SUM"
}
bench "base_mlock_r3" -lm mlock

serve () {
  local name="$1"; shift
  "$BIN/llama-server" -m "$M" -ngl 99 -fa 1 -c 16384 -lm mlock --host 127.0.0.1 --port $PORT "$@" \
      > "$OUT/srv3_${name}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 300); do
    curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
    sleep 1
  done
  echo "### server [$name] $*" | tee -a "$SUM"
}

for N in 4 6 8; do
  serve "df2_$N" --spec-type draft-dflash2 -md "$DF2" --spec-draft-n-max $N
  curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}],\"max_tokens\":192,\"temperature\":0,\"stream\":false}" > /dev/null
  grep -E "eval time|prompt eval|draft acceptance" "$OUT/srv3_df2_$N.log" | tail -3 | tee -a "$SUM"
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 3
done

# reference: MTP-2 with mlock, same conditions
serve "mtp2_mlock" --spec-type draft-mtp --spec-draft-n-max 2
curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}],\"max_tokens\":192,\"temperature\":0,\"stream\":false}" > /dev/null
grep -E "eval time|prompt eval|draft acceptance" "$OUT/srv3_mtp2_mlock.log" | tail -3 | tee -a "$SUM"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; sleep 3

# 16k context: decode speed + prefix reuse
serve "ctx16k" --spec-type draft-mtp --spec-draft-n-max 2
python3 /Users/alexander/my_hurness/bench/make_longreq16k.py > /tmp/longreq16k.json
echo "-- 16k request 1 (cold) --" | tee -a "$SUM"
curl -s -m 1800 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq16k.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv3_ctx16k.log" | tail -2 | tee -a "$SUM"
echo "-- 16k request 2 (prefix reuse) --" | tee -a "$SUM"
curl -s -m 1800 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq16k.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv3_ctx16k.log" | tail -2 | tee -a "$SUM"
kill $SRV 2>/dev/null
echo "DONE3" | tee -a "$SUM"

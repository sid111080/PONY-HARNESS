#!/bin/bash
# Round 2: residency, drafter, long context + prefix cache, concurrency
set -u
export HOME=/Users/alexander
BIN=/Users/alexander/llama.cpp/build/bin
M="/Users/alexander/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DFLASH="/Users/alexander/models/qwen4/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
OUT="/Users/alexander/my_hurness/bench"
SUM="$OUT/round2_result.txt"
PORT=8124

echo "== round2 $(date) ==" | tee "$SUM"

bench () {
  local name="$1"; shift
  echo "### llama-bench [$name] $*" | tee -a "$SUM"
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -p 0 -n 128 -r 2 "$@" 2>&1 | grep -E "^\| qwen" | tee -a "$SUM"
}
bench "mlock"   -lm mlock
bench "no_mmap" --no-mmap

serve () {
  local name="$1"; shift
  "$BIN/llama-server" -m "$M" -ngl 99 -fa 1 -c 16384 --host 127.0.0.1 --port $PORT "$@" \
      > "$OUT/srv2_${name}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 240); do
    curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && break
    sleep 1
  done
  echo "### server [$name] $*" | tee -a "$SUM"
}

serve "dflash" --spec-type draft-dflash -md "$DFLASH" --spec-draft-n-max 4
P="Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."
curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$P\"}],\"max_tokens\":192,\"temperature\":0,\"stream\":false}" > /dev/null
grep -E "eval time|prompt eval|draft acceptance" "$OUT/srv2_dflash.log" | tail -4 | tee -a "$SUM"
kill $SRV 2>/dev/null; sleep 3

serve "longctx" --spec-type draft-mtp --spec-draft-n-max 2
python3 /Users/alexander/my_hurness/bench/make_longreq.py > /tmp/longreq.json
echo "-- request 1 (cold prefill) --" | tee -a "$SUM"
curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv2_longctx.log" | tail -2 | tee -a "$SUM"
echo "-- request 2 (same prefix, cache reuse) --" | tee -a "$SUM"
curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d @/tmp/longreq.json > /dev/null
grep -E "prompt eval time|eval time" "$OUT/srv2_longctx.log" | tail -2 | tee -a "$SUM"
kill $SRV 2>/dev/null; sleep 3

serve "conc4" -np 4 --spec-type draft-mtp --spec-draft-n-max 2
for i in 1 2 3 4; do
  curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain in detail item $i: how speculative decoding works with MTP heads.\"}],\"max_tokens\":128,\"temperature\":0.7,\"stream\":false}" > /dev/null &
done
wait
echo "-- concurrency timings --" | tee -a "$SUM"
grep -E "eval time|prompt eval time" "$OUT/srv2_conc4.log" | tail -12 | tee -a "$SUM"
kill $SRV 2>/dev/null
echo "DONE2" | tee -a "$SUM"

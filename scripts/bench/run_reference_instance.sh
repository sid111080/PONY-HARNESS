#!/usr/bin/env bash
# run_reference_instance.sh — запуск НАШЕГО инстанса llama-server в clean-профиле
# (my_hurness.md §3.1: clean = spec OFF, reasoning OFF, ctx 32K, text-only без mmproj).
#
# Назначение: эталонный замер Unsloth × GGUF (clean) на ТОМ ЖЕ бинарнике и ТОМ ЖЕ
# файле весов, что и студия — для честного сравнения движков/форматов.
#
# ВНИМАНИЕ (RAM): не запускать, пока инстанс студии держит модель в памяти
# (~46.5 ГБ RSS) — второго полного инстанса (~40 ГБ) в 96 ГБ не влезет.
# Требуется либо выгрузка модели из памяти студии, либо окно с закрытой студией.
#
# Остановка: Ctrl+C или kill по PID из лога.
set -euo pipefail

LLAMA_BIN="${LLAMA_BIN:-/Users/alexander/.unsloth/llama.cpp/build/bin/llama-server}"
GGUF="${GGUF:-/Users/alexander/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
PORT="${PORT:-51734}"
CTX="${CTX:-32768}"
LOG="${LOG:-/tmp/llama_clean_reference.log}"

if [ ! -x "$LLAMA_BIN" ]; then echo "ERROR: нет бинарника $LLAMA_BIN" >&2; exit 1; fi
if [ ! -f "$GGUF" ]; then echo "ERROR: нет файла весов $GGUF" >&2; exit 1; fi

echo "[runbook] запуск llama-server (clean): порт $PORT, ctx $CTX, log $LOG"
echo "[runbook] после готовности (curl http://127.0.0.1:$PORT/health):"
echo "  python3 scripts/bench/bench_runner.py --url http://127.0.0.1:$PORT \\"
echo "    --model qwen4-ud-q4_k_xl --engine-label unsloth-clean --profile-label clean \\"
echo "    --ctx-label 32K --needle-tokens 8192 --out-dir reports \\"
echo "    --notes 'own llama-server instance; studio binary; clean flags (no spec/reasoning/mmproj)'"
echo "[runbook] product-профиль меряется ПРОТИВ живого инстанса студии (порт 51733, нужен API-ключ)."

exec "$LLAMA_BIN" \
  -m "$GGUF" \
  --alias qwen4-ud-q4_k_xl \
  --host 127.0.0.1 --port "$PORT" \
  -c "$CTX" --parallel 1 \
  --flash-attn on --kv-unified --no-context-shift \
  -ngl -1 --jinja --metrics \
  --verbosity 3 2>&1 | tee "$LOG"

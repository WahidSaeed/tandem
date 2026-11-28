#!/usr/bin/env bash
# Runs the whole translator on the M1 laptop, fully offline:
#   whisper-server :8002 (ASR, Metal) · llama-server :8001 (translator) · app :8000
#
#   ./scripts/run_mac.sh                    # base model
#   LORA=adapters/de-en/tandem-de-en-1.7b-lora.gguf ./scripts/run_mac.sh   # with the distilled language pack
set -euo pipefail
cd "$(dirname "$0")/.."
M=~/models
LLM="${LLM:-$M/Qwen3-1.7B-Q4_K_M.gguf}"
ASR_GGML="${ASR_GGML:-$M/ggml-small-q5_1.bin}"   # turbo is ~3x slower on an 8 GB M1

pids=()
trap 'kill ${pids[@]} 2>/dev/null' EXIT

whisper-server -m "$ASR_GGML" --host 127.0.0.1 --port 8002 -l auto -t 4 -ac "${ASR_CTX:-384}" >/tmp/lt-whisper.log 2>&1 &
pids+=($!)

llm_args=(-m "$LLM" --host 127.0.0.1 --port 8001 -ngl 99 -c 2048 --jinja --reasoning-budget 0 --alias "${MT_ALIAS:=$([ -n "${LORA:-}" ] && echo tandem-de-en || echo base)}")
if [ -n "${LORA:-}" ]; then llm_args+=(--lora "$LORA"); fi
llama-server "${llm_args[@]}" >/tmp/lt-llama.log 2>&1 &
pids+=($!)

for port in 8002 8001; do
  until curl -s "http://127.0.0.1:$port/" >/dev/null 2>&1; do sleep 1; done
done
echo "whisper + llama ready (logs: /tmp/lt-whisper.log, /tmp/lt-llama.log)"

export ASR_BACKEND=whispercpp TTS_BACKEND="${TTS_BACKEND:-pocket}" MT_BASE_URL=http://127.0.0.1:8001/v1 MT_MODEL="$MT_ALIAS"
cd server && ../.venv-mac/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000

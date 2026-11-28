#!/usr/bin/env bash
# Serves the translator (base model + language-pack LoRA adapters) with vLLM on :8001.
# Before the adapter exists, it serves the base model only (set MT_MODEL to the base name).
#
#   BASE_MODEL=Qwen/Qwen3-1.7B ./scripts/serve_mt.sh
#
# Each pack in ./adapters/<name>/ (e.g. adapters/de-en) is exposed as model "<name>".
set -euo pipefail
cd "$(dirname "$0")/.."

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-1.7B}"
args=(serve "$BASE_MODEL" --port 8001 --max-model-len 2048
      --gpu-memory-utilization "${MT_GPU_UTIL:-0.35}")   # leave room for Whisper + XTTS

mods=()
for dir in adapters/*/; do
  [ -f "$dir/adapter_config.json" ] || continue
  mods+=("$(basename "$dir")=$PWD/$dir")
done
if [ ${#mods[@]} -gt 0 ]; then
  args+=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --lora-modules "${mods[@]}")
  echo "adapters: ${mods[*]}"
fi
exec vllm "${args[@]}"

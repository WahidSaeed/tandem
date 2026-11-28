#!/usr/bin/env bash
# One-time setup on the AWS GPU box (Deep Learning AMI, Ubuntu 22.04). Idempotent.
#   ssh ... 'bash ~/tandem/scripts/setup_gpu.sh'
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg libsndfile1 tmux >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Two venvs: vLLM and coqui-tts pin different torch/transformers versions.
[ -d ~/venv-mt ]  || uv venv -q -p 3.11 ~/venv-mt
[ -d ~/venv-app ] || uv venv -q -p 3.11 ~/venv-app
VIRTUAL_ENV=~/venv-mt  uv pip install -q vllm
VIRTUAL_ENV=~/venv-app uv pip install -q -r server/requirements.txt

# Pre-download models so the first demo start is fast.
COQUI_TOS_AGREED=1 ~/venv-app/bin/python - <<'PY'
from faster_whisper import WhisperModel
WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
from TTS.api import TTS
TTS("tts_models/multilingual/multi-dataset/xtts_v2")
print("ASR + TTS models cached")
PY
~/venv-mt/bin/hf download "${BASE_MODEL:-Qwen/Qwen3-1.7B}" >/dev/null && echo "base LLM cached"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "SETUP DONE"

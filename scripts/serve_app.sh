#!/usr/bin/env bash
# Starts the realtime app (VAD + Whisper + XTTS + web client) on :8000.
#   MT_MODEL=de-en ./scripts/serve_app.sh        # after the adapter is trained
#   MT_MODEL=Qwen/Qwen3-1.7B ./scripts/serve_app.sh   # base model, for the before/after demo
set -euo pipefail
cd "$(dirname "$0")/../server"
export COQUI_TOS_AGREED=1
# The Deep Learning AMI puts an older system cuDNN on LD_LIBRARY_PATH, which breaks
# torch's bundled cuDNN (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED in XTTS).
unset LD_LIBRARY_PATH
exec uvicorn app:app --host 0.0.0.0 --port 8000

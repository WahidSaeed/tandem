# Tandem: two people, two languages, one conversation, in your own voice

A phone or laptop on the table between a German and an English speaker. Each person speaks normally and hears the other **in their own language, in the other person's own (cloned) voice**, translated clause by clause rather than sentence by sentence.

Built for the BIG BERLIN HACK **distil labs "Going Offline"** track: the translator is a small `Qwen3-1.7B` model distilled with distil labs (`adapters/de-en/tandem-de-en-1.7b-lora.gguf`, 26 MB LoRA), and the full pipeline can run completely offline with no cloud LLM.

```
phone/laptop browser                         laptop (M1) or GPU box
┌──────────────────────┐   16 kHz PCM   ┌───────────────────────────────────────────────┐
│ mic (echo-cancelled) ├──────────────► │ Silero VAD: chunk at 240 ms pause,            │
│                      │   WebSocket    │             utterance end at 700 ms           │
│ split-screen UI      │                │ whisper.cpp / faster-whisper (+ lang ID)      │
│ (top half rotated    │ ◄──────────────┤ distilled translator: base + de-en adapter    │
│  for the person      │ text + 24 kHz  │   (llama.cpp / vLLM) → text or <WAIT>         │
│  opposite)           │   PCM audio    │ Kyutai Pocket / Phonon / XTTS-v2 / Piper TTS  │
└──────────────────────┘                └───────────────────────────────────────────────┘
```

**The distilled model's job** (`distil/de-en/TASK.md`): incremental translation of noisy ASR chunks. It outputs only the translation, continues the sentence so far, and says `<WAIT>` when a fragment can't be translated without guessing (e.g. the German verb is still to come). Base small models fail at exactly this, which `eval/eval.py` measures.

## Eval results (106 held-out rows, `distil/de-en/test.jsonl`)

| model | chrF | wait_acc | clean | wrong_lang | never_wait | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen3-1.7B`, vLLM L4) | 22.3 | 37.5 | 100.0 | 58.3 | 0.0 | 138 | 220 |
| `tandem-1.7b` (distilled, vLLM L4) | **68.2** | **90.6** | 96.5 | **0.0** | 0.0 | 165 | 236 |
| `tandem-1.7b-q4-laptop` (Q4_K_M + LoRA, M1 `llama.cpp`) | **67.2** | **87.5** | 97.7 | **0.0** | 0.0 | 946 | 1843 |

Raw outputs are saved in [eval/results.json](eval/results.json) and [eval/results-laptop.json](eval/results-laptop.json).

## Layout
| Path | What |
|---|---|
| `server/app.py` | FastAPI + WebSocket server, Aikido Zen runtime protection, `/health`, `/api/metrics` |
| `server/pipeline/prompt.py` | Input/output format shared by training data, inference, and eval |
| `server/pipeline/vad.py` | Streaming Silero VAD clause segmenter (latency knobs in `config.py`) |
| `server/pipeline/{asr,asr_cpp}.py` | `faster-whisper` (CUDA) / `whisper.cpp` (Metal) ASR backends |
| `server/pipeline/mt.py` | OpenAI-compatible incremental translator client |
| `server/pipeline/{tts_pocket,tts_phonon,tts_piper,tts}.py` | Kyutai Pocket TTS (default offline voice cloning), Gradium Phonon, Piper, XTTS-v2 |
| `server/pipeline/backends.py` | Shared ASR/TTS backend builder used by `app.py` and `bench/latency.py` |
| `server/pipeline/metrics.py` | Embedded ClickHouse (`chDB`) latency & `<WAIT>` telemetry |
| `server/pipeline/session.py` | Live loop: ASR→MT runs concurrently with TTS playback + owner/guest voice lifecycle |
| `client/` | Split-screen phone UI (`index.html`), live latency dashboard (`dashboard.html`), mic capture (`worklet.js`) |
| `distil/` | Seed builder (`build_dataset.py`), task prompt, `train.jsonl` / `test.jsonl`, distillation runs |
| `eval/eval.py` | Distilled vs. base vs. cloud benchmark on the held-out set |
| `bench/latency.py`, `bench/ws_client.py` | Offline WAV pipeline benchmark & WebSocket streaming test client |
| `adapters/de-en/` | Distilled GGUF LoRA language pack (`tandem-de-en-1.7b-lora.gguf`) |
| `tests/test_tandem.py` | Unit & integration tests (VAD, MT, chDB privacy, session lifecycle, FastAPI/Zen/WS) |

## 1. Run locally on Mac + iPhone (HTTPS PWA, ~120 ms TTS first audio)
Starts `whisper-server` (:8002), `llama-server` (:8001, with the distilled LoRA pack if present), and the FastAPI app (:8000) over HTTPS with Gradium Phonon TTS (`TTS_BACKEND=phonon` default; set `TTS_BACKEND=pocket` for Kyutai Pocket TTS, or `HTTPS=0` for plain HTTP):
```bash
./scripts/run_mac.sh
```
Open https://localhost:8000 on your Mac, or open the printed `https://<mac-ip>:8000` URL on your iPhone (same Wi-Fi or iPhone Hotspot), accept the local certificate once (**Show Details → visit this website**), and tap **Share → Add to Home Screen** to install Tandem as a full-screen iPhone app. Live metrics: `/dashboard.html`.

## 2. Run on a GPU box (AWS)
`g6.xlarge` (L4 24 GB) or `g5.xlarge` (A10G 24 GB) in `eu-central-1`:
```bash
bash scripts/setup_gpu.sh

# terminal 1: translator
source ~/venv-mt/bin/activate && BASE_MODEL=Qwen/Qwen3-1.7B ./scripts/serve_mt.sh
# terminal 2: app (MT_MODEL=base name until the adapter exists, then MT_MODEL=de-en)
source ~/venv-app/bin/activate && MT_MODEL=de-en ./scripts/serve_app.sh
```
Set `TTS_ENABLED=0` to test text-only. Browsers require HTTPS or `localhost` for microphone access (`ssh -L 8000:localhost:8000 ...` or `cloudflared tunnel --url http://localhost:8000`).

## 3. Measure, eval, and test
```bash
# Offline pipeline latency on a recorded WAV (uses configured ASR_BACKEND / TTS_BACKEND)
cd server && ASR_BACKEND=whispercpp TTS_BACKEND=phonon ../.venv-mac/bin/python ../bench/latency.py ../bench/sample_de.wav

# Held-out translation + <WAIT> eval
python3 eval/eval.py \
  --target "distilled|http://localhost:8001/v1|tandem-de-en" \
  --target "base|http://localhost:8001/v1|Qwen/Qwen3-1.7B"

# Automated test suite
./.venv-mac/bin/python -m unittest discover -s tests -v
```

## Privacy & Security
See [SECURITY.md](SECURITY.md):
- **On-device only:** ASR, translation, speech synthesis, and Kyutai Pocket voice cloning run locally without internet.
- **Guest voices stay in RAM:** only the phone owner's voice can be persisted (`voices/owner-<lang>.safetensors`, `chmod 600`), selectable and deletable directly from the UI (`Owner` selector and `Forget owner` button).
- **Runtime protection:** Aikido Zen wraps the FastAPI server (`403` on path traversal/injection/SSRF), and WebSocket frames/control payloads are bounded.

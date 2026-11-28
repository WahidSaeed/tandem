# Tandem: two people, two languages, one conversation, in your own voice

A phone on the table between a German and an English speaker. Each person speaks normally and
hears the other **in their own language, in the other person's own (cloned) voice**, about 1 s
behind, translated clause by clause rather than sentence by sentence.

Built for the BIG BERLIN HACK **distil labs "Going Offline"** track: the translator is a small
model distilled with distil labs (one LoRA adapter per language pack), and no cloud LLM is used.

```
phone/laptop browser                         GPU box (or laptop)
┌──────────────────────┐   16 kHz PCM   ┌───────────────────────────────────────────────┐
│ mic (echo-cancelled) ├──────────────► │ Silero VAD: chunk at 240 ms pause,            │
│                      │   WebSocket    │             utterance end at 700 ms           │
│ split-screen UI      │                │ faster-whisper large-v3-turbo (+ lang ID)     │
│ (top half rotated    │ ◄──────────────┤ distilled translator: base + de-en adapter    │
│  for the person      │ text + 24 kHz  │   (vLLM, OpenAI API) → text or <WAIT>         │
│  opposite)           │   PCM audio    │ XTTS-v2 streaming, voice cloned per speaker   │
└──────────────────────┘                └───────────────────────────────────────────────┘
```

**The distilled model's job** (`distil/de-en/TASK.md`): incremental translation of noisy ASR
chunks. It outputs only the translation, continues the sentence so far, and says `<WAIT>` when a
fragment can't be translated without guessing (e.g. the German verb is still to come). Base small
models fail at exactly this, which `eval/eval.py` measures.

## Layout
| Path | What |
|---|---|
| `server/pipeline/prompt.py` | Input/output format. Shared by training data, inference and eval |
| `server/pipeline/vad.py` | Streaming clause segmenter (latency knobs in `config.py`) |
| `server/pipeline/{asr,mt,tts}.py` | Whisper / translator client / XTTS voice cloning |
| `server/pipeline/session.py` | Live loop: ASR→MT runs concurrently with TTS playback |
| `client/` | Phone UI, mic capture (AudioWorklet), audio playback |
| `distil/build_dataset.py` | Seed examples → `distil/de-en/train.jsonl` + held-out `test.jsonl` |
| `eval/eval.py` | Distilled vs. base vs. cloud on the held-out set (the track's evidence) |
| `bench/latency.py` | Per-stage latency on a recorded WAV |
| `adapters/` | Downloaded LoRA language packs |

## 1. distil labs (start this first; training takes time)
```bash
python3 distil/build_dataset.py      # regenerates train/test jsonl from the seeds
```
Upload `distil/de-en/train.jsonl` and use `TASK.md` + `system_prompt.txt` as the task description,
following their `hackathon.md` (rename `question`/`answer` if their format differs). **Don't upload
`test.jsonl`.** Ask the on-site engineers:
- which base models are available (≈1–2B, good German, e.g. Qwen3-1.7B) and use the same one below
- that you can export the **LoRA adapter**; put it in `adapters/de-en/`

## 2. GPU box (AWS)
`g6.xlarge` (L4 24 GB) or `g5.xlarge` (A10G 24 GB) in **eu-central-1 (Frankfurt)** for low
round-trip time from Berlin, using the Deep Learning AMI (Ubuntu, CUDA 12 + cuDNN 9).

```bash
# two venvs: vLLM and coqui-tts pin different torch/transformers versions
python3 -m venv ~/venv-mt  && ~/venv-mt/bin/pip install vllm
python3 -m venv ~/venv-app && ~/venv-app/bin/pip install -r server/requirements.txt

# terminal 1: translator
source ~/venv-mt/bin/activate && BASE_MODEL=Qwen/Qwen3-1.7B ./scripts/serve_mt.sh
# terminal 2: app (MT_MODEL=base name until the adapter exists, then MT_MODEL=de-en)
source ~/venv-app/bin/activate && MT_MODEL=Qwen/Qwen3-1.7B ./scripts/serve_app.sh
```
The first start downloads Whisper turbo (~1.6 GB) and XTTS-v2 (~1.8 GB). Set `TTS_ENABLED=0` to test
text-only.

### Opening it on the phone or laptop
Browsers only allow the microphone over HTTPS or on `localhost`:
- **Laptop:** `ssh -L 8000:localhost:8000 ubuntu@<box>` then open http://localhost:8000
- **Phone:** on the box, `cloudflared tunnel --url http://localhost:8000` and open the printed https URL

## 3. Measure, then tune
```bash
cd server && python3 ../bench/latency.py ../bench/your_recording.wav
```
The target is about 0.7–1.2 s from the speaker's pause to the first translated audio. Tuning knobs (env vars):
`CLAUSE_SILENCE_MS` (lower = snappier, more fragments), `MAX_CHUNK_S`, `TTS_STREAM_CHUNK`
(lower = earlier first audio), `ENROLL_SECONDS` (speech needed before the voice is cloned;
until then a built-in voice is used).

## 4. Evidence for the judges
```bash
python3 eval/eval.py \
  --target "distilled|http://localhost:8001/v1|de-en" \
  --target "base|http://localhost:8001/v1|Qwen/Qwen3-1.7B" \
  --target "cloud|https://api.openai.com/v1|<big-model>|OPENAI_API_KEY"
```
This prints a markdown table (chrF, `<WAIT>` accuracy, clean-output rate, wrong-language rate,
latency) and writes per-row outputs to `eval/results.json` for slides. Grow `TEST` in
`distil/build_dataset.py` to 40–50 rows before the final numbers.

## Notes
- **Offline story:** everything (ASR, translator, TTS) is self-hosted and nothing calls a cloud
  API. For the "works with no internet" claim, run the translator locally on the laptop with
  `llama-server -m base.gguf --lora adapters/de-en.gguf --port 8001` (`MT_BASE_URL` points at it);
  the app talks to any OpenAI-compatible endpoint.
- **Echo:** the browser's echo cancellation plus "mute mic while speaking" stop the phone from
  translating its own voice.
- **Consent:** voices are cloned only in-session from the live mic and dropped on "Reset voices".
- **License:** XTTS-v2 is non-commercial (CPML). That's fine for the hackathon, but swap it before shipping.

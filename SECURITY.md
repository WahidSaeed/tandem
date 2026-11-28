# Security

Tandem listens to private conversations, so it is built to keep them on the device.

## What stays local
- Speech recognition, translation, speech output **and voice cloning** all run on the device.
  No audio, text or voice leaves it, with the network off.
- Voice cloning (Kyutai Pocket TTS) happens live: each speaker is cloned from their first ~8 s
  of speech, on the device, in under a second.
- **A guest's voice is never stored.** It exists only in that conversation's memory and is
  dropped on reset or disconnect; the raw sample is discarded right after cloning.
- **Only the phone owner's voice is saved** (`voices/owner-<lang>.safetensors`, chmod 600,
  git-ignored), so the owner sounds like themselves from the first sentence. The owner is set
  with `OWNER_LANG` or the `{"type":"owner","lang":"de"}` message, and
  `{"type":"forget_owner"}` deletes the saved voice.
- Latency metrics (ClickHouse/chDB) store timings only. Conversation text is stored only
  with `METRICS_LOG_TEXT=1`.
- API keys live in `.env.local` (git-ignored, chmod 600), never in the code. The optional
  Gradium cloud voices (`TTS_BACKEND=phonon`) follow the same rule: a guest's voice file is
  deleted as soon as it is loaded.

## Aikido
- **Aikido Zen** (runtime protection, open source) wraps the server at startup
  (`server/app.py`). It runs locally without an account and blocks path traversal,
  shell/SQL injection and SSRF attempts with a 403. Tested: requests for
  `/%2e%2e/%2e%2e/.env.local` are blocked. Set `AIKIDO_TOKEN` to report attacks to an
  Aikido dashboard, `AIKIDO_BLOCK=false` to detect only, `AIKIDO_DISABLE=true` to turn it off.
- **Aikido Safe Chain** checks every package we install against Aikido's malware feed
  before it is downloaded:
  ```
  npm install -g @aikidosec/safe-chain
  aikido-uv pip install -r server/requirements-mac.txt   # Python
  aikido-npm install                                      # the iPhone app
  ```

## Server hardening
- WebSocket audio frames over 64 KB or with an odd byte count are dropped; control messages
  are length-limited and parsed defensively.
- The server binds to the local network only; for the phone it is reached over the
  iPhone's own hotspot.

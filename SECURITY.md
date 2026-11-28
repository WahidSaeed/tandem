# Security

Tandem listens to private conversations, so it is built to keep them on the device.

## What stays local
- Speech recognition, translation and speech output all run on the laptop or phone. No audio
  or text leaves the device during a conversation.
- The only network call is the optional, one-time voice clone (Gradium API, ~8 s of the
  speaker's voice). Voices can be cloned before the conversation and preloaded with
  `PHONON_VOICES`, which makes the whole conversation offline.
- Latency metrics (ClickHouse/chDB) store timings only. Conversation text is stored only
  with `METRICS_LOG_TEXT=1`.
- API keys live in `.env.local` (git-ignored, chmod 600), never in the code.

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

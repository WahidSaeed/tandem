"""Gradium Phonon TTS: on-device, streaming, in each speaker's cloned voice.

Cloning (once per speaker) is one Gradium API call: ~8 s of the speaker's own speech is
uploaded, Gradium returns a Phonon voice file (.safetensors), and from then on synthesis runs
fully offline. Without a network or an API key the built-in voice is used instead.

For a fully offline demo, clone beforehand and preload the files:
  PHONON_VOICES="de=voices/anna.safetensors,en=voices/tom.safetensors"
(key = the language that speaker speaks).

Phonon 40m multilingual is CC BY-NC 4.0 (non-commercial).
"""
import json
import logging
import os
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from .backends import configure_offline_hub
from .tts_piper import _resample  # 24 kHz output helper

log = logging.getLogger("phonon")
API = "https://api.gradium.ai/api"
VOICE_DIR = Path(__file__).resolve().parents[2] / "voices"


def _load_env_key() -> str | None:
    key = os.environ.get("GRADIUM_API_KEY")
    env = Path(__file__).resolve().parents[2] / ".env.local"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GRADIUM_API_KEY="):
                key = line.split("=", 1)[1].strip()
    return key


class PhononTTS:
    def __init__(self, s):
        configure_offline_hub()
        import ptts
        model = os.environ.get("PHONON_MODEL", "hf://gradium/phonon-40m-multilingual")
        self.tts = {lang: ptts.TTS(model=model, lang=lang) for lang in s.languages}
        self.lock = threading.Lock()
        self.key = _load_env_key()
        self.supports_cloning = bool(self.key)
        self.preloaded: dict[str, str] = {}
        for item in filter(None, os.environ.get("PHONON_VOICES", "").split(",")):
            lang, path = item.split("=", 1)
            self.preloaded[lang] = self._register(Path(path))
        VOICE_DIR.mkdir(exist_ok=True)

    def _register(self, path: Path) -> str:
        name = path.stem
        with self.lock:
            for t in self.tts.values():
                t.add_voice(name, str(path))
        return name

    def preloaded_voice(self, lang: str) -> str | None:
        return self.preloaded.get(lang)

    def owner_voice(self, owner_lang: str) -> str | None:
        """The owner's saved voice, for translations of what the owner says (or None)."""
        p = VOICE_DIR / f"phonon-owner-{owner_lang}.safetensors"
        return self._register(p) if p.exists() else None

    def forget_owner(self):
        for p in VOICE_DIR.glob("phonon-owner-*.safetensors"):
            p.unlink()
        log.info("owner voice deleted")

    # --- cloning via the Gradium API (needs network once per speaker) ---
    def _request(self, method, url, body=None, headers=None, timeout=60):
        req = urllib.request.Request(url, data=body, method=method,
                                     headers={"x-api-key": self.key, **(headers or {})})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def make_voice(self, audio_16k: np.ndarray, lang: str = "en", persist: bool = False) -> str | None:
        if not self.key:
            log.warning("no GRADIUM_API_KEY: using the built-in voice")
            return None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                sf.write(f.name, audio_16k, 16000)
                wav = Path(f.name).read_bytes()
            boundary = uuid.uuid4().hex
            name = f"live-{lang}-{int(time.time())}"
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                     for k, v in {"name": name, "language": lang, "start_s": "0"}.items()]
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="audio_file"; '
                         f'filename="sample.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n")
            parts.append(f"--{boundary}--\r\n".encode())
            uid = json.loads(self._request("POST", f"{API}/voices/", b"".join(parts),
                                           {"Content-Type": f"multipart/form-data; boundary={boundary}"}))["uid"]
            for _ in range(30):
                if json.loads(self._request("GET", f"{API}/voices/embeddings/{uid}/default")).get("found"):
                    break
                time.sleep(1)
            blob = self._request("GET", f"{API}/voices/embeddings/{uid}/default/blob?as_safetensors=1")
            # only the phone owner's voice is kept; a guest's file is deleted once loaded
            path = VOICE_DIR / (f"phonon-owner-{lang}.safetensors" if persist else f"{name}.safetensors")
            path.write_bytes(blob)
            if persist:
                path.chmod(0o600)
            try:
                return self._register(path)
            finally:
                if not persist:
                    path.unlink(missing_ok=True)
        except Exception as e:  # offline, quota, ...: keep talking with the built-in voice
            log.warning("voice cloning failed (%s): using the built-in voice", e)
            return None

    # --- offline synthesis ---
    def stream(self, text: str, lang: str, voice: str | None = None):
        if not text.strip():
            return
        t = self.tts[lang]
        with self.lock:
            for chunk in t.stream(text, voice=voice):
                audio = np.asarray(getattr(chunk, "audio", chunk), dtype=np.float32).reshape(-1)
                sr = getattr(chunk, "sample_rate", None) or getattr(t, "sample_rate", 24000)
                yield _resample(audio, sr)

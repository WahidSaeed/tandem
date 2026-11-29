"""Kyutai Pocket TTS: on-device speech with on-device voice cloning, no network at all.

Privacy model
- Each speaker is cloned live from their first ~8 s of speech, entirely on this device.
- A guest's voice exists only in memory, inside their conversation. It is never written to
  disk and is gone when the conversation is reset or closed.
- Only the phone owner's voice is kept (voices/owner-<lang>.safetensors, chmod 600), so the
  owner is heard in their own voice from the first sentence next time. `forget_owner()`
  deletes it.

A voice is a model state conditioned on the speaker's audio, built for the language it will
*speak*: the German speaker's voice is cloned into the English model, and vice versa.
"""
import logging
import os
import threading
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from .backends import configure_offline_hub
from .tts_piper import _resample  # 24 kHz output helper

log = logging.getLogger("pocket")
VOICE_DIR = Path(__file__).resolve().parents[2] / "voices"
LANG_MODEL = {"de": "german", "en": "english"}
OTHER = {"de": "en", "en": "de"}


class PocketTTS:
    def __init__(self, s):
        configure_offline_hub()
        from pocket_tts import TTSModel
        self.models = {lang: TTSModel.load_model(language=LANG_MODEL[lang]) for lang in s.languages}
        self.supports_cloning = all(getattr(m, "has_voice_cloning", False) for m in self.models.values())
        if not self.supports_cloning:
            log.warning("PocketTTS loaded without voice-cloning weights (kyutai/pocket-tts); "
                        "using built-in voices only")
        self.sr = next(iter(self.models.values())).sample_rate
        self.lock = threading.Lock()  # generation is not thread-safe per model
        self.default = {lang: m.get_state_for_audio_prompt(
            os.environ.get(f"POCKET_DEFAULT_VOICE_{lang.upper()}", "juergen" if lang == "de" else "alba"))
            for lang, m in self.models.items()}
        VOICE_DIR.mkdir(exist_ok=True)

    # ---- owner voice: the only one ever stored ------------------------------------------
    def _owner_path(self, speaks: str) -> Path:
        return VOICE_DIR / f"pocket-owner-{speaks}.safetensors"

    def owner_voice(self, owner_lang: str):
        """The owner's saved voice, for translations of what the owner says (or None)."""
        speaks = OTHER[owner_lang]
        if not getattr(self.models[speaks], "has_voice_cloning", False):
            return None
        p = self._owner_path(speaks)
        if not p.exists():
            return None
        return {"state": self.models[speaks].get_state_for_audio_prompt(p), "speaks": speaks}

    def forget_owner(self):
        for p in VOICE_DIR.glob("pocket-owner-*.safetensors"):
            p.unlink()
        log.info("owner voice deleted")

    # ---- live cloning --------------------------------------------------------------------
    def make_voice(self, audio_16k: np.ndarray, lang: str = "en", persist: bool = False):
        """Clone the person speaking `lang`, for the language their words are translated to."""
        speaks = OTHER[lang]
        if not getattr(self.models[speaks], "has_voice_cloning", False):
            return None
        pcm = torch.from_numpy(resample_poly(audio_16k, self.sr, 16000).astype(np.float32))[None]
        with self.lock:
            state = self.models[speaks].get_state_for_audio_prompt(pcm)
        if persist:  # the owner only
            from pocket_tts import export_model_state
            p = self._owner_path(speaks)
            export_model_state(state, p)
            p.chmod(0o600)
            log.info("owner voice saved -> %s", p.name)
        return {"state": state, "speaks": speaks}

    # ---- synthesis -------------------------------------------------------------------------
    def stream(self, text: str, lang: str, voice=None):
        if not text.strip():
            return
        state = voice["state"] if voice and voice.get("speaks") == lang else self.default[lang]
        with self.lock:
            for chunk in self.models[lang].generate_audio_stream(state, text):
                yield _resample(chunk.numpy().reshape(-1).astype(np.float32), self.sr)

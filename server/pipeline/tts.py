"""Streaming voice-cloning TTS (XTTS-v2, 24 kHz output).

Note: XTTS-v2 is under the Coqui Public Model License (non-commercial) — fine for a
hackathon demo; swap for a commercially licensed model before shipping.
"""
import os
import tempfile
import threading

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("COQUI_TOS_AGREED", "1")
from TTS.api import TTS  # noqa: E402

SR_OUT = 24000

Voice = tuple  # (gpt_cond_latent, speaker_embedding)


class TTSEngine:
    supports_cloning = True

    def __init__(self, s):
        self.s = s
        api = TTS(s.tts_model).to(s.tts_device)
        self.model = api.synthesizer.tts_model
        self.lock = threading.Lock()  # one GPU, one synthesis at a time
        self.default_voice = self._builtin_voice()

    def _builtin_voice(self) -> Voice | None:
        try:
            speakers = self.model.speaker_manager.speakers
            v = speakers[next(iter(speakers))]
            return v["gpt_cond_latent"], v["speaker_embedding"]
        except Exception:
            return None

    def make_voice(self, audio_16k: np.ndarray, lang: str = "en", persist: bool = False) -> Voice:
        """Clone a voice from ~6–15 s of the speaker's own speech."""
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            sf.write(f.name, audio_16k, 16000)
            with self.lock, torch.inference_mode():
                lat, emb = self.model.get_conditioning_latents(audio_path=[f.name])
        return lat, emb

    def stream(self, text: str, lang: str, voice: Voice | None):
        voice = voice or self.default_voice
        if voice is None or not text.strip():
            return
        lat, emb = voice
        with self.lock, torch.inference_mode():
            for chunk in self.model.inference_stream(
                text, lang, lat, emb,
                stream_chunk_size=self.s.tts_stream_chunk,
                enable_text_splitting=False,
            ):
                yield chunk.squeeze().float().cpu().numpy()


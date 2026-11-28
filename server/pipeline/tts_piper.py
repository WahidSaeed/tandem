"""Fast CPU TTS for the laptop (Piper, ONNX). German + English voices, ~real-time x10 on M1.

Voice cloning on the laptop is a separate step (tone-colour conversion on top of Piper);
until it is plugged in, `supports_cloning = False` and the built-in voices are used.
"""
import numpy as np
from piper import PiperVoice

SR_OUT = 24000  # what the client plays


def _resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR_OUT:
        return audio
    n = int(len(audio) * SR_OUT / sr)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


class PiperTTS:
    supports_cloning = False

    def __init__(self, s):
        self.voices = {"de": PiperVoice.load(s.piper_de), "en": PiperVoice.load(s.piper_en)}

    def make_voice(self, audio_16k: np.ndarray, lang: str = "en", persist: bool = False):
        return None

    def stream(self, text: str, lang: str, voice=None):
        if not text.strip():
            return
        for chunk in self.voices[lang].synthesize(text):
            yield _resample(chunk.audio_float_array.astype(np.float32), chunk.sample_rate)

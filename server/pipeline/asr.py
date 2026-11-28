import numpy as np
from faster_whisper import WhisperModel

from .filters import is_hallucination


class ASR:
    def __init__(self, s):
        self.langs = s.languages
        self.model = WhisperModel(s.asr_model, device=s.asr_device, compute_type=s.asr_compute_type)

    def _run(self, audio, lang, prompt):
        segments, info = self.model.transcribe(
            audio,
            language=lang,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            without_timestamps=True,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info

    def transcribe(self, audio: np.ndarray, lang: str | None = None,
                   prompt: str = "") -> tuple[str, str]:
        """Returns (text, lang). `lang` locks the language for the rest of an utterance."""
        text, info = self._run(audio, lang, prompt)
        if lang is None:
            lang = info.language
            if lang not in self.langs:
                # Restrict detection to our two languages and re-run forced.
                probs = dict(info.all_language_probs or [])
                lang = max(self.langs, key=lambda code: probs.get(code, 0.0))
                text, _ = self._run(audio, lang, prompt)
        if is_hallucination(text):
            text = ""
        return text, lang

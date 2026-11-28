"""ASR via a local whisper.cpp `whisper-server` (Metal on Apple Silicon). Laptop backend.

  whisper-server -m ~/models/ggml-small-q5_1.bin --port 8002 -l auto -ac 384
(-ac 384 ≈ 7.7 s window instead of 30 s: ~5x faster for our ≤3 s chunks)
"""
import io
import json
import re
import urllib.request
import uuid

import numpy as np
import soundfile as sf

from .filters import guess_lang, is_hallucination

LANG_NAMES = {"english": "en", "german": "de", "en": "en", "de": "de"}


def _multipart(fields: dict, wav: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="chunk.wav"\r\n'
                 f'Content-Type: audio/wav\r\n\r\n'.encode() + wav + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class WhisperCppASR:
    def __init__(self, s):
        self.url = s.asr_url.rstrip("/") + "/inference"
        self.langs = s.languages

    def _run(self, audio: np.ndarray, lang: str | None, prompt: str) -> dict:
        buf = io.BytesIO()
        sf.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
        fields = {"temperature": "0.0", "response_format": "verbose_json", "language": lang or "auto"}
        if prompt:
            fields["prompt"] = prompt
        body, ctype = _multipart(fields, buf.getvalue())
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    @staticmethod
    def _text(res: dict) -> str:
        # whisper.cpp splits segments with newlines and, with a short audio context,
        # sometimes loops the same line: join and de-duplicate.
        lines, seen = [], set()
        for line in (res.get("text") or "").splitlines():
            line = line.strip()
            if line and line.lower() not in seen:
                seen.add(line.lower())
                lines.append(line)
        return re.sub(r"\s+", " ", " ".join(lines)).strip()

    def transcribe(self, audio: np.ndarray, lang: str | None = None,
                   prompt: str = "") -> tuple[str, str]:
        res = self._run(audio, lang, prompt)
        text = self._text(res)
        if lang is None:
            detected = LANG_NAMES.get(str(res.get("language", "")).lower())
            if detected not in self.langs:
                g = guess_lang(text)
                detected = g if g in self.langs else self.langs[0]
                res = self._run(audio, detected, prompt)
                text = self._text(res)
            lang = detected
        if is_hallucination(text):
            text = ""
        return text, lang

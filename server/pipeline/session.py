"""One live conversation: mic audio in -> transcripts, translations and cloned speech out.

Two loops run concurrently so the next clause is transcribed/translated while the
previous one is still being spoken:
  process_loop: segment events -> ASR -> MT (with <WAIT> hold-back)
  speak_loop:   translated text -> streaming TTS in the *source speaker's* voice
"""
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from .config import settings
from .prompt import WAIT
from .audio import to_int16
from .vad import Segmenter

log = logging.getLogger("session")
OTHER = {"de": "en", "en": "de"}


def ms_since(t: float) -> int:
    return int((time.perf_counter() - t) * 1000)


@dataclass
class Utterance:
    lang: str
    said: list = field(default_factory=list)
    translated: list = field(default_factory=list)
    pending: str = ""


class Session:
    def __init__(self, models, send_json, send_audio):
        self.m = models
        self.id = uuid.uuid4().hex[:8]
        self.send_json = send_json
        self.send_audio = send_audio
        self.seg = Segmenter(settings)
        self.events: asyncio.Queue = asyncio.Queue()
        self.speech: asyncio.Queue = asyncio.Queue()
        self.utt: Utterance | None = None
        # source lang -> cloned voice of the person speaking it. Lives only in this session's
        # memory: a guest's voice is gone on reset or disconnect. Only the owner's is saved.
        self.voices: dict = {}
        self.owner_lang = settings.owner_lang
        self.enroll_buf = {lang: [] for lang in settings.languages}
        self._preload_voices()

    def _preload_voices(self):
        """The owner's saved voice (or voice files preloaded for a demo)."""
        tts = self.m.tts
        if (get := getattr(tts, "owner_voice", None)) and (v := get(self.owner_lang)):
            self.voices[self.owner_lang] = v
        if get := getattr(tts, "preloaded_voice", None):
            for lang in settings.languages:
                if lang not in self.voices and (v := get(lang)):
                    self.voices[lang] = v

    async def set_owner(self, lang: str):
        if lang in settings.languages and lang != self.owner_lang:
            self.owner_lang = lang
            self.voices.clear()
            self.enroll_buf = {l: [] for l in settings.languages}
            self._preload_voices()
        await self.send_json({"type": "owner", "lang": self.owner_lang,
                              "saved": self.owner_lang in self.voices})

    async def forget_owner(self):
        if forget := getattr(self.m.tts, "forget_owner", None):
            await asyncio.to_thread(forget)
        self.voices.pop(self.owner_lang, None)
        self.enroll_buf[self.owner_lang] = []
        await self.send_json({"type": "owner", "lang": self.owner_lang, "saved": False})

    # ---- input ---------------------------------------------------------
    async def on_audio(self, pcm: np.ndarray):
        for kind, audio in self.seg.feed(pcm):
            await self.events.put((kind, audio, time.perf_counter()))

    async def reset(self):
        self.seg.reset()
        self.utt = None
        self.voices.clear()
        self.enroll_buf = {lang: [] for lang in settings.languages}
        self._preload_voices()
        await self.send_json({"type": "reset"})

    async def run(self):
        await asyncio.gather(self._process_loop(), self._speak_loop())

    # ---- ASR + MT ------------------------------------------------------
    async def _process_loop(self):
        while True:
            kind, audio, t_end = await self.events.get()
            try:
                if kind == "chunk":
                    await self._on_chunk(audio, t_end)
                elif self.utt:
                    await self._translate(final=True, t_end=t_end, asr_ms=0)
                    self.utt = None
                    await self.send_json({"type": "utterance_end"})
            except Exception as e:  # keep the conversation alive
                log.exception("processing failed")
                await self.send_json({"type": "error", "message": str(e)})

    async def _on_chunk(self, audio: np.ndarray, t_end: float):
        u = self.utt
        context = " ".join((u.said + [u.pending]) if u else []).strip()
        t0 = time.perf_counter()
        text, lang = await asyncio.to_thread(self.m.asr.transcribe, audio, u.lang if u else None, context)
        asr_ms = ms_since(t0)
        if not text:
            return
        if self.utt is None:
            self.utt = Utterance(lang)
        await self.send_json({"type": "asr", "lang": lang, "text": text, "asr_ms": asr_ms})
        self.utt.pending = f"{self.utt.pending} {text}".strip()
        await self._maybe_enroll(lang, audio)
        await self._translate(final=False, t_end=t_end, asr_ms=asr_ms)

    async def _translate(self, final: bool, t_end: float, asr_ms: int):
        u = self.utt
        if not u or not u.pending:
            return
        src, tgt = u.lang, OTHER[u.lang]
        t0 = time.perf_counter()
        out = await asyncio.to_thread(
            self.m.mt.translate, f"{src}->{tgt}", " ".join(u.said), " ".join(u.translated),
            u.pending, final)
        mt_ms = ms_since(t0)
        if out == WAIT:
            await self.send_json({"type": "wait", "lang": src, "pending": u.pending, "mt_ms": mt_ms})
            self._record(src, tgt, final, True, asr_ms, mt_ms, 0, u.pending, "")
            return
        source_text = u.pending
        u.said.append(u.pending)
        u.pending = ""
        if not out:
            return
        u.translated.append(out)
        await self.send_json({"type": "mt", "src": src, "tgt": tgt, "text": out, "mt_ms": mt_ms})
        await self.speech.put((out, tgt, src, t_end, asr_ms, mt_ms, final, source_text))

    def _record(self, src, tgt, final, waited, asr_ms, mt_ms, lag_ms, source_text, translation):
        if self.m.metrics is None:
            return
        try:
            self.m.metrics.record(self.id, src, tgt, final=final, waited=waited, asr_ms=asr_ms,
                                  mt_ms=mt_ms, lag_ms=lag_ms, source_text=source_text,
                                  translation=translation)
        except Exception as e:
            log.warning("metrics: %s", e)

    async def _maybe_enroll(self, lang: str, audio: np.ndarray):
        if self.m.tts is None or not getattr(self.m.tts, "supports_cloning", True) or lang in self.voices:
            return
        buf = self.enroll_buf[lang]
        buf.append(audio)
        if sum(len(a) for a in buf) / 16000 >= settings.enroll_seconds:
            sample = np.concatenate(buf)
            self.enroll_buf[lang] = []
            owner = lang == self.owner_lang
            voice = await asyncio.to_thread(self.m.tts.make_voice, sample, lang, owner)
            del sample, buf  # raw audio of the speaker is not kept
            self.voices[lang] = voice
            if voice is not None:
                await self.send_json({"type": "enrolled", "lang": lang, "owner": owner, "saved": owner})

    # ---- TTS -----------------------------------------------------------
    async def _speak_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            text, lang, speaker, t_end, asr_ms, mt_ms, final, source_text = await self.speech.get()
            if self.m.tts is None:
                lag = ms_since(t_end) + settings.clause_silence_ms
                await self.send_json({"type": "metrics", "asr_ms": asr_ms, "mt_ms": mt_ms, "lag_ms": lag})
                self._record(speaker, lang, final, False, asr_ms, mt_ms, lag, source_text, text)
                continue
            q: asyncio.Queue = asyncio.Queue()
            voice = self.voices.get(speaker)

            def produce():
                try:
                    for chunk in self.m.tts.stream(text, lang, voice):
                        loop.call_soon_threadsafe(q.put_nowait, chunk)
                except Exception as e:
                    loop.call_soon_threadsafe(q.put_nowait, e)
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            fut = loop.run_in_executor(None, produce)
            first = True
            while (item := await q.get()) is not None:
                if isinstance(item, Exception):
                    log.error("tts failed: %s", item)
                    await self.send_json({"type": "error", "message": f"tts: {item}"})
                    continue
                if first:
                    first = False
                    # lag = time from the speaker pausing to the first translated audio
                    lag = ms_since(t_end) + settings.clause_silence_ms
                    await self.send_json({"type": "metrics", "asr_ms": asr_ms, "mt_ms": mt_ms, "lag_ms": lag})
                    self._record(speaker, lang, final, False, asr_ms, mt_ms, lag, source_text, text)
                await self.send_audio(to_int16(item))
            await fut

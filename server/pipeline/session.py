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
        self._enrolling: set[str] = set()
        self._enroll_failed: set[str] = set()
        self._enroll_pct: dict[str, int] = {}
        self._enroll_tasks: set[asyncio.Task] = set()
        self._gen = 0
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

    @staticmethod
    def _drain(q: asyncio.Queue):
        while not q.empty():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _send_state(self):
        await self.send_json({"type": "owner", "lang": self.owner_lang,
                              "saved": self.owner_lang in self.voices})
        for lang in self.voices:
            if lang != self.owner_lang:
                await self.send_json({"type": "enrolled", "lang": lang, "owner": False, "saved": False})

    def _cancel_enrolling(self):
        self._gen += 1
        self._enrolling.clear()
        self._enroll_failed.clear()
        self._enroll_pct.clear()
        for t in list(self._enroll_tasks):
            t.cancel()
        self._enroll_tasks.clear()

    async def set_owner(self, lang: str):
        if lang in settings.languages and lang != self.owner_lang:
            self._cancel_enrolling()
            self.owner_lang = lang
            self.voices.clear()
            self.enroll_buf = {l: [] for l in settings.languages}
            self._preload_voices()
        await self._send_state()

    async def forget_owner(self):
        self._gen += 1
        self._enrolling.discard(self.owner_lang)
        self._enroll_failed.discard(self.owner_lang)
        self._enroll_pct.pop(self.owner_lang, None)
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
        self._cancel_enrolling()
        self._drain(self.events)
        self._drain(self.speech)
        self.seg.reset()
        self.utt = None
        self.voices.clear()
        self.enroll_buf = {lang: [] for lang in settings.languages}
        self._preload_voices()
        await self.send_json({"type": "reset"})
        await self._send_state()

    async def run(self):
        await self._send_state()
        try:
            await asyncio.gather(self._process_loop(), self._speak_loop())
        finally:
            self._cancel_enrolling()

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
        self._maybe_enroll(lang, audio)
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

    def _maybe_enroll(self, lang: str, audio: np.ndarray):
        if (self.m.tts is None or not getattr(self.m.tts, "supports_cloning", True)
                or lang in self.voices or lang in self._enrolling or lang in self._enroll_failed):
            return
        buf = self.enroll_buf[lang]
        buf.append(audio)
        dur = sum(len(a) for a in buf) / 16000
        if dur < settings.enroll_seconds:
            pct = min(95, max(8, int(100 * dur / settings.enroll_seconds)))
            if pct > self._enroll_pct.get(lang, 0):
                self._enroll_pct[lang] = pct
                t = asyncio.create_task(self.send_json({"type": "enrolling", "lang": lang, "pct": pct}))
                self._enroll_tasks.add(t)
                t.add_done_callback(self._enroll_tasks.discard)
            return
        sample = np.concatenate(buf)
        self.enroll_buf[lang] = []
        self._enrolling.add(lang)
        owner = lang == self.owner_lang
        gen = self._gen

        async def _enroll():
            nonlocal sample
            try:
                await self.send_json({"type": "enrolling", "lang": lang, "pct": 100})
                voice = await asyncio.to_thread(self.m.tts.make_voice, sample, lang, owner)
                if gen != self._gen:
                    return
                if voice is not None:
                    self.voices[lang] = voice
                    await self.send_json({"type": "enrolled", "lang": lang, "owner": owner, "saved": owner})
                else:
                    self._enroll_failed.add(lang)
                    self._enroll_pct.pop(lang, None)
                    await self.send_json({"type": "enroll_unavailable", "lang": lang})
            except Exception as e:
                log.warning("voice enrollment failed: %s", e)
            finally:
                del sample
                self._enrolling.discard(lang)

        task = asyncio.create_task(_enroll())
        self._enroll_tasks.add(task)
        task.add_done_callback(self._enroll_tasks.discard)

    # ---- TTS -----------------------------------------------------------
    async def _speak_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            text, lang, speaker, t_end, asr_ms, mt_ms, final, source_text = await self.speech.get()
            pause_ms = settings.utterance_silence_ms if final else settings.clause_silence_ms
            if self.m.tts is None:
                lag = ms_since(t_end) + pause_ms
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
                    lag = ms_since(t_end) + pause_ms
                    await self.send_json({"type": "metrics", "asr_ms": asr_ms, "mt_ms": mt_ms, "lag_ms": lag})
                    self._record(speaker, lang, final, False, asr_ms, mt_ms, lag, source_text, text)
                await self.send_audio(to_int16(item))
            await fut

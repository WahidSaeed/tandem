"""Automated tests for Tandem's pipeline, privacy model, metrics, and FastAPI app."""
import asyncio
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from pipeline.config import settings  # noqa: E402
from pipeline.filters import guess_lang, is_hallucination  # noqa: E402
from pipeline.mt import MT, clean  # noqa: E402
from pipeline.prompt import WAIT, build_input  # noqa: E402
from pipeline.session import Session  # noqa: E402
from pipeline.vad import FRAME, Segmenter  # noqa: E402


async def until(cond, timeout=10.0):
    """Wait for a condition instead of a fixed sleep: thread work is slow on a busy machine."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


class FakeASR:
    def __init__(self, responses):
        self.responses = list(responses)

    def transcribe(self, audio, lang=None, prompt=""):
        return self.responses.pop(0) if self.responses else ("", lang or "en")


class FakeMT:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def translate(self, direction, said_so_far, translated_so_far, pending, final):
        self.calls.append((direction, said_so_far, translated_so_far, pending, final))
        return self.responses.pop(0) if self.responses else ""


class FakeTTS:
    supports_cloning = True

    def __init__(self, saved_owner=None):
        self.saved_owner = saved_owner
        self.made = []
        self.forgotten = 0
        self.spoken = []

    def owner_voice(self, owner_lang):
        return self.saved_owner

    def forget_owner(self):
        self.forgotten += 1
        self.saved_owner = None

    def make_voice(self, audio_16k, lang="en", persist=False):
        self.made.append((lang, persist, len(audio_16k)))
        v = {"lang": lang, "persist": persist}
        if persist:
            self.saved_owner = v
        return v

    def stream(self, text, lang, voice=None):
        self.spoken.append((text, lang, voice))
        yield np.zeros(480, dtype=np.float32)


class TestFiltersAndMT(unittest.TestCase):
    def test_filters(self):
        self.assertTrue(is_hallucination("Vielen Dank fürs Zuschauen!"))
        self.assertTrue(is_hallucination("Subtitles by Amara.org"))
        self.assertTrue(is_hallucination("[BLANK_AUDIO]"))
        self.assertTrue(is_hallucination("(Musik)"))
        self.assertTrue(is_hallucination("..."))
        self.assertFalse(is_hallucination("Ich brauche ein Ticket."))
        self.assertEqual(guess_lang("Ich habe ein Ticket für morgen"), "de")
        self.assertEqual(guess_lang("I need a ticket for tomorrow"), "en")

    def test_clean_and_build_input(self):
        self.assertEqual(clean("<think>internal</think> Here is the translation: \"Hello!\""), "Hello!")
        self.assertEqual(clean(f"Wait... {WAIT}"), WAIT)
        inp = build_input("de->en", "hallo", "hello", "wie geht es", False)
        self.assertIn("direction: de->en", inp)
        self.assertIn("final: false", inp)

    def test_mt_final_never_returns_wait(self):
        mt = MT.__new__(MT)
        mt.s = settings
        mt.raw = lambda _u, model=None: WAIT
        self.assertEqual(mt.translate("de->en", "", "", "ich habe", False), WAIT)
        self.assertEqual(mt.translate("de->en", "", "", "ich habe", True), "")


class TestVAD(unittest.TestCase):
    def test_segmenter_on_sample_wav(self):
        audio, sr = sf.read(ROOT / "bench" / "sample_de.wav", dtype="float32")
        self.assertEqual(sr, 16000)
        padded = np.concatenate([audio, np.zeros(16000, dtype=np.float32)])
        seg = Segmenter(settings)
        events = []
        for i in range(0, len(padded), FRAME):
            events.extend(seg.feed(padded[i:i + FRAME]))
        kinds = [k for k, _ in events]
        self.assertIn("chunk", kinds)
        self.assertEqual(kinds[-1], "end")
        seg.reset()
        self.assertEqual(seg.feed(np.zeros(FRAME, dtype=np.float32)), [])


class TestMetrics(unittest.TestCase):
    def test_chdb_metrics_privacy_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_dir = os.environ.get("METRICS_DIR")
            old_log = os.environ.get("METRICS_LOG_TEXT")
            os.environ["METRICS_DIR"] = tmp
            os.environ["METRICS_LOG_TEXT"] = "0"
            try:
                import pipeline.metrics as pm
                importlib.reload(pm)
                m = pm.Metrics("tandem-de-en", "pocket")
                m.record("sess1", "de", "en", final=False, waited=True, asr_ms=100, mt_ms=150,
                         lag_ms=0, source_text="secret de", translation="")
                m.record("sess1", "de", "en", final=True, waited=False, asr_ms=120, mt_ms=180,
                         lag_ms=650, source_text="secret de full", translation="secret en full")
                summary = m.summary()
                self.assertEqual(summary["by_model"][0]["spoken"], 1)
                self.assertEqual(summary["by_model"][0]["wait_pct"], 50.0)
                stored = m._json("SELECT source_text, translation FROM tandem.chunks")
                self.assertTrue(all(r["source_text"] == "" and r["translation"] == "" for r in stored))
            finally:
                if old_dir is None:
                    os.environ.pop("METRICS_DIR", None)
                else:
                    os.environ["METRICS_DIR"] = old_dir
                if old_log is None:
                    os.environ.pop("METRICS_LOG_TEXT", None)
                else:
                    os.environ["METRICS_LOG_TEXT"] = old_log


class TestSession(unittest.IsolatedAsyncioTestCase):
    async def test_wait_flush_and_guest_vs_owner_privacy(self):
        sent_json = []
        sent_audio = []

        async def send_json(msg):
            sent_json.append(msg)

        async def send_audio(buf):
            sent_audio.append(buf)

        tts = FakeTTS(saved_owner={"lang": "en", "persist": True})
        asr = FakeASR([("ich habe gestern", "de"), ("mit ihm gesprochen", "de")])
        mt = FakeMT([WAIT, "Yesterday I spoke with him."])
        models = SimpleNamespace(asr=asr, mt=mt, tts=tts, metrics=None)

        sess = Session(models, send_json, send_audio)
        runner = asyncio.create_task(sess.run())
        await asyncio.sleep(0.02)

        # Initial owner state was emitted on connect
        self.assertEqual(sent_json[0], {"type": "owner", "lang": "en", "saved": True})

        # Feed 8s of German (guest) audio in chunks to trigger guest cloning
        chunk_audio = np.ones(16000 * 4, dtype=np.float32) * 0.1
        await sess.events.put(("chunk", chunk_audio, 0.0))
        await sess.events.put(("chunk", chunk_audio, 0.0))
        await sess.events.put(("end", None, 0.0))
        await until(lambda: any(m["type"] == "enrolled" for m in sent_json)
                    and any(m["type"] == "utterance_end" for m in sent_json) and sent_audio)

        runner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await runner

        # Guest voice was cloned with persist=False after progress events
        self.assertEqual(len(tts.made), 1)
        self.assertEqual(tts.made[0][:2], ("de", False))
        # First chunk held (<WAIT>), second chunk spoken, enrolling progress emitted
        types = [m["type"] for m in sent_json]
        self.assertIn("enrolling", types)
        self.assertIn("wait", types)
        self.assertIn("mt", types)
        self.assertIn("utterance_end", types)
        self.assertEqual(len(sent_audio), 1)
        enrolling_pcts = [m["pct"] for m in sent_json if m["type"] == "enrolling" and m["lang"] == "de"]
        self.assertEqual(enrolling_pcts, [50, 100])
        enrolled_ev = next(m for m in sent_json if m["type"] == "enrolled")
        self.assertFalse(enrolled_ev["owner"])
        self.assertFalse(enrolled_ev["saved"])

        # Reset drops guest voice, keeps owner voice, and emits reset + owner
        sent_json.clear()
        await sess.reset()
        self.assertNotIn("de", sess.voices)
        self.assertIn("en", sess.voices)
        self.assertEqual(sent_json[0], {"type": "reset"})
        self.assertEqual(sent_json[1], {"type": "owner", "lang": "en", "saved": True})

        # Switch owner and forget owner
        sent_json.clear()
        await sess.set_owner("de")
        self.assertEqual(sess.owner_lang, "de")
        await sess.forget_owner()
        self.assertEqual(tts.forgotten, 1)
        self.assertEqual(sent_json[-1], {"type": "owner", "lang": "de", "saved": False})

    async def test_slow_enrollment_invalidated_by_reset(self):
        import threading
        sent_json = []

        class SlowTTS(FakeTTS):
            def __init__(self):
                super().__init__(saved_owner=None)
                self.started = threading.Event()
                self.release = threading.Event()

            def make_voice(self, audio_16k, lang="en", persist=False):
                self.started.set()
                self.release.wait(timeout=2.0)
                return super().make_voice(audio_16k, lang, persist)

        tts = SlowTTS()
        models = SimpleNamespace(
            asr=FakeASR([("hallo welt", "de")]),
            mt=FakeMT(["Hello world."]),
            tts=tts,
            metrics=None,
        )
        async def _noop(_b=None):
            return None

        async def _append(msg):
            sent_json.append(msg)

        sess = Session(models, _append, _noop)
        runner = asyncio.create_task(sess.run())
        await asyncio.sleep(0.01)
        await sess.events.put(("chunk", np.ones(16000 * 8, dtype=np.float32) * 0.1, 0.0))
        await until(lambda: tts.started.is_set() and any(m["type"] == "mt" for m in sent_json))
        self.assertTrue(tts.started.is_set())
        # Translation happens immediately without waiting for slow cloning
        self.assertTrue(any(m["type"] == "mt" for m in sent_json))
        await sess.reset()
        tts.release.set()
        await asyncio.sleep(0.03)
        runner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await runner
        self.assertNotIn("de", sess.voices)


class TestApp(unittest.TestCase):
    def test_health_zen_and_websocket(self):
        from fastapi.testclient import TestClient
        import app as app_mod

        fake_models = app_mod.Models(
            asr=FakeASR([]),
            mt=FakeMT([]),
            tts=FakeTTS(saved_owner={"lang": "en", "persist": True}),
            metrics=None,
        )
        orig_load = app_mod.load_models
        app_mod.load_models = lambda: fake_models
        try:
            with TestClient(app_mod.app) as client:
                r = client.get("/health")
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.json()["ok"])
                self.assertTrue(r.json()["voice_cloning"])
                self.assertEqual(client.get("/manifest.webmanifest").status_code, 200)
                self.assertEqual(client.get("/icon-192.png").status_code, 200)
                self.assertEqual(client.get("/icon-512.png").status_code, 200)

                m = client.get("/api/metrics")
                self.assertEqual(m.status_code, 200)
                self.assertEqual(m.json(), {"enabled": False})

                if app_mod.ZEN:
                    blocked = client.get("/%2e%2e/%2e%2e/.env.local")
                    self.assertEqual(blocked.status_code, 403)

                with client.websocket_connect("/ws") as ws:
                    init_ev = ws.receive_json()
                    self.assertEqual(init_ev, {"type": "owner", "lang": "en", "saved": True})
                    # Odd-length and oversized binary frames are dropped cleanly
                    ws.send_bytes(b"\x00\x01\x02")
                    ws.send_bytes(b"\x00" * (app_mod.MAX_FRAME_BYTES + 2))
                    ws.send_json({"type": "owner", "lang": "de"})
                    self.assertEqual(ws.receive_json()["lang"], "de")
                    ws.send_json({"type": "forget_owner"})
                    self.assertEqual(ws.receive_json(), {"type": "owner", "lang": "de", "saved": False})
                    ws.send_json({"type": "reset"})
                    self.assertEqual(ws.receive_json(), {"type": "reset"})
                    self.assertEqual(ws.receive_json(), {"type": "owner", "lang": "de", "saved": False})
        finally:
            app_mod.load_models = orig_load


class TestPocketPrivacy(unittest.TestCase):
    def test_without_cloning_weights_never_corrupt_voice(self):
        import pipeline.tts_pocket as tp

        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = tp.VOICE_DIR
            tp.VOICE_DIR = Path(tmp)
            try:
                tts = tp.PocketTTS(settings)
                sample = np.zeros(16000 * 2, dtype=np.float32)
                if not tts.supports_cloning:
                    self.assertIsNone(tts.make_voice(sample, lang="de", persist=False))
                    self.assertIsNone(tts.make_voice(sample, lang="en", persist=True))
                    self.assertEqual(list(Path(tmp).glob("*.safetensors")), [])
                    self.assertIsNone(tts.owner_voice("en"))
                else:
                    guest = tts.make_voice(sample, lang="de", persist=False)
                    self.assertEqual(guest["speaks"], "en")
                    self.assertEqual(list(Path(tmp).glob("*.safetensors")), [])
                    owner = tts.make_voice(sample, lang="en", persist=True)
                    self.assertEqual(owner["speaks"], "de")
                    saved = Path(tmp) / "pocket-owner-de.safetensors"
                    self.assertTrue(saved.exists())
                    self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
                    tts.forget_owner()
                    self.assertFalse(saved.exists())
            finally:
                tp.VOICE_DIR = orig_dir


class TestPhononTTS(unittest.TestCase):
    def test_phonon_stream_and_owner_lifecycle(self):
        import pipeline.tts_phonon as ph

        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = ph.VOICE_DIR
            ph.VOICE_DIR = Path(tmp)
            try:
                tts = ph.PhononTTS(settings)
                chunks = list(tts.stream("Hello world.", "en"))
                wav = np.concatenate(chunks)
                self.assertGreater(len(wav), 2400)
                self.assertTrue(np.isfinite(wav).all())

                fake_owner = Path(tmp) / "phonon-owner-en.safetensors"
                fake_owner.write_bytes(b"placeholder")
                tts.forget_owner()
                self.assertFalse(fake_owner.exists())
                self.assertIsNone(tts.owner_voice("en"))
            finally:
                ph.VOICE_DIR = orig_dir


if __name__ == "__main__":
    unittest.main()

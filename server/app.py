"""Run: uvicorn app:app --host 0.0.0.0 --port 8000   (from the server/ folder)"""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from pipeline.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")
CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"


@dataclass
class Models:
    asr: object
    mt: object
    tts: object | None
    metrics: object | None = None


def load_models() -> Models:
    from pipeline.mt import MT
    log.info("ASR backend: %s", settings.asr_backend)
    if settings.asr_backend == "whispercpp":
        from pipeline.asr_cpp import WhisperCppASR
        asr = WhisperCppASR(settings)
    else:
        from pipeline.asr import ASR
        asr = ASR(settings)
    mt = MT(settings)
    tts = None
    if settings.tts_enabled:
        log.info("TTS backend: %s", settings.tts_backend)
        if settings.tts_backend == "piper":
            from pipeline.tts_piper import PiperTTS
            tts = PiperTTS(settings)
        elif settings.tts_backend == "phonon":
            from pipeline.tts_phonon import PhononTTS
            tts = PhononTTS(settings)
        else:
            from pipeline.tts import TTSEngine
            tts = TTSEngine(settings)
    warm_up(asr, mt, tts)
    metrics = None
    try:
        from pipeline.metrics import Metrics
        metrics = Metrics(settings.mt_model, settings.tts_backend if tts else "none")
        log.info("metrics: ClickHouse (chDB) ready")
    except Exception as e:  # metrics are optional
        log.warning("metrics disabled: %s", e)
    log.info("models ready (MT -> %s @ %s)", settings.mt_model, settings.mt_base_url)
    return Models(asr, mt, tts, metrics)


def warm_up(asr, mt, tts):
    """First calls are 2-5x slower (graph compile, caches): pay that before anyone speaks."""
    import numpy as np
    silence = np.zeros(16000, np.float32)
    for lang in settings.languages:
        try:
            asr.transcribe(silence, lang)
            mt.translate(f"{lang}->{'en' if lang == 'de' else 'de'}", "", "", "hallo" if lang == "de" else "hello", True)
            if tts:
                for _ in tts.stream("Hallo." if lang == "de" else "Hello.", lang, None):
                    pass
        except Exception as e:  # a backend that isn't up yet must not stop the app
            log.warning("warm-up %s failed: %s", lang, e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = await asyncio.to_thread(load_models)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True, "mt_model": settings.mt_model, "tts": settings.tts_enabled}


@app.get("/api/metrics")
async def metrics():
    m = app.state.models.metrics
    if m is None:
        return {"enabled": False}
    return {"enabled": True, **await asyncio.to_thread(m.summary)}


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    from pipeline.session import Session
    await websocket.accept()
    session = Session(app.state.models, websocket.send_json, websocket.send_bytes)
    runner = asyncio.create_task(session.run())
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                await session.on_audio(pcm)
            elif msg.get("text"):
                if json.loads(msg["text"]).get("type") == "reset":
                    await session.reset()
    except WebSocketDisconnect:
        pass
    finally:
        runner.cancel()


app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")

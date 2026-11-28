"""Offline latency benchmark: run a recorded WAV through the exact live pipeline.

  cd server && python3 ../bench/latency.py ../bench/sample_de.wav

Prints per-chunk ASR / MT / TTS-first-audio timings. Do this FIRST on the GPU box to
see whether ~1 s behind the speaker is achievable and which stage to optimise.
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from pipeline.asr import ASR  # noqa: E402
from pipeline.config import settings  # noqa: E402
from pipeline.mt import MT  # noqa: E402
from pipeline.prompt import WAIT  # noqa: E402
from pipeline.vad import FRAME, Segmenter  # noqa: E402

OTHER = {"de": "en", "en": "de"}


def load_16k(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        n = int(len(audio) * 16000 / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def main(path):
    asr, mt, seg = ASR(settings), MT(settings), Segmenter(settings)
    tts = None
    if settings.tts_enabled:
        from pipeline.tts import TTSEngine
        tts = TTSEngine(settings)

    audio = load_16k(path)
    # warm-up so the first chunk isn't penalised by CUDA init
    asr.transcribe(audio[:16000], "de")
    if tts:
        next(iter(tts.stream("Hallo.", "de", None)), None)

    lang, said, translated, pending = None, [], [], ""
    rows = []
    for i in range(0, len(audio), FRAME):
        for kind, chunk in seg.feed(audio[i:i + FRAME]):
            if kind == "end":
                lang, said, translated, pending = None, [], [], ""
                continue
            t0 = time.perf_counter()
            text, lang = asr.transcribe(chunk, lang, " ".join(said + [pending]))
            t1 = time.perf_counter()
            if not text:
                continue
            pending = f"{pending} {text}".strip()
            out = mt.translate(f"{lang}->{OTHER[lang]}", " ".join(said), " ".join(translated), pending, False)
            t2 = time.perf_counter()
            t3 = t2
            if out != WAIT:
                said.append(pending)
                translated.append(out)
                pending = ""
                if tts and out:
                    next(iter(tts.stream(out, OTHER[lang], None)), None)
                    t3 = time.perf_counter()
            row = dict(asr=(t1 - t0) * 1000, mt=(t2 - t1) * 1000, tts=(t3 - t2) * 1000)
            row["total"] = settings.clause_silence_ms + row["asr"] + row["mt"] + row["tts"]
            rows.append(row)
            print(f"{len(chunk) / 16000:4.1f}s chunk | asr {row['asr']:5.0f} | mt {row['mt']:5.0f} | "
                  f"tts1st {row['tts']:5.0f} | ≈behind speaker {row['total']:5.0f} ms | {text!r} -> {out!r}")
    if rows:
        print("\nmedian ms:", {k: round(statistics.median(r[k] for r in rows)) for k in rows[0]})


if __name__ == "__main__":
    main(sys.argv[1])

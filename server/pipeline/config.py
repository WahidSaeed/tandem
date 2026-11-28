import os
from dataclasses import dataclass


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Settings:
    languages: tuple = ("de", "en")

    # Speech-to-text. "faster-whisper" (CUDA box) or "whispercpp" (laptop: local whisper-server)
    asr_backend: str = _env("ASR_BACKEND", "faster-whisper")
    asr_url: str = _env("ASR_URL", "http://127.0.0.1:8002")
    asr_model: str = _env("ASR_MODEL", "large-v3-turbo")
    asr_device: str = _env("ASR_DEVICE", "cuda")
    asr_compute_type: str = _env("ASR_COMPUTE_TYPE", "float16")

    # Translation: any OpenAI-compatible server (vLLM on the GPU box, or llama.cpp on a laptop).
    # MT_MODEL = the LoRA adapter name (e.g. "de-en") once trained, or the base model name before.
    mt_base_url: str = _env("MT_BASE_URL", "http://localhost:8001/v1")
    mt_model: str = _env("MT_MODEL", "Qwen/Qwen3-1.7B")
    mt_api_key: str = _env("MT_API_KEY", "none")
    mt_max_tokens: int = int(_env("MT_MAX_TOKENS", "96"))
    mt_disable_thinking: bool = _env("MT_DISABLE_THINKING", "1") == "1"

    # TTS. "xtts" (CUDA box, voice cloning) or "piper" (laptop, fast CPU voices)
    tts_enabled: bool = _env("TTS_ENABLED", "1") == "1"
    tts_backend: str = _env("TTS_BACKEND", "xtts")
    piper_de: str = _env("PIPER_DE", os.path.expanduser("~/models/de_DE-thorsten-medium.onnx"))
    piper_en: str = _env("PIPER_EN", os.path.expanduser("~/models/en_US-lessac-medium.onnx"))
    tts_model: str = _env("TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
    tts_device: str = _env("TTS_DEVICE", "cuda")
    tts_stream_chunk: int = int(_env("TTS_STREAM_CHUNK", "20"))
    enroll_seconds: float = float(_env("ENROLL_SECONDS", "8"))
    owner_lang: str = _env("OWNER_LANG", "en")  # language the phone owner speaks

    # Segmentation (the latency knobs)
    vad_threshold: float = float(_env("VAD_THRESHOLD", "0.5"))
    clause_silence_ms: int = int(_env("CLAUSE_SILENCE_MS", "240"))
    utterance_silence_ms: int = int(_env("UTTERANCE_SILENCE_MS", "700"))
    max_chunk_s: float = float(_env("MAX_CHUNK_S", "3.0"))
    min_speech_ms: int = int(_env("MIN_SPEECH_MS", "150"))


settings = Settings()

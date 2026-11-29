"""Shared backend builders and offline HuggingFace helper for app and benchmarks."""
import logging
import os
import socket

log = logging.getLogger("backends")


def configure_offline_hub():
    """Avoid long HuggingFace retry stalls when running offline."""
    if "HF_HUB_OFFLINE" in os.environ:
        return
    try:
        socket.create_connection(("huggingface.co", 443), timeout=0.5).close()
    except OSError:
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import huggingface_hub.constants as hf_c
            hf_c.HF_HUB_OFFLINE = True
        except ImportError:
            pass
        log.info("network unreachable: using cached HuggingFace models (HF_HUB_OFFLINE=1)")


def build_asr(s):
    """Instantiate the configured ASR backend."""
    log.info("ASR backend: %s", s.asr_backend)
    if s.asr_backend == "whispercpp":
        from .asr_cpp import WhisperCppASR
        return WhisperCppASR(s)
    from .asr import ASR
    return ASR(s)


def build_tts(s):
    """Instantiate the configured TTS backend, or None when TTS is disabled."""
    if not s.tts_enabled:
        return None
    log.info("TTS backend: %s", s.tts_backend)
    if s.tts_backend == "piper":
        from .tts_piper import PiperTTS
        return PiperTTS(s)
    if s.tts_backend == "pocket":
        from .tts_pocket import PocketTTS
        return PocketTTS(s)
    if s.tts_backend == "phonon":
        from .tts_phonon import PhononTTS
        return PhononTTS(s)
    from .tts import TTSEngine
    return TTSEngine(s)

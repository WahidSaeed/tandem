import re

# Whisper likes to invent these on short / quiet chunks.
HALLUCINATIONS = (
    "untertitel", "vielen dank fürs zuschauen", "thanks for watching", "subtitles by",
    "amara.org", "copyright", "blank_audio",
)

_NON_SPEECH = re.compile(r"^[\s\[\]()*♪.…,!?\-–—]+$")
_TAG_ONLY = re.compile(r"^\s*[\[(][^\]\)]+[\])]\s*$")

_DE = {"der", "die", "das", "und", "ich", "sie", "ist", "nicht", "ein", "eine", "mit", "zu", "wir",
       "du", "es", "ja", "ob", "dass", "auf", "für", "im", "mein", "haben", "habe", "können"}
_EN = {"the", "and", "i", "you", "is", "not", "a", "to", "we", "it", "with", "yes", "that",
       "my", "for", "at", "of", "can", "do", "i'm", "have", "this", "what"}


def is_hallucination(text: str) -> bool:
    s = text.strip()
    if not s or _NON_SPEECH.match(s) or _TAG_ONLY.match(s):
        return True
    return any(h in s.lower() for h in HALLUCINATIONS)


def guess_lang(text: str) -> str:
    words = re.findall(r"[a-zäöüß']+", text.lower())
    de, en = sum(w in _DE for w in words), sum(w in _EN for w in words)
    if any(c in text.lower() for c in "äöüß"):
        de += 1
    return "de" if de > en else "en" if en > de else "?"

"""Streaming segmenter: 16 kHz mono PCM in -> clause chunks + utterance-end events out.

* A short pause (CLAUSE_SILENCE_MS, ~240 ms) closes a *chunk*: it is sent to ASR+MT
  right away, so translation starts mid-sentence.
* A longer pause (UTTERANCE_SILENCE_MS, ~700 ms) closes the *utterance*: anything the
  translator was still holding back (<WAIT>) is flushed with final=true.
* Long stretches without a pause are force-cut at MAX_CHUNK_S.
"""
from collections import deque

import numpy as np
import torch
from silero_vad import load_silero_vad

SR = 16000
FRAME = 512  # 32 ms, the frame size silero expects at 16 kHz
FRAME_MS = FRAME * 1000 // SR


class Segmenter:
    def __init__(self, s):
        self.s = s
        self.model = load_silero_vad()
        self._rest = np.zeros(0, np.float32)
        self._pre = deque(maxlen=3)  # ~100 ms of pre-roll so word onsets are not clipped
        self._buf: list[np.ndarray] = []
        self._speech_ms = 0
        self._silence_ms = 0
        self._in_speech = False
        self._utterance_open = False

    def reset(self):
        self.model.reset_states()
        self.__init__(self.s)

    def _cut(self):
        audio = np.concatenate(self._buf)
        keep = self._speech_ms >= self.s.min_speech_ms
        self._buf, self._speech_ms = [], 0
        if not keep:
            return None
        self._utterance_open = True
        return ("chunk", audio)

    def feed(self, pcm: np.ndarray) -> list[tuple[str, np.ndarray | None]]:
        data = np.concatenate([self._rest, pcm.astype(np.float32)])
        n = len(data) // FRAME * FRAME
        self._rest = data[n:]
        events = []
        for i in range(0, n, FRAME):
            frame = data[i:i + FRAME]
            prob = self.model(torch.from_numpy(frame), SR).item()
            if prob >= self.s.vad_threshold:
                if not self._in_speech:
                    self._buf.extend(self._pre)
                    self._pre.clear()
                    self._in_speech = True
                self._buf.append(frame)
                self._speech_ms += FRAME_MS
                self._silence_ms = 0
                if self._speech_ms >= self.s.max_chunk_s * 1000:
                    if ev := self._cut():
                        events.append(ev)
            else:
                self._silence_ms += FRAME_MS
                if self._in_speech:
                    self._buf.append(frame)
                    if self._silence_ms >= self.s.clause_silence_ms:
                        self._in_speech = False
                        if ev := self._cut():
                            events.append(ev)
                else:
                    self._pre.append(frame)
                    if self._utterance_open and self._silence_ms >= self.s.utterance_silence_ms:
                        self._utterance_open = False
                        events.append(("end", None))
        return events

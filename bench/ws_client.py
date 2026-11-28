"""Stream WAV files into the running app over the WebSocket, exactly like the browser does
(16 kHz Int16, 32 ms frames, real time), and print every event + received audio.

  python bench/ws_client.py ws://localhost:8000/ws bench/sample_de.wav bench/sample_en.wav
"""
import asyncio
import json
import sys
import time

import numpy as np
import soundfile as sf
import websockets

FRAME = 512


async def main(url, paths):
    async with websockets.connect(url, max_size=None) as ws:
        t0 = time.perf_counter()
        audio_bytes = 0
        first_audio = []

        async def reader():
            nonlocal audio_bytes
            async for msg in ws:
                t = time.perf_counter() - t0
                if isinstance(msg, bytes):
                    if not first_audio or audio_bytes == 0:
                        first_audio.append(t)
                    audio_bytes += len(msg)
                else:
                    ev = json.loads(msg)
                    print(f"[{t:6.2f}s] {ev}")

        task = asyncio.create_task(reader())
        silence = np.zeros(int(16000 * 1.2), np.float32)
        for path in paths:
            audio, sr = sf.read(path, dtype="float32")
            assert sr == 16000, "resample to 16 kHz first"
            audio = np.concatenate([audio, silence])  # let the utterance end
            print(f"[{time.perf_counter() - t0:6.2f}s] >>> streaming {path} ({len(audio) / sr:.1f}s)")
            for i in range(0, len(audio), FRAME):
                pcm = (np.clip(audio[i:i + FRAME], -1, 1) * 32767).astype(np.int16).tobytes()
                await ws.send(pcm)
                await asyncio.sleep(FRAME / 16000)
            print(f"[{time.perf_counter() - t0:6.2f}s] <<< speech ended")
        await asyncio.sleep(6)
        task.cancel()
        print(f"received {audio_bytes / 2 / 24000:.1f}s of translated audio")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2:]))

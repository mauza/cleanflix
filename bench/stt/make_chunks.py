"""Cut a speech WAV into the shared <=30 s chunks every bake-off model decodes.

Silero VAD (faster-whisper's, with CleanFlix's 400 ms min silence) finds speech; neighbouring speech is packed
into one chunk while the chunk stays within 30 s, so chunks break at pauses. Run with the CleanFlix venv.
usage: make_chunks.py speech.wav chunks.json
"""

import json
import sys

from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

MAX_SEC = 30.0
SR = 16000

wav, out = sys.argv[1], sys.argv[2]
audio = decode_audio(wav, sampling_rate=SR)
speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=400))
chunks: list[list[float]] = []
for seg in speech:
    s, e = seg["start"] / SR, seg["end"] / SR
    while e - s > MAX_SEC:  # one long speech run: hard split
        chunks.append([s, s + MAX_SEC])
        s += MAX_SEC
    if chunks and e - chunks[-1][0] <= MAX_SEC:
        chunks[-1][1] = e
    else:
        chunks.append([s, e])
chunks = [[round(s, 3), round(e, 3)] for s, e in chunks]
json.dump(chunks, open(out, "w"))
total = sum(e - s for s, e in chunks)
print(f"{out}: {len(chunks)} chunks, {total / 60:.1f} min of {len(audio) / SR / 60:.1f} min audio")

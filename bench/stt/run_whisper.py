"""faster-whisper runner for the STT bake-off (see README.md); run with the CleanFlix venv.

--production ignores --chunks and decodes the whole file with VAD, exactly as CleanFlix does today.
Otherwise every chunk is decoded with VAD off via clip_timestamps, like the other models.
"""

import argparse
import json
import time

from faster_whisper import WhisperModel

from cleanflix.detect.audio import _preload_venv_cuda_libs

ap = argparse.ArgumentParser()
ap.add_argument("--wav", required=True)
ap.add_argument("--chunks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--model", default="large-v3-turbo")
ap.add_argument("--compute-type", default="int8")
ap.add_argument("--production", action="store_true")
args = ap.parse_args()

_preload_venv_cuda_libs()
t0 = time.time()
model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
load_sec = time.time() - t0
chunks = json.load(open(args.chunks))
if args.production:
    opts: dict = {"vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 400}}
else:
    opts = {"vad_filter": False, "clip_timestamps": [t for s, e in chunks for t in (s, e)]}
t1 = time.time()
segments, _ = model.transcribe(args.wav, word_timestamps=True, language="en", **opts)
words = [
    {"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)}
    for seg in segments
    for w in seg.words or []
    if w.word.strip()
]
json.dump(
    {
        "model": f"faster-whisper/{args.model}/{args.compute_type}"
        + ("/production" if args.production else ""),
        "device": args.device,
        "wall_sec": round(time.time() - t1, 1),
        "load_sec": round(load_sec, 1),
        "peak_vram_mb": None,  # CTranslate2 does not report it; sampled with nvidia-smi by the driver script
        "chunks": 0 if args.production else len(chunks),
        "failed_chunks": 0,
        "words": words,
    },
    open(args.out, "w"),
)
print(f"{args.out}: {len(words)} words")

"""Can Whisper still hear a swear after CleanFlix muted it in real 5.1 film audio?

usage: heard.py EXCERPT.wav START_SEC WORDS.json   (48 kHz 5.1 excerpt, where it starts in the film, and a
bench/stt transcript of the film). Compares ducking the front channels with voice-only muting.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from cleanflix.config import Settings
from cleanflix.detect.audio import TimedWord, _preload_venv_cuda_libs, _same_word, hits_from_words
from cleanflix.media_io import AudioStreamInfo
from cleanflix.models import FilterManifest, FilterProfile, MediaItem, ProfanityCategory
from cleanflix.profanity import ProfanityMatcher
from cleanflix.render.audio import mute_samples
from cleanflix.render.hush import SAMPLE_RATE as SR
from cleanflix.render.hush import SpeechEstimator
from cleanflix.render.plan import compile_render_plan

matcher = ProfanityMatcher()
excerpt, film_start, words_path = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
original, sr = sf.read(excerpt, dtype="float32")
assert sr == SR
length = len(original) / SR
words = [
    TimedWord(w["w"], w["s"] - film_start, w["e"] - film_start)
    for w in json.loads(words_path.read_text())["words"]
    if 2 < w["s"] - film_start < length - 3
]
strong = {ProfanityCategory.F_WORD, ProfanityCategory.S_WORD, ProfanityCategory.SEXUAL_LANGUAGE}
hits = [h for h in hits_from_words(words, matcher) if h.category in strong]
media = MediaItem(media_id="x", kind="movie", title="x", source_path="x", duration_sec=length)
audio = AudioStreamInfo(1, 0, "pcm", original.shape[1], "5.1", SR, "eng", "")
_preload_venv_cuda_libs()
whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8")
estimator = SpeechEstimator(Settings())


def heard(samples: np.ndarray) -> int:
    """Muted swears Whisper still writes down, listening to 6 s of the stereo downmix around each."""
    stereo = samples[:, :2] + 0.707 * samples[:, 2:3] + 0.707 * samples[:, 4:6]
    mono = stereo.mean(axis=1)
    count = 0
    for hit in hits:
        s = max(0, int((hit.start_sec - 3) * SR))
        piece = mono[s : s + 6 * SR].reshape(-1)
        piece = piece[: len(piece) // 3 * 3].reshape(-1, 3).mean(axis=1).astype(np.float32)
        segments, _ = whisper.transcribe(piece, language="en", word_timestamps=True, vad_filter=False)
        found = [
            TimedWord(w.word.strip(), s / SR + w.start, s / SR + w.end) for g in segments for w in g.words
        ]
        count += any(
            _same_word(hit, f) and abs(f.start_sec - hit.start_sec) < 0.5
            for f in hits_from_words(found, matcher)
        )
    return count


print(f"{excerpt.stem}: {len(hits)} strong swears; Whisper hears {heard(original)} before muting")
for before, after in ((150, 250), (80, 120)):
    profile = FilterProfile(mute_pad_before_ms=before, mute_pad_after_ms=after)
    windows = compile_render_plan(FilterManifest(media=media, audio_hits=hits), profile).mute_windows
    for name, est in (("front channels ducked", None), ("voice only", estimator)):
        out = original.copy()
        mute_samples(out, windows, audio, est)
        inside = np.concatenate([np.arange(int(w.start_sec * SR), int(w.end_sec * SR)) for w in windows])
        level = 10 * np.log10(np.mean(out[inside] ** 2) / np.mean(original[inside] ** 2))
        print(f"  {name}, {before}/{after} ms padding: still heard {heard(out)}, loudness {level:+.1f} dB")

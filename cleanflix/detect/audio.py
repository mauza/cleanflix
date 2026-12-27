"""Stage 1A: Word-level profanity detection via Cohere Transcribe (Whisper fallback), subtitle cross-check, and LLM
disambiguation."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from cleanflix.config import Settings, cpu_budget
from cleanflix.gpu_guard import select_inference_device
from cleanflix.media_io import (
    MediaProbe,
    find_local_sidecar_srt,
    pick_primary_audio_stream,
    pick_text_subtitle_stream,
)
from cleanflix.models import AudioHit
from cleanflix.profanity import CONTEXT_SENSITIVE_TERMS, LexiconMatch, ProfanityMatcher

log = logging.getLogger(__name__)

_SRT_TIME_RE = re.compile(
    r"(?P<sh>\d{2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d{2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
# SDH captions: "[gun cocks]", "(music playing)", and "DICK:" speaker labels are not dialogue
_SDH_RE = re.compile(
    r"\[[^\]]*\]|\([^)]*\)|(?<![\w'])(?:(?:MR|MRS|MS|DR|SR|JR|LT|SGT|GEN|REV|ST)\. )?[A-Z][A-Z0-9'-]+(?: [A-Z0-9][A-Z0-9'-]*)*:(?=\s)"
)


@dataclass
class TimedWord:
    word: str
    start_sec: float
    end_sec: float
    probability: float = 0.9


@dataclass
class SrtCue:
    start_sec: float
    end_sec: float
    text: str


def parse_srt_text(content: str) -> list[SrtCue]:
    cues: list[SrtCue] = []
    blocks = re.split(r"\r?\n\r?\n", content.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_line_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_line_idx is None:
            continue
        m = _SRT_TIME_RE.search(lines[time_line_idx])
        if not m:
            continue
        start = (
            int(m.group("sh")) * 3600
            + int(m.group("sm")) * 60
            + int(m.group("ss"))
            + int(m.group("sms")) / 1000.0
        )
        end = (
            int(m.group("eh")) * 3600
            + int(m.group("em")) * 60
            + int(m.group("es"))
            + int(m.group("ems")) / 1000.0
        )
        # Keep line breaks: a speaker label on one line must not join words from the line above
        tag_free = (_HTML_TAG_RE.sub("", ln).strip() for ln in lines[time_line_idx + 1 :])
        clean_text = "\n".join(ln for ln in tag_free if ln)
        if clean_text:
            cues.append(SrtCue(start_sec=start, end_sec=end, text=clean_text))
    return cues


def extract_speech_wav(video_path: Path, probe: MediaProbe, out_wav: Path) -> Path:
    """Extract 16 kHz mono WAV optimized for ASR (preferring 5.1/7.1 center dialogue channel)."""
    audio = pick_primary_audio_stream(probe)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-threads",
        str(cpu_budget()),
        "-i",
        str(video_path),
        "-map",
        f"0:{audio.index}",
    ]
    if audio.channels >= 6:
        # Center channel (FC) carries primary movie dialogue; blend slight FL/FR in case speech is panned
        cmd += ["-af", "pan=mono|c0=0.8*FC+0.1*FL+0.1*FR"]
    else:
        cmd += ["-ac", "1"]
    cmd += ["-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, check=True)
    return out_wav


def read_speech_wav(path: Path) -> np.ndarray:
    """Samples of extract_speech_wav's file. faster-whisper's decode_audio takes over a minute for a film."""
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def extract_subtitle_cues(video_path: Path, probe: MediaProbe, work_dir: Path) -> list[SrtCue]:
    """Read matching sidecar .srt or extract embedded text subtitle track."""
    sidecar = find_local_sidecar_srt(video_path)
    if sidecar:
        try:
            return parse_srt_text(sidecar.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            log.warning("Failed reading sidecar SRT %s: %s", sidecar, exc)

    sub_stream = pick_text_subtitle_stream(probe)
    if not sub_stream:
        return []
    out_srt = work_dir / "extracted_subs.srt"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-map",
                f"0:{sub_stream.index}",
                "-c:s",
                "srt",
                str(out_srt),
            ],
            check=True,
        )
        return parse_srt_text(out_srt.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        log.warning("Failed extracting embedded subtitles: %s", exc)
        return []


def _preload_venv_cuda_libs() -> None:
    """Preload pip-installed CUDA 12 shared libs (cublas/cudnn) so CTranslate2 finds them without LD_LIBRARY_PATH."""
    import ctypes
    import sys

    for base in sys.path:
        nvidia_dir = Path(base) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for lib_pattern in ("cublas/lib/libcublas*.so*", "cudnn/lib/libcudnn*.so*"):
            for lib_path in sorted(nvidia_dir.glob(lib_pattern)):
                if lib_path.is_file():
                    try:
                        ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def transcribe_words_whisper(
    wav_path: Path,
    settings: Settings,
    progress_cb: Callable[[float, str], None] | None = None,
    clip_windows: list[tuple[float, float]] | None = None,
) -> tuple[list[TimedWord], str]:
    """Run faster-whisper with word-level timestamps (CUDA with automatic CPU fallback).

    With clip_windows, re-decode only those spans with VAD off (VAD drops short shouted words over music).
    """
    _preload_venv_cuda_libs()
    from faster_whisper import WhisperModel

    preferred_device = select_inference_device(settings, required_mib=1800)
    devices_to_try = [preferred_device, "cpu"] if preferred_device == "cuda" else ["cpu"]

    last_err: Exception | None = None
    for device in devices_to_try:
        compute_type = settings.whisper_compute_type if device == "cuda" else "int8"
        log.info("Loading faster-whisper %s on %s (%s)", settings.whisper_model, device, compute_type)
        if progress_cb:
            progress_cb(0.05, f"Loading Whisper ({settings.whisper_model} on {device})")
        try:
            model = WhisperModel(
                settings.whisper_model,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_budget(),
            )
            if clip_windows:
                # Each window as its own slice: clip_timestamps over the file builds features for the whole
                # film, which with torch loaded overran the pod's 8 GiB
                sr = 16000
                audio = read_speech_wav(wav_path)
                total_dur = max(1.0, len(audio) / sr)
                runs = [
                    (s, audio[round(s * sr) : round(e * sr)], {"vad_filter": False}) for s, e in clip_windows
                ]
            else:
                total_dur = 0.0
                runs = [
                    (
                        0.0,
                        str(wav_path),
                        {"vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 400}},
                    )
                ]
            words: list[TimedWord] = []
            for offset, source, decode_opts in runs:
                segments, info = model.transcribe(source, word_timestamps=True, language="en", **decode_opts)
                total_dur = total_dur or max(1.0, float(getattr(info, "duration", 1.0) or 1.0))
                for seg in segments:
                    if seg.words:
                        for w in seg.words:
                            txt = (w.word or "").strip()
                            if txt:
                                words.append(
                                    TimedWord(
                                        word=txt,
                                        start_sec=offset + float(w.start),
                                        end_sec=offset + float(w.end),
                                        probability=float(getattr(w, "probability", 0.9) or 0.9),
                                    )
                                )
                    if progress_cb:
                        frac = min(0.95, (offset + float(seg.end)) / total_dur)
                        progress_cb(frac, f"Transcribing audio ({int(frac * 100)}%)")

            version_tag = f"faster-whisper:{settings.whisper_model}:{device}"
            del model
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return words, version_tag
        except Exception as exc:
            last_err = exc
            log.warning("faster-whisper on %s failed (%s); trying fallback", device, exc)

    raise RuntimeError(f"faster-whisper failed on all devices: {last_err}")


# Cohere Transcribe 2.0 (bench/stt/RESULTS-2026-12-14.md): (HF repo, pinned revision, VRAM incl. CUDA context)
COHERE_MODELS = {
    "cohere-nano": (
        "CohereLabs/cohere-transcribe-2.0-nano",
        "6ae4cfe3a74eb329fc34d991e52fc027d0210ff7",
        2000,
    ),
    "cohere": ("CohereLabs/cohere-transcribe-2.0", "9a3e4a35285e4d7a390bd632bc6a90c871fc7531", 5300),
}
COHERE_MAX_SEC = 30.0
# A letter outside ASCII (typographic quotes and dashes aside) means the chunk was not decoded as English
_NON_ENGLISH_RE = re.compile(r"[^\x00-\x7f‘’“”…—–]")


def transcribe_words(
    wav_path: Path,
    settings: Settings,
    progress_cb: Callable[[float, str], None] | None = None,
    clip_windows: list[tuple[float, float]] | None = None,
) -> tuple[list[TimedWord], str]:
    """Transcribe with the configured model; Whisper takes over whenever Cohere cannot run.

    Whisper also re-decodes the chunks Cohere failed on or answered in another language: it
    turns accented English into foreign-looking text ("Jesus luźvot dwa…") that holds hallucinated swears.
    """
    if settings.stt_model in COHERE_MODELS:
        try:
            words, version, redo = transcribe_words_cohere(wav_path, settings, progress_cb, clip_windows)
        except Exception as exc:
            log.warning("Cohere transcription unavailable (%s); using Whisper", exc)
        else:
            if not redo:
                return words, version
            log.info("Whisper re-decodes %d chunk(s) Cohere could not transcribe as English", len(redo))
            extra, _ = transcribe_words_whisper(wav_path, settings, None, redo)
            kept = [w for w in words if not any(s <= w.start_sec < e for s, e in redo)]
            return sorted(kept + extra, key=lambda w: w.start_sec), version
    return transcribe_words_whisper(wav_path, settings, progress_cb, clip_windows)


def _split_windows(
    windows: list[tuple[float, float]], max_sec: float = COHERE_MAX_SEC
) -> list[tuple[float, float]]:
    out = []
    for s, e in windows:
        while e - s > max_sec:
            out.append((s, s + max_sec))
            s += max_sec
        out.append((s, e))
    return out


# Most swears every model missed sat outside the VAD's speech at its default 0.5; 0.15 heard 82% of subtitle
# swears instead of 77%, with a third fewer extras (bench/stt/RESULTS-2026-12-27.md)
VAD_THRESHOLD = 0.15


def _speech_chunks(audio, sr: int) -> list[tuple[float, float]]:
    """VAD speech packed into chunks of at most 30 s that break at pauses."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    chunks: list[tuple[float, float]] = []
    for seg in get_speech_timestamps(audio, VadOptions(threshold=VAD_THRESHOLD, min_silence_duration_ms=400)):
        for s, e in _split_windows([(seg["start"] / sr, seg["end"] / sr)]):
            if chunks and e - chunks[-1][0] <= COHERE_MAX_SEC:
                chunks[-1] = (chunks[-1][0], e)
            else:
                chunks.append((s, e))
    return chunks


def transcribe_words_cohere(
    wav_path: Path,
    settings: Settings,
    progress_cb: Callable[[float, str], None] | None = None,
    clip_windows: list[tuple[float, float]] | None = None,
) -> tuple[list[TimedWord], str, list[tuple[float, float]]]:
    """Cohere Transcribe 2.0 on VAD chunks (or the given windows), with its native word timestamps. CUDA only.

    Also returns the windows to re-decode: chunks that failed or came back with non-English letters.
    """
    repo, revision, vram_mib = COHERE_MODELS[settings.stt_model]
    if select_inference_device(settings, required_mib=vram_mib) != "cuda":
        raise RuntimeError(f"needs {vram_mib} MiB free VRAM")
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    sr = 16000
    audio = read_speech_wav(wav_path)
    windows = _split_windows(clip_windows) if clip_windows else _speech_chunks(audio, sr)
    if progress_cb:
        progress_cb(0.05, f"Loading {settings.stt_model}")
    processor = AutoProcessor.from_pretrained(repo, revision=revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, revision=revision, dtype="auto").to("cuda")
    words: list[TimedWord] = []
    failed = 0
    redo: list[tuple[float, float]] = []
    try:
        with torch.inference_mode():
            for i, (start, end) in enumerate(windows):
                try:
                    inputs = processor.apply_transcription_request(
                        audio[round(start * sr) : round(end * sr)], language="en", transcript_mode="verbatim"
                    ).to(model.device, dtype=model.dtype)
                    out = model.generate(**inputs, return_alignment_logits=True)
                    text = processor.decode(
                        out.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    aligned = processor.align_word_timestamps(
                        text,
                        out.alignment_logits,
                        inputs["attention_mask"],
                        language="en",
                        audio_chunk_index=inputs["audio_chunk_index"],
                    )[0]
                    if any(_NON_ENGLISH_RE.search(t) for t in text):
                        redo.append((start, end))
                        continue
                    for w in aligned["chunks"]:
                        if w["text"].strip():
                            ws, we = w["timestamp"]
                            words.append(TimedWord(w["text"].strip(), start + ws, start + we))
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:
                    failed += 1
                    redo.append((start, end))
                    log.warning("Cohere chunk %.1f-%.1f s failed: %s", start, end, exc)
                if progress_cb:
                    frac = min(0.95, (i + 1) / len(windows))
                    progress_cb(frac, f"Transcribing audio ({int(frac * 100)}%)")
    finally:
        del model
        torch.cuda.empty_cache()
    if windows and failed == len(windows):
        raise RuntimeError("every chunk failed")
    return words, f"{repo}@{revision[:8]}", redo


def hits_from_srt_cues(cues: list[SrtCue], matcher: ProfanityMatcher) -> list[AudioHit]:
    """Estimate word timestamps proportionally inside SRT cues (fallback or cross-check)."""
    hits: list[AudioHit] = []
    for cue in cues:
        tokens = _SDH_RE.sub(" ", cue.text).split()
        if not tokens:
            continue
        matches = matcher.match_tokens(tokens)
        if not matches:
            continue
        cue_dur = max(0.2, cue.end_sec - cue.start_sec)
        for m in matches:
            # Interpolate approximate word position within the subtitle line
            frac_s = m.start_idx / len(tokens)
            frac_e = m.end_idx / len(tokens)
            est_start = cue.start_sec + frac_s * cue_dur
            est_end = max(est_start + 0.35, cue.start_sec + frac_e * cue_dur)
            phrase = " ".join(tokens[m.start_idx : m.end_idx])
            hits.append(
                AudioHit(
                    id=f"a-{uuid.uuid4().hex[:8]}",
                    start_sec=round(est_start, 3),
                    end_sec=round(min(cue.end_sec, est_end), 3),
                    word=phrase,
                    matched_term=m.matched_term,
                    category=m.category,
                    confidence=0.65,
                    context_text=cue.text,
                    source="srt",
                )
            )
    return hits


# Longest pause a phrase may contain: a drawn-out "Oh... my... God" spans ~2.5 s, unrelated words far more
PHRASE_GAP_SEC = 3.0


def _speech_runs(words: list[TimedWord], max_gap_sec: float = PHRASE_GAP_SEC) -> list[tuple[int, int]]:
    """Index ranges of words with no long silence between them; phrases never span a gap or clip boundary."""
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i].start_sec - words[i - 1].end_sec > max_gap_sec:
            runs.append((start, i))
            start = i
    return runs


def hits_from_words(words: list[TimedWord], matcher: ProfanityMatcher) -> list[AudioHit]:
    hits: list[AudioHit] = []
    matches = [
        LexiconMatch(m.start_idx + rs, m.end_idx + rs, m.matched_term, m.category, m.needs_context_check)
        for rs, re_ in _speech_runs(words)
        for m in matcher.match_tokens([w.word for w in words[rs:re_]])
    ]
    for m in matches:
        span = words[m.start_idx : m.end_idx]
        ctx_s = max(0, m.start_idx - 10)
        ctx_e = min(len(words), m.end_idx + 10)
        avg_conf = sum(w.probability for w in span) / max(1, len(span))
        hits.append(
            AudioHit(
                id=f"a-{uuid.uuid4().hex[:8]}",
                start_sec=round(span[0].start_sec, 3),
                end_sec=round(max(span[-1].end_sec, span[0].start_sec + 0.15), 3),
                word=" ".join(w.word for w in span),
                matched_term=m.matched_term,
                category=m.category,
                confidence=round(min(1.0, max(0.3, avg_conf)), 3),
                context_text=" ".join(w.word for w in words[ctx_s:ctx_e]),
                source="whisper",
            )
        )
    return hits


# A word's place inside its subtitle line is a guess: +/-1 s covers the real word 94% of the time, the bare
# guess with normal mute padding 36% (bench/stt/RESULTS-2026-12-27.md)
SRT_GUESS_SLACK_SEC = 1.0


def match_srt_to_whisper(
    srt_hits: list[AudioHit],
    whisper_hits: list[AudioHit],
    max_gap_sec: float = 2.5,
    adopt_timing: bool = False,
) -> list[AudioHit]:
    """Pair subtitle hits with Whisper hits of the same word, closest pairs first; return the unpaired subtitle hits.

    One-to-one, so "Fuck! Fuck! Fuck!" that Whisper heard once still yields three mutes. With adopt_timing the
    subtitle hit takes the Whisper word's timestamps (used for the re-decode pass).
    """
    pairs = sorted(
        (abs(wh.start_sec - sh.start_sec), si, wi)
        for si, sh in enumerate(srt_hits)
        for wi, wh in enumerate(whisper_hits)
        if _same_word(sh, wh) and abs(wh.start_sec - sh.start_sec) <= max_gap_sec
    )
    used_s: set[int] = set()
    used_w: set[int] = set()
    for _, si, wi in pairs:
        if si in used_s or wi in used_w:
            continue
        used_s.add(si)
        used_w.add(wi)
        sh, wh = srt_hits[si], whisper_hits[wi]
        if adopt_timing:
            sh.start_sec, sh.end_sec, sh.source = wh.start_sec, wh.end_sec, "both"
            sh.confidence = max(sh.confidence, wh.confidence)
        else:
            wh.source = "both"
            wh.confidence = min(1.0, wh.confidence + 0.1)
    return [sh for si, sh in enumerate(srt_hits) if si not in used_s]


# Endings that make spelling/inflection variants of one word ("fuckin"/"fucking", "goddamn"/"goddammit"),
# unlike compound endings ("shit"/"shitbox", "fuck"/"fuckboy")
_INFLECTIONS = {"", "s", "es", "ies", "y", "ed", "er", "ers", "in", "ing", "g", "n", "it", "nit", "mit"}


def _same_word(a: AudioHit, b: AudioHit) -> bool:
    """Same swear up to spelling/inflection ("fuckin"/"fucking", "god damn"/"goddamn", "bitch"/"bitches").

    A shorter word never stands in for a longer phrase or compound ("Jesus" for "Jesus Christ", "shit" for
    "bullshit"), so the unheard one still gets re-decoded.
    """
    if a.category != b.category:
        return False
    x, y = a.matched_term, b.matched_term
    # British subtitles and transcripts spell "ass" as "arse"
    nx, ny = (re.sub(r"[\s']+", "", t).replace("arse", "ass") for t in (x, y))
    stem = os.path.commonprefix([nx, ny])
    return nx == ny or (len(stem) >= 3 and {nx[len(stem) :], ny[len(stem) :]} <= _INFLECTIONS)


def _merge_windows(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for s, e in sorted(windows):
        # Clips closer than the phrase gap merge, so no phrase is assembled across two separate clips
        if merged and s <= merged[-1][1] + PHRASE_GAP_SEC:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def disambiguate_hits_with_llm(hits: list[AudioHit], settings: Settings, batch_size: int = 20) -> None:
    """Use the local LLM to flag benign uses of context-sensitive terms in-place."""
    if not settings.vlm_enabled or not hits:
        return
    candidates = [h for h in hits if h.matched_term in CONTEXT_SENSITIVE_TERMS]
    for i in range(0, len(candidates), batch_size):
        _disambiguate_batch(candidates[i : i + batch_size], settings)


def _disambiguate_batch(candidates: list[AudioHit], settings: Settings) -> None:
    payload_items = [
        {"id": h.id, "word": h.word, "category": h.category.value, "context": h.context_text}
        for h in candidates
    ]
    prompt = (
        "You are classifying dialogue lines from a movie/TV show for a VidAngel-style profanity filter.\n"
        "For each item, decide if the flagged word is genuinely profanity/blasphemy/crude sexual language "
        "(filter=true) or a literal, non-profane usage (filter=false): a proper name ('Dick Tracy'), an animal "
        "('rooster/cock', 'donkey/ass'), or genuine prayer / literal talk about God or Jesus.\n"
        "Profane idioms ARE profanity (filter=true): 'what the hell', 'go to hell', 'kick ass', 'damn good', "
        "'pain in the ass'. Exclamations like 'Jesus!', 'Oh God', 'Oh my God' or 'Jesus Christ' said in "
        "surprise, pain or frustration ARE blasphemy (filter=true). When unsure, filter=true.\n"
        'Return ONLY valid JSON: {"decisions": [{"id": "...", "filter": true/false, "reason": "short"}]}.\n\n'
        f"Items:\n{json.dumps(payload_items)}"
    )
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                f"{settings.vlm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.vlm_api_key}"},
                json={
                    "model": settings.vlm_model,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                return
            parsed = json.loads(m.group(0))
            by_id = {h.id: h for h in candidates}
            for dec in parsed.get("decisions", []):
                hit = by_id.get(dec.get("id"))
                if not hit:
                    continue
                hit.llm_verified = True
                if dec.get("filter") is False:
                    hit.llm_keep_reason = str(dec.get("reason") or "Benign context")
    except Exception as exc:
        log.warning("LLM profanity disambiguation skipped: %s", exc)


def export_preview_clips(
    wav_path: Path,
    hits: list[AudioHit],
    clips_dir: Path,
    media_id_safe: str,
) -> None:
    """Export tiny 3-second MP3 clips around detected profanity hits for fast UI review."""
    out_dir = clips_dir / media_id_safe
    out_dir.mkdir(parents=True, exist_ok=True)
    for hit in hits:
        start = max(0.0, hit.start_sec - 1.2)
        dur = min(5.0, (hit.end_sec - hit.start_sec) + 2.4)
        clip_file = out_dir / f"{hit.id}.mp3"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    str(wav_path),
                    "-b:a",
                    "64k",
                    str(clip_file),
                ],
                check=True,
            )
            hit.clip_path = f"{media_id_safe}/{hit.id}.mp3"
        except Exception:
            continue


def detect_audio_profanity(
    video_path: Path,
    probe: MediaProbe,
    work_dir: Path,
    settings: Settings,
    media_id_safe: str,
    custom_block_words: list[str] | None = None,
    custom_allow_words: list[str] | None = None,
    use_whisper: bool = True,
    generate_clips: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[AudioHit], str, list[str]]:
    """Run Stage 1A audio profanity detection and return (hits, detector_version, warnings).

    Raises when the audio could not be transcribed: a film nobody listened to must not pass as clean.
    """
    matcher = ProfanityMatcher(
        custom_block_words=custom_block_words,
        custom_allow_words=custom_allow_words,
    )
    srt_cues = extract_subtitle_cues(video_path, probe, work_dir)
    srt_hits = hits_from_srt_cues(srt_cues, matcher)

    wav_path = work_dir / "speech_16k.wav"
    extract_speech_wav(video_path, probe, wav_path)

    whisper_hits: list[AudioHit] = []
    version_tag = "srt-only"
    whisper_ran = False

    if use_whisper:
        words, version_tag = transcribe_words(wav_path, settings, progress_cb=progress_cb)
        whisper_hits = hits_from_words(words, matcher)
        whisper_ran = True

    # Merge Whisper + SRT hits (prefer Whisper exact word boundaries; mark corroboration as "both")
    merged: list[AudioHit] = list(whisper_hits)
    srt_only = match_srt_to_whisper(srt_hits, whisper_hits)
    if srt_only and whisper_ran:
        # Whisper's full pass missed these: re-decode just those spans without VAD to get real word times
        windows = _merge_windows([(max(0.0, h.start_sec - 2.0), h.end_sec + 2.0) for h in srt_only])
        words, _ = transcribe_words(wav_path, settings, clip_windows=windows)
        # Words the full pass already muted are not candidates for the missed ones
        redecoded = [
            rh
            for rh in hits_from_words(words, matcher)
            if not any(
                _same_word(wh, rh) and wh.start_sec < rh.end_sec and rh.start_sec < wh.end_sec
                for wh in whisper_hits
            )
        ]
        still_missed = match_srt_to_whisper(srt_only, redecoded, adopt_timing=True)
        merged += [h for h in srt_only if h not in still_missed]
        srt_only = still_missed
    for sh in srt_only:
        if whisper_ran:
            # Keep high-severity SRT hit missed by Whisper (e.g. whispered/overlapping speech)
            sh.confidence = 0.62
        sh.start_sec = round(max(0.0, sh.start_sec - SRT_GUESS_SLACK_SEC), 3)
        sh.end_sec = round(sh.end_sec + SRT_GUESS_SLACK_SEC, 3)
        merged.append(sh)

    merged.sort(key=lambda h: h.start_sec)
    disambiguate_hits_with_llm(merged, settings)

    if generate_clips and merged:
        export_preview_clips(wav_path, merged, settings.clips_dir, media_id_safe)

    warnings = [] if srt_cues else ["No subtitles to check against, so a few words may be missed."]
    return merged, version_tag, warnings

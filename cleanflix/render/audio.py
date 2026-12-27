"""Profanity muting: remove only the voice where possible, with cosine fades, and duck channels otherwise."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from cleanflix.config import Settings, cpu_budget
from cleanflix.media_io import AudioStreamInfo, MediaProbe, pick_primary_audio_stream
from cleanflix.models import AudioAction, MuteWindow
from cleanflix.render.hush import SAMPLE_RATE, SpeechEstimator

log = logging.getLogger(__name__)

FLOOR_GAIN = 0.002


def _blend_mask(n_samples: int, fade_samples: int) -> np.ndarray:
    """[0 -> 1 -> 0] raised-cosine mask: how much of the muted version to use."""
    mask = np.ones(n_samples, dtype=np.float32)
    f = min(fade_samples, n_samples // 2)
    if f > 0:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
        mask[:f] = fade_in
        mask[-f:] = fade_in[::-1]
    return mask


def _front_channels(audio: AudioStreamInfo) -> tuple[list[int], int | None]:
    """(channels that carry dialogue, centre channel or None), in FFmpeg's channel order.

    Dialogue sits in the centre and bleeds into the front pair; surrounds and LFE keep the ambience.
    """
    channels = audio.channels or 2
    layout = audio.channel_layout.split("(")[0]
    if channels <= 2:
        return list(range(channels)), None
    # FL FR lead every layout; third comes FC, except in these
    if layout in {"2.1", "quad"} or (channels == 4 and layout not in {"3.1", "4.0"}):
        return [0, 1], None
    return [0, 1, 2], 2


def encode_args(audio: AudioStreamInfo) -> list[str]:
    """Surround becomes E-AC-3 (at most 5.1, which every Plex client direct-plays); stereo and mono AAC."""
    if audio.channels > 2:
        return ["-c:a", "eac3", "-b:a", "640k"]
    return ["-c:a", "aac", "-b:a", "256k"]


def mute_samples(
    samples: np.ndarray,
    windows: list[MuteWindow],
    audio: AudioStreamInfo,
    estimator: SpeechEstimator | None,
    fade_ms: int = 30,
    on_window: Callable[[int], None] | None = None,
) -> None:
    """Mute the windows in place in [frames, channels] audio at SAMPLE_RATE.

    MUTE_VOCAL subtracts the estimated speech from each front channel; without an estimator it ducks them.
    """
    front, center = _front_channels(audio)
    fade = max(1, int(SAMPLE_RATE * fade_ms / 1000.0))
    # Estimate from the untouched mix: a neighbouring window's mute must not become context for this one
    edits: list[tuple[int, int, list[int], np.ndarray]] = []
    for n, w in enumerate(windows, start=1):
        s = max(0, int(w.start_sec * SAMPLE_RATE))
        e = min(len(samples), int(w.end_sec * SAMPLE_RATE))
        if e <= s:
            continue
        chans = list(range(samples.shape[1]))
        if w.action == AudioAction.MUTE_VOCAL:
            chans = front
        elif w.action == AudioAction.MUTE_CENTER and center is not None:
            chans = [center]
        muted = samples[s:e, chans] * FLOOR_GAIN
        if w.action == AudioAction.MUTE_VOCAL and estimator is not None:
            speech = np.stack([estimator.speech(samples[:, c], s, e) for c in chans], axis=1)
            muted = samples[s:e, chans] - speech
        mask = _blend_mask(e - s, fade)[:, None]
        edits.append((s, e, chans, samples[s:e, chans] * (1.0 - mask) + muted * mask))
        if on_window:
            on_window(n)
    for s, e, chans, edited in edits:
        samples[s:e, chans] = edited


def _export_after_clips(samples: np.ndarray, windows: list[MuteWindow], out_dir: Path) -> None:
    """Short MP3s of each muted moment for the review page, next to the original ones made at detection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = samples.shape[1]
    for w in windows:
        s = max(0, int((w.start_sec - 1.2) * SAMPLE_RATE))
        e = min(len(samples), int((w.end_sec + 1.2) * SAMPLE_RATE))
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", str(channels)]
        cmd += ["-i", "-", "-ac", "2", "-b:a", "96k"]
        target = out_dir / f"{w.source_ids[0]}.after.mp3"
        subprocess.run([*cmd, str(target)], input=samples[s:e].tobytes(), check=True)
        for other in w.source_ids[1:]:
            (out_dir / f"{other}.after.mp3").write_bytes(target.read_bytes())


def render_clean_audio(
    video_path: Path,
    probe: MediaProbe,
    mute_windows: list[MuteWindow],
    out_audio_path: Path,
    work_dir: Path,
    settings: Settings,
    fade_ms: int = 30,
    clips_dir: Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, AudioStreamInfo, list[str]]:
    """Produce the cleaned audio track. Returns (path, source stream, warnings)."""
    audio = pick_primary_audio_stream(probe)
    source = ["ffmpeg", "-y", "-v", "error", "-threads", str(cpu_budget()), "-i", str(video_path)]
    source += ["-map", f"0:{audio.index}"]
    if clips_dir is not None:  # Words kept this time must not play their old muted version
        for old in clips_dir.glob("*.after.mp3"):
            old.unlink()

    if not mute_windows:
        # No mutes: extract untouched stream copy for fast remuxing
        subprocess.run([*source, "-c:a", "copy", str(out_audio_path)], check=True)
        return out_audio_path, audio, []

    channels = audio.channels or 2
    if progress_cb:
        progress_cb(0.1, "Reading the soundtrack")
    raw_pcm = work_dir / "audio_orig.f32"
    subprocess.run(
        [*source, "-ar", str(SAMPLE_RATE), "-ac", str(channels), "-f", "f32le", str(raw_pcm)], check=True
    )
    data = np.memmap(raw_pcm, dtype=np.float32, mode="r+")
    samples = data[: len(data) // channels * channels].reshape(-1, channels)

    warnings: list[str] = []
    estimator = None
    if settings.enable_vocal_separation and any(w.action == AudioAction.MUTE_VOCAL for w in mute_windows):
        try:
            estimator = SpeechEstimator(settings)
        except Exception as exc:
            log.warning("Voice separation unavailable, muting the front channels instead: %s", exc)
            warnings.append(
                "Voice-only muting was not available, so music also drops out at each muted word."
            )

    def on_window(n: int) -> None:
        if progress_cb:
            progress_cb(0.2 + 0.5 * n / len(mute_windows), f"Muting word {n} of {len(mute_windows)}")

    mute_samples(samples, mute_windows, audio, estimator, fade_ms, on_window)
    del estimator  # Frees its GPU memory
    if clips_dir is not None:
        _export_after_clips(samples, mute_windows, clips_dir)
    data.flush()
    del samples, data

    if progress_cb:
        progress_cb(0.8, "Saving the soundtrack")
    # Keep the layout so surround stays properly tagged
    layout = ["-channel_layout", audio.channel_layout] if audio.channel_layout else []
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        str(channels),
        *layout,
    ]
    subprocess.run([*cmd, "-i", str(raw_pcm), *encode_args(audio), str(out_audio_path)], check=True)
    raw_pcm.unlink(missing_ok=True)
    return out_audio_path, audio, warnings

"""Seamless profanity muting: windowed BS-RoFormer vocal isolation, 5.1 center-channel ducking, and cosine fades."""

from __future__ import annotations

import logging
import subprocess
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from cleanflix.config import Settings, cpu_budget
from cleanflix.media_io import AudioStreamInfo, MediaProbe, pick_primary_audio_stream
from cleanflix.models import AudioAction, MuteWindow

log = logging.getLogger(__name__)


def _cosine_gain_curve(n_samples: int, fade_samples: int, floor_gain: float = 0.002) -> np.ndarray:
    """Build a smooth raised-cosine attenuation envelope [1 -> floor -> 1] with zero clicks."""
    curve = np.full(n_samples, floor_gain, dtype=np.float32)
    f = min(fade_samples, n_samples // 2)
    if f > 0:
        t = np.linspace(0.0, np.pi, f, dtype=np.float32)
        fade_down = floor_gain + (1.0 - floor_gain) * 0.5 * (1.0 + np.cos(t))
        fade_up = floor_gain + (1.0 - floor_gain) * 0.5 * (1.0 - np.cos(t))
        curve[:f] = fade_down
        curve[-f:] = fade_up
    return curve


def _blend_mask(n_samples: int, fade_samples: int) -> np.ndarray:
    """Build a [0 -> 1 -> 0] raised-cosine blend mask for swapping in the instrumental stem."""
    mask = np.ones(n_samples, dtype=np.float32)
    f = min(fade_samples, n_samples // 2)
    if f > 0:
        t = np.linspace(0.0, np.pi, f, dtype=np.float32)
        mask[:f] = 0.5 * (1.0 - np.cos(t))
        mask[-f:] = 0.5 * (1.0 + np.cos(t))
    return mask


def _cluster_vocal_windows(
    windows: list[MuteWindow], context_sec: float = 1.5
) -> list[tuple[float, float, list[MuteWindow]]]:
    """Group nearby MUTE_VOCAL windows so RoFormer runs once per cluster instead of per word."""
    ordered = sorted(windows, key=lambda w: w.start_sec)
    clusters: list[tuple[float, float, list[MuteWindow]]] = []
    for w in ordered:
        cs = max(0.0, w.start_sec - context_sec)
        ce = w.end_sec + context_sec
        if clusters and cs <= clusters[-1][1] + 0.5:
            ps, pe, items = clusters[-1]
            items.append(w)
            clusters[-1] = (ps, max(pe, ce), items)
        else:
            clusters.append((cs, ce, [w]))
    return clusters


def _separate_instrumental_slice(
    samples_slice: np.ndarray,
    sample_rate: int,
    work_dir: Path,
    idx: int,
    separator: object,
) -> np.ndarray | None:
    """Run audio-separator on a short stereo/mono slice and return the instrumental waveform."""
    slice_wav = work_dir / f"sep_in_{idx}.wav"
    out_dir = work_dir / f"sep_out_{idx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Convert mono -> stereo for RoFormer, normalize to int16 WAV
    if samples_slice.ndim == 1:
        stereo = np.stack([samples_slice, samples_slice], axis=1)
    elif samples_slice.shape[1] == 1:
        stereo = np.repeat(samples_slice, 2, axis=1)
    else:
        stereo = samples_slice[:, :2]

    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(slice_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    try:
        separator.output_dir = str(out_dir)  # type: ignore[attr-defined]
        out_files = separator.separate(str(slice_wav))  # type: ignore[attr-defined]
        inst_file = next(
            (Path(out_dir) / Path(f).name for f in out_files if "instrumental" in str(f).lower()), None
        )
        if not inst_file or not inst_file.exists():
            return None
        # Decode back to raw float32 matching exact sample rate
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(inst_file),
                "-ar",
                str(sample_rate),
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            check=True,
        )
        inst = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2)
        target_len = len(samples_slice)
        if len(inst) < target_len:
            pad = np.zeros((target_len - len(inst), 2), dtype=np.float32)
            inst = np.vstack([inst, pad])
        else:
            inst = inst[:target_len]
        return inst
    except Exception as exc:
        log.warning("Vocal separation failed on slice %d: %s", idx, exc)
        return None


def _encode_target_codec(audio: AudioStreamInfo) -> list[str]:
    """Choose a lossless/high-quality target codec that Plex direct-plays cleanly."""
    if audio.channels >= 6:
        # TrueHD/DTS cannot be reliably encoded by stock FFmpeg; EAC3 5.1 640k direct-plays on all Plex clients
        return ["-c:a", "eac3", "-b:a", "640k"]
    return ["-c:a", "aac", "-b:a", "256k"]


def render_clean_audio(
    video_path: Path,
    probe: MediaProbe,
    mute_windows: list[MuteWindow],
    out_audio_path: Path,
    work_dir: Path,
    settings: Settings,
    fade_ms: int = 30,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, AudioStreamInfo]:
    """Produce a cleaned audio track with vocal-only / center-channel / cosine-faded muting."""
    audio = pick_primary_audio_stream(probe)
    sr = audio.sample_rate or 48000
    channels = audio.channels or 2

    if not mute_windows:
        # No mutes: extract untouched stream copy for fast remuxing
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-map",
                f"0:{audio.index}",
                "-c:a",
                "copy",
                str(out_audio_path),
            ],
            check=True,
        )
        return out_audio_path, audio

    if progress_cb:
        progress_cb(0.1, f"Decoding primary audio ({channels}ch @ {sr} Hz) for surgical muting")

    # Decode primary audio track to raw float32 PCM on local scratch disk
    raw_pcm = work_dir / "audio_orig.f32"
    threads = str(cpu_budget())
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-threads",
            threads,
            "-i",
            str(video_path),
            "-map",
            f"0:{audio.index}",
            "-ar",
            str(sr),
            "-ac",
            str(channels),
            "-f",
            "f32le",
            str(raw_pcm),
        ],
        check=True,
    )

    data = np.memmap(raw_pcm, dtype=np.float32, mode="r+")
    total_frames = len(data) // channels
    samples = data[: total_frames * channels].reshape(total_frames, channels)
    fade_samples = max(1, int(sr * (fade_ms / 1000.0)))

    # Try loading audio-separator ONLY if needed and enabled
    vocal_windows = [w for w in mute_windows if w.action == AudioAction.MUTE_VOCAL]
    separator = None
    if vocal_windows and settings.enable_vocal_separation:
        try:
            from audio_separator.separator import Separator

            if progress_cb:
                progress_cb(0.25, f"Loading vocal separator ({settings.vocal_separator_model})")
            sep_dir = work_dir / "sep_work"
            sep_dir.mkdir(parents=True, exist_ok=True)
            separator = Separator(
                output_dir=str(sep_dir),
                output_format="WAV",
                output_single_stem="Instrumental",
            )
            separator.load_model(model_filename=settings.vocal_separator_model)
        except ImportError:
            log.info("audio-separator not installed; using center-channel / cosine ducking fallback")
        except Exception as exc:
            log.warning("Could not initialize vocal separator (%s); using center/cosine fallback", exc)

    # 1. Windowed vocal separation on MUTE_VOCAL clusters
    handled_ids: set[str] = set()
    if separator is not None and vocal_windows:
        sep_work = work_dir / "sep_slices"
        sep_work.mkdir(parents=True, exist_ok=True)
        clusters = _cluster_vocal_windows(vocal_windows, context_sec=1.5)
        for idx, (cs, ce, items) in enumerate(clusters):
            s0 = max(0, int(cs * sr))
            e0 = min(total_frames, int(ce * sr))
            if e0 <= s0:
                continue
            if channels >= 6:
                # SMPTE 5.1/7.1 layout: ch 2 is Front Center (dialogue)
                target_slice = samples[s0:e0, 2].copy()
                inst = _separate_instrumental_slice(target_slice, sr, sep_work, idx, separator)
                if inst is not None:
                    inst_mono = inst.mean(axis=1)
                    for w in items:
                        ws = max(s0, int(w.start_sec * sr)) - s0
                        we = min(e0, int(w.end_sec * sr)) - s0
                        if we <= ws:
                            continue
                        mask = _blend_mask(we - ws, fade_samples)
                        orig_seg = samples[s0 + ws : s0 + we, 2]
                        samples[s0 + ws : s0 + we, 2] = orig_seg * (1.0 - mask) + inst_mono[ws:we] * mask
                        # Dialogue also bleeds into FL/FR; only the center was separated, so duck those
                        samples[s0 + ws : s0 + we, :2] *= _cosine_gain_curve(we - ws, fade_samples)[:, None]
                        handled_ids.add(w.source_id)
            else:
                target_slice = samples[s0:e0, :2].copy() if channels >= 2 else samples[s0:e0, 0].copy()
                inst = _separate_instrumental_slice(target_slice, sr, sep_work, idx, separator)
                if inst is not None:
                    for w in items:
                        ws = max(s0, int(w.start_sec * sr)) - s0
                        we = min(e0, int(w.end_sec * sr)) - s0
                        if we <= ws:
                            continue
                        mask = _blend_mask(we - ws, fade_samples)
                        if channels >= 2:
                            m2 = mask[:, None]
                            orig_seg = samples[s0 + ws : s0 + we, :2]
                            samples[s0 + ws : s0 + we, :2] = orig_seg * (1.0 - m2) + inst[ws:we, :2] * m2
                        else:
                            orig_seg = samples[s0 + ws : s0 + we, 0]
                            samples[s0 + ws : s0 + we, 0] = orig_seg * (1.0 - mask) + inst[ws:we, 0] * mask
                        handled_ids.add(w.source_id)

            if progress_cb:
                progress_cb(
                    0.30 + 0.45 * ((idx + 1) / max(1, len(clusters))),
                    f"Vocal-muting cluster {idx + 1}/{len(clusters)}",
                )

        del separator
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # 2. Apply center-channel or smooth cosine ducking to remaining windows
    for w in mute_windows:
        if w.source_id in handled_ids:
            continue
        ws = max(0, int(w.start_sec * sr))
        we = min(total_frames, int(w.end_sec * sr))
        if we <= ws:
            continue
        curve = _cosine_gain_curve(we - ws, fade_samples, floor_gain=0.002)
        if channels >= 6 and w.action == AudioAction.MUTE_VOCAL:
            # Dialogue bleeds into FL/FR on real mixes (and stereo downmixes fold it back in), so duck
            # the whole front stage; surrounds + LFE keep the music/ambience bed
            samples[ws:we, :3] *= curve[:, None]
        elif channels >= 6 and w.action == AudioAction.MUTE_CENTER:
            samples[ws:we, 2] *= curve
        else:
            samples[ws:we, :] *= curve[:, None]

    samples.flush()
    del samples
    del data

    if progress_cb:
        progress_cb(0.82, "Encoding cleaned audio track")

    enc_args = _encode_target_codec(audio)
    # Match channel layout so 5.1/7.1 stays properly tagged
    layout_args = ["-channel_layout", audio.channel_layout] if audio.channel_layout else []
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-threads",
            threads,
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            str(channels),
            *layout_args,
            "-i",
            str(raw_pcm),
            *enc_args,
            str(out_audio_path),
        ],
        check=True,
    )
    raw_pcm.unlink(missing_ok=True)
    return out_audio_path, audio

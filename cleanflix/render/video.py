"""Seamless video cutting (smartcut GOP-edge re-encode + FFmpeg hybrid fallback) & muxing."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from cleanflix.config import cpu_budget
from cleanflix.media_io import AudioStreamInfo, MediaProbe
from cleanflix.models import RenderPlan

log = logging.getLogger(__name__)

# smartcut re-encodes cut-point GOPs with the source's own x265 settings, which for a UHD release
# can mean an 80-frame lookahead and numa-pools=32, sizing its thread pool to the host, not the
# container. A synthetic 4K 10-bit cut peaked at 8.8 GiB that way (and OOMKilled an 8 GiB pod);
# with these caps it peaks under ~4 GiB. None of them change the bitstream syntax smartcut splices.
SMARTCUT_X265_CAPS = "frame-threads=2:rc-lookahead=20"
_X265_OVERRIDDEN_KEYS = frozenset(
    {"pools", "numa-pools", "frame-threads", "rc-lookahead", "lookahead-threads"}
)

_cpu_budget = cpu_budget


def _apply_x265_caps(existing: str | None, *, pools: int) -> str:
    """Strip conflicting thread/lookahead keys (including aliases) and append our caps.

    FFmpeg's libx265 wrapper parses x265-params into an AVDictionary, where overwriting a
    duplicate key (like frame-threads) swaps the last entry into the old slot and reorders
    the dict. Simply appending pools=N after a source's numa-pools=32 therefore lets
    numa-pools=32 win once frame-threads is overwritten. Stripping all conflicting keys
    first avoids any alias or reordering surprise.
    """
    kept: list[str] = []
    if existing:
        for part in existing.split(":"):
            if not part:
                continue
            key = part.split("=", 1)[0].strip().lower().replace("_", "-")
            if key in _X265_OVERRIDDEN_KEYS:
                continue
            kept.append(part)
    kept.append(f"pools={pools}")
    kept.append(SMARTCUT_X265_CAPS)
    return ":".join(kept)


def _cap_smartcut_x265(video_cutter_cls: type) -> None:
    """Override thread and lookahead caps on the x265 params smartcut derives from the source."""
    if getattr(video_cutter_cls, "_cleanflix_capped", False):
        return
    init_encoder = video_cutter_cls.init_encoder

    def capped_init_encoder(self) -> None:
        init_encoder(self)
        if self.codec_name == "hevc":
            params = self.encoding_options.get("x265-params")
            self.encoding_options["x265-params"] = _apply_x265_caps(params, pools=_cpu_budget())

    video_cutter_cls.init_encoder = capped_init_encoder
    video_cutter_cls._cleanflix_capped = True


def _mux_no_cuts(
    video_path: Path,
    clean_audio_path: Path,
    audio_info: AudioStreamInfo,
    out_mkv: Path,
    clean_srt_path: Path | None = None,
) -> Path:
    """Zero-reencode remux when no visual scenes are skipped (runs in seconds)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(clean_audio_path),
    ]
    if clean_srt_path and clean_srt_path.exists():
        cmd += ["-i", str(clean_srt_path)]

    cmd += [
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-metadata:s:a:0",
        f"language={audio_info.language or 'eng'}",
        "-metadata:s:a:0",
        "title=Clean",
    ]
    if clean_srt_path and clean_srt_path.exists():
        cmd += [
            "-map",
            "2:s:0",
            "-c:s",
            "srt",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:0",
            "title=English (Clean)",
        ]
    cmd += [str(out_mkv)]
    subprocess.run(cmd, check=True)
    return out_mkv


def _run_smartcut_in_process(
    muxed_full_mkv: Path,
    keep_segments: list[tuple[float, float]],
    out_mkv: Path,
) -> bool:
    """Execute skeskinen/smartcut inside the current process."""
    try:
        from fractions import Fraction

        from smartcut.cut_video import VideoCutter, VideoSettings, smart_cut
        from smartcut.media_container import MediaContainer
        from smartcut.media_utils import VideoExportMode, VideoExportQuality
        from smartcut.misc_data import AudioExportInfo, AudioExportSettings
    except ImportError:
        return False

    _cap_smartcut_x265(VideoCutter)
    try:
        src = MediaContainer(str(muxed_full_mkv))
        if src.video_stream is not None:
            # FFmpeg's auto frame threading also sizes to the host; each thread holds UHD frames
            src.video_stream.codec_context.thread_count = _cpu_budget()
        segs = [
            (Fraction(s).limit_denominator(10000), Fraction(e).limit_denominator(10000))
            for s, e in keep_segments
        ]
        video_settings = VideoSettings(VideoExportMode.SMARTCUT, VideoExportQuality.HIGH)
        audio_export_info = AudioExportInfo(
            output_tracks=[AudioExportSettings(codec="passthru") for _ in src.audio_tracks]
        )
        err = smart_cut(
            src,
            segs,
            str(out_mkv),
            audio_export_info=audio_export_info,
            video_settings=video_settings,
        )
        if err is not None:
            log.warning("smartcut returned error (%s); falling back to FFmpeg", err)
            return False
        return out_mkv.exists() and out_mkv.stat().st_size > 0
    except Exception as exc:
        log.warning("smartcut failed (%s); falling back to FFmpeg segment cutting", exc)
        return False


def _try_smartcut(
    muxed_full_mkv: Path,
    keep_segments: list[tuple[float, float]],
    out_mkv: Path,
) -> bool:
    """Attempt lossless GOP-boundary smart cutting in an isolated child process.

    Running smartcut in a short-lived subprocess ensures Linux reclaims 100% of PyAV, x265,
    MediaContainer packet buffers, and glibc malloc arenas when the cut finishes, rather than
    retaining gigabytes of RSS in the long-lived worker process until the next job OOMs.
    """
    if importlib.util.find_spec("smartcut") is None:
        return False

    try:
        res = subprocess.run(
            [sys.executable, "-m", "cleanflix.render.video", str(muxed_full_mkv), str(out_mkv)],
            input=json.dumps(keep_segments),
            text=True,
            check=False,
        )
    except Exception as exc:
        log.warning("smartcut subprocess launch failed (%s); falling back to FFmpeg", exc)
        return False

    if res.returncode != 0:
        log.warning(
            "smartcut subprocess exited with code %d; falling back to FFmpeg segment cutting",
            res.returncode,
        )
        return False
    return out_mkv.exists() and out_mkv.stat().st_size > 0


def _choose_video_encoder(probe: MediaProbe) -> list[str]:
    """Pick a fast, visually lossless encoder matching source codec/HDR when FFmpeg fallback runs."""
    codec = probe.video_codec.lower()
    if codec in {"hevc", "h265"}:
        # Try NVENC HEVC first? Keep CPU fallback predictable; we test nvenc in caller.
        return ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "19"]
    return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18"]


def _choose_cpu_video_encoder(probe: MediaProbe) -> list[str]:
    codec = probe.video_codec.lower()
    budget = _cpu_budget()
    if codec in {"hevc", "h265"}:
        return [
            "-c:v",
            "libx265",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-x265-params",
            _apply_x265_caps(None, pools=budget),
        ]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", str(budget)]


def _ffmpeg_cut_segments(
    muxed_full_mkv: Path,
    probe: MediaProbe,
    keep_segments: list[tuple[float, float]],
    out_mkv: Path,
    work_dir: Path,
    audio_crossfade_ms: int = 150,
) -> Path:
    """Frame-accurate FFmpeg segment cutting with smooth audio crossfades across joins."""
    seg_dir = work_dir / "cut_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # Filtergraph approach cleanly handles frame-accurate trims + smooth audio crossfades
    # For very many segments (>25), concat demuxer avoids huge filtergraphs
    if len(keep_segments) <= 20:
        filter_parts: list[str] = []
        for idx, (s, e) in enumerate(keep_segments):
            filter_parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}]")
            filter_parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{idx}]")

        v_inputs = "".join(f"[v{i}]" for i in range(len(keep_segments)))
        filter_parts.append(f"{v_inputs}concat=n={len(keep_segments)}:v=1:a=0[vout]")

        # Chain audio segments with short crossfade (or direct concat if only 1 segment)
        if len(keep_segments) == 1:
            filter_parts.append("[a0]anull[aout]")
        else:
            xfade_sec = max(0.02, min(0.25, audio_crossfade_ms / 1000.0))
            cur_label = "a0"
            for idx in range(1, len(keep_segments)):
                next_label = f"ax{idx}" if idx < len(keep_segments) - 1 else "aout"
                # Ensure crossfade never exceeds segment length
                seg_dur = min(
                    keep_segments[idx - 1][1] - keep_segments[idx - 1][0],
                    keep_segments[idx][1] - keep_segments[idx][0],
                )
                d = min(xfade_sec, max(0.01, seg_dur * 0.25))
                filter_parts.append(f"[{cur_label}][a{idx}]acrossfade=d={d:.3f}:c1=tri:c2=tri[{next_label}]")
                cur_label = next_label

        filter_complex = ";".join(filter_parts)
        audio_enc = (
            ["-c:a", "eac3", "-b:a", "640k"]
            if (probe.audio_streams and probe.audio_streams[0].channels >= 6)
            else ["-c:a", "aac", "-b:a", "256k"]
        )

        threads = str(_cpu_budget())
        for enc_args in (_choose_video_encoder(probe), _choose_cpu_video_encoder(probe)):
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-threads",
                threads,
                "-i",
                str(muxed_full_mkv),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *enc_args,
                *audio_enc,
                str(out_mkv),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                return out_mkv
            log.warning("FFmpeg cut attempt failed with %s: %s", enc_args[1], res.stderr[-300:])

        raise RuntimeError("FFmpeg segment cutting failed for both hardware and CPU encoders")

    # Large segment list fallback: cut individually + concat demuxer
    concat_lines: list[str] = []
    enc_args = _choose_cpu_video_encoder(probe)
    threads = str(_cpu_budget())
    for idx, (s, e) in enumerate(keep_segments):
        seg_file = seg_dir / f"seg_{idx:04d}.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-threads",
                threads,
                "-ss",
                f"{s:.3f}",
                "-to",
                f"{e:.3f}",
                "-i",
                str(muxed_full_mkv),
                *enc_args,
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                str(seg_file),
            ],
            check=True,
        )
        concat_lines.append(f"file '{seg_file.as_posix()}'")

    concat_txt = seg_dir / "concat.txt"
    concat_txt.write_text("\n".join(concat_lines), encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(out_mkv),
        ],
        check=True,
    )
    return out_mkv


def render_cut_video(
    video_path: Path,
    probe: MediaProbe,
    clean_audio_path: Path,
    audio_info: AudioStreamInfo,
    plan: RenderPlan,
    out_mkv: Path,
    work_dir: Path,
    clean_srt_path: Path | None = None,
    audio_crossfade_ms: int = 150,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Mux clean audio with video, applying smart-cut when visual skip intervals exist."""
    if not plan.skip_intervals:
        if progress_cb:
            progress_cb(0.8, "Stream-copying untouched video with clean audio")
        return _mux_no_cuts(video_path, clean_audio_path, audio_info, out_mkv, clean_srt_path)

    # First mux untouched video + clean audio so cutting keeps A/V tightly locked
    if progress_cb:
        progress_cb(0.2, "Muxing clean audio before scene cutting")
    full_clean_mkv = work_dir / "full_clean_audio.mkv"
    _mux_no_cuts(video_path, clean_audio_path, audio_info, full_clean_mkv, clean_srt_path=None)

    cut_only_mkv = work_dir / "cut_video.mkv"
    if progress_cb:
        progress_cb(0.4, f"Smart-cutting {len(plan.skip_intervals)} scene(s)")

    # Prefer smartcut when not Dolby Vision (smartcut preserves 99% of frames untouched)
    used_smartcut = False
    if not probe.is_dolby_vision:
        used_smartcut = _try_smartcut(full_clean_mkv, plan.keep_segments, cut_only_mkv)

    if not used_smartcut:
        if progress_cb:
            progress_cb(0.5, f"Cutting {len(plan.skip_intervals)} scene(s) with FFmpeg crossfade")
        _ffmpeg_cut_segments(
            full_clean_mkv,
            probe,
            plan.keep_segments,
            cut_only_mkv,
            work_dir,
            audio_crossfade_ms=audio_crossfade_ms,
        )

    # Finally attach resynced clean subtitles if present
    if clean_srt_path and clean_srt_path.exists():
        if progress_cb:
            progress_cb(0.9, "Embedding resynced clean subtitles")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(cut_only_mkv),
                "-i",
                str(clean_srt_path),
                "-map",
                "0:v",
                "-map",
                "0:a",
                "-map",
                "1:s",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-c:s",
                "srt",
                "-metadata:s:s:0",
                "language=eng",
                "-metadata:s:s:0",
                "title=English (Clean)",
                str(out_mkv),
            ],
            check=True,
        )
    else:
        cut_only_mkv.replace(out_mkv)

    full_clean_mkv.unlink(missing_ok=True)
    return out_mkv


def _smartcut_cli(argv: list[str]) -> int:
    """Subprocess entrypoint for isolated smartcut execution."""
    if len(argv) != 2:
        return 2
    try:
        os.nice(10)
    except OSError:
        pass
    in_path, out_path = Path(argv[0]), Path(argv[1])
    raw_segments = json.loads(sys.stdin.read())
    keep_segments = [(float(s), float(e)) for s, e in raw_segments]
    return 0 if _run_smartcut_in_process(in_path, keep_segments, out_path) else 1


if __name__ == "__main__":
    raise SystemExit(_smartcut_cli(sys.argv[1:]))

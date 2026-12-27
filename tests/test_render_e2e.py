"""End-to-end FFmpeg render verification on real synthetic 5.1 surround + stereo videos."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from cleanflix.config import Settings
from cleanflix.media_io import AudioStreamInfo, ffprobe_media
from cleanflix.models import (
    AudioAction,
    AudioHit,
    FilterManifest,
    FilterProfile,
    MediaItem,
    MediaKind,
    MuteWindow,
    ProfanityCategory,
    VisualCategory,
    VisualInterval,
)
from cleanflix.render.audio import _front_channels, mute_samples
from cleanflix.render.pipeline import run_render


def _make_synthetic_video(out_mkv: Path, duration_sec: int = 12, channels: int = 6) -> Path:
    """Create a real H.264 + multi-channel audio MKV with an embedded SRT subtitle track."""
    srt_path = out_mkv.with_suffix(".srt")
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nWhat the fuck is happening?\n\n"
        "2\n00:00:05,500 --> 00:00:07,500\nScene to skip entirely.\n\n"
        "3\n00:00:09,000 --> 00:00:11,000\nAll clear after the cut.\n",
        encoding="utf-8",
    )
    if channels == 6:
        # 5.1: 440 Hz tone on Front Center (dialogue), 220 Hz on FL/FR (music)
        audio_input = (
            f"sine=f=220:d={duration_sec}:r=48000[fl];"
            f"sine=f=220:d={duration_sec}:r=48000[fr];"
            f"sine=f=440:d={duration_sec}:r=48000[fc];"
            f"anullsrc=r=48000:cl=mono,atrim=duration={duration_sec}[lfe];"
            f"sine=f=220:d={duration_sec}:r=48000[bl];"
            f"sine=f=220:d={duration_sec}:r=48000[br];"
            "[fl][fr][fc][lfe][bl][br]join=inputs=6:channel_layout=5.1[aout]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=640x360:rate=24",
            "-filter_complex",
            audio_input,
            "-i",
            str(srt_path),
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-map",
            "1:s",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "ac3",
            "-b:a",
            "384k",
            "-c:s",
            "srt",
            str(out_mkv),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=640x360:rate=24",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}:sample_rate=48000",
            "-i",
            str(srt_path),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-c:s",
            "srt",
            str(out_mkv),
        ]
    subprocess.run(cmd, check=True)
    return out_mkv


def _read_audio_rms(
    video_path: Path, start_sec: float, dur_sec: float, channel_idx: int, channels: int
) -> float:
    res = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{dur_sec:.3f}",
            "-i",
            str(video_path),
            "-ar",
            "48000",
            "-ac",
            str(channels),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, channels)
    return float(np.sqrt(np.mean(arr[:, channel_idx] ** 2)))


def test_render_5_1_center_mute_and_scene_cut_end_to_end(tmp_path: Path) -> None:
    src = _make_synthetic_video(tmp_path / "sample_51.mkv", duration_sec=12, channels=6)
    out = tmp_path / "clean_51.mkv"

    settings = Settings(
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        media_transport="local",
        enable_vocal_separation=False,  # Test 5.1 center-channel surgical ducking deterministically
    )
    media = MediaItem(
        media_id="file:test51",
        kind=MediaKind.MOVIE,
        title="Synthetic",
        year=2026,
        source_path=str(src),
        duration_sec=12.0,
    )
    manifest = FilterManifest(
        media=media,
        audio_hits=[
            AudioHit(
                id="a1",
                start_sec=1.5,
                end_sec=2.5,
                word="fuck",
                matched_term="fuck",
                category=ProfanityCategory.F_WORD,
                confidence=0.98,
            )
        ],
        visual_intervals=[
            VisualInterval(
                id="v1",
                start_sec=5.0,
                end_sec=8.0,
                category=VisualCategory.EXPLICIT_NUDITY,
                confidence=0.95,
            )
        ],
    )
    profile = FilterProfile(
        skip_pad_before_sec=0.0, skip_pad_after_sec=0.0, mute_pad_before_ms=0, mute_pad_after_ms=0
    )

    final_path, plan, _ = run_render(manifest, profile, settings, output_path=out)
    assert Path(final_path).exists()
    assert plan.total_muted_count == 1
    assert len(plan.skip_intervals) == 1

    probe_out = ffprobe_media(out)
    # 12s minus 3s cut (5.0..8.0) -> ~9.0s (allowing small crossfade/codec framing tolerance)
    assert 8.4 <= probe_out.duration_sec <= 9.5
    assert probe_out.audio_streams[0].channels == 6

    # During mute window (1.7..2.3s): the front stage (FL/FR/FC) is near-silent because real mixes bleed
    # dialogue into FL/FR, while the surround (ch 4) music bed stays intact.
    for ch, name in ((0, "FL"), (1, "FR"), (2, "FC")):
        muted = _read_audio_rms(out, 1.7, 0.6, channel_idx=ch, channels=6)
        normal = _read_audio_rms(out, 3.2, 0.6, channel_idx=ch, channels=6)
        assert muted < 0.05 * normal, f"{name} was not muted: {muted} vs {normal}"
    sl_muted_win = _read_audio_rms(out, 1.7, 0.6, channel_idx=4, channels=6)
    sl_normal = _read_audio_rms(out, 3.2, 0.6, channel_idx=4, channels=6)
    assert sl_muted_win > 0.85 * sl_normal, (
        f"Surround music should stay intact during a vocal mute: {sl_muted_win} vs {sl_normal}"
    )

    # Verify sidecar clean subtitle was scrubbed and time-shifted
    clean_srt = out.with_suffix(".en.srt").read_text(encoding="utf-8")
    assert "f***" in clean_srt
    assert "Scene to skip entirely" not in clean_srt
    assert "All clear after the cut" in clean_srt
    assert "00:00:06,000 --> 00:00:08,000" in clean_srt


def test_render_zero_edits_aac_5_1_remux_uses_mka(tmp_path: Path) -> None:
    """Regression test: 5.1 AAC with 0 mutes & 0 skips must stream-copy cleanly via .mka."""
    src = tmp_path / "aac51.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=320x240:rate=24",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=5.1",
            "-t",
            "4",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            str(src),
        ],
        check=True,
    )
    out = tmp_path / "aac51_clean.mkv"
    settings = Settings(data_dir=tmp_path / "data", work_dir=tmp_path / "work", media_transport="local")
    manifest = FilterManifest(
        media=MediaItem(
            media_id="file:aac51",
            kind=MediaKind.EPISODE,
            title="Ep1",
            show_title="Show",
            season_number=1,
            episode_number=1,
            source_path=str(src),
            duration_sec=4.0,
        )
    )
    clips = settings.clips_dir / hashlib.sha1(b"file:aac51").hexdigest()[:16]
    clips.mkdir(parents=True)
    (clips / "aud-1.after.mp3").touch()  # From an earlier render, before the word was set to Keep
    (clips / "aud-1.mp3").touch()
    final_path, plan, _ = run_render(manifest, FilterProfile(), settings, output_path=out)
    assert [f.name for f in clips.iterdir()] == ["aud-1.mp3"]
    assert Path(final_path).exists()
    assert plan.total_muted_count == 0
    assert len(plan.skip_intervals) == 0
    probe = ffprobe_media(out)
    assert probe.audio_streams[0].codec_name == "aac"
    assert probe.audio_streams[0].channels == 6


def _stream_seconds(path: Path, selector: str) -> float:
    """Decoded length of the first audio ('a') or video ('v') stream, from its last packet end time."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            f"{selector}:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ends = [float(p) + float(d) for p, d in (ln.split(",")[:2] for ln in res.stdout.split()) if p and d]
    return max(ends)


def test_ffmpeg_cut_fallback_keeps_audio_and_video_the_same_length(tmp_path: Path) -> None:
    """Dolby Vision profile 5 always takes this path: per-cut audio shortening would drift lip sync after every cut."""
    from cleanflix.render.video import _ffmpeg_cut_segments

    src = _make_synthetic_video(tmp_path / "src.mkv", duration_sec=12, channels=2)
    out = tmp_path / "cut.mkv"
    keeps = [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 12.0)]
    probe = ffprobe_media(src)
    _ffmpeg_cut_segments(src, probe, probe.audio_streams[0], keeps, out, tmp_path, audio_crossfade_ms=150)

    video_s, audio_s = _stream_seconds(out, "v"), _stream_seconds(out, "a")
    assert abs(video_s - 9.0) < 0.1
    assert abs(audio_s - video_s) < 0.05, f"audio {audio_s:.3f}s vs video {video_s:.3f}s"


class _KnownSpeech:
    """Stands in for the separation model: returns the exact speech that was mixed in."""

    def __init__(self, speech: np.ndarray) -> None:
        self.track = speech

    def speech(self, track: np.ndarray, start: int, end: int) -> np.ndarray:
        return self.track[start:end]


def test_voice_mute_keeps_music_in_every_channel() -> None:
    sr = 48000
    t = np.arange(4 * sr) / sr
    voice = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    music = (0.1 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
    samples = np.stack([music + voice, music + voice, music + voice, music, music, music], axis=1)
    before = samples.copy()
    audio = AudioStreamInfo(1, 0, "eac3", 6, "5.1(side)", sr, "eng", "")
    window = MuteWindow(
        start_sec=1.0,
        end_sec=2.0,
        action=AudioAction.MUTE_VOCAL,
        word="x",
        category=ProfanityCategory.F_WORD,
        source_ids=["a"],
    )
    mute_samples(samples, [window], audio, _KnownSpeech(voice))
    inside = slice(int(1.05 * sr), int(1.95 * sr))
    for ch in range(6):
        assert np.allclose(samples[inside, ch], music[inside], atol=1e-3)
    assert np.array_equal(samples[:sr], before[:sr]) and np.array_equal(samples[2 * sr :], before[2 * sr :])


def test_dialogue_channels_follow_the_layout() -> None:
    def front(layout: str, channels: int):
        return _front_channels(AudioStreamInfo(1, 0, "pcm", channels, layout, 48000, "eng", ""))

    assert front("5.1(side)", 6) == front("7.1", 8) == front("5.0", 5) == front("3.0", 3) == ([0, 1, 2], 2)
    assert front("2.1", 3) == front("quad", 4) == ([0, 1], None)  # third channel is LFE or a surround
    assert front("stereo", 2) == ([0, 1], None) and front("mono", 1) == ([0], None)

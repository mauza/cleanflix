"""Visual detection: the VLM sweep must find intimate scenes NudeNet misses, without an IMDb advisory."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from cleanflix.config import Settings
from cleanflix.detect import visual
from cleanflix.media_io import MediaProbe
from cleanflix.models import VisualCategory


def _fake_vlm(scene: list[tuple[float, float]]):
    """Return sex_explicit when any frame falls inside a scene range, else false_positive."""
    calls: list[tuple[float, float]] = []

    def verify(window_frames, settings, advisory=None):
        calls.append((window_frames[0][0], window_frames[-1][0]))
        if any(s <= ts < e for ts, _ in window_frames for s, e in scene):
            return VisualCategory.SEX_EXPLICIT, 0.95, "couple in bed"
        return VisualCategory.FALSE_POSITIVE, 1.0, "normal scene"

    return verify, calls


def test_sweep_refines_scene_bounds_and_bridges_one_benign_window(monkeypatch) -> None:
    frames = [(float(t), Path(f"f{t}.jpg")) for t in range(600)]
    # Montage with a 16 s benign cut-away aligned to a fine window (144..160)
    verify, calls = _fake_vlm([(100.0, 144.0), (160.0, 180.0)])
    monkeypatch.setattr(visual, "verify_window_with_vlm", verify)

    hits = visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))

    assert len(hits) == 1
    hit = hits[0]
    assert hit.category == VisualCategory.SEX_EXPLICIT
    # Covers the whole scene, overshooting by less than one 16 s refinement window
    assert 84.0 < hit.start_sec <= 100.0
    assert 180.0 <= hit.end_sec < 196.0
    # 8 coarse calls for 10 min + one 16 s call per refined window, not one call per second
    assert len(calls) <= 8 + 12


def test_detect_visual_scenes_sweeps_without_advisory_or_nudenet_hits(monkeypatch, tmp_path: Path) -> None:
    frames = []
    for t in range(300):
        fp = tmp_path / f"frame_{t:06d}.jpg"
        Image.new("RGB", (32, 18)).save(fp)
        frames.append((float(t), fp))
    monkeypatch.setattr(visual, "sample_video_frames", lambda *a, **k: frames)
    monkeypatch.setattr(visual, "run_nudenet_scan", lambda *a, **k: ([], "nudenet-onnx"))
    monkeypatch.setattr(visual, "detect_shot_boundaries_window", lambda *a, **k: [])
    verify, _ = _fake_vlm([(100.0, 180.0)])
    monkeypatch.setattr(visual, "verify_window_with_vlm", verify)

    settings = Settings(data_dir=tmp_path / "data", work_dir=tmp_path / "work", visual_sample_fps=1.0)
    probe = MediaProbe(
        path="x.mkv",
        duration_sec=300.0,
        size_bytes=1,
        video_codec="h264",
        width=32,
        height=18,
        fps=1.0,
        pix_fmt="yuv420p",
    )
    intervals, skipped, _, ver = visual.detect_visual_scenes(
        tmp_path / "x.mkv", probe, tmp_path / "work", settings, "m", advisory=None
    )

    assert not skipped
    assert "vlm-sweep" in ver
    assert [iv.category for iv in intervals] == [VisualCategory.SEX_EXPLICIT]
    assert intervals[0].start_sec <= 100.0 and intervals[0].end_sec >= 180.0

"""Visual detection: the VLM sweep must find intimate scenes NudeNet misses, without an IMDb advisory."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from cleanflix.config import Settings
from cleanflix.detect import visual
from cleanflix.media_io import MediaProbe
from cleanflix.models import AdvisorySummary, VisualCategory


def _fake_vlm(scene: list[tuple[float, float]]):
    """Return sex_explicit when any frame falls inside a scene range, else false_positive."""
    calls: list[tuple[float, float]] = []

    def verify(window_frames, settings, advisory=None, must_include=None):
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
    # Covers the whole scene; edge trimming keeps overshoot under one 4 s sub-window
    assert 96.0 < hit.start_sec <= 100.0
    assert 180.0 <= hit.end_sec < 184.0
    # 13 coarse calls for 10 min + one call per 16 s refined window + up to 8 edge calls, not one per second
    assert len(calls) <= 13 + 10 + 8


def test_sweep_bridges_alternating_intimate_categories_into_one_scene(monkeypatch) -> None:
    frames = [(float(t), Path(f"f{t}.jpg")) for t in range(600)]

    def verify(window_frames, settings, advisory=None):
        ts = [t for t, _ in window_frames]
        if any(100 <= t < 132 for t in ts):
            return VisualCategory.SEX_IMPLIED, 0.9, "implied"
        if any(132 <= t < 164 for t in ts):
            return VisualCategory.SEX_EXPLICIT, 0.9, "explicit"
        return VisualCategory.FALSE_POSITIVE, 1.0, "normal"

    monkeypatch.setattr(visual, "verify_window_with_vlm", verify)
    hits = visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))
    assert [(h.category, h.start_sec, h.end_sec) for h in hits] == [
        (VisualCategory.SEX_EXPLICIT, 100.0, 164.0)
    ]


def test_vlm_sees_the_whole_window_including_its_last_frame(monkeypatch) -> None:
    seen: list = []

    def fake_sheet(frames, cols=2, rows=2):
        seen.extend(t for t, _ in frames)
        return ""

    monkeypatch.setattr(visual, "build_contact_sheet_b64", fake_sheet)
    monkeypatch.setattr(visual.httpx, "Client", None)  # request fails after sampling; we only check sampling
    window = [(float(t), Path("f.jpg")) for t in range(91, 118)]
    visual.verify_window_with_vlm(window, Settings())
    assert len(seen) == 16 and seen[0] == 91.0 and seen[-1] == 117.0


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
    # An IMDb "None" with no notes (unvoted episode, mis-scraped page) must not skip the scan
    advisory = AdvisorySummary(sex_nudity_severity="none")
    intervals, skipped, _, ver = visual.detect_visual_scenes(
        tmp_path / "x.mkv", probe, tmp_path / "work", settings, "m", advisory=advisory
    )

    assert not skipped
    assert "vlm-sweep" in ver
    assert [iv.category for iv in intervals] == [VisualCategory.SEX_EXPLICIT]
    assert intervals[0].start_sec <= 100.0 and intervals[0].end_sec >= 180.0


def test_cluster_verification_always_shows_the_vlm_the_nudenet_hit_frame(monkeypatch) -> None:
    seen: list = []
    monkeypatch.setattr(
        visual, "build_contact_sheet_b64", lambda frames, cols=2, rows=2: seen.extend(frames) or ""
    )
    monkeypatch.setattr(visual.httpx, "Client", None)
    window = [(float(t), Path("f.jpg")) for t in range(91, 110)]  # 19 frames around a single hit at 100 s
    visual.verify_window_with_vlm(window, Settings(), must_include={100.0})
    ts = [t for t, _ in seen]
    assert len(ts) == 16 and 100.0 in ts and ts[0] == 91.0 and ts[-1] == 109.0


def test_low_confidence_benign_verdict_does_not_trim_a_scene(monkeypatch) -> None:
    frames = [(float(t), Path(f"f{t}.jpg")) for t in range(600)]

    def verify(window_frames, settings, advisory=None, must_include=None):
        if len(window_frames) <= 4:  # edge sub-window: unsure
            return VisualCategory.FALSE_POSITIVE, 0.3, "unsure"
        if any(100 <= t < 116 for t, _ in window_frames):
            return VisualCategory.SEX_EXPLICIT, 0.95, "explicit"
        return VisualCategory.FALSE_POSITIVE, 1.0, "normal"

    monkeypatch.setattr(visual, "verify_window_with_vlm", verify)
    hits = visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))
    assert len(hits) == 1 and hits[0].end_sec - hits[0].start_sec >= 16.0


def test_edge_trim_keeps_part_of_a_short_final_fine_window(monkeypatch) -> None:
    frames = [(float(t), Path(f"f{t}.jpg")) for t in range(24)]  # span ends 8 s into its second fine window

    def verify(window_frames, settings, advisory=None, must_include=None):
        if len(window_frames) <= 4:
            return VisualCategory.FALSE_POSITIVE, 0.9, "benign slice"
        return VisualCategory.SEX_EXPLICIT, 0.95, "explicit"

    monkeypatch.setattr(visual, "verify_window_with_vlm", verify)
    hits = visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))
    assert len(hits) == 1 and hits[0].end_sec > 16.0

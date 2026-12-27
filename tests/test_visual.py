"""Visual detection: the VLM sweep must find intimate scenes NudeNet misses, without an IMDb advisory."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest
from PIL import Image

from cleanflix.config import Settings
from cleanflix.detect import visual
from cleanflix.media_io import MediaProbe, ffprobe_media
from cleanflix.models import AdvisorySummary, VisualCategory

_PROBE_60 = MediaProbe(
    path="x.mkv",
    duration_sec=60.0,
    size_bytes=1,
    video_codec="h264",
    width=32,
    height=18,
    fps=1.0,
    pix_fmt="yuv420p",
)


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

    def verify(window_frames, settings, advisory=None, must_include=None):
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
    monkeypatch.setattr(visual, "_ask_vlm", lambda *a: None)
    window = [(float(t), Path("f.jpg")) for t in range(91, 118)]
    visual.verify_window_with_vlm(window, Settings())
    assert len(seen) == 16 and seen[0] == 91.0 and seen[-1] == 117.0


def test_detect_visual_scenes_sweeps_without_advisory_or_nudenet_hits(monkeypatch, tmp_path: Path) -> None:
    frames = []
    for t in range(300):
        fp = tmp_path / f"frame_{t:06d}.jpg"
        Image.new("RGB", (32, 18)).save(fp)
        frames.append((float(t), fp))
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
    intervals, ver = visual.detect_visual_scenes(
        tmp_path / "x.mkv", probe, frames, settings, "m", advisory=advisory
    )

    assert "vlm-sweep" in ver
    assert [iv.category for iv in intervals] == [VisualCategory.SEX_EXPLICIT]
    assert intervals[0].start_sec <= 100.0 and intervals[0].end_sec >= 180.0


def test_cluster_verification_always_shows_the_vlm_the_nudenet_hit_frame(monkeypatch) -> None:
    seen: list = []
    monkeypatch.setattr(
        visual, "build_contact_sheet_b64", lambda frames, cols=2, rows=2: seen.extend(frames) or ""
    )
    monkeypatch.setattr(visual, "_ask_vlm", lambda *a: None)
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


def _vlm_replies(monkeypatch, status: int, sent: list | None = None) -> None:
    real_client = httpx.Client

    def handler(request):
        if sent is not None:
            sent.append(request)
        return httpx.Response(status, json={})

    monkeypatch.setattr(visual, "build_contact_sheet_b64", lambda *a, **k: "")
    monkeypatch.setattr(visual, "VLM_RETRY_DELAYS_SEC", (0, 0))
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(visual.httpx, "Client", lambda **kwargs: real_client(transport=transport))


def test_vision_outage_fails_the_scan_instead_of_passing_the_film_as_clean(monkeypatch) -> None:
    sent: list = []
    _vlm_replies(monkeypatch, 503, sent)
    frames = [(float(t), Path("f.jpg")) for t in range(6000)]
    with pytest.raises(visual.VisionUnavailable):
        visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))
    assert len(sent) < 250  # retried, then gave up: the whole film would be 500


def test_a_moment_the_vision_model_cannot_judge_is_taken_out(monkeypatch) -> None:
    fine = (VisualCategory.FALSE_POSITIVE, 0.9, "")

    def judge(window, settings, advisory=None, must_include=None):
        return None if any(t == 42.0 for t, _ in window) else fine

    monkeypatch.setattr(visual, "verify_window_with_vlm", judge)
    frames = [(float(t), Path("f.jpg")) for t in range(600)]
    (hit,) = visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))
    assert hit.start_sec <= 42.0 < hit.end_sec and hit.end_sec - hit.start_sec <= 16.0
    assert hit.category == VisualCategory.EXPLICIT_NUDITY and "to be safe" in hit.description


def test_a_vision_model_that_never_answers_usefully_fails_the_scan(monkeypatch) -> None:
    _vlm_replies(monkeypatch, 400)
    frames = [(float(t), Path("f.jpg")) for t in range(600)]
    with pytest.raises(visual.VisionUnavailable):
        visual.sweep_scenes_with_vlm(frames, Settings(visual_sample_fps=1.0))


def test_snapping_to_shots_never_exposes_flagged_footage() -> None:
    assert visual.snap_interval_to_shots(10.0, 20.0, [10.4, 19.7], 60.0) == (10.0, 20.0, False)
    assert visual.snap_interval_to_shots(10.0, 20.0, [8.5, 10.4, 19.7, 21.0], 60.0) == (8.5, 21.0, True)


def test_hesitant_benign_verdict_does_not_clear_bare_skin(monkeypatch, tmp_path: Path) -> None:
    fp = tmp_path / "f.jpg"
    Image.new("RGB", (32, 18)).save(fp)
    frames = [(float(t), fp) for t in range(60)]
    seen = visual.FrameDetection(30.0, fp, 0.9, ["FEMALE_BREAST_EXPOSED"])
    monkeypatch.setattr(visual, "run_nudenet_scan", lambda *a, **k: ([seen], "nudenet-onnx"))
    monkeypatch.setattr(visual, "detect_shot_boundaries_window", lambda *a, **k: [])
    confidence = 0.2
    monkeypatch.setattr(
        visual, "verify_window_with_vlm", lambda *a, **k: (VisualCategory.FALSE_POSITIVE, confidence, "dark")
    )
    settings = Settings(data_dir=tmp_path / "data", work_dir=tmp_path / "work", visual_sample_fps=1.0)

    def categories():
        return [
            v.category
            for v in visual.detect_visual_scenes(tmp_path / "x.mkv", _PROBE_60, frames, settings, "m")[0]
        ]

    assert categories() == [VisualCategory.EXPLICIT_NUDITY]
    confidence = 0.95
    assert categories() == [VisualCategory.FALSE_POSITIVE]


def test_frames_are_sampled_once_a_second_from_hdr_and_sdr(tmp_path: Path) -> None:
    for name, color in (("sdr", []), ("hdr", ["-color_trc", "smpte2084", "-color_primaries", "bt2020"])):
        src = tmp_path / f"{name}.mkv"
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=8:size=320x240:rate=24"]
        subprocess.run([*cmd, *color, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
        done: list[float] = []
        frames = visual.sample_video_frames(
            src, ffprobe_media(src), tmp_path / name, width=160, progress_cb=lambda f, _: done.append(f)
        )
        assert [ts for ts, _ in frames] == [float(i) for i in range(len(frames))]
        assert 7 <= len(frames) <= 9 and done
        with Image.open(frames[0][1]) as im:
            assert im.width == 160

"""Stage 1B: Visual nudity & sex-scene detection (NVDEC + NudeNet + shot cuts + VLM contact-sheets)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image, ImageDraw, ImageFilter

from cleanflix.config import Settings
from cleanflix.mcf import format_timestamp
from cleanflix.media_io import MediaProbe
from cleanflix.models import AdvisorySummary, VisualCategory, VisualInterval

log = logging.getLogger(__name__)

# NudeNet classes that represent nudity (exposed) vs partial/suggestive
EXPOSED_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}
PARTIAL_CLASSES = {
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
    "BELLY_EXPOSED",
}

_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


@dataclass
class FrameDetection:
    timestamp_sec: float
    frame_path: Path
    nudenet_score: float
    labels: list[str]


def detect_shot_boundaries_window(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    threshold: float = 0.32,
) -> list[float]:
    """Extract camera shot-cut timestamps only within [start_sec, end_sec] (seconds instead of minutes)."""
    s0 = max(0.0, start_sec)
    dur = max(1.0, end_sec - s0)
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-ss",
        f"{s0:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return sorted({round(s0 + float(m.group(1)), 3) for m in _PTS_RE.finditer(res.stderr)})
    except Exception as exc:
        log.warning("Window shot boundary detection failed: %s", exc)
        return []


def detect_shot_boundaries(video_path: Path, threshold: float = 0.32) -> list[float]:
    """Extract camera shot-cut timestamps via FFmpeg scene-change filter."""
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        cuts = sorted({float(m.group(1)) for m in _PTS_RE.finditer(res.stderr)})
        return cuts
    except Exception as exc:
        log.warning("Shot boundary detection failed: %s", exc)
        return []


def sample_video_frames(
    video_path: Path,
    frames_dir: Path,
    fps: float = 1.0,
    width: int = 512,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> list[tuple[float, Path]]:
    """Extract downscaled JPEG frames using FFmpeg (NVDEC if available, CPU fallback)."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%06d.jpg")

    def _build_cmd(use_cuda: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if use_cuda:
            cmd += ["-hwaccel", "cuda"]
        if start_sec is not None:
            cmd += ["-ss", f"{max(0.0, start_sec):.3f}"]
        if end_sec is not None and start_sec is not None:
            cmd += ["-t", f"{max(0.5, end_sec - start_sec):.3f}"]
        cmd += [
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps},scale={width}:-2",
            "-q:v",
            "4",
            pattern,
        ]
        return cmd

    try:
        subprocess.run(_build_cmd(use_cuda=True), check=True, capture_output=True)
    except subprocess.CalledProcessError:
        subprocess.run(_build_cmd(use_cuda=False), check=True, capture_output=True)

    base = start_sec or 0.0
    files = sorted(frames_dir.glob("frame_*.jpg"))
    return [(base + (idx / fps), f) for idx, f in enumerate(files)]


def run_nudenet_scan(
    frames: list[tuple[float, Path]],
    threshold: float = 0.45,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[FrameDetection], str]:
    """Run NudeNet ONNX detector across sampled frames."""
    from nudenet import NudeDetector

    detector = NudeDetector()
    flagged: list[FrameDetection] = []
    total = max(1, len(frames))
    for i, (ts, path) in enumerate(frames):
        dets = detector.detect(str(path))
        best_score = 0.0
        labels: list[str] = []
        for d in dets:
            cls = d.get("class", "")
            score = float(d.get("score", 0.0))
            if cls in EXPOSED_CLASSES and score >= threshold:
                best_score = max(best_score, score)
                labels.append(cls)
            elif cls in PARTIAL_CLASSES and score >= max(0.65, threshold + 0.15):
                best_score = max(best_score, score * 0.75)
                labels.append(cls)
        if labels:
            flagged.append(
                FrameDetection(
                    timestamp_sec=ts,
                    frame_path=path,
                    nudenet_score=round(best_score, 3),
                    labels=sorted(set(labels)),
                )
            )
        if progress_cb and (i % 50 == 0 or i == total - 1):
            frac = (i + 1) / total
            progress_cb(frac * 0.7, f"Scanning frames with NudeNet ({int(frac * 100)}%)")

    return flagged, "nudenet-onnx"


def cluster_frame_detections(
    detections: list[FrameDetection],
    merge_gap_sec: float = 8.0,
) -> list[list[FrameDetection]]:
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.timestamp_sec)
    clusters: list[list[FrameDetection]] = [[ordered[0]]]
    for det in ordered[1:]:
        if det.timestamp_sec - clusters[-1][-1].timestamp_sec <= merge_gap_sec:
            clusters[-1].append(det)
        else:
            clusters.append([det])
    return clusters


def build_contact_sheet_b64(frames: list[tuple[float, Path]], cols: int = 2, rows: int = 2) -> str:
    """Stitch up to 4 frames into a timestamp-labeled 2x2 JPEG contact sheet for the VLM."""
    selected = frames[: cols * rows]
    cell_w, cell_h = 384, 216
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (12, 12, 16))
    draw = ImageDraw.Draw(sheet)

    for idx, (ts, fpath) in enumerate(selected):
        r, c = divmod(idx, cols)
        try:
            with Image.open(fpath) as im:
                im = im.convert("RGB")
                im.thumbnail((cell_w, cell_h))
                ox = c * cell_w + (cell_w - im.width) // 2
                oy = r * cell_h + (cell_h - im.height) // 2
                sheet.paste(im, (ox, oy))
        except Exception:
            continue
        label = format_timestamp(ts)[:8]
        draw.rectangle([c * cell_w + 4, r * cell_h + 4, c * cell_w + 86, r * cell_h + 24], fill=(0, 0, 0))
        draw.text((c * cell_w + 8, r * cell_h + 7), label, fill=(255, 255, 255))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_blurred_thumbnail(frame_path: Path, out_path: Path) -> None:
    """Save a privacy-blurred thumbnail for the review UI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(frame_path) as im:
        im = im.convert("RGB")
        im.thumbnail((420, 240))
        blurred = im.filter(ImageFilter.GaussianBlur(radius=14))
        blurred.save(out_path, format="JPEG", quality=78)


def verify_window_with_vlm(
    window_frames: list[tuple[float, Path]],
    settings: Settings,
    advisory: AdvisorySummary | None = None,
) -> tuple[VisualCategory, float, str] | None:
    """Send 1-4 contact sheets (up to 16 frames) to the local VLM for semantic scene verification."""
    if not settings.vlm_enabled or not window_frames:
        return None

    # Pack up to 16 frames into up to 4 2x2 contact sheets (respecting limit-mm-per-prompt image:4)
    max_sheets = min(4, settings.vlm_max_images_per_request)
    stride = max(1, len(window_frames) // (max_sheets * 4))
    picked = window_frames[::stride][: max_sheets * 4]

    content: list[dict] = []
    hint = ""
    if advisory and advisory.sex_nudity_notes:
        hint = "\nIMDb Parents Guide notes for context:\n- " + "\n- ".join(advisory.sex_nudity_notes[:4])

    prompt = (
        "You are verifying a candidate movie/TV scene for a VidAngel-style family content filter.\n"
        "Each image is a 2x2 contact sheet of chronological frames labeled with timestamps.\n"
        "Classify the scene into ONE category:\n"
        "- explicit_nudity (visible bare breasts, buttocks, or genitalia)\n"
        "- partial_nudity (revealing underwear/lingerie/nudity obscured by sheets or shadows)\n"
        "- sex_explicit (depicted sexual intercourse or explicit sexual act, even under sheets)\n"
        "- sex_implied (bedroom/passionate intimacy clearly implying sex without explicit nudity)\n"
        "- kissing_passionate (intense make-out session, no sex or nudity)\n"
        "- false_positive (normal scene, shirtless beach/fight, statue, medical, dark shadows, non-sexual)\n"
        "Respond ONLY with JSON: "
        '{"category": "...", "confidence": 0.0-1.0, "description": "one concise non-graphic sentence"}'
        f"{hint}"
    )
    content.append({"type": "text", "text": prompt})
    for i in range(0, len(picked), 4):
        b64 = build_contact_sheet_b64(picked[i : i + 4])
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{settings.vlm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.vlm_api_key}"},
                json={
                    "model": settings.vlm_model,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": content}],
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                return None
            data = json.loads(m.group(0))
            cat = VisualCategory(data["category"])
            conf = float(data.get("confidence", 0.8))
            desc = str(data.get("description", "")).strip()
            return cat, max(0.0, min(1.0, conf)), desc
    except Exception as exc:
        log.warning("VLM visual verification failed: %s", exc)
        return None


def snap_interval_to_shots(
    start_sec: float,
    end_sec: float,
    shot_cuts: list[float],
    duration_sec: float,
    max_snap_sec: float = 3.5,
) -> tuple[float, float, bool]:
    """Snap interval start/end to nearby camera cuts so skips feel seamless."""
    if not shot_cuts:
        return max(0.0, start_sec), min(duration_sec, end_sec), False

    snapped = False
    new_start = start_sec
    prior_cuts = [c for c in shot_cuts if start_sec - max_snap_sec <= c <= start_sec + 0.5]
    if prior_cuts:
        new_start = prior_cuts[-1]
        snapped = True

    new_end = end_sec
    next_cuts = [c for c in shot_cuts if end_sec - 0.5 <= c <= end_sec + max_snap_sec]
    if next_cuts:
        new_end = next_cuts[0]
        snapped = True

    return max(0.0, round(new_start, 3)), min(duration_sec, round(max(new_start + 0.5, new_end), 3)), snapped


def detect_visual_scenes(
    video_path: Path,
    probe: MediaProbe,
    work_dir: Path,
    settings: Settings,
    media_id_safe: str,
    advisory: AdvisorySummary | None = None,
    force_scan: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[VisualInterval], bool, str, str]:
    """Run Stage 1B visual detection.

    Returns (intervals, scan_skipped, skip_reason, detector_version).
    """
    if advisory and advisory.skip_visual_scan_recommended and not force_scan:
        return [], True, "IMDb Parents Guide reports Sex & Nudity: None", "skipped-by-advisory"

    frames_dir = work_dir / "frames_coarse"
    if progress_cb:
        progress_cb(0.05, "Extracting keyframes for visual scan")
    frames = sample_video_frames(video_path, frames_dir, fps=settings.visual_sample_fps, width=512)
    if not frames:
        return [], False, "", "no-frames"

    detections: list[FrameDetection] = []
    detector_ver = "vlm-coarse"

    try:
        detections, detector_ver = run_nudenet_scan(
            frames,
            threshold=settings.nudenet_threshold,
            progress_cb=progress_cb,
        )
    except ImportError:
        log.warning("NudeNet not installed; visual detector will only run VLM coarse sweeps if enabled")
    except Exception as exc:
        log.warning("NudeNet scan failed: %s", exc)

    clusters = cluster_frame_detections(detections, merge_gap_sec=8.0)

    # If IMDb advisory warns of moderate/severe sex/nudity but NudeNet found 0 exposed frames
    # (e.g. clothed/under-the-sheets simulated sex scene), run a coarse VLM sweep over 2x2 sheets.
    vlm_sweep_intervals: list[VisualInterval] = []
    if (
        not clusters
        and settings.vlm_enabled
        and advisory
        and advisory.sex_nudity_severity in {"moderate", "severe"}
    ):
        log.info(
            "Advisory indicates %s sex/nudity with 0 NudeNet hits; running coarse VLM sweep",
            advisory.sex_nudity_severity,
        )
        step = max(1, int(settings.visual_sample_fps * 5))  # 1 frame every 5 s -> 16 frames = 80 s per call
        coarse_frames = frames[::step]
        for idx in range(0, len(coarse_frames), 16):
            batch = coarse_frames[idx : idx + 16]
            verdict = verify_window_with_vlm(batch, settings, advisory=advisory)
            if verdict and verdict[0] != VisualCategory.FALSE_POSITIVE and verdict[1] >= 0.65:
                cat, conf, desc = verdict
                s_ts = batch[0][0]
                e_ts = min(probe.duration_sec, batch[-1][0] + 5.0)
                iv_id = f"v-{uuid.uuid4().hex[:8]}"
                thumb_rel = f"{media_id_safe}/{iv_id}.jpg"
                save_blurred_thumbnail(batch[len(batch) // 2][1], settings.thumbnails_dir / thumb_rel)
                vlm_sweep_intervals.append(
                    VisualInterval(
                        id=iv_id,
                        start_sec=round(s_ts, 3),
                        end_sec=round(e_ts, 3),
                        category=cat,
                        confidence=round(conf, 3),
                        vlm_verified=True,
                        vlm_description=desc,
                        thumbnail_path=thumb_rel,
                    )
                )
        detector_ver = f"{detector_ver}+vlm-sweep"

    if not clusters and not vlm_sweep_intervals:
        return [], False, "", detector_ver

    if progress_cb:
        progress_cb(0.75, "Verifying candidate scenes with VLM and snapping to shot cuts")

    intervals: list[VisualInterval] = []
    frame_lookup = frames
    for idx, cl in enumerate(clusters):
        raw_start = max(0.0, cl[0].timestamp_sec - 1.5)
        raw_end = min(probe.duration_sec, cl[-1].timestamp_sec + 1.5)
        peak_score = max(d.nudenet_score for d in cl)
        all_labels = sorted({lbl for d in cl for lbl in d.labels})
        has_exposed = any(lbl in EXPOSED_CLASSES for lbl in all_labels)

        # Pull surrounding context frames for VLM verification
        win_frames = [(ts, fp) for ts, fp in frame_lookup if raw_start - 3.0 <= ts <= raw_end + 3.0]
        verdict = verify_window_with_vlm(
            win_frames or [(d.timestamp_sec, d.frame_path) for d in cl], settings, advisory=advisory
        )

        if verdict:
            cat, conf, desc = verdict
            vlm_verified = True
        else:
            cat = VisualCategory.EXPLICIT_NUDITY if has_exposed else VisualCategory.PARTIAL_NUDITY
            conf = peak_score
            desc = f"NudeNet detected {', '.join(all_labels)}"
            vlm_verified = False

        if cat != VisualCategory.FALSE_POSITIVE:
            shot_cuts = detect_shot_boundaries_window(video_path, raw_start - 6.0, raw_end + 6.0)
            snapped_s, snapped_e, snapped = snap_interval_to_shots(
                raw_start, raw_end, shot_cuts, probe.duration_sec
            )
        else:
            snapped_s, snapped_e, snapped = round(raw_start, 3), round(raw_end, 3), False
        iv_id = f"v-{uuid.uuid4().hex[:8]}"
        mid_det = cl[len(cl) // 2]
        thumb_rel = f"{media_id_safe}/{iv_id}.jpg"
        save_blurred_thumbnail(mid_det.frame_path, settings.thumbnails_dir / thumb_rel)

        intervals.append(
            VisualInterval(
                id=iv_id,
                start_sec=snapped_s,
                end_sec=snapped_e,
                category=cat,
                confidence=round(conf, 3),
                peak_nudenet_score=peak_score,
                nudenet_labels=all_labels,
                vlm_verified=vlm_verified,
                vlm_description=desc,
                snapped_to_shot=snapped,
                thumbnail_path=thumb_rel,
            )
        )
        if progress_cb:
            progress_cb(
                0.75 + 0.25 * ((idx + 1) / max(1, len(clusters))), f"Verified scene {idx + 1}/{len(clusters)}"
            )

    for iv in vlm_sweep_intervals:
        shot_cuts = detect_shot_boundaries_window(video_path, iv.start_sec - 6.0, iv.end_sec + 6.0)
        s, e, snapped = snap_interval_to_shots(iv.start_sec, iv.end_sec, shot_cuts, probe.duration_sec)
        iv.start_sec, iv.end_sec, iv.snapped_to_shot = s, e, snapped
        intervals.append(iv)

    intervals.sort(key=lambda iv: iv.start_sec)
    if settings.vlm_enabled:
        detector_ver = f"{detector_ver}+{settings.vlm_model}"
    return intervals, False, "", detector_ver

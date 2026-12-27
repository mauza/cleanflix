"""Stage 1B: Visual nudity & sex-scene detection (NVDEC + NudeNet + shot cuts + VLM contact-sheets)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image, ImageDraw, ImageFilter

from cleanflix.config import Settings, cpu_budget
from cleanflix.mcf import format_timestamp
from cleanflix.media_io import HDR_TRANSFERS, MediaProbe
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
# BELLY_EXPOSED is left out: it fires on every shirtless beach/fight scene
PARTIAL_CLASSES = {
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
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
        "-threads",
        str(cpu_budget()),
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


def _run_ffmpeg_with_progress(
    cmd: list[str], duration_sec: float, progress_cb: Callable[[float, str], None] | None
) -> None:
    """Run ffmpeg, reporting the fraction of duration_sec done; a raising callback (cancelled job) kills it."""
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(
            [cmd[0], "-progress", "pipe:1", *cmd[1:]], stdout=subprocess.PIPE, stderr=err, text=True
        )
        try:
            for line in proc.stdout or ():
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.isdigit() and progress_cb:
                    frac = min(1.0, int(value) / 1e6 / max(1.0, duration_sec))
                    progress_cb(frac, f"Reading the picture ({int(frac * 100)}%)")
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdout.close()  # type: ignore[union-attr]
            proc.wait()
        if proc.returncode:
            err.seek(0)
            raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=err.read()[-600:])


def sample_video_frames(
    video_path: Path,
    probe: MediaProbe,
    frames_dir: Path,
    fps: float = 1.0,
    width: int = 512,
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[tuple[float, Path]]:
    """Extract downscaled JPEG frames, decoding and scaling on the GPU when it can (CPU otherwise).

    HDR is tone-mapped to SDR: raw PQ frames look grey and washed out to detectors trained on SDR pictures.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    hdr = probe.color_transfer in HDR_TRANSFERS
    tonemap = (
        f",zscale=tin={probe.color_transfer}:pin=bt2020:min=bt2020nc:t=linear:npl=100,format=gbrpf32le,"
        "zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv"
        if hdr
        else ""
    )
    pix = "p010le" if hdr else "nv12"
    gpu = f"fps={fps},scale_cuda={width}:-2:format={pix},hwdownload,format={pix}"
    cpu = f"fps={fps},scale={width}:-2"

    def run(hwaccel: list[str], scale: str) -> None:
        cmd = ["ffmpeg", "-y", "-v", "error", "-threads", str(cpu_budget())]
        # Frames nothing else refers to are half the decoding work and never needed at 1 fps
        cmd += ["-skip_frame", "noref", *hwaccel, "-i", str(video_path), "-map", "0:v:0"]
        cmd += ["-vf", f"{scale}{tonemap},format=yuv420p", "-q:v", "4", str(frames_dir / "frame_%06d.jpg")]
        _run_ffmpeg_with_progress(cmd, probe.duration_sec, progress_cb)

    try:
        run(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], gpu)
    except subprocess.CalledProcessError as exc:
        log.warning("GPU frame extraction failed, decoding on the CPU instead: %s", exc.stderr)
        run([], cpu)

    return [(idx / fps, f) for idx, f in enumerate(sorted(frames_dir.glob("frame_*.jpg")))]


def _build_nudenet_detector(threads: int):
    """Instantiate NudeDetector with ONNXRuntime + OpenCV thread pools capped to our budget."""
    from nudenet import NudeDetector

    try:
        import cv2

        cv2.setNumThreads(threads)
    except Exception:
        pass

    try:
        import inspect

        import onnxruntime as ort

        model_path = Path(inspect.getfile(NudeDetector)).parent / "320n.onnx"
        if model_path.is_file():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            detector = object.__new__(NudeDetector)
            detector.onnx_session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            detector.input_width = 320
            detector.input_height = 320
            detector.input_name = detector.onnx_session.get_inputs()[0].name
            return detector
    except Exception as exc:
        log.debug("Falling back to default NudeDetector session options: %s", exc)

    return NudeDetector()


def run_nudenet_scan(
    frames: list[tuple[float, Path]],
    threshold: float = 0.45,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[FrameDetection], str]:
    """Run NudeNet ONNX detector across sampled frames."""
    detector = _build_nudenet_detector(cpu_budget())
    flagged: list[FrameDetection] = []
    total = max(1, len(frames))
    try:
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
    finally:
        del detector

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


def _pick_frames(
    frames: list[tuple[float, Path]], k: int, must_include: set[float] | None = None
) -> list[tuple[float, Path]]:
    """Up to k frames: the must-include ones (NudeNet hits) first, the rest spread evenly over the whole window."""
    if len(frames) <= k:
        return frames
    keep = [f for f in frames if must_include and f[0] in must_include]
    if len(keep) >= k:
        return [keep[round(i * (len(keep) - 1) / (k - 1))] for i in range(k)]
    rest = [f for f in frames if f not in keep]
    n, slots = len(rest), k - len(keep)
    spread = [rest[round(i * (n - 1) / (slots - 1))] for i in range(slots)] if slots > 1 else [rest[n // 2]]
    return sorted(keep + spread, key=lambda f: f[0])


def verify_window_with_vlm(
    window_frames: list[tuple[float, Path]],
    settings: Settings,
    advisory: AdvisorySummary | None = None,
    must_include: set[float] | None = None,
) -> tuple[VisualCategory, float, str] | None:
    """Send 1-4 contact sheets (up to 16 frames) to the local VLM for semantic scene verification."""
    if not settings.vlm_enabled or not window_frames:
        return None

    # Pack up to 16 frames into up to 4 2x2 contact sheets (respecting limit-mm-per-prompt image:4)
    max_sheets = min(4, settings.vlm_max_images_per_request)
    picked = _pick_frames(window_frames, max_sheets * 4, must_include)

    content: list[dict] = []
    hint = ""
    if advisory and advisory.sex_nudity_notes:
        hint = "\nIMDb Parents Guide notes for context:\n- " + "\n- ".join(advisory.sex_nudity_notes[:4])

    prompt = (
        "You are verifying a candidate movie/TV scene for a VidAngel-style family content filter.\n"
        "Each image is a 2x2 contact sheet of chronological frames labeled with timestamps.\n"
        "If ANY frame shows objectionable content, classify by the most explicit frame, even if the other "
        "frames are normal. Classify into ONE category:\n"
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

    text = _ask_vlm(content, settings)
    try:
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
        cat = VisualCategory(data["category"])
        # A benign verdict without a confidence must not count as a confident one (it trims scene edges)
        conf = float(data.get("confidence", 0.0 if cat == VisualCategory.FALSE_POSITIVE else 0.8))
        return cat, max(0.0, min(1.0, conf)), str(data.get("description", "")).strip()
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("Unreadable vision answer at %.0f s: %r (%s)", picked[0][0], (text or "")[:200], exc)
        return None


class VisionUnavailable(RuntimeError):
    """The vision model could not be reached, so the picture was not checked."""


VLM_RETRY_DELAYS_SEC = (2, 10, 30)


_vision_checked: dict[str, tuple[float, bool]] = {}


def vision_ready(settings: Settings) -> bool:
    """Whether the vision model answers a one-token request; remembered for a minute.

    A gateway lists its models even while every machine that serves them is off.
    """
    url = f"{settings.vlm_base_url.rstrip('/')}/chat/completions"
    checked, ready = _vision_checked.get(url, (0.0, False))
    if checked and time.monotonic() - checked < 60:
        return ready
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {settings.vlm_api_key}"},
            json={
                "model": settings.vlm_model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "Hi"}],
            },
            timeout=20.0,
        )
        ready = resp.status_code == 200
    except httpx.HTTPError:
        ready = False
    _vision_checked[url] = (time.monotonic(), ready)
    return ready


def _ask_vlm(content: list[dict], settings: Settings) -> str | None:
    """One vision request, retried through short outages.

    Raises VisionUnavailable when the model stays down: silence is not a clean verdict. Returns None when it
    rejects this one request.
    """
    for delay in (*VLM_RETRY_DELAYS_SEC, None):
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
            if resp.status_code in {400, 413, 422}:
                log.warning("Vision model rejected a request: %s", resp.text[:200])
                return None
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            if delay is None:
                raise VisionUnavailable(f"vision model unavailable: {exc}") from exc
            log.warning("Vision request failed (%s); retrying in %d s", exc, delay)
            time.sleep(delay)
    return None


def _verify_windows(
    windows: list[list[tuple[float, Path]]],
    settings: Settings,
    advisory: AdvisorySummary | None,
    must_include: list[set[float]] | None = None,
    on_done: Callable[[int], None] | None = None,
) -> list[tuple[VisualCategory, float, str] | None]:
    """Judge many windows, a few requests at a time, returning verdicts in window order."""
    pool = ThreadPoolExecutor(max(1, settings.vlm_parallel_requests))
    try:
        futures = [
            pool.submit(
                verify_window_with_vlm,
                w,
                settings,
                advisory=advisory,
                must_include=must_include[i] if must_include else None,
            )
            for i, w in enumerate(windows)
        ]
        verdicts = []
        for n, future in enumerate(futures, start=1):
            verdicts.append(future.result())
            if on_done:
                on_done(n)
        return verdicts
    finally:
        pool.shutdown(cancel_futures=True)


# Coarse sweep: 16 frames 3 s apart = 48 s per VLM call; refinement: 16 consecutive 1 s frames per call;
# edges: 4 s sub-windows (one 2x2 sheet) trim benign footage off each scene's first and last fine window
COARSE_STEP_SEC = 3.0
FINE_WINDOW_SEC = 16.0
EDGE_WINDOW_SEC = 4.0
MIN_SWEEP_CONFIDENCE = 0.65
# The coarse pass only nominates spans for refinement, so it trades precision for recall
MIN_COARSE_CONFIDENCE = 0.45
# Montages alternate these; adjacent windows of any of them are one scene, labelled by the most severe
INTIMATE_SEVERITY = {
    VisualCategory.SEX_EXPLICIT: 4,
    VisualCategory.EXPLICIT_NUDITY: 3,
    VisualCategory.SEX_IMPLIED: 2,
    VisualCategory.PARTIAL_NUDITY: 1,
}


@dataclass
class SceneHit:
    start_sec: float
    end_sec: float
    category: VisualCategory
    confidence: float
    description: str
    frame_path: Path


def _flagged(
    verdict: tuple[VisualCategory, float, str] | None, min_conf: float = MIN_SWEEP_CONFIDENCE
) -> bool:
    return bool(verdict and verdict[0] != VisualCategory.FALSE_POSITIVE and verdict[1] >= min_conf)


def _same_scene(a: VisualCategory, b: VisualCategory) -> bool:
    return a == b or (a in INTIMATE_SEVERITY and b in INTIMATE_SEVERITY)


def _trim_scene_edges(
    hit: SceneHit,
    frames: list[tuple[float, Path]],
    frame_step: float,
    settings: Settings,
    advisory: AdvisorySummary | None,
) -> None:
    """Drop 4 s sub-windows the VLM calls benign from the scene's first and last 16 s window.

    Only a confident false_positive verdict trims; errors and low-confidence verdicts keep the footage cut.
    """
    per_sub = max(1, round(EDGE_WINDOW_SEC / frame_step))
    scene_frames = [(ts, fp) for ts, fp in frames if hit.start_sec <= ts < hit.end_sec]
    subs = [scene_frames[i : i + per_sub] for i in range(0, len(scene_frames), per_sub)]
    edge_subs = max(1, round(FINE_WINDOW_SEC / EDGE_WINDOW_SEC))

    def benign(sub: list[tuple[float, Path]]) -> bool:
        verdict = verify_window_with_vlm(sub, settings, advisory=advisory)
        return bool(
            verdict and verdict[0] == VisualCategory.FALSE_POSITIVE and verdict[1] >= MIN_SWEEP_CONFIDENCE
        )

    # At most edge_subs - 1 per side: the fine pass confirmed each edge window, so one sub-window of it stays
    lead = 0
    while lead < min(edge_subs - 1, len(subs) - 1) and benign(subs[lead]):
        lead += 1
    trail = 0
    # The last fine window may be short (end of a span); keep one sub-window of it too
    last_window = len(scene_frames) % round(FINE_WINDOW_SEC / frame_step) or round(
        FINE_WINDOW_SEC / frame_step
    )
    trail_cap = min(edge_subs, -(-last_window // per_sub)) - 1
    while trail < min(trail_cap, len(subs) - 1 - lead) and benign(subs[-1 - trail]):
        trail += 1
    if lead:
        hit.start_sec = subs[lead][0][0]
    if trail:
        hit.end_sec = subs[-1 - trail][-1][0] + frame_step


# A model may balk at a picture now and then; more often than this in one film, it is broken
MAX_UNSEEN_WINDOWS = 5
UNSEEN_TEXT = "The scene checker could not judge this moment, so it is taken out to be safe."


def sweep_scenes_with_vlm(
    frames: list[tuple[float, Path]],
    settings: Settings,
    advisory: AdvisorySummary | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[SceneHit]:
    """Find intimate scenes NudeNet can't see: coarse 48 s VLM sweep, then re-check flagged spans in 16 s windows.

    Same-category fine windows separated by at most one benign window merge, so a montage becomes one scene.
    A fine window without a usable answer, even when asked again, is taken out unseen. Raises when there are
    many: then the model is not working.
    """
    if not frames:
        return []
    frame_step = 1.0 / settings.visual_sample_fps
    coarse = frames[:: max(1, round(COARSE_STEP_SEC / frame_step))]
    batches = [coarse[i : i + 16] for i in range(0, len(coarse), 16)]
    spans: list[tuple[float, float]] = []

    def on_coarse(n: int) -> None:
        if progress_cb:
            progress_cb(0.7 + 0.1 * n / len(batches), f"VLM scene sweep {n}/{len(batches)}")

    for batch, verdict in zip(batches, _verify_windows(batches, settings, advisory, on_done=on_coarse)):
        # No usable answer is a reason to look closer, not a clean verdict
        if verdict is None or _flagged(verdict, MIN_COARSE_CONFIDENCE):
            # Pad by one fine window each side: the scene may start/end just outside the sampled frames
            s, e = batch[0][0] - FINE_WINDOW_SEC, batch[-1][0] + COARSE_STEP_SEC + FINE_WINDOW_SEC
            if spans and s <= spans[-1][1]:
                spans[-1] = (spans[-1][0], e)
            else:
                spans.append((s, e))

    hits: list[SceneHit] = []
    unseen = 0
    per_window = max(1, round(FINE_WINDOW_SEC / frame_step))
    for span_start, span_end in spans:
        span_frames = [(ts, fp) for ts, fp in frames if span_start <= ts < span_end]
        windows = [span_frames[i : i + per_window] for i in range(0, len(span_frames), per_window)]
        for window, verdict in zip(windows, _verify_windows(windows, settings, advisory)):
            verdict = verdict or verify_window_with_vlm(window, settings, advisory)
            if verdict is None:
                unseen += 1
                if unseen > MAX_UNSEEN_WINDOWS:
                    raise VisionUnavailable("the vision model gives no usable answers")
                verdict = VisualCategory.SEX_EXPLICIT, 1.0, UNSEEN_TEXT  # The last one any rules let through
            if not _flagged(verdict):
                continue
            cat, conf, desc = verdict
            start, end = window[0][0], window[-1][0] + frame_step
            # An unseen window stays on its own, so its reason shows
            prev = hits[-1] if hits and UNSEEN_TEXT not in (hits[-1].description, desc) else None
            if prev and _same_scene(prev.category, cat) and start - prev.end_sec <= FINE_WINDOW_SEC + 1e-6:
                prev.end_sec = end
                prev.confidence = max(prev.confidence, conf)
                if INTIMATE_SEVERITY.get(cat, 0) > INTIMATE_SEVERITY.get(prev.category, 0):
                    prev.category, prev.description = cat, desc
            else:
                hits.append(SceneHit(start, end, cat, conf, desc, window[len(window) // 2][1]))
    with ThreadPoolExecutor(max(1, settings.vlm_parallel_requests)) as pool:
        list(pool.map(lambda hit: _trim_scene_edges(hit, frames, frame_step, settings, advisory), hits))
    return hits


def snap_interval_to_shots(
    start_sec: float,
    end_sec: float,
    shot_cuts: list[float],
    duration_sec: float,
    max_snap_sec: float = 3.5,
) -> tuple[float, float, bool]:
    """Snap interval start/end outward to nearby camera cuts so skips feel seamless and never expose footage."""
    if not shot_cuts:
        return max(0.0, start_sec), min(duration_sec, end_sec), False

    snapped = False
    new_start = start_sec
    prior_cuts = [c for c in shot_cuts if start_sec - max_snap_sec <= c <= start_sec]
    if prior_cuts:
        new_start = prior_cuts[-1]
        snapped = True

    new_end = end_sec
    next_cuts = [c for c in shot_cuts if end_sec <= c <= end_sec + max_snap_sec]
    if next_cuts:
        new_end = next_cuts[0]
        snapped = True

    return max(0.0, round(new_start, 3)), min(duration_sec, round(max(new_start + 0.5, new_end), 3)), snapped


def detect_visual_scenes(
    video_path: Path,
    probe: MediaProbe,
    frames: list[tuple[float, Path]],
    settings: Settings,
    media_id_safe: str,
    advisory: AdvisorySummary | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[VisualInterval], str]:
    """Run Stage 1B visual detection on sampled frames.

    Always scans: IMDb's crowd-voted "None" (or a mis-scraped one) is not proof a film is clean. Raises when
    a detector could not run, for the same reason.
    """
    if not frames:
        raise RuntimeError("no frames could be read from the video")

    detections, detector_ver = run_nudenet_scan(
        frames, threshold=settings.nudenet_threshold, progress_cb=progress_cb
    )
    clusters = cluster_frame_detections(detections, merge_gap_sec=8.0)

    # NudeNet only fires on exposed skin (and misfires on costumes/fights), so clothed, under-the-sheets
    # or montage sex scenes are found by sweeping the whole film with the VLM regardless of NudeNet.
    sweep_hits: list[SceneHit] = []
    if settings.vlm_enabled:
        sweep_hits = sweep_scenes_with_vlm(frames, settings, advisory=advisory, progress_cb=progress_cb)
        detector_ver = f"{detector_ver}+vlm-sweep"
    vlm_sweep_intervals: list[VisualInterval] = []
    for hit in sweep_hits:
        iv_id = f"v-{uuid.uuid4().hex[:8]}"
        thumb_rel = f"{media_id_safe}/{iv_id}.jpg"
        save_blurred_thumbnail(hit.frame_path, settings.thumbnails_dir / thumb_rel)
        vlm_sweep_intervals.append(
            VisualInterval(
                id=iv_id,
                start_sec=round(hit.start_sec, 3),
                end_sec=round(min(probe.duration_sec, hit.end_sec), 3),
                category=hit.category,
                confidence=round(hit.confidence, 3),
                vlm_verified=True,
                vlm_description=hit.description,
                thumbnail_path=thumb_rel,
            )
        )

    if not clusters and not vlm_sweep_intervals:
        return [], detector_ver

    if progress_cb:
        progress_cb(0.75, "Verifying candidate scenes with VLM and snapping to shot cuts")

    intervals: list[VisualInterval] = []
    # ~8 s of context each side, so one ambiguous frame isn't judged in isolation
    context = [
        [(ts, fp) for ts, fp in frames if cl[0].timestamp_sec - 9.5 <= ts <= cl[-1].timestamp_sec + 9.5]
        for cl in clusters
    ]
    verdicts = _verify_windows(
        context, settings, advisory, must_include=[{d.timestamp_sec for d in cl} for cl in clusters]
    )
    for idx, (cl, verdict) in enumerate(zip(clusters, verdicts)):
        raw_start = max(0.0, cl[0].timestamp_sec - 1.5)
        raw_end = min(probe.duration_sec, cl[-1].timestamp_sec + 1.5)
        peak_score = max(d.nudenet_score for d in cl)
        all_labels = sorted({lbl for d in cl for lbl in d.labels})
        has_exposed = any(lbl in EXPOSED_CLASSES for lbl in all_labels)

        # A hesitant "nothing here" does not clear bare skin NudeNet saw
        unsure = verdict and verdict[0] == VisualCategory.FALSE_POSITIVE and verdict[1] < MIN_SWEEP_CONFIDENCE
        if verdict and not (unsure and has_exposed):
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
    return intervals, detector_ver

"""End-to-end Stage 0 + 1A + 1B detection orchestrator producing a FilterManifest."""

from __future__ import annotations

import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from cleanflix.advisory import fetch_imdb_advisory
from cleanflix.config import Settings
from cleanflix.detect.audio import detect_audio_profanity
from cleanflix.detect.visual import detect_visual_scenes, sample_video_frames
from cleanflix.media_io import ffprobe_media, stage_source_file
from cleanflix.models import FilterManifest, MediaItem


def run_detection(
    media: MediaItem,
    settings: Settings,
    *,
    skip_visual: bool = False,
    use_whisper: bool = True,
    custom_block_words: list[str] | None = None,
    custom_allow_words: list[str] | None = None,
    local_video: Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> FilterManifest:
    """Run triage + audio + visual detection and return a versioned FilterManifest.

    Raises rather than returning a partial result, so an unchecked film is never published as clean.
    """
    settings.ensure_dirs()
    media_id_safe = hashlib.sha1(media.media_id.encode("utf-8")).hexdigest()[:16]
    work_dir = settings.work_dir / f"detect-{media_id_safe}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if local_video is None:
            if progress_cb:
                progress_cb(0.02, f"Staging {media.display_name}")
            local_video = stage_source_file(media.source_path, work_dir, settings)
        probe = ffprobe_media(local_video)
        media = media.model_copy(
            update={
                "duration_sec": probe.duration_sec,
                "file_size": probe.size_bytes,
            }
        )

        # Stage 0: IMDb Parents Guide triage
        if progress_cb:
            progress_cb(0.04, "Checking IMDb Parents Guide advisory")
        advisory = fetch_imdb_advisory(media.imdb_id)

        # Decode frames first: the video decoder and speech-to-text would not fit in shared VRAM together
        frames: list[tuple[float, Path]] = []
        if not skip_visual:
            frames = sample_video_frames(
                local_video,
                probe,
                work_dir / "frames",
                fps=settings.visual_sample_fps,
                progress_cb=(lambda f, msg: progress_cb(0.06 + f * 0.34, msg)) if progress_cb else None,
            )

        # Then listen on the GPU while NudeNet (CPU) and the vision model (remote) look at the frames
        done = {"audio": 0.0, "visual": 1.0 if skip_visual else 0.0}

        def _progress(part: str, frac: float, msg: str) -> None:
            done[part] = max(done[part], frac)
            if progress_cb:
                progress_cb(0.40 + 0.29 * sum(done.values()), msg)

        with ThreadPoolExecutor(1) as pool:
            audio = pool.submit(
                detect_audio_profanity,
                video_path=local_video,
                probe=probe,
                work_dir=work_dir,
                settings=settings,
                media_id_safe=media_id_safe,
                custom_block_words=custom_block_words,
                custom_allow_words=custom_allow_words,
                use_whisper=use_whisper,
                progress_cb=lambda f, msg: _progress("audio", f, msg),
            )

            def _visual_progress(frac: float, msg: str) -> None:
                if audio.done():
                    audio.result()  # Stop looking once listening has failed
                _progress("visual", frac, msg)

            visual_intervals, visual_ver, visual_warnings = [], "skipped", []
            if not skip_visual:
                visual_intervals, visual_ver, visual_warnings = detect_visual_scenes(
                    video_path=local_video,
                    probe=probe,
                    frames=frames,
                    settings=settings,
                    media_id_safe=media_id_safe,
                    advisory=advisory,
                    progress_cb=_visual_progress,
                )
            audio_hits, audio_ver, audio_warnings = audio.result()

        now = datetime.now(UTC)
        if progress_cb:
            progress_cb(1.0, f"Detection complete ({len(audio_hits)} audio, {len(visual_intervals)} visual)")

        return FilterManifest(
            schema_version=1,
            media=media,
            advisory=advisory,
            audio_hits=audio_hits,
            visual_intervals=visual_intervals,
            visual_scan_skipped=skip_visual,
            visual_scan_skip_reason="Skipped by request" if skip_visual else "",
            warnings=audio_warnings + visual_warnings,
            detector_versions={"audio": audio_ver, "visual": visual_ver},
            created_at=now,
            updated_at=now,
        )
    finally:
        # Clean scratch frames/wavs; keep thumbnails & preview clips in settings.data_dir
        shutil.rmtree(work_dir, ignore_errors=True)

"""End-to-end Stage 0 + 1A + 1B detection orchestrator producing a FilterManifest."""

from __future__ import annotations

import hashlib
import shutil
from datetime import UTC, datetime
from typing import Callable

from cleanflix.advisory import fetch_imdb_advisory
from cleanflix.config import Settings
from cleanflix.detect.audio import detect_audio_profanity
from cleanflix.detect.visual import detect_visual_scenes
from cleanflix.media_io import ffprobe_media, stage_source_file
from cleanflix.models import FilterManifest, MediaItem


def run_detection(
    media: MediaItem,
    settings: Settings,
    *,
    skip_visual: bool = False,
    force_visual: bool = False,
    use_whisper: bool = True,
    custom_block_words: list[str] | None = None,
    custom_allow_words: list[str] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> FilterManifest:
    """Run triage + audio + visual detection and return a versioned FilterManifest."""
    settings.ensure_dirs()
    media_id_safe = hashlib.sha1(media.media_id.encode("utf-8")).hexdigest()[:16]
    work_dir = settings.work_dir / f"detect-{media_id_safe}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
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
            progress_cb(0.06, "Checking IMDb Parents Guide advisory")
        advisory = fetch_imdb_advisory(media.imdb_id)

        # Stage 1A: Audio profanity detection
        def _audio_cb(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.08 + frac * 0.42, msg)

        audio_hits, audio_ver = detect_audio_profanity(
            video_path=local_video,
            probe=probe,
            work_dir=work_dir,
            settings=settings,
            media_id_safe=media_id_safe,
            custom_block_words=custom_block_words,
            custom_allow_words=custom_allow_words,
            use_whisper=use_whisper,
            progress_cb=_audio_cb,
        )

        # Stage 1B: Visual nudity / sex scene detection
        visual_intervals = []
        visual_skipped = skip_visual
        skip_reason = "Skipped by request" if skip_visual else ""
        visual_ver = "skipped"

        if not skip_visual:

            def _vis_cb(frac: float, msg: str) -> None:
                if progress_cb:
                    progress_cb(0.50 + frac * 0.48, msg)

            visual_intervals, visual_skipped, skip_reason, visual_ver = detect_visual_scenes(
                video_path=local_video,
                probe=probe,
                work_dir=work_dir,
                settings=settings,
                media_id_safe=media_id_safe,
                advisory=advisory,
                force_scan=force_visual,
                progress_cb=_vis_cb,
            )

        now = datetime.now(UTC)
        if progress_cb:
            progress_cb(1.0, f"Detection complete ({len(audio_hits)} audio, {len(visual_intervals)} visual)")

        return FilterManifest(
            schema_version=1,
            media=media,
            advisory=advisory,
            audio_hits=audio_hits,
            visual_intervals=visual_intervals,
            visual_scan_skipped=visual_skipped,
            visual_scan_skip_reason=skip_reason,
            detector_versions={"audio": audio_ver, "visual": visual_ver},
            created_at=now,
            updated_at=now,
        )
    finally:
        # Clean scratch frames/wavs; keep thumbnails & preview clips in settings.data_dir
        shutil.rmtree(work_dir, ignore_errors=True)

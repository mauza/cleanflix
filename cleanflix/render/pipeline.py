"""End-to-end Stage 3 render & Plex publish pipeline (Movies Editions + Clean TV)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Callable

from cleanflix.config import Settings
from cleanflix.detect.audio import extract_subtitle_cues
from cleanflix.media_io import (
    compute_clean_output_path,
    ffprobe_media,
    publish_clean_file,
    stage_source_file,
)
from cleanflix.models import FilterManifest, FilterProfile, RenderPlan
from cleanflix.plex_client import PlexClient
from cleanflix.render.audio import render_clean_audio
from cleanflix.render.plan import compile_render_plan
from cleanflix.render.subtitles import transform_subtitles, write_srt_file
from cleanflix.render.video import render_cut_video


def run_render(
    manifest: FilterManifest,
    profile: FilterProfile,
    settings: Settings,
    *,
    output_path: str | Path | None = None,
    publish_to_plex: bool = False,
    local_video: Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[str, RenderPlan, list[str]]:
    """Render a clean MKV from a FilterManifest + FilterProfile and optionally publish to Plex.

    Returns (output path, plan, warnings).
    """
    settings.ensure_dirs()
    media = manifest.media
    media_id_safe = hashlib.sha1(media.media_id.encode("utf-8")).hexdigest()[:16]
    work_dir = settings.work_dir / f"render-{media_id_safe}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if local_video is None:
            if progress_cb:
                progress_cb(0.03, f"Staging source for {media.display_name}")
            local_video = stage_source_file(media.source_path, work_dir, settings)
        probe = ffprobe_media(local_video)
        if not manifest.media.duration_sec:
            manifest = manifest.model_copy(
                update={"media": manifest.media.model_copy(update={"duration_sec": probe.duration_sec})}
            )

        plan = compile_render_plan(manifest, profile)

        # 1. Subtitles (extract -> scrub profanity -> shift timestamps across skips)
        clean_srt_path: Path | None = None
        cues = extract_subtitle_cues(local_video, probe, work_dir)
        if cues:
            muted_ids = {i for w in plan.mute_windows for i in w.source_ids}
            cleaned_cues = transform_subtitles(
                cues,
                plan.skip_intervals,
                profile,
                muted=[h for h in manifest.audio_hits if h.id in muted_ids],
                kept=[h for h in manifest.audio_hits if h.id not in muted_ids],
            )
            clean_srt_path = write_srt_file(cleaned_cues, work_dir / "clean.en.srt")

        # 2. Audio (vocal-only / center-channel / cosine-faded profanity muting)
        def _audio_cb(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.08 + frac * 0.42, msg)

        clean_audio_path = work_dir / "clean_audio.mka"
        clean_audio_path, audio_info, warnings = render_clean_audio(
            video_path=local_video,
            probe=probe,
            mute_windows=plan.mute_windows,
            out_audio_path=clean_audio_path,
            work_dir=work_dir,
            settings=settings,
            fade_ms=profile.mute_fade_ms,
            clips_dir=settings.clips_dir / media_id_safe,
            progress_cb=_audio_cb,
        )

        # 3. Video (stream-copy if 0 skips, else smartcut / FFmpeg crossfade cut)
        def _video_cb(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.50 + frac * 0.35, msg)

        local_out_mkv = work_dir / "clean_output.mkv"
        render_cut_video(
            video_path=local_video,
            probe=probe,
            clean_audio_path=clean_audio_path,
            audio_info=audio_info,
            plan=plan,
            out_mkv=local_out_mkv,
            work_dir=work_dir,
            clean_srt_path=clean_srt_path,
            audio_crossfade_ms=profile.audio_crossfade_ms,
            progress_cb=_video_cb,
        )

        # 4. Publish atomically to target location (local path or remote Movies-Clean / TV-Clean)
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_out_mkv, out_p)
            if clean_srt_path and clean_srt_path.exists():
                shutil.copy2(clean_srt_path, out_p.with_suffix(".en.srt"))
            final_path = str(out_p)
        else:
            dest_path = compute_clean_output_path(media, settings)
            if progress_cb:
                progress_cb(0.88, f"Publishing clean file to {dest_path}")
            final_path = publish_clean_file(
                local_out_mkv, dest_path, settings, local_clean_srt=clean_srt_path
            )

            if publish_to_plex:
                plex = PlexClient(settings)
                if plex.configured:
                    if progress_cb:
                        progress_cb(0.95, "Waiting for Plex to show it")
                    if not plex.scan_and_wait(media.kind, final_path):
                        warnings.append("Plex has not picked up the new file yet. Scan the library in Plex.")

        if progress_cb:
            progress_cb(
                1.0,
                f"Done: muted {plan.total_muted_count} word(s), skipped {len(plan.skip_intervals)} scene(s) ({plan.total_removed_sec:.1f}s)",
            )
        return final_path, plan, warnings
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

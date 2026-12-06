"""Background GPU-aware job queue worker for CleanFlix."""

from __future__ import annotations

import logging
import threading

from cleanflix.config import Settings
from cleanflix.db import CleanFlixDB
from cleanflix.detect.pipeline import run_detection
from cleanflix.gpu_guard import check_gpu_guard
from cleanflix.models import FilterProfile, JobStatus, JobType, MediaItem
from cleanflix.render.pipeline import run_render

log = logging.getLogger(__name__)


class CleanFlixWorker:
    """Single-writer background worker respecting GPU VRAM headroom and overnight windows."""

    def __init__(self, db: CleanFlixDB, settings: Settings, poll_interval_sec: float = 4.0) -> None:
        self.db = db
        self.settings = settings
        self.poll_interval_sec = poll_interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        # This is the only worker, so anything still marked active was orphaned by the last process
        requeued, failed = self.db.requeue_interrupted_jobs()
        if requeued:
            log.warning("Requeued %d jobs interrupted by a restart: %s", len(requeued), ", ".join(requeued))
        if failed:
            log.error("Failed %d jobs interrupted by too many restarts: %s", len(failed), ", ".join(failed))
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cleanflix-worker", daemon=True)
        self._thread.start()
        log.info("CleanFlix background worker started")

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ran = self.process_one()
                if not ran:
                    self._stop.wait(self.poll_interval_sec)
            except Exception as exc:
                log.exception("Worker loop error: %s", exc)
                self._stop.wait(self.poll_interval_sec)

    def process_one(self) -> bool:
        claimed = self.db.claim_next_queued_job()
        if claimed is None:
            return False

        job, payload = claimed
        needs_gpu = job.job_type in {JobType.FULL, JobType.DETECT_ONLY}
        if needs_gpu:
            gpu = check_gpu_guard(self.settings, force_now=job.force_now)
            if not gpu.in_schedule_window:
                self.db.update_job(job.id, status=JobStatus.WAITING_GPU, stage_message=gpu.reason)
                return False
            # If GPU exists but VRAM is momentarily tight, wait unless CPU fallback is explicitly configured
            if gpu.available and not gpu.can_run_cuda and self.settings.whisper_device != "cpu":
                self.db.update_job(job.id, status=JobStatus.WAITING_GPU, stage_message=gpu.reason)
                return False

        profile = self.db.get_profile(job.profile_id) or FilterProfile()
        media_raw = payload.get("media")
        media = MediaItem.model_validate(media_raw) if media_raw else None

        try:
            manifest = self.db.get_manifest(job.media_id)

            if job.job_type in {JobType.FULL, JobType.DETECT_ONLY}:
                if media is None:
                    if manifest is None:
                        raise ValueError("Job has no media payload and no existing manifest")
                    media = manifest.media
                self.db.update_job(
                    job.id, status=JobStatus.DETECTING, progress=0.02, stage_message="Starting detection"
                )

                def _det_cb(frac: float, msg: str) -> None:
                    scale = 0.65 if job.job_type == JobType.FULL else 1.0
                    self.db.update_job(job.id, progress=frac * scale, stage_message=msg)

                manifest = run_detection(
                    media,
                    self.settings,
                    skip_visual=bool(payload.get("skip_visual", False)),
                    force_visual=bool(payload.get("force_visual", False)),
                    custom_block_words=profile.custom_block_words,
                    custom_allow_words=profile.custom_allow_words,
                    progress_cb=_det_cb,
                )
                self.db.save_manifest(manifest)

            if job.job_type in {JobType.FULL, JobType.RENDER_ONLY}:
                if manifest is None:
                    raise ValueError(f"Cannot render {job.media_id}: no FilterManifest exists yet")
                self.db.update_job(
                    job.id, status=JobStatus.RENDERING, progress=0.68, stage_message="Starting render"
                )

                def _ren_cb(frac: float, msg: str) -> None:
                    base = 0.68 if job.job_type == JobType.FULL else 0.0
                    span = 0.32 if job.job_type == JobType.FULL else 1.0
                    status = JobStatus.PUBLISHING if frac >= 0.85 else JobStatus.RENDERING
                    self.db.update_job(job.id, status=status, progress=base + frac * span, stage_message=msg)

                out_path, plan = run_render(
                    manifest,
                    profile,
                    self.settings,
                    publish_to_plex=bool(payload.get("publish_to_plex", True)),
                    progress_cb=_ren_cb,
                )
                self.db.mark_clean_output(job.media_id, out_path)
                self.db.update_job(
                    job.id,
                    status=JobStatus.COMPLETED,
                    progress=1.0,
                    stage_message=(
                        f"Published: muted {plan.total_muted_count} word(s), "
                        f"skipped {len(plan.skip_intervals)} scene(s) ({plan.total_removed_sec:.1f}s)"
                    ),
                    output_path=out_path,
                )
            else:
                self.db.update_job(
                    job.id,
                    status=JobStatus.COMPLETED,
                    progress=1.0,
                    stage_message=(
                        f"Manifest ready ({len(manifest.audio_hits)} audio, "
                        f"{len(manifest.visual_intervals)} visual)"
                        if manifest
                        else "Done"
                    ),
                )
            return True
        except Exception as exc:
            log.exception("Job %s failed: %s", job.id, exc)
            self.db.update_job(
                job.id,
                status=JobStatus.FAILED,
                error=str(exc),
                stage_message=f"Failed: {exc}",
            )
            return True

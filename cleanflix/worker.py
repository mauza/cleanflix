"""Background GPU-aware job queue worker for CleanFlix."""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
from pathlib import Path

from cleanflix.config import Settings
from cleanflix.db import CleanFlixDB
from cleanflix.detect.pipeline import run_detection
from cleanflix.detect.visual import vision_ready
from cleanflix.gpu_guard import check_gpu_guard
from cleanflix.media_io import stage_source_file
from cleanflix.models import JobRecord, JobStage, JobStatus, JobType, MediaItem, RenderPlan
from cleanflix.render.pipeline import run_render

log = logging.getLogger(__name__)

FAILURE_TEXT = {
    None: "This could not start.",
    JobStage.COPY: "Could not copy the film from the media server, so nothing was published.",
    JobStage.CHECK: "Could not finish checking the picture and sound, so nothing was published.",
    JobStage.MAKE: "Could not make the clean copy, so nothing was published.",
    JobStage.SEND: "Could not send the clean copy to the media server.",
}


class JobCancelled(BaseException):  # Not an error: fallbacks must not catch it and carry on
    """The user cancelled the running job."""


def _count(n: int, noun: str) -> str:
    return f"{n or 'No'} {noun}{'' if n == 1 else 's'}"


def summarize(plan: RenderPlan) -> str:
    """'2 words muted. No scenes removed.'"""
    scenes = _count(len(plan.skip_intervals), "scene")
    seconds = f" ({round(plan.total_removed_sec)} s)" if plan.skip_intervals else ""
    return f"{_count(plan.total_muted_count, 'word')} muted. {scenes} removed{seconds}."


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
        self._clear_orphaned_scratch()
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

    def _source_dir(self, media_id: str) -> Path:
        digest = hashlib.sha1(media_id.encode("utf-8")).hexdigest()[:16]
        return self.settings.work_dir / f"source-{digest}"

    def _clear_orphaned_scratch(self) -> None:
        """Remove what a killed process left, except sources that requeued jobs will pick up again."""
        keep = {self._source_dir(job.media_id) for job, _ in self.db.queued_jobs()}
        for pattern in ("source-*", "detect-*", "render-*"):
            for path in self.settings.work_dir.glob(pattern):
                if path not in keep:
                    shutil.rmtree(path, ignore_errors=True)

    def _blocked_reason(self, job: JobRecord, payload: dict) -> str | None:
        """Why a job cannot start now. Making a copy from an existing scan needs no GPU."""
        if job.job_type == JobType.RENDER_ONLY:
            return None
        gpu = check_gpu_guard(self.settings, force_now=job.force_now)
        if not gpu.in_schedule_window:
            return gpu.reason
        # If GPU exists but VRAM is momentarily tight, wait unless CPU fallback is explicitly configured
        if gpu.available and not gpu.can_run_cuda and self.settings.whisper_device != "cpu":
            return gpu.reason
        if self.settings.vlm_enabled and not payload.get("skip_visual") and not vision_ready(self.settings):
            return "Waiting for the scene checker, which is offline. This starts by itself when it is back."
        return None

    def process_one(self) -> bool:
        for job, payload in self.db.queued_jobs():
            reason = self._blocked_reason(job, payload)
            if reason is None:
                self._run(job, payload)
                return True
            self.db.update_job(job.id, status=JobStatus.WAITING_GPU, stage_message=reason)
        return False

    def _run(self, job: JobRecord, payload: dict) -> None:
        stage: JobStage | None = None

        def update(**fields) -> None:
            if not self.db.update_job(job.id, **fields):
                raise JobCancelled

        def enter(new: JobStage, status: JobStatus, progress: float) -> None:
            nonlocal stage
            if new != stage:
                stage = new
                update(stage=new, status=status, progress=progress, stage_message="")

        full = job.job_type == JobType.FULL
        source_dir = self._source_dir(job.media_id)
        try:
            profile = self.db.profile_or_default(job.profile_id)
            manifest = self.db.get_manifest(job.media_id)
            media = MediaItem.model_validate(payload["media"]) if payload.get("media") else None
            media = media or (manifest.media if manifest else None)
            if media is None:
                raise ValueError("Job has no media payload and no existing manifest")

            # One copy of the source serves both the check and the render
            enter(JobStage.COPY, JobStatus.DETECTING if full else JobStatus.RENDERING, 0.01)
            local_video = stage_source_file(media.source_path, source_dir, self.settings)

            if job.job_type in {JobType.FULL, JobType.DETECT_ONLY}:
                enter(JobStage.CHECK, JobStatus.DETECTING, 0.05)
                manifest = self.db.save_new_scan(
                    run_detection(
                        media,
                        self.settings,
                        skip_visual=bool(payload.get("skip_visual", False)),
                        custom_block_words=profile.custom_block_words,
                        custom_allow_words=profile.custom_allow_words,
                        local_video=local_video,
                        progress_cb=lambda frac, msg: update(
                            progress=0.05 + frac * (0.6 if full else 0.95), stage_message=msg
                        ),
                    )
                )
                if job.job_type == JobType.DETECT_ONLY:
                    found = f"{_count(len(manifest.audio_hits), 'word')} and "
                    found += f"{_count(len(manifest.visual_intervals), 'scene').lower()} found."
                    update(status=JobStatus.COMPLETED, progress=1.0, stage_message=found)
                    return

            if manifest is None:
                raise ValueError(f"Cannot render {job.media_id}: no FilterManifest exists yet")

            def on_render(frac: float, msg: str) -> None:
                if frac >= 0.85:
                    enter(JobStage.SEND, JobStatus.PUBLISHING, 0.9)
                update(progress=0.65 + frac * 0.35 if full else 0.05 + frac * 0.95, stage_message=msg)

            enter(JobStage.MAKE, JobStatus.RENDERING, 0.65 if full else 0.05)
            out_path, plan, warnings = run_render(
                manifest,
                profile,
                self.settings,
                publish_to_plex=bool(payload.get("publish_to_plex", True)),
                local_video=local_video,
                progress_cb=on_render,
            )
            self.db.mark_clean_output(job.media_id, out_path, plan)
            update(
                status=JobStatus.COMPLETED,
                progress=1.0,
                stage_message=" ".join([summarize(plan), *warnings]),
                output_path=out_path,
            )
        except JobCancelled:
            log.info("Job %s cancelled", job.id)
        except Exception as exc:
            log.exception("Job %s failed: %s", job.id, exc)
            self.db.update_job(
                job.id, status=JobStatus.FAILED, error=str(exc), stage_message=FAILURE_TEXT[stage]
            )
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

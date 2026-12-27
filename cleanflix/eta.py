"""Remaining-time estimates for jobs, from how long each stage took on earlier films."""

from __future__ import annotations

from datetime import UTC, datetime
from statistics import median

from cleanflix.db import CleanFlixDB
from cleanflix.models import JobRecord, JobStage, JobStatus, JobType, MediaItem

# Seconds per byte (copy, send) or per second of film (check, make) until enough jobs have finished
DEFAULT_RATES = {
    JobStage.COPY: 1 / 160e6,
    JobStage.CHECK: 0.07,
    JobStage.MAKE: 0.02,
    JobStage.SEND: 1 / 80e6,
}
RUNNING = {JobStatus.DETECTING, JobStatus.RENDERING, JobStatus.PUBLISHING}


def _amount(stage: JobStage, payload: dict) -> float:
    """What a stage's time scales with: file size, or running time."""
    media = payload.get("media") or {}
    by_size = stage in {JobStage.COPY, JobStage.SEND}
    return float((media.get("file_size") if by_size else media.get("duration_sec")) or 0.0)


def _rates(db: CleanFlixDB) -> dict[JobStage, float]:
    seen: dict[JobStage, list[float]] = {stage: [] for stage in JobStage}
    for job, payload in db.recent_stage_runs():
        starts = list(job.stage_started.items())
        ends = [started for _, started in starts[1:]] + [job.finished_at]
        for (stage, started), end in zip(starts, ends):
            if end and _amount(stage, payload):
                seen[stage].append((end - started).total_seconds() / _amount(stage, payload))
    return {stage: median(r) if len(r) >= 3 else DEFAULT_RATES[stage] for stage, r in seen.items()}


def _remaining(job: JobRecord, payload: dict, rates: dict[JobStage, float]) -> float:
    stages = [s for s in JobStage if s != JobStage.CHECK or job.job_type != JobType.RENDER_ONLY]
    total = 0.0
    for i, stage in enumerate(stages):
        if any(later in job.stage_started for later in stages[i + 1 :]):
            continue
        needs = rates[stage] * _amount(stage, payload)
        if stage in job.stage_started:
            needs = max(0.0, needs - (datetime.now(UTC) - job.stage_started[stage]).total_seconds())
        total += needs
    return total


def estimate(db: CleanFlixDB, media: MediaItem, job_type: JobType) -> float:
    """Seconds a new job for this film would take, not counting the queue."""
    job = JobRecord(id="", media_id=media.media_id, media_kind=media.kind, display_name="", job_type=job_type)
    return round(_remaining(job, {"media": media.model_dump(mode="json")}, _rates(db)))


def with_eta(db: CleanFlixDB, jobs: list[JobRecord]) -> list[JobRecord]:
    """Fill in eta_sec for running and queued jobs; a queued job also waits for everything ahead of it."""
    running = [db.get_job(j.id) for j in db.list_jobs() if j.status in RUNNING]
    waiting = [*[r for r in running if r], *db.queued_jobs()]
    if not waiting:
        return jobs
    rates = _rates(db)
    eta: dict[str, float] = {}
    ahead = 0.0
    for job, payload in waiting:
        ahead += _remaining(job, payload, rates)
        eta[job.id] = round(ahead)
    return [j.model_copy(update={"eta_sec": eta.get(j.id)}) for j in jobs]

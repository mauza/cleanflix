"""SQLite WAL state store for CleanFlix (profiles, manifests, overrides, and jobs).

Always keep cleanflix.db on local disk (or a node-local volume) — never on NFS.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

from cleanflix.models import (
    FilterManifest,
    FilterProfile,
    JobRecord,
    JobStage,
    JobStatus,
    JobType,
    MediaKind,
    RenderPlan,
    UserOverride,
)
from cleanflix.render.plan import compile_render_plan

# Requeues allowed after a job was interrupted by a restart; the next interruption fails it
MAX_INTERRUPTIONS = 2


def _carry_overrides(old: FilterManifest, new: FilterManifest) -> None:
    """Point the user's decisions at the same words and scenes in a new scan, whose ids all differ."""
    targets: dict[str, str] = {}
    for hit in old.audio_hits:
        near = [
            (abs(h.start_sec - hit.start_sec), h.id)
            for h in new.audio_hits
            if h.matched_term == hit.matched_term and abs(h.start_sec - hit.start_sec) <= 1.5
        ]
        if near:
            targets[hit.id] = min(near)[1]
    # Several detections often cover one moment, so each new scene looks up the decision on the old one it
    # overlaps most. A Keep needs half of the new scene: the rest is footage the user never saw.
    decided = {ov.target_id: ov for ov in old.overrides}
    scenes: list[UserOverride] = []
    for v in new.visual_intervals:
        overlap, was = max(
            (
                (min(v.end_sec, s.end_sec) - max(v.start_sec, s.start_sec), i)
                for i, s in enumerate(old.visual_intervals)
                if s.id in decided
            ),
            default=(0.0, 0),
        )
        if overlap <= 0:
            continue
        seen = old.visual_intervals[was]
        ov = decided[seen.id]
        if ov.force_action == "keep" and overlap < 0.5 * (v.end_sec - v.start_sec) - 0.01:
            continue
        carried = ov.model_copy(update={"target_id": v.id})
        # An adjusted edge does not hold when the scene now reaches past both it and what the user saw
        if ov.start_sec is not None and v.start_sec < min(seen.start_sec - 1.0, ov.start_sec):
            carried.start_sec = None
        if ov.end_sec is not None and v.end_sec > max(seen.end_sec + 1.0, ov.end_sec):
            carried.end_sec = None
        scenes.append(carried)
        targets[seen.id] = v.id
    # Something the user asked to filter stays filtered even if the new scan no longer finds it
    forced = {ov.target_id for ov in old.overrides if ov.force_action == "filter"} - targets.keys()
    new.audio_hits += [h for h in old.audio_hits if h.id in forced]
    new.visual_intervals += [v for v in old.visual_intervals if v.id in forced]
    new.audio_hits.sort(key=lambda h: h.start_sec)
    new.visual_intervals.sort(key=lambda v: v.start_sec)
    targets |= {i: i for i in forced}
    new.overrides = [
        ov.model_copy(update={"target_id": targets[ov.target_id]})
        for ov in old.overrides
        if ov.target_id in targets and (ov.target_type == "audio" or ov.target_id in forced)
    ] + scenes


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    data_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manifests (
    media_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    display_name TEXT NOT NULL,
    source_path TEXT NOT NULL,
    clean_output_path TEXT,
    audio_hit_count INTEGER NOT NULL DEFAULT 0,
    visual_interval_count INTEGER NOT NULL DEFAULT 0,
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    media_kind TEXT NOT NULL,
    display_name TEXT NOT NULL,
    job_type TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    stage_message TEXT NOT NULL DEFAULT '',
    error TEXT,
    output_path TEXT,
    force_now INTEGER NOT NULL DEFAULT 0,
    interruptions INTEGER NOT NULL DEFAULT 0,
    stage_started_json TEXT NOT NULL DEFAULT '{}',
    finished_at TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_logins (
    hash TEXT PRIMARY KEY,
    pin_id INTEGER NOT NULL,
    code TEXT NOT NULL,
    expires REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    user_name TEXT NOT NULL,
    user_avatar TEXT NOT NULL DEFAULT '',
    expires REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_manifests_kind ON manifests(kind, updated_at DESC);
"""


class CleanFlixDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            job_columns = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
            if "interruptions" not in job_columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN interruptions INTEGER NOT NULL DEFAULT 0")
            if "finished_at" not in job_columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN stage_started_json TEXT NOT NULL DEFAULT '{}'")
                conn.execute("ALTER TABLE jobs ADD COLUMN finished_at TEXT")
        # Ensure default profile exists
        default = self.get_profile("default")
        if default is None:
            self.save_profile(FilterProfile())
        elif (default.mute_pad_before_ms, default.mute_pad_after_ms) == (40, 60):
            # Migrate the untouched pre-0.3.2 pads, which were too tight and leaked word onsets/tails
            fresh = FilterProfile()
            default.mute_pad_before_ms = fresh.mute_pad_before_ms
            default.mute_pad_after_ms = fresh.mute_pad_after_ms
            self.save_profile(default)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- Profiles ----

    def list_profiles(self) -> list[FilterProfile]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT data_json FROM profiles ORDER BY id = 'default' DESC, name ASC"
            ).fetchall()
        return [FilterProfile.model_validate_json(r["data_json"]) for r in rows]

    def get_profile(self, profile_id: str) -> FilterProfile | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data_json FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        return FilterProfile.model_validate_json(row["data_json"]) if row else None

    def profile_or_default(self, profile_id: str) -> FilterProfile:
        return self.get_profile(profile_id) or self.get_profile("default") or FilterProfile()

    def save_profile(self, profile: FilterProfile) -> FilterProfile:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO profiles (id, name, data_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (profile.id, profile.name, profile.model_dump_json(), now),
            )
        return profile

    def delete_profile(self, profile_id: str) -> bool:
        if profile_id == "default":
            raise ValueError("Cannot delete the default profile")
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
        return cur.rowcount > 0

    # ---- Manifests ----

    def save_manifest(self, manifest: FilterManifest) -> FilterManifest:
        now = datetime.now(UTC)
        manifest.updated_at = now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO manifests (
                    media_id, kind, display_name, source_path, clean_output_path,
                    audio_hit_count, visual_interval_count, data_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_id) DO UPDATE SET
                    kind = excluded.kind,
                    display_name = excluded.display_name,
                    source_path = excluded.source_path,
                    clean_output_path = COALESCE(excluded.clean_output_path, manifests.clean_output_path),
                    audio_hit_count = excluded.audio_hit_count,
                    visual_interval_count = excluded.visual_interval_count,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    manifest.media.media_id,
                    manifest.media.kind.value,
                    manifest.media.display_name,
                    manifest.media.source_path,
                    manifest.media.clean_output_path,
                    len(manifest.audio_hits),
                    len(manifest.visual_intervals),
                    manifest.model_dump_json(),
                    manifest.created_at.isoformat(),
                    now.isoformat(),
                ),
            )
        return manifest

    def save_new_scan(self, manifest: FilterManifest) -> FilterManifest:
        """Save a fresh scan, keeping the user's earlier Keep/Mute/Remove decisions."""
        existing = self.get_manifest(manifest.media.media_id)
        if existing:
            _carry_overrides(existing, manifest)
        return self.save_manifest(manifest)

    def get_manifest(self, media_id: str) -> FilterManifest | None:
        with self._connect() as conn:
            row = conn.execute("SELECT data_json FROM manifests WHERE media_id = ?", (media_id,)).fetchone()
        return FilterManifest.model_validate_json(row["data_json"]) if row else None

    def list_manifests(self, kind: MediaKind | None = None) -> list[dict]:
        query = (
            "SELECT media_id, kind, display_name, source_path, clean_output_path, "
            "audio_hit_count, visual_interval_count, created_at, updated_at FROM manifests"
        )
        params: tuple = ()
        if kind is not None:
            query += " WHERE kind = ?"
            params = (kind.value,)
        query += " ORDER BY updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def update_overrides(
        self, media_id: str, overrides: list[UserOverride], scanned_at: datetime
    ) -> FilterManifest:
        """Save the user's decisions on the scan made at scanned_at; they do not fit a later one."""
        manifest = self.get_manifest(media_id)
        if manifest is None:
            raise KeyError(f"Manifest not found: {media_id}")
        if manifest.created_at != scanned_at:
            raise ValueError("This was checked again in the meantime. Look at the new list and try again.")
        if manifest.published is None and manifest.media.clean_output_path:
            # A copy from before this was recorded: what the rules gave until now is the best guess of it
            manifest.published = compile_render_plan(manifest, self.profile_or_default("default"))
        manifest.overrides = overrides
        return self.save_manifest(manifest)

    def mark_clean_output(self, media_id: str, clean_output_path: str, plan: RenderPlan) -> None:
        manifest = self.get_manifest(media_id)
        if manifest is None:
            return
        manifest.media.clean_output_path = clean_output_path
        manifest.published = plan
        self.save_manifest(manifest)

    def invalidate_by_source_path(self, source_path: str) -> int:
        """Delete stale manifests when Radarr/Sonarr replaces a source file."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM manifests WHERE source_path = ?", (source_path,))
        return cur.rowcount

    # ---- Jobs ----

    def create_job(self, job: JobRecord, payload: dict | None = None) -> JobRecord:
        """Queue a job, or return the one already queued or scanning that will do the same work.

        A running render does not count: it may have started before the decisions this one should apply.
        """
        with self._connect() as conn:
            same = conn.execute(
                "SELECT * FROM jobs WHERE media_id = ? AND job_type = ? AND (status IN ('queued', 'waiting_gpu') "
                "OR (status IN ('detecting', 'rendering', 'publishing') AND job_type != 'render_only'))",
                (job.media_id, job.job_type.value),
            ).fetchone()
            if same:
                return self._row_to_job(same)
            conn.execute(
                """
                INSERT INTO jobs (
                    id, media_id, media_kind, display_name, job_type, profile_id,
                    status, progress, stage_message, error, output_path, force_now,
                    payload_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.media_id,
                    job.media_kind.value,
                    job.display_name,
                    job.job_type.value,
                    job.profile_id,
                    job.status.value,
                    job.progress,
                    job.stage_message,
                    job.error,
                    job.output_path,
                    1 if job.force_now else 0,
                    json.dumps(payload or {}),
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                ),
            )
        return job

    def _row_to_job(self, r: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=r["id"],
            media_id=r["media_id"],
            media_kind=MediaKind(r["media_kind"]),
            display_name=r["display_name"],
            job_type=JobType(r["job_type"]),
            profile_id=r["profile_id"],
            status=JobStatus(r["status"]),
            progress=float(r["progress"]),
            stage_message=r["stage_message"],
            error=r["error"],
            output_path=r["output_path"],
            force_now=bool(r["force_now"]),
            stage_started=json.loads(r["stage_started_json"]),
            finished_at=r["finished_at"],
            thumb_path=(json.loads(r["payload_json"] or "{}").get("media") or {}).get("thumb_path"),
            created_at=datetime.fromisoformat(r["created_at"]),
            updated_at=datetime.fromisoformat(r["updated_at"]),
        )

    def list_jobs(self, limit: int = 100) -> list[JobRecord]:
        """Running jobs, then waiting ones, then finished ones, each newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                ORDER BY CASE
                    WHEN status IN ('detecting', 'rendering', 'publishing') THEN 0
                    WHEN status IN ('queued', 'waiting_gpu') THEN 1
                    ELSE 2
                END, created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_job(self, job_id: str) -> tuple[JobRecord, dict] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        return self._row_to_job(row), json.loads(row["payload_json"] or "{}")

    def queued_jobs(self) -> list[tuple[JobRecord, dict]]:
        """Jobs waiting to run, in the order they should."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('queued', 'waiting_gpu')
                ORDER BY force_now DESC, created_at ASC
                """
            ).fetchall()
        return [(self._row_to_job(r), json.loads(r["payload_json"] or "{}")) for r in rows]

    def recent_stage_runs(self, limit: int = 20) -> list[tuple[JobRecord, dict]]:
        """Finished jobs with stage times, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'completed' AND stage_started_json != '{}' "
                "ORDER BY finished_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [(self._row_to_job(r), json.loads(r["payload_json"] or "{}")) for r in rows]

    def requeue_interrupted_jobs(self) -> tuple[list[str], list[str]]:
        """Requeue jobs a previous process was running when it died (pod restart, deploy, OOM).

        A job that keeps taking the process down with it (an encode outgrowing the memory limit)
        fails after MAX_INTERRUPTIONS requeues instead of looping forever. A full job that died
        while rendering resumes at the render: its manifest was saved before rendering started.
        Returns (requeued ids, failed ids).
        """
        now = datetime.now(UTC).isoformat()
        requeued: list[str] = []
        failed: list[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, job_type, status, interruptions FROM jobs "
                "WHERE status IN ('detecting', 'rendering', 'publishing')"
            ).fetchall()
            for r in rows:
                interruptions = r["interruptions"] + 1
                if interruptions > MAX_INTERRUPTIONS:
                    msg = f"Interrupted by {interruptions} restarts, most likely out of memory; not retrying"
                    conn.execute(
                        "UPDATE jobs SET status = 'failed', interruptions = ?, error = ?, stage_message = ?, "
                        "updated_at = ? WHERE id = ?",
                        (interruptions, msg, f"Failed: {msg}", now, r["id"]),
                    )
                    failed.append(r["id"])
                    continue
                job_type = r["job_type"]
                if job_type == JobType.FULL and r["status"] in (JobStatus.RENDERING, JobStatus.PUBLISHING):
                    job_type = JobType.RENDER_ONLY.value
                conn.execute(
                    "UPDATE jobs SET status = 'queued', job_type = ?, interruptions = ?, progress = 0, stage_started_json = '{}', "
                    "stage_message = 'Requeued after restart', updated_at = ? WHERE id = ?",
                    (job_type, interruptions, now, r["id"]),
                )
                requeued.append(r["id"])
        return requeued, failed

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: float | None = None,
        stage_message: str | None = None,
        error: str | None = None,
        output_path: str | None = None,
        stage: JobStage | None = None,
    ) -> bool:
        """Update a job; False when it was cancelled meanwhile, which nothing may overwrite."""
        now = datetime.now(UTC).isoformat()
        fields: list[str] = ["updated_at = ?"]
        values: list[object] = [now]
        if status is not None:
            fields.append("status = ?")
            values.append(status.value)
            if status in {JobStatus.COMPLETED, JobStatus.FAILED}:
                fields.append("finished_at = ?")
                values.append(now)
        if stage is not None:
            fields.append(f"stage_started_json = json_set(stage_started_json, '$.{stage.value}', ?)")
            values.append(now)
        if progress is not None:
            fields.append("progress = ?")
            values.append(round(max(0.0, min(1.0, progress)), 4))
        if stage_message is not None:
            fields.append("stage_message = ?")
            values.append(stage_message)
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        if output_path is not None:
            fields.append("output_path = ?")
            values.append(output_path)
        values.append(job_id)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE id = ? AND status != 'cancelled'", values
            )
        return cur.rowcount > 0

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a job that is waiting or working; the worker stops at its next progress update.

        Not while it writes to the media server: by then the clean copy is finished.
        """
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs SET status = 'cancelled', updated_at = ?
                WHERE id = ? AND status IN ('queued', 'waiting_gpu', 'detecting', 'rendering')
                """,
                (datetime.now(UTC).isoformat(), job_id),
            )
        return cur.rowcount > 0

    # ---- Auth Logins & Sessions ----

    def create_login_pin(self, nonce_hash: str, pin_id: int, code: str, expires: float) -> None:
        now = datetime.now(UTC).timestamp()
        with self._connect() as conn:
            conn.execute("DELETE FROM auth_logins WHERE expires < ?", (now,))
            conn.execute(
                "INSERT INTO auth_logins (hash, pin_id, code, expires) VALUES (?, ?, ?, ?)",
                (nonce_hash, pin_id, code, expires),
            )

    def get_login_pin(self, nonce_hash: str) -> dict | None:
        now = datetime.now(UTC).timestamp()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT pin_id, code, expires FROM auth_logins WHERE hash = ? AND expires > ?",
                (nonce_hash, now),
            ).fetchone()
        return dict(row) if row else None

    def consume_login_and_create_session(
        self,
        nonce_hash: str,
        session_hash: str,
        user_id: str,
        user_name: str,
        user_avatar: str,
        expires: float,
    ) -> bool:
        now = datetime.now(UTC).timestamp()
        with self._connect() as conn:
            deleted = conn.execute("DELETE FROM auth_logins WHERE hash = ?", (nonce_hash,)).rowcount
            if not deleted:
                return False
            conn.execute("DELETE FROM auth_sessions WHERE expires < ?", (now,))
            conn.execute(
                """
                INSERT INTO auth_sessions (hash, user_id, user_name, user_avatar, expires)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_hash, user_id, user_name, user_avatar, expires),
            )
        return True

    def get_session(self, session_hash: str) -> dict | None:
        now = datetime.now(UTC).timestamp()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id AS id, user_name AS name, user_avatar AS avatar, expires
                FROM auth_sessions
                WHERE hash = ? AND expires > ?
                """,
                (session_hash, now),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, session_hash: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE hash = ?", (session_hash,))

"""FastAPI application for CleanFlix: Plex owner-only auth, library browser, filter profiles, review UI, and GPU queue."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from cleanflix import __version__
from cleanflix.auth import PlexAuthError, PlexAuthProvider, token_digest
from cleanflix.config import Settings, get_settings
from cleanflix.db import CleanFlixDB
from cleanflix.detect.visual import vision_ready
from cleanflix.eta import estimate, with_eta
from cleanflix.gpu_guard import check_gpu_guard
from cleanflix.mcf import export_mcf, import_mcf_entries
from cleanflix.media_io import compute_clean_output_path, media_item_from_path
from cleanflix.models import (
    FilterProfile,
    JobRecord,
    JobStage,
    JobStatus,
    JobType,
    MediaItem,
    MediaKind,
    UserOverride,
)
from cleanflix.plex_client import PlexClient, is_safe_plex_thumb_path
from cleanflix.render.plan import compile_render_plan, count_changes
from cleanflix.worker import CleanFlixWorker

log = logging.getLogger(__name__)

SESSION_COOKIE = "cleanflix_session"
LOGIN_COOKIE = "cleanflix_login"
SESSION_TTL_SEC = 30 * 86400


class EnqueueJobRequest(BaseModel):
    media_id: str | None = None
    plex_rating_key: str | None = None
    source_path: str | None = None
    kind: MediaKind | None = None
    job_type: JobType = JobType.FULL
    profile_id: str = "default"
    force_now: bool = True
    skip_visual: bool = False
    publish_to_plex: bool = True


class EnqueueShowRequest(BaseModel):
    show_rating_key: str
    season_number: int | None = None
    job_type: JobType = JobType.FULL
    profile_id: str = "default"
    force_now: bool = False
    publish_to_plex: bool = True


class ImportMcfRequest(BaseModel):
    mcf: dict[str, Any]
    offset_sec: float = 0.0
    replace: bool = False


class OverridesPayload(BaseModel):
    overrides: list[UserOverride] = Field(default_factory=list)
    scanned_at: datetime


class SinglePageApp(StaticFiles):
    """Serve the built frontend, with index.html for its client-side routes (/media/..., /activity)."""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path.startswith(("api/", "assets/")):
                raise
            return await super().get_response("index.html", scope)


def create_app(
    settings: Settings | None = None,
    start_worker: bool = True,
    auth_provider: PlexAuthProvider | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = CleanFlixDB(cfg.db_path)
    worker = CleanFlixWorker(db, cfg)
    plex_auth = auth_provider or PlexAuthProvider(cfg)
    auth_attempts: dict[str, list[float]] = defaultdict(list)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        title="CleanFlix",
        version=__version__,
        lifespan=lifespan,
        docs_url=None if cfg.auth_enabled else "/docs",
        redoc_url=None if cfg.auth_enabled else "/redoc",
        openapi_url=None if cfg.auth_enabled else "/openapi.json",
    )
    app.state.settings = cfg
    app.state.db = db
    app.state.worker = worker
    app.state.plex_auth = plex_auth

    @app.exception_handler(httpx.HTTPError)
    async def plex_unreachable(request: Request, exc: httpx.HTTPError) -> JSONResponse:
        log.warning("Plex did not answer for %s: %s", request.url.path, exc)
        return JSONResponse({"detail": "Plex is not answering. It may be restarting."}, status_code=502)

    @app.middleware("http")
    async def security_boundaries(request: Request, call_next):
        is_webhook = request.url.path.startswith("/api/webhooks/")
        if cfg.auth_enabled and not is_webhook and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin != cfg.app_origin.rstrip("/"):
                return JSONResponse(
                    {"detail": "Reload the app before making this change."},
                    status_code=403,
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: https://plex.tv https://*.plex.tv; "
            "media-src 'self'; font-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    def require_owner(request: Request) -> dict[str, Any]:
        if not cfg.auth_enabled:
            return {"id": "local", "name": "Local", "avatar": ""}
        if not cfg.plex_owner_id:
            raise HTTPException(status_code=503, detail="Plex owner auth is not configured.")
        raw_token = request.cookies.get(SESSION_COOKIE, "")
        if not raw_token:
            raise HTTPException(status_code=401, detail="Sign in with Plex to access CleanFlix.")
        sess = db.get_session(token_digest(raw_token))
        if not sess or str(sess["id"]) != str(cfg.plex_owner_id):
            raise HTTPException(status_code=401, detail="Sign in with Plex to access CleanFlix.")
        return {"id": sess["id"], "name": sess["name"], "avatar": sess["avatar"]}

    def require_webhook_or_owner(request: Request) -> None:
        if not cfg.auth_enabled:
            return
        if cfg.webhook_token:
            supplied = request.headers.get("x-cleanflix-webhook-token") or request.query_params.get(
                "token", ""
            )
            if supplied and secrets.compare_digest(supplied, cfg.webhook_token):
                return
        require_owner(request)

    # ---- Public Health & Auth Endpoints ----

    @app.get("/api/health")
    def health() -> dict[str, str]:
        # Public probe endpoint: expose only status + version (never internal URLs/hardware)
        db.list_profiles()
        return {"status": "ok", "version": __version__}

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        if not cfg.auth_enabled:
            return {
                "auth_enabled": False,
                "authenticated": True,
                "user": {"id": "local", "name": "Local", "avatar": ""},
            }
        try:
            u = require_owner(request)
            return {"auth_enabled": True, "authenticated": True, "user": u}
        except HTTPException:
            return {"auth_enabled": True, "authenticated": False, "user": None}

    @app.post("/api/auth/plex/start")
    def auth_plex_start(request: Request, response: Response) -> dict[str, str]:
        if not cfg.plex_owner_id:
            raise HTTPException(status_code=503, detail="Plex owner ID is not configured.")
        ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
            request.client.host if request.client else "unknown"
        )
        now = time.time()
        if len(auth_attempts) > 4096:
            auth_attempts.clear()
        auth_attempts[ip] = [t for t in auth_attempts[ip] if t > now - 60]
        if len(auth_attempts[ip]) >= 8:
            raise HTTPException(
                status_code=429, detail="Too many sign-in attempts. Wait a minute and try again."
            )
        auth_attempts[ip].append(now)

        try:
            pin = plex_auth.create_pin()
        except httpx.HTTPError as exc:
            log.warning("Plex PIN creation failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=502, detail="Could not contact Plex sign-in. Try again.") from exc

        nonce = secrets.token_urlsafe(32)
        ttl = min(int(pin.get("expiresIn", 600) or 600), 600)
        db.create_login_pin(token_digest(nonce), int(pin["id"]), str(pin["code"]), now + ttl)
        response.set_cookie(
            LOGIN_COOKIE,
            nonce,
            max_age=ttl,
            httponly=True,
            secure=cfg.secure_cookies,
            samesite="lax",
        )
        return {"url": plex_auth.pin_url(str(pin["code"]))}

    @app.post("/api/auth/plex/poll")
    def auth_plex_poll(request: Request, response: Response) -> dict[str, Any]:
        nonce = request.cookies.get(LOGIN_COOKIE, "")
        if not nonce:
            raise HTTPException(status_code=401, detail="Sign-in session expired. Start again.")
        nonce_hash = token_digest(nonce)
        row = db.get_login_pin(nonce_hash)
        if not row:
            raise HTTPException(status_code=401, detail="Sign-in session expired. Start again.")

        try:
            account = plex_auth.check_pin(int(row["pin_id"]), str(row["code"]))
        except PlexAuthError as exc:
            response.delete_cookie(LOGIN_COOKIE, secure=cfg.secure_cookies, httponly=True, samesite="lax")
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            log.warning("Plex PIN poll failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=502, detail="Could not verify Plex sign-in. Try again.") from exc

        if account is None:
            return {"authenticated": False, "user": None}

        if str(account["id"]) != str(cfg.plex_owner_id):
            response.delete_cookie(LOGIN_COOKIE, secure=cfg.secure_cookies, httponly=True, samesite="lax")
            raise HTTPException(
                status_code=403, detail="Access denied. Only the Plex server owner can sign in."
            )

        session_token = secrets.token_urlsafe(40)
        ok = db.consume_login_and_create_session(
            nonce_hash=nonce_hash,
            session_hash=token_digest(session_token),
            user_id=str(account["id"]),
            user_name=str(account["name"]),
            user_avatar=str(account.get("avatar", "")),
            expires=time.time() + SESSION_TTL_SEC,
        )
        if not ok:
            raise HTTPException(status_code=409, detail="Sign-in already completed. Reload the app.")

        response.set_cookie(
            SESSION_COOKIE,
            session_token,
            max_age=SESSION_TTL_SEC,
            httponly=True,
            secure=cfg.secure_cookies,
            samesite="lax",
        )
        response.delete_cookie(LOGIN_COOKIE, secure=cfg.secure_cookies, httponly=True, samesite="lax")
        return {"authenticated": True, "user": account}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response, _owner=Depends(require_owner)) -> dict[str, bool]:
        raw = request.cookies.get(SESSION_COOKIE, "")
        if raw:
            db.delete_session(token_digest(raw))
        response.delete_cookie(SESSION_COOKIE, secure=cfg.secure_cookies, httponly=True, samesite="lax")
        return {"ok": True}

    # ---- Authenticated System Status ----

    @app.get("/api/system/status")
    def system_status(_owner=Depends(require_owner)) -> dict[str, Any]:
        gpu = check_gpu_guard(cfg)
        plex = PlexClient(cfg)
        return {
            "status": "ok",
            "version": __version__,
            "gpu": gpu.__dict__,
            "vlm": {
                "enabled": cfg.vlm_enabled,
                "model": cfg.vlm_model,
                "reachable": cfg.vlm_enabled and vision_ready(cfg),
            },
            "plex": {"configured": plex.configured},
            "schedule": {
                "overnight_only": cfg.overnight_only,
                "window": f"{cfg.overnight_start_hour:02d}:00-{cfg.overnight_end_hour:02d}:00",
            },
        }

    # ---- Plex Library (Movies + TV Shows) ----

    @app.get("/api/library/poster")
    def get_plex_poster(
        path: str = Query(...),
        w: int = Query(default=360, ge=80, le=800),
        h: int = Query(default=540, ge=80, le=1200),
        _owner=Depends(require_owner),
    ):
        if not is_safe_plex_thumb_path(path):
            raise HTTPException(status_code=400, detail="Invalid Plex poster path")
        plex = PlexClient(cfg)
        if not plex.configured:
            raise HTTPException(status_code=404, detail="Plex is not configured")
        try:
            data, content_type = plex.fetch_poster(path, width=w, height=h)
        except Exception as exc:
            raise HTTPException(status_code=404, detail="Poster not found") from exc
        return Response(
            content=data,
            media_type=content_type,
            headers={"Cache-Control": "private, max-age=3600"},
        )

    def library_items(plex: PlexClient, items: list[MediaItem], kind: MediaKind) -> list[dict[str, Any]]:
        """Plex items plus whether each has a scan, and the clean copy Plex can play (if any)."""
        scanned = {m["media_id"] for m in db.list_manifests(kind=kind)}
        clean = plex.clean_copies(kind)
        return [
            {
                **item.model_dump(
                    mode="json",
                    include={
                        "media_id", "kind", "title", "year", "duration_sec", "plex_rating_key", "thumb_path",
                        "content_rating", "genres", "season_number", "episode_number", "episode_title",
                    },
                ),
                "has_manifest": item.media_id in scanned,
                "clean_rating_key": clean.get(compute_clean_output_path(item, cfg)),
            }
            for item in items
        ]  # fmt: skip

    @app.get("/api/library/movies")
    def list_movies(search: str = Query(default=""), _owner=Depends(require_owner)) -> dict[str, Any]:
        plex = PlexClient(cfg)
        if not plex.configured:
            return {"configured": False, "items": []}
        items = library_items(plex, plex.list_movies(search=search), MediaKind.MOVIE)
        return {"configured": True, "items": items}

    @app.get("/api/media/{media_id:path}")
    def get_media(
        media_id: str, profile_id: str = "default", _owner=Depends(require_owner)
    ) -> dict[str, Any]:
        """Everything the page of one film or episode shows."""
        plex = PlexClient(cfg)
        manifest = db.get_manifest(media_id)
        media = manifest.media if manifest else None
        rating_key = media_id.removeprefix("plex:")
        if plex.configured and rating_key != media_id:
            try:
                media = plex.get_media_item(rating_key)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                log.warning("Plex has no details for %s: %s", media_id, exc)
        jobs = [j for j in db.list_jobs(limit=500) if j.media_id == media_id]
        if media is None and jobs:  # A file added by its path, still in the queue
            media = MediaItem.model_validate(db.get_job(jobs[0].id)[1]["media"])
        if media is None:
            raise HTTPException(status_code=404, detail="Film not found")
        clean_key = server_id = None
        if plex.configured:
            try:
                clean_key = plex.clean_copies(media.kind).get(compute_clean_output_path(media, cfg))
                server_id = plex.server_id()
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                log.warning("Plex cannot say whether %s has a clean copy: %s", media_id, exc)
        plan = compile_render_plan(manifest, db.profile_or_default(profile_id)) if manifest else None
        clips = cfg.clips_dir / hashlib.sha1(media_id.encode("utf-8")).hexdigest()[:16]
        return {
            "media": media,
            "manifest": manifest,
            "plan": plan,
            # None: there is a clean copy, but it predates the record of what was changed in it
            "pending_changes": count_changes(manifest.published, plan)
            if manifest and manifest.published
            else None,
            "after_clips": {
                f.name.removesuffix(".after.mp3"): f"{clips.name}/{f.name}" for f in clips.glob("*.after.mp3")
            },
            "estimate_sec": {t: estimate(db, media, t) for t in (JobType.FULL, JobType.RENDER_ONLY)},
            "clean_rating_key": clean_key,
            "plex_server_id": server_id,
            "jobs": with_eta(db, jobs),
        }

    @app.get("/api/library/shows")
    def list_shows(
        search: str = Query(default=""),
        limit: int = Query(default=200, le=500),
        _owner=Depends(require_owner),
    ) -> dict[str, Any]:
        plex = PlexClient(cfg)
        if not plex.configured:
            return {"configured": False, "items": []}
        return {"configured": True, "items": plex.list_shows(search=search, limit=limit)}

    @app.get("/api/library/shows/{show_key}/episodes")
    def list_show_episodes(show_key: str, _owner=Depends(require_owner)) -> dict[str, Any]:
        plex = PlexClient(cfg)
        if not plex.configured:
            raise HTTPException(status_code=400, detail="Plex is not configured")
        episodes = library_items(plex, plex.list_show_episodes(show_key), MediaKind.EPISODE)
        return {"items": episodes}

    @app.post("/api/library/scan-collection")
    def scan_collection(
        profile_id: str = "default",
        force_now: bool = False,
        _owner=Depends(require_owner),
    ) -> dict[str, Any]:
        """Queue any new Movies or TV Shows/Episodes in Plex's 'Clean Me' collection."""
        plex = PlexClient(cfg)
        if not plex.configured:
            raise HTTPException(status_code=400, detail="Plex is not configured")
        items = plex.list_collection_items()
        existing_manifests = {m["media_id"] for m in db.list_manifests()}
        queued: list[JobRecord] = []
        for item in items:
            if item.media_id in existing_manifests:
                continue
            job = JobRecord(
                id=f"job-{uuid.uuid4().hex[:10]}",
                media_id=item.media_id,
                media_kind=item.kind,
                display_name=item.display_name,
                job_type=JobType.FULL,
                profile_id=profile_id,
                force_now=force_now,
            )
            payload = {"media": item.model_dump(mode="json"), "publish_to_plex": True}
            if db.create_job(job, payload=payload) is job:
                queued.append(job)
        return {"collection": cfg.plex_collection_trigger, "found": len(items), "queued": len(queued)}

    # ---- Filter Profiles ----

    @app.get("/api/profiles")
    def list_profiles(_owner=Depends(require_owner)) -> list[FilterProfile]:
        return db.list_profiles()

    @app.post("/api/profiles")
    def create_or_update_profile(profile: FilterProfile, _owner=Depends(require_owner)) -> FilterProfile:
        return db.save_profile(profile)

    @app.put("/api/profiles/{profile_id}")
    def update_profile(
        profile_id: str, profile: FilterProfile, _owner=Depends(require_owner)
    ) -> FilterProfile:
        profile.id = profile_id
        return db.save_profile(profile)

    @app.delete("/api/profiles/{profile_id}")
    def delete_profile(profile_id: str, _owner=Depends(require_owner)) -> dict[str, bool]:
        try:
            deleted = db.delete_profile(profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Profile not found")
        return {"deleted": True}

    # ---- Manifests, Review Overrides & MCF ----

    @app.get("/api/manifests")
    def list_manifests(kind: MediaKind | None = None, _owner=Depends(require_owner)) -> list[dict]:
        return db.list_manifests(kind=kind)

    @app.get("/api/manifests/{media_id:path}/plan")
    def preview_render_plan(media_id: str, profile_id: str = "default", _owner=Depends(require_owner)):
        manifest = db.get_manifest(media_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Manifest not found")
        return compile_render_plan(manifest, db.profile_or_default(profile_id))

    @app.get("/api/manifests/{media_id:path}/export-mcf")
    def export_manifest_mcf(media_id: str, _owner=Depends(require_owner)) -> dict[str, Any]:
        manifest = db.get_manifest(media_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Manifest not found")
        return export_mcf(manifest)

    @app.post("/api/manifests/{media_id:path}/import-mcf")
    def import_manifest_mcf(media_id: str, req: ImportMcfRequest, _owner=Depends(require_owner)):
        manifest = db.get_manifest(media_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Manifest not found")
        audio_hits, visual_ivs = import_mcf_entries(req.mcf, offset_sec=req.offset_sec)
        if req.replace:
            manifest.audio_hits = audio_hits
            manifest.visual_intervals = visual_ivs
        else:
            manifest.audio_hits.extend(audio_hits)
            manifest.visual_intervals.extend(visual_ivs)
            manifest.audio_hits.sort(key=lambda h: h.start_sec)
            manifest.visual_intervals.sort(key=lambda v: v.start_sec)
        return db.save_manifest(manifest)

    @app.put("/api/manifests/{media_id:path}/overrides")
    def save_overrides(media_id: str, payload: OverridesPayload, _owner=Depends(require_owner)):
        try:
            return db.update_overrides(media_id, payload.overrides, payload.scanned_at)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/manifests/{media_id:path}")
    def get_manifest(media_id: str, _owner=Depends(require_owner)):
        manifest = db.get_manifest(media_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Manifest not found")
        return manifest

    # ---- Jobs ----

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(default=100, le=500), _owner=Depends(require_owner)) -> list[JobRecord]:
        return with_eta(db, db.list_jobs(limit=limit))

    @app.post("/api/jobs")
    def enqueue_job(req: EnqueueJobRequest, _owner=Depends(require_owner)) -> JobRecord:
        media: MediaItem | None = None
        if req.media_id:
            existing = db.get_manifest(req.media_id)
            if existing:
                media = existing.media
        if media is None and req.plex_rating_key:
            plex = PlexClient(cfg)
            media = plex.get_media_item(req.plex_rating_key)
        if media is None and req.source_path:
            media = media_item_from_path(req.source_path, kind=req.kind)
        if media is None:
            raise HTTPException(
                status_code=400, detail="Provide media_id (with manifest), plex_rating_key, or source_path"
            )

        job = JobRecord(
            id=f"job-{uuid.uuid4().hex[:10]}",
            media_id=media.media_id,
            media_kind=media.kind,
            display_name=media.display_name,
            job_type=req.job_type,
            profile_id=req.profile_id,
            force_now=req.force_now,
        )
        return db.create_job(
            job,
            payload={
                "media": media.model_dump(mode="json"),
                "skip_visual": req.skip_visual,
                "publish_to_plex": req.publish_to_plex,
            },
        )

    @app.post("/api/jobs/show")
    def enqueue_show_jobs(req: EnqueueShowRequest, _owner=Depends(require_owner)) -> dict[str, Any]:
        """Queue the episodes of a show, or of one season, that have no clean copy yet."""
        plex = PlexClient(cfg)
        if not plex.configured:
            raise HTTPException(status_code=400, detail="Plex is not configured")
        episodes = plex.list_show_episodes(req.show_rating_key)
        if req.season_number is not None:
            episodes = [ep for ep in episodes if ep.season_number == req.season_number]
        clean = plex.clean_copies(MediaKind.EPISODE)
        episodes = [ep for ep in episodes if compute_clean_output_path(ep, cfg) not in clean]
        jobs: list[JobRecord] = []
        for ep in episodes:
            job = JobRecord(
                id=f"job-{uuid.uuid4().hex[:10]}",
                media_id=ep.media_id,
                media_kind=MediaKind.EPISODE,
                display_name=ep.display_name,
                job_type=req.job_type,
                profile_id=req.profile_id,
                force_now=req.force_now,
            )
            payload = {"media": ep.model_dump(mode="json"), "publish_to_plex": req.publish_to_plex}
            if db.create_job(job, payload=payload) is job:
                jobs.append(job)
        return {"queued": len(jobs), "jobs": jobs}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, _owner=Depends(require_owner)) -> dict[str, bool]:
        if not db.cancel_job(job_id):
            raise HTTPException(status_code=400, detail="This job is already finishing or done.")
        return {"cancelled": True}

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str, _owner=Depends(require_owner)) -> JobRecord:
        """Queue a failed or cancelled job again; one that got past the check only repeats the render."""
        found = db.get_job(job_id)
        if not found or found[0].status not in {JobStatus.FAILED, JobStatus.CANCELLED}:
            raise HTTPException(status_code=400, detail="Only a failed or cancelled job can be retried.")
        old, payload = found
        checked = JobStage.MAKE in old.stage_started and db.get_manifest(old.media_id) is not None
        job = JobRecord(
            id=f"job-{uuid.uuid4().hex[:10]}",
            media_id=old.media_id,
            media_kind=old.media_kind,
            display_name=old.display_name,
            job_type=JobType.RENDER_ONLY if checked else old.job_type,
            profile_id=old.profile_id,
            force_now=old.force_now,
        )
        return db.create_job(job, payload=payload)

    # ---- Radarr / Sonarr Upgrade Webhooks ----

    @app.post("/api/webhooks/radarr")
    def radarr_webhook(payload: dict[str, Any], _auth=Depends(require_webhook_or_owner)) -> dict[str, Any]:
        event = payload.get("eventType", "")
        movie_file = (payload.get("movieFile") or {}).get("path")
        invalidated = 0
        if event in {"Download", "MovieFileDelete", "Rename"} and movie_file:
            invalidated = db.invalidate_by_source_path(movie_file)
        return {"event": event, "invalidated_manifests": invalidated}

    @app.post("/api/webhooks/sonarr")
    def sonarr_webhook(payload: dict[str, Any], _auth=Depends(require_webhook_or_owner)) -> dict[str, Any]:
        event = payload.get("eventType", "")
        ep_file = (payload.get("episodeFile") or {}).get("path")
        invalidated = 0
        if event in {"Download", "EpisodeFileDelete", "Rename"} and ep_file:
            invalidated = db.invalidate_by_source_path(ep_file)
        return {"event": event, "invalidated_manifests": invalidated}

    # ---- Review Media Assets (Blurred Thumbnails & 3 s Audio Clips) ----

    @app.get("/api/assets/thumbnails/{rel_path:path}")
    def get_thumbnail(rel_path: str, _owner=Depends(require_owner)):
        full = (cfg.thumbnails_dir / rel_path).resolve()
        if not str(full).startswith(str(cfg.thumbnails_dir.resolve())) or not full.is_file():
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        return FileResponse(full, media_type="image/jpeg")

    @app.get("/api/assets/clips/{rel_path:path}")
    def get_clip(rel_path: str, _owner=Depends(require_owner)):
        full = (cfg.clips_dir / rel_path).resolve()
        if not str(full).startswith(str(cfg.clips_dir.resolve())) or not full.is_file():
            raise HTTPException(status_code=404, detail="Clip not found")
        return FileResponse(full, media_type="audio/mpeg")

    # Serve built React frontend if present
    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", SinglePageApp(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()

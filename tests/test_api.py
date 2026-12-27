"""API, Plex owner-only auth boundary, CSRF origin, SQLite persistence, overrides, MCF, and webhooks tests."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from cleanflix import api as api_module
from cleanflix.api import create_app
from cleanflix.auth import PlexAuthError, PlexAuthProvider
from cleanflix.config import Settings
from cleanflix.db import CleanFlixDB
from cleanflix.media_io import compute_clean_output_path
from cleanflix.models import (
    AudioHit,
    FilterManifest,
    FilterProfile,
    JobRecord,
    JobStage,
    JobStatus,
    MediaItem,
    MediaKind,
    ProfanityCategory,
    VisualCategory,
    VisualInterval,
)
from cleanflix.plex_client import PlexClient
from cleanflix.render.plan import compile_render_plan


class FakePlexAuth(PlexAuthProvider):
    def __init__(self, settings: Settings, next_account: dict | None = None, reject: bool = False) -> None:
        super().__init__(settings)
        self.next_account = next_account
        self.reject = reject

    def create_pin(self) -> dict:
        return {"id": 4242, "code": "ABCD", "expiresIn": 600}

    def check_pin(self, pin_id: int, code: str) -> dict | None:
        assert pin_id == 4242 and code == "ABCD"
        if self.reject:
            raise PlexAuthError("Access denied. Only the Plex server owner's account can sign in.")
        return self.next_account


def _make_client(
    tmp_path: Path,
    *,
    auth_enabled: bool = False,
    plex_owner_id: str = "123456",
    fake_auth: FakePlexAuth | None = None,
    webhook_token: str = "",
) -> TestClient:
    settings = Settings(
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        media_transport="local",
        vlm_enabled=False,
        plex_token="",
        auth_enabled=auth_enabled,
        app_origin="http://testserver",
        plex_owner_id=plex_owner_id,
        webhook_token=webhook_token,
    )
    app = create_app(settings=settings, start_worker=False, auth_provider=fake_auth)
    return TestClient(app)


def test_health_profiles_manifests_overrides_and_webhooks(tmp_path: Path) -> None:
    client = _make_client(tmp_path, auth_enabled=False)

    # 1. Health endpoint works and exposes only minimal status+version
    r = client.get("/api/health")
    assert r.status_code == 200
    assert set(r.json().keys()) == {"status", "version"}

    # 2. Default profile seeded + editable
    profs = client.get("/api/profiles").json()
    assert any(p["id"] == "default" for p in profs)
    p = profs[0]
    p["custom_block_words"] = ["frick"]
    r = client.put("/api/profiles/default", json=p)
    assert r.status_code == 200
    assert r.json()["custom_block_words"] == ["frick"]

    # 3. Seed a TV episode manifest directly in DB and verify plan + overrides + MCF
    db = client.app.state.db
    manifest = FilterManifest(
        media=MediaItem(
            media_id="plex:ep99",
            kind=MediaKind.EPISODE,
            title="Hammerscale",
            show_title="Blue Eye Samurai",
            season_number=1,
            episode_number=1,
            episode_title="Hammerscale",
            source_path="/media/TV/Blue Eye Samurai/Season 01/S01E01.mkv",
            duration_sec=3600.0,
        ),
        audio_hits=[
            AudioHit(
                id="a1",
                start_sec=120.0,
                end_sec=120.5,
                word="fuck",
                matched_term="fuck",
                category=ProfanityCategory.F_WORD,
                confidence=0.95,
            )
        ],
        visual_intervals=[
            VisualInterval(
                id="v1",
                start_sec=600.0,
                end_sec=625.0,
                category=VisualCategory.EXPLICIT_NUDITY,
                confidence=0.92,
                vlm_verified=True,
                vlm_description="Explicit nudity scene",
            )
        ],
    )
    db.save_manifest(manifest)

    plan = client.get("/api/manifests/plex:ep99/plan").json()
    assert len(plan["skip_intervals"]) == 1
    assert plan["total_muted_count"] == 1

    # Override visual scene to KEEP -> plan skips drop to 0
    r = client.put(
        "/api/manifests/plex:ep99/overrides",
        json={
            "overrides": [{"target_id": "v1", "target_type": "visual", "force_action": "keep"}],
            "scanned_at": client.get("/api/manifests/plex:ep99").json()["created_at"],
        },
    )
    assert r.status_code == 200
    plan2 = client.get("/api/manifests/plex:ep99/plan").json()
    assert len(plan2["skip_intervals"]) == 0
    assert plan2["total_muted_count"] == 1

    # Export MCF
    mcf = client.get("/api/manifests/plex:ep99/export-mcf").json()
    assert len(mcf["entries"]) == 2

    # Queue a render-only job + cancel it
    job = client.post(
        "/api/jobs",
        json={"media_id": "plex:ep99", "job_type": "render_only", "profile_id": "default"},
    ).json()
    assert job["media_kind"] == "episode"
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()["cancelled"] is True

    # Sonarr upgrade webhook invalidates stale manifest
    wh = client.post(
        "/api/webhooks/sonarr",
        json={
            "eventType": "Download",
            "episodeFile": {"path": "/media/TV/Blue Eye Samurai/Season 01/S01E01.mkv"},
        },
    ).json()
    assert wh["invalidated_manifests"] == 1
    assert client.get("/api/manifests/plex:ep99").status_code == 404


def test_plex_owner_only_auth_boundary(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        media_transport="local",
        vlm_enabled=False,
        auth_enabled=True,
        app_origin="http://testserver",
        plex_owner_id="777888",
    )
    fake_auth = FakePlexAuth(settings, next_account={"id": "777888", "name": "Owner", "avatar": ""})
    app = create_app(settings=settings, start_worker=False, auth_provider=fake_auth)
    client = TestClient(app)

    # Anonymous: /api/health and /api/auth/status work, all private endpoints return 401
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/auth/status").json() == {
        "auth_enabled": True,
        "authenticated": False,
        "user": None,
    }
    for path in (
        "/api/system/status",
        "/api/library/movies",
        "/api/library/poster?path=/library/metadata/1/thumb/1",
        "/api/profiles",
        "/api/manifests",
        "/api/jobs",
    ):
        assert client.get(path).status_code == 401, f"{path} should reject anonymous requests"

    # Mutating request with missing/wrong Origin is rejected with 403 (CSRF protection)
    assert client.post("/api/auth/plex/start", headers={"origin": "https://evil.example"}).status_code == 403

    # Start Plex PIN login with valid origin
    origin_hdr = {"origin": "http://testserver"}
    r_start = client.post("/api/auth/plex/start", headers=origin_hdr)
    assert r_start.status_code == 200
    assert "app.plex.tv/auth" in r_start.json()["url"]

    # Non-owner account is rejected with 403 and gets no session
    fake_auth.reject = True
    r_denied = client.post("/api/auth/plex/poll", headers=origin_hdr)
    assert r_denied.status_code == 403
    assert client.get("/api/jobs").status_code == 401

    # Owner signs in cleanly
    fake_auth.reject = False
    r_start2 = client.post("/api/auth/plex/start", headers=origin_hdr)
    assert r_start2.status_code == 200
    r_ok = client.post("/api/auth/plex/poll", headers=origin_hdr)
    assert r_ok.status_code == 200
    assert r_ok.json()["authenticated"] is True
    assert r_ok.json()["user"]["name"] == "Owner"

    # Owner can now read protected endpoints
    assert client.get("/api/system/status").status_code == 200
    assert client.get("/api/profiles").status_code == 200
    assert client.get("/api/jobs").status_code == 200

    # Logout invalidates the session immediately
    assert client.post("/api/auth/logout", headers=origin_hdr).status_code == 200
    assert client.get("/api/jobs").status_code == 401


def test_poster_proxy_rejects_unsafe_paths(tmp_path: Path) -> None:
    client = _make_client(tmp_path, auth_enabled=False)
    for bad in (
        "http://169.254.169.254/latest/meta-data",
        "/library/metadata/../secrets",
        "/library/metadata/123/thumb/1?X-Plex-Token=x",
        "/etc/passwd",
    ):
        r = client.get("/api/library/poster", params={"path": bad})
        assert r.status_code == 400, f"Expected 400 for {bad}, got {r.status_code}"
    # Valid path returns 404 when Plex is not configured
    r_ok_path = client.get("/api/library/poster", params={"path": "/library/metadata/42/thumb/170000"})
    assert r_ok_path.status_code == 404


def test_system_status_authenticates_to_vlm_gateway(tmp_path: Path, monkeypatch) -> None:
    """The VLM may sit behind an authenticated gateway (LiteLLM), whose model list proves nothing."""
    seen: dict = {}

    class _Resp:
        status_code = 200

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers or {})
        return (
            _Resp()
            if (headers or {}).get("Authorization") == "Bearer sk-gw"
            else type("R", (), {"status_code": 401})()
        )

    monkeypatch.setattr("cleanflix.detect.visual.httpx.post", fake_post)
    settings = Settings(
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        media_transport="local",
        vlm_enabled=True,
        vlm_base_url="http://gateway.test/v1",
        vlm_api_key="sk-gw",
        plex_token="",
        auth_enabled=False,
        app_origin="http://testserver",
    )
    client = TestClient(create_app(settings=settings, start_worker=False))
    vlm = client.get("/api/system/status").json()["vlm"]
    assert seen["url"] == "http://gateway.test/v1/chat/completions"
    assert vlm["reachable"] is True


def _film(tmp_path: Path) -> tuple[TestClient, CleanFlixDB]:
    client = _make_client(tmp_path)
    db = client.app.state.db
    media = MediaItem(
        media_id="file:abc", kind=MediaKind.MOVIE, title="Film", source_path="/x/Film.mkv", duration_sec=6000
    )
    hit = AudioHit(
        id="a1",
        start_sec=60,
        end_sec=60.4,
        word="fuck",
        matched_term="fuck",
        category=ProfanityCategory.F_WORD,
    )
    db.save_manifest(FilterManifest(media=media, audio_hits=[hit]))
    return client, db


def test_film_page_counts_changes_that_are_not_in_plex_yet(tmp_path: Path) -> None:
    client, db = _film(tmp_path)
    assert client.get("/api/media/file:nope").status_code == 404
    film = client.get("/api/media/file:abc").json()
    assert film["plan"]["total_muted_count"] == 1
    assert film["pending_changes"] is None  # Nothing published yet
    assert film["estimate_sec"]["full"] > film["estimate_sec"]["render_only"] > 0

    manifest = db.get_manifest("file:abc")
    db.mark_clean_output("file:abc", "/clean/Film.mkv", compile_render_plan(manifest, FilterProfile()))
    assert client.get("/api/media/file:abc").json()["pending_changes"] == 0
    keep = {"overrides": [{"target_id": "a1", "target_type": "audio", "force_action": "keep"}]}
    keep["scanned_at"] = film["manifest"]["created_at"]
    assert client.put("/api/manifests/file:abc/overrides", json=keep).status_code == 200
    assert client.get("/api/media/file:abc").json()["pending_changes"] == 1


def test_cleaning_a_show_skips_episodes_that_are_ready(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path)
    cfg = client.app.state.settings
    episodes = [
        MediaItem(
            media_id=f"plex:{n}",
            kind=MediaKind.EPISODE,
            title="Show",
            show_title="Show",
            season_number=1,
            episode_number=n,
            source_path=f"{cfg.tv_source_root}/Show/Season 01/E{n}.mkv",
        )
        for n in (1, 2, 3)
    ]
    ready = {compute_clean_output_path(episodes[0], cfg): "900"}
    monkeypatch.setattr(PlexClient, "configured", True)
    monkeypatch.setattr(PlexClient, "list_show_episodes", lambda self, key: episodes)
    monkeypatch.setattr(PlexClient, "clean_copies", lambda self, kind: ready)
    reply = client.post("/api/jobs/show", json={"show_rating_key": "1"}).json()
    assert [j["media_id"] for j in reply["jobs"]] == ["plex:2", "plex:3"]


def test_a_file_added_by_path_has_a_page_while_it_waits(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    film = tmp_path / "New Film (2020).mkv"
    film.touch()
    job = client.post("/api/jobs", json={"source_path": str(film)}).json()
    page = client.get(f"/api/media/{job['media_id']}").json()
    assert page["media"]["title"].startswith("New Film") and page["jobs"][0]["id"] == job["id"]


def test_retry_after_the_check_only_repeats_the_render(tmp_path: Path) -> None:
    client, db = _film(tmp_path)
    job = client.post("/api/jobs", json={"media_id": "file:abc"}).json()
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 400  # Still waiting
    db.update_job(job["id"], stage=JobStage.MAKE, status=JobStatus.RENDERING)
    db.update_job(job["id"], status=JobStatus.FAILED)
    again = client.post(f"/api/jobs/{job['id']}/retry").json()
    assert (again["job_type"], again["status"]) == ("render_only", "queued")
    assert client.post(f"/api/jobs/{again['id']}/cancel").json() == {"cancelled": True}
    assert client.post(f"/api/jobs/{again['id']}/cancel").status_code == 400


def test_running_job_stays_listed_behind_a_long_queue(tmp_path: Path) -> None:
    client, db = _film(tmp_path)
    first = client.post("/api/jobs", json={"media_id": "file:abc"}).json()
    db.update_job(first["id"], stage=JobStage.COPY, status=JobStatus.DETECTING)
    for i in range(120):
        item = MediaItem(
            media_id=f"file:{i}", kind=MediaKind.EPISODE, title="E", source_path="/x", duration_sec=1500
        )
        db.create_job(
            JobRecord(id=f"q{i}", media_id=item.media_id, media_kind=item.kind, display_name="E"),
            payload={"media": item.model_dump(mode="json")},
        )
    jobs = client.get("/api/jobs").json()
    assert jobs[0]["id"] == first["id"]
    assert jobs[0]["eta_sec"] > 0


def test_pages_of_the_web_app_load_from_their_own_address(tmp_path: Path, monkeypatch) -> None:
    dist = tmp_path / "frontend" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<title>CleanFlix</title>")
    monkeypatch.setattr(api_module, "__file__", str(tmp_path / "cleanflix" / "api.py"))
    client = _make_client(tmp_path)
    for path in ("/", "/activity", "/media/plex%3A1"):
        assert "CleanFlix" in client.get(path).text
    assert client.get("/api/nope").status_code == 404
    assert client.get("/assets/old-build.js").status_code == 404


def test_library_says_when_plex_is_away(tmp_path: Path, monkeypatch) -> None:
    client, _ = _film(tmp_path)

    def refused(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(PlexClient, "configured", True)
    monkeypatch.setattr(PlexClient, "_get_json", refused)
    response = client.get("/api/library/movies")
    assert response.status_code == 502
    assert "Plex is not answering" in response.json()["detail"]

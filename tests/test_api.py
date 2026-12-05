"""API, Plex owner-only auth boundary, CSRF origin, SQLite persistence, overrides, MCF, and webhooks tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from cleanflix.api import create_app
from cleanflix.auth import PlexAuthError, PlexAuthProvider
from cleanflix.config import Settings
from cleanflix.models import (
    AudioHit,
    FilterManifest,
    MediaItem,
    MediaKind,
    ProfanityCategory,
    VisualCategory,
    VisualInterval,
)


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
        json={"overrides": [{"target_id": "v1", "target_type": "visual", "force_action": "keep"}]},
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
    """The VLM may sit behind an authenticated gateway (LiteLLM): probe /models with the key."""
    seen: dict = {}

    class _Resp:
        status_code = 200

    def fake_get(url, headers=None, timeout=None):
        seen.update(url=url, headers=headers or {})
        return (
            _Resp()
            if (headers or {}).get("Authorization") == "Bearer sk-gw"
            else type("R", (), {"status_code": 401})()
        )

    monkeypatch.setattr("cleanflix.api.httpx.get", fake_get)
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
    assert seen["url"] == "http://gateway.test/v1/models"
    assert vlm["reachable"] is True

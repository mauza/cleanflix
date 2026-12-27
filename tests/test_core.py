"""Unit tests for profanity matching, MCF import/export, Movies/TV paths, render planning, and subtitle resync."""

from __future__ import annotations

from cleanflix.config import Settings
from cleanflix.detect.audio import SrtCue
from cleanflix.mcf import export_mcf, import_mcf_entries
from cleanflix.media_io import compute_clean_output_path, media_item_from_path
from cleanflix.models import (
    AudioAction,
    AudioHit,
    FilterManifest,
    FilterProfile,
    JobType,
    MediaItem,
    MediaKind,
    ProfanityCategory,
    SkipInterval,
    UserOverride,
    VisualCategory,
    VisualInterval,
)
from cleanflix.profanity import ProfanityMatcher
from cleanflix.render.plan import compile_render_plan
from cleanflix.render.subtitles import map_time_after_skips, transform_subtitles


def test_profanity_matcher_phrases_and_custom_lists() -> None:
    matcher = ProfanityMatcher(custom_block_words=["frickin"], custom_allow_words=["damn"])
    words = ["Oh", "my", "god,", "that", "fucking", "damn", "frickin", "mess!"]
    matches = matcher.match_tokens(words)
    terms = [(m.matched_term, m.category) for m in matches]
    assert ("oh my god", ProfanityCategory.BLASPHEMY) in terms
    assert ("fucking", ProfanityCategory.F_WORD) in terms
    assert ("frickin", ProfanityCategory.CUSTOM) in terms
    # "damn" was explicitly allowed
    assert all(t != "damn" for t, _ in terms)


def test_movie_and_tv_output_paths() -> None:
    settings = Settings(
        movies_clean_root="/media/Movies-Clean",
        tv_clean_root="/media/TV-Clean",
        plex_edition_name="Clean",
    )
    movie = media_item_from_path("/media/Movies/22 Jump Street (2014)/22 Jump Street (2014) Bluray-2160p.mp4")
    assert movie.kind == MediaKind.MOVIE
    assert movie.title == "22 Jump Street"
    assert movie.year == 2014
    assert compute_clean_output_path(movie, settings) == (
        "/media/Movies-Clean/22 Jump Street (2014) {edition-Clean}/22 Jump Street (2014) {edition-Clean}.mkv"
    )

    ep = media_item_from_path(
        "/media/TV/BLUE EYE SAMURAI (2023)/Season 01/BLUE EYE SAMURAI - S01E01 - Hammerscale.mkv"
    )
    assert ep.kind == MediaKind.EPISODE
    assert ep.show_title == "BLUE EYE SAMURAI"
    assert ep.season_number == 1
    assert ep.episode_number == 1
    assert ep.episode_title == "Hammerscale"
    assert compute_clean_output_path(ep, settings) == (
        "/media/TV-Clean/BLUE EYE SAMURAI (2023)/Season 01/BLUE EYE SAMURAI - S01E01 - Hammerscale.mkv"
    )


def test_compile_render_plan_merges_skips_drops_swallowed_mutes_and_honors_overrides() -> None:
    media = MediaItem(
        media_id="plex:101",
        kind=MediaKind.MOVIE,
        title="Test Film",
        year=2024,
        source_path="/tmp/test.mkv",
        duration_sec=120.0,
    )
    manifest = FilterManifest(
        media=media,
        visual_intervals=[
            VisualInterval(
                id="v1", start_sec=30.0, end_sec=40.0, category=VisualCategory.EXPLICIT_NUDITY, confidence=0.9
            ),
            VisualInterval(
                id="v2", start_sec=41.0, end_sec=48.0, category=VisualCategory.SEX_EXPLICIT, confidence=0.85
            ),
            VisualInterval(
                id="v3",
                start_sec=70.0,
                end_sec=75.0,
                category=VisualCategory.KISSING_PASSIONATE,
                confidence=0.95,
            ),
            VisualInterval(
                id="v4", start_sec=90.0, end_sec=95.0, category=VisualCategory.PARTIAL_NUDITY, confidence=0.9
            ),
        ],
        audio_hits=[
            # Outside skipped scenes -> kept as mute
            AudioHit(
                id="a1",
                start_sec=10.0,
                end_sec=10.4,
                word="fuck",
                matched_term="fuck",
                category=ProfanityCategory.F_WORD,
                confidence=0.95,
            ),
            # Inside skipped scene v1 -> swallowed, must NOT emit mute window
            AudioHit(
                id="a2",
                start_sec=35.0,
                end_sec=35.5,
                word="shit",
                matched_term="shit",
                category=ProfanityCategory.S_WORD,
                confidence=0.95,
            ),
            # Mild word kept by default profile -> must NOT emit mute
            AudioHit(
                id="a3",
                start_sec=55.0,
                end_sec=55.3,
                word="damn",
                matched_term="damn",
                category=ProfanityCategory.MILD,
                confidence=0.9,
            ),
            # LLM flagged as benign -> must NOT emit mute
            AudioHit(
                id="a4",
                start_sec=60.0,
                end_sec=60.4,
                word="dick",
                matched_term="dick",
                category=ProfanityCategory.SEXUAL_LANGUAGE,
                confidence=0.9,
                llm_keep_reason="Character name",
            ),
            # User override forces filtering a kept word
            AudioHit(
                id="a5",
                start_sec=80.0,
                end_sec=80.3,
                word="hell",
                matched_term="hell",
                category=ProfanityCategory.MILD,
                confidence=0.9,
            ),
        ],
        overrides=[
            UserOverride(target_id="v4", target_type="visual", force_action="keep"),
            UserOverride(target_id="a5", target_type="audio", force_action="filter"),
        ],
    )
    profile = FilterProfile()
    plan = compile_render_plan(manifest, profile)

    # v1 and v2 merge (gap 1s <= merge_gap_sec 2.0s); v3 is kissing (KEEP); v4 overridden to KEEP
    assert len(plan.skip_intervals) == 1
    sk = plan.skip_intervals[0]
    assert sk.start_sec == 29.75
    assert sk.end_sec == 48.25
    assert plan.keep_segments == [(0.0, 29.75), (48.25, 120.0)]

    # Only a1 and overridden a5 should be muted
    muted_ids = [i for m in plan.mute_windows for i in m.source_ids]
    assert muted_ids == ["a1", "a5"]


def test_subtitle_scrub_and_resync() -> None:
    skips = [
        SkipInterval(
            start_sec=10.0, end_sec=20.0, categories=[VisualCategory.EXPLICIT_NUDITY], source_ids=["v1"]
        )
    ]
    assert map_time_after_skips(5.0, skips) == 5.0
    assert map_time_after_skips(15.0, skips) == 10.0
    assert map_time_after_skips(25.0, skips) == 15.0

    cues = [
        SrtCue(start_sec=2.0, end_sec=4.0, text="What the fuck is that?"),
        SrtCue(start_sec=12.0, end_sec=18.0, text="Inside skipped scene"),
        SrtCue(start_sec=25.0, end_sec=28.0, text="No shit, Sherlock."),
    ]
    profile = FilterProfile()
    out = transform_subtitles(cues, skips, profile)
    assert len(out) == 2
    assert out[0].text == "What the f*** is that?"
    assert out[0].start_sec == 2.0
    assert out[1].text == "No s***, Sherlock."
    assert out[1].start_sec == 15.0
    assert out[1].end_sec == 18.0

    # A word that was judged on the soundtrack reads the way it sounds
    def hit(start: float, term: str, category: ProfanityCategory) -> AudioHit:
        return AudioHit(
            id=term, start_sec=start, end_sec=start + 0.4, word=term, matched_term=term, category=category
        )

    cues = [
        SrtCue(start_sec=2.0, end_sec=4.0, text="Damn, what the fuck?"),
        SrtCue(start_sec=30.0, end_sec=32.0, text="Damn, what the fuck?"),
    ]
    out = transform_subtitles(
        cues,
        [],
        profile,
        muted=[hit(2.1, "damn", ProfanityCategory.MILD)],
        kept=[hit(3.0, "fuck", ProfanityCategory.F_WORD)],
    )
    assert [c.text for c in out] == ["D***, what the fuck?", "Damn, what the f***?"]

    # Phrases too; and a word that is cut with its scene was not kept, though its line starts before the cut
    cues = [
        SrtCue(start_sec=2.0, end_sec=4.0, text="Oh, my God! Damn. For God\u2019s sake!"),
        SrtCue(start_sec=9.0, end_sec=12.0, text="Come here, fuck yes"),
    ]
    out = transform_subtitles(
        cues,
        skips,
        FilterProfile(audio_rules={ProfanityCategory.F_WORD: AudioAction.MUTE_VOCAL}),
        muted=[
            hit(2.1, "oh my god", ProfanityCategory.BLASPHEMY),
            hit(3.0, "for god's sake", ProfanityCategory.BLASPHEMY),
        ],
        kept=[hit(11.5, "fuck", ProfanityCategory.F_WORD)],
    )
    assert [c.text for c in out] == ["O*********! Damn. F*************!", "Come here, f*** yes"]


def test_mcf_roundtrip_and_offset() -> None:
    media = MediaItem(
        media_id="plex:9",
        kind=MediaKind.EPISODE,
        title="Pilot",
        show_title="Test Show",
        season_number=1,
        episode_number=1,
        source_path="/tmp/ep.mkv",
        duration_sec=300.0,
    )
    manifest = FilterManifest(
        media=media,
        audio_hits=[
            AudioHit(
                id="a1",
                start_sec=12.5,
                end_sec=13.0,
                word="fuck",
                matched_term="fuck",
                category=ProfanityCategory.F_WORD,
            )
        ],
        visual_intervals=[
            VisualInterval(
                id="v1",
                start_sec=60.0,
                end_sec=75.0,
                category=VisualCategory.SEX_EXPLICIT,
                vlm_description="Bedroom scene",
            )
        ],
    )
    exported = export_mcf(manifest)
    audio_hits, visual_ivs = import_mcf_entries(exported, offset_sec=2.0)
    assert len(audio_hits) == 1
    assert audio_hits[0].start_sec == 14.5
    assert len(visual_ivs) == 1
    assert visual_ivs[0].start_sec == 62.0
    assert visual_ivs[0].end_sec == 77.0
    assert visual_ivs[0].category == VisualCategory.SEX_EXPLICIT


def test_ssh_rsh_builder() -> None:
    from cleanflix.media_io import _rsync_rsh

    s = Settings(ssh_key_path="/tmp/ssh/id_ed25519", ssh_known_hosts_path="/tmp/ssh/known_hosts")
    rsh = _rsync_rsh(s)
    assert "-i /tmp/ssh/id_ed25519" in rsh
    assert "UserKnownHostsFile=/tmp/ssh/known_hosts" in rsh
    assert "StrictHostKeyChecking=yes" in rsh


def test_plex_path_mapping_uses_configured_roots() -> None:
    from cleanflix.config import Settings
    from cleanflix.plex_client import PlexClient

    s = Settings(
        plex_media_root="/plex",
        host_media_root="/srv/media",
        movies_source_root="/srv/media/Movies",
        tv_source_root="/srv/media/TV",
    )
    client = PlexClient(s)
    assert client._map_plex_path_to_host("/plex/Movies/A (2020)/A.mkv") == "/srv/media/Movies/A (2020)/A.mkv"
    assert client._map_plex_path_to_host("/plex/Other/x.mkv") == "/srv/media/Other/x.mkv"
    assert client._map_host_path_to_plex("/srv/media/TV-Clean/Show") == "/plex/TV-Clean/Show"
    assert client._map_host_path_to_plex("/elsewhere/x.mkv") == "/elsewhere/x.mkv"


def test_db_migrates_untouched_tight_mute_pads_but_keeps_custom_ones(tmp_path) -> None:
    from cleanflix.db import CleanFlixDB
    from cleanflix.models import FilterProfile

    db_path = tmp_path / "cf.db"
    db = CleanFlixDB(db_path)
    db.save_profile(FilterProfile(mute_pad_before_ms=40, mute_pad_after_ms=60, min_audio_confidence=0.4))
    migrated = CleanFlixDB(db_path).get_profile("default")
    assert (migrated.mute_pad_before_ms, migrated.mute_pad_after_ms) == (150, 250)
    assert migrated.min_audio_confidence == 0.4

    db.save_profile(FilterProfile(mute_pad_before_ms=80, mute_pad_after_ms=90))
    kept = CleanFlixDB(db_path).get_profile("default")
    assert (kept.mute_pad_before_ms, kept.mute_pad_after_ms) == (80, 90)


def test_worker_start_requeues_jobs_orphaned_by_a_restart(tmp_path) -> None:
    from cleanflix.db import CleanFlixDB
    from cleanflix.models import JobRecord, JobStatus
    from cleanflix.worker import CleanFlixWorker

    db = CleanFlixDB(tmp_path / "cf.db")
    statuses = [JobStatus.DETECTING, JobStatus.RENDERING, JobStatus.COMPLETED, JobStatus.CANCELLED]
    for st in statuses:
        db.create_job(
            JobRecord(id=st.value, media_id=st.value, media_kind=MediaKind.MOVIE, display_name="M", status=st)
        )
    worker = CleanFlixWorker(db, Settings(data_dir=tmp_path), poll_interval_sec=60)
    worker.process_one = lambda: False  # Only exercise startup recovery
    worker.start()
    worker.stop()

    after = {j.id: (j.status, j.job_type) for j in db.list_jobs()}
    assert after == {
        "detecting": (JobStatus.QUEUED, JobType.FULL),
        # Detection saved its manifest before rendering began, so only the render reruns
        "rendering": (JobStatus.QUEUED, JobType.RENDER_ONLY),
        "completed": (JobStatus.COMPLETED, JobType.FULL),
        "cancelled": (JobStatus.CANCELLED, JobType.FULL),
    }


def test_job_that_keeps_dying_with_the_process_fails_instead_of_looping(tmp_path) -> None:
    # Production: job-8059475bcf (a 4K film) OOMKilled the pod ~12 times in a row on 2026-12-06
    from cleanflix.db import MAX_INTERRUPTIONS, CleanFlixDB
    from cleanflix.models import JobRecord, JobStatus

    db = CleanFlixDB(tmp_path / "cf.db")
    db.create_job(JobRecord(id="j", media_id="m", media_kind=MediaKind.MOVIE, display_name="M"))
    for _ in range(MAX_INTERRUPTIONS):
        db.update_job("j", status=JobStatus.RENDERING)
        assert db.requeue_interrupted_jobs() == (["j"], [])

    db.update_job("j", status=JobStatus.RENDERING)
    assert db.requeue_interrupted_jobs() == ([], ["j"])
    job, _ = db.get_job("j")
    assert job.status == JobStatus.FAILED
    assert "out of memory" in job.error


def test_db_adds_interruptions_column_to_an_existing_jobs_table(tmp_path) -> None:
    import sqlite3

    from cleanflix.db import CleanFlixDB

    CleanFlixDB(tmp_path / "cf.db")
    with sqlite3.connect(tmp_path / "cf.db") as conn:
        conn.execute("ALTER TABLE jobs DROP COLUMN interruptions")

    db = CleanFlixDB(tmp_path / "cf.db")
    assert db.requeue_interrupted_jobs() == ([], [])


def test_cpu_budget_honors_env_override(monkeypatch) -> None:
    from cleanflix.config import cpu_budget

    monkeypatch.setenv("CLEANFLIX_CPU_THREADS", "4")
    assert cpu_budget() == 4
    monkeypatch.setenv("CLEANFLIX_CPU_THREADS", "not-a-number")
    assert cpu_budget() >= 1


def test_apply_x265_caps_strips_aliases_so_avdictionary_cannot_resurrect_pools() -> None:
    # Regression: source HEVC SEI had frame-threads=6:numa-pools=32; appending pools=6:frame-threads=2
    # triggered FFmpeg AVDictionary's overwrite-swap, moving pools=6 before numa-pools=32 so x265
    # still spawned 32 threads.
    import subprocess
    import sys

    from cleanflix.render.video import _apply_x265_caps

    source = "cpuid=1111039:frame-threads=6:numa-pools=32:rc-lookahead=80:lookahead_threads=4:crf=16.0"
    capped = _apply_x265_caps(source, pools=4)
    keys = [p.split("=", 1)[0] for p in capped.split(":")]
    assert "numa-pools" not in keys
    assert "lookahead_threads" not in keys
    assert keys.count("pools") == 1
    assert keys.count("frame-threads") == 1
    assert keys.count("rc-lookahead") == 1
    assert "pools=4:frame-threads=2:rc-lookahead=20" in capped
    assert "crf=16.0" in capped

    # Verify against real PyAV/libx265 when installed
    probe_code = f"""
import av, numpy as np
from fractions import Fraction
cc = av.CodecContext.create("hevc", "w")
cc.options.update({{"crf": "20", "x265-params": {("log-level=2:" + capped)!r}}})
cc.width, cc.height, cc.pix_fmt = 320, 240, "yuv420p"
cc.time_base = Fraction(1, 24)
cc.thread_type = "FRAME"
cc.encode(av.VideoFrame.from_ndarray(np.zeros((240, 320, 3), np.uint8), format="rgb24").reformat(format="yuv420p"))
cc.encode(None)
"""
    res = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    if res.returncode == 0:
        combined = res.stdout + res.stderr
        assert "Thread pool created using 4 threads" in combined, combined
        assert "frame threads / pool features       : 2" in combined, combined


def test_try_smartcut_runs_in_isolated_subprocess(tmp_path, monkeypatch, capfd) -> None:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("smartcut") is None:
        return

    from cleanflix.render.video import _try_smartcut

    src_mkv = tmp_path / "src.mkv"
    out_mkv = tmp_path / "out.mkv"
    # Tiny 3-second HEVC clip with source SEI carrying numa-pools=32 and frame-threads=6.
    # Cut mid-GOP (0.5s and 1.5s on a 1s keyint) so smartcut must re-encode with libx265.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=2:keyint=24:min-keyint=24:numa-pools=32:frame-threads=6:rc-lookahead=40",
            "-c:a",
            "aac",
            str(src_mkv),
        ],
        check=True,
    )
    capfd.readouterr()
    monkeypatch.setenv("CLEANFLIX_CPU_THREADS", "4")
    assert _try_smartcut(src_mkv, [(0.0, 0.5), (1.5, 3.0)], out_mkv) is True
    assert out_mkv.exists() and out_mkv.stat().st_size > 0
    captured = capfd.readouterr()
    combined = captured.out + captured.err
    assert "Thread pool created using 4 threads" in combined, combined
    assert "frame threads / pool features       : 2" in combined, combined
    assert "Lookahead / bframes / badapt        : 20" in combined, combined


def test_no_deployment_specifics_in_defaults_or_source(monkeypatch) -> None:
    """Hostnames, IPs, domains, and credentials must come from CLEANFLIX_* env vars, never code defaults."""
    import re
    from pathlib import Path
    from urllib.parse import urlparse

    for key in list(__import__("os").environ):
        if key.startswith("CLEANFLIX_"):
            monkeypatch.delenv(key, raising=False)

    assert Settings.model_config.get("env_prefix") == "CLEANFLIX_", (
        "Settings must read configuration from CLEANFLIX_* environment variables"
    )
    defaults = Settings(_env_file=None)

    for field_name in ("app_origin", "plex_url", "vlm_base_url", "radarr_url", "sonarr_url"):
        val = getattr(defaults, field_name)
        if not val:
            continue
        host = urlparse(val).hostname or ""
        assert host in {"localhost", "127.0.0.1"}, (
            f"Settings.{field_name} defaults to {val!r} (host {host!r}); "
            "deployment hostnames/IPs/domains must come from CLEANFLIX_* env vars, never code defaults"
        )

    for secret_field in (
        "ssh_host",
        "ssh_key_path",
        "ssh_known_hosts_path",
        "plex_token",
        "plex_owner_id",
        "webhook_token",
        "radarr_api_key",
        "sonarr_api_key",
    ):
        assert getattr(defaults, secret_field) == "", (
            f"Settings.{secret_field} must default to empty string; credentials and hosts belong in CLEANFLIX_* env vars"
        )
    assert defaults.vlm_api_key in {"", "not-needed"}

    repo_root = Path(__file__).resolve().parent.parent
    forbidden_re = re.compile(
        r"(?:"
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        r"|[a-z0-9-]+\.(?:mau\.guru|mauza\.net|ts\.net)\b"
        r"|https?://(?:unraid|litellm)(?:[:/]|$)"
        r")",
        re.IGNORECASE,
    )
    scan_paths: list[Path] = []
    for sub in ("cleanflix", "frontend/src"):
        base = repo_root / sub
        if base.is_dir():
            scan_paths.extend(
                p
                for p in base.rglob("*")
                if p.is_file() and p.suffix in {".py", ".ts", ".tsx", ".js", ".jsx"}
            )
    for top in ("Dockerfile", "docker-entrypoint.sh"):
        p = repo_root / top
        if p.is_file():
            scan_paths.append(p)

    offenders: list[str] = []
    for path in sorted(scan_paths):
        rel = path.relative_to(repo_root)
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in forbidden_re.finditer(text):
            offenders.append(f"{rel}: {m.group(0)!r}")
    assert not offenders, (
        "Deployment-specific IPs/hostnames/domains found in repo source "
        "(use CLEANFLIX_* env vars instead):\n  " + "\n  ".join(offenders)
    )


def test_source_roots_never_written_to_and_tv_never_uses_editions(tmp_path) -> None:
    """Source roots (Radarr/Sonarr) must stay read-only; Movies use Plex Editions, TV episodes never do."""
    import ast
    from pathlib import Path

    from cleanflix.media_io import publish_clean_file, stage_source_file

    movies_src = tmp_path / "Movies"
    movies_clean = tmp_path / "Movies-Clean"
    tv_src = tmp_path / "TV"
    tv_clean = tmp_path / "TV-Clean"
    work_dir = tmp_path / "work"
    (movies_src / "Demo (2024)").mkdir(parents=True)
    (tv_src / "My Show (2023)" / "Season 01").mkdir(parents=True)
    src_movie = movies_src / "Demo (2024)" / "Demo (2024).mkv"
    src_ep = tv_src / "My Show (2023)" / "Season 01" / "My Show - S01E02 - Pilot.mkv"
    src_movie.write_bytes(b"original-movie-bytes")
    src_ep.write_bytes(b"original-episode-bytes")

    settings = Settings(
        _env_file=None,
        media_transport="local",
        movies_source_root=str(movies_src),
        movies_clean_root=str(movies_clean),
        tv_source_root=str(tv_src),
        tv_clean_root=str(tv_clean),
        work_dir=work_dir,
        data_dir=tmp_path / "data",
    )

    # 1. Output path shape & separation from source roots (including traversal-like titles).
    movie_item = media_item_from_path(src_movie)
    movie_out = Path(compute_clean_output_path(movie_item, settings))
    assert movie_out.is_relative_to(movies_clean), f"Movie output {movie_out} must be under movies_clean_root"
    assert not movie_out.is_relative_to(movies_src), (
        f"Movie output {movie_out} must never land in movies_source_root"
    )
    assert "{edition-Clean}" in movie_out.parent.name and "{edition-Clean}.mkv" in movie_out.name

    tricky_movie = MediaItem(
        media_id="m:x", kind=MediaKind.MOVIE, title="../../Movies/Evil", year=2024, source_path=str(src_movie)
    )
    tricky_out = Path(compute_clean_output_path(tricky_movie, settings)).resolve()
    assert tricky_out.is_relative_to(movies_clean.resolve())
    assert not tricky_out.is_relative_to(movies_src.resolve())

    ep_item = media_item_from_path(src_ep)
    ep_out = Path(compute_clean_output_path(ep_item, settings, edition_name="Clean"))
    assert ep_out.is_relative_to(tv_clean), f"TV output {ep_out} must be under tv_clean_root"
    assert not ep_out.is_relative_to(tv_src), f"TV output {ep_out} must never land in tv_source_root"
    assert "{edition-" not in str(ep_out), (
        f"TV episode output {ep_out} must not use Plex Editions (Plex does not support Editions on episodes)"
    )
    assert ep_out.parent.name == "Season 01" and ep_out.suffix == ".mkv"

    # 2. Staging + publishing leaves source roots completely untouched.
    staged = stage_source_file(str(src_movie), work_dir, settings)
    assert staged == src_movie
    local_clean = tmp_path / "clean.mkv"
    local_clean.write_bytes(b"clean-movie-bytes")
    publish_clean_file(local_clean, str(movie_out), settings)
    assert src_movie.read_bytes() == b"original-movie-bytes"
    assert sorted(p.relative_to(movies_src) for p in movies_src.rglob("*")) == [
        Path("Demo (2024)"),
        Path("Demo (2024)/Demo (2024).mkv"),
    ]
    assert movie_out.read_bytes() == b"clean-movie-bytes"

    # 3. Static check: movies_source_root / tv_source_root are never referenced in render/publish code.
    repo_root = Path(__file__).resolve().parent.parent
    for py_path in sorted((repo_root / "cleanflix").rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        if rel in {"cleanflix/config.py", "cleanflix/plex_client.py"}:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"movies_source_root", "tv_source_root"}:
                raise AssertionError(
                    f"{rel}:{node.lineno} accesses {node.attr}; source roots belong to Radarr/Sonarr and must never be written to"
                )

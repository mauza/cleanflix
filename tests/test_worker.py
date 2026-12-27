"""The job queue: nothing half-checked is published, and the user's decisions and cancels stick."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cleanflix import worker as worker_module
from cleanflix.config import Settings
from cleanflix.db import CleanFlixDB
from cleanflix.eta import with_eta
from cleanflix.gpu_guard import GpuStatus
from cleanflix.models import (
    AudioAction,
    AudioHit,
    FilterManifest,
    FilterProfile,
    JobRecord,
    JobStage,
    JobStatus,
    JobType,
    MediaItem,
    MediaKind,
    ProfanityCategory,
    RenderPlan,
    UserOverride,
    VisualCategory,
    VisualInterval,
)
from cleanflix.render.plan import compile_render_plan, count_changes
from cleanflix.worker import CleanFlixWorker, summarize

MEDIA = MediaItem(
    media_id="plex:1",
    kind=MediaKind.MOVIE,
    title="Film",
    source_path="/media/Movies/Film.mkv",
    duration_sec=6000.0,
    file_size=8_000_000_000,
)


def _hit(id_: str, start: float, term: str = "fuck", category=ProfanityCategory.F_WORD) -> AudioHit:
    return AudioHit(
        id=id_, start_sec=start, end_sec=start + 0.4, word=term, matched_term=term, category=category
    )


def _scene(id_: str, start: float, end: float) -> VisualInterval:
    return VisualInterval(id=id_, start_sec=start, end_sec=end, category=VisualCategory.EXPLICIT_NUDITY)


def _job(id_: str = "j1", media_id: str = MEDIA.media_id, **fields) -> JobRecord:
    return JobRecord(id=id_, media_id=media_id, media_kind=MediaKind.MOVIE, display_name="Film", **fields)


def _payload() -> dict:
    return {"media": MEDIA.model_dump(mode="json")}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db = CleanFlixDB(tmp_path / "cf.db")
    settings = Settings(data_dir=tmp_path / "data", work_dir=tmp_path / "work")
    gpu = GpuStatus(True, "gpu", 24000, 1000, 23000, True, True, "ready")
    monkeypatch.setattr(worker_module, "check_gpu_guard", lambda *a, **k: gpu)
    monkeypatch.setattr(worker_module, "vision_ready", lambda _settings: True)

    def stage(source, dest, _settings):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "film.mkv").touch()
        return dest / "film.mkv"

    monkeypatch.setattr(worker_module, "stage_source_file", stage)
    return db, CleanFlixWorker(db, settings), gpu


def test_a_failed_check_publishes_nothing(setup, monkeypatch) -> None:
    db, worker, _ = setup

    def broken(*args, **kwargs):
        raise RuntimeError("vision model unavailable")

    monkeypatch.setattr(worker_module, "run_detection", broken)
    monkeypatch.setattr(
        worker_module, "run_render", lambda *a, **k: pytest.fail("rendered an unchecked film")
    )
    db.create_job(_job(), _payload())
    assert worker.process_one()
    job, _ = db.get_job("j1")
    assert job.status == JobStatus.FAILED and "nothing was published" in job.stage_message
    assert "vision model" in job.error
    assert db.get_manifest(MEDIA.media_id) is None
    assert list(worker.settings.work_dir.iterdir()) == []


def test_a_film_waits_while_the_vision_model_is_offline(setup, monkeypatch) -> None:
    db, worker, _ = setup
    monkeypatch.setattr(worker_module, "vision_ready", lambda _settings: False)
    monkeypatch.setattr(worker_module, "run_detection", lambda *a, **k: pytest.fail("started blind"))
    db.create_job(_job(), _payload())
    assert not worker.process_one()
    job, _ = db.get_job("j1")
    assert job.status == JobStatus.WAITING_GPU and "scene checker" in job.stage_message


def test_a_full_job_copies_the_film_once_and_records_what_it_published(setup, monkeypatch) -> None:
    db, worker, _ = setup
    videos = []

    def detect(media, settings, *, local_video, **kwargs):
        videos.append(local_video)
        return FilterManifest(media=media, audio_hits=[_hit("a", 10), _hit("b", 50)])

    def render(manifest, profile, settings, *, local_video, progress_cb, **kwargs):
        videos.append(local_video)
        progress_cb(0.88, "Publishing")
        return "/media/Movies-Clean/Film.mkv", compile_render_plan(manifest, profile), []

    monkeypatch.setattr(worker_module, "run_detection", detect)
    monkeypatch.setattr(worker_module, "run_render", render)
    db.create_job(_job(), _payload())
    worker.process_one()
    job, _ = db.get_job("j1")
    assert (job.status, job.stage_message) == (JobStatus.COMPLETED, "2 words muted. No scenes removed.")
    assert list(job.stage_started) == list(JobStage) and job.finished_at
    assert videos[0] == videos[1] and not videos[0].exists()

    manifest = db.get_manifest(MEDIA.media_id)
    assert count_changes(manifest.published, compile_render_plan(manifest, FilterProfile())) == 0
    keep = UserOverride(target_id="a", target_type="audio", force_action="keep")
    manifest = db.update_overrides(MEDIA.media_id, [keep], db.get_manifest(MEDIA.media_id).created_at)
    assert count_changes(manifest.published, compile_render_plan(manifest, FilterProfile())) == 1


def test_cancelling_a_running_job_stops_it_and_stays_cancelled(setup, monkeypatch) -> None:
    db, worker, _ = setup

    def detect(media, settings, *, progress_cb, **kwargs):
        progress_cb(0.1, "Reading the picture")
        assert db.cancel_job("j1")
        try:
            progress_cb(0.2, "Reading the picture")
        except Exception:  # As the speech engines do before trying the next one
            pass
        pytest.fail("kept working after the cancel")

    monkeypatch.setattr(worker_module, "run_detection", detect)
    db.create_job(_job(), _payload())
    worker.process_one()
    assert db.get_job("j1")[0].status == JobStatus.CANCELLED


def test_a_job_waiting_for_the_gpu_does_not_block_an_update_that_needs_none(setup, monkeypatch) -> None:
    db, worker, gpu = setup
    gpu.can_run_cuda = False
    monkeypatch.setattr(worker_module, "run_render", lambda *a, **k: ("/x.mkv", _empty_plan(), []))
    db.save_manifest(FilterManifest(media=MEDIA))
    db.create_job(_job("scan", media_id="plex:2"), _payload())
    db.create_job(_job("update", job_type=JobType.RENDER_ONLY), _payload())
    assert worker.process_one()
    assert db.get_job("scan")[0].status == JobStatus.WAITING_GPU
    assert db.get_job("update")[0].status == JobStatus.COMPLETED


def _empty_plan() -> RenderPlan:
    return RenderPlan(media_id=MEDIA.media_id, profile_id="default", duration_sec=1.0)


def test_the_same_request_twice_is_one_job(setup) -> None:
    db, _, _ = setup
    first = db.create_job(_job("a"))
    assert db.create_job(_job("b")).id == first.id
    update = db.create_job(_job("c", job_type=JobType.RENDER_ONLY))
    assert update.id == "c"
    # Once it runs, a new update may carry newer decisions and must queue behind it
    db.update_job("c", status=JobStatus.RENDERING)
    assert db.create_job(_job("d", job_type=JobType.RENDER_ONLY)).id == "d"


def test_decisions_survive_a_rescan_and_clearing_the_last_one(setup) -> None:
    db, _, _ = setup
    db.save_manifest(
        FilterManifest(
            media=MEDIA,
            audio_hits=[_hit("a1", 10), _hit("a2", 20), _hit("gone", 99)],
            visual_intervals=[_scene("v1", 100, 130)],
            overrides=[
                UserOverride(target_id="a2", target_type="audio", force_action="keep"),
                UserOverride(target_id="gone", target_type="audio", force_action="filter"),
                UserOverride(target_id="v1", target_type="visual", force_action="keep"),
            ],
        )
    )
    rescan = FilterManifest(
        media=MEDIA,
        audio_hits=[_hit("n1", 10.1), _hit("n2", 20.2)],
        visual_intervals=[_scene("n3", 104, 128)],
    )
    saved = db.save_new_scan(rescan)
    assert {o.target_id: o.force_action for o in saved.overrides} == {
        "n2": "keep",
        "gone": "filter",
        "n3": "keep",
    }
    assert [h.id for h in saved.audio_hits] == ["n1", "n2", "gone"]
    assert db.update_overrides(MEDIA.media_id, [], saved.created_at).overrides == []
    assert db.get_manifest(MEDIA.media_id).overrides == []


def test_keeping_a_scene_covers_every_detection_of_it_but_not_new_footage(setup) -> None:
    db, _, _ = setup
    keep = [UserOverride(target_id=i, target_type="visual", force_action="keep") for i in ("a", "b", "c")]
    scenes = [_scene("a", 100, 130), _scene("b", 110, 132), _scene("c", 500, 510)]
    old = db.save_manifest(FilterManifest(media=MEDIA, visual_intervals=scenes, overrides=keep))
    rescan = [_scene("n1", 101, 131), _scene("n2", 112, 130), _scene("n3", 505, 560)]
    saved = db.save_new_scan(FilterManifest(media=MEDIA, visual_intervals=rescan))
    assert {o.target_id for o in saved.overrides} == {"n1", "n2"}
    # A page that still shows the old scan must not overwrite what was carried over
    with pytest.raises(ValueError, match="checked again"):
        db.update_overrides(MEDIA.media_id, [], old.created_at)
    assert len(db.get_manifest(MEDIA.media_id).overrides) == 2


def test_an_adjusted_cut_does_not_leave_newly_found_footage_in(setup) -> None:
    db, _, _ = setup
    cut = UserOverride(
        target_id="a", target_type="visual", force_action="filter", start_sec=102.0, end_sec=131.0
    )
    db.save_manifest(FilterManifest(media=MEDIA, visual_intervals=[_scene("a", 100, 130)], overrides=[cut]))
    saved = db.save_new_scan(FilterManifest(media=MEDIA, visual_intervals=[_scene("n", 100.5, 190)]))
    (skip,) = compile_render_plan(saved, FilterProfile()).skip_intervals
    assert skip.start_sec == 102.0 and skip.end_sec >= 190
    # A cut the user made longer than the scene stays that long
    wider = [cut.model_copy(update={"target_id": "n", "start_sec": 80.0, "end_sec": 220.0})]
    db.update_overrides(MEDIA.media_id, wider, saved.created_at)
    saved = db.save_new_scan(FilterManifest(media=MEDIA, visual_intervals=[_scene("m", 95, 205)]))
    (skip,) = compile_render_plan(saved, FilterProfile()).skip_intervals
    assert (skip.start_sec, skip.end_sec) == (80.0, 220.0)


def test_first_edit_of_an_older_clean_copy_counts_as_a_change(setup) -> None:
    db, _, _ = setup
    media = MEDIA.model_copy(update={"clean_output_path": "/clean/Film.mkv"})
    db.save_manifest(FilterManifest(media=media, audio_hits=[_hit("a", 10), _hit("b", 50)]))
    keep = UserOverride(target_id="a", target_type="audio", force_action="keep")
    saved = db.update_overrides(MEDIA.media_id, [keep], db.get_manifest(MEDIA.media_id).created_at)
    assert count_changes(saved.published, compile_render_plan(saved, FilterProfile())) == 1


def test_rule_changes_that_alter_the_copy_count_as_changes() -> None:
    manifest = FilterManifest(media=MEDIA, audio_hits=[_hit("a", 10)])
    before = compile_render_plan(manifest, FilterProfile())
    assert count_changes(before, compile_render_plan(manifest, FilterProfile())) == 0
    assert count_changes(before, compile_render_plan(manifest, FilterProfile(mute_pad_after_ms=400))) == 1
    assert count_changes(before, compile_render_plan(manifest, FilterProfile(scrub_subtitles=False))) == 1


def test_words_muted_by_hand_follow_the_chosen_way_of_muting() -> None:
    profile = FilterProfile(custom_block_words=["heck"])
    profile.audio_rules = {
        c: AudioAction.KEEP if a == AudioAction.KEEP else AudioAction.MUTE_HARD
        for c, a in profile.audio_rules.items()
    }
    hits = [_hit("a", 10, "damn", ProfanityCategory.MILD), _hit("b", 50, "heck", ProfanityCategory.CUSTOM)]
    force = UserOverride(target_id="a", target_type="audio", force_action="filter")
    plan = compile_render_plan(FilterManifest(media=MEDIA, audio_hits=hits, overrides=[force]), profile)
    assert [w.action for w in plan.mute_windows] == [AudioAction.MUTE_HARD] * 2


def test_words_that_run_together_keep_every_id_and_the_stronger_mute() -> None:
    profile = FilterProfile()
    profile.audio_rules[ProfanityCategory.S_WORD] = AudioAction.MUTE_HARD
    hits = [_hit("a", 10.0), _hit("b", 10.5, "shit", ProfanityCategory.S_WORD)]
    plan = compile_render_plan(FilterManifest(media=MEDIA, audio_hits=hits), profile)
    assert [(w.source_ids, w.action) for w in plan.mute_windows] == [(["a", "b"], AudioAction.MUTE_HARD)]
    assert plan.total_muted_count == 2
    assert summarize(plan) == "2 words muted. No scenes removed."


def test_time_left_uses_past_speed_and_counts_the_queue_ahead(setup) -> None:
    db, _, _ = setup
    for i in range(3):
        db.create_job(_job(f"old{i}", media_id=f"plex:{i + 10}"), _payload())
        db.update_job(f"old{i}", status=JobStatus.DETECTING, stage=JobStage.CHECK)
        db.update_job(f"old{i}", status=JobStatus.COMPLETED)
        start, end = datetime.now(UTC) - timedelta(seconds=600), datetime.now(UTC)
        with db._connect() as conn:
            conn.execute(
                "UPDATE jobs SET stage_started_json = json_object('check', ?), finished_at = ? WHERE id = ?",
                (start.isoformat(), end.isoformat(), f"old{i}"),
            )
    db.create_job(_job("a"), _payload())
    db.create_job(_job("b", media_id="plex:3"), _payload())
    eta = {j.id: j.eta_sec for j in with_eta(db, db.list_jobs())}
    # copy 50 s + check 600 s (measured) + make 120 s + send 100 s
    assert eta["a"] == pytest.approx(870, abs=3) and eta["b"] == pytest.approx(1740, abs=6)
    assert eta["old0"] is None

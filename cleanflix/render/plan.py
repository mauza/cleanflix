"""Compile FilterManifest + FilterProfile + UserOverrides into a deterministic RenderPlan."""

from __future__ import annotations

from cleanflix.models import (
    AudioAction,
    FilterManifest,
    FilterProfile,
    MuteWindow,
    ProfanityCategory,
    RenderPlan,
    SkipInterval,
    UserOverride,
    VisualAction,
    VisualCategory,
)


def _merge_skip_intervals(intervals: list[SkipInterval], merge_gap_sec: float) -> list[SkipInterval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda iv: (iv.start_sec, iv.end_sec))
    merged: list[SkipInterval] = [ordered[0].model_copy(deep=True)]
    for iv in ordered[1:]:
        prev = merged[-1]
        if iv.start_sec <= prev.end_sec + merge_gap_sec:
            prev.end_sec = max(prev.end_sec, iv.end_sec)
            for c in iv.categories:
                if c not in prev.categories:
                    prev.categories.append(c)
            prev.source_ids.extend(iv.source_ids)
            if iv.reason and iv.reason not in prev.reason:
                prev.reason = f"{prev.reason}; {iv.reason}" if prev.reason else iv.reason
        else:
            merged.append(iv.model_copy(deep=True))
    return merged


def _compute_keep_segments(
    duration_sec: float,
    skips: list[SkipInterval],
    min_segment_sec: float = 0.2,
) -> list[tuple[float, float]]:
    if duration_sec <= 0:
        return []
    if not skips:
        return [(0.0, round(duration_sec, 3))]

    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for sk in skips:
        if sk.start_sec - cursor >= min_segment_sec:
            keeps.append((round(cursor, 3), round(sk.start_sec, 3)))
        cursor = max(cursor, sk.end_sec)
    if duration_sec - cursor >= min_segment_sec:
        keeps.append((round(cursor, 3), round(duration_sec, 3)))
    return keeps


# When words run together, the mute that removes the most sound wins
_MUTE_STRENGTH = [AudioAction.MUTE_CENTER, AudioAction.MUTE_VOCAL, AudioAction.MUTE_HARD]


def _merge_mute_windows(windows: list[MuteWindow], merge_gap_sec: float = 0.08) -> list[MuteWindow]:
    if not windows:
        return []
    ordered = sorted(windows, key=lambda w: (w.start_sec, w.end_sec))
    merged: list[MuteWindow] = [ordered[0].model_copy(deep=True)]
    for w in ordered[1:]:
        prev = merged[-1]
        if w.start_sec <= prev.end_sec + merge_gap_sec:
            prev.end_sec = max(prev.end_sec, w.end_sec)
            prev.action = max(prev.action, w.action, key=_MUTE_STRENGTH.index)
            prev.source_ids.extend(i for i in w.source_ids if i not in prev.source_ids)
            if w.word not in prev.word:
                prev.word = f"{prev.word} / {w.word}"
        else:
            merged.append(w.model_copy(deep=True))
    return merged


def _subtract_skips_from_mute(
    start: float,
    end: float,
    skips: list[SkipInterval],
) -> list[tuple[float, float]]:
    """Remove any sub-range of a mute window that is already deleted by a skip interval."""
    pieces = [(start, end)]
    for sk in skips:
        next_pieces: list[tuple[float, float]] = []
        for ps, pe in pieces:
            if sk.end_sec <= ps or sk.start_sec >= pe:
                next_pieces.append((ps, pe))
            else:
                if ps < sk.start_sec:
                    next_pieces.append((ps, sk.start_sec))
                if pe > sk.end_sec:
                    next_pieces.append((sk.end_sec, pe))
        pieces = [(round(a, 3), round(b, 3)) for a, b in next_pieces if b - a >= 0.05]
    return pieces


def compile_render_plan(manifest: FilterManifest, profile: FilterProfile) -> RenderPlan:
    """Deterministically compile a FilterManifest + FilterProfile (+ user overrides) into a RenderPlan."""
    duration = float(manifest.media.duration_sec or 0.0)
    overrides_by_id: dict[str, UserOverride] = {ov.target_id: ov for ov in manifest.overrides}
    allow_words = {w.strip().lower() for w in profile.custom_allow_words if w.strip()}
    block_words = {w.strip().lower() for w in profile.custom_block_words if w.strip()}

    # 1. Visual skip intervals
    raw_skips: list[SkipInterval] = []
    for iv in manifest.visual_intervals:
        ov = overrides_by_id.get(iv.id)
        if ov and ov.force_action == "keep":
            continue
        if ov and ov.force_action == "filter":
            should_skip = True
        else:
            if iv.category == VisualCategory.FALSE_POSITIVE:
                continue
            action = profile.visual_rules.get(iv.category, VisualAction.KEEP)
            should_skip = action == VisualAction.SKIP and iv.confidence >= profile.min_visual_confidence

        if not should_skip:
            continue

        s = (
            ov.start_sec
            if (ov and ov.start_sec is not None)
            else max(0.0, iv.start_sec - profile.skip_pad_before_sec)
        )
        e = ov.end_sec if (ov and ov.end_sec is not None) else (iv.end_sec + profile.skip_pad_after_sec)
        if duration > 0:
            e = min(duration, e)
        if e - s < 0.2:
            continue

        raw_skips.append(
            SkipInterval(
                start_sec=round(s, 3),
                end_sec=round(e, 3),
                categories=[iv.category],
                source_ids=[iv.id],
                reason=iv.vlm_description or iv.category.value,
            )
        )

    skips = _merge_skip_intervals(raw_skips, merge_gap_sec=profile.merge_gap_sec)
    keep_segments = _compute_keep_segments(duration, skips) if duration > 0 else []

    # 2. Audio mute windows. Words muted by hand or by the user's own list follow the chosen way of muting
    own_words = profile.audio_rules.get(ProfanityCategory.CUSTOM, AudioAction.KEEP)
    if own_words == AudioAction.KEEP:
        own_words = AudioAction.MUTE_VOCAL
    pad_before = profile.mute_pad_before_ms / 1000.0
    pad_after = profile.mute_pad_after_ms / 1000.0
    raw_mutes: list[MuteWindow] = []

    for hit in manifest.audio_hits:
        ov = overrides_by_id.get(hit.id)
        term_lower = hit.matched_term.lower().strip()

        if ov and ov.force_action == "keep":
            continue
        if ov and ov.force_action == "filter":
            action = profile.audio_rules.get(hit.category, AudioAction.KEEP)
            if action == AudioAction.KEEP:
                action = own_words
        else:
            if term_lower in allow_words:
                continue
            if hit.llm_keep_reason and term_lower not in block_words:
                continue
            if hit.confidence < profile.min_audio_confidence and term_lower not in block_words:
                continue
            action = (
                own_words
                if term_lower in block_words
                else profile.audio_rules.get(hit.category, AudioAction.KEEP)
            )
            if action == AudioAction.KEEP:
                continue

        s = ov.start_sec if (ov and ov.start_sec is not None) else max(0.0, hit.start_sec - pad_before)
        e = ov.end_sec if (ov and ov.end_sec is not None) else (hit.end_sec + pad_after)
        if duration > 0:
            e = min(duration, e)

        for ps, pe in _subtract_skips_from_mute(s, e, skips):
            raw_mutes.append(
                MuteWindow(
                    start_sec=ps,
                    end_sec=pe,
                    action=action,
                    word=hit.word,
                    category=hit.category,
                    source_ids=[hit.id],
                )
            )

    mutes = _merge_mute_windows(raw_mutes)
    total_removed = round(sum(sk.end_sec - sk.start_sec for sk in skips), 3)

    return RenderPlan(
        media_id=manifest.media.media_id,
        profile_id=profile.id,
        duration_sec=duration,
        skip_intervals=skips,
        keep_segments=keep_segments,
        mute_windows=mutes,
        total_removed_sec=total_removed,
        total_muted_count=len({i for m in mutes for i in m.source_ids}),
        scrub_subtitles=profile.scrub_subtitles,
    )


def count_changes(published: RenderPlan, current: RenderPlan) -> int:
    """How many words and scenes would differ if the published copy were made again from the current plan."""

    def edits(plan: RenderPlan) -> dict[tuple[str, ...], tuple]:
        mutes = {(i,): (w.start_sec, w.end_sec, w.action) for w in plan.mute_windows for i in w.source_ids}
        return mutes | {tuple(s.source_ids): (s.start_sec, s.end_sec) for s in plan.skip_intervals}

    old, new = edits(published), edits(current)
    changed = sum(old.get(key) != new.get(key) for key in old.keys() | new.keys())
    return changed + (published.scrub_subtitles != current.scrub_subtitles)

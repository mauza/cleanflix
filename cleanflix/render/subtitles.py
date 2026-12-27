"""Subtitle profanity scrubbing and timeline resync across cut/skipped intervals."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from cleanflix.detect.audio import SrtCue, parse_srt_text
from cleanflix.models import AudioAction, AudioHit, FilterProfile, SkipInterval
from cleanflix.profanity import ProfanityMatcher, normalize_token

# How far a subtitle may be off from the speech it belongs to
SYNC_SEC = 1.0


def format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


def map_time_after_skips(t: float, skips: list[SkipInterval]) -> float:
    """Map an original timestamp to the new timeline after removing skip intervals."""
    removed = 0.0
    for sk in skips:
        if t >= sk.end_sec:
            removed += sk.end_sec - sk.start_sec
        elif t > sk.start_sec:
            removed += t - sk.start_sec
            break
        else:
            break
    return max(0.0, t - removed)


def transform_subtitles(
    cues: list[SrtCue],
    skips: list[SkipInterval],
    profile: FilterProfile,
    muted: Sequence[AudioHit] = (),
    kept: Sequence[AudioHit] = (),
) -> list[SrtCue]:
    """Scrub profanity from subtitles and shift timestamps across removed visual scenes.

    A word that was judged on the soundtrack (muted or kept) reads the way it sounds; the rules decide the rest.
    """
    active_cats = {cat for cat, act in profile.audio_rules.items() if act != AudioAction.KEEP}
    matcher = ProfanityMatcher(
        custom_block_words=profile.custom_block_words,
        custom_allow_words=profile.custom_allow_words,
    )

    # Words that go with a scene were not kept, and their subtitle can stick out of the cut
    kept = [h for h in kept if not any(h.start_sec < s.end_sec and h.end_sec > s.start_sec for s in skips)]

    def terms(hits: Sequence[AudioHit], cue: SrtCue) -> set[str]:
        near = [
            h for h in hits if h.end_sec > cue.start_sec - SYNC_SEC and h.start_sec < cue.end_sec + SYNC_SEC
        ]
        said = (t.split() for h in near for t in (h.word, h.matched_term))
        return {" ".join(filter(None, map(normalize_token, words))) for words in said} - {""}

    out: list[SrtCue] = []
    for cue in cues:
        new_start = map_time_after_skips(cue.start_sec, skips)
        new_end = map_time_after_skips(cue.end_sec, skips)
        # Drop cues completely eliminated by a skipped scene
        if new_end - new_start < 0.08:
            continue
        text = cue.text
        if profile.scrub_subtitles:
            text = matcher.scrub_text(text, active_cats, also=terms(muted, cue), never=terms(kept, cue))
        out.append(SrtCue(start_sec=round(new_start, 3), end_sec=round(new_end, 3), text=text))
    return out


def write_srt_file(cues: list[SrtCue], out_path: Path) -> Path:
    lines: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(cue.start_sec)} --> {format_srt_time(cue.end_sec)}")
        lines.append(cue.text)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def process_srt_file(
    src_srt: Path,
    out_srt: Path,
    skips: list[SkipInterval],
    profile: FilterProfile,
) -> Path:
    cues = parse_srt_text(src_srt.read_text(encoding="utf-8", errors="replace"))
    cleaned = transform_subtitles(cues, skips, profile)
    return write_srt_file(cleaned, out_srt)

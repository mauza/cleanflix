"""MovieContentFilter (MCF) open timestamp schema import/export."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from cleanflix.models import (
    AudioHit,
    FilterManifest,
    ProfanityCategory,
    VisualCategory,
    VisualInterval,
)

# Map MCF category names to CleanFlix categories
_MCF_VISUAL_MAP: dict[str, VisualCategory] = {
    "nudity": VisualCategory.EXPLICIT_NUDITY,
    "nudity.explicit": VisualCategory.EXPLICIT_NUDITY,
    "nudity.partial": VisualCategory.PARTIAL_NUDITY,
    "sex": VisualCategory.SEX_EXPLICIT,
    "sex.explicit": VisualCategory.SEX_EXPLICIT,
    "sex.implied": VisualCategory.SEX_IMPLIED,
    "kissing": VisualCategory.KISSING_PASSIONATE,
    "violence": VisualCategory.GORE_VIOLENCE,
    "gore": VisualCategory.GORE_VIOLENCE,
}

_MCF_AUDIO_MAP: dict[str, ProfanityCategory] = {
    "profanity": ProfanityCategory.F_WORD,
    "profanity.strong": ProfanityCategory.F_WORD,
    "profanity.f_word": ProfanityCategory.F_WORD,
    "profanity.s_word": ProfanityCategory.S_WORD,
    "profanity.slur": ProfanityCategory.SLUR,
    "profanity.blasphemy": ProfanityCategory.BLASPHEMY,
    "profanity.sexual": ProfanityCategory.SEXUAL_LANGUAGE,
    "profanity.mild": ProfanityCategory.MILD,
}


def parse_timestamp(value: str | float | int) -> float:
    """Parse seconds or HH:MM:SS.mmm into float seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def format_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, millis = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{millis:03d}"


def import_mcf_entries(
    data: dict[str, Any],
    offset_sec: float = 0.0,
) -> tuple[list[AudioHit], list[VisualInterval]]:
    """Import entries from an MCF-style JSON document into CleanFlix hits & intervals."""
    audio_hits: list[AudioHit] = []
    visual_intervals: list[VisualInterval] = []

    entries = data.get("entries") or data.get("filters") or []
    for item in entries:
        start = max(0.0, parse_timestamp(item["start"]) + offset_sec)
        end = max(start + 0.05, parse_timestamp(item["end"]) + offset_sec)
        cat_raw = str(item.get("category", "")).lower().strip()
        action_raw = str(item.get("action", "")).lower().strip()
        desc = str(item.get("description") or item.get("comment") or "")

        if action_raw == "mute" or cat_raw in _MCF_AUDIO_MAP:
            cat = _MCF_AUDIO_MAP.get(cat_raw, ProfanityCategory.CUSTOM)
            audio_hits.append(
                AudioHit(
                    id=f"mcf-a-{uuid.uuid4().hex[:8]}",
                    start_sec=round(start, 3),
                    end_sec=round(end, 3),
                    word=item.get("word") or desc or cat_raw,
                    matched_term=item.get("word") or cat_raw,
                    category=cat,
                    confidence=1.0,
                    context_text=desc,
                    source="mcf",
                    llm_verified=True,
                )
            )
        else:
            cat = _MCF_VISUAL_MAP.get(cat_raw, VisualCategory.SEX_EXPLICIT)
            visual_intervals.append(
                VisualInterval(
                    id=f"mcf-v-{uuid.uuid4().hex[:8]}",
                    start_sec=round(start, 3),
                    end_sec=round(end, 3),
                    category=cat,
                    confidence=1.0,
                    vlm_verified=True,
                    vlm_description=desc or f"Imported MCF ({cat_raw})",
                    source="mcf",
                )
            )

    return audio_hits, visual_intervals


def export_mcf(manifest: FilterManifest) -> dict[str, Any]:
    """Export a FilterManifest to MCF-compatible JSON."""
    entries: list[dict[str, Any]] = []
    for hit in manifest.audio_hits:
        entries.append(
            {
                "start": format_timestamp(hit.start_sec),
                "end": format_timestamp(hit.end_sec),
                "action": "mute",
                "category": f"profanity.{hit.category.value}",
                "word": hit.word,
                "description": hit.context_text,
            }
        )
    for iv in manifest.visual_intervals:
        if iv.category == VisualCategory.FALSE_POSITIVE:
            continue
        entries.append(
            {
                "start": format_timestamp(iv.start_sec),
                "end": format_timestamp(iv.end_sec),
                "action": "skip",
                "category": iv.category.value,
                "description": iv.vlm_description,
            }
        )
    entries.sort(key=lambda e: e["start"])
    return {
        "format": "cleanflix-mcf-v1",
        "title": manifest.media.display_name,
        "kind": manifest.media.kind.value,
        "imdb_id": manifest.media.imdb_id,
        "tmdb_id": manifest.media.tmdb_id,
        "duration_sec": manifest.media.duration_sec,
        "entries": entries,
    }


def load_mcf_file(path: Path, offset_sec: float = 0.0) -> tuple[list[AudioHit], list[VisualInterval]]:
    return import_mcf_entries(json.loads(path.read_text(encoding="utf-8")), offset_sec=offset_sec)

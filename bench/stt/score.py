"""Score bake-off transcripts against each film's subtitles with CleanFlix's own lexicon and hit logic.

A subtitle swear counts as heard when a model hit of the same word (CleanFlix's pairing rule) starts within
1 s of its cue. Hits with no subtitle swear are "extra": "shared" when two other models heard the same word
there too (likely a real swear the subtitles left out), else "lone" (likely a mishearing).
Timing error is each model's distance from the median start of all models that heard that swear.
usage: score.py FILM [FILM ...]   (films under ~/.cache/cleanflix-stt-bench/films/, outputs in out/<film>/)
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from cleanflix.detect.audio import _SDH_RE, TimedWord, _same_word, hits_from_words, parse_srt_text
from cleanflix.models import ProfanityCategory
from cleanflix.profanity import ProfanityMatcher

ROOT = Path.home() / ".cache/cleanflix-stt-bench"
SLACK = 1.0
STRONG = {ProfanityCategory.F_WORD, ProfanityCategory.S_WORD, ProfanityCategory.SEXUAL_LANGUAGE}
matcher = ProfanityMatcher()


def family(arm: str) -> str:
    """Arms that must not vouch for each other: repeat runs (arm@r2) and variants of one model family."""
    base = arm.split("@")[0]
    return base.split("_")[0]


def truth(film: str) -> list[SimpleNamespace]:
    cues = parse_srt_text((ROOT / "films" / film / "subs.srt").read_text(errors="replace"))
    out = []
    for c in cues:
        tokens = _SDH_RE.sub(" ", c.text).split()
        for m in matcher.match_tokens(tokens):
            out.append(
                SimpleNamespace(s=c.start_sec, e=c.end_sec, matched_term=m.matched_term, category=m.category)
            )
    return out


def model_hits(path: Path) -> tuple[dict, list]:
    data = json.loads(path.read_text())
    words = [
        TimedWord(w["w"], w["s"], w["e"], w["p"] if w.get("p") is not None else 0.9) for w in data["words"]
    ]
    return data, hits_from_words(sorted(words, key=lambda w: w.start_sec), matcher)


def pair(gt: list, hits: list, slack: float = SLACK) -> dict[int, int]:
    """One-to-one gt index -> hit index, closest pairs first."""
    cands = []
    for gi, g in enumerate(gt):
        for hi, h in enumerate(hits):
            dist = max(0.0, g.s - h.start_sec, h.start_sec - g.e)
            if dist <= slack and _same_word(g, h):
                cands.append((dist, gi, hi))
    done_g, done_h, out = set(), set(), {}
    for _, gi, hi in sorted(cands):
        if gi not in done_g and hi not in done_h:
            out[gi] = hi
            done_g.add(gi)
            done_h.add(hi)
    return out


def score(film: str) -> list[dict]:
    gt = truth(film)
    chunks = json.loads((ROOT / "films" / film / "chunks.json").read_text())
    inside = [i for i, g in enumerate(gt) if any(s <= g.e + SLACK and e >= g.s - SLACK for s, e in chunks)]
    arms = {p.stem: model_hits(p) for p in sorted((ROOT / "out" / film).glob("*.json"))}
    pairs = {a: pair(gt, hits) for a, (_, hits) in arms.items()}
    rows = []
    for arm, (data, hits) in arms.items():
        matched = pairs[arm]
        heard_hi = set(matched.values())
        extra = [h for i, h in enumerate(hits) if i not in heard_hi]
        fams = len({family(oa) for oa in arms if family(oa) != family(arm) and "@" not in oa})

        def vouched(h) -> bool:
            # Heard by at least two other model families (each family counted once)
            near = {
                family(oa)
                for oa, (_, ohits) in arms.items()
                if family(oa) != family(arm)
                and "@" not in oa
                and any(abs(o.start_sec - h.start_sec) <= SLACK and _same_word(o, h) for o in ohits)
            }
            return len(near) >= min(2, fams)

        shared = sum(1 for h in extra if vouched(h))
        errs = []
        for gi, hi in matched.items():
            starts = [arms[a][1][p[gi]].start_sec for a, p in pairs.items() if gi in p and "@" not in a]
            if len(starts) >= 3:
                errs.append(abs(hits[hi].start_sec - statistics.median(starts)))
        strong = [i for i, g in enumerate(gt) if g.category in STRONG]
        rows.append(
            {
                "film": film,
                "arm": arm,
                "gt": len(gt),
                "heard": len(matched),
                "heard_3s": len(pair(gt, hits, 3.0)),
                "inside_gt": len(inside),
                "inside_heard": sum(1 for i in inside if i in matched),
                "strong_gt": len(strong),
                "strong_heard": sum(1 for i in strong if i in matched),
                "extra_shared": shared,
                "extra_lone": len(extra) - shared,
                "timing_med_ms": round(1000 * statistics.median(errs)) if errs else None,
                "timing_p90_ms": round(1000 * statistics.quantiles(errs, n=10)[-1])
                if len(errs) >= 10
                else None,
                "words": len(data["words"]),
                "wall_sec": data.get("wall_sec"),
                "peak_vram_mb": data.get("smi_peak_vram_mb"),
                "failed_chunks": data.get("failed_chunks"),
                "missed": [(round(g.s, 1), g.matched_term) for i, g in enumerate(gt) if i not in matched],
                "lone": [(round(h.start_sec, 1), h.word) for h in extra if not vouched(h)],
                "categories": dict(Counter(g.category.value for g in gt)),
            }
        )
    return rows


def table(rows: list[dict], label: str) -> None:
    pct = lambda a, b: f"{a}/{b} ({100 * a / max(1, b):.0f}%)"  # noqa: E731
    print(
        f"| {label} | heard @1s | in chunks @1s | heard @3s | f/s/sexual @1s | extra shared | extra lone "
        "| timing med/p90 ms | wall s | VRAM MiB |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['arm']} | {pct(r['heard'], r['gt'])} | {pct(r['inside_heard'], r['inside_gt'])} "
            f"| {pct(r['heard_3s'], r['gt'])} | {pct(r['strong_heard'], r['strong_gt'])} | {r['extra_shared']} "
            f"| {r['extra_lone']} | {r['timing_med_ms']}/{r['timing_p90_ms']} | {r['wall_sec']} | {r['peak_vram_mb']} |"
        )
    print()


if __name__ == "__main__":
    films = sys.argv[1:]
    all_rows = [r for film in films for r in score(film)]
    (ROOT / "out" / "scores.json").write_text(json.dumps(all_rows, indent=1))
    for film in films:
        table([r for r in all_rows if r["film"] == film], film)
    totals = {}
    for r in all_rows:
        t = totals.setdefault(r["arm"], {"arm": r["arm"], "timing": [], "wall": 0.0, "vram": []})
        for k in (
            "gt",
            "heard",
            "heard_3s",
            "inside_gt",
            "inside_heard",
            "strong_gt",
            "strong_heard",
            "extra_shared",
            "extra_lone",
        ):
            t[k] = t.get(k, 0) + r[k]
        t["wall"] += r["wall_sec"] or 0
        t["vram"].append(r["peak_vram_mb"] or 0)
        if r["timing_med_ms"] is not None:
            t["timing"].append(r["timing_med_ms"])
    for t in totals.values():
        t["timing_med_ms"] = round(statistics.median(t["timing"])) if t["timing"] else None
        t["timing_p90_ms"] = "-"
        t["wall_sec"] = round(t["wall"])
        t["peak_vram_mb"] = max(t["vram"])
    table(sorted(totals.values(), key=lambda t: -t["heard"]), f"all {len(films)} films")

"""Stage 0 triage: fetch IMDb Parents Guide advisories to skip unnecessary visual GPU scans."""

from __future__ import annotations

import logging
import re

import httpx

from cleanflix.models import AdvisorySummary

log = logging.getLogger(__name__)

_SEVERITY_LEVELS = ("none", "mild", "moderate", "severe")


def _extract_section_info(html: str, section_id: str) -> tuple[str, list[str]]:
    """Best-effort parser for IMDb Parents Guide HTML sections."""
    pattern = re.compile(
        rf'id="{re.escape(section_id)}".*?(?=id="advisory-|$)',
        re.IGNORECASE | re.DOTALL,
    )
    m = pattern.search(html)
    if not m:
        return "unknown", []
    block = m.group(0)

    severity = "unknown"
    sev_match = re.search(r"\b(None|Mild|Moderate|Severe)\b", block)
    if sev_match:
        cand = sev_match.group(1).lower()
        if cand in _SEVERITY_LEVELS:
            severity = cand

    notes: list[str] = []
    # Extract plain text list items (best-effort across IMDb markup updates)
    for item_match in re.finditer(
        r'class="[^"]*ipc-html-content-inner-div[^"]*"[^>]*>(.*?)</div>', block, re.DOTALL
    ):
        cleaned = re.sub(r"<[^>]+>", " ", item_match.group(1))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned and len(cleaned) > 12:
            notes.append(cleaned)
        if len(notes) >= 8:
            break
    return severity, notes


def fetch_imdb_advisory(imdb_id: str | None) -> AdvisorySummary | None:
    """Fetch IMDb Parents Guide summary for an IMDb title ID (e.g. tt2294449).

    Never raises; returns None if imdb_id is missing or IMDb blocks/times out.
    """
    if not imdb_id or not re.match(r"^tt\d{5,}$", imdb_id):
        return None
    url = f"https://www.imdb.com/title/{imdb_id}/parentalguide/"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code != 200:
                log.info("IMDb Parents Guide returned %s for %s", resp.status_code, imdb_id)
                return None
            html = resp.text
    except Exception as exc:
        log.info("IMDb Parents Guide lookup skipped for %s: %s", imdb_id, exc)
        return None

    sex_sev, sex_notes = _extract_section_info(html, "advisory-nudity")
    prof_sev, prof_notes = _extract_section_info(html, "advisory-profanity")
    viol_sev, _ = _extract_section_info(html, "advisory-violence")

    # Fallback: check GraphQL/Next.js JSON payload embedded in modern IMDb pages
    if sex_sev == "unknown":
        m_json = re.search(
            r'"category":\{"id":"NUDITY".*?"severity":\{"text":"(None|Mild|Moderate|Severe)"', html
        )
        if m_json:
            sex_sev = m_json.group(1).lower()
    if prof_sev == "unknown":
        m_json = re.search(
            r'"category":\{"id":"PROFANITY".*?"severity":\{"text":"(None|Mild|Moderate|Severe)"', html
        )
        if m_json:
            prof_sev = m_json.group(1).lower()
    if viol_sev == "unknown":
        m_json = re.search(
            r'"category":\{"id":"VIOLENCE".*?"severity":\{"text":"(None|Mild|Moderate|Severe)"', html
        )
        if m_json:
            viol_sev = m_json.group(1).lower()

    if sex_sev == "unknown" and prof_sev == "unknown" and not sex_notes:
        return None

    return AdvisorySummary(
        source="imdb",
        sex_nudity_severity=sex_sev,  # type: ignore[arg-type]
        profanity_severity=prof_sev,  # type: ignore[arg-type]
        violence_severity=viol_sev,  # type: ignore[arg-type]
        sex_nudity_notes=sex_notes,
        profanity_notes=prof_notes,
    )

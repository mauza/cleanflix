"""Plex API client for browsing Movies & TV Shows, Watchlist/Collection triggers, Editions, and scans."""

from __future__ import annotations

import logging
import re
import time

import httpx

from cleanflix.config import Settings
from cleanflix.models import MediaItem, MediaKind

log = logging.getLogger(__name__)

_SAFE_PLEX_THUMB_RE = re.compile(r"^/library/metadata/\d+/(?:thumb|art)(?:/\d+)?$")


def is_safe_plex_thumb_path(path: str) -> bool:
    return bool(_SAFE_PLEX_THUMB_RE.match(path))


def _extract_genres(item: dict) -> list[str]:
    return [str(g["tag"]) for g in (item.get("Genre") or [])[:3] if g.get("tag")]


def _safe_thumb(item: dict) -> str | None:
    thumb = item.get("thumb")
    if isinstance(thumb, str) and is_safe_plex_thumb_path(thumb):
        return thumb
    return None


def _extract_guids(item: dict) -> tuple[str | None, str | None, str | None]:
    imdb_id = tmdb_id = tvdb_id = None
    for g in item.get("Guid") or []:
        gid = str(g.get("id", ""))
        if gid.startswith("imdb://"):
            imdb_id = gid.removeprefix("imdb://")
        elif gid.startswith("tmdb://"):
            tmdb_id = gid.removeprefix("tmdb://")
        elif gid.startswith("tvdb://"):
            tvdb_id = gid.removeprefix("tvdb://")
    return imdb_id, tmdb_id, tvdb_id


def _first_part_info(item: dict) -> tuple[str | None, int | None, float | None]:
    for media in item.get("Media") or []:
        for part in media.get("Part") or []:
            fp = part.get("file")
            if fp:
                size = part.get("size")
                dur_ms = part.get("duration") or media.get("duration") or item.get("duration")
                return fp, int(size) if size else None, (float(dur_ms) / 1000.0) if dur_ms else None
    return None, None, None


class PlexClient:
    """Thin async/sync Plex client covering Movies (Editions) and TV Shows (Episodes)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.plex_url.rstrip("/")
        self.token = settings.plex_token

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token)

    def _headers(self) -> dict[str, str]:
        return {
            "X-Plex-Token": self.token,
            "Accept": "application/json",
        }

    def _map_plex_path_to_host(self, plex_file: str) -> str:
        """Translate a Plex-side path (plex_media_root/...) to the host path CleanFlix reads."""
        plex_root = self.settings.plex_media_root.rstrip("/")
        if plex_file.startswith(f"{plex_root}/Movies/"):
            return plex_file.replace(f"{plex_root}/Movies", self.settings.movies_source_root.rstrip("/"), 1)
        if plex_file.startswith(f"{plex_root}/TV/"):
            return plex_file.replace(f"{plex_root}/TV", self.settings.tv_source_root.rstrip("/"), 1)
        if plex_file.startswith(f"{plex_root}/"):
            return plex_file.replace(plex_root, self.settings.host_media_root.rstrip("/"), 1)
        return plex_file

    def _map_host_path_to_plex(self, host_file: str) -> str:
        """Translate a host path (host_media_root/...) to the path Plex sees (plex_media_root/...)."""
        host_root = self.settings.host_media_root.rstrip("/")
        if host_file.startswith(f"{host_root}/"):
            return host_file.replace(host_root, self.settings.plex_media_root.rstrip("/"), 1)
        return host_file

    def _get_json(self, path: str, params: dict | None = None) -> dict:
        if not self.configured:
            raise RuntimeError("Plex token is not configured (set CLEANFLIX_PLEX_TOKEN)")
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self._headers(), params=params)
            resp.raise_for_status()
            return resp.json()

    def list_sections(self) -> list[dict]:
        data = self._get_json("/library/sections")
        return data.get("MediaContainer", {}).get("Directory", [])

    def _media_item(self, raw: dict, show: dict | None = None) -> MediaItem | None:
        """Map a Plex movie or episode (with its show's metadata when known); None when it has no file."""
        fp, size, dur = _first_part_info(raw)
        if not fp:
            return None
        show = show or {}
        rkey = str(raw["ratingKey"])
        guids = [own or inherited for own, inherited in zip(_extract_guids(raw), _extract_guids(show))]
        episode = raw.get("type") == "episode"
        return MediaItem(
            media_id=f"plex:{rkey}",
            kind=MediaKind.EPISODE if episode else MediaKind.MOVIE,
            title=raw.get("title", "Unknown"),
            year=raw.get("year") or show.get("year"),
            source_path=self._map_plex_path_to_host(fp),
            file_size=size,
            duration_sec=dur,
            plex_rating_key=rkey,
            imdb_id=guids[0],
            tmdb_id=guids[1],
            tvdb_id=guids[2],
            show_title=(show.get("title") or raw.get("grandparentTitle")) if episode else None,
            show_year=show.get("year") if episode else None,
            season_number=raw.get("parentIndex") if episode else None,
            episode_number=raw.get("index") if episode else None,
            episode_title=raw.get("title") if episode else None,
            thumb_path=_safe_thumb(raw),
            content_rating=raw.get("contentRating") or show.get("contentRating"),
            summary=raw.get("summary"),
            genres=_extract_genres(raw),
        )

    def list_movies(self, search: str = "", limit: int = 10000) -> list[MediaItem]:
        section_id = self.settings.plex_movies_section_id
        params: dict[str, str | int] = {
            "includeGuids": 1,
            "X-Plex-Container-Start": 0,
            "X-Plex-Container-Size": limit,
        }
        if search:
            params["title"] = search
        data = self._get_json(f"/library/sections/{section_id}/all", params=params)
        items = [
            self._media_item(raw)
            for raw in data.get("MediaContainer", {}).get("Metadata", [])
            # Skip already-clean editions when listing source movies
            if (raw.get("editionTitle") or "").lower() != self.settings.plex_edition_name.lower()
        ]
        return [item for item in items if item]

    def clean_copies(self, kind: MediaKind) -> dict[str, str]:
        """Clean files Plex can play right now: host path -> rating key."""
        if kind == MediaKind.MOVIE:
            section_id = self.settings.plex_movies_section_id
            params: dict[str, str | int] = {"editionTitle": self.settings.plex_edition_name}
        else:
            section_id = self.settings.plex_clean_tv_section_id
            params = {"type": 4}
        if not section_id:
            return {}
        data = self._get_json(f"/library/sections/{section_id}/all", params=params)
        return {
            self._map_plex_path_to_host(part["file"]): str(raw["ratingKey"])
            for raw in data.get("MediaContainer", {}).get("Metadata", [])
            for media in raw.get("Media") or []
            for part in media.get("Part") or []
            if part.get("file")
        }

    def server_id(self) -> str:
        return str(self._get_json("/identity").get("MediaContainer", {}).get("machineIdentifier", ""))

    def list_shows(self, search: str = "", limit: int = 300) -> list[dict]:
        section_id = self.settings.plex_tv_section_id
        params: dict[str, str | int] = {
            "includeGuids": 1,
            "X-Plex-Container-Start": 0,
            "X-Plex-Container-Size": limit,
        }
        if search:
            params["title"] = search
        data = self._get_json(f"/library/sections/{section_id}/all", params=params)
        shows: list[dict] = []
        for raw in data.get("MediaContainer", {}).get("Metadata", []):
            imdb_id, tmdb_id, tvdb_id = _extract_guids(raw)
            shows.append(
                {
                    "rating_key": str(raw["ratingKey"]),
                    "title": raw.get("title", "Unknown"),
                    "year": raw.get("year"),
                    "leaf_count": raw.get("leafCount", 0),
                    "child_count": raw.get("childCount", 0),
                    "imdb_id": imdb_id,
                    "tmdb_id": tmdb_id,
                    "tvdb_id": tvdb_id,
                    "thumb_path": _safe_thumb(raw),
                    "content_rating": raw.get("contentRating"),
                    "summary": raw.get("summary"),
                    "genres": _extract_genres(raw),
                }
            )
        return shows

    def list_show_episodes(self, show_rating_key: str) -> list[MediaItem]:
        show = (
            self._get_json(f"/library/metadata/{show_rating_key}", params={"includeGuids": 1})
            .get("MediaContainer", {})
            .get("Metadata", [{}])[0]
        )
        data = self._get_json(f"/library/metadata/{show_rating_key}/allLeaves", params={"includeGuids": 1})
        items = [self._media_item(raw, show) for raw in data.get("MediaContainer", {}).get("Metadata", [])]
        return [item for item in items if item]

    def get_media_item(self, rating_key: str) -> MediaItem:
        data = self._get_json(f"/library/metadata/{rating_key}", params={"includeGuids": 1})
        meta_list = data.get("MediaContainer", {}).get("Metadata", [])
        if not meta_list:
            raise KeyError(f"Plex ratingKey not found: {rating_key}")
        raw = meta_list[0]
        show = None
        if raw.get("grandparentRatingKey"):
            # Without the show's year an episode would publish to a different folder than its siblings
            show = (
                self._get_json(f"/library/metadata/{raw['grandparentRatingKey']}", params={"includeGuids": 1})
                .get("MediaContainer", {})
                .get("Metadata", [{}])[0]
            )
        item = self._media_item(raw, show)
        if item is None:
            raise ValueError(f"Plex item {rating_key} has no media file")
        return item

    def list_collection_items(self, collection_title: str | None = None) -> list[MediaItem]:
        """Find Movies and TV Shows/Episodes added to the 'Clean Me' Plex collection."""
        target = (collection_title or self.settings.plex_collection_trigger).strip().lower()
        found: list[MediaItem] = []
        for section_id in (self.settings.plex_movies_section_id, self.settings.plex_tv_section_id):
            if not section_id:
                continue
            try:
                cols = self._get_json(f"/library/sections/{section_id}/collections")
            except Exception as exc:
                log.warning("Failed to list Plex collections for section %s: %s", section_id, exc)
                continue
            for col in cols.get("MediaContainer", {}).get("Metadata", []):
                if col.get("title", "").strip().lower() != target:
                    continue
                col_key = str(col["ratingKey"])
                children = self._get_json(f"/library/collections/{col_key}/children")
                for child in children.get("MediaContainer", {}).get("Metadata", []):
                    ctype = child.get("type")
                    ckey = str(child["ratingKey"])
                    if ctype == "show":
                        found.extend(self.list_show_episodes(ckey))
                    elif ctype in {"movie", "episode"}:
                        try:
                            found.append(self.get_media_item(ckey))
                        except Exception:
                            pass
        return found

    def fetch_poster(self, thumb_path: str, width: int = 360, height: int = 540) -> tuple[bytes, str]:
        """Fetch a resized poster JPEG from Plex for a validated metadata thumb/art path."""
        if not self.configured:
            raise RuntimeError("Plex is not configured")
        if not is_safe_plex_thumb_path(thumb_path):
            raise ValueError("Invalid Plex poster path")
        params = {
            "width": max(80, min(width, 800)),
            "height": max(80, min(height, 1200)),
            "minSize": 1,
            "upscale": 1,
            "url": thumb_path,
        }
        headers = {"X-Plex-Token": self.token}
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/photo/:/transcode", headers=headers, params=params)
            if resp.status_code != 200 or not resp.content:
                resp = client.get(f"{self.base_url}{thumb_path}", headers=headers)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
            if not ctype.startswith("image/"):
                ctype = "image/jpeg"
            return resp.content, ctype

    def scan_and_wait(self, kind: MediaKind, host_file: str, timeout_sec: float = 90.0) -> bool:
        """Ask Plex to scan just the published folder and wait until the clean file is in the library."""
        section_id = (
            self.settings.plex_clean_tv_section_id or self.settings.plex_tv_section_id
            if kind == MediaKind.EPISODE
            else self.settings.plex_movies_section_id
        )
        folder = self._map_host_path_to_plex(host_file.rsplit("/", 1)[0])
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(
                    f"{self.base_url}/library/sections/{section_id}/refresh",
                    headers=self._headers(),
                    params={"path": folder},
                )
                resp.raise_for_status()
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                if host_file in self.clean_copies(kind):
                    return True
                time.sleep(3)
        except httpx.HTTPError as exc:
            log.warning("Plex scan failed for %s: %s", folder, exc)
        return False

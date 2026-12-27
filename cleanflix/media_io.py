"""Media probing, safe path computation (Movies & TV), and local/SSH staging."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from cleanflix.config import Settings
from cleanflix.models import MediaItem, MediaKind

_ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_TV_FILENAME_RE = re.compile(
    r"^(?P<show>.+?)\s*[-.\s]+\s*[Ss](?P<season>\d{1,2})[Ee](?P<episode>\d{1,3})(?:\s*[-.\s]+\s*(?P<ep_title>.+?))?$"
)
_MOVIE_YEAR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<year>(?:19|20)\d{2})\)")

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


@dataclass
class AudioStreamInfo:
    index: int
    audio_index: int  # 0-based among audio streams
    codec_name: str
    channels: int
    channel_layout: str
    sample_rate: int
    language: str
    title: str
    bit_rate: int | None = None


@dataclass
class SubtitleStreamInfo:
    index: int
    sub_index: int
    codec_name: str
    language: str
    title: str
    is_text: bool


@dataclass
class MediaProbe:
    path: str
    duration_sec: float
    size_bytes: int
    video_codec: str
    width: int
    height: int
    fps: float
    pix_fmt: str
    color_space: str | None = None
    color_transfer: str | None = None
    color_primaries: str | None = None
    is_hdr: bool = False
    dolby_vision_profile: int | None = None
    audio_streams: list[AudioStreamInfo] = field(default_factory=list)
    subtitle_streams: list[SubtitleStreamInfo] = field(default_factory=list)


def sanitize_filename(name: str) -> str:
    cleaned = _ILLEGAL_CHARS_RE.sub(" ", name).strip(" .")
    return re.sub(r"\s+", " ", cleaned) or "Untitled"


def parse_fps(raw: str | None) -> float:
    if not raw or raw == "0/0":
        return 23.976
    if "/" in raw:
        num, den = raw.split("/", 1)
        d = float(den)
        return float(num) / d if d else 23.976
    return float(raw)


def ffprobe_media(path: str | Path) -> MediaProbe:
    """Inspect a local video file with ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise ValueError(f"No video stream found in {path}")

    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or Path(path).stat().st_size)

    color_transfer = video_stream.get("color_transfer")
    color_primaries = video_stream.get("color_primaries")
    color_space = video_stream.get("color_space")
    dv_profile = next(
        (d["dv_profile"] for d in video_stream.get("side_data_list", []) if "dv_profile" in d), None
    )
    is_hdr = dv_profile is not None or color_transfer in HDR_TRANSFERS

    audio_streams: list[AudioStreamInfo] = []
    sub_streams: list[SubtitleStreamInfo] = []
    a_idx = 0
    s_idx = 0
    text_sub_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}

    for s in streams:
        ctype = s.get("codec_type")
        tags = s.get("tags") or {}
        lang = (tags.get("language") or tags.get("LANGUAGE") or "und").lower()
        title = tags.get("title") or tags.get("TITLE") or ""
        if ctype == "audio":
            br = s.get("bit_rate")
            audio_streams.append(
                AudioStreamInfo(
                    index=int(s["index"]),
                    audio_index=a_idx,
                    codec_name=s.get("codec_name", ""),
                    channels=int(s.get("channels") or 2),
                    channel_layout=s.get("channel_layout") or "",
                    sample_rate=int(s.get("sample_rate") or 48000),
                    language=lang,
                    title=title,
                    bit_rate=int(br) if br and str(br).isdigit() else None,
                )
            )
            a_idx += 1
        elif ctype == "subtitle":
            codec = s.get("codec_name", "").lower()
            sub_streams.append(
                SubtitleStreamInfo(
                    index=int(s["index"]),
                    sub_index=s_idx,
                    codec_name=codec,
                    language=lang,
                    title=title,
                    is_text=codec in text_sub_codecs,
                )
            )
            s_idx += 1

    return MediaProbe(
        path=str(path),
        duration_sec=duration,
        size_bytes=size_bytes,
        video_codec=video_stream.get("codec_name", ""),
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        fps=parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")),
        pix_fmt=video_stream.get("pix_fmt", ""),
        color_space=color_space,
        color_transfer=color_transfer,
        color_primaries=color_primaries,
        is_hdr=is_hdr,
        dolby_vision_profile=dv_profile,
        audio_streams=audio_streams,
        subtitle_streams=sub_streams,
    )


def pick_primary_audio_stream(probe: MediaProbe, preferred_lang: str = "eng") -> AudioStreamInfo:
    if not probe.audio_streams:
        raise ValueError(f"No audio streams found in {probe.path}")
    # Exclude commentary tracks when possible
    non_commentary = [a for a in probe.audio_streams if "commentary" not in a.title.lower()]
    pool = non_commentary or probe.audio_streams
    lang_matches = [a for a in pool if a.language in {preferred_lang, "en", "und"}]
    if lang_matches:
        return lang_matches[0]
    return pool[0]


def pick_text_subtitle_stream(probe: MediaProbe, preferred_lang: str = "eng") -> SubtitleStreamInfo | None:
    text_subs = [s for s in probe.subtitle_streams if s.is_text]
    if not text_subs:
        return None
    non_forced = [s for s in text_subs if "forced" not in s.title.lower()]
    pool = non_forced or text_subs
    lang_matches = [s for s in pool if s.language in {preferred_lang, "en", "und"}]
    return lang_matches[0] if lang_matches else pool[0]


def _clean_scene_title(raw: str) -> str:
    """Convert dot/underscore-separated scene names like 'Blue.Eye.Samurai' to readable titles."""
    text = raw.strip()
    if " " not in text and ("." in text or "_" in text):
        text = re.sub(r"[._]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def media_item_from_path(path: str | Path, kind: MediaKind | None = None) -> MediaItem:
    """Infer a MediaItem (Movie or TV Episode) from a local or remote file path."""
    p = Path(str(path))
    stem = p.stem
    parent = p.parent.name
    grandparent = p.parent.parent.name if p.parent.parent else ""
    stable_id = "file:" + hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]

    m_tv = _TV_FILENAME_RE.match(stem)
    inferred_kind = kind
    if inferred_kind is None:
        if m_tv or re.match(r"^season\s*\d+$", parent, re.IGNORECASE):
            inferred_kind = MediaKind.EPISODE
        else:
            inferred_kind = MediaKind.MOVIE

    if inferred_kind == MediaKind.EPISODE:
        season_num = int(m_tv.group("season")) if m_tv else 1
        episode_num = int(m_tv.group("episode")) if m_tv else 1
        show_title = _clean_scene_title(
            m_tv.group("show").strip()
            if m_tv
            else (grandparent if re.match(r"^season\s*\d+$", parent, re.IGNORECASE) else parent)
        )
        ep_title = _clean_scene_title(m_tv.group("ep_title")) if (m_tv and m_tv.group("ep_title")) else None
        m_show_yr = _MOVIE_YEAR_RE.match(show_title)
        if not m_show_yr and grandparent:
            m_gp_yr = _MOVIE_YEAR_RE.match(grandparent)
            show_year = int(m_gp_yr.group("year")) if m_gp_yr else None
        else:
            show_year = int(m_show_yr.group("year")) if m_show_yr else None
        if m_show_yr:
            show_title = m_show_yr.group("title").strip()
        return MediaItem(
            media_id=stable_id,
            kind=MediaKind.EPISODE,
            title=ep_title or f"Episode {episode_num}",
            year=show_year,
            source_path=str(path),
            show_title=show_title,
            show_year=show_year,
            season_number=season_num,
            episode_number=episode_num,
            episode_title=ep_title,
        )

    m_mov = _MOVIE_YEAR_RE.match(parent) or _MOVIE_YEAR_RE.match(stem)
    title = m_mov.group("title").strip() if m_mov else stem
    year = int(m_mov.group("year")) if m_mov else None
    return MediaItem(
        media_id=stable_id,
        kind=MediaKind.MOVIE,
        title=title,
        year=year,
        source_path=str(path),
    )


def compute_clean_output_path(media: MediaItem, settings: Settings, edition_name: str | None = None) -> str:
    """Compute Plex-compliant Clean output path outside Radarr/Sonarr root folders.

    - Movies: <movies_clean_root>/<Title (Year)> {edition-Clean}/<Title (Year)> {edition-Clean}.mkv
    - TV:     <tv_clean_root>/<Show (Year)>/Season <SS>/<Show> - S<SS>E<EE> - <Episode>.mkv
    """
    edition = sanitize_filename(edition_name or settings.plex_edition_name)[:32]
    if media.kind == MediaKind.EPISODE:
        show_base = sanitize_filename(media.show_title or media.title)
        show_dir = f"{show_base} ({media.show_year})" if media.show_year else show_base
        season_num = media.season_number if media.season_number is not None else 1
        ep_num = media.episode_number if media.episode_number is not None else 1
        season_dir = f"Season {season_num:02d}"
        ep_suffix = f" - {sanitize_filename(media.episode_title)}" if media.episode_title else ""
        filename = f"{show_base} - S{season_num:02d}E{ep_num:02d}{ep_suffix}.mkv"
        return str(Path(settings.tv_clean_root) / show_dir / season_dir / filename)

    title_base = sanitize_filename(media.title)
    base = f"{title_base} ({media.year})" if media.year else title_base
    folder = f"{base} {{edition-{edition}}}"
    filename = f"{folder}.mkv"
    return str(Path(settings.movies_clean_root) / folder / filename)


SIDECAR_SRT_SUFFIXES = (".en.srt", ".eng.srt", ".srt", ".en.sdh.srt", ".eng.sdh.srt")


def find_local_sidecar_srt(video_path: Path) -> Path | None:
    """Locate a matching .srt sidecar file next to a video file."""
    stem = video_path.stem
    for suffix in SIDECAR_SRT_SUFFIXES:
        cand = video_path.with_name(stem + suffix)
        if cand.exists():
            return cand
    return None


def _ssh_base_args(settings: Settings) -> list[str]:
    args = ["ssh", "-o", "BatchMode=yes"]
    if settings.ssh_key_path:
        args += ["-i", settings.ssh_key_path]
    if settings.ssh_known_hosts_path:
        args += [
            "-o",
            f"UserKnownHostsFile={settings.ssh_known_hosts_path}",
            "-o",
            "StrictHostKeyChecking=yes",
        ]
    return args


def _rsync_rsh(settings: Settings) -> str:
    return " ".join(shlex.quote(a) for a in _ssh_base_args(settings))


def stage_source_file(source_path: str, work_dir: Path, settings: Settings) -> Path:
    """Ensure source_path is available on fast local scratch storage.

    If local file exists, returns its path directly (read-only).
    If media_transport == 'ssh', pulls sequentially via rsync into work_dir/source/.
    """
    local_candidate = Path(source_path)
    if local_candidate.exists():
        return local_candidate

    if settings.media_transport != "ssh":
        raise FileNotFoundError(f"Source media not found locally: {source_path}")

    dest_dir = work_dir / "source"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / Path(source_path).name

    rsh = _rsync_rsh(settings)
    ssh_run = [*_ssh_base_args(settings), "-n", settings.ssh_host]

    # Pull video sequentially to fast local scratch
    remote_spec = f"{settings.ssh_host}:{source_path}"
    subprocess.run(
        ["rsync", "-av", "-s", "--partial", "-e", rsh, remote_spec, str(dest_file)],
        check=True,
    )

    remote_parent = str(Path(source_path).parent)
    stem = Path(source_path).stem
    for suffix in SIDECAR_SRT_SUFFIXES:
        remote_srt = f"{remote_parent}/{stem}{suffix}"
        chk = subprocess.run(
            [*ssh_run, f"test -f {shlex.quote(remote_srt)}"],
            capture_output=True,
        )
        if chk.returncode == 0:
            subprocess.run(
                [
                    "rsync",
                    "-av",
                    "-s",
                    "-e",
                    rsh,
                    f"{settings.ssh_host}:{remote_srt}",
                    str(dest_dir / f"{stem}{suffix}"),
                ],
                check=False,
            )
            break

    return dest_file


def publish_clean_file(
    local_clean_mkv: Path,
    dest_path: str,
    settings: Settings,
    local_clean_srt: Path | None = None,
) -> str:
    """Publish rendered clean MKV (and optional clean .en.srt) atomically to local disk or a remote media server."""
    dest = Path(dest_path)
    dest_srt = dest.with_suffix(".en.srt")

    if settings.media_transport == "local" or not settings.ssh_host:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.copy2(local_clean_mkv, tmp)
        tmp.replace(dest)
        if local_clean_srt and local_clean_srt.exists():
            shutil.copy2(local_clean_srt, dest_srt)
        return str(dest)

    # SSH/rsync to the media server: create parent dir, write sequentially via rsync --delay-updates
    rsh = _rsync_rsh(settings)
    ssh_run = [*_ssh_base_args(settings), "-n", settings.ssh_host]
    remote_dir = shlex.quote(str(dest.parent))
    subprocess.run([*ssh_run, f"mkdir -p {remote_dir}"], check=True)
    subprocess.run(
        [
            "rsync",
            "-av",
            "-s",
            "--whole-file",  # Comparing would first read the whole old copy off the same busy disks
            "--partial",
            "--delay-updates",
            "-e",
            rsh,
            str(local_clean_mkv),
            f"{settings.ssh_host}:{dest}",
        ],
        check=True,
    )
    if local_clean_srt and local_clean_srt.exists():
        subprocess.run(
            [
                "rsync",
                "-av",
                "-s",
                "-e",
                rsh,
                str(local_clean_srt),
                f"{settings.ssh_host}:{dest_srt}",
            ],
            check=True,
        )
    return str(dest)

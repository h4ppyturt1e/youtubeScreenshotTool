"""Turn user input (a URL or a local file) into a video file on disk.

Downloads go through yt-dlp into a per-user cache keyed by video id, so
re-running on the same video (to tweak the crop or the range) is instant.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .errors import Cancelled, TabStitchError

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

# Prefer H.264: OpenCV's bundled FFmpeg decodes it everywhere, which is not
# true of AV1. Video-only streams avoid needing ffmpeg to merge audio.
_FORMAT = (
    "bv*[vcodec^=avc1][height<=1080]"
    "/bv*[vcodec!^=av01][height<=1080]"
    "/b[height<=1080]"
    "/b"
)
_URL_RE = re.compile(r"^(https?://|www\.|youtu\.be/|(m\.)?youtube\.com/)", re.IGNORECASE)


@dataclass(frozen=True)
class VideoSource:
    path: Path
    title: str
    url: str | None = None


def cache_dir() -> Path:
    """Per-user cache folder for downloaded videos."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "tabstitch" / "videos"


def looks_like_url(text: str) -> bool:
    return bool(_URL_RE.match(text.strip()))


def resolve(
    text: str,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    cache: Path | None = None,
) -> VideoSource:
    """Return a local video for ``text``, downloading it first if it is a URL."""
    text = text.strip().strip('"').strip("'")
    if not text:
        raise TabStitchError("Paste a YouTube link or choose a video file.")
    path = Path(text).expanduser()
    if path.is_file():
        return VideoSource(path=path, title=path.stem)
    if looks_like_url(text):
        return download(text, progress=progress, cancel=cancel, cache=cache)
    raise TabStitchError(f"{text!r} is neither a video file nor a link.")


def _js_runtimes() -> dict[str, dict[str, str]]:
    """JavaScript runtimes on PATH; YouTube extraction needs one of them."""
    found = {}
    for name in ("deno", "node", "bun"):
        exe = shutil.which(name)
        if exe:
            found[name] = {"path": exe}
    return found


def download(
    url: str,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    cache: Path | None = None,
) -> VideoSource:
    import yt_dlp

    folder = cache or cache_dir()
    folder.mkdir(parents=True, exist_ok=True)

    def hook(status: dict) -> None:
        if cancel and cancel():
            raise Cancelled()
        if progress is None:
            return
        if status.get("status") == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            done = status.get("downloaded_bytes") or 0
            fraction = done / total if total else 0.0
            mb = done / 1e6
            progress(min(fraction, 1.0), f"Downloading video… {mb:.0f} MB")
        elif status.get("status") == "finished":
            progress(1.0, "Download finished")

    options = {
        "format": _FORMAT,
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "overwrites": False,
        "continuedl": True,
    }
    runtimes = _js_runtimes()
    if runtimes:
        options["js_runtimes"] = runtimes

    if progress:
        progress(0.0, "Looking up video…")
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except Cancelled:
        raise
    except yt_dlp.utils.DownloadError as exc:
        if isinstance(getattr(exc, "exc_info", (None, None))[1], Cancelled):
            raise Cancelled() from None
        message = str(exc).removeprefix("ERROR: ").strip()
        raise TabStitchError(f"Couldn't download the video: {message}") from None

    if info is None:
        raise TabStitchError("Couldn't download the video.")
    if info.get("_type") == "playlist":
        raise TabStitchError("That link is a playlist. Paste the link to a single video.")
    downloads = info.get("requested_downloads") or []
    filepath = downloads[0].get("filepath") if downloads else None
    if not filepath or not Path(filepath).is_file():
        raise TabStitchError("The download finished but the video file is missing.")
    return VideoSource(path=Path(filepath), title=info.get("title") or Path(filepath).stem, url=url)

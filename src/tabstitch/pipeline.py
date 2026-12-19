"""The end-to-end job: frames in, PDF and PNG out. Shared by the CLI and the GUI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import layout, video
from .analysis import Rect, detect_region, has_notation, is_dark, to_ink
from .errors import Cancelled, TabStitchError
from .source import VideoSource
from .stitch import ACCEPT_SCORE, Prepared, Stitcher, find_shift, frames_identical

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

ANALYSIS_SAMPLES = 12


@dataclass
class Settings:
    region: Rect | None = None  # None: detect automatically
    start: float | None = None  # seconds
    end: float | None = None
    step: float = 0.5  # seconds between sampled frames
    remove_color: bool = True  # drop coloured highlights and cursors
    clean: bool = True  # white paper, darker ink
    row_width: int | None = None  # None: the width of the cropped area
    paper: str = "Letter"  # "Letter" or "A4"


@dataclass
class Analysis:
    info: video.VideoInfo
    region: Rect | None  # detected notation area, if any
    preview: np.ndarray  # a representative BGR frame
    preview_time: float


@dataclass
class Result:
    pdf: Path
    png: Path
    pages: int
    rows: int
    frames_used: int
    gaps: int  # places where consecutive frames didn't line up
    warnings: list[str] = field(default_factory=list)


def default_output_dir() -> Path:
    documents = Path.home() / "Documents"
    return (documents if documents.is_dir() else Path.home()) / "TabStitch"


def safe_name(title: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return name[:80].rstrip(" .") or "sheet"


def analyze(path: Path, start: float | None = None, end: float | None = None) -> Analysis:
    """Probe the video, detect the notation area and pick a preview frame."""
    info = video.probe(path)
    lo = start or 0.0
    hi = end if end is not None else info.duration
    if hi <= lo:
        raise TabStitchError("The end time must be after the start time.")
    times = [lo + (hi - lo) * (i + 0.5) / ANALYSIS_SAMPLES for i in range(ANALYSIS_SAMPLES)]
    frames = video.frames_at(path, times)
    if not frames:
        raise TabStitchError("Couldn't read any frames from the video.")
    region = detect_region([f for _, f in frames])
    preview_time, preview = frames[len(frames) // 2]
    if region is not None:
        area = region.clamped(info.width, info.height)
        dark = _mostly_dark([area.crop(f) for _, f in frames])
        for t, frame in frames:
            if has_notation(to_ink(area.crop(frame), dark=dark)):
                preview_time, preview = t, frame
                break
    return Analysis(info, region, preview, preview_time)


def _mostly_dark(crops: list[np.ndarray]) -> bool:
    """Majority vote: is the notation area light-on-dark in most frames?"""
    return sum(is_dark(c) for c in crops) * 2 > len(crops)


def _consistent(a: Prepared, b: Prepared) -> bool:
    if frames_identical(a, b):
        return True
    match = find_shift(a, b)
    return match is not None and match.score >= ACCEPT_SCORE


def run(
    source: VideoSource,
    settings: Settings,
    output_dir: Path | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Result:
    report = progress or (lambda fraction, message: None)
    check = cancel or (lambda: False)

    info = video.probe(source.path)
    start = settings.start or 0.0
    end = settings.end if settings.end is not None else info.duration
    if end <= start:
        raise TabStitchError("The end time must be after the start time.")

    region = settings.region
    if region is None:
        report(0.0, "Finding the tab area…")
        region = analyze(source.path, settings.start, settings.end).region
        if region is None:
            raise TabStitchError(
                "Couldn't find any tab or sheet music in this video. Select the area by hand."
            )
    region = region.clamped(info.width, info.height)
    times = [start + (end - start) * (i + 0.5) / ANALYSIS_SAMPLES for i in range(ANALYSIS_SAMPLES)]
    dark = _mostly_dark([region.crop(f) for _, f in video.frames_at(source.path, times)])

    # A sampled frame is used only if it agrees with a neighbour, which drops
    # one-off frames caught mid-transition (fades, page-turn animations).
    stitcher = Stitcher()
    window: list[Prepared] = []
    agrees_with_prev = False
    used = 0

    def feed(frame: Prepared) -> None:
        nonlocal used
        used += 1
        stitcher.add(frame)

    report(0.0, "Reading frames…")
    for t, frame in video.iter_frames(source.path, settings.step, settings.start, settings.end):
        if check():
            raise Cancelled()
        report(min(0.95, 0.95 * (t - start) / (end - start)), f"Reading frames… {t - start:.0f}s")
        crop = region.crop(frame)
        if not has_notation(to_ink(crop, dark=dark)):
            continue
        current = Prepared.from_frame(crop, settings.remove_color, dark)
        if window:
            agrees_with_next = _consistent(window[-1], current)
            if agrees_with_prev or agrees_with_next:
                feed(window[-1])
            agrees_with_prev = agrees_with_next
        window = [current]
    if window and (agrees_with_prev or used == 0):
        feed(window[-1])

    strips = stitcher.finish()
    if not strips:
        raise TabStitchError("No frames in the chosen range show the selected area's notation.")

    report(0.96, "Laying out pages…")
    if settings.clean:
        strips = [layout.clean(s) for s in strips]
    row_width = settings.row_width or region.w
    sheet = layout.Sheet.from_strips(strips, row_width)

    folder = (output_dir or default_output_dir()) / safe_name(source.title)
    folder.mkdir(parents=True, exist_ok=True)
    stem = safe_name(source.title)
    png = layout.render_png(sheet, folder / f"{stem}.png")
    pdf = folder / f"{stem}.pdf"
    pages = layout.render_pdf(sheet, source.title, pdf, settings.paper)

    warnings = []
    if stitcher.breaks:
        warnings.append(
            f"{stitcher.breaks} spot(s) where frames didn't line up; each starts a new row, "
            "and a few bars may be missing or repeated there."
        )
    report(1.0, "Done")
    return Result(pdf, png, pages, len(sheet.rows), used, stitcher.breaks, warnings)

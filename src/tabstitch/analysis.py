"""Image analysis: ink extraction, staff detection, and finding the tab area.

Everything works on "ink" images: single-channel uint8 where paper is bright
and notation is dark.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

INK_CONTRAST = 25  # how much darker than the local paper a pixel must be to count as ink
INK_WINDOW = 9  # neighbourhood (pixels) used to estimate the local paper brightness
PAPER_THRESHOLD = 190  # a row whose mean is above this is mostly paper
MAX_LINE_THICKNESS = 6  # staff lines are thin; thicker dark bands are not lines
LINE_GAP = 41  # breaks in a staff line (fret numbers) shorter than this are bridged
PAPER_TOLERANCE = 12  # how far a row's median may stray from the paper level and still be paper
DARK_MEDIAN = 110  # a notation area whose median brightness is below this is light-on-dark
EDGE_INSET = 4  # pixels trimmed from detected area edges that don't touch the frame border


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def clamped(self, width: int, height: int) -> Rect:
        x = min(max(0, self.x), width - 1)
        y = min(max(0, self.y), height - 1)
        return Rect(x, y, max(1, min(self.w, width - x)), max(1, min(self.h, height - y)))

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.h, self.x : self.x + self.w]

    def __str__(self) -> str:
        return f"{self.x},{self.y},{self.w},{self.h}"

    @classmethod
    def parse(cls, text: str) -> Rect:
        try:
            x, y, w, h = (int(v) for v in text.split(","))
        except ValueError:
            raise ValueError(f"Invalid area {text!r}. Use X,Y,WIDTH,HEIGHT in pixels.") from None
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            raise ValueError(f"Invalid area {text!r}. Width and height must be positive.")
        return cls(x, y, w, h)


@dataclass(frozen=True)
class Line:
    y: float
    x0: int
    x1: int  # exclusive


@dataclass(frozen=True)
class Staff:
    top: int
    bottom: int  # inclusive
    x0: int
    x1: int  # exclusive
    lines: int

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1


def to_ink(frame: np.ndarray, remove_color: bool = True, dark: bool = False) -> np.ndarray:
    """Convert a BGR frame to an ink image (dark notation on bright paper).

    With ``remove_color`` saturated colours (highlighted measures, playhead
    cursors) turn into paper while neutral notation is kept: on light
    backgrounds the brightest channel is used, on ``dark`` ones (light notation
    on black) the darkest channel, inverted.
    """
    if frame.ndim == 2:
        return 255 - frame if dark else frame
    if remove_color:
        return 255 - frame.min(axis=2) if dark else frame.max(axis=2)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return 255 - gray if dark else gray


def is_dark(crop: np.ndarray) -> bool:
    """Whether a notation area is light-on-dark (e.g. white tab on black)."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.median(gray)) < DARK_MEDIAN


def _runs(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Start/end (exclusive) of runs of True in a 1-D mask, bridging small gaps."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def ink_mask(ink: np.ndarray) -> np.ndarray:
    """Mask (0/1) of pixels clearly darker than the paper around them.

    Relative to the local background rather than a fixed level, so faint grey
    staff lines on off-white paper still count.
    """
    background = cv2.dilate(ink, np.ones((INK_WINDOW, INK_WINDOW), np.uint8))
    return ((background.astype(np.int16) - ink) > INK_CONTRAST).astype(np.uint8)


def line_mask(ink: np.ndarray, min_length: int) -> np.ndarray:
    """Mask (0/1) of horizontal strokes at least ``min_length`` pixels long.

    Short breaks are bridged first: tab fret numbers sit on the string lines
    and interrupt them every few dozen pixels.
    """
    binary = ink_mask(ink)
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_GAP, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, bridge)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, min_length), 1))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def find_lines(ink: np.ndarray, min_length: int) -> list[Line]:
    mask = line_mask(ink, min_length)
    lines = []
    for y0, y1 in _runs(mask.any(axis=1)):
        if y1 - y0 > MAX_LINE_THICKNESS:
            continue
        runs = _runs(mask[y0:y1].any(axis=0), max_gap=12)
        x0, x1 = max(runs, key=lambda r: r[1] - r[0])
        if x1 - x0 >= min_length:
            lines.append(Line((y0 + y1 - 1) / 2, x0, x1))
    return lines


def find_staves(lines: list[Line]) -> list[Staff]:
    """Group evenly spaced, horizontally overlapping lines into 4–6 line staves."""
    groups: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: l.y):
        current = groups[-1] if groups else None
        if current:
            prev = current[-1]
            gap = line.y - prev.y
            overlap = min(line.x1, prev.x1) - max(line.x0, prev.x0)
            if len(current) == 1:
                fits = 4 <= gap <= 80
            else:
                spacing = (prev.y - current[0].y) / (len(current) - 1)
                fits = abs(gap - spacing) <= 0.25 * spacing + 1.5
            if fits and overlap > 0.5 * (line.x1 - line.x0):
                current.append(line)
                continue
        groups.append([line])

    staves = []
    for group in groups:
        if 4 <= len(group) <= 6:
            staves.append(
                Staff(
                    top=int(group[0].y),
                    bottom=int(round(group[-1].y)),
                    x0=int(median(l.x0 for l in group)),
                    x1=int(median(l.x1 for l in group)),
                    lines=len(group),
                )
            )
    return staves


def detect_staves(ink: np.ndarray, min_fraction: float = 0.2) -> list[Staff]:
    """Staves whose lines span at least ``min_fraction`` of the image width."""
    return find_staves(find_lines(ink, max(40, int(ink.shape[1] * min_fraction))))


def has_notation(ink: np.ndarray) -> bool:
    """Whether a cropped ink image contains at least one staff."""
    return bool(detect_staves(ink, min_fraction=0.3))


def _paper_extent(ink: np.ndarray, top: int, bottom: int, x0: int, x1: int, limit: int) -> tuple[int, int]:
    """Grow [top, bottom] up and down through paper-like rows, at most ``limit`` each way.

    A row is paper when it is bright overall and its typical pixel matches the
    paper between the staff lines, so bright but textured video is excluded.
    """
    band = ink[:, x0:x1]
    paper = float(np.median(band[top : bottom + 1]))
    row_mean = band.mean(axis=1)
    row_median = np.median(band, axis=1)
    is_paper = (row_mean > PAPER_THRESHOLD) & (np.abs(row_median - paper) <= PAPER_TOLERANCE)
    # Start just past the outer lines' own (anti-aliased) thickness.
    half = MAX_LINE_THICKNESS // 2
    y0 = max(0, top - half)
    while y0 > 0 and top - y0 < limit and is_paper[y0 - 1]:
        y0 -= 1
    y1 = min(ink.shape[0] - 1, bottom + half)
    while y1 < ink.shape[0] - 1 and y1 - bottom < limit and is_paper[y1 + 1]:
        y1 += 1
    return y0, y1


def _staff_score(staff: Staff, ink: np.ndarray) -> int:
    """Staff size, or 0 when the staff doesn't sit on paper in this polarity."""
    band = ink[staff.top : staff.bottom + 1, staff.x0 : staff.x1]
    if float(np.median(band)) < PAPER_THRESHOLD:
        return 0
    return (staff.x1 - staff.x0) * staff.lines


def detect_region_in_frame(frame: np.ndarray) -> Rect | None:
    """The notation band of one frame: staff width, grown vertically through paper.

    Tries dark-on-light first, then light-on-dark, and keeps the clearer staff.
    """
    best: tuple[int, np.ndarray, list[Staff], bool] | None = None
    for dark in (False, True):
        ink = to_ink(frame, remove_color=True, dark=dark)
        staves = [s for s in detect_staves(ink) if _staff_score(s, ink) > 0]
        if staves:
            score = max(_staff_score(s, ink) for s in staves)
            if best is None or score > best[0]:
                best = (score, ink, staves, dark)
    if best is None:
        return None
    _, ink, staves, dark = best
    main = max(staves, key=lambda s: _staff_score(s, ink))
    # Neighbouring staves in the same band (e.g. standard notation above tab).
    group = [main]
    for staff in sorted(staves, key=lambda s: abs(s.top - main.top)):
        if staff is main:
            continue
        overlap = min(staff.x1, main.x1) - max(staff.x0, main.x0)
        near = min(abs(staff.top - g.bottom) for g in group + [main]) < 3 * main.height
        if overlap > 0.5 * (main.x1 - main.x0) and near:
            group.append(staff)
    top = min(s.top for s in group)
    bottom = max(s.bottom for s in group)
    x0, x1 = main.x0, main.x1
    # Inverting the darkest channel makes saturated borders look like black
    # paper. Keep their luminance when growing a light-on-dark staff.
    if dark:
        ink = to_ink(frame, remove_color=False, dark=True)
    y0, y1 = _paper_extent(ink, top, bottom, x0, x1, limit=int(1.5 * main.height))
    # Step in from edges that end at something (a border, another panel)
    # rather than at the frame edge, so that thing stays out of the crop.
    height, width = ink.shape
    if x0 > 0:
        x0 += EDGE_INSET
    if x1 < width:
        x1 -= EDGE_INSET
    if y0 > 0:
        y0 += EDGE_INSET
    if y1 < height - 1:
        y1 -= EDGE_INSET
    return Rect(x0, y0, x1 - x0, y1 - y0 + 1)


def detect_region(frames: list[np.ndarray]) -> Rect | None:
    """Median notation band over several frames, ignoring frames without notation."""
    rects = [r for r in (detect_region_in_frame(f) for f in frames) if r is not None]
    if not rects:
        return None
    x0 = int(median(r.x for r in rects))
    y0 = int(median(r.y for r in rects))
    x1 = int(median(r.x + r.w for r in rects))
    y1 = int(median(r.y + r.h for r in rects))
    return Rect(x0, y0, x1 - x0, y1 - y0)

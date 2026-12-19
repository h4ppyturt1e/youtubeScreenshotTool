"""Join consecutive cropped frames into continuous strips.

For each pair of frames we estimate how far the notation scrolled left
(``dx``). Candidates come from template matching; each one is then verified
by comparing the whole overlap. Staff lines are removed before matching
because they look the same at every offset.

A frame that doesn't overlap the previous one (a page turn, a jump) starts a
new segment instead of being glued on in the wrong place.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .analysis import ink_mask, line_mask, to_ink
from .layout import find_barlines

# Overlap agreement needed to treat two frames as scrolled copies. On real
# videos the true offset scores 0.8–0.95 and the best wrong one about 0.3;
# identical frames score ~0.98.
ACCEPT_SCORE = 0.6
EDGE_IGNORE = 8  # columns at each frame edge left out of matching
MIN_INK = 150  # fewer ink pixels than this in an overlap is too little to judge
MIN_OVERLAP = 0.15  # smallest overlap considered, as a fraction of the frame width
TEMPLATE_WIDTH = 0.2  # width of the matching template, as a fraction of the frame width
SAME_DIFF = 6.0  # mean absolute difference below which two frames count as identical
_CANDIDATES = 6
_REFINE = 3


@dataclass(frozen=True)
class Match:
    dx: int  # columns the content moved left between the two frames
    dy: int
    score: float


@dataclass
class Prepared:
    """A cropped frame with the masks used for matching."""

    out: np.ndarray  # ink image that ends up in the sheet
    ink: np.ndarray  # ink image used for matching (colours removed)
    features: np.ndarray  # notation minus staff lines, 0/1
    tolerant: np.ndarray  # ``features`` dilated by a pixel, to forgive compression noise
    blurred: np.ndarray  # float32 for template matching

    @classmethod
    def from_frame(cls, crop: np.ndarray, remove_color: bool = True, dark: bool = False) -> Prepared:
        """Prepare a cropped BGR frame; ``remove_color`` affects only the sheet output."""
        return cls.from_ink(to_ink(crop, dark=dark), out=to_ink(crop, remove_color, dark))

    @classmethod
    def from_ink(cls, ink: np.ndarray, out: np.ndarray | None = None) -> Prepared:
        marks = ink_mask(ink)
        lines = line_mask(ink, max(40, ink.shape[1] // 8))
        lines = cv2.dilate(lines, np.ones((3, 1), np.uint8))
        features = marks & (1 - lines)
        # Frame edges often carry borders or half-cut glyphs; don't judge by them.
        features[:, :EDGE_IGNORE] = 0
        features[:, -EDGE_IGNORE:] = 0
        tolerant = cv2.dilate(features, np.ones((3, 3), np.uint8))
        blurred = cv2.GaussianBlur(features.astype(np.float32), (5, 5), 0)
        return cls(out if out is not None else ink, ink, features, tolerant, blurred)

    @property
    def width(self) -> int:
        return self.ink.shape[1]


def overlap_score(a: Prepared, b: Prepared, dx: int, dy: int) -> float | None:
    """How well ``a`` shifted left by ``dx`` (down by ``dy``) agrees with ``b``.

    Returns the fraction of notation pixels in the overlap that have a
    counterpart in the other frame, or ``None`` when the overlap holds too
    little notation to judge.
    """
    h, w = a.features.shape
    overlap = w - dx
    if dx < 0 or overlap <= 0 or abs(dy) >= h:
        return None
    a_rows = slice(max(dy, 0), h + min(dy, 0))
    b_rows = slice(max(-dy, 0), h - max(dy, 0))
    fa, ta = a.features[a_rows, dx:], a.tolerant[a_rows, dx:]
    fb, tb = b.features[b_rows, :overlap], b.tolerant[b_rows, :overlap]
    total = int(fa.sum()) + int(fb.sum())
    if total < MIN_INK:
        return None
    hits = int((fa & tb).sum()) + int((fb & ta).sum())
    return hits / total


def _peaks(result: np.ndarray, count: int, radius: int) -> list[tuple[int, int]]:
    """Positions (row, col) of the ``count`` highest peaks, at least ``radius`` apart in x."""
    result = result.copy()
    peaks = []
    for _ in range(count):
        _, best, _, (x, y) = cv2.minMaxLoc(result)
        if not np.isfinite(best) or best <= 0:
            break
        peaks.append((y, x))
        result[:, max(0, x - radius) : x + radius + 1] = -np.inf
    return peaks


def find_shift(a: Prepared, b: Prepared, max_dy: int = 4) -> Match | None:
    """Best scroll offset from ``a`` to ``b``; ``None`` if neither frame says enough."""
    h, w = a.features.shape
    tw = max(16, int(w * TEMPLATE_WIDTH))
    margin = min(max_dy, (h - 8) // 2)

    # Template: the most inked window in the left half of ``b``.
    column_ink = np.concatenate(([0], np.cumsum(b.features.sum(axis=0))))
    starts = np.arange(0, max(1, w // 2 - tw + 1), max(1, tw // 4))
    ink_in_window = column_ink[np.minimum(starts + tw, w)] - column_ink[starts]
    best_ink = ink_in_window.max(initial=0)

    candidates = {(0, 0)}
    if best_ink >= MIN_INK // 3:
        # Earliest window with plenty of ink, so large shifts stay detectable.
        x0 = int(starts[np.argmax(ink_in_window >= 0.5 * best_ink)])
        template = b.blurred[margin : h - margin, x0 : x0 + tw]
        result = cv2.matchTemplate(a.blurred, template, cv2.TM_CCOEFF_NORMED)
        for row, col in _peaks(result, _CANDIDATES, radius=max(2, tw // 8)):
            dx, dy = col - x0, row - margin
            if dx >= 0 and w - dx >= MIN_OVERLAP * w:
                candidates.add((dx, dy))

    # Template peaks can land a pixel or two off; refine each locally.
    scored = []
    for cdx, cdy in candidates:
        for dx in range(max(0, cdx - _REFINE), cdx + _REFINE + 1):
            score = overlap_score(a, b, dx, cdy)
            if score is not None:
                scored.append(Match(dx, cdy, score))
    if not scored:
        return None
    # Highest score wins; on a near tie prefer the larger overlap (smaller shift).
    return max(scored, key=lambda m: (round(m.score, 2), -m.dx))


def frames_identical(a: Prepared, b: Prepared) -> bool:
    return float(cv2.absdiff(a.ink, b.ink).mean()) < SAME_DIFF


def _ends_at_barline(frame: Prepared) -> bool:
    """Allow a small blank margin, but no further notes, after the last bar."""
    bars = find_barlines(frame.ink)
    if not bars or bars[-1] < 0.9 * frame.width:
        return False
    return not frame.features[:, bars[-1] + EDGE_IGNORE :].any()


@dataclass
class Stitcher:
    """Accumulates frames into one or more horizontal strips."""

    segments: list[np.ndarray] = field(default_factory=list)
    scrolls: int = 0
    breaks: int = 0
    _committed: list[np.ndarray] = field(default_factory=list)
    _tail: Prepared | None = None
    _repeats: int = 0

    def add(self, frame: Prepared) -> str:
        """Add a frame; return ``start``, ``same``, ``scroll``, ``page`` or ``break``."""
        if self._tail is None:
            self._tail = frame
            return "start"
        if frame.ink.shape != self._tail.ink.shape:
            raise ValueError("All frames must be cropped to the same size.")

        match = find_shift(self._tail, frame)
        if match is not None and match.score >= ACCEPT_SCORE:
            if match.dx > 0:
                # Content that scrolled off the left edge is now final.
                self._committed.append(self._tail.out[:, : match.dx])
                self.scrolls += 1
                kind = "scroll"
            else:
                self._repeats += 1
                kind = "same"
            # Keep the newest copy: later frames are past any fade-in.
            self._tail = frame
            return kind

        if match is None and frames_identical(self._tail, frame):
            self._tail = frame
            return "same"

        # A held, stationary score replaced by another complete system has
        # no shared notes to match. Keep both rows without flagging a gap.
        page = (
            not self._committed
            and self._repeats >= 2
            and _ends_at_barline(self._tail)
            and _ends_at_barline(frame)
        )
        self._close_segment()
        self._tail = frame
        if page:
            return "page"
        self.breaks += 1
        return "break"

    def _close_segment(self) -> None:
        if self._tail is not None:
            self.segments.append(np.hstack([*self._committed, self._tail.out]))
        self._committed = []
        self._repeats = 0
        self._tail = None

    def finish(self) -> list[np.ndarray]:
        self._close_segment()
        return self.segments

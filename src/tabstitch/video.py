"""Read frames from a video file with OpenCV."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .errors import TabStitchError


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@contextmanager
def _open(path: Path) -> Iterator[cv2.VideoCapture]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise TabStitchError(f"Couldn't open {path.name} as a video.")
    try:
        yield cap
    finally:
        cap.release()


def probe(path: Path) -> VideoInfo:
    with _open(path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        info = VideoInfo(
            fps=fps if fps > 0 else 30.0,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    if info.frame_count <= 0 or info.width <= 0:
        raise TabStitchError(f"{path.name} has no readable video frames.")
    return info


def frames_at(path: Path, times: list[float]) -> list[tuple[float, np.ndarray]]:
    """Frames nearest to each time in ``times`` (seconds); unreadable ones are skipped."""
    out = []
    with _open(path) as cap:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
            ok, frame = cap.read()
            if ok:
                out.append((t, frame))
    return out


def iter_frames(
    path: Path,
    step: float,
    start: float | None = None,
    end: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(time, frame)`` every ``step`` seconds between ``start`` and ``end``.

    Frames are read sequentially (``grab`` skips decoding to RGB for frames we
    don't keep), which is both faster and more accurate than seeking.
    """
    info = probe(path)
    first = int(round((start or 0.0) * info.fps))
    # ``end`` is exclusive: the frame shown at exactly ``end`` is not part of the range.
    last = info.frame_count - 1 if end is None else min(info.frame_count - 1, math.ceil(end * info.fps) - 1)
    every = max(1, int(round(step * info.fps)))
    with _open(path) as cap:
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        while index <= last:
            if not cap.grab():
                break
            if (index - first) % every == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield index / info.fps, frame
            index += 1

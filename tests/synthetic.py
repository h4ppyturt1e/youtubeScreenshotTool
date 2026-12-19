"""Deterministic guitar tab and a scrolling video with moving playback overlays."""

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 540
WINDOW, BAND = 760, 160
TOP = HEIGHT - BAND
MEASURE = 190
JUMP = 285
OFFSETS = range(0, 5 * JUMP + 1, JUMP)
LENGTH = WINDOW + OFFSETS[-1]
FPS = 4


def draw_strip(seed=42):
    rng = np.random.default_rng(seed)
    strip = np.full((BAND, LENGTH), 245, np.uint8)
    strings = range(48, 149, 20)
    for y in strings:
        strip[y, :] = 200
    for x in range(0, LENGTH, MEASURE):
        if x:
            cv2.line(strip, (x - 1, strings[0]), (x - 1, strings[-1]), 35)
        chord = rng.choice(["Am", "G", "F", "C", "Em", "D7"])
        cv2.putText(strip, chord, (x + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, 30, 2)
        for center in range(x + 18, x + MEASURE, 31):
            y = int(rng.choice(strings))
            fret = str(rng.integers(0, 10))
            cv2.rectangle(strip, (center - 8, y - 9), (center + 8, y + 9), 255, -1)
            cv2.putText(strip, fret, (center - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, 20, 2, cv2.LINE_AA)
    return strip


def crop(strip, offset, tick):
    view = cv2.cvtColor(strip[:, offset:offset + WINDOW], cv2.COLOR_GRAY2BGR)
    left = (tick * 37) % (WINDOW - MEASURE)
    highlight = view[:, left:left + MEASURE]
    yellow = np.full_like(highlight, (0, 255, 255))
    cv2.addWeighted(highlight, .75, yellow, .25, 0, dst=highlight)
    cursor = left + (tick * 17) % MEASURE
    cv2.line(view, (cursor, 0), (cursor, BAND - 1), (255, 50, 0), 2)
    return view


def frame(strip, offset, tick):
    image = np.full((HEIGHT, WIDTH, 3), 25, np.uint8)
    rng = np.random.default_rng(tick)
    camera = rng.integers(0, 256, (48, 96, 3), dtype=np.uint8)
    image[:TOP - 12] = cv2.resize(camera, (WIDTH, TOP - 12))
    image[TOP:, :WINDOW] = crop(strip, offset, tick)
    image[TOP + 5:-5, WINDOW + 5:-5] = 255
    cv2.putText(image, "Am", (WINDOW + 42, TOP + 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    return image


def write_video(path: Path, strip):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), "OpenCV could not open the mp4v writer"
    try:
        for tick in range(len(OFFSETS) * FPS):
            writer.write(frame(strip, OFFSETS[tick // FPS], tick))
    finally:
        writer.release()
    return path

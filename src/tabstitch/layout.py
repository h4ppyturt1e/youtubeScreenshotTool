"""Clean up stitched strips, wrap them into rows, and export PNG and PDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import detect_staves, ink_mask

PAPER_SIZES_MM = {"Letter": (215.9, 279.4), "A4": (210.0, 297.0)}
BARLINE_COVERAGE = 0.97  # fraction of a staff a column must ink to be a barline (strum arrows reach ~0.9)
MIN_ROW_FILL = 0.6  # never break a row before this fraction of the target width


def clean(strip: np.ndarray, contrast: float = 1.6) -> np.ndarray:
    """Make the paper pure white and darken faint ink, for printing."""
    paper = float(np.percentile(strip, 60))
    if paper <= 0:
        return strip
    levels = strip.astype(np.float32) * (255.0 / paper)
    levels = 255.0 - (255.0 - levels) * contrast
    out = np.clip(levels, 0, 255)
    out[out > 235] = 255  # compression speckle in the margins
    return out.astype(np.uint8)


def find_barlines(strip: np.ndarray) -> list[int]:
    """X positions (right edge) of barlines: columns that ink a whole staff top to bottom."""
    staves = detect_staves(strip, min_fraction=0.1)
    if not staves:
        return []
    staff = max(staves, key=lambda s: (s.x1 - s.x0) * s.lines)
    marks = ink_mask(strip)[staff.top : staff.bottom + 1]
    coverage = marks.mean(axis=0)
    columns = np.flatnonzero(coverage >= BARLINE_COVERAGE)
    if columns.size == 0:
        return []
    # A thick or double barline is several adjacent columns; keep each group's right edge.
    ends = np.flatnonzero(np.diff(columns) > 3)
    return [int(columns[i]) + 1 for i in ends] + [int(columns[-1]) + 1]


def _quietest_column(strip: np.ndarray, lo: int, hi: int) -> int:
    """Column in [lo, hi) with the least notation, preferring the rightmost on ties."""
    ink = ink_mask(strip)[:, lo:hi].sum(axis=0)
    return lo + int(len(ink) - 1 - np.argmin(ink[::-1]))


def wrap(strip: np.ndarray, width: int) -> list[np.ndarray]:
    """Split a strip into rows no wider than ``width``, breaking after barlines."""
    total = strip.shape[1]
    if total <= width:
        return [strip]
    barlines = find_barlines(strip)
    rows = []
    start = 0
    while total - start > width:
        lo, hi = start + int(width * MIN_ROW_FILL), start + width
        fits = [b for b in barlines if lo <= b <= hi]
        cut = fits[-1] if fits else _quietest_column(strip, lo, hi)
        cut = max(cut, start + 1)  # always make progress, even for tiny widths
        rows.append(strip[:, start:cut])
        start = cut
    rows.append(strip[:, start:])
    return [r for r in rows if r.shape[1] > 0]


@dataclass(frozen=True)
class Sheet:
    rows: list[np.ndarray]
    width: int  # widest row

    @classmethod
    def from_strips(cls, strips: list[np.ndarray], row_width: int) -> Sheet:
        rows = [row for strip in strips for row in wrap(strip, row_width)]
        return cls(rows, max(r.shape[1] for r in rows))


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "Helvetica.ttc", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def render_png(sheet: Sheet, path: Path) -> Path:
    """All rows stacked on one tall image."""
    gap = max(12, sheet.rows[0].shape[0] // 6)
    margin = gap
    height = sum(r.shape[0] for r in sheet.rows) + gap * (len(sheet.rows) - 1) + 2 * margin
    canvas = np.full((height, sheet.width + 2 * margin), 255, np.uint8)
    y = margin
    for row in sheet.rows:
        canvas[y : y + row.shape[0], margin : margin + row.shape[1]] = row
        y += row.shape[0] + gap
    Image.fromarray(canvas).save(path, optimize=True)
    return path


def render_pages(sheet: Sheet, title: str, paper: str = "Letter") -> list[Image.Image]:
    """Lay rows out on portrait pages at the strip's native resolution."""
    paper_w_mm, paper_h_mm = PAPER_SIZES_MM[paper]
    margin = int(sheet.width * 0.06)
    page_w = sheet.width + 2 * margin
    page_h = int(page_w * paper_h_mm / paper_w_mm)
    row_h = max(r.shape[0] for r in sheet.rows)
    gap = row_h // 5
    title_font = _font(max(14, page_w // 45))
    footer_font = _font(max(10, page_w // 90))

    pages: list[Image.Image] = []
    page = draw = None
    y = 0

    def new_page() -> None:
        nonlocal page, draw, y
        page = Image.new("L", (page_w, page_h), 255)
        draw = ImageDraw.Draw(page)
        pages.append(page)
        y = margin
        if len(pages) == 1 and title:
            draw.text((margin, y), title, fill=0, font=title_font)
            y += int(title_font.size * 2)

    bottom = page_h - margin
    for row in sheet.rows:
        if page is None or y + row.shape[0] > bottom:
            new_page()
        page.paste(Image.fromarray(row), (margin, y))
        y += row.shape[0] + gap

    if len(pages) > 1:
        for number, page in enumerate(pages, start=1):
            label = f"{number} / {len(pages)}"
            draw = ImageDraw.Draw(page)
            text_w = draw.textlength(label, font=footer_font)
            draw.text(((page_w - text_w) / 2, page_h - margin / 2), label, fill=128, font=footer_font)
    return pages


def render_pdf(sheet: Sheet, title: str, path: Path, paper: str = "Letter") -> int:
    """Write a multi-page PDF; returns the page count."""
    pages = render_pages(sheet, title, paper)
    dpi = pages[0].width / (PAPER_SIZES_MM[paper][0] / 25.4)
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=dpi, title=title)
    return len(pages)

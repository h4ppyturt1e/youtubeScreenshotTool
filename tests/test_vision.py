import cv2
import numpy as np
import pytest

from tabstitch import analysis, layout, stitch

from . import synthetic as syn


@pytest.fixture(scope="module")
def strip():
    return syn.draw_strip()


def prepared(strip, offset, tick):
    return stitch.Prepared.from_frame(syn.crop(strip, offset, tick))


def test_detect_region_excludes_chord_box(strip):
    frames = [syn.frame(strip, x, i) for i, x in enumerate(syn.OFFSETS)]
    region = analysis.detect_region(frames)
    assert region is not None
    assert 0 <= region.x <= 4
    assert abs(region.y - syn.TOP) <= 5
    assert abs(region.y + region.h - syn.HEIGHT) <= 4
    assert syn.WINDOW - 5 <= region.x + region.w < syn.WINDOW + 5


def test_dark_band_excludes_coloured_borders(strip):
    frame = np.full((syn.BAND + 80, syn.WINDOW, 3), (0, 0, 100), np.uint8)
    frame[30:-30] = 10
    frame[30:30 + syn.BAND] = 255 - cv2.cvtColor(strip[:, :syn.WINDOW], cv2.COLOR_GRAY2BGR)
    # A rhythm stem reaches below the staff, close to the lower border.
    frame[-60:-36, 100] = 255
    region = analysis.detect_region_in_frame(frame)
    assert region is not None
    assert 30 <= region.y < 40  # keep the chord names
    assert len(frame) - 36 <= region.y + region.h <= len(frame) - 30


@pytest.mark.parametrize("dx", [0, 75, syn.JUMP, 450])
def test_shift_with_moving_overlays(strip, dx):
    match = stitch.find_shift(prepared(strip, 0, 0), prepared(strip, dx, 5))
    assert match is not None
    assert abs(match.dx - dx) <= 1
    assert match.dy == 0
    assert match.score > 0.85


def test_unrelated_frames_score_low(strip):
    other = syn.draw_strip(seed=123)
    match = stitch.find_shift(prepared(strip, 0, 0), prepared(other, 110, 3))
    assert match is not None
    assert match.score < stitch.ACCEPT_SCORE


def test_reconstructed_strip(strip):
    stitcher = stitch.Stitcher()
    for i, offset in enumerate(syn.OFFSETS):
        stitcher.add(prepared(strip, offset, i * syn.FPS))
    result, = stitcher.finish()
    assert result.shape[0] == syn.BAND
    assert result.shape[1] == pytest.approx(syn.LENGTH, rel=0.01)
    # Allow for a pixel of drift per join when comparing the notation.
    aligned = cv2.resize(result, (syn.LENGTH, syn.BAND))
    assert np.corrcoef(aligned.ravel(), strip.ravel())[0, 1] > 0.90


def test_page_jump_starts_second_segment(strip):
    stitcher = stitch.Stitcher()
    first = prepared(strip, 0, 0)
    last = prepared(strip, syn.OFFSETS[-1], 5)
    stitcher.add(first)
    assert stitcher.add(last) == "break"
    a, b = stitcher.finish()
    assert stitcher.breaks == 1
    np.testing.assert_array_equal(a, first.out)
    np.testing.assert_array_equal(b, last.out)


@pytest.mark.parametrize("offset, kind", [(0, "page"), (75, "break")])
def test_held_pages_require_a_complete_last_measure(strip, offset, kind):
    stitcher = stitch.Stitcher()
    first = prepared(strip, 0, 0)
    second = prepared(syn.draw_strip(seed=0), offset, 0)
    for _ in range(3):
        stitcher.add(first)
    assert stitcher.add(second) == kind
    a, b = stitcher.finish()
    assert stitcher.breaks == int(kind == "break")
    np.testing.assert_array_equal(a, first.out)
    np.testing.assert_array_equal(b, second.out)


def test_wrap_at_drawn_barlines(strip):
    bars = list(range(syn.MEASURE, syn.LENGTH, syn.MEASURE))
    assert layout.find_barlines(strip) == bars
    limit = 3 * syn.MEASURE + 80
    rows = layout.wrap(strip, limit)
    widths = [row.shape[1] for row in rows]
    assert len(rows) > 1
    assert all(0 < width <= limit for width in widths)
    assert all(cut in bars for cut in np.cumsum(widths)[:-1])
    np.testing.assert_array_equal(np.hstack(rows), strip)


def test_single_pixel_rows_make_progress(monkeypatch):
    # Stop a stalled loop before it can allocate an unbounded list of rows.
    choose = layout._quietest_column
    seen = set()

    def guarded_cut(strip, lo, hi):
        assert (lo, hi) not in seen, "wrap repeated a cut without advancing"
        seen.add((lo, hi))
        return choose(strip, lo, hi)

    monkeypatch.setattr(layout, "_quietest_column", guarded_cut)
    strip = np.full((16, 3), 245, np.uint8)
    rows = layout.wrap(strip, 1)
    assert [row.shape[1] for row in rows] == [1, 1, 1]

import pytest

from tabstitch.analysis import Rect
from tabstitch.timecode import format_timecode, parse_timecode


@pytest.mark.parametrize(("text", "seconds"), [
    (None, None), ("  ", None), ("0", 0), ("90.25", 90.25),
    (" 1:30 ", 90), ("62:03", 3723), ("1:02:03.5", 3723.5),
])
def test_parse_timecode(text, seconds):
    assert parse_timecode(text) == seconds


@pytest.mark.parametrize("text", ["abc", "-1", "1:-2", "1:", "1::03", "1:60", "0:60:00", "1:2:3:4"])
def test_bad_timecode(text):
    with pytest.raises(ValueError, match="Invalid time"):
        parse_timecode(text)


@pytest.mark.parametrize("text", ["nan", "inf"])
def test_nonfinite_timecode(text):
    with pytest.raises(ValueError):
        parse_timecode(text)


@pytest.mark.parametrize(("value", "expected"), [
    (-5, "0:00"), (0, "0:00"), (59.8, "1:00"), (90, "1:30"),
    (3599.4, "59:59"), (3599.9, "1:00:00"), (3723, "1:02:03"),
])
def test_format_timecode(value, expected):
    assert format_timecode(value) == expected
    assert parse_timecode(expected) == max(0, round(value))


def test_rect_parse():
    rect = Rect.parse("0, 380, 760, 160")
    assert rect == Rect(0, 380, 760, 160)
    assert Rect.parse(str(rect)) == rect


@pytest.mark.parametrize("text", ["", "1,2,3", "1,2,3,4,5", "x,2,3,4", "-1,0,1,2",
                                  "0,-1,1,2", "0,0,0,2", "0,0,1,-2"])
def test_bad_rect(text):
    with pytest.raises(ValueError, match="Invalid area"):
        Rect.parse(text)

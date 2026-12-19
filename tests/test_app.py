import io
import runpy
import sys
from types import ModuleType
from unittest.mock import Mock

from PIL import Image
import pytest

from tabstitch import cli, pipeline, source
from tabstitch.analysis import Rect
from tabstitch.errors import TabStitchError

from . import synthetic as syn


@pytest.fixture
def video(tmp_path):
    return syn.write_video(tmp_path / "lesson.mp4", syn.draw_strip())


def test_pipeline(video, tmp_path):
    result = pipeline.run(source.resolve(str(video)), pipeline.Settings(), tmp_path)
    assert result.gaps == 0
    assert not result.warnings
    assert result.frames_used >= len(syn.OFFSETS)
    assert result.rows >= 3
    assert result.pages >= 1
    assert result.pdf.read_bytes().startswith(b"%PDF-")
    with Image.open(result.png) as image:
        assert image.format == "PNG"
        assert image.height >= result.rows * (syn.BAND - 5)
        image.verify()


def test_cli(video, tmp_path, capsys):
    assert cli.main([str(video), "-o", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    pdf = tmp_path / "lesson" / "lesson.pdf"
    assert out.strip() == str(pdf)
    assert pdf.is_file()
    assert "\r" not in err
    assert err.count("Reading frames") == 1
    assert "Done" in err


def test_cli_options_and_warnings(tmp_path, monkeypatch, capsys):
    pdf = tmp_path / "example.pdf"
    resolved = source.VideoSource(tmp_path / "input.mp4", "example")
    monkeypatch.setattr(source, "resolve", Mock(return_value=resolved))
    result = pipeline.Result(pdf, pdf.with_suffix(".png"), 1, 2, 5, 1, ["Check the join"])
    run = Mock(return_value=result)
    monkeypatch.setattr(pipeline, "run", run)
    opener = Mock()
    monkeypatch.setattr(cli, "_open_pdf", opener)
    monkeypatch.setattr(pipeline, "default_output_dir", lambda: tmp_path)
    assert cli.main([
        "https://example.org/video", "--start", "1:02.5", "--end", "90",
        "--area", "0,380,760,160", "--step", "0.25", "--row-width", "700",
        "--paper", "A4", "--keep-color", "--no-clean", "--open",
    ]) == 0
    assert run.call_args.args == (resolved, pipeline.Settings(
        start=62.5, end=90, region=Rect(0, 380, 760, 160), step=0.25,
        row_width=700, paper="A4", remove_color=False, clean=False,
    ), tmp_path)
    opener.assert_called_once_with(pdf)
    out, err = capsys.readouterr()
    assert out.strip() == str(pdf)
    assert "Check the join" in err


@pytest.mark.parametrize(("option", "value", "message"), [
    ("--start", "1:60", "Invalid time"), ("--end", "oops", "Invalid time"),
    ("--start", "nan", "Invalid time"), ("--area", "0,10", "Invalid area"),
    ("--step", "0", "positive"), ("--row-width", "1", "at least 2"),
])
def test_cli_usage_errors(option, value, message, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["video.mp4", option, value])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out
    assert option in err and message in err


@pytest.mark.parametrize(("error", "status", "message"), [
    (KeyboardInterrupt(), 130, "Cancelled."),
    (TabStitchError("Bad video"), 1, "Bad video"),
])
def test_cli_failure_finishes_tty_line(error, status, message, monkeypatch, capsys):
    def fail(text, *, progress):
        progress(0, "Loading")
        progress(0.5, "Reading")
        raise error

    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(source, "resolve", fail)
    assert cli.main(["video.mp4"]) == status
    assert capsys.readouterr().out == ""
    progress, failure = stream.getvalue().split("\n", 1)
    assert "\r" in progress and "50%" in progress
    assert failure.strip() == message


@pytest.mark.parametrize("args", [[], ["video.mp4"]])
def test_module_dispatch(args, monkeypatch):
    gui = ModuleType("tabstitch.gui.app")
    gui.main = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, gui.__name__, gui)
    command = Mock(return_value=1)
    monkeypatch.setattr(cli, "main", command)
    monkeypatch.setattr(sys, "argv", ["tabstitch", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("tabstitch", run_name="__main__")
    assert exc.value.code == (1 if args else 0)
    assert gui.main.called == (not args)
    assert command.called == bool(args)

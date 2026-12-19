"""Command-line interface for TabStitch."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from . import pipeline, source
from .analysis import Rect
from .errors import Cancelled, TabStitchError
from .timecode import parse_timecode


def _time(text: str) -> float | None:
    try:
        value = parse_timecode(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _area(text: str) -> Rect:
    try:
        return Rect.parse(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="tabstitch", description="Turn a guitar-tab video into a PDF and PNG."
    )
    parser.add_argument("source", help="video URL or local file")
    parser.add_argument("-o", "--output", type=Path, metavar="DIR",
                        default=pipeline.default_output_dir(), help="output folder (default: %(default)s)")
    parser.add_argument("--start", type=_time, metavar="TIME", help="start at seconds, M:SS or H:MM:SS")
    parser.add_argument("--end", type=_time, metavar="TIME", help="stop at seconds, M:SS or H:MM:SS")
    parser.add_argument("--area", type=_area, metavar="X,Y,W,H", help="crop in pixels (default: auto)")
    parser.add_argument("--step", type=float, default=0.5, metavar="SECONDS",
                        help="sample interval (default: %(default)s)")
    parser.add_argument("--row-width", type=int, metavar="PX", help="maximum row width (default: crop width)")
    parser.add_argument("--paper", choices=("Letter", "A4"), default="Letter", help="PDF size (default: Letter)")
    parser.add_argument("--keep-color", action="store_true", help="retain coloured marks in greyscale")
    parser.add_argument("--no-clean", action="store_true", help="skip paper and contrast cleanup")
    parser.add_argument("--open", action="store_true", help="open the finished PDF")
    args = parser.parse_args(argv)
    if not math.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be a positive, finite number of seconds")
    if args.row_width is not None and args.row_width < 2:
        parser.error("--row-width must be at least 2 pixels")
    return args


class _Progress:
    def __init__(self):
        self.tty = sys.stderr.isatty()
        self.width = 0
        self.last_stage = None

    def __call__(self, fraction: float, message: str) -> None:
        if self.tty:
            line = f"{fraction:4.0%} {message}"
            print("\r" + line.ljust(self.width), file=sys.stderr, end="", flush=True)
            self.width = len(line)
        else:
            # Download and frame counters follow the ellipsis.
            stage = message.partition("…")[0]
            if stage != self.last_stage:
                print(stage, file=sys.stderr)
                self.last_stage = stage

    def finish(self) -> None:
        if self.width:
            print(file=sys.stderr)


def _open_pdf(path: Path) -> None:
    path = path.resolve()
    if sys.platform == "win32":
        os.startfile(path)
    else:
        command = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([command, str(path)], check=True, stdout=subprocess.DEVNULL)


def main(argv=None) -> int:
    # Redirected output on Windows defaults to a legacy code page that can't
    # encode titles or the "…" in progress messages; never crash over that.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        args = _parse_args(argv)
        settings = pipeline.Settings(
            region=args.area, start=args.start, end=args.end, step=args.step,
            row_width=args.row_width, paper=args.paper,
            remove_color=not args.keep_color, clean=not args.no_clean,
        )
        progress = _Progress()
        try:
            video = source.resolve(args.source, progress=progress)
            result = pipeline.run(video, settings, args.output.expanduser(), progress=progress)
        finally:
            progress.finish()

        for warning in result.warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        if args.open:
            try:
                _open_pdf(result.pdf)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"Warning: Couldn't open the PDF: {exc}", file=sys.stderr)
        print(result.pdf)
        return 0
    except (KeyboardInterrupt, Cancelled):
        print("Cancelled.", file=sys.stderr)
        return 130
    except (TabStitchError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1

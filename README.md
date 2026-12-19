# TabStitch

TabStitch turns a video of scrolling guitar tablature or sheet music into a printable PDF and a single tall PNG. Use a local video or paste a YouTube link. Each export goes into a subfolder named after the video.

## Install

Use Python 3.10 or later. From the project directory, create and activate a virtual environment, then install TabStitch.

```sh
python -m venv .venv
source .venv/bin/activate
pip install .
```

In Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step. For YouTube downloads through yt-dlp, Node.js or Deno on your `PATH` is recommended.

## GUI

Run `tabstitch-gui` or `python -m tabstitch` without arguments. Choose a file or paste a video link and select **Load**. Check the detected tab area, adjust the time range if needed, then select **Create sheet**.

## Command line

```sh
tabstitch lesson.mp4 --open
tabstitch "https://www.youtube.com/watch?v=VIDEO_ID" --start 0:15 --end 3:42.5 -o sheets
python -m tabstitch lesson.mp4 --area 0,380,760,160 --step 0.25 --paper A4
```

The CLI prints the PDF path to standard output. Progress and warnings go to standard error.

| Option | Effect |
| --- | --- |
| `-o DIR`, `--output DIR` | Set the parent folder. Defaults to `~/Documents/TabStitch` if Documents exists, otherwise `~/TabStitch`. |
| `--start TIME`, `--end TIME` | Limit the export to part of the video. Use seconds, `M:SS` or `H:MM:SS`. Fractional seconds are allowed. |
| `--area X,Y,W,H` | Override automatic detection. Give the left and top offsets from the upper-left corner of the frame, then width and height, all in pixels. |
| `--step SECONDS` | Sample every 0.5 seconds by default. Try a smaller interval for fast scrolling. |
| `--row-width PX` | Set the maximum row width (at least 2 pixels). Defaults to the width of the tab area. |
| `--paper {Letter,A4}` | Choose the PDF paper size. Defaults to Letter. |
| `--keep-color` | Keep coloured highlights and cursors as shades of grey. |
| `--no-clean` | Skip paper whitening and ink darkening. |
| `--open` | Open the finished PDF in your default viewer. |

## How it works

TabStitch finds the tab area by looking for evenly spaced staff lines across several frames. It suppresses coloured highlights and cursors, estimates horizontal movement, and checks the notation across the entire overlap before joining frames. Page turns and other unmatched jumps start new rows. Long strips wrap at barlines where possible.

Downloads are cached by video ID under `tabstitch/videos` in your user cache directory so you can retry with a different crop or time range.

## Limitations

Use videos that scroll horizontally or turn pages. Vertical scrolling is unsupported. If you see a warning about frames that did not line up, check the row breaks for missing or repeated bars.

## Development

In the activated environment, install the development dependencies and run the tests. The tests generate a short video locally.

```sh
pip install -e ".[dev]"
python -m pytest -q
```

## License

[MIT](LICENSE).

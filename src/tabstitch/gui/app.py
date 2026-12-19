"""TabStitch desktop application."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMimeData, QSettings, QSignalBlocker, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import (
    QCloseEvent, QDesktopServices, QDragEnterEvent, QDropEvent, QImage, QPixmap, QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import pipeline, source, video
from ..analysis import Rect
from ..errors import Cancelled, TabStitchError
from ..timecode import format_timecode, parse_timecode
from .crop_view import CropView
from .worker import Job, Worker


def _drop_text(data: QMimeData) -> str:
    urls = data.urls()
    if urls:
        url = urls[0]
        if url.isLocalFile():
            return url.toLocalFile()
        if url.scheme() in ("http", "https"):
            return url.toString()
    text = data.text().strip()
    return text if source.looks_like_url(text) else ""


class _SheetPreview(QScrollArea):
    """Fit the full sheet to the viewport width without resampling on resize."""

    def __init__(self) -> None:
        super().__init__()
        self._label = QLabel()
        self._label.setScaledContents(True)
        self.setWidget(self._label)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("Sheet preview")

    def set_image(self, image: QImage) -> None:
        self._label.setPixmap(QPixmap.fromImage(image))
        self._fit()
        self.verticalScrollBar().setValue(0)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        pixmap = self._label.pixmap()
        if not pixmap.isNull():
            width = self.viewport().width()
            self._label.resize(width, round(width * pixmap.height() / pixmap.width()))


class MainWindow(QMainWindow):
    """Edit one video and display its generated sheet."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TabStitch")
        self.resize(1200, 760)
        self.setAcceptDrops(True)
        self._prefs = QSettings("TabStitch", "TabStitch")
        self._worker: Worker | None = None
        self._closing = False
        self._scrubbing = False
        self._source: source.VideoSource | None = None
        self._loaded_text = ""
        self._info: video.VideoInfo | None = None
        self._range: tuple[float | None, float | None] | None = (None, None)
        self._seek = QTimer(self, singleShot=True)
        self._seek.timeout.connect(self._scrub)
        self._preview_ms = 0

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(12)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Paste a YouTube link or drop a video file")
        self.input.setAccessibleName("Video file or YouTube link")
        self.input.setClearButtonEnabled(True)
        self.input.returnPressed.connect(self._load)
        self.browse = QPushButton("Browse…")
        self.browse.setAccessibleName("Browse for a video")
        self.browse.clicked.connect(self._browse_video)
        self.load = QPushButton("Load")
        self.load.clicked.connect(self._load)
        top = QHBoxLayout()
        top.addWidget(self.input, 1)
        top.addWidget(self.browse)
        top.addWidget(self.load)
        layout.addLayout(top)

        self.stack = QStackedWidget()
        self.editor = QWidget()
        self.stack.addWidget(self.editor)
        center = QHBoxLayout(self.editor)
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(12)
        preview = QVBoxLayout()
        self.crop = CropView()
        preview.addWidget(self.crop, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Preview time")
        self.slider.setToolTip("Scrub through the video to check the selected area")
        self.slider.setSingleStep(100)
        self.slider.setPageStep(5000)
        self.slider.valueChanged.connect(self._slider_changed)
        self.slider.sliderReleased.connect(lambda: self._seek.start(0))
        self.time = QLabel("0:00 / 0:00")
        timeline = QHBoxLayout()
        timeline.addWidget(self.slider, 1)
        timeline.addWidget(self.time)
        preview.addLayout(timeline)
        center.addLayout(preview, 1)
        self.panel = self._settings_panel()
        center.addWidget(self.panel)
        self.results = self._result_page()
        self.stack.addWidget(self.results)
        layout.addWidget(self.stack, 1)

        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.progress.setAccessibleName("Progress")
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self._cancel)
        self.create = QPushButton("Create sheet")
        self.create.setShortcut("Ctrl+Return")
        self.create.setToolTip("Create a PDF and PNG from the selected area (Ctrl+Enter)")
        self.create.clicked.connect(self._create)
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.status, 2)
        bottom.addWidget(self.cancel)
        bottom.addWidget(self.create)
        layout.addLayout(bottom)

        # Let the window handle file drops even over editable controls.
        for edit in self.findChildren(QLineEdit):
            edit.setAcceptDrops(False)
        self.crop.regionChanged.connect(self._refresh)
        self.input.textChanged.connect(self._validate)
        text = QApplication.clipboard().text().strip()
        url = QUrl(text if "://" in text else f"https://{text}")
        host = url.host().lower()
        if (
            url.isValid() and url.scheme() in ("http", "https")
            and not any(c.isspace() for c in text)
            and (host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com"))
        ):
            self.input.setText(text if source.looks_like_url(text) else url.toString())
        self._refresh()
        self.input.setFocus()

    def _settings_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        group = QGroupBox("Video range")
        form = QFormLayout(group)
        self.start = QLineEdit()
        self.end = QLineEdit()
        self.set_times: list[QPushButton] = []
        for name, edit, hint in (("Start", self.start, "Beginning"), ("End", self.end, "End of video")):
            edit.setPlaceholderText(hint)
            edit.setToolTip("Enter seconds, M:SS or H:MM:SS. Leave blank for the full range.")
            edit.textChanged.connect(self._validate)
            button = QPushButton("Set from slider")
            button.setAccessibleName(f"Set {name.lower()} from slider")
            button.clicked.connect(lambda checked=False, field=edit: self._set_time(field))
            self.set_times.append(button)
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(button)
            label = QLabel(name)
            label.setBuddy(edit)
            form.addRow(label, row)
        self.error = QLabel()
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.error.hide()
        form.addRow(self.error)
        self.detect = QPushButton("Auto-detect area")
        self.detect.setToolTip("Find the tab again in this time range and replace the current selection")
        self.detect.clicked.connect(self._detect)
        form.addRow(self.detect)
        layout.addWidget(group)

        group = QGroupBox("Sheet")
        form = QFormLayout(group)
        self.remove_color = QCheckBox("Remove coloured highlights")
        self.clean = QCheckBox("Clean up for printing")
        self.clean.setToolTip("Whiten the paper and darken the notation")
        for key, box in (("remove_color", self.remove_color), ("clean", self.clean)):
            box.setChecked(self._prefs.value(key, True, type=bool))
            form.addRow(box)
        self.paper = QComboBox()
        self.paper.addItems(["Letter", "A4"])
        self.paper.setCurrentText(self._prefs.value("paper", "Letter", type=str))
        form.addRow("Paper", self.paper)
        self.row_width = QSpinBox()
        self.row_width.setRange(0, 65535)
        self.row_width.setSpecialValueText("Auto")
        self.row_width.setSuffix(" px")
        self.row_width.setToolTip("Auto uses the width of the selected area in video pixels")
        self.row_width.setValue(self._prefs.value("row_width", 0, type=int))
        form.addRow("Row width", self.row_width)
        layout.addWidget(group)

        group = QGroupBox("Output folder")
        row = QHBoxLayout(group)
        self.output = QLineEdit()
        self.output.setAccessibleName("Output folder")
        default = str(pipeline.default_output_dir())
        self.output.setPlaceholderText(default)
        self.output.setText(self._prefs.value("output", default, type=str))
        choose = QPushButton("Browse…")
        choose.setAccessibleName("Browse for output folder")
        choose.clicked.connect(self._browse_output)
        row.addWidget(self.output)
        row.addWidget(choose)
        layout.addWidget(group)
        layout.addStretch()
        return panel

    def _result_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sheet = _SheetPreview()
        layout.addWidget(self.sheet, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        buttons = QHBoxLayout()
        back = QPushButton("Back")
        back.clicked.connect(self._back)
        buttons.addWidget(back)
        buttons.addStretch()
        self.folder = QPushButton("Show in folder")
        self.folder.clicked.connect(lambda: self._open(self._pdf.parent))
        buttons.addWidget(self.folder)
        self.pdf = QPushButton("Open PDF")
        self.pdf.clicked.connect(lambda: self._open(self._pdf))
        buttons.addWidget(self.pdf)
        layout.addLayout(buttons)
        return page

    def _save(self) -> None:
        self._prefs.setValue("output", self.output.text().strip())
        self._prefs.setValue("paper", self.paper.currentText())
        self._prefs.setValue("row_width", self.row_width.value())
        self._prefs.setValue("remove_color", self.remove_color.isChecked())
        self._prefs.setValue("clean", self.clean.isChecked())

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a video", "",
            "Videos (*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.mpg *.mpeg *.ts);;All files (*)",
        )
        if path:
            self.input.setText(path)
            self._load()

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Output folder", self.output.text())
        if path:
            self.output.setText(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if not self._worker and _drop_text(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        text = _drop_text(event.mimeData())
        if text and not self._worker:
            event.acceptProposedAction()
            self.input.setText(text)
            self._load()

    @Slot()
    def _refresh(self) -> None:
        idle = self._worker is None
        editing = self.stack.currentWidget() is self.editor
        loaded = self._source is not None and self._loaded_text == self.input.text().strip()
        ready = idle and loaded and editing
        valid = ready and self._range is not None
        self.input.setEnabled(idle)
        self.browse.setEnabled(idle)
        self.load.setEnabled(idle and bool(self.input.text().strip()) and self._range is not None)
        self.load.setDefault(not loaded)
        self.panel.setEnabled(idle)
        self.slider.setEnabled(ready or self._scrubbing)
        self.crop.setEnabled(ready)
        self.detect.setEnabled(valid)
        for button in self.set_times:
            button.setEnabled(ready)
        self.cancel.setEnabled(not idle)
        self.create.setEnabled(valid and self.crop.region is not None)
        self.create.setDefault(loaded and editing)
        self.create.setVisible(editing)
        self.cancel.setVisible(editing)

    def _set_time(self, field: QLineEdit) -> None:
        seconds, ms = divmod(self.slider.value(), 1000)
        text = format_timecode(seconds)
        if ms:
            text += f".{ms:03d}".rstrip("0")
        field.setText(text)

    @Slot()
    def _validate(self) -> None:
        try:
            start = parse_timecode(self.start.text())
            end = parse_timecode(self.end.text())
            if any(t is not None and not math.isfinite(t) for t in (start, end)):
                raise ValueError("Enter a finite time.")
            if end is not None and end <= (start or 0):
                raise ValueError("End must be after start.")
            if self._info and self.input.text().strip() == self._loaded_text:
                if (start or 0) >= self._info.duration:
                    raise ValueError("Start must be before the end of the video.")
                if end is not None and end > math.ceil(self._info.duration):
                    raise ValueError("End exceeds the video duration.")
        except ValueError as exc:
            self._range = None
            self.error.setText(str(exc))
            self.error.show()
        else:
            self._range = (start, end)
            self.error.hide()
        self._refresh()

    @Slot()
    def _load(self) -> None:
        text = self.input.text().strip()
        if not text or self._worker:
            return
        if self._range is None:
            self.start.setFocus()
            return
        start, end = self._range

        def load(
            progress: pipeline.ProgressFn, cancel: pipeline.CancelFn
        ) -> tuple[source.VideoSource, pipeline.Analysis]:
            item = source.resolve(text, progress=progress, cancel=cancel)
            if cancel():
                raise Cancelled()
            progress(0, "Finding the tab area…")
            return item, pipeline.analyze(item.path, start, end)

        self._back()
        self._begin("Loading video…", load, self._loaded)

    def _loaded(self, data: tuple[source.VideoSource, pipeline.Analysis]) -> None:
        self._source, analysis = data
        self._loaded_text = self.input.text().strip()
        self._analyzed(analysis)

    def _detect(self) -> None:
        if self._source and self._range:
            path = self._source.path
            start, end = self._range
            self._begin(
                "Finding the tab area…",
                lambda progress, cancel: pipeline.analyze(path, start, end),
                self._analyzed,
            )

    def _analyzed(self, analysis: pipeline.Analysis) -> None:
        self._info = info = analysis.info
        self.crop.set_frame(analysis.preview)
        region = analysis.region
        if region is None:
            top = info.height * 2 // 3
            region = Rect(0, top, info.width, info.height - top)
            self.status.setText("Couldn't find the tab automatically - drag a box around it.")
        else:
            self.status.setText("Adjust the box to include the tab area.")
        self.crop.set_region(region)
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, int(info.duration * 1000))
            self.slider.setValue(round(analysis.preview_time * 1000))
        self._preview_ms = self.slider.value()
        self._show_time()
        self._validate()

    def _show_time(self) -> None:
        if self._info:
            self.time.setText(
                f"{format_timecode(self.slider.value() / 1000)} / {format_timecode(self._info.duration)}"
            )

    def _slider_changed(self) -> None:
        self._show_time()
        if not self.slider.isSliderDown():
            self._seek.start(120)

    def _scrub(self) -> None:
        if self._worker or not self._info or not self._source or not self.slider.isEnabled():
            return
        ms = self.slider.value()
        if ms == self._preview_ms or self.slider.isSliderDown():
            return
        path = self._source.path
        last = (self._info.frame_count - 1) / self._info.fps
        t = min(ms / 1000, last)

        def read(progress: pipeline.ProgressFn, cancel: pipeline.CancelFn) -> np.ndarray:
            frames = video.frames_at(path, [t])
            if not frames:
                raise TabStitchError("Couldn't read a frame at this time.")
            return frames[0][1]

        def display(frame: np.ndarray) -> None:
            if ms == self.slider.value():
                self._preview_ms = ms
                self.crop.set_frame(frame)
            self.status.setText("")

        self._scrubbing = True
        self._begin("Reading preview…", read, display)

    def _create(self) -> None:
        if not self.create.isEnabled() or not self._source or not self._range:
            return
        self._save()
        item = self._source
        start, end = self._range
        settings = pipeline.Settings(
            region=self.crop.region, start=start, end=end,
            remove_color=self.remove_color.isChecked(), clean=self.clean.isChecked(),
            paper=self.paper.currentText(), row_width=self.row_width.value() or None,
        )
        folder = self.output.text().strip()

        def create(
            progress: pipeline.ProgressFn, cancel: pipeline.CancelFn
        ) -> tuple[pipeline.Result, QImage]:
            output = Path(folder).expanduser() if folder else pipeline.default_output_dir()
            result = pipeline.run(item, settings, output, progress, cancel)
            return result, QImage(str(result.png))

        self._begin("Creating sheet…", create, self._created)

    def _created(self, data: tuple[pipeline.Result, QImage]) -> None:
        result, image = data
        self._pdf = result.pdf.absolute()
        pages = f"{result.pages} page" + ("" if result.pages == 1 else "s")
        rows = f"{result.rows} row" + ("" if result.rows == 1 else "s")
        lines = [f"{pages} · {rows}", *result.warnings]
        if image.isNull():
            lines.append("The sheet was saved, but the preview couldn't be displayed.")
        self.sheet.set_image(image)
        self.summary.setText("\n".join(lines))
        self.stack.setCurrentWidget(self.results)
        self.status.setText("Sheet saved.")
        self.pdf.setFocus()

    def _open(self, path: Path) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._message(f"Couldn't open {path}.")

    def _back(self) -> None:
        self.stack.setCurrentWidget(self.editor)
        self.progress.setValue(0)
        self.status.clear()
        self._refresh()

    def _begin(self, message: str, job: Job, success: Callable[..., None]) -> None:
        self._seek.stop()
        self._worker = worker = Worker(job, self)
        worker.progress.connect(self._progress)
        worker.finished.connect(success)
        worker.finished.connect(lambda: self._idle(True))
        worker.failed.connect(self._failed)
        worker.cancelled.connect(self._cancelled)
        self.progress.setRange(0, 0)
        self.status.setText(message)
        self._refresh()
        worker.start()

    @Slot(float, str)
    def _progress(self, fraction: float, message: str) -> None:
        if self.cancel.isEnabled():
            self.progress.setRange(0, 100)
            self.progress.setValue(round(fraction * 100))
            self.status.setText(message)

    def _cancel(self) -> None:
        if self._worker:
            self._worker.cancel()
            self.cancel.setEnabled(False)
            self.status.setText("Cancelling…")

    def _cancelled(self) -> None:
        self.status.setText("Cancelled.")
        self._idle(False)

    def _failed(self, message: str) -> None:
        details = self._worker.details if self._worker else ""
        self.status.setText("Operation failed.")
        self._idle(False)
        if not self._closing:
            self._message(message, details)

    def _message(self, message: str, details: str = "") -> None:
        box = QMessageBox(self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setWindowTitle("TabStitch")
        box.setIcon(QMessageBox.Icon.Critical)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(message)
        if details:
            box.setDetailedText(details)
        box.open()

    def _idle(self, success: bool) -> None:
        self._worker = None
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if success and not self._scrubbing else 0)
        self._scrubbing = False
        self._refresh()
        if self._closing:
            self.close()
        elif not success:
            self.slider.setValue(self._preview_ms)
        elif self.slider.value() != self._preview_ms:
            self._seek.start(0)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker:
            self._closing = True
            self._cancel()
            event.ignore()
            return
        self._seek.stop()
        self._save()
        super().closeEvent(event)


def main() -> int:
    """Launch TabStitch."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()

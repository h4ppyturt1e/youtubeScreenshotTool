"""Run a cancellable core operation away from the GUI thread."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from threading import Event

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..errors import Cancelled, TabStitchError
from ..pipeline import CancelFn, ProgressFn

Job = Callable[[ProgressFn, CancelFn], object]


class Worker(QObject):
    """Deliver the outcome on the caller's thread after the job stops."""

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, job: Job, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._stop = Event()
        self._task = _Task(job, self._stop, self.progress.emit)
        self._task.finished.connect(self._complete)

    def start(self) -> None:
        self._task.start()

    def cancel(self) -> None:
        self._stop.set()

    @property
    def details(self) -> str:
        return self._task.details

    @Slot()
    def _complete(self) -> None:
        if self._stop.is_set():
            self.cancelled.emit()
        elif self._task.error is not None:
            self.failed.emit(self._task.error)
        else:
            self.finished.emit(self._task.result)
        self.deleteLater()


class _Task(QThread):
    """Execute one job in its own thread."""

    def __init__(self, job: Job, stop: Event, progress: ProgressFn) -> None:
        super().__init__()
        self.job = job
        self.stop = stop
        self.progress = progress
        self.result: object = None
        self.error: str | None = None
        self.details = ""

    def run(self) -> None:
        try:
            self.result = self.job(self.progress, self.stop.is_set)
        except Cancelled:
            self.stop.set()
        except TabStitchError as exc:
            self.error = str(exc)
        except Exception:
            self.error = "An unexpected error occurred."
            self.details = traceback.format_exc()

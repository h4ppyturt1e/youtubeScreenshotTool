"""Video preview with a pixel-aligned, editable selection."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ..analysis import Rect

_CURSORS = {
    "move": Qt.CursorShape.SizeAllCursor,
    "draw": Qt.CursorShape.CrossCursor,
    "l": Qt.CursorShape.SizeHorCursor,
    "r": Qt.CursorShape.SizeHorCursor,
    "t": Qt.CursorShape.SizeVerCursor,
    "b": Qt.CursorShape.SizeVerCursor,
    "lt": Qt.CursorShape.SizeFDiagCursor,
    "rb": Qt.CursorShape.SizeFDiagCursor,
    "rt": Qt.CursorShape.SizeBDiagCursor,
    "lb": Qt.CursorShape.SizeBDiagCursor,
}


class CropView(QWidget):
    """Keep the region in source pixels, independent of display scale."""

    regionChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = QImage()
        self._region: Rect | None = None
        self._drag: str | None = None
        self._original: Rect | None = None
        self._anchor = (0, 0)
        self.setMinimumSize(240, 150)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Tab area")
        self.setToolTip(
            "Drag outside the box to draw, inside to move or on an edge to resize. "
            "Arrow keys move the box. Shift + arrows resize it."
        )

    @property
    def region(self) -> Rect | None:
        return self._region

    def set_frame(self, frame: np.ndarray) -> None:
        """Copy a BGR frame and preserve the current selection while scrubbing."""
        data = np.ascontiguousarray(frame)
        h, w = data.shape[:2]
        self._image = QImage(data.data, w, h, data.strides[0], QImage.Format.Format_BGR888).copy()
        self._drag = None
        self.set_region(self._region)
        self.update()

    def set_region(self, region: Rect | None) -> None:
        if region is not None and not self._image.isNull():
            region = region.clamped(self._image.width(), self._image.height())
        if region != self._region:
            self._region = region
            self.regionChanged.emit(region)
            self.update()

    def _bounds(self) -> QRectF:
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        w, h = self._image.width() * scale, self._image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _box(self, region: Rect) -> QRectF:
        bounds = self._bounds()
        scale = bounds.width() / self._image.width()
        return QRectF(
            bounds.x() + region.x * scale, bounds.y() + region.y * scale,
            region.w * scale, region.h * scale,
        )

    def _pixel(self, pos: QPointF) -> tuple[int, int]:
        bounds = self._bounds()
        scale = self._image.width() / bounds.width()
        offset = pos - bounds.topLeft()
        return round(offset.x() * scale), round(offset.y() * scale)

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            if self._image.isNull():
                painter.fillRect(self.rect(), self.palette().alternateBase())
                painter.drawText(
                    self.rect(), Qt.AlignmentFlag.AlignCenter, "Load a video to select the tab area"
                )
                return
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            bounds = self._bounds()
            painter.drawImage(bounds, self._image)
            if self._region is None:
                return
            box = self._box(self._region)
            # The default odd-even fill rule leaves the selection undimmed.
            mask = QPainterPath()
            mask.addRect(bounds)
            mask.addRect(box)
            painter.fillPath(mask, QColor(0, 0, 0, 145))
            painter.setPen(QPen(Qt.GlobalColor.black, 4))
            painter.drawRect(box)
            color = self.palette().highlight().color() if self.hasFocus() else Qt.GlobalColor.white
            painter.setPen(QPen(color, 2))
            painter.drawRect(box)
            painter.setPen(Qt.GlobalColor.black)
            painter.setBrush(Qt.GlobalColor.white)
            for corner in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                painter.drawRect(QRectF(corner.x() - 4, corner.y() - 4, 8, 8))

    def _hit(self, pos: QPointF) -> str | None:
        if self._image.isNull():
            return None
        if self._region:
            box = self._box(self._region)
            if box.adjusted(-6, -6, 6, 6).contains(pos):
                left, right = abs(pos.x() - box.left()), abs(pos.x() - box.right())
                top, bottom = abs(pos.y() - box.top()), abs(pos.y() - box.bottom())
                edges = ""
                if min(left, right) <= 6:
                    edges += "l" if left < right else "r"
                if min(top, bottom) <= 6:
                    edges += "t" if top < bottom else "b"
                return edges or "move"
        return "draw" if self._bounds().contains(pos) else None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = self._hit(event.position())
            if self._drag:
                self._anchor = self._pixel(event.position())
                self._original = self._region
                self.setCursor(_CURSORS[self._drag])

    def _hover(self, pos: QPointF) -> None:
        hit = self._hit(pos)
        self.setCursor(_CURSORS[hit] if hit else Qt.CursorShape.ArrowCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag:
            self._adjust(event.position())
        else:
            self._hover(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag and event.button() == Qt.MouseButton.LeftButton:
            self._adjust(event.position())
            self._drag = None
            self._hover(event.position())

    def _move(self, region: Rect, dx: int, dy: int) -> None:
        x = min(max(0, region.x + dx), self._image.width() - region.w)
        y = min(max(0, region.y + dy), self._image.height() - region.h)
        self.set_region(Rect(x, y, region.w, region.h))

    def _adjust(self, pos: QPointF) -> None:
        x, y = self._pixel(pos)
        ax, ay = self._anchor
        dx, dy = x - ax, y - ay
        mode, region = self._drag, self._original
        if mode == "draw":
            x = min(max(0, x), self._image.width())
            y = min(max(0, y), self._image.height())
            if x != ax and y != ay:
                self.set_region(Rect(min(ax, x), min(ay, y), abs(x - ax), abs(y - ay)))
        elif region and mode == "move":
            self._move(region, dx, dy)
        elif region and mode:
            left, top = region.x, region.y
            right, bottom = left + region.w, top + region.h
            if "l" in mode:
                left = min(max(0, left + dx), right - 1)
            if "r" in mode:
                right = max(left + 1, right + dx)
            if "t" in mode:
                top = min(max(0, top + dy), bottom - 1)
            if "b" in mode:
                bottom = max(top + 1, bottom + dy)
            self.set_region(Rect(left, top, right - left, bottom - top))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        delta = {
            Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1),
        }.get(event.key())
        region = self._region
        if not delta or not region or self._image.isNull():
            super().keyPressEvent(event)
            return
        dx, dy = delta
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.set_region(Rect(region.x, region.y, region.w + dx, region.h + dy))
        else:
            self._move(region, dx, dy)

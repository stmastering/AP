from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel


class ZoomableImageLabel(QLabel):
    """Photo viewport with smooth zoom and drag-to-pan navigation."""

    def __init__(self) -> None:
        super().__init__("")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 180)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setScaledContents(False)
        self.setStyleSheet("QLabel { background: #171717; color: #eeeeee; border: 1px solid #414141; font-size: 25px; font-weight: 600; }")
        self.source_pixmap: QPixmap | None = None
        self.zoom = 1.0
        self.offset = QPointF(0.0, 0.0)
        self.dragging = False
        self.last_mouse = QPointF()
        self.scaled_pixmap: QPixmap | None = None
        self.processed_border = False
        self._smooth_timer = QTimer(self)
        self._smooth_timer.setSingleShot(True)
        self._smooth_timer.timeout.connect(self._refresh_scaled_pixmap)

    def set_image(self, pixmap: QPixmap) -> None:
        if pixmap.isNull():
            self.source_pixmap = None
            self.scaled_pixmap = None
            self.update()
            return
        self.source_pixmap = pixmap
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._refresh_scaled_pixmap()
        QTimer.singleShot(0, self._refresh_scaled_pixmap)

    def _image_rect(self) -> QRectF | None:
        pixmap = self.scaled_pixmap
        if pixmap is None or pixmap.isNull():
            return None
        left = (self.width() - pixmap.width()) / 2.0 + self.offset.x()
        top = (self.height() - pixmap.height()) / 2.0 + self.offset.y()
        return QRectF(left, top, pixmap.width(), pixmap.height())

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()

    def _refresh_scaled_pixmap(self, smooth: bool = True) -> None:
        source = self.source_pixmap
        if source is None or source.isNull() or self.width() <= 0 or self.height() <= 0:
            self.scaled_pixmap = None
            self.update()
            return
        fit = min(self.width() / source.width(), self.height() / source.height())
        scale = max(0.01, fit * self.zoom)
        target = source.size()
        target.setWidth(max(1, round(source.width() * scale)))
        target.setHeight(max(1, round(source.height() * scale)))
        transformation = (
            Qt.TransformationMode.SmoothTransformation
            if smooth else Qt.TransformationMode.FastTransformation
        )
        self.scaled_pixmap = source.scaled(
            target, Qt.AspectRatioMode.KeepAspectRatio, transformation,
        )
        self.update()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        image_rect = self._image_rect()
        if image_rect is None:
            super().paintEvent(event)
            return
        painter.drawPixmap(image_rect.topLeft(), self.scaled_pixmap)
        if self.processed_border:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#39c96b"), 3))
            painter.drawRoundedRect(image_rect.adjusted(1.5, 1.5, -1.5, -1.5), 3, 3)

    def set_zoom(
        self, zoom: float, anchor: QPointF | None = None, *, smooth: bool = True
    ) -> None:
        """Set zoom while keeping the image point under *anchor* stationary."""
        if self.source_pixmap is None or self.width() <= 0 or self.height() <= 0:
            self.zoom = min(8.0, max(0.1, float(zoom)))
            return
        new_zoom = min(8.0, max(0.1, float(zoom)))
        if new_zoom == self.zoom:
            return

        fit = min(
            self.width() / self.source_pixmap.width(),
            self.height() / self.source_pixmap.height(),
        )
        old_scale, new_scale = fit * self.zoom, fit * new_zoom
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        anchor = anchor if anchor is not None else center
        image_point = (anchor - center - self.offset) / old_scale
        self.offset = anchor - center - image_point * new_scale
        self.zoom = new_zoom
        self._refresh_scaled_pixmap(smooth=smooth)

    def zoom_to_fit(self) -> None:
        """Fit the complete image into the viewport."""
        self.zoom = 1.0
        self.offset = QPointF(0.0, 0.0)
        self._refresh_scaled_pixmap()

    def wheelEvent(self, event: object) -> None:
        if self.source_pixmap is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.set_zoom(
            self.zoom * factor,
            QPointF(event.position()),
            smooth=False,
        )
        self._smooth_timer.start(140)
        event.accept()

    def mousePressEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.source_pixmap is not None:
            self.dragging = True
            self.last_mouse = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: object) -> None:
        if self.dragging:
            current = QPointF(event.position())
            self.offset += current - self.last_mouse
            self.last_mouse = current
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.dragging:
            self.dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: object) -> None:
        if not self.dragging:
            self.unsetCursor()
        super().leaveEvent(event)

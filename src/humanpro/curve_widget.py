from __future__ import annotations

from itertools import pairwise

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from humanpro.tone_engine import DEFAULT_POINTS

CHANNELS = (
    ("master", "RGB / Мастер", "#F28A35"),
    ("red", "Красный", "#FF6B6B"),
    ("green", "Зелёный", "#6BCB77"),
    ("blue", "Синий", "#4D96FF"),
)


def _smooth_path(points: list[tuple[float, float]], rect) -> QPainterPath:
    def pos(point):
        return QPointF(rect.left() + point[0] * rect.width(), rect.bottom() - point[1] * rect.height())

    path = QPainterPath(pos(points[0]))
    if len(points) == 2:
        path.lineTo(pos(points[1]))
        return path
    slopes = []
    deltas = []
    for left, right in pairwise(points):
        dx = max(1e-6, right[0] - left[0])
        deltas.append((right[1] - left[1]) / dx)
    slopes.append(deltas[0])
    for i in range(1, len(points) - 1):
        a, b = deltas[i - 1], deltas[i]
        slopes.append(0.0 if a * b <= 0 else (a + b) / 2)
    slopes.append(deltas[-1])
    for i, (p0, p1) in enumerate(zip(points, points[1:])):
        dx = p1[0] - p0[0]
        c1 = (p0[0] + dx / 3, p0[1] + slopes[i] * dx / 3)
        c2 = (p1[0] - dx / 3, p1[1] - slopes[i + 1] * dx / 3)
        path.cubicTo(pos(c1), pos(c2), pos(p1))
    return path


class CurveCanvas(QWidget):
    changed = Signal(object)
    editingFinished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.setMinimumWidth(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.points = [tuple(p) for p in DEFAULT_POINTS]
        self.drag_index = -1
        self.curve_color = QColor("#F28A35")
        self.setMouseTracking(True)

    def set_points(self, points):
        self.points = [tuple(map(float, p)) for p in points]
        self.update()

    def _plot(self):
        return self.rect().adjusted(13, 10, -13, -13)

    def _point_pos(self, point):
        r = self._plot()
        return QPointF(r.left() + point[0] * r.width(), r.bottom() - point[1] * r.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot()
        painter.fillRect(r, QColor("#1b2026"))
        painter.setPen(QPen(QColor("#343c46"), 1, Qt.PenStyle.DotLine))
        for i in range(1, 4):
            x = r.left() + r.width() * i / 4
            y = r.top() + r.height() * i / 4
            painter.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            painter.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        painter.setPen(QPen(QColor("#59616c"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(r.bottomLeft(), r.topRight())
        painter.setPen(QPen(self.curve_color, 2.4))
        painter.drawPath(_smooth_path(self.points, r))
        for point in self.points:
            pos = self._point_pos(point)
            painter.setPen(QPen(QColor("#17191d"), 1))
            painter.setBrush(self.curve_color.lighter(115))
            painter.drawEllipse(pos, 4.5, 4.5)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        distances = [(self._point_pos(point) - pos).manhattanLength() for point in self.points]
        nearest = min(range(len(distances)), key=distances.__getitem__)
        if distances[nearest] <= 18:
            if nearest not in (0, len(self.points) - 1):
                self.drag_index = nearest
        else:
            r = self._plot()
            x = min(.99, max(.01, (pos.x() - r.left()) / max(1, r.width())))
            y = min(1.0, max(0.0, 1 - (pos.y() - r.top()) / max(1, r.height())))
            if len(self.points) < 32 and all(abs(point[0] - x) >= .01 for point in self.points):
                self.points.append((x, y))
                self.points.sort()
                self.drag_index = next(i for i, point in enumerate(self.points) if point == (x, y))
                self.changed.emit(self.get_points())
                self.update()
        if self.drag_index >= 0:
            self._move_point(pos)

    def mouseMoveEvent(self, event):
        if self.drag_index >= 0 and event.buttons() & Qt.MouseButton.LeftButton:
            self._move_point(event.position())

    def mouseReleaseEvent(self, event):
        was_dragging = self.drag_index >= 0
        self.drag_index = -1
        if was_dragging:
            self.editingFinished.emit()

    def mouseDoubleClickEvent(self, event):
        pos = event.position()
        if len(self.points) <= 2:
            return
        distances = [(self._point_pos(point) - pos).manhattanLength() for point in self.points]
        index = min(range(len(distances)), key=distances.__getitem__)
        if distances[index] <= 18 and index not in (0, len(self.points) - 1):
            self.points.pop(index)
            self.changed.emit(self.get_points())
            self.editingFinished.emit()
            self.update()

    def _move_point(self, pos):
        r = self._plot()
        x = min(.99, max(.01, (pos.x() - r.left()) / max(1, r.width())))
        y = min(1.0, max(0.0, 1 - (pos.y() - r.top()) / max(1, r.height())))
        left = self.points[self.drag_index - 1][0] + .01
        right = self.points[self.drag_index + 1][0] - .01
        self.points[self.drag_index] = (min(right, max(left, x)), y)
        self.points.sort()
        self.drag_index = min(range(1, len(self.points) - 1), key=lambda i: abs(self.points[i][0] - x))
        self.changed.emit(self.get_points())
        self.update()

    def get_points(self):
        return [list(point) for point in self.points]


class ToneCurveWidget(QWidget):
    """Four-channel, non-destructive point-curve editor inspired by RapidRAW."""

    changed = Signal(object)
    editingFinished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves = {name: [tuple(p) for p in DEFAULT_POINTS] for name, _label, _color in CHANNELS}
        self.channel = QComboBox()
        for key, label, _color in CHANNELS:
            self.channel.addItem(label, key)
        self.canvas = CurveCanvas()
        self.canvas.changed.connect(self._curve_changed)
        self.canvas.editingFinished.connect(self.editingFinished.emit)
        self.channel.currentIndexChanged.connect(self._channel_changed)
        self.reset_button = QPushButton("Сбросить канал")
        self.reset_button.clicked.connect(self.reset_channel)
        row = QHBoxLayout()
        row.addWidget(self.channel, 1)
        row.addWidget(self.reset_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 3, 0, 3)
        layout.addLayout(row)
        layout.addWidget(self.canvas, 1)
        self._channel_changed()

    def _channel_changed(self):
        key = self.channel.currentData()
        self.canvas.curve_color = QColor(next(color for name, _label, color in CHANNELS if name == key))
        self.canvas.set_points(self.curves[key])

    def _curve_changed(self, points):
        self.curves[self.channel.currentData()] = [tuple(p) for p in points]
        self.changed.emit(self.get_curves())

    def reset_channel(self):
        self.curves[self.channel.currentData()] = [tuple(p) for p in DEFAULT_POINTS]
        self._channel_changed()
        self.changed.emit(self.get_curves())
        self.editingFinished.emit()

    def reset_all(self):
        for key, _label, _color in CHANNELS:
            self.curves[key] = [tuple(p) for p in DEFAULT_POINTS]
        self._channel_changed()
        self.changed.emit(self.get_curves())
        self.editingFinished.emit()

    def set_curves(self, curves):
        for key, _label, _color in CHANNELS:
            points = curves.get(key, DEFAULT_POINTS) if isinstance(curves, dict) else DEFAULT_POINTS
            self.curves[key] = [tuple(map(float, p)) for p in points]
        self._channel_changed()

    def get_curves(self):
        return {key: [list(point) for point in value] for key, value in self.curves.items()}

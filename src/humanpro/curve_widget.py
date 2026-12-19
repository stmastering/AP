from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from humanpro.tone_engine import DEFAULT_POINTS


class CurveCanvas(QWidget):
    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setMinimumWidth(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.points = [tuple(p) for p in DEFAULT_POINTS]
        self.drag_index = -1
        self.setMouseTracking(True)

    def set_points(self, points):
        self.points = [tuple(map(float, p)) for p in points]
        self.update()

    def _plot(self):
        return self.rect().adjusted(12, 10, -12, -12)

    def _point_pos(self, point):
        r = self._plot()
        return QPointF(r.left() + point[0] * r.width(), r.bottom() - point[1] * r.height())

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot()
        p.fillRect(r, QColor("#1b2026"))
        p.setPen(QPen(QColor("#343c46"), 1, Qt.PenStyle.DotLine))
        for i in range(1, 4):
            x = r.left() + r.width() * i / 4
            y = r.top() + r.height() * i / 4
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QPen(QColor("#737e8b"), 1))
        p.drawLine(r.bottomLeft(), r.topRight())
        path = QPainterPath(self._point_pos(self.points[0]))
        for point in self.points[1:]:
            path.lineTo(self._point_pos(point))
        p.setPen(QPen(QColor("#f28a35"), 2.2))
        p.drawPath(path)
        p.setPen(QPen(QColor("#17191d"), 1))
        for point in self.points:
            pos = self._point_pos(point)
            p.setBrush(QColor("#f5a15e"))
            p.drawEllipse(pos, 4.5, 4.5)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        distances = [(self._point_pos(point) - pos).manhattanLength() for point in self.points]
        nearest = min(range(len(distances)), key=distances.__getitem__)
        if distances[nearest] <= 16 and nearest not in (0, len(self.points)-1):
            self.drag_index = nearest
        else:
            r = self._plot()
            x = min(0.99, max(0.01, (pos.x() - r.left()) / max(1, r.width())))
            y = min(1.0, max(0.0, 1 - (pos.y() - r.top()) / max(1, r.height())))
            nearest_x = min(range(len(self.points)), key=lambda i: abs(self.points[i][0] - x))
            if abs(self.points[nearest_x][0] - x) < .025:
                self.drag_index = nearest_x if nearest_x not in (0, len(self.points)-1) else -1
            else:
                self.points.append((x, y))
                self.points.sort()
                self.drag_index = next(i for i, point in enumerate(self.points) if point == (x, y))
                self.changed.emit(self.points)
                self.update()
        if self.drag_index >= 0:
            self._move_point(pos)

    def mouseMoveEvent(self, event):
        if self.drag_index >= 0 and event.buttons() & Qt.MouseButton.LeftButton:
            self._move_point(event.position())

    def mouseReleaseEvent(self, event):
        self.drag_index = -1

    def mouseDoubleClickEvent(self, event):
        pos = event.position()
        if len(self.points) <= 2:
            return
        distances = [(self._point_pos(point) - pos).manhattanLength() for point in self.points]
        index = min(range(len(distances)), key=distances.__getitem__)
        if distances[index] <= 16 and index not in (0, len(self.points)-1):
            self.points.pop(index)
            self.changed.emit(self.points)
            self.update()

    def _move_point(self, pos):
        r = self._plot()
        x = min(0.99, max(.01, (pos.x() - r.left()) / max(1, r.width())))
        y = min(1.0, max(0.0, 1 - (pos.y() - r.top()) / max(1, r.height())))
        left = self.points[self.drag_index - 1][0] + .01
        right = self.points[self.drag_index + 1][0] - .01
        y = min(self.points[self.drag_index + 1][1], max(self.points[self.drag_index - 1][1], y))
        self.points[self.drag_index] = (min(right, max(left, x)), y)
        self.points.sort()
        self.drag_index = min(range(1, len(self.points)-1), key=lambda i: abs(self.points[i][0]-x))
        self.changed.emit(self.points)
        self.update()


class ToneCurveWidget(QWidget):
    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves = {name: [tuple(p) for p in DEFAULT_POINTS] for name in ("master", "red", "green", "blue")}
        self.channel = QComboBox()
        for key, label in (("master", "RGB / Master"), ("red", "Red"), ("green", "Green"), ("blue", "Blue")):
            self.channel.addItem(label, key)
        self.canvas = CurveCanvas()
        self.canvas.changed.connect(self._curve_changed)
        self.channel.currentIndexChanged.connect(self._channel_changed)
        self.reset_button = QPushButton("Сбросить канал")
        self.reset_button.clicked.connect(self.reset_channel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        row = QHBoxLayout()
        row.addWidget(self.channel, 1)
        row.addWidget(self.reset_button)
        layout.addLayout(row)
        layout.addWidget(self.canvas, 1)

    def _channel_changed(self):
        self.canvas.set_points(self.curves[self.channel.currentData()])

    def _curve_changed(self, points):
        self.curves[self.channel.currentData()] = [tuple(p) for p in points]
        self.changed.emit(self.get_curves())

    def reset_channel(self):
        self.curves[self.channel.currentData()] = [tuple(p) for p in DEFAULT_POINTS]
        self._channel_changed()
        self.changed.emit(self.get_curves())

    def set_curves(self, curves):
        for key in self.curves:
            if key in curves:
                self.curves[key] = [tuple(map(float, p)) for p in curves[key]]
        self._channel_changed()

    def get_curves(self):
        return {key: [list(p) for p in value] for key, value in self.curves.items()}

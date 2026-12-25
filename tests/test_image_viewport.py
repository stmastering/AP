from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from humanpro.widgets.image_viewport import ZoomableImageLabel


def test_viewport_zoom_is_clamped_and_fit_resets_navigation() -> None:
    app = QApplication.instance() or QApplication([])
    viewport = ZoomableImageLabel()
    viewport.resize(640, 480)
    viewport.set_image(QPixmap(1600, 1200))

    viewport.set_zoom(99)
    assert viewport.zoom == 8.0

    viewport.set_zoom(0.001)
    assert viewport.zoom == 0.1

    viewport.offset = QPointF(42.0, -18.0)
    viewport.zoom_to_fit()
    assert viewport.zoom == 1.0
    assert viewport.offset == QPointF(0.0, 0.0)
    assert viewport.scaled_pixmap is not None
    assert not viewport.scaled_pixmap.isNull()

    # Keep a reference alive for the lifetime of the QWidget.
    assert app is not None


def test_viewport_zoom_can_be_anchored_to_a_cursor_position() -> None:
    app = QApplication.instance() or QApplication([])
    viewport = ZoomableImageLabel()
    viewport.resize(800, 600)
    viewport.set_image(QPixmap(1600, 1200))
    anchor = QPointF(230.0, 180.0)

    viewport.set_zoom(2.0, anchor)

    assert viewport.zoom == 2.0
    # The image coordinate beneath the cursor remains invariant while zooming.
    fit = min(800 / 1600, 600 / 1200)
    center = QPointF(400.0, 300.0)
    image_point = (anchor - center - viewport.offset) / (fit * viewport.zoom)
    assert image_point.x() == -340.0
    assert image_point.y() == -240.0
    assert app is not None

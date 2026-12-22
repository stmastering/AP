import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from humanpro.app import ResettableSlider


def test_retouch_intensity_double_click_resets_to_50_percent():
    app = QApplication.instance() or QApplication([])
    slider = ResettableSlider(Qt.Orientation.Horizontal, reset_value=50)
    slider.setRange(0, 100)
    slider.setValue(83)
    slider.resize(240, 32)
    slider.show()
    app.processEvents()

    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton)

    assert slider.value() == 50
    slider.close()

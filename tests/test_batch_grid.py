import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QListView, QListWidgetItem

from humanpro.batch_grid import (
    CELL_SIZE,
    THUMBNAIL_ROLE,
    BatchGrid,
    collect_image_paths,
    thumbnail_tile_size,
)


@pytest.fixture
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def test_portrait_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1800) == QSize(124, 88)


def test_landscape_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1800, 1200) == QSize(124, 88)


def test_square_photo_uses_fixed_filmstrip_tile():
    assert thumbnail_tile_size(1200, 1200) == QSize(124, 88)


def test_filmstrip_cells_are_compact():
    assert CELL_SIZE == QSize(136, 100)


def test_collect_image_paths_expands_nested_folders_and_filters_files(tmp_path):
    root = tmp_path / "photos"
    nested = root / "nested"
    nested.mkdir(parents=True)
    first = root / "01.jpg"
    second = nested / "02.NEF"
    ignored = nested / "notes.txt"
    unsupported = nested / "preview.png"
    first.write_bytes(b"photo")
    second.write_bytes(b"photo")
    ignored.write_text("not an image", encoding="utf-8")
    unsupported.write_bytes(b"not included")

    assert collect_image_paths([root]) == [first, second]


def test_collect_image_paths_deduplicates_files_and_folder_contents(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    photo = folder / "one.tiff"
    photo.write_bytes(b"photo")

    assert collect_image_paths([photo, folder, photo]) == [photo]


def test_filmstrip_paints_thumbnail_from_item_data(qt_app):
    queue = BatchGrid()
    queue.resize(760, 190)
    item = QListWidgetItem()
    item.setSizeHint(CELL_SIZE)
    queue.addItem(item)
    pixmap = QPixmap(80, 60)
    pixmap.fill(Qt.GlobalColor.red)
    item.setData(THUMBNAIL_ROLE, pixmap)
    queue.show()
    qt_app.processEvents()

    assert queue.viewMode() == QListView.ViewMode.IconMode
    assert queue.flow() == QListView.Flow.LeftToRight
    assert queue.isWrapping() is False
    item_rect = queue.visualRect(queue.indexFromItem(item))
    assert queue.viewport().rect().intersects(item_rect)

    rendered = QImage(queue.viewport().size(), QImage.Format.Format_ARGB32)
    rendered.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rendered)
    queue.viewport().render(painter, QPoint())
    painter.end()
    assert any(
        rendered.pixelColor(x, y).red() > 180
        and rendered.pixelColor(x, y).green() < 80
        for y in range(rendered.height())
        for x in range(rendered.width())
    )
    queue.close()


def test_photo_selection_uses_red_circle_without_card_frame(qt_app):
    queue = BatchGrid()
    queue.resize(240, 140)
    item = QListWidgetItem()
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Unchecked)
    item.setSizeHint(CELL_SIZE)
    queue.addItem(item)
    queue.show()
    qt_app.processEvents()

    def render():
        image = QImage(queue.viewport().size(), QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        queue.viewport().render(painter, QPoint())
        painter.end()
        return image

    unchecked = render()
    item.setSelected(True)
    qt_app.processEvents()
    selected_without_check = render()
    assert all(
        selected_without_check.pixelColor(x, y) == unchecked.pixelColor(x, y)
        for y in range(unchecked.height())
        for x in range(unchecked.width())
    )

    item.setCheckState(Qt.CheckState.Checked)
    qt_app.processEvents()
    checked = render()

    red_pixels = 0
    for y in range(checked.height()):
        for x in range(checked.width()):
            color = checked.pixelColor(x, y)
            if color.red() > 180 and color.green() < 90 and color.blue() < 90:
                red_pixels += 1
    assert red_pixels >= 20

    # Changing the checked state changes only the circular marker.
    changed_pixels = 0
    for y in range(checked.height()):
        for x in range(checked.width()):
            if checked.pixelColor(x, y) != unchecked.pixelColor(x, y):
                changed_pixels += 1
    assert 20 <= changed_pixels <= 250
    queue.close()


def test_thumbnail_worker_reads_and_emits_real_image(qt_app, tmp_path):
    from humanpro.batch_grid import ThumbnailWorker

    image_path = tmp_path / "миниатюра.jpg"
    image = QImage(320, 240, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    assert image.save(str(image_path), "JPEG")

    worker = ThumbnailWorker([image_path])
    received = []
    worker.thumbnail_ready.connect(
        lambda path, thumbnail, width, height: received.append(
            (path, thumbnail, width, height)
        )
    )
    worker.start()
    assert worker.wait(5000)
    qt_app.processEvents()

    assert len(received) == 1
    path, thumbnail, width, height = received[0]
    assert path == str(image_path)
    assert isinstance(thumbnail, QImage)
    assert not thumbnail.isNull()
    assert (width, height) == (320, 240)
    assert not QPixmap.fromImage(thumbnail).isNull()


def test_single_selection_and_independent_checkbox_click(qt_app, tmp_path):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QListWidgetItem

    queue = BatchGrid()
    queue.resize(420, 140)
    items = []
    for index in range(2):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, str(tmp_path / f"photo-{index}.jpg"))
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
        item.setSizeHint(CELL_SIZE)
        queue.addItem(item)
        items.append(item)
    queue.show()
    qt_app.processEvents()

    assert queue.selectionMode() == queue.SelectionMode.SingleSelection
    first_rect = queue.visualItemRect(items[0])
    second_rect = queue.visualItemRect(items[1])
    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, first_rect.center())
    assert queue.currentItem() is items[0]
    assert items[0].isSelected() and not items[1].isSelected()

    check_point = second_rect.topLeft() + QPoint(15, 15)
    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, check_point)
    assert items[1].checkState() == Qt.CheckState.Checked
    assert items[0].checkState() == Qt.CheckState.Unchecked
    assert queue.currentItem() is items[0]
    assert items[0].isSelected() and not items[1].isSelected()

    QTest.mouseClick(queue.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, check_point)
    assert items[1].checkState() == Qt.CheckState.Unchecked
    queue.close()

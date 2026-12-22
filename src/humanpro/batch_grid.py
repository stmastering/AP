from __future__ import annotations

# ruff: noqa: I001

from pathlib import Path
from threading import Lock

from PySide6.QtCore import QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPainterPath, QPen, QPixmap

from humanpro.image_io import RAW_SUFFIXES, decode_image
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QListWidget,
    QStyledItemDelegate,
    QStyle,
    QStyleOptionViewItem,
)

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff", *RAW_SUFFIXES}
THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 1
PROGRESS_ROLE = int(Qt.ItemDataRole.UserRole) + 2
PROGRESS_STATUS_ROLE = int(Qt.ItemDataRole.UserRole) + 3
ACTIVE_PHOTO_ROLE = int(Qt.ItemDataRole.UserRole) + 4
TILE_SIZE = QSize(124, 88)
CELL_SIZE = QSize(136, 100)


def collect_image_paths(paths: list[Path]) -> list[Path]:
    """Expand dropped files/folders into a stable, de-duplicated image list."""
    collected: list[Path] = []
    seen: set[Path] = set()
    for entry in paths:
        entry = Path(entry)
        if entry.is_dir():
            candidates = sorted(
                (p for p in entry.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES),
                key=lambda p: str(p).casefold(),
            )
        else:
            candidates = [entry] if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES else []
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved not in seen:
                seen.add(resolved)
                collected.append(candidate)
    return collected


def thumbnail_tile_size(width: int, height: int) -> QSize:
    """Return a consistent filmstrip tile; the delegate preserves image aspect ratio."""
    return TILE_SIZE


class ThumbnailWorker(QThread):
    thumbnail_ready = Signal(str, object, int, int)

    def __init__(
        self, paths: list[Path], priority_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.paths = list(paths)
        self._paths_lock = Lock()
        if priority_path is not None:
            self.prioritize(priority_path)

    def prioritize(self, path: Path) -> None:
        """Move a not-yet-started thumbnail to the front of the worker queue."""
        target = Path(path)
        with self._paths_lock:
            try:
                index = self.paths.index(target)
            except ValueError:
                return
            if index:
                self.paths.insert(0, self.paths.pop(index))

    def run(self) -> None:
        while True:
            with self._paths_lock:
                if not self.paths:
                    break
                path = self.paths.pop(0)
            try:
                if path.suffix.lower() in RAW_SUFFIXES:
                    bgr = decode_image(path)
                    rgb = bgr[..., ::-1].copy()
                    height, width = rgb.shape[:2]
                    source = QImage(
                        rgb.data, width, height, int(rgb.strides[0]),
                        QImage.Format.Format_RGB888,
                    ).copy()
                else:
                    reader = QImageReader(str(path))
                    reader.setAutoTransform(True)
                    source = reader.read()
                if source.isNull():
                    continue
                width, height = source.width(), source.height()
                thumbnail = source.scaled(
                    360, 360,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.thumbnail_ready.emit(str(path), thumbnail, width, height)
            except (OSError, RuntimeError, ValueError):
                continue


class BatchGrid(QListWidget):
    """Horizontal filmstrip: thumbnails are painted from item data, not child widgets."""
    files_dropped = Signal(list)
    remove_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setResizeMode(QListView.ResizeMode.Fixed)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(False)
        self.setIconSize(QSize(1, 1))
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSpacing(6)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrap(False)
        self.setItemDelegate(_FilmstripDelegate(self))
        self.setStyleSheet(
            "QListWidget{background:#17191d;border:0;padding:2px 6px 1px;}"
            "QListWidget::item{background:transparent;border:0;padding:0;}"
            "QListWidget::item:hover{background:transparent;}"
        )

    def set_photo_progress(self, filename: str, value: int, status: str = "") -> None:
        """Update one photo's progress indicator by its full path."""
        target = str(Path(filename).resolve())
        for row in range(self.count()):
            item = self.item(row)
            item_path = str(Path(str(item.data(Qt.ItemDataRole.UserRole))).resolve())
            if item_path == target:
                item.setData(PROGRESS_ROLE, max(-1, min(100, int(value))))
                item.setData(PROGRESS_STATUS_ROLE, status)
                self.viewport().update(self.visualItemRect(item))
                return

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self.visualItemRect(item)
            card = rect.adjusted(4, 3, -4, -3)
            check_rect = QRect(card.left() + 6, card.top() + 6, 24, 24)
            if check_rect.adjusted(-3, -3, 3, 3).contains(event.position().toPoint()):
                state = (
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
                # Quick marking always affects only the clicked photo.
                # Ctrl-selected groups are for navigation/other actions, not
                # implicit checkbox propagation.
                item.setCheckState(state)
                # Checking a photo must not activate or open it.
                event.accept()
                return
            close_rect = QRect(card.right() - 22, card.top() + 4, 17, 17)
            if close_rect.adjusted(-3, -3, 3, 3).contains(event.position().toPoint()):
                self.remove_requested.emit(str(item.data(Qt.ItemDataRole.UserRole)))
                event.accept()
                return
        super().mousePressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasUrls():
            paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile() and url.toLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        super().dropEvent(event)


class _FilmstripDelegate(QStyledItemDelegate):
    """Draw polished rounded photo cards with a restrained active selection."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        card = option.rect.adjusted(4, 3, -4, -3)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        pixmap = index.data(THUMBNAIL_ROLE)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        card_path = QPainterPath()
        card_path.addRoundedRect(card.toRectF(), 11, 11)
        painter.fillPath(card_path, QColor("#20242a"))
        if index.data(ACTIVE_PHOTO_ROLE):
            painter.setPen(QPen(QColor("#e8792e"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(card_path)
        elif hovered:
            painter.setPen(QPen(QColor("#515a66"), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(card_path)

        image_area = card.adjusted(5, 5, -5, -5)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            target = pixmap.size()
            target.scale(image_area.size(), Qt.AspectRatioMode.KeepAspectRatio)
            image_rect = QRect(0, 0, target.width(), target.height())
            image_rect.moveCenter(image_area.center())
            image_path = QPainterPath()
            image_path.addRoundedRect(image_rect.toRectF(), 7, 7)
            painter.save()
            painter.setClipPath(image_path)
            painter.drawPixmap(image_rect, pixmap)
            painter.restore()
        else:
            placeholder = QPainterPath()
            placeholder.addRoundedRect(image_area.toRectF(), 7, 7)
            painter.fillPath(placeholder, QColor("#171a1f"))

        progress = index.data(PROGRESS_ROLE)
        if isinstance(progress, int) and progress >= 0:
            bar = QRect(card.left() + 8, card.bottom() - 5, card.width() - 16, 3)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#414852"))
            painter.drawRoundedRect(bar, 2, 2)
            fill = QRect(bar)
            fill.setWidth(round(bar.width() * progress / 100))
            if fill.width() > 0:
                painter.setBrush(QColor("#35c6a5" if progress == 100 else "#e9853a"))
                painter.drawRoundedRect(fill, 2, 2)

        check_rect = QRect(card.left() + 6, card.top() + 6, 10, 10)
        check_state = index.data(Qt.ItemDataRole.CheckStateRole)
        checked = (
            check_state == Qt.CheckState.Checked
            or check_state == Qt.CheckState.Checked.value
        )
        painter.setPen(QPen(QColor("#e53935") if checked else QColor("#d7dce2"), 2 if checked else 1))
        painter.setBrush(QColor("#e53935") if checked else Qt.BrushStyle.NoBrush)
        painter.drawEllipse(check_rect)
        if hovered:
            close_rect = QRect(card.right() - 22, card.top() + 4, 17, 17)
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.setBrush(QColor(20, 23, 28, 220))
            painter.setPen(QColor("#f1f3f5"))
            painter.drawText(close_rect, Qt.AlignmentFlag.AlignCenter, "×")
        painter.restore()

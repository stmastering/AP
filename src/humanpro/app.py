from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QInputDialog,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from humanpro.abpn import get_abpn_engine
from humanpro.batch_grid import (
    CELL_SIZE,
    ACTIVE_PHOTO_ROLE,
    THUMBNAIL_ROLE,
    BatchGrid,
    ThumbnailWorker,
    collect_image_paths,
    thumbnail_tile_size,
)
from humanpro.edit_recipe import EditRecipe
from humanpro.effects_engine import denoise_image, sharpen_image
from humanpro.image_io import decode_image
from humanpro.image_ops import blend_masked_preview, blend_masked_tiled
from humanpro.lut_engine import apply_lut as apply_color_lut
from humanpro.lut_engine import import_lut, list_lut_groups
from humanpro.model_manager import download_asset, ensure_required_models
from humanpro.onnx_runtime import runtime_diagnostics
from humanpro.session_cache import SessionPreviewCache
from humanpro.portrait_ai import (
    FaceMasker,
    build_portrait_mask,
)
from humanpro.tone_engine import (
    apply_white_balance,
    apply_face_white_balance,
)

PREVIEW_MAX_EDGE = 1536  # keep interactive preview memory bounded; exports remain full resolution
PREVIEW_CACHE_MAX_BYTES = 512 * 1024 * 1024


RASTER_FILTER = "Photos (*.jpg *.jpeg *.tif *.tiff *.cr2 *.cr3 *.nef *.nrw *.raf)"



def prepare_mask(image: np.ndarray, masker: FaceMasker) -> np.ndarray:
    return build_portrait_mask(image, masker)


class ResettableSlider(QSlider):
    """Slider that restores its configured default on a left-button double click."""

    def __init__(
        self, orientation: Qt.Orientation, reset_value: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(orientation, parent)
        self.reset_value = reset_value

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self.reset_value)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class AnimatedSection(QWidget):
    """Expandable section whose content height animates without blocking layout."""

    def __init__(self, title: str, content: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.content = content
        self.expanded = True
        self.header = QPushButton(f"▾  {title}")
        self.header.setCheckable(True)
        self.header.setChecked(True)
        self.header.setStyleSheet(
            "QPushButton { text-align:left; font-weight:700; padding:9px 11px; "
            "background:#252A30; border:1px solid #3B424B; border-radius:8px; }"
            "QPushButton:hover { background:#303740; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addWidget(self.header)
        layout.addWidget(self.content)
        self.content.setMaximumHeight(16777215)
        self.animation = QPropertyAnimation(self.content, b"maximumHeight", self)
        self.animation.setDuration(210)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.finished.connect(self._finish_animation)
        self.header.toggled.connect(self._set_expanded)

    def _set_expanded(self, expanded: bool) -> None:
        self.animation.stop()
        self.expanded = expanded
        self.header.setText(("▾  " if expanded else "▸  ") + self.header.text()[3:])
        if expanded:
            self.content.show()
            self.content.setMaximumHeight(0)
            target = max(1, self.content.sizeHint().height())
            self.animation.setStartValue(0)
            self.animation.setEndValue(target)
        else:
            self.animation.setStartValue(self.content.height())
            self.animation.setEndValue(0)
        self.animation.start()

    def _finish_animation(self) -> None:
        if self.expanded:
            self.content.setMaximumHeight(16777215)
        else:
            self.content.hide()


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

    def wheelEvent(self, event: object) -> None:
        if self.source_pixmap is None:
            return
        old_zoom = self.zoom
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        new_zoom = min(8.0, max(0.1, old_zoom * factor))
        if new_zoom == old_zoom:
            return
        fit = min(self.width() / self.source_pixmap.width(), self.height() / self.source_pixmap.height())
        old_scale, new_scale = fit * old_zoom, fit * new_zoom
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        cursor = QPointF(event.position())
        image_point = (cursor - center - self.offset) / old_scale
        self.offset = cursor - center - image_point * new_scale
        self.zoom = new_zoom
        # Keep wheel interaction responsive; refine interpolation after the
        # user pauses zooming.
        self._refresh_scaled_pixmap(smooth=False)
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


class ImageLoadWorker(QThread):
    """Decode and downsample a photo without blocking the GUI thread."""

    loaded = Signal(int, str, object, object)
    failed = Signal(int, str, str)

    def __init__(self, path: Path, generation: int) -> None:
        super().__init__()
        self.path = path
        self.generation = generation

    def run(self) -> None:
        try:
            image = decode_image(self.path)
            if image is None:
                raise ValueError("Unsupported or unreadable image")
            height, width = image.shape[:2]
            scale = min(1.0, PREVIEW_MAX_EDGE / max(width, height))
            preview = (
                cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                if scale < 1.0 else image
            )
            self.loaded.emit(self.generation, str(self.path), image, preview)
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            self.failed.emit(self.generation, str(self.path), str(exc))


class AdjacentPreviewWorker(QThread):
    """Decode only bounded-size previews for nearby photos in the background."""

    ready = Signal(str, object)

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        for path in self.paths:
            try:
                image = decode_image(path)
                if image is None:
                    continue
                height, width = image.shape[:2]
                scale = min(1.0, 960 / max(width, height))
                preview = (
                    cv2.resize(
                        image,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                    if scale < 1.0 else image
                )
                self.ready.emit(str(path), np.ascontiguousarray(preview))
            except (OSError, ValueError, RuntimeError, cv2.error):
                continue


class PreviewWorker(QThread):
    completed = Signal(int, object, object)
    failed = Signal(int, str)

    def __init__(self, image: np.ndarray, generation: int) -> None:
        super().__init__()
        self.image = image
        self.generation = generation
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        masker = None
        try:
            masker = FaceMasker(
                download_asset("face_landmarker"), download_asset("face_parsing")
            )
            if self._cancel_requested:
                return
            mask, boxes = masker.mask_and_boxes(self.image)
            if not self._cancel_requested:
                self.completed.emit(self.generation, mask, boxes)
        except (RuntimeError, OSError, ValueError, cv2.error) as exc:
            self.failed.emit(self.generation, str(exc))
        finally:
            if masker is not None:
                masker.close()

class DetailPreviewWorker(QThread):
    completed = Signal(int, object, object)
    failed = Signal(int, str)

    def __init__(
        self, image: np.ndarray, luminance: int, color: int,
        sharpen: int, generation: int,
    ) -> None:
        super().__init__()
        self.image = image
        self.luminance = luminance
        self.color = color
        self.sharpen = sharpen
        self.generation = generation

    def run(self) -> None:
        try:
            result = self.image
            if self.luminance or self.color:
                result = denoise_image(result, self.luminance, self.color)
            if self.sharpen:
                result = sharpen_image(result, self.sharpen)
            self.completed.emit(self.generation, result, None)
        except (ValueError, RuntimeError, cv2.error) as exc:
            self.failed.emit(self.generation, str(exc))


class BatchWorker(QThread):
    progress = Signal(int, int, str)
    photo_progress = Signal(str, int, str)
    finished_ok = Signal(int, int, str)

    def __init__(
        self, files: list[Path], output_dir: Path, strengths: dict[str, int],
        ai_enabled_paths: set[str], preset_id: str | None = None,
        lut_strength: int = 100,
        lut_mode: str = "normal",
        photo_lut_settings: dict[str, tuple[str | None, int, str]] | None = None,
        photo_tone_settings: dict[str, tuple[int, int]] | None = None,
        photo_detail_settings: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.files = files
        self.output_dir = output_dir
        self.strengths = strengths
        self.ai_enabled_paths = ai_enabled_paths
        self.preset_id = preset_id
        self.lut_strength = lut_strength
        self.lut_mode = lut_mode
        self.photo_lut_settings = photo_lut_settings or {}
        self.photo_tone_settings = photo_tone_settings or {}
        self.photo_detail_settings = photo_detail_settings or {}
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        succeeded = failed = 0
        masker = None
        engine = None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        total = len(self.files)
        try:
            for index, source_path in enumerate(self.files, start=1):
                if self._cancel_requested:
                    break
                self.progress.emit(index - 1, total, source_path.name)
                self.photo_progress.emit(str(source_path), 0, "Подготовка")
                try:
                    image = decode_image(source_path)
                    if image is None:
                        raise ValueError("Unsupported or unreadable image")
                    result = image
                    photo_key = str(source_path.resolve())
                    retouch_enabled = photo_key in self.ai_enabled_paths
                    noise_luma, noise_color, sharpen, face_temperature = self.photo_detail_settings.get(
                        photo_key, (0, 0, 0, 0)
                    )
                    face_mask = None
                    if retouch_enabled or face_temperature:
                        self.photo_progress.emit(str(source_path), 8, "Анализ лица")
                        try:
                            if masker is None:
                                masker = FaceMasker(
                                    download_asset("face_landmarker"),
                                    download_asset("face_parsing"),
                                )
                            face_mask, boxes = masker.mask_and_boxes(image)
                        except (RuntimeError, OSError, ValueError, cv2.error) as exc:
                            face_mask = None
                            if retouch_enabled:
                                raise RuntimeError(f"AI-ретушь не выполнена: анализ лица завершился ошибкой: {exc}") from exc
                            self.photo_progress.emit(str(source_path), 20, f"Анализ лица пропущен • {exc}")
                            boxes = []
                        if retouch_enabled and boxes:
                            if engine is None:
                                engine = get_abpn_engine()
                            self.photo_progress.emit(str(source_path), 28, "AI-ретушь")
                            result = engine.retouch(
                                image, face_mask, boxes,
                                strength=1.0,
                                progress=lambda done, count, source_path=source_path: self.photo_progress.emit(
                                    str(source_path), 30 + round(60 * done / count),
                                    f"AI-ретушь {done}/{count}",
                                ),
                                apply_mask=False,
                            )
                            result = blend_masked_tiled(
                                image, result, face_mask,
                                self.strengths.get(photo_key, 50),
                            )
                        elif retouch_enabled:
                            self.photo_progress.emit(str(source_path), 20, "Лицо не найдено • ретушь пропущена")
                    lut_id, lut_amount, photo_mode = self.photo_lut_settings.get(
                        str(source_path.resolve()), (self.preset_id, self.lut_strength, self.lut_mode)
                    )
                    if lut_id:
                        self.photo_progress.emit(str(source_path), 92, "Применение LUT")
                        result = apply_color_lut(result, lut_id, lut_amount, photo_mode)
                    temperature, tint = self.photo_tone_settings.get(
                        str(source_path.resolve()), (0, 0)
                    )
                    result = apply_white_balance(result, temperature, tint)
                    if face_temperature and face_mask is not None:
                        result = apply_face_white_balance(
                            result, face_temperature, face_mask, 100
                        )
                    if noise_luma or noise_color:
                        result = denoise_image(result, noise_luma, noise_color)
                    if sharpen:
                        result = sharpen_image(result, sharpen)
                    destination = self.output_dir / f"{source_path.stem}_AP.jpg"
                    success, encoded_output = cv2.imencode(
                        ".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )
                    if not success:
                        raise OSError("Could not encode output image")
                    encoded_output.tofile(str(destination))
                    succeeded += 1
                    self.photo_progress.emit(str(source_path), 100, "Готово")
                except (ValueError, OSError, cv2.error, RuntimeError) as exc:
                    failed += 1
                    self.photo_progress.emit(str(source_path), -1, str(exc))
                self.progress.emit(index, total, source_path.name)
        finally:
            if masker is not None:
                masker.close()
        state = "cancelled" if self._cancel_requested else "completed"
        self.finished_ok.emit(succeeded, failed, state)


class ABPNPreviewWorker(QThread):
    progress = Signal(int, int, int)
    completed = Signal(int, object)
    failed = Signal(int, str)

    def __init__(
        self, image: np.ndarray, mask: np.ndarray,
        boxes: list[tuple[float, float, float, float]], generation: int,
    ) -> None:
        super().__init__()
        self.image = image
        self.mask = mask
        self.boxes = boxes
        self.generation = generation

    def run(self) -> None:
        try:
            if not self.boxes:
                raise RuntimeError("Retouch-AI: лица не обнаружены.")
            self.progress.emit(self.generation, 25, 100)
            engine = get_abpn_engine()
            result = engine.retouch(
                self.image, self.mask, self.boxes, strength=1.0,
                progress=lambda done, count: self.progress.emit(
                    self.generation, 25 + round(70 * done / count), 100
                ),
                apply_mask=False,
            )
            self.progress.emit(self.generation, 100, 100)
            self.completed.emit(self.generation, result)
        except Exception as exc:  # noqa: BLE001 - report model/runtime failures to the UI
            self.failed.emit(self.generation, f"{type(exc).__name__}: {exc}")
        finally:
            # Release full-size preview buffers immediately after inference,
            # even if the GUI keeps the completed QThread wrapper briefly.
            self.image = None
            self.mask = None
            self.boxes = []


class ExportWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self, image: np.ndarray, destination: Path, strength: int,
        preset_id: str | None = None, retouch_enabled: bool = False,
        lut_strength: int = 100,
        tone_settings: int = 0,
        lut_mode: str = "normal",
        tint_settings: int = 0,
        noise_luminance: int = 0,
        noise_color: int = 0,
        sharpen_amount: int = 0,
        face_temperature: int = 0,
    ) -> None:
        super().__init__()
        self.image = image
        self.destination = destination
        self.strength = strength
        self.preset_id = preset_id
        self.retouch_enabled = retouch_enabled
        self.lut_strength = lut_strength
        self.tone_settings = tone_settings
        self.tint_settings = tint_settings
        self.noise_luminance = noise_luminance
        self.noise_color = noise_color
        self.sharpen_amount = sharpen_amount
        self.face_temperature = face_temperature
        self.lut_mode = lut_mode

    def run(self) -> None:
        masker = None
        try:
            result = self.image.copy()
            face_mask = None
            if self.retouch_enabled or self.face_temperature:
                self.progress.emit(5, "Анализ лица")
                try:
                    masker = FaceMasker(
                        download_asset("face_landmarker"), download_asset("face_parsing")
                    )
                    face_mask, boxes = masker.mask_and_boxes(self.image)
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    face_mask = None
                    if self.retouch_enabled:
                        raise RuntimeError(
                            f"AI-ретушь не выполнена: анализ лица завершился ошибкой: {exc}"
                        ) from exc
                    self.progress.emit(30, f"Анализ лица пропущен • {exc}")
                    boxes = []
                if self.retouch_enabled and boxes:
                    self.progress.emit(30, "AI-ретушь")
                    result = get_abpn_engine().retouch(
                        self.image, face_mask, boxes, strength=1.0,
                        progress=lambda done, count: self.progress.emit(
                            30 + round(55 * done / count), f"Ретушь лица {done}/{count}"
                        ),
                        apply_mask=False,
                    )
                    result = blend_masked_tiled(
                        self.image, result, face_mask, self.strength,
                    )
                elif self.retouch_enabled:
                    self.progress.emit(30, "Лицо не найдено • ретушь пропущена")
            if self.preset_id:
                self.progress.emit(90, "Применение LUT")
                result = apply_color_lut(result, self.preset_id, self.lut_strength, self.lut_mode)
            result = apply_white_balance(result, self.tone_settings, self.tint_settings)
            if self.face_temperature and face_mask is not None:
                result = apply_face_white_balance(
                    result, self.face_temperature, face_mask, 100
                )
            if self.noise_luminance or self.noise_color:
                self.progress.emit(92, "Шумоподавление")
                result = denoise_image(result, self.noise_luminance, self.noise_color)
            if self.sharpen_amount:
                self.progress.emit(94, "Резкость")
                result = sharpen_image(result, self.sharpen_amount)
            self.progress.emit(95, "Сохранение файла")
            extension = self.destination.suffix.lower() or ".jpg"
            params = [cv2.IMWRITE_JPEG_QUALITY, 95] if extension in (".jpg", ".jpeg") else []
            success, encoded_output = cv2.imencode(extension, result, params)
            if not success:
                raise OSError("Не удалось закодировать файл")
            encoded_output.tofile(str(self.destination))
            self.progress.emit(100, "Экспорт завершён")
            self.finished_ok.emit(f"Экспортировано: {self.destination.name}")
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            self.failed.emit(str(exc))
        finally:
            if masker is not None:
                masker.close()


def _application_icon() -> QIcon:
    candidates = [
        Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])) / "assets" / "ap-logo.svg",
        Path(__file__).resolve().parents[2] / "assets" / "ap-logo.svg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            icon = QIcon(str(candidate))
            if not icon.isNull():
                return icon
    return QIcon()


class ClickableLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class HumanProWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Auto-Portraits")
        self.session_cache = SessionPreviewCache()
        self.setWindowIcon(_application_icon())
        self.tray_icon: QSystemTrayIcon | None = None
        self._setup_tray_icon()
        self.resize(1240, 800)
        self.setMinimumSize(760, 560)
        self.setAcceptDrops(True)
        self.original: np.ndarray | None = None
        self.preview_original: np.ndarray | None = None
        self.preview_result: np.ndarray | None = None
        self._render_base_cache: np.ndarray | None = None
        self._render_base_cache_key: tuple[int, int, int, int] | None = None
        self._render_lut_cache: np.ndarray | None = None
        self._render_lut_cache_key: tuple[object, ...] | None = None
        self._render_wb_cache: np.ndarray | None = None
        self._render_wb_cache_key: tuple[object, ...] | None = None
        self._render_face_wb_cache: np.ndarray | None = None
        self._render_face_wb_cache_key: tuple[object, ...] | None = None
        self._render_detail_cache: np.ndarray | None = None
        self._render_detail_cache_key: tuple[object, ...] | None = None
        self.detail_worker: DetailPreviewWorker | None = None
        self.detail_worker_key: tuple[object, ...] | None = None
        self.detail_generation = 0
        self.pending_detail_request: tuple[np.ndarray, int, int, int, tuple[object, ...]] | None = None
        self._current_detail_key: tuple[object, ...] | None = None
        self._displayed_image: np.ndarray | None = None
        self._displayed_pixmap: QPixmap | None = None
        self.preview_mask: np.ndarray | None = None
        self.preview_boxes: list[tuple[float, float, float, float]] = []
        self.preview_smooth: np.ndarray | None = None
        self.preview_ai: np.ndarray | None = None
        self.ai_requested = False
        self.ai_enabled_paths: set[str] = set()
        self.ai_worker: ABPNPreviewWorker | None = None
        self.pending_ai_generation: int | None = None
        self.preview_cache: dict[str, tuple[np.ndarray, np.ndarray | None, list]] = {}
        self.preview_cache_limit = 3
        self.current_preview_cache_key: str | None = None
        self.image_path: Path | None = None
        self._undo_stack: list[tuple[str, list[tuple[Path, dict[str, object]]]]] = []
        self._last_saved_settings: dict[str, object] | None = None
        self._restoring_undo = False
        self._copied_settings: dict[str, object] | None = None
        self.show_original = False
        self.show_mask = False
        self.batch_files: list[Path] = []
        self.output_dir: Path | None = None
        self.worker: BatchWorker | None = None
        self.preview_workers: list[PreviewWorker] = []
        self.pending_preview: tuple[np.ndarray, int] | None = None
        self.preview_generation = 0
        self.export_worker: ExportWorker | None = None
        self.thumbnail_workers: list[ThumbnailWorker] = []
        self.image_load_workers: list[ImageLoadWorker] = []
        self.pending_image_load: tuple[Path, int] | None = None
        self.adjacent_preview_worker: AdjacentPreviewWorker | None = None
        self.adjacent_preview_cache: dict[str, np.ndarray] = {}
        self.adjacent_preview_cache_bytes = 0
        self.adjacent_preview_cache_limit = 128 * 1024 * 1024

        self.setStyleSheet("""
            QMainWindow, QWidget { background:#17191D; color:#F1F2F4; }
            QLabel { background:transparent; color:#B8C0CA; font-size:11px; font-weight:600; }
            QPushButton { background:#2C3036; color:#F1F2F4; border:1px solid #383D45; border-radius:8px; padding:8px 13px; min-height:18px; font-size:12px; font-weight:600; }
            QPushButton:hover { background:#383D45; border-color:#59616C; }
            QPushButton:pressed { background:#C96D28; }
            QPushButton:checked, QPushButton[applied="true"] { background:#F28A35; color:#17191D; border:1px solid #F28A35; }
            QPushButton:disabled { color:#69717B; background:#22252A; border-color:#30343B; }
            QGroupBox { background:#22252A; border:1px solid #383D45; border-radius:10px; margin-top:13px; padding:14px 10px 10px; color:#F28A35; font-size:14px; font-weight:700; }
            QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; }
            QComboBox { background:#2C3036; color:#F1F2F4; border:1px solid #383D45; border-radius:7px; padding:7px; }
            QListWidget { background:#22252A; color:#F1F2F4; border:1px solid #383D45; border-radius:9px; padding:4px; }
            QSlider { background:transparent; min-height:22px; padding:0 1px; }
            QSlider::groove:horizontal { height:5px; background:#353A42; border:1px solid #414751; border-radius:3px; }
            QSlider::sub-page:horizontal { background:#D87932; border-radius:3px; }
            QSlider::add-page:horizontal { background:#353A42; border-radius:3px; }
            QSlider::handle:horizontal { background:#F28A35; border:2px solid #24282E; width:14px; height:14px; margin:-6px 0; border-radius:8px; }
            QProgressBar { background:#2C3036; border:1px solid #383D45; border-radius:5px; text-align:center; color:#F1F2F4; }
            QProgressBar::chunk { background:#00D8D0; border-radius:4px; }
        """)

        self.preview = ZoomableImageLabel()
        self.status = QLabel("")
        self.status.hide()
        self.status.setStyleSheet("color:#b8c0ca;font-size:11px;padding:3px 4px;")
        self.queue_count = QLabel("Фотографий: 0")
        self.queue_count.setStyleSheet("color:#b8a18a;font-size:11px;font-weight:600;padding:3px 4px;")
        self.toggle_checks_button = QPushButton("Отметить всё")
        compact_button_style = "QPushButton{padding:3px 8px;min-height:16px;font-size:10px;border-radius:5px;}"
        self.copy_settings_button = QPushButton("Скопировать настройки")
        self.paste_settings_button = QPushButton("Вставить настройки")
        self.copy_settings_button.setStyleSheet(compact_button_style)
        self.paste_settings_button.setStyleSheet(compact_button_style)
        self.copy_settings_button.clicked.connect(self._copy_settings)
        self.paste_settings_button.clicked.connect(self._paste_settings)
        self.paste_settings_button.setEnabled(False)
        for shortcut, callback in (("Ctrl+C", self._copy_settings), ("Ctrl+V", self._paste_settings), ("Ctrl+Z", self._undo_last_action)):
            action = QAction(self)
            action.setShortcut(shortcut)
            action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            action.triggered.connect(callback)
            self.addAction(action)
        self.toggle_checks_button.setStyleSheet(compact_button_style)
        self.toggle_checks_button.clicked.connect(self._toggle_all_photo_checks)
        self.preview_frame = QWidget()
        preview_layout = QVBoxLayout(self.preview_frame)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(0)
        preview_layout.addWidget(self.preview)
        self.queue = BatchGrid()
        # Keep the filmstrip as a compact bottom strip, leaving the main
        # preview with most of the window height.
        self.queue.setMinimumHeight(108)
        self.queue.setMaximumHeight(108)
        self.queue.files_dropped.connect(self._add_batch_paths)
        self.queue.remove_requested.connect(self._remove_batch_photo)
        self.queue.model().rowsMoved.connect(self._sync_batch_order)
        self.queue.itemChanged.connect(self._selection_changed)
        self.queue.currentRowChanged.connect(self.open_queued_photo)
        self.queue.currentRowChanged.connect(self._highlight_queue_selection)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(12)
        self.preview_timer.timeout.connect(self.render)
        self.settings = QSettings("AP", "Auto-Portraits")
        self.global_presets = self.settings.value("global_presets", {})
        if not isinstance(self.global_presets, dict):
            self.global_presets = {}
        saved_output_dir = self.settings.value("export_directory", "")
        if saved_output_dir:
            self.output_dir = Path(str(saved_output_dir))
        self.photo_strengths: dict[str, int] = {}
        self.white_balance_temperature = 0
        self.face_wb_temperature = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.face_wb_temperature.setRange(-100, 100)
        self.face_wb_temperature.setValue(0)
        self.face_wb_temperature.setTracking(False)
        self.face_wb_percent = QLabel("+0")
        self.face_wb_percent.setMinimumWidth(38)
        self.face_wb_temperature.valueChanged.connect(self._face_white_balance_changed)
        self.face_wb_temperature.valueChanged.connect(lambda value: self.face_wb_percent.setText(f"{value:+d}"))
        self.face_wb_temperature.sliderMoved.connect(lambda value: self.face_wb_percent.setText(f"{value:+d}"))
        self.noise_luminance = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.noise_luminance.setRange(0, 100)
        self.noise_color = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.noise_color.setRange(0, 100)
        self.sharpen_amount = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.sharpen_amount.setRange(0, 100)
        self.noise_luminance_percent = QLabel("0%")
        self.noise_color_percent = QLabel("0%")
        self.sharpen_percent = QLabel("0%")
        for control in (self.noise_luminance, self.noise_color, self.sharpen_amount):
            control.setTracking(True)
            control.valueChanged.connect(self._detail_changed)
            control.sliderMoved.connect(self._schedule_render)
            control.sliderReleased.connect(self._save_current_photo_settings)
        self.noise_luminance.valueChanged.connect(lambda value: self.noise_luminance_percent.setText(f"{value}%"))
        self.noise_color.valueChanged.connect(lambda value: self.noise_color_percent.setText(f"{value}%"))
        self.sharpen_amount.valueChanged.connect(lambda value: self.sharpen_percent.setText(f"{value}%"))
        self.strength = ResettableSlider(Qt.Orientation.Horizontal, reset_value=65)
        self.strength.setRange(0, 100)
        self.strength.setValue(65)
        self.strength.setTracking(False)
        self.strength_percent = QLabel("65%")
        self.strength_percent.setMinimumWidth(42)
        self.strength.valueChanged.connect(self._strength_changed)
        self.strength.valueChanged.connect(
            lambda value: self.strength_percent.setText(f"{value}%")
        )
        self.strength.sliderMoved.connect(
            lambda value: self.strength_percent.setText(f"{value}%")
        )
        self.ai_toggle = QPushButton("AI-ретушь включена автоматически")
        self.ai_toggle.setEnabled(False)
        self.ai_toggle.setToolTip("AI-ретушь автоматически применяется после анализа каждой фотографии")
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.clicked.connect(self._run_ai_action)
        self.lut_strength = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.lut_strength.setRange(0, 100)
        self.lut_strength.setValue(0)
        self.lut_strength.setTracking(False)
        self.lut_strength_percent = QLabel("0%")
        self.lut_strength_percent.setMinimumWidth(42)
        self.lut_strength.setEnabled(False)
        self.lut_strength.valueChanged.connect(self._lut_strength_changed)
        self.lut_strength.valueChanged.connect(
            lambda value: self.lut_strength_percent.setText(f"{value}%")
        )
        self.lut_strength.sliderMoved.connect(
            lambda value: self.lut_strength_percent.setText(f"{value}%")
        )
        self.preset_combo = QComboBox()
        self.lut_mode_combo = QComboBox()
        for mode_id, mode_label in (("normal", "Normal"), ("soft_light", "Soft Light"), ("color", "Color")):
            self.lut_mode_combo.addItem(mode_label, mode_id)
        self.lut_mode_combo.setToolTip("Режим смешивания результата LUT с фотографией")
        self.lut_mode_combo.currentIndexChanged.connect(self._preset_changed)
        self.preset_combo.addItem("Без LUT", None)
        self._reload_lut_presets()
        self.preset_combo.setToolTip("Цветовые профили .cube • только преобразование цвета")
        self.add_lut_button = QPushButton("Добавить LUT")
        self.temperature_slider = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.temperature_slider.setRange(-100, 100)
        self.temperature_slider.setTracking(False)
        self.temperature_slider.setSingleStep(1)
        self.temperature_slider.setPageStep(5)
        self.temperature_percent = QLabel("+0")
        self.temperature_percent.setMinimumWidth(42)
        self.temperature_slider.valueChanged.connect(self._white_balance_changed)
        self.temperature_slider.valueChanged.connect(
            lambda value: self.temperature_percent.setText(f"{value:+d}")
        )
        self.temperature_slider.sliderMoved.connect(
            lambda value: self.temperature_percent.setText(f"{value:+d}")
        )
        self.tint_slider = ResettableSlider(Qt.Orientation.Horizontal, reset_value=0)
        self.tint_slider.setRange(-100, 100)
        self.tint_slider.setTracking(False)
        self.tint_slider.setSingleStep(1)
        self.tint_slider.setPageStep(5)
        self.tint_percent = QLabel("+0")
        self.tint_percent.setMinimumWidth(42)
        self.tint_slider.valueChanged.connect(self._white_balance_changed)
        self.tint_slider.valueChanged.connect(lambda value: self.tint_percent.setText(f"{value:+d}"))
        self.tint_slider.sliderMoved.connect(lambda value: self.tint_percent.setText(f"{value:+d}"))
        # Track the thumb continuously for responsive previews. Persist one edit
        # snapshot on release so a drag does not flood history or disk writes.
        for slider in (
            self.strength, self.lut_strength, self.temperature_slider,
            self.tint_slider, self.face_wb_temperature,
        ):
            slider.setTracking(True)
            slider.sliderMoved.connect(self._schedule_render)
            slider.sliderReleased.connect(self._save_current_photo_settings)
        self.save_look_button = QPushButton("Сохранить пресет")
        self.save_look_button.clicked.connect(self._save_global_preset)
        self.apply_look_button = QPushButton("Применить к отмеченным")
        self.apply_look_button.clicked.connect(self._apply_global_preset_to_checked)
        self.add_lut_button.clicked.connect(self.import_lut_dialog)
        self.preset_combo.setEnabled(False)
        self.lut_mode_combo.setEnabled(False)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)

        self.open_button = QPushButton("Открыть фото")
        self.open_button.clicked.connect(self.open_image)
        self.panel_toggle_button = QPushButton("Скрыть панель")
        self.panel_toggle_button.clicked.connect(self._toggle_edit_panel)
        self.compare_button = QPushButton("До")
        self.compare_button.clicked.connect(lambda: self._set_compare_view(not self.show_original))
        self.compare_button.setEnabled(False)
        self.reset_button = QPushButton("Сбросить")
        self.reset_button.clicked.connect(self._reset_checked_or_current)
        self.reset_button.setEnabled(False)
        self.export_button = QPushButton("Экспорт")
        self.export_button.clicked.connect(self.save_image)
        self.export_button.setEnabled(False)
        self.run_button = QPushButton("Экспорт отмеченных (0)")
        self.run_button.clicked.connect(self.run_batch)
        self.run_button.setEnabled(False)

        top = QHBoxLayout()
        top.setContentsMargins(10, 4, 10, 4)
        top.setSpacing(8)
        self.open_button.setStyleSheet("padding: 7px 14px; min-height: 20px;")
        self.export_button.setObjectName("primaryExportButton")
        self.run_button.setObjectName("secondaryExportButton")
        self.export_button.setFixedSize(110, 36)
        self.run_button.setFixedSize(190, 36)
        self.export_button.setToolTip("Экспорт текущей фотографии")
        self.run_button.setToolTip("Экспорт только фотографий с установленными галочками")
        export_style = (
            "QPushButton { background:#30353D; color:#E8EBEF; border:1px solid #48515C; "
            "border-radius:9px; padding:7px 12px; font-size:12px; font-weight:600; }"
            "QPushButton:hover { background:#3A414A; border-color:#687583; }"
            "QPushButton:pressed { background:#252A30; border-color:#59616C; }"
            "QPushButton:disabled { background:#22252A; color:#69717B; border-color:#30343B; }"
        )
        self.export_button.setStyleSheet(export_style)
        self.run_button.setStyleSheet(export_style)
        # Keep the original wordmark styling; only make it clickable.
        self.brand_label = ClickableLabel(
            '<span style="color:#f0f0f0;font-size:23px;font-weight:800;">Auto-</span>'
            '<span style="color:#e8792e;font-size:23px;font-weight:800;">Portraits</span>'
        )
        self.brand_label.setTextFormat(Qt.TextFormat.RichText)
        self.brand_label.setObjectName("brandLabel")
        self.brand_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.brand_label.setToolTip("О приложении")
        self.brand_label.clicked.connect(self.show_about)
        top.addWidget(self.brand_label)
        top.addWidget(self.open_button)
        top.addWidget(self.panel_toggle_button)
        top.addStretch(1)
        top.addWidget(self.export_button)
        top.addWidget(self.run_button)

        retouch_group = QGroupBox("Ретушь")
        retouch_layout = QVBoxLayout(retouch_group)
        retouch_layout.addWidget(self.ai_toggle)
        retouch_layout.addWidget(QLabel("Степень ретуши"))
        strength_row = QHBoxLayout()
        strength_row.addWidget(self.strength, 1)
        strength_row.addWidget(self.strength_percent)
        retouch_layout.addLayout(strength_row)
        detail_group = QGroupBox("Детализация")
        detail_layout = QVBoxLayout(detail_group)
        for title, control, value_label in (
            ("Шумоподавление • яркость", self.noise_luminance, self.noise_luminance_percent),
            ("Шумоподавление • цвет", self.noise_color, self.noise_color_percent),
            ("Резкость", self.sharpen_amount, self.sharpen_percent),
        ):
            detail_layout.addWidget(QLabel(title))
            line = QHBoxLayout()
            line.addWidget(control, 1)
            line.addWidget(value_label)
            detail_layout.addLayout(line)
        color_group = QGroupBox("Цвет")
        color_layout = QVBoxLayout(color_group)
        color_layout.addWidget(QLabel("Цветовой LUT"))
        color_layout.addWidget(self.preset_combo)
        color_layout.addWidget(QLabel("Сила LUT"))
        lut_strength_row = QHBoxLayout()
        lut_strength_row.addWidget(self.lut_strength, 1)
        lut_strength_row.addWidget(self.lut_strength_percent)
        lut_strength_row.addWidget(self.lut_mode_combo)
        color_layout.addLayout(lut_strength_row)
        color_layout.addWidget(self.add_lut_button)
        color_layout.addWidget(QLabel("Баланс белого • температура"))
        temperature_row = QHBoxLayout()
        temperature_row.addWidget(self.temperature_slider, 1)
        temperature_row.addWidget(self.temperature_percent)
        color_layout.addLayout(temperature_row)
        color_layout.addWidget(QLabel("Tint"))
        tint_row = QHBoxLayout()
        tint_row.addWidget(self.tint_slider, 1)
        tint_row.addWidget(self.tint_percent)
        color_layout.addLayout(tint_row)
        color_layout.addWidget(QLabel("Баланс белого лиц"))
        face_wb_row = QHBoxLayout()
        face_wb_row.setSpacing(4)
        face_wb_row.addWidget(self.face_wb_temperature, 1)
        face_wb_row.addWidget(self.face_wb_percent)
        color_layout.addLayout(face_wb_row)
        color_layout.addWidget(self.save_look_button)
        color_layout.addWidget(self.apply_look_button)
        retouch_group.setStyleSheet('QGroupBox { font-size: 17px; font-weight: 800; color: #c65a1e; border: 1px solid #49433f; border-radius: 12px; margin-top: 13px; padding: 14px 10px 10px 10px; } QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 7px; }')
        color_group.setStyleSheet('QGroupBox { font-size: 17px; font-weight: 800; color: #c65a1e; border: 1px solid #49433f; border-radius: 12px; margin-top: 13px; padding: 14px 10px 10px 10px; } QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 7px; }')
        self.edit_panel = QWidget()
        self.edit_panel.setMinimumWidth(190)
        self.edit_panel.setMaximumWidth(360)
        self.edit_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        edit_layout = QVBoxLayout(self.edit_panel)
        edit_layout.setContentsMargins(8, 0, 0, 0)
        edit_layout.setSpacing(0)
        edit_layout.addWidget(AnimatedSection("Ретушь", retouch_group))
        edit_layout.addSpacing(8)
        compare_row = QHBoxLayout()
        compare_row.setSpacing(5)
        for compare_control in (self.compare_button, self.reset_button):
            compare_control.setFixedHeight(36)
            compare_control.setMinimumWidth(0)
            compare_control.setStyleSheet("padding: 5px 4px; font-size: 11px; font-weight: 700;")
            compare_row.addWidget(compare_control, 1)
        edit_layout.addLayout(compare_row)
        edit_layout.addSpacing(8)
        edit_layout.addWidget(AnimatedSection("Цвет и тон", color_group))
        edit_layout.addWidget(AnimatedSection("Детализация", detail_group))
        edit_layout.addStretch(1)

        # The splitter gives the preview and editing controls independent,
        # user-adjustable space instead of letting a fixed sidebar cover it.
        self.edit_scroll = QScrollArea()
        self.edit_scroll.setWidgetResizable(True)
        self.edit_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.edit_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.edit_scroll.setMinimumWidth(190)
        self.edit_scroll.setMaximumWidth(360)
        self.edit_scroll.setWidget(self.edit_panel)
        self.edit_panel_visible = True
        self.edit_panel_width = 280
        self._panel_animation: QPropertyAnimation | None = None

        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.setHandleWidth(6)
        self.preview_frame.setMinimumWidth(240)
        self.preview_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.workspace_splitter.addWidget(self.preview_frame)
        self.workspace_splitter.addWidget(self.edit_scroll)
        self.workspace_splitter.setStretchFactor(0, 1)
        self.workspace_splitter.setStretchFactor(1, 0)
        self.workspace_splitter.setSizes([900, 280])

        layout = QVBoxLayout()
        # Keep a deliberate inset around the whole workspace; controls and
        # thumbnails should breathe instead of touching the window frame.
        layout.setContentsMargins(12, 8, 12, 5)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(self.workspace_splitter, 1)
        layout.addWidget(self.queue)
        status_row = QHBoxLayout()
        status_row.setContentsMargins(2, 0, 2, 0)
        status_row.setSpacing(6)
        status_row.addWidget(self.queue_count)
        status_row.addStretch(1)
        status_row.addWidget(self.copy_settings_button)
        status_row.addWidget(self.paste_settings_button)
        status_row.addWidget(self.toggle_checks_button)
        layout.addLayout(status_row)
        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 100)
        self.export_progress.setValue(0)
        self.export_progress.setTextVisible(True)
        self.export_progress.setFormat("Готово")
        self.export_progress.setMaximumHeight(18)
        self.export_progress.hide()
        layout.addWidget(self.export_progress)
        root = QFrame()
        root.setObjectName("workspaceRoot")
        root.setStyleSheet(
            "QFrame#workspaceRoot { background:#17191D; border:1px solid #343A42; "
            "border-radius:8px; }"
        )
        root.setLayout(layout)
        self.setCentralWidget(root)

    def _toggle_edit_panel(self) -> None:
        if self._panel_animation is not None:
            self._panel_animation.stop()
        animation = QPropertyAnimation(self.edit_scroll, b"maximumWidth", self)
        animation.setDuration(190)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        if self.edit_panel_visible:
            self.edit_panel_width = max(190, self.edit_scroll.width())
            self.edit_panel_visible = False
            self.panel_toggle_button.setText("Показать панель")
            self.edit_scroll.setMinimumWidth(0)
            animation.setStartValue(self.edit_scroll.width())
            animation.setEndValue(0)
            animation.finished.connect(self._finish_edit_panel_collapse)
        else:
            self.edit_panel_visible = True
            self.panel_toggle_button.setText("Скрыть панель")
            self.edit_scroll.setMinimumWidth(0)
            self.edit_scroll.setMaximumWidth(0)
            self.edit_scroll.show()
            animation.setStartValue(0)
            animation.setEndValue(self.edit_panel_width)
            animation.finished.connect(self._finish_edit_panel_expand)
        self._panel_animation = animation
        animation.start()

    def _finish_edit_panel_collapse(self) -> None:
        self.edit_scroll.hide()
        self.edit_scroll.setMaximumWidth(360)

    def _finish_edit_panel_expand(self) -> None:
        self.edit_scroll.setMinimumWidth(190)
        self.edit_scroll.setMaximumWidth(360)

    def show_about(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("О приложении")
        dialog.setTextFormat(Qt.TextFormat.RichText)
        dialog.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        dialog.setText(
            "<h2>Auto-Portraits</h2>"
            "<h3>О приложении</h3>"
            "<p>Auto-Portraits — настольный редактор портретных фотографий с локальной обработкой. "
            "Фотографии не отправляются на внешние серверы.</p>"
            "<h3>Работа с фотографиями</h3>"
            "<ul>"
            "<li>Открытие JPEG, TIFF, Canon CR2/CR3 и Nikon NEF/NRW; для Fujifilm RAF используется встроенный JPEG-просмотр камеры.</li>"
            "<li>Просмотр с масштабированием и перемещением изображения, сравнение результата с оригиналом.</li>"
            "<li>Полноразмерный экспорт из исходного изображения, а не из уменьшенной копии предпросмотра.</li>"
            "<li>Пакетная очередь: добавление фотографий, перетаскивание файлов из Проводника, изменение порядка и последовательный экспорт.</li>"
            "</ul>"
            "<h3>Ретушь</h3>"
            "<ul>"
            "<li>Локальное обнаружение лиц и анализ лицевых ориентиров (478 точек).</li>"
            "<li>Маска лица с защитой глаз, бровей и губ от сглаживания.</li>"
            "<li>AI-сглаживание кожи на основе Alibaba DAMO ABPN и обнаружение дефектов кожи.</li>"
            "<li>Регулировка силы ретуши; обработка применяется только в пределах маски кожи.</li>"
            "</ul>"
            "<h3>Цвет и тон</h3>"
            "<ul>"
            "<li>Импорт и применение 3D LUT в формате .cube, встроенные цветовые пресеты.</li>"
            "<li>Регулировка интенсивности LUT и режимы смешивания Normal, Soft Light и Color.</li>"
            "<li>Настройка баланса белого: температура и Tint.</li>"
            "<li>Индивидуальные настройки для фотографий и пакетное применение настроек.</li>"
            "</ul>"
            "<h3>Управление настройками</h3>"
            "<ul>"
            "<li>Сохранение и применение пользовательских пресетов.</li>"
            "<li>Отмена последнего действия сочетанием Ctrl+Z.</li>"
            "<li>Копирование и вставка настроек сочетаниями Ctrl+C и Ctrl+V или кнопками внизу окна.</li>"
            "</ul>"
            "<p>Модели AI загружаются и проверяются по SHA-256. Обработка выполняется на компьютере; "
            "при отсутствии поддержки GPU используется доступный CPU-режим.</p>"
            "<h3>Разработчик</h3>"
            '<p><a href="https://vk.ru/mono2mono">Александр Парамонов</a></p>'
            '<p><a href="https://vk.ru/AP_AutoRetouch">Сообщество Auto-Portraits ВКонтакте</a></p>'
        )
        dialog.addButton("Вернуться к обработке", QMessageBox.ButtonRole.AcceptRole)
        dialog.exec()

    def add_batch_files(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Добавить фотографии в пакет", "", RASTER_FILTER
        )
        if filenames:
            self._add_batch_paths([Path(filename) for filename in filenames])

    def _add_batch_paths(self, paths: list[Path]) -> None:
        if self.worker is not None:
            return
        known = {path.resolve() for path in self.batch_files}
        first_new_row = len(self.batch_files)
        added: list[Path] = []
        for path in collect_image_paths(paths):
            resolved = path.resolve()
            if resolved in known:
                continue
            known.add(resolved)
            self.batch_files.append(path)
            added.append(path)
            if self.output_dir is None:
                self.output_dir = path.parent / "AP_Export"

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setSizeHint(CELL_SIZE)
            self.queue.addItem(item)


        self._update_photo_count()
        self._selection_changed()
        if added:
            self.queue.setCurrentRow(first_new_row)
            worker = ThumbnailWorker(added, priority_path=self.batch_files[first_new_row])
            worker.thumbnail_ready.connect(self._thumbnail_ready)
            worker.finished.connect(self._cleanup_thumbnail_workers)
            self.thumbnail_workers.append(worker)
            worker.start()

    def _remove_batch_photo(self, filename: str) -> None:
        target = Path(filename).resolve()
        row = next(
            (index for index, path in enumerate(self.batch_files)
             if path.resolve() == target),
            -1,
        )
        if row < 0:
            return
        item = self.queue.takeItem(row)
        del item
        self.batch_files.pop(row)
        if self.queue.count():
            self.queue.setCurrentRow(min(row, self.queue.count() - 1))
        else:
            self.queue.setCurrentRow(-1)
            self._clear_active_photo()
        self._sync_batch_order()
        self._update_photo_count()

    def _clear_active_photo(self) -> None:
        self.preview_generation += 1
        for worker in self.preview_workers:
            worker.cancel()
        self.original = None
        self.preview_original = None
        self.preview_result = None
        self.preset_combo.setEnabled(False)
        self.lut_strength.setEnabled(False)
        self.preview_mask = None
        self.preview_boxes = []
        self.preview_smooth = None
        self.preview_ai = None
        self.image_path = None
        self._last_saved_settings = None
        self.show_original = False
        self.show_mask = False
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.preview.processed_border = False
        self.preview.set_image(QPixmap())
        self.ai_requested = False
        self.ai_toggle.setText("AI-ретушь включена автоматически")
        self.ai_toggle.setEnabled(False)
        self._set_compare_view(True)
        self.compare_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.status.clear()

    def _thumbnail_ready(self, filename: str, image: QImage, width: int, height: int) -> None:
        for index in range(self.queue.count()):
            item = self.queue.item(index)
            if item.data(Qt.ItemDataRole.UserRole) != filename:
                continue
            item.setData(THUMBNAIL_ROLE, QPixmap.fromImage(image))
            tile_size = thumbnail_tile_size(width, height)
            item.setSizeHint(QSize(tile_size.width() + 12, CELL_SIZE.height()))
            self.queue.viewport().update(self.queue.visualItemRect(item))
            break

    def _cleanup_thumbnail_workers(self) -> None:
        self.thumbnail_workers = [
            worker for worker in self.thumbnail_workers if worker.isRunning()
        ]

    def _update_photo_count(self) -> None:
        self.queue_count.setText(f"Фотографий: {len(self.batch_files)}")

    def _toggle_all_photo_checks(self) -> None:
        self._set_all_photo_checks(self._checked_photo_count() != self.queue.count())

    def _set_all_photo_checks(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.queue.blockSignals(True)
        try:
            for row in range(self.queue.count()):
                self.queue.item(row).setCheckState(state)
        finally:
            self.queue.blockSignals(False)
        self._selection_changed()

    def _checked_photo_count(self) -> int:
        return sum(
            self.queue.item(row).checkState() == Qt.CheckState.Checked
            for row in range(self.queue.count())
        )

    def _checked_photo_paths(self) -> list[Path]:
        return [
            Path(str(self.queue.item(row).data(Qt.ItemDataRole.UserRole)))
            for row in range(self.queue.count())
            if self.queue.item(row).checkState() == Qt.CheckState.Checked
        ]

    def _selection_changed(self, *_: object) -> None:
        checked = self._checked_photo_count()
        self.toggle_checks_button.setText(
            "Снять отметки" if self.queue.count() and checked == self.queue.count()
            else "Отметить всё"
        )
        self.apply_look_button.setEnabled(checked > 0 and bool(self.global_presets))
        self._update_run_state()
        self._highlight_queue_selection()
        self._prioritize_selected_thumbnail()

    def _prioritize_selected_thumbnail(self) -> None:
        """Promote the selected photo in every active thumbnail worker queue."""
        row = self.queue.currentRow()
        if not (0 <= row < len(self.batch_files)):
            return
        path = self.batch_files[row]
        item = self.queue.item(row)
        thumbnail = item.data(THUMBNAIL_ROLE) if item is not None else None
        if isinstance(thumbnail, QPixmap) and not thumbnail.isNull():
            return
        for worker in self.thumbnail_workers:
            if worker.isRunning():
                worker.prioritize(path)

    def _white_balance_changed(self, *_: object) -> None:
        if not (self.temperature_slider.isSliderDown() or self.tint_slider.isSliderDown()):
            self._save_current_photo_settings()
        self._schedule_render()

    def _face_white_balance_changed(self, *_: object) -> None:
        if not self.face_wb_temperature.isSliderDown():
            self._save_current_photo_settings()
        self._schedule_render()

    def _save_global_preset(self) -> None:
        name, accepted = QInputDialog.getText(self, "Сохранить пресет", "Название пресета:")
        name = name.strip()
        if not accepted or not name:
            return
        self._save_current_photo_settings()
        self.global_presets[name] = {
            "temperature": self.temperature_slider.value(),
            "tint": self.tint_slider.value(),
            "face_temperature": self.face_wb_temperature.value(),
            "lut_id": self.preset_combo.currentData(),
            "lut_strength": self.lut_strength.value(),
            "lut_mode": self.lut_mode_combo.currentData() or "normal",
        }
        self.settings.setValue("global_presets", self.global_presets)
        self.settings.sync()
        self._selection_changed()

    def _apply_global_preset_to_checked(self) -> None:
        if not self.global_presets:
            return
        names = sorted(self.global_presets)
        name, accepted = QInputDialog.getItem(
            self, "Применить пресет", "Выберите пресет:", names, 0, False
        )
        if not accepted or name not in self.global_presets:
            return
        preset = self.global_presets[name]
        preset_targets = self._checked_photo_paths()
        self._push_undo("Применение пресета", [
            (path, self._get_photo_settings(path)) for path in preset_targets
        ])
        for row in range(self.queue.count()):
            item = self.queue.item(row)
            if item.checkState() != Qt.CheckState.Checked:
                continue
            path = Path(str(item.data(Qt.ItemDataRole.UserRole)))
            saved = self._get_photo_settings(path)
            saved.update({
                "temperature": int(preset.get("temperature", 0)),
                "tint": int(preset.get("tint", 0)),
                "lut_id": preset.get("lut_id"),
                "lut_strength": int(preset.get("lut_strength", 0)),
                "lut_mode": str(preset.get("lut_mode", "normal")),
            })
            self.settings.setValue(self._photo_settings_key(path), saved)
        self.settings.sync()
        if self.image_path is not None:
            current_key = str(self.image_path.resolve())
            if any(
                str(Path(str(self.queue.item(row).data(Qt.ItemDataRole.UserRole))).resolve()) == current_key
                and self.queue.item(row).checkState() == Qt.CheckState.Checked
                for row in range(self.queue.count())
            ):
                self.temperature_slider.blockSignals(True)
                self.temperature_slider.setValue(int(preset.get("temperature", 0)))
                self.temperature_slider.blockSignals(False)
                self.preset_combo.blockSignals(True)
                lut_index = self.preset_combo.findData(preset.get("lut_id"))
                self.preset_combo.setCurrentIndex(max(0, lut_index))
                self.preset_combo.blockSignals(False)
                self.lut_strength.blockSignals(True)
                self.lut_strength.setValue(int(preset.get("lut_strength", 0)))
                self.lut_strength.blockSignals(False)
                self.lut_mode_combo.blockSignals(True)
                mode_index = self.lut_mode_combo.findData(preset.get("lut_mode", "normal"))
                self.lut_mode_combo.setCurrentIndex(max(0, mode_index))
                self.lut_mode_combo.blockSignals(False)
                self.render()

    def _highlight_queue_selection(self, *_: object) -> None:
        active_row = self.queue.currentRow()
        for row in range(self.queue.count()):
            self.queue.item(row).setData(ACTIVE_PHOTO_ROLE, row == active_row)
        self.queue.viewport().update()

    def _sync_batch_order(self, *_: object) -> None:
        self.batch_files = [
            Path(self.queue.item(index).data(Qt.ItemDataRole.UserRole))
            for index in range(self.queue.count())
        ]
        self._update_photo_count()
        self._selection_changed()

    def dragEnterEvent(self, event: object) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: object) -> None:
        if event.mimeData().hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in event.mimeData().urls()
                if url.isLocalFile() and url.toLocalFile()
            ]
            self._add_batch_paths(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def open_queued_photo(self, row: int) -> None:
        if not (0 <= row < len(self.batch_files)):
            return
        path = self.batch_files[row]
        for worker in self.thumbnail_workers:
            if worker.isRunning():
                worker.prioritize(path)
        item = self.queue.item(row)
        thumbnail = item.data(THUMBNAIL_ROLE) if item is not None else None
        if isinstance(thumbnail, QPixmap) and not thumbnail.isNull():
            # Give immediate visual feedback while the full-resolution decoder runs.
            self.preview.set_image(thumbnail)
        try:
            cached_preview = self.adjacent_preview_cache.get(self._preview_cache_key(path))
        except OSError:
            cached_preview = None
        if cached_preview is not None:
            self._show(cached_preview)
        self.preview_generation += 1
        generation = self.preview_generation
        self.status.setText(f"Загрузка фото… {path.name}")
        self.pending_image_load = (path, generation)
        self._cleanup_image_load_workers()

    def _start_image_load(self, path: Path, generation: int) -> None:
        worker = ImageLoadWorker(path, generation)
        self.image_load_workers.append(worker)
        worker.loaded.connect(self._image_load_ready)
        worker.failed.connect(self._image_load_failed)
        worker.finished.connect(self._cleanup_image_load_workers)
        worker.start()

    def _image_load_ready(
        self, generation: int, filename: str,
        image: np.ndarray, preview: np.ndarray,
    ) -> None:
        if generation != self.preview_generation:
            return
        path = Path(filename)
        self._load_image_array(path, image, preview)
        self._schedule_adjacent_previews(path)

    def _image_load_failed(self, generation: int, filename: str, message: str) -> None:
        if generation == self.preview_generation:
            self.status.setText(f"Не удалось открыть {Path(filename).name}: {message}")

    def _cleanup_image_load_workers(self) -> None:
        self.image_load_workers = [
            worker for worker in self.image_load_workers if worker.isRunning()
        ]
        if not self.image_load_workers and self.pending_image_load is not None:
            path, generation = self.pending_image_load
            self.pending_image_load = None
            if generation == self.preview_generation:
                self._start_image_load(path, generation)

    def _schedule_adjacent_previews(self, current_path: Path) -> None:
        if self.adjacent_preview_worker is not None and self.adjacent_preview_worker.isRunning():
            return
        try:
            index = next(i for i, item in enumerate(self.batch_files)
                         if item.resolve() == current_path.resolve())
        except (StopIteration, OSError):
            return
        candidates = []
        # Prefer the next photo, then the previous one; never decode the current photo again.
        for offset in (1, -1):
            neighbour = index + offset
            if 0 <= neighbour < len(self.batch_files):
                path = self.batch_files[neighbour]
                try:
                    key = self._preview_cache_key(path)
                except OSError:
                    continue
                if key not in self.adjacent_preview_cache:
                    candidates.append(path)
        if not candidates:
            return
        worker = AdjacentPreviewWorker(candidates)
        self.adjacent_preview_worker = worker
        worker.ready.connect(self._adjacent_preview_ready)
        worker.finished.connect(self._adjacent_preview_finished)
        worker.start()

    def _adjacent_preview_ready(self, filename: str, preview: np.ndarray) -> None:
        path = Path(filename)
        try:
            key = self._preview_cache_key(path)
        except OSError:
            return
        previous = self.adjacent_preview_cache.pop(key, None)
        if previous is not None:
            self.adjacent_preview_cache_bytes -= previous.nbytes
        if preview.nbytes > self.adjacent_preview_cache_limit:
            return
        self.adjacent_preview_cache[key] = preview
        self.adjacent_preview_cache_bytes += preview.nbytes
        while self.adjacent_preview_cache_bytes > self.adjacent_preview_cache_limit:
            oldest_key = next(iter(self.adjacent_preview_cache))
            oldest = self.adjacent_preview_cache.pop(oldest_key)
            self.adjacent_preview_cache_bytes -= oldest.nbytes

    def _adjacent_preview_finished(self) -> None:
        self.adjacent_preview_worker = None

    def _preview_cache_key(self, path: Path) -> str:
        stat = path.stat()
        return f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"

    @staticmethod
    def _preview_cache_entry_bytes(
        entry: tuple[np.ndarray, np.ndarray | None, list],
    ) -> int:
        mask, ai_result, _boxes = entry
        return mask.nbytes + (ai_result.nbytes if ai_result is not None else 0)

    def _cache_preview_state(self) -> None:
        key = self.current_preview_cache_key
        if key is None or self.preview_mask is None:
            return
        entry = (
            self.preview_mask,
            self.preview_ai,
            list(self.preview_boxes),
        )
        entry_bytes = self._preview_cache_entry_bytes(entry)
        # Oversized single entries stay active for the current photo but are not
        # retained after switching away; this keeps the cache within its RAM budget.
        self.preview_cache.pop(key, None)
        if entry_bytes > PREVIEW_CACHE_MAX_BYTES:
            return
        self.preview_cache[key] = entry
        cache_bytes = sum(
            self._preview_cache_entry_bytes(cached)
            for cached in self.preview_cache.values()
        )
        while (
            len(self.preview_cache) > self.preview_cache_limit
            or cache_bytes > PREVIEW_CACHE_MAX_BYTES
        ):
            oldest_key = next(iter(self.preview_cache))
            oldest_entry = self.preview_cache.pop(oldest_key)
            cache_bytes -= self._preview_cache_entry_bytes(oldest_entry)

    def _load_image_array(
        self, path: Path, image: np.ndarray, preview: np.ndarray | None = None,
    ) -> None:
        if self.image_path is not None and self.image_path != path:
            self._save_current_photo_settings()
        self.preview.zoom = 1.0
        self.preview.offset = QPointF(0.0, 0.0)
        self.preview.processed_border = False
        self.original = np.ascontiguousarray(image)
        self.image_path = path
        self.show_original = False
        height, width = image.shape[:2]
        self.preview_original = preview if preview is not None else self.original
        self._show(self.preview_original)
        self.preview_mask = None
        self.preview_boxes = []
        self.preview_result = None
        self._render_base_cache = None
        self._render_base_cache_key = None
        self._render_lut_cache = None
        self._render_lut_cache_key = None
        self._render_wb_cache = None
        self._render_wb_cache_key = None
        self._render_face_wb_cache = None
        self._render_face_wb_cache_key = None
        self._render_detail_cache = None
        self._render_detail_cache_key = None
        self.preview_smooth = None
        self.preview_ai = None
        self.preview.processed_border = False
        self.preset_combo.setEnabled(True)
        self.lut_strength.setEnabled(True)
        self.lut_mode_combo.setEnabled(True)
        self.render()
        self.current_preview_cache_key = self._preview_cache_key(path)
        self.queue.set_photo_progress(str(path), -1)
        photo_settings = self._get_photo_settings(path)
        self.strength.blockSignals(True)
        self.strength.setValue(int(photo_settings.get("retouch_strength", 65)))
        self.strength.blockSignals(False)
        self.preset_combo.blockSignals(True)
        lut_index = self.preset_combo.findData(photo_settings.get("lut_id"))
        self.preset_combo.setCurrentIndex(max(0, lut_index))
        self.preset_combo.blockSignals(False)
        self.lut_strength.blockSignals(True)
        self.lut_strength.setValue(int(photo_settings.get("lut_strength", 0)))
        self.lut_strength.blockSignals(False)
        self.lut_mode_combo.blockSignals(True)
        mode_index = self.lut_mode_combo.findData(photo_settings.get("lut_mode", "normal"))
        self.lut_mode_combo.setCurrentIndex(max(0, mode_index))
        self.lut_mode_combo.blockSignals(False)
        self.temperature_slider.blockSignals(True)
        self.temperature_slider.setValue(int(photo_settings.get("temperature", 0)))
        self.temperature_slider.blockSignals(False)
        self.tint_slider.blockSignals(True)
        self.tint_slider.setValue(int(photo_settings.get("tint", 0)))
        self.tint_slider.blockSignals(False)
        self.strength_percent.setText(f"{self.strength.value()}%")
        self.lut_strength_percent.setText(f"{self.lut_strength.value()}%")
        self.temperature_percent.setText(f"{self.temperature_slider.value():+d}")
        self.tint_percent.setText(f"{self.tint_slider.value():+d}")
        self.face_wb_temperature.blockSignals(True)
        self.face_wb_temperature.setValue(int(photo_settings.get("face_temperature", 0)))
        self.face_wb_temperature.blockSignals(False)
        for control, key in (
            (self.noise_luminance, "noise_luminance"),
            (self.noise_color, "noise_color"),
            (self.sharpen_amount, "sharpen_amount"),
        ):
            control.blockSignals(True)
            control.setValue(int(photo_settings.get(key, 0)))
            control.blockSignals(False)
        self.face_wb_temperature.setEnabled(True)
        self.face_wb_percent.setText(f"{self.face_wb_temperature.value():+d}")
        self.noise_luminance_percent.setText(f"{self.noise_luminance.value()}%")
        self.noise_color_percent.setText(f"{self.noise_color.value()}%")
        self.sharpen_percent.setText(f"{self.sharpen_amount.value()}%")
        self._last_saved_settings = self._settings_from_controls()
        self.ai_requested = False
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        self.ai_toggle.setText("AI-ретушь готова" if self.ai_requested else "AI-ретушь включена автоматически")
        self.ai_toggle.setEnabled(False)
        self.render()
        self.show_mask = False
        self._set_compare_view(True)
        self.export_button.setEnabled(True)
        self.compare_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        for worker in self.preview_workers:
            worker.cancel()
        self.preview_generation += 1
        generation = self.preview_generation

        cached = self.preview_cache.get(self.current_preview_cache_key)
        if cached is not None:
            # Dict insertion order provides a small, dependency-free LRU cache.
            self.preview_cache.pop(self.current_preview_cache_key)
            self.preview_cache[self.current_preview_cache_key] = cached
            mask, ai_result, boxes = cached
            self.preview_mask = mask
            self.preview_ai = ai_result
            self.preview_boxes = list(boxes)
            self.queue.set_photo_progress(
                str(path), 100 if ai_result is not None else -1,
                "Готово" if ai_result is not None else "",
            )
            self.ai_requested = self.preview_ai is not None
            self.ai_toggle.setEnabled(bool(np.any(self.preview_mask)))
            self.ai_toggle.setProperty("applied", self.ai_requested)
            self.ai_toggle.style().unpolish(self.ai_toggle)
            self.ai_toggle.style().polish(self.ai_toggle)
            self.ai_toggle.setText("AI-ретушь готова" if self.ai_requested else "AI-ретушь включена автоматически")
            self.compare_button.setEnabled(True)
            self.reset_button.setEnabled(True)
            self.render()
            self.status.clear()
            if self.preview_ai is None and np.any(self.preview_mask):
                self._toggle_ai(True)
            return

        disk_cached = self.session_cache.load(self.current_preview_cache_key)
        if disk_cached is not None:
            disk_mask, disk_ai, disk_boxes = disk_cached
            self.preview_mask = disk_mask
            self.preview_ai = disk_ai
            self.preview_boxes = disk_boxes
            self.preview_cache[self.current_preview_cache_key] = (
                disk_mask, disk_ai, list(disk_boxes),
            )
            self.ai_requested = disk_ai is not None
            self.ai_toggle.setEnabled(bool(np.any(disk_mask)))
            self.ai_toggle.setProperty("applied", self.ai_requested)
            self.ai_toggle.style().unpolish(self.ai_toggle)
            self.ai_toggle.style().polish(self.ai_toggle)
            self.ai_toggle.setText(
                "AI-ретушь готова" if self.ai_requested
                else "AI-ретушь включена автоматически"
            )
            self.compare_button.setEnabled(True)
            self.reset_button.setEnabled(True)
            self.render()
            self.status.clear()
            if disk_ai is None and np.any(disk_mask):
                self._toggle_ai(True)
            else:
                self.queue.set_photo_progress(
                    str(path), 100 if disk_ai is not None else -1,
                    "Готово" if disk_ai is not None else "",
                )
            return

        self.status.setText(
            f"Анализ фото… {width:,} × {height:,} • {width * height / 1_000_000:.1f} Мп"
        )
        # Never overlap face parsing with ABPN inference. The old AI
        # worker owns large image/mask arrays until it exits; queue only the
        # newest selected photo and start its analysis after QThread.finished.
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.pending_preview = (self.preview_original, generation)
            return
        # Keep at most one face-analysis worker alive. Rapid photo switching
        # replaces the pending request instead of creating more model sessions.
        if any(worker.isRunning() for worker in self.preview_workers):
            self.pending_preview = (self.preview_original, generation)
        else:
            self._start_preview_worker(self.preview_original, generation)

    def _start_preview_worker(self, image: np.ndarray, generation: int) -> None:
        worker = PreviewWorker(image, generation)
        self.preview_worker = worker
        self.preview_workers.append(worker)
        worker.completed.connect(self._preview_ready)
        worker.failed.connect(self._preview_failed)
        worker.finished.connect(self._cleanup_preview_workers)
        worker.start()

    def _preview_ready(
        self, generation: int, mask: np.ndarray,
        boxes: list[tuple[float, float, float, float]],
    ) -> None:
        if generation != self.preview_generation:
            return
        self.preview_mask = mask
        self.preview_boxes = boxes
        self._cache_preview_state()
        if self.current_preview_cache_key is not None:
            self.session_cache.save(
                self.current_preview_cache_key, self.preview_mask, None,
                self.preview_boxes,
            )
        self.ai_toggle.setEnabled(bool(np.any(mask)))
        self.ai_toggle.setText("AI-ретушь включена автоматически")
        self.compare_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        self.render()
        if np.any(mask):
            self.status.clear()
            self._toggle_ai(True)
        else:
            self.status.clear()

    def _preview_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            # Color grading is independent from face analysis and remains usable.
            self.render()
            self.ai_toggle.setEnabled(False)
            self.status.setText(f"Анализ лица недоступен • LUT работает независимо: {message}")

    def _cleanup_preview_workers(self) -> None:
        self.preview_workers = [worker for worker in self.preview_workers if worker.isRunning()]
        if not self.preview_workers and self.pending_preview is not None:
            image, generation = self.pending_preview
            if (
                generation == self.preview_generation
                and self.worker is None
                and self.export_worker is None
            ):
                self.pending_preview = None
                self._start_preview_worker(image, generation)

    def _quiesce_preview_workers(self) -> None:
        """Stop preview-side work before starting a full-resolution job."""
        for worker in self.preview_workers:
            worker.cancel()
        for worker in self.preview_workers:
            if worker.isRunning():
                worker.wait()
        self.preview_workers = [worker for worker in self.preview_workers if worker.isRunning()]
        self.pending_ai_generation = None
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.ai_worker.wait()
        self.pending_preview = None

    def _resume_current_preview(self) -> None:
        if self.worker is not None or self.export_worker is not None:
            return
        if self.preview_original is None:
            return
        if self.preview_mask is None and not self.preview_workers:
            self.pending_preview = (self.preview_original, self.preview_generation)
            self._cleanup_preview_workers()
        elif (
            self.preview_mask is not None
            and self.preview_ai is None
            and self.preview_boxes
            and self.ai_toggle.isChecked()
        ):
            self._toggle_ai(True)

    def _update_run_state(self) -> None:
        selected_count = self._checked_photo_count()
        self.run_button.setText(f"Экспорт отмеченных ({selected_count})")
        self.run_button.setEnabled(
            selected_count > 0 and self.output_dir is not None
            and self.worker is None and self.export_worker is None
        )

    def run_batch(self, ai_for_files: set[str] | None = None) -> None:
        selected_files = self._checked_photo_paths()
        if (
            not selected_files
            or self.output_dir is None
            or self.worker is not None
            or self.export_worker is not None
        ):
            return
        selected_dir = QFileDialog.getExistingDirectory(
            self, "Выберите папку для экспорта всех фото", str(self.output_dir or Path.home())
        )
        if not selected_dir:
            return
        self.output_dir = Path(selected_dir)
        self.settings.setValue("export_directory", str(self.output_dir))
        self.settings.sync()
        self._save_current_photo_settings()
        self._quiesce_preview_workers()
        self._set_busy(True)
        photo_lut_settings = {}
        photo_tone_settings = {}
        photo_detail_settings = {}
        batch_photo_strengths = dict(self.photo_strengths)
        batch_ai_enabled_paths = set(self.ai_enabled_paths) | (ai_for_files or set())
        for path in selected_files:
            saved = self._get_photo_settings(path)
            if bool(saved.get("retouch_enabled", False)):
                batch_ai_enabled_paths.add(str(path.resolve()))
            else:
                batch_ai_enabled_paths.discard(str(path.resolve()))
            photo_lut_settings[str(path.resolve())] = (
                saved.get("lut_id"), int(saved.get("lut_strength", 0)),
                str(saved.get("lut_mode", "normal")),
            )
            photo_tone_settings[str(path.resolve())] = (
                int(saved.get("temperature", 0)), int(saved.get("tint", 0))
            )
            photo_detail_settings[str(path.resolve())] = (
                int(saved.get("noise_luminance", 0)), int(saved.get("noise_color", 0)),
                int(saved.get("sharpen_amount", 0)), int(saved.get("face_temperature", 0)),
            )
            batch_photo_strengths.setdefault(
                str(path.resolve()), int(saved.get("retouch_strength", 65))
            )
        self.worker = BatchWorker(
            selected_files, self.output_dir, batch_photo_strengths,
            batch_ai_enabled_paths, self.preset_combo.currentData(),
            self.lut_strength.value(), self.lut_mode_combo.currentData() or "normal",
            photo_lut_settings, photo_tone_settings, photo_detail_settings,
        )
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(0)
        self.export_progress.setFormat("Экспорт всех фото • %v/%m")
        self.export_progress.show()
        self.worker.progress.connect(self._batch_progress)
        self.worker.photo_progress.connect(self._batch_photo_progress)
        self.worker.finished_ok.connect(self._batch_finished)
        self.worker.finished.connect(self._batch_worker_finished)
        self.worker.start()

    def _batch_progress(self, done: int, total: int, filename: str) -> None:
        self.export_progress.setRange(0, 1000)
        self.export_progress.setValue(round(done / max(1, total) * 1000))
        self.export_progress.setFormat(f"Экспорт всех фото • {done}/{total} • %p%")
        self.status.setText(f"Пакетная обработка: {done}/{total} • {filename}")

    def _batch_photo_progress(self, filename: str, value: int, status: str) -> None:
        self.queue.set_photo_progress(filename, value, status)
        if value >= 0 and self.batch_files:
            current = next(
                (index for index, path in enumerate(self.batch_files)
                 if str(path) == filename),
                -1,
            )
            if current >= 0:
                fraction = (current + min(100, value) / 100.0) / len(self.batch_files)
                self.export_progress.setValue(round(fraction * 1000))
                self.export_progress.setFormat(
                    f"Экспорт всех фото • {current + 1}/{len(self.batch_files)} • {status}"
                )

    def _batch_finished(self, succeeded: int, failed: int, state: str) -> None:
        if state == "completed":
            self.export_progress.setValue(self.export_progress.maximum())
        self.export_progress.setFormat(f"Экспорт {state} • успешно {succeeded}, ошибок {failed}")
        self.status.setText(
            f"Пакет {state}: успешно {succeeded}, ошибок {failed} • {self.output_dir}"
        )

    def _batch_worker_finished(self) -> None:
        self.export_progress.hide()
        self.worker = None
        self._set_busy(False)
        self._resume_current_preview()

    def _set_busy(self, busy: bool) -> None:
        for button in (
            self.open_button, self.export_button,
        ):
            button.setEnabled(not busy)
        self.queue.setEnabled(not busy)
        self.preset_combo.setEnabled(not busy and self.original is not None)
        self.lut_strength.setEnabled(not busy and self.original is not None)
        self.lut_mode_combo.setEnabled(not busy and self.original is not None)
        self.run_button.setEnabled(
            not busy and self._checked_photo_count() > 0 and self.output_dir is not None
        )

    def open_image(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Открыть фото", "", RASTER_FILTER
        )
        if not filenames:
            return
        new_paths: list[Path] = []
        for filename in filenames:
            path = Path(filename)
            existing = next(
                (index for index, queued in enumerate(self.batch_files)
                 if queued.resolve() == path.resolve()),
                -1,
            )
            if existing >= 0:
                self.queue.setCurrentRow(existing)
            else:
                new_paths.append(path)
        if new_paths:
            self._add_batch_paths(new_paths)

    def keyPressEvent(self, event: object) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.queue.count():
            row = self.queue.currentRow()
            row = max(row, 0)
            delta = -1 if event.key() == Qt.Key.Key_Left else 1
            self.queue.setCurrentRow(max(0, min(self.queue.count() - 1, row + delta)))
            event.accept()
            return
        super().keyPressEvent(event)

    def _run_ai_action(self) -> None:
        # Queue the same per-photo retouch recipe for both preview and full-resolution export.
        self._toggle_ai(True)

    def _toggle_ai(self, enabled: bool = True) -> None:
        if self.preview_original is None or self.preview_mask is None:
            self.status.setText("Дождитесь анализа фотографии.")
            return
        if not self.preview_boxes or not np.any(self.preview_mask):
            self.status.setText("Лицо не обнаружено • LUT можно применять без AI-ретуши")
            return
        self.ai_requested = True
        self.ai_toggle.setProperty("applied", False)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        if self.image_path is not None:
            self.ai_enabled_paths.add(str(self.image_path.resolve()))
        self.ai_toggle.setEnabled(False)
        if self.ai_worker is not None and self.ai_worker.isRunning():
            if self.ai_worker.generation != self.preview_generation:
                self.pending_ai_generation = self.preview_generation
            return
        if self.image_path is not None:
            self.queue.set_photo_progress(str(self.image_path), 0, "AI-ретушь")
        self.ai_worker = ABPNPreviewWorker(
            self.preview_original, self.preview_mask, self.preview_boxes, self.preview_generation
        )
        self.ai_worker.progress.connect(self._ai_progress_update)
        self.ai_worker.completed.connect(self._ai_preview_ready)
        self.ai_worker.failed.connect(self._ai_preview_failed)
        self.ai_worker.finished.connect(self._ai_worker_finished)
        self.ai_worker.start()

    def _ai_worker_finished(self) -> None:
        # QThread.finished is emitted after run() has returned. Drop the
        # finished worker reference so its Python wrapper cannot retain arrays.
        self.ai_worker = None
        pending_generation = self.pending_ai_generation
        self.pending_ai_generation = None
        if self.pending_preview is not None:
            self._cleanup_preview_workers()
            return
        # A queued run exists only when the user explicitly pressed the
        # AI button for the newly selected photo while the previous job ran.
        if (
            pending_generation == self.preview_generation
            and self.preview_mask is not None
            and self.preview_ai is None
        ):
            self._toggle_ai(True)

    def _ai_progress_update(self, generation: int, value: int, maximum: int) -> None:
        if generation != self.preview_generation:
            return
        if self.image_path is not None:
            self.queue.set_photo_progress(
                str(self.image_path), round(value / maximum * 100) if maximum else 0,
                f"AI-ретушь • {value}%",
            )

    def _ai_preview_ready(self, generation: int, result: np.ndarray) -> None:
        if generation != self.preview_generation:
            return
        self.preview_ai = result
        self.ai_requested = True
        self.ai_toggle.setEnabled(True)
        self.ai_toggle.setText("AI-ретушь готова")
        self.ai_toggle.setProperty("applied", True)
        self.ai_toggle.style().unpolish(self.ai_toggle)
        self.ai_toggle.style().polish(self.ai_toggle)
        self._save_current_photo_settings()
        if self.image_path is not None:
            self.queue.set_photo_progress(str(self.image_path), 100, "Готово")
        self._cache_preview_state()
        if self.current_preview_cache_key is not None:
            self.session_cache.save(
                self.current_preview_cache_key, self.preview_mask,
                self.preview_ai, self.preview_boxes,
            )
        self.preview.processed_border = True
        self.preview.update()
        self.render()
        # Show the completed retouch immediately and sync the До/После toggle.
        self._set_compare_view(False)
        diagnostics = runtime_diagnostics()
        self.status.setText("AI • ABPN LiteRT • обработка завершена")
        self.status.setToolTip(
            "ONNX-провайдеры (для BiSeNet): "
            + ", ".join(diagnostics["available_providers"])
            + "\
Память процесса (МБ): "
            + str(diagnostics["process_memory_mb"] or "недоступно")
            + "\
Последние времена инференса (с): "
            + ", ".join(map(str, diagnostics["recent_inference_seconds"]))
            + ("\
Ошибки DirectML: " + "; ".join(diagnostics["fallback_errors"])
               if diagnostics["fallback_errors"] else "")
        )

    def _ai_preview_failed(self, generation: int, message: str) -> None:
        if generation == self.preview_generation:
            self.ai_requested = False
            self.ai_toggle.setEnabled(bool(self.preview_boxes))
            self.ai_toggle.setText("Повторить AI-ретушь")
            self.ai_toggle.setProperty("applied", False)
            self.ai_toggle.style().unpolish(self.ai_toggle)
            self.ai_toggle.style().polish(self.ai_toggle)
            self._save_current_photo_settings()
            if self.image_path is not None:
                self.queue.set_photo_progress(str(self.image_path), -1, message)
            self.preview.processed_border = False
            self.preview.update()
            self.status.setText(f"AI недоступен: {message}")
            QMessageBox.warning(self, "AI", message)

    def _photo_settings_key(self, path: Path) -> str:
        digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
        return f"photos/{digest}"

    def _get_photo_settings(self, path: Path) -> dict[str, object]:
        value = self.settings.value(self._photo_settings_key(path), {})
        return dict(value) if isinstance(value, dict) else {}

    def _settings_from_controls(self) -> dict[str, object]:
        # Persist a validated, versioned edit recipe rather than an ad-hoc set
        # of widget values. The renderer still consumes the same parameters.
        recipe = EditRecipe(
            retouch_enabled=(
                self.image_path is not None
                and str(self.image_path.resolve()) in self.ai_enabled_paths
            ),
            retouch_strength=self.strength.value(),
            lut_id=self.preset_combo.currentData(),
            lut_strength=self.lut_strength.value(),
            lut_mode=self.lut_mode_combo.currentData() or "normal",
            temperature=self.temperature_slider.value(),
            tint=self.tint_slider.value(),
            face_temperature=self.face_wb_temperature.value(),
            noise_luminance=self.noise_luminance.value(),
            noise_color=self.noise_color.value(),
            sharpen_amount=self.sharpen_amount.value(),
        )
        return recipe.to_dict()

    def _push_undo(self, label: str, snapshots: list[tuple[Path, dict[str, object]]]) -> None:
        if snapshots and not self._restoring_undo:
            self._undo_stack.append((label, snapshots))
            del self._undo_stack[:-50]

    def _save_current_photo_settings(self) -> None:
        if self.image_path is None:
            return
        path_key = str(self.image_path.resolve())
        current = self._settings_from_controls()
        previous = self._last_saved_settings
        if previous is not None and current != previous and not self._restoring_undo:
            self._push_undo("Изменение настроек", [(self.image_path, dict(previous))])
        self.photo_strengths[path_key] = self.strength.value()
        self.settings.setValue(self._photo_settings_key(self.image_path), current)
        self.settings.sync()
        self._last_saved_settings = dict(current)

    def _copy_settings(self) -> None:
        if self.image_path is None:
            return
        self._save_current_photo_settings()
        self._copied_settings = self._settings_from_controls()
        self.paste_settings_button.setEnabled(True)

    def _apply_settings_to_controls(self, saved: dict[str, object]) -> None:
        if self.image_path is not None:
            current_path = str(self.image_path.resolve())
            if bool(saved.get("retouch_enabled", False)):
                self.ai_enabled_paths.add(current_path)
            else:
                self.ai_enabled_paths.discard(current_path)
        for widget, key, default in (
            (self.strength, "retouch_strength", 65),
            (self.lut_strength, "lut_strength", 0),
            (self.temperature_slider, "temperature", 0),
            (self.tint_slider, "tint", 0),
            (self.face_wb_temperature, "face_temperature", 0),
            (self.noise_luminance, "noise_luminance", 0),
            (self.noise_color, "noise_color", 0),
            (self.sharpen_amount, "sharpen_amount", 0),
        ):
            widget.blockSignals(True)
            widget.setValue(int(saved.get(key, default)))
            widget.blockSignals(False)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(max(0, self.preset_combo.findData(saved.get("lut_id"))))
        self.preset_combo.blockSignals(False)
        self.lut_mode_combo.blockSignals(True)
        self.lut_mode_combo.setCurrentIndex(max(0, self.lut_mode_combo.findData(saved.get("lut_mode", "normal"))))
        self.lut_mode_combo.blockSignals(False)
        self.strength_percent.setText(f"{self.strength.value()}%")
        self.lut_strength_percent.setText(f"{self.lut_strength.value()}%")
        self.temperature_percent.setText(f"{self.temperature_slider.value():+d}")
        self.tint_percent.setText(f"{self.tint_slider.value():+d}")
        self.face_wb_percent.setText(f"{self.face_wb_temperature.value():+d}")
        self.noise_luminance_percent.setText(f"{self.noise_luminance.value()}%")
        self.noise_color_percent.setText(f"{self.noise_color.value()}%")
        self.sharpen_percent.setText(f"{self.sharpen_amount.value()}%")

    def _paste_settings(self) -> None:
        if self._copied_settings is None:
            return
        targets = self._checked_photo_paths() or ([self.image_path] if self.image_path is not None else [])
        if not targets:
            return
        snapshots = [(path, self._get_photo_settings(path)) for path in targets]
        self._push_undo("Вставка настроек", snapshots)
        for path in targets:
            saved = self._get_photo_settings(path)
            saved.update(self._copied_settings)
            self.settings.setValue(self._photo_settings_key(path), saved)
        self.settings.sync()
        if self.image_path is not None and any(p.resolve() == self.image_path.resolve() for p in targets):
            self._apply_settings_to_controls(self._copied_settings)
            self._last_saved_settings = dict(self._copied_settings)
            self._schedule_render()

    def _undo_last_action(self) -> None:
        if not self._undo_stack:
            return
        _label, snapshots = self._undo_stack.pop()
        self._restoring_undo = True
        try:
            for path, saved in snapshots:
                self.settings.setValue(self._photo_settings_key(path), saved)
            self.settings.sync()
            if self.image_path is not None:
                current = next((saved for path, saved in snapshots if path.resolve() == self.image_path.resolve()), None)
                if current is not None:
                    self._apply_settings_to_controls(current)
                    self._last_saved_settings = dict(current)
                    self._schedule_render()
        finally:
            self._restoring_undo = False


    def _strength_changed(self, value: int) -> None:
        if self.image_path is not None:
            self.photo_strengths[str(self.image_path.resolve())] = value
        if not self.strength.isSliderDown():
            self._save_current_photo_settings()
        self._schedule_render()

    def _lut_strength_changed(self, value: int) -> None:
        if not self.lut_strength.isSliderDown():
            self._save_current_photo_settings()
        self._schedule_render()

    def _detail_changed(self, *_: object) -> None:
        if not any(control.isSliderDown() for control in (self.noise_luminance, self.noise_color, self.sharpen_amount)):
            self._save_current_photo_settings()
        self._schedule_render()

    def _preset_changed(self, *_: object) -> None:
        self._save_current_photo_settings()
        self._schedule_render()

    def _schedule_render(self, *_: object) -> None:
        self.preview_timer.start()

    def _reload_lut_presets(self, selected_id: str | None = None) -> None:
        current = selected_id if selected_id is not None else self.preset_combo.currentData()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Без LUT", None)
        for group_name, presets in list_lut_groups():
            self.preset_combo.addItem(f"— {group_name} —", None)
            header_index = self.preset_combo.count() - 1
            header_item = self.preset_combo.model().item(header_index)
            if header_item is not None:
                header_item.setEnabled(False)
            for lut_id, lut_name in presets:
                self.preset_combo.addItem(lut_name, lut_id)
        index = self.preset_combo.findData(current)
        self.preset_combo.setCurrentIndex(max(index, 0))
        self.preset_combo.blockSignals(False)

    def import_lut_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Добавить пользовательский LUT", "", "3D LUT (*.cube);;Все файлы (*)")
        if not filename:
            return
        try:
            lut_id = import_lut(filename)
            self._reload_lut_presets(lut_id)
            if self.original is not None:
                self.render()
            self.status.setText("LUT добавлен: " + Path(filename).name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Не удалось добавить LUT", str(exc))

    def render(self, *_: object) -> None:
        if self.preview_original is None:
            return
        # Stage 1: expensive AI compositing. Color controls never invalidate it.
        base_key = (
            id(self.preview_original), id(self.preview_ai),
            id(self.preview_mask), self.strength.value(),
        )
        if self._render_base_cache is None or self._render_base_cache_key != base_key:
            if self.preview_mask is not None and self.preview_ai is not None:
                base = blend_masked_preview(
                    self.preview_original, self.preview_ai, self.preview_mask,
                    self.strength.value(),
                )
            else:
                base = self.preview_original
            self._render_base_cache = base
            self._render_base_cache_key = base_key
            self._render_lut_cache_key = None
            self._render_wb_cache_key = None
            self._render_face_wb_cache_key = None

        # Stage 2: LUT. Temperature and face-temperature changes reuse this.
        preset_id = self.preset_combo.currentData()
        lut_mode = self.lut_mode_combo.currentData() or "normal"
        lut_key = (base_key, preset_id, self.lut_strength.value(), lut_mode)
        if self._render_lut_cache is None or self._render_lut_cache_key != lut_key:
            try:
                self._render_lut_cache = (
                    apply_color_lut(
                        self._render_base_cache, preset_id, self.lut_strength.value(), lut_mode
                    ) if preset_id else self._render_base_cache
                )
                self._render_lut_cache_key = lut_key
                self._render_wb_cache_key = None
                self._render_face_wb_cache_key = None
            except (OSError, RuntimeError, ValueError) as exc:
                self.status.setText(f"Ошибка применения LUT: {exc}")
                self._render_lut_cache = self._render_base_cache
                self._render_lut_cache_key = lut_key

        # Stage 3: global white balance. Face white balance is independent.
        wb_key = (lut_key, self.temperature_slider.value(), self.tint_slider.value())
        if self._render_wb_cache is None or self._render_wb_cache_key != wb_key:
            self._render_wb_cache = apply_white_balance(
                self._render_lut_cache, self.temperature_slider.value(), self.tint_slider.value()
            )
            self._render_wb_cache_key = wb_key
            self._render_face_wb_cache_key = None

        # Stage 4: optional face-only white balance.
        face_key = (wb_key, id(self.preview_mask), self.face_wb_temperature.value())
        if self._render_face_wb_cache is None or self._render_face_wb_cache_key != face_key:
            if self.preview_mask is not None and np.any(self.preview_mask):
                self._render_face_wb_cache = apply_face_white_balance(
                    self._render_wb_cache, self.face_wb_temperature.value(),
                    self.preview_mask, 100,
                )
            else:
                self._render_face_wb_cache = self._render_wb_cache
            self._render_face_wb_cache_key = face_key

        detail_key = (
            face_key, self.noise_luminance.value(), self.noise_color.value(),
            self.sharpen_amount.value(),
        )
        self._current_detail_key = detail_key
        if self._render_detail_cache is not None and self._render_detail_cache_key == detail_key:
            self.preview_result = self._render_detail_cache
        elif not (self.noise_luminance.value() or self.noise_color.value() or self.sharpen_amount.value()):
            self.detail_generation += 1
            self.pending_detail_request = None
            self.preview_result = self._render_face_wb_cache
            self._render_detail_cache = self.preview_result
            self._render_detail_cache_key = detail_key
        else:
            request = (
                self._render_face_wb_cache.copy(), self.noise_luminance.value(),
                self.noise_color.value(), self.sharpen_amount.value(), detail_key,
            )
            if self.detail_worker is not None and self.detail_worker.isRunning():
                if self.detail_worker_key != detail_key:
                    self.pending_detail_request = request
            else:
                self._start_detail_preview(request)
            # Keep interaction responsive with the last completed stage while
            # the full detail pass runs off the GUI thread.
            self.preview_result = self._render_face_wb_cache
        self.preset_combo.setEnabled(True)
        self._show(self.preview_original if self.show_original else self.preview_result)
        if self.preview_mask is not None and not np.any(self.preview_mask):
            self.status.setText("Лицо не обнаружено • LUT работает независимо от ретуши")

    def _start_detail_preview(
        self, request: tuple[np.ndarray, int, int, int, tuple[object, ...]]
    ) -> None:
        image, luminance, color, sharpen, key = request
        self.detail_generation += 1
        generation = self.detail_generation
        worker = DetailPreviewWorker(image, luminance, color, sharpen, generation)
        self.detail_worker = worker
        self.detail_worker_key = key
        worker.completed.connect(self._detail_preview_completed)
        worker.failed.connect(self._detail_preview_failed)
        worker.finished.connect(lambda worker=worker: self._detail_preview_finished(worker))
        worker.start()

    def _detail_preview_completed(
        self, generation: int, result: np.ndarray, _unused: object
    ) -> None:
        if generation != self.detail_generation or self.detail_worker_key != self._current_detail_key:
            return
        self._render_detail_cache = result
        self._render_detail_cache_key = self.detail_worker_key
        self.preview_result = result
        if not self.show_original:
            self._show(result)

    def _detail_preview_failed(self, generation: int, message: str) -> None:
        if generation == self.detail_generation:
            self.status.setText(f"Ошибка детализации: {message}")

    def _detail_preview_finished(self, worker: DetailPreviewWorker) -> None:
        if self.detail_worker is worker:
            self.detail_worker = None
            self.detail_worker_key = None
        worker.deleteLater()
        pending = self.pending_detail_request
        self.pending_detail_request = None
        if pending is not None and pending[4] == self._current_detail_key:
            self._start_detail_preview(pending)

    def _show(self, image: np.ndarray) -> None:
        if image is self._displayed_image and self._displayed_pixmap is not None:
            return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimage = QImage(
            rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(qimage)
        self._displayed_image = image
        self._displayed_pixmap = pixmap
        self.preview.set_image(pixmap)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self.preview._refresh_scaled_pixmap()

    def _set_compare_view(self, show_original: bool) -> None:
        if self.preview_original is None:
            return
        self.show_mask = False
        self.show_original = show_original
        self.compare_button.setText("До" if show_original else "После")
        self.compare_button.setStyleSheet(
            "padding: 5px 4px; font-size: 11px; font-weight: 700; "
            + ("background-color: #555555; color: #ffffff;" if show_original
               else "background-color: #f28c28; color: #171717;")
        )
        image = self.preview_original if show_original else (self.preview_result if self.preview_result is not None else self.preview_original)
        self._show(image)

    def _reset_checked_or_current(self) -> None:
        selected = self._checked_photo_paths()
        targets = selected or ([self.image_path] if self.image_path is not None else [])
        if not targets:
            return
        current = self.image_path.resolve() if self.image_path is not None else None
        self._push_undo("Сброс настроек", [
            (path, self._get_photo_settings(path)) for path in targets
        ])
        for path in targets:
            resolved = path.resolve()
            self.settings.remove(self._photo_settings_key(path))
            self.ai_enabled_paths.discard(str(resolved))
            self.preview_cache.pop(self._preview_cache_key(path), None)
            self.photo_strengths.pop(str(resolved), None)
        self.settings.sync()
        if current is not None and any(path.resolve() == current for path in targets):
            self.strength.blockSignals(True)
            self.strength.setValue(65)
            self.strength.blockSignals(False)
            self.lut_strength.blockSignals(True)
            self.lut_strength.setValue(0)
            self.lut_mode_combo.blockSignals(True)
            self.lut_mode_combo.setCurrentIndex(0)
            self.lut_mode_combo.blockSignals(False)
            self.lut_strength.blockSignals(False)
            self.temperature_slider.blockSignals(True)
            self.temperature_slider.setValue(0)
            self.temperature_slider.blockSignals(False)
            self.tint_slider.blockSignals(True)
            self.tint_slider.setValue(0)
            self.tint_slider.blockSignals(False)
            self.face_wb_temperature.blockSignals(True)
            self.face_wb_temperature.setValue(0)
            self.face_wb_temperature.blockSignals(False)
            for control in (self.noise_luminance, self.noise_color, self.sharpen_amount):
                control.blockSignals(True)
                control.setValue(0)
                control.blockSignals(False)
            self.strength_percent.setText("65%")
            self.noise_luminance_percent.setText("0%")
            self.noise_color_percent.setText("0%")
            self.sharpen_percent.setText("0%")
            self.lut_strength_percent.setText("0%")
            self.temperature_percent.setText("+0")
            self.tint_percent.setText("+0")
            self.face_wb_percent.setText("+0")
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(0)
            self.preset_combo.blockSignals(False)
            self.ai_requested = False
            self.preview_ai = None
            self.ai_toggle.setProperty("applied", False)
            self.ai_toggle.setText("AI-ретушь включена автоматически")
            self.ai_toggle.setEnabled(bool(self.preview_boxes))
            self._cache_preview_state()
            self.render()
            if self.preview_mask is not None and np.any(self.preview_mask):
                self._toggle_ai(True)
        self.status.clear()

    def toggle_compare(self) -> None:
        if self.preview_original is None or self.preview_result is None:
            return
        self.show_mask = False
        self.show_original = not self.show_original
        self._set_compare_view(not self.show_original)
        self._show(self.preview_original if self.show_original else self.preview_result)

    def save_image(self) -> None:
        if self.original is None or self.image_path is None:
            return
        if self.worker is not None or self.export_worker is not None:
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Экспорт фото",
            str(self.image_path.with_name(f"{self.image_path.stem}_AP.jpg")),
            "JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".jpg" if "JPEG" in selected_filter else ".tif"
        elif Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".tif", ".tiff"}:
            filename = str(Path(filename).with_suffix(".jpg" if "JPEG" in selected_filter else ".tif"))

        self._quiesce_preview_workers()
        self.open_button.setEnabled(False)
        self.queue.setEnabled(False)
        self.export_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.strength.setEnabled(False)
        self.lut_strength.setEnabled(False)
        self.ai_toggle.setEnabled(False)
        self.status.setText("Экспорт исходного разрешения в фоновом потоке…")
        self.export_worker = ExportWorker(
            self.original,
            Path(filename),
            self.strength.value(),
            self.preset_combo.currentData(),
            str(self.image_path.resolve()) in self.ai_enabled_paths,
            self.lut_strength.value(),
            self.temperature_slider.value(),
            self.lut_mode_combo.currentData() or "normal",
            self.tint_slider.value(),
            self.noise_luminance.value(),
            self.noise_color.value(),
            self.sharpen_amount.value(),
            self.face_wb_temperature.value(),
        )
        self.export_progress.setValue(0)
        self.export_progress.setFormat("%p% • подготовка")
        self.export_progress.show()
        self.export_worker.progress.connect(self._single_export_progress)
        self.export_worker.finished_ok.connect(self._export_succeeded)
        self.export_worker.failed.connect(self._export_failed)
        self.export_worker.finished.connect(self._export_worker_finished)
        self.export_worker.start()

    def _single_export_progress(self, value: int, message: str) -> None:
        self.export_progress.setValue(value)
        self.export_progress.setFormat(f"%p% • {message}")

    def _export_worker_finished(self) -> None:
        self.export_progress.hide()
        self.export_worker = None
        self._finish_export_ui()
        self._resume_current_preview()

    def _finish_export_ui(self) -> None:
        self.open_button.setEnabled(True)
        self.queue.setEnabled(True)
        self.export_button.setEnabled(self.original is not None)
        self.preset_combo.setEnabled(self.original is not None)
        self.strength.setEnabled(True)
        self.ai_toggle.setEnabled(bool(self.preview_boxes))
        self.lut_strength.setEnabled(True)
        self.lut_mode_combo.setEnabled(self.original is not None)
        self._update_run_state()

    def _export_succeeded(self, message: str) -> None:
        self.status.setText(message)

    def _export_failed(self, message: str) -> None:
        self.export_progress.setFormat("Ошибка экспорта")
        self.status.setText(f"Ошибка экспорта: {message}")
        QMessageBox.warning(self, "Auto-Portraits", message)

    def _setup_tray_icon(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        icon = _application_icon()
        if icon.isNull():
            return
        self.tray_icon = QSystemTrayIcon(icon, self)
        self.tray_icon.setToolTip("Auto-Portraits")
        menu = QMenu(self)
        open_action = QAction("Открыть Auto-Portraits", self)
        open_action.triggered.connect(self.showNormal)
        open_action.triggered.connect(self.raise_)
        open_action.triggered.connect(self.activateWindow)
        exit_action = QAction("Выход", self)
        exit_action.triggered.connect(QApplication.quit)
        menu.addAction(open_action)
        menu.addSeparator()
        menu.addAction(exit_action)
        self.tray_icon.setContextMenu(menu)
        self.tray_icon.activated.connect(self._tray_activated)
        self.tray_icon.show()

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        self._quiesce_preview_workers()
        for worker in self.thumbnail_workers:
            if worker.isRunning():
                worker.wait()
        for worker in self.image_load_workers:
            if worker.isRunning():
                worker.wait()
        if self.adjacent_preview_worker is not None and self.adjacent_preview_worker.isRunning():
            self.adjacent_preview_worker.wait()
        if self.export_worker is not None and self.export_worker.isRunning():
            self.export_worker.wait()
        if self.ai_worker is not None and self.ai_worker.isRunning():
            self.ai_worker.wait()
        model_worker = getattr(self, "model_worker", None)
        if model_worker is not None and model_worker.isRunning():
            model_worker.wait()
        self.session_cache.close()
        event.accept()


def _face_runtime_self_test() -> int:
    """Load the downloaded face model and run a synthetic, photo-free inference probe."""
    report = Path(
        os.environ.get(
            "HUMANPRO_SELF_TEST_REPORT",
            str(Path.cwd() / "humanpro-face-runtime-selftest.txt"),
        )
    )
    masker = None
    try:
        model_path = download_asset("face_landmarker")
        masker = FaceMasker(model_path, download_asset("face_parsing"))
        probe = np.zeros((96, 96, 3), dtype=np.uint8)
        mask = masker.mask(probe)
        parsed = masker.parser.predict_labels(probe)
        if parsed.shape != probe.shape[:2] or parsed.dtype != np.uint8:
            raise RuntimeError(f"Unexpected BiSeNet output: {parsed.shape}, {parsed.dtype}")
        if mask.shape != probe.shape[:2] or mask.dtype != np.uint8:
            raise RuntimeError(
                f"Unexpected face-mask output: shape={mask.shape}, dtype={mask.dtype}"
            )
        report.write_text(
            f"OK\
model={model_path}\
probe={mask.shape[1]}x{mask.shape[0]}",
            encoding="utf-8",
        )
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        report.write_text(
            f"FAILED\
{type(exc).__name__}: {exc}",
            encoding="utf-8",
        )
        return 21
    finally:
        if masker is not None:
            masker.close()


def _abpn_runtime_self_test() -> int:
    """Load both pinned ABPN graphs and run a real synthetic inference pass."""
    report = Path(
        os.environ.get(
            "HUMANPRO_ABPN_SELF_TEST_REPORT",
            str(Path.cwd() / "humanpro-abpn-runtime-selftest.json"),
        )
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    engine = None
    try:
        engine = get_abpn_engine()
        probe = np.full((160, 160, 3), 112, dtype=np.uint8)
        mask = np.full((160, 160), 255, dtype=np.uint8)
        output = engine.retouch(probe, mask, [(20, 15, 140, 145)], strength=0.6)
        if output.shape != probe.shape or output.dtype != np.uint8:
            raise RuntimeError(f"Unexpected ABPN output: {output.shape}/{output.dtype}")
        if not np.isfinite(output).all():
            raise RuntimeError("ABPN output contains NaN/Inf")
        payload = {
            "status": "OK",
            "output_shape": list(output.shape),
            "output_dtype": str(output.dtype),
            "models": engine.model_abi(),
        }
        report.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        payload = {
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if engine is not None:
            try:
                payload["models"] = engine.model_abi()
            except (RuntimeError, OSError, ValueError, TypeError):
                payload["models"] = None
        report.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return 22


def main() -> int:
    if "--self-test-face-runtime" in sys.argv[1:]:
        return _face_runtime_self_test()
    if "--self-test-abpn-runtime" in sys.argv[1:]:
        return _abpn_runtime_self_test()

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName("AP")
    app.setApplicationDisplayName("Auto-Portraits")
    app.setOrganizationName("AP")

    window = HumanProWindow()
    window.show()

    class StartupModelWorker(QThread):
        progress = Signal(str, int, int)
        completed = Signal()
        failed = Signal(str)

        def run(self) -> None:
            try:
                ensure_required_models(
                    progress=lambda asset_id, done, total: self.progress.emit(asset_id, done, total)
                )
                self.completed.emit()
            except (OSError, RuntimeError, ValueError) as exc:
                self.failed.emit(f"{type(exc).__name__}: {exc}")

    model_names = {
        "face_landmarker": "Face Landmarker",
        "face_parsing": "BiSeNet Face Parsing",
        "abpn_smooth": "ABPN Skin Smoothing",
        "abpn_blemish": "ABPN Blemish Detection",
    }
    window.status.setText("Подготовка AI-моделей в фоновом режиме. Остальные функции уже доступны.")
    window.model_worker = StartupModelWorker(window)
    def show_model_progress(asset_id: str, done: int, total: int) -> None:
        amount = f"{done / 1024 / 1024:.1f} МБ"
        if total:
            amount += f" / {total / 1024 / 1024:.1f} МБ"
        window.status.setText(f"Загрузка {model_names.get(asset_id, asset_id)}: {amount}")
    def models_ready() -> None:
        window.status.setText("AI-модели готовы. Можно использовать AI-ретушь.")
    def models_failed(message: str) -> None:
        window.status.setText(f"Не удалось загрузить AI-модели: {message}. Повторная попытка будет при запуске AI-функции.")
        QMessageBox.warning(
            window, "AI-модели не загружены",
            f"Основная программа продолжает работать, но AI-ретушь пока недоступна.\\n\\n{message}\\n\\n"
            "Проверьте подключение к интернету. При следующем запуске или обращении к AI загрузка повторится.",
        )
    window.model_worker.progress.connect(show_model_progress)
    window.model_worker.completed.connect(models_ready)
    window.model_worker.failed.connect(models_failed)
    window.model_worker.start()
    return app.exec()

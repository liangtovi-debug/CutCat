"""Visual Live-Thumbnail 3D LUT Browser Gallery."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .color import apply_lut, load_cube
from .i18n import tr


def _capture_clip_thumb_rgb(window, clip, size: tuple[int, int] = (176, 100)) -> np.ndarray:
    media = next((m for m in window.project.media if m.id == clip.media_id), None)
    w, h = size
    if media is not None and media.has_video and Path(media.path).is_file():
        cap = cv2.VideoCapture(str(media.path))
        try:
            if cap.isOpened():
                local_f = max(0, min(clip.duration - 1, int(window.timeline.playhead) - clip.start))
                fps_proj = max(1.0, float(window.project.fps))
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps_proj)
                src_idx = max(0, int(round(((float(clip.source_in) + local_f * float(clip.speed)) / fps_proj) * src_fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    return (rgb.astype(np.float32) / 255.0)
        finally:
            cap.release()
    # Clean synthetic color gradient fallback when offline/headless
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([xx / max(1, w - 1), yy / max(1, h - 1), 1.0 - xx / max(1, w - 1)], axis=-1).astype(np.float32)


def _discover_available_luts(window) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = [(tr('No LUT (Original)'), '')]
    seen: set[str] = {''}
    combo = getattr(window, 'lut_library_choice', None)
    if combo is not None:
        for idx in range(combo.count()):
            p = str(combo.itemData(idx) or '')
            if p and p not in seen and Path(p).is_file():
                seen.add(p)
                found.append((combo.itemText(idx), p))
    # Also scan bundled assets/luts folder
    lut_dir = Path(__file__).resolve().parent / 'assets' / 'luts'
    if lut_dir.is_dir():
        for cube in sorted(lut_dir.glob('*.cube')):
            ps = str(cube)
            if ps not in seen:
                seen.add(ps)
                found.append((cube.stem, ps))
    return found


class LutGalleryDialog(QDialog):
    """Visual thumbnail preview gallery rendering the current frame through every local .cube 3D LUT."""

    def __init__(self, window, clip_id: str):
        super().__init__(window)
        self._window = window
        self._clip_id = clip_id
        self.setWindowTitle(tr('Visual 3D LUT Thumbnail Gallery'))
        self.resize(780, 560)

        clip = next((c for c in window.project.clips if c.id == clip_id), None)
        if clip is None:
            raise ValueError('Unknown clip')
        self._base_rgb = _capture_clip_thumb_rgb(window, clip)
        self._selected_lut = str(clip.grade.lut_path or '')

        root = QVBoxLayout(self)
        root.setSpacing(8)
        info = QLabel(tr('Live preview of the current clip frame rendered through every bundled and imported 3D .cube LUT. Double-click any look to apply immediately.'))
        info.setWordWrap(True)
        info.setStyleSheet('color: #A4ACC4; font-size: 9pt;')
        root.addWidget(info)

        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid.setMovement(QListWidget.Movement.Static)
        self.grid.setIconSize(QSize(176, 100))
        self.grid.setGridSize(QSize(196, 134))
        self.grid.setSpacing(8)
        self.grid.setStyleSheet('QListWidget { background: #0E1018; border: 1px solid #252A3C; border-radius: 8px; }')
        self.grid.itemDoubleClicked.connect(lambda *_: self._apply_selected())
        root.addWidget(self.grid, 1)

        bottom = QHBoxLayout()
        bottom.addWidget(QLabel(tr('LUT strength')))
        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(0.0, 1.0)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setValue(float(clip.grade.lut_strength))
        bottom.addWidget(self.strength_spin)
        bottom.addStretch(1)
        self.apply_btn = QPushButton(tr('Apply Selected LUT'))
        self.apply_btn.clicked.connect(self._apply_selected)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.reject)
        bottom.addWidget(self.apply_btn)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

        self._populate()

    def _populate(self):
        self.grid.clear()
        for label, lut_path in _discover_available_luts(self._window):
            rgb = self._base_rgb
            if lut_path:
                try:
                    cube = load_cube(lut_path)
                    rgb = np.clip(apply_lut(rgb, cube), 0.0, 1.0)
                except Exception:
                    continue
            u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
            h, w, _ = u8.shape
            img = QImage(u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(img)
            icon = QIcon()
            icon.addPixmap(pix, QIcon.Mode.Normal)
            icon.addPixmap(pix, QIcon.Mode.Selected)
            item = QListWidgetItem(icon, label)
            item.setData(Qt.ItemDataRole.UserRole, lut_path)
            self.grid.addItem(item)
            if lut_path == self._selected_lut:
                self.grid.setCurrentItem(item)

    def _apply_selected(self):
        item = self.grid.currentItem()
        if item is None:
            return
        lut_path = str(item.data(Qt.ItemDataRole.UserRole) or '')
        clip = next((c for c in self._window.project.clips if c.id == self._clip_id), None)
        if clip is None:
            return
        new_grade = deepcopy(clip.grade)
        new_grade.enabled = True
        new_grade.lut_path = lut_path
        new_grade.lut_strength = float(self.strength_spin.value())
        res = self._window.edit(lambda: self._window.editor.update_clip(self._clip_id, grade=new_grade))
        if res is not None:
            self._window.statusBar().showMessage(tr('Applied 3D LUT from Visual Gallery (single Undo).'), 4000)
            self.accept()


def open_lut_gallery_dialog(window):
    clip = window.selected_clip()
    if clip is None or not window.project.is_video_track(clip.track):
        QMessageBox.information(window, tr('Visual 3D LUT Thumbnail Gallery'), tr('Select a video clip on the timeline first.'))
        return
    dlg = LutGalleryDialog(window, clip.id)
    dlg.exec()

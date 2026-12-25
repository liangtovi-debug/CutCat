"""DaVinci Resolve-style Project Manager dialog and top-bar Home button mixin."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Callable

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QIcon, QImage, QKeySequence, QLinearGradient, QPainter,
    QPainterPath, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .i18n import tr, tr_error
from .project_manager import (
    ProjectLibraryEntry,
    ProjectLibraryStore,
    default_project_library_config_dir,
)
from .project_specs import (
    PROJECT_ASPECT_RATIOS,
    PROJECT_FRAME_RATES,
    PROJECT_RESOLUTION_TIERS,
    format_fps_short,
    infer_aspect_label,
    infer_fps_key,
    infer_resolution_key,
    resolve_project_dimensions,
    resolve_project_fps,
)


PROJECT_FORMAT_PRESETS: tuple[tuple[str, int, int, int, int], ...] = (
    ('16:9 · 1920×1080 · 30 fps', 1920, 1080, 30, 1),
    ('9:16 · 1080×1920 · 30 fps', 1080, 1920, 30, 1),
    ('16:9 · 1280×720 · 30 fps', 1280, 720, 30, 1),
    ('16:9 · 3840×2160 (4K) · 30 fps', 3840, 2160, 30, 1),
    ('16:9 · 3840×2160 (4K) · 60 fps', 3840, 2160, 60, 1),
    ('1:1 · 1080×1080 · 30 fps', 1080, 1080, 30, 1),
    ('16:9 · 1920×1080 · 24 fps', 1920, 1080, 24, 1),
)

_ASSETS_DIR = Path(__file__).resolve().parent / 'assets'

_PM_STYLE = """
QDialog#projectManagerDialog {
    background: #090A0E;
    color: #ECEEF5;
}
QFrame#pmHeader {
    background: #0D0F15;
    border-bottom: 1px solid #1E222E;
}
QFrame#pmSidebar {
    background: #0C0E14;
    border-right: 1px solid #1C202B;
}
QFrame#pmFooter {
    background: #0D0F15;
    border-top: 1px solid #1E222E;
}
QLabel#pmTitle {
    color: #F4F6FB;
    font-size: 13pt;
    font-weight: 700;
    background: transparent;
}
QLabel#pmSubBadge {
    color: #9DA4BC;
    background: #151822;
    border: 1px solid #242938;
    border-radius: 9px;
    padding: 2px 10px;
    font-size: 8.5pt;
}
QLabel#pmSectionLabel {
    color: #747A91;
    font-size: 8pt;
    font-weight: 600;
    padding: 4px 6px 2px 6px;
    background: transparent;
}
QPushButton#pmNavBtn {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 7px 10px;
    color: #9DA4BC;
    text-align: left;
    font-size: 9pt;
}
QPushButton#pmNavBtn:hover {
    background: #161922;
    color: #FFFFFF;
}
QPushButton#pmNavBtn:checked {
    background: #1B1830;
    border: 1px solid #7C5CFF;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#pmTemplateBtn {
    background: #141720;
    border: 1px solid #222634;
    border-radius: 7px;
    padding: 5px 8px;
    color: #C7CEE2;
    text-align: left;
    font-size: 8.3pt;
}
QPushButton#pmTemplateBtn:hover {
    background: #1C202C;
    border-color: #3E465E;
    color: #FFFFFF;
}
QLineEdit#pmSearch {
    background: #151822;
    border: 1px solid #242938;
    border-radius: 8px;
    padding: 5px 10px;
    color: #ECEEF5;
    min-height: 26px;
}
QLineEdit#pmSearch:focus {
    border-color: #7C5CFF;
}
QComboBox#pmSort {
    background: #151822;
    border: 1px solid #242938;
    border-radius: 8px;
    padding: 4px 24px 4px 10px;
    color: #E4E7F2;
    min-height: 26px;
}
QComboBox#pmSort:hover {
    border-color: #3E465E;
}
QComboBox#pmSort::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid #222634;
}
QComboBox#pmSort QAbstractItemView {
    background: #141720;
    border: 1px solid #282E3F;
    color: #ECEEF5;
    selection-background-color: #7C5CFF;
}
QPushButton#pmPrimaryBtn {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 14px;
    min-height: 26px;
}
QPushButton#pmPrimaryBtn:hover {
    background: #8B6FFF;
}
QPushButton#pmPrimaryBtn:disabled {
    background: #23203A;
    border-color: #353059;
    color: #787299;
}
QPushButton#pmSecondaryBtn {
    background: #161922;
    border: 1px solid #252A38;
    border-radius: 8px;
    color: #DCE0EE;
    padding: 6px 12px;
    min-height: 26px;
}
QPushButton#pmSecondaryBtn:hover {
    background: #1E2230;
    border-color: #3E465E;
    color: #FFFFFF;
}
QPushButton#pmSecondaryBtn:checked {
    background: #221D3B;
    border-color: #7C5CFF;
    color: #FFFFFF;
}
QPushButton#pmSecondaryBtn:disabled {
    background: #12141B;
    border-color: #1E222E;
    color: #5C6278;
}
QPushButton#pmDangerBtn {
    background: #22151B;
    border: 1px solid #4D2838;
    border-radius: 8px;
    color: #F2B5C6;
    padding: 6px 11px;
    min-height: 26px;
}
QPushButton#pmDangerBtn:hover {
    background: #361B28;
    border-color: #913F62;
    color: #FFFFFF;
}
QPushButton#pmDangerBtn:disabled {
    background: #12141B;
    border-color: #1E222E;
    color: #5C6278;
}
QScrollArea#pmGridScroll {
    background: #090A0E;
    border: 0;
}
QTreeWidget#pmListTree {
    background: #0D0F15;
    alternate-background-color: #12151E;
    border: 1px solid #1E222E;
    border-radius: 10px;
    color: #E4E7F2;
    outline: 0;
}
QTreeWidget#pmListTree::item {
    padding: 6px 4px;
}
QTreeWidget#pmListTree::item:selected {
    background: #221D3B;
    color: #FFFFFF;
}
QHeaderView::section {
    background: #141720;
    color: #8E94AA;
    border: 0;
    border-bottom: 1px solid #222634;
    padding: 6px 8px;
    font-weight: 600;
}
"""


class _ThumbPreviewWidget(QWidget):
    """DaVinci Resolve-style visual thumbnail card artwork with resolution pill & star toggle."""

    starClicked = Signal()

    def __init__(self, entry: ProjectLibraryEntry, parent=None):
        super().__init__(parent)
        self.entry = entry
        self._pixmap = QPixmap()
        if entry.thumbnail_path and Path(entry.thumbnail_path).is_file():
            img = QImage(entry.thumbnail_path)
            if not img.isNull():
                self._pixmap = QPixmap.fromImage(img)
        self.setFixedHeight(118)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._star_rect = QRect()

    def _compute_star_rect(self) -> QRect:
        return QRect(self.width() - 30, 6, 24, 24)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._compute_star_rect().contains(event.pos()):
            self.starClicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 8.0, 8.0)
        p.setClipPath(clip)

        # Studio 2.0 neutral obsidian backdrop gradient
        bg = QLinearGradient(0, 0, self.width(), self.height())
        bg.setColorAt(0.0, QColor('#151822'))
        bg.setColorAt(1.0, QColor('#0B0D12'))
        p.fillRect(rect, bg)

        if not self._pixmap.isNull():
            pw, ph = max(1, self._pixmap.width()), max(1, self._pixmap.height())
            rw, rh = max(1.0, rect.width()), max(1.0, rect.height())
            scale = min(rw / pw, rh / ph)
            dw, dh = pw * scale, ph * scale
            target = QRectF((rw - dw) / 2.0, (rh - dh) / 2.0, dw, dh)
            p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        else:
            # Sleek DaVinci-style aspect-ratio frame preview when no frame thumbnail yet
            aspect = float(max(1, self.entry.width)) / float(max(1, self.entry.height))
            max_h = rect.height() - 34.0
            max_w = rect.width() - 40.0
            if aspect >= 1.0:
                fw = min(max_w, max_h * aspect)
                fh = fw / aspect
            else:
                fh = max_h
                fw = min(max_w, fh * aspect)
            frame_rect = QRectF((rect.width() - fw) / 2.0, (rect.height() - fh) / 2.0 + 4.0, fw, fh)
            p.setBrush(QColor(28, 25, 48, 220))
            p.setPen(QPen(QColor('#594996'), 1.2))
            p.drawRoundedRect(frame_rect, 4.0, 4.0)
            p.setPen(QPen(QColor(154, 128, 255, 60), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(frame_rect.left(), frame_rect.center().y(), frame_rect.right(), frame_rect.center().y())
            p.drawLine(frame_rect.center().x(), frame_rect.top(), frame_rect.center().x(), frame_rect.bottom())
            p.setPen(QColor('#cabaff'))
            f = QFont(self.font())
            f.setPointSizeF(9.0)
            f.setBold(True)
            p.setFont(f)
            p.drawText(frame_rect, Qt.AlignmentFlag.AlignCenter, self.entry.aspect_label)

        # Subtle bottom gradient vignette
        vig = QLinearGradient(0, rect.height() - 34, 0, rect.height())
        vig.setColorAt(0.0, QColor(10, 10, 18, 0))
        vig.setColorAt(1.0, QColor(10, 10, 18, 175))
        p.fillRect(QRectF(0, rect.height() - 34, rect.width(), 34), vig)

        # Top-left resolution / FPS pill
        pill_text = self.entry.resolution_label
        pf = QFont(self.font())
        pf.setPointSizeF(7.6)
        pf.setBold(True)
        p.setFont(pf)
        tw = p.fontMetrics().horizontalAdvance(pill_text) + 12
        pill = QRectF(7, 7, min(tw, rect.width() - 44), 19)
        p.setBrush(QColor(11, 13, 18, 215))
        p.setPen(QPen(QColor(255, 255, 255, 34), 1.0))
        p.drawRoundedRect(pill, 5.0, 5.0)
        p.setPen(QColor('#E4E7F2'))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, pill_text)

        # Top-right favorite star badge
        srect = self._compute_star_rect()
        self._star_rect = srect
        p.setBrush(QColor(16, 15, 28, 200))
        p.setPen(QPen(QColor('#f4c556' if self.entry.starred else '#3f3d5c'), 1.0))
        p.drawEllipse(QRectF(srect))
        sf = QFont(self.font())
        sf.setPointSizeF(10.5)
        p.setFont(sf)
        p.setPen(QColor('#f6cb5a' if self.entry.starred else '#8c88a8'))
        p.drawText(srect, Qt.AlignmentFlag.AlignCenter, '★' if self.entry.starred else '☆')


class ProjectCardWidget(QFrame):
    """DaVinci Resolve-style clickable project card."""

    clicked = Signal(str)
    doubleClicked = Signal(str)
    starToggled = Signal(str)
    contextRequested = Signal(str, QPoint)

    def __init__(self, entry: ProjectLibraryEntry, selected: bool = False, parent=None):
        super().__init__(parent)
        self.entry = entry
        self._selected = selected
        self.setObjectName('pmProjectCard')
        self.setFixedSize(222, 186)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(7, 7, 7, 8)
        lay.setSpacing(6)

        self.thumb = _ThumbPreviewWidget(entry, self)
        self.thumb.starClicked.connect(lambda: self.starToggled.emit(self.entry.path))
        lay.addWidget(self.thumb)

        self.title_label = QLabel(entry.name)
        self.title_label.setStyleSheet('color: #f3f1fc; font-size: 9.5pt; font-weight: 600; background: transparent;')
        self.title_label.setToolTip(f'{entry.name}\n{entry.path}')
        lay.addWidget(self.title_label)

        meta_text = tr('{clips} clips · {dur} · {date}',
                       clips=entry.clip_count,
                       dur=entry.duration_display,
                       date=entry.updated_display)
        self.meta_label = QLabel(meta_text)
        self.meta_label.setStyleSheet('color: #8f8aad; font-size: 7.8pt; background: transparent;')
        lay.addWidget(self.meta_label)

        self._apply_style()

    def set_selected(self, selected: bool):
        if self._selected != selected:
            self._selected = selected
            self._apply_style()

    def _apply_style(self):
        if self._selected:
            self.setStyleSheet(
                'QFrame#pmProjectCard { background: #19182B; border: 2px solid #7C5CFF; border-radius: 10px; }'
            )
        else:
            self.setStyleSheet(
                'QFrame#pmProjectCard { background: #12141B; border: 1px solid #222634; border-radius: 10px; }'
                'QFrame#pmProjectCard:hover { background: #171A24; border: 1px solid #3A4158; }'
            )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.entry.path)
        elif event.button() == Qt.MouseButton.RightButton:
            self.clicked.emit(self.entry.path)
            self.contextRequested.emit(self.entry.path, event.globalPosition().toPoint())
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.entry.path)
        super().mouseDoubleClickEvent(event)


class _NewProjectDialog(QDialog):
    """DaVinci-style modal for naming a project and combining Aspect Ratio, Resolution, and FPS,
    or choosing Default Auto-Match (automatically adopts the first video clip added to timeline)."""

    def __init__(
        self,
        default_name: str = 'Untitled Project',
        preset_index: int = 0,
        parent=None,
        *,
        auto_match: bool = False,
        show_name: bool = True,
        title_text: str | None = None,
        accept_text: str | None = None,
        initial_width: int | None = None,
        initial_height: int | None = None,
        initial_fps_num: int | None = None,
        initial_fps_den: int | None = None,
        allow_fps_change: bool = True,
    ):
        super().__init__(parent)
        self.setObjectName('newManagedProjectDialog')
        self.setWindowTitle(title_text or tr('New Project'))
        self.setMinimumWidth(520)
        self._allow_fps_change = bool(allow_fps_change)
        self.setStyleSheet(
            'QDialog { background: #111319; color: #ECEEF5; }'
            'QLabel { color: #C7CEE2; background: transparent; }'
            'QCheckBox { color: #ECEEF5; spacing: 8px; padding: 4px 2px; }'
            'QLineEdit, QComboBox { background: #161922; border: 1px solid #252A38; border-radius: 7px;'
            ' padding: 6px 10px; color: #FFFFFF; min-height: 26px; }'
            'QComboBox:disabled { background: #12141B; color: #5C6278; border-color: #1E222E; }'
            'QLineEdit:focus, QComboBox:focus { border-color: #7C5CFF; }'
            'QComboBox QAbstractItemView { background: #141720; border: 1px solid #282E3F;'
            ' color: #ECEEF5; selection-background-color: #7C5CFF; }'
            'QPushButton { background: #161922; border: 1px solid #252A38; border-radius: 7px;'
            ' padding: 6px 12px; color: #DCE0EE; min-height: 26px; }'
            'QPushButton:hover { background: #1E2230; border-color: #3E465E; color: #FFFFFF; }'
            'QPushButton#specPill { padding: 5px 8px; min-height: 26px; font-weight: 500; }'
            'QPushButton#specPill:checked { background: #7C5CFF; border-color: #8E73FF; color: #FFFFFF; font-weight: 600; }'
            'QPushButton#specPill:disabled { background: #12141B; border-color: #1E222E; color: #52586D; }'
            'QPushButton#primary { background: #7C5CFF; border: 1px solid #8E73FF; color: #FFFFFF; font-weight: 600; }'
            'QPushButton#primary:hover { background: #8B6FFF; }'
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        head = QLabel(title_text or tr('Create New Project'))
        head.setStyleSheet('font-size: 12pt; font-weight: 700; color: #f4f1ff;')
        root.addWidget(head)

        self.name_edit = QLineEdit(default_name)
        if show_name:
            root.addWidget(QLabel(tr('Project name')))
            self.name_edit.selectAll()
            root.addWidget(self.name_edit)
        else:
            self.name_edit.hide()

        # Default mode toggle: auto-match first clip added to the timeline
        self.auto_match_check = QCheckBox(
            tr('Default: auto-match aspect ratio, resolution & FPS from first clip added to timeline')
        )
        self.auto_match_check.setChecked(bool(auto_match))
        self.auto_match_check.setToolTip(
            tr('When checked, the first video clip added to an empty timeline sets the project ratio, resolution, and frame rate automatically.')
        )
        root.addWidget(self.auto_match_check)

        # Three independent selectors: visual Screen 5 pill rows synced with full precision combos
        spec_frame = QFrame(self)
        spec_frame.setObjectName('projectSpecBox')
        spec_frame.setStyleSheet(
            'QFrame#projectSpecBox { background: #141720; border: 1px solid #222634; border-radius: 10px; }'
        )
        spec_grid = QGridLayout(spec_frame)
        spec_grid.setContentsMargins(12, 12, 12, 12)
        spec_grid.setHorizontalSpacing(10)
        spec_grid.setVerticalSpacing(8)

        lbl_aspect = QLabel(tr('Aspect ratio'))
        lbl_res = QLabel(tr('Resolution'))
        lbl_fps = QLabel(tr('Frame rate'))
        for lbl in (lbl_aspect, lbl_res, lbl_fps):
            lbl.setStyleSheet('color: #9DA4BC; font-size: 8.6pt; font-weight: 600;')

        self.aspect_combo = QComboBox(spec_frame)
        self.aspect_combo.setObjectName('projectAspectCombo')
        for key, label, _wr, _hr in PROJECT_ASPECT_RATIOS:
            self.aspect_combo.addItem(tr(label), key)

        self.resolution_combo = QComboBox(spec_frame)
        self.resolution_combo.setObjectName('projectResolutionCombo')
        for key, label, _se in PROJECT_RESOLUTION_TIERS:
            self.resolution_combo.addItem(tr(label), key)

        self.fps_combo = QComboBox(spec_frame)
        self.fps_combo.setObjectName('projectFpsCombo')
        for key, label, fn, fd in PROJECT_FRAME_RATES:
            self.fps_combo.addItem(tr(label), (fn, fd))

        self.aspect_pills: dict[str, QPushButton] = {}
        aspect_pill_row = QHBoxLayout(); aspect_pill_row.setContentsMargins(0, 0, 0, 0); aspect_pill_row.setSpacing(5)
        for akey in ('16:9', '9:16', '4:3', '1:1', '21:9'):
            btn = QPushButton(akey, spec_frame); btn.setObjectName('specPill'); btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=akey: self._pick_aspect_pill(k))
            self.aspect_pills[akey] = btn; aspect_pill_row.addWidget(btn, 1)

        self.resolution_pills: dict[str, QPushButton] = {}
        res_pill_row = QHBoxLayout(); res_pill_row.setContentsMargins(0, 0, 0, 0); res_pill_row.setSpacing(5)
        for rkey, rlbl in (('720p', '720p'), ('1080p', '1080p'), ('2k', '2K'), ('4k', '4K UHD')):
            btn = QPushButton(rlbl, spec_frame); btn.setObjectName('specPill'); btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=rkey: self._pick_resolution_pill(k))
            self.resolution_pills[rkey] = btn; res_pill_row.addWidget(btn, 1)

        self.fps_pills: dict[tuple[int, int], QPushButton] = {}
        fps_pill_row = QHBoxLayout(); fps_pill_row.setContentsMargins(0, 0, 0, 0); fps_pill_row.setSpacing(5)
        for fn_p, fd_p, flbl in ((24, 1, '24'), (25, 1, '25'), (30, 1, '30'), (50, 1, '50'), (60, 1, '60')):
            btn = QPushButton(flbl, spec_frame); btn.setObjectName('specPill'); btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, val=(fn_p, fd_p): self._pick_fps_pill(val))
            self.fps_pills[(fn_p, fd_p)] = btn; fps_pill_row.addWidget(btn, 1)

        spec_grid.addWidget(lbl_aspect, 0, 0)
        spec_grid.addLayout(aspect_pill_row, 0, 1)
        spec_grid.addWidget(self.aspect_combo, 1, 1)
        spec_grid.addWidget(lbl_res, 2, 0)
        spec_grid.addLayout(res_pill_row, 2, 1)
        spec_grid.addWidget(self.resolution_combo, 3, 1)
        spec_grid.addWidget(lbl_fps, 4, 0)
        spec_grid.addLayout(fps_pill_row, 4, 1)
        spec_grid.addWidget(self.fps_combo, 5, 1)
        spec_grid.setColumnStretch(1, 1)
        root.addWidget(spec_frame)

        # Resolve initial preset / custom values
        if initial_width and initial_height:
            init_w, init_h = int(initial_width), int(initial_height)
            init_fn = int(initial_fps_num or 30)
            init_fd = max(1, int(initial_fps_den or 1))
        else:
            pidx = max(0, min(preset_index, len(PROJECT_FORMAT_PRESETS) - 1))
            _, init_w, init_h, init_fn, init_fd = PROJECT_FORMAT_PRESETS[pidx]

        ak = infer_aspect_label(init_w, init_h)
        rk = infer_resolution_key(init_w, init_h)
        fk = infer_fps_key(init_fn, init_fd)
        ai = self.aspect_combo.findData(ak)
        if ai >= 0:
            self.aspect_combo.setCurrentIndex(ai)
        ri = self.resolution_combo.findData(rk)
        if ri >= 0:
            self.resolution_combo.setCurrentIndex(ri)
        for i in range(self.fps_combo.count()):
            fn_i, fd_i = self.fps_combo.itemData(i)
            if (fn_i, fd_i) == resolve_project_fps(fk):
                self.fps_combo.setCurrentIndex(i)
                break

        self.spec_summary_label = QLabel('')
        self.spec_summary_label.setObjectName('projectSpecSummary')
        self.spec_summary_label.setWordWrap(True)
        self.spec_summary_label.setStyleSheet(
            'background: #151822; border: 1px solid #242938; border-radius: 8px;'
            ' color: #D5DAE8; padding: 8px 10px; font-size: 8.6pt;'
        )
        root.addWidget(self.spec_summary_label)

        self.aspect_combo.currentIndexChanged.connect(self._refresh_resolution_labels)
        self.resolution_combo.currentIndexChanged.connect(self._update_summary)
        self.fps_combo.currentIndexChanged.connect(self._update_summary)
        self.auto_match_check.toggled.connect(self._sync_auto_mode)

        self._refresh_resolution_labels()
        self._sync_auto_mode()

        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton(tr('Cancel'))
        cancel.clicked.connect(self.reject)
        create = QPushButton(accept_text or tr('Create & Open'))
        create.setObjectName('primary')
        create.setDefault(True)
        create.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(create)
        root.addLayout(btns)

    def _refresh_resolution_labels(self, *_):
        aspect_key = str(self.aspect_combo.currentData() or '16:9')
        cur_idx = self.resolution_combo.currentIndex()
        self.resolution_combo.blockSignals(True)
        for idx, (res_key, res_label, _se) in enumerate(PROJECT_RESOLUTION_TIERS):
            w, h = resolve_project_dimensions(aspect_key, res_key)
            self.resolution_combo.setItemText(idx, f'{tr(res_label)}  ·  {w}×{h}')
        self.resolution_combo.setCurrentIndex(max(0, cur_idx))
        self.resolution_combo.blockSignals(False)
        self._update_summary()

    def _pick_aspect_pill(self, key: str):
        idx = self.aspect_combo.findData(key)
        if idx >= 0:
            self.aspect_combo.setCurrentIndex(idx)
        self._sync_spec_pills()

    def _pick_resolution_pill(self, key: str):
        idx = self.resolution_combo.findData(key)
        if idx >= 0:
            self.resolution_combo.setCurrentIndex(idx)
        self._sync_spec_pills()

    def _pick_fps_pill(self, val: tuple[int, int]):
        for i in range(self.fps_combo.count()):
            if self.fps_combo.itemData(i) == val:
                self.fps_combo.setCurrentIndex(i)
                break
        self._sync_spec_pills()

    def _sync_spec_pills(self):
        ak = str(self.aspect_combo.currentData() or '')
        rk = str(self.resolution_combo.currentData() or '')
        fk = self.fps_combo.currentData()
        for k, btn in self.aspect_pills.items():
            btn.setChecked(k == ak)
        for k, btn in self.resolution_pills.items():
            btn.setChecked(k == rk)
        for val, btn in self.fps_pills.items():
            btn.setChecked(val == fk)

    def _sync_auto_mode(self, *_):
        auto = self.auto_match_check.isChecked()
        self.aspect_combo.setEnabled(not auto)
        self.resolution_combo.setEnabled(not auto)
        self.fps_combo.setEnabled((not auto) and self._allow_fps_change)
        for btn in self.aspect_pills.values():
            btn.setEnabled(not auto)
        for btn in self.resolution_pills.values():
            btn.setEnabled(not auto)
        for btn in self.fps_pills.values():
            btn.setEnabled((not auto) and self._allow_fps_change)
        self._update_summary()

    def _update_summary(self, *_):
        self._sync_spec_pills()
        aspect_key = str(self.aspect_combo.currentData() or '16:9')
        res_key = str(self.resolution_combo.currentData() or '1080p')
        w, h = resolve_project_dimensions(aspect_key, res_key)
        fn, fd = self.fps_combo.currentData() or (30, 1)
        fps_str = format_fps_short(fn, fd)
        if self.auto_match_check.isChecked():
            self.spec_summary_label.setText(
                tr('Auto-match mode: adopts ratio, resolution & FPS from the first video clip added to timeline (fallback {w}×{h} · {fps} fps).',
                   w=w, h=h, fps=fps_str)
            )
        else:
            self.spec_summary_label.setText(
                tr('Selected timeline spec: {aspect} · {w} × {h} px · {fps} fps',
                   aspect=aspect_key, w=w, h=h, fps=fps_str)
            )

    def values(self) -> tuple[str, int, int, int, int, bool]:
        aspect_key = str(self.aspect_combo.currentData() or '16:9')
        res_key = str(self.resolution_combo.currentData() or '1080p')
        w, h = resolve_project_dimensions(aspect_key, res_key)
        fn, fd = self.fps_combo.currentData() or (30, 1)
        return (
            self.name_edit.text().strip() or 'Untitled Project',
            w,
            h,
            int(fn),
            int(fd),
            bool(self.auto_match_check.isChecked()),
        )


ProjectSpecDialog = _NewProjectDialog


class ProjectManagerDialog(QDialog):
    """DaVinci Resolve-style visual Project Manager for CutCat Studio."""

    def __init__(
        self,
        owner,
        store: ProjectLibraryStore,
        *,
        on_open_project: Callable[[str], bool],
        on_create_project: Callable[[str, int, int, int, int], bool],
        on_browse_open: Callable[[], bool],
        launch_mode: bool = False,
        parent=None,
    ):
        super().__init__(parent or owner)
        self.owner = owner
        self.store = store
        self._on_open_project = on_open_project
        self._on_create_project = on_create_project
        self._on_browse_open = on_browse_open
        self._launch_mode = launch_mode
        self._filter_mode = 'all'
        self._view_mode = 'grid'
        self._selected_path: str | None = None
        self._last_grid_cols: int = 0
        self._cards: dict[str, ProjectCardWidget] = {}
        self._entries: list[ProjectLibraryEntry] = []

        self.setObjectName('projectManagerDialog')
        self.setWindowTitle(tr('CutCat · Project Manager'))
        self.resize(1060, 680)
        self.setMinimumSize(780, 520)
        self.setStyleSheet(_PM_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top Header Bar ────────────────────────────────────────────────────
        header = QFrame(self)
        header.setObjectName('pmHeader')
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 11, 16, 11)
        hl.setSpacing(10)

        logo = QLabel()
        logo_png = _ASSETS_DIR / 'app' / 'cutcat.png'
        if logo_png.is_file():
            logo.setPixmap(QPixmap(str(logo_png)).scaled(
                24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
        hl.addWidget(logo)

        title = QLabel(tr('Project Manager'))
        title.setObjectName('pmTitle')
        hl.addWidget(title)

        self.count_badge = QLabel('')
        self.count_badge.setObjectName('pmSubBadge')
        hl.addWidget(self.count_badge)

        hl.addSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setObjectName('pmSearch')
        self.search_input.setPlaceholderText(tr('Search projects…'))
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setMinimumWidth(150)
        self.search_input.textChanged.connect(self._render_entries)
        hl.addWidget(self.search_input, 1)

        self.sort_combo = QComboBox(header)
        self.sort_combo.setObjectName('pmSort')
        self.sort_combo.setProperty('fixedHeaderCombo', True)
        self.sort_combo.setFixedWidth(154)
        self.sort_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.sort_combo.addItem(tr('Sort: Recently modified'), 'updated')
        self.sort_combo.addItem(tr('Sort: Name (A–Z)'), 'name')
        self.sort_combo.addItem(tr('Sort: Resolution'), 'resolution')
        self.sort_combo.currentIndexChanged.connect(self._render_entries)
        hl.addWidget(self.sort_combo)

        self.grid_view_btn = QPushButton(tr('Grid'))
        self.grid_view_btn.setObjectName('pmSecondaryBtn')
        self.grid_view_btn.setCheckable(True)
        self.grid_view_btn.setChecked(True)
        self.grid_view_btn.clicked.connect(lambda: self._set_view_mode('grid'))
        hl.addWidget(self.grid_view_btn)

        self.list_view_btn = QPushButton(tr('List'))
        self.list_view_btn.setObjectName('pmSecondaryBtn')
        self.list_view_btn.setCheckable(True)
        self.list_view_btn.clicked.connect(lambda: self._set_view_mode('list'))
        hl.addWidget(self.list_view_btn)

        self.browse_btn = QPushButton(tr('Open .lumen…'))
        self.browse_btn.setObjectName('pmSecondaryBtn')
        self.browse_btn.clicked.connect(self._browse_external_project)
        hl.addWidget(self.browse_btn)

        self.new_btn = QPushButton(tr('+ New Project'))
        self.new_btn.setObjectName('pmPrimaryBtn')
        self.new_btn.clicked.connect(lambda: self._prompt_new_project(0, auto_match=True))
        hl.addWidget(self.new_btn)

        root.addWidget(header)

        # ── Main Body: Left DaVinci Library Sidebar + Project Gallery ─────────
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        sidebar = QFrame(self)
        sidebar.setObjectName('pmSidebar')
        sidebar.setFixedWidth(218)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(12, 14, 12, 12)
        sl.setSpacing(5)

        lib_heading = QLabel(tr('PROJECT LIBRARIES'))
        lib_heading.setObjectName('pmSectionLabel')
        sl.addWidget(lib_heading)

        self.nav_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ('all', tr('All Projects')),
            ('recent', tr('Recently Opened')),
            ('starred', tr('Starred Favorites')),
        ):
            btn = QPushButton(label)
            btn.setObjectName('pmNavBtn')
            btn.setCheckable(True)
            btn.setChecked(key == 'all')
            btn.clicked.connect(lambda _=False, k=key: self._set_filter(k))
            self.nav_buttons[key] = btn
            sl.addWidget(btn)

        sl.addSpacing(10)
        tpl_heading = QLabel(tr('QUICK NEW PROJECT'))
        tpl_heading.setObjectName('pmSectionLabel')
        sl.addWidget(tpl_heading)

        for label, preset_idx, is_auto in (
            (tr('Default · Match First Clip'), 0, True),
            (tr('16:9 Landscape · 1080p'), 0, False),
            (tr('9:16 Portrait · 1080p'), 1, False),
            (tr('4K UHD · 60 fps'), 4, False),
            (tr('1:1 Square · 1080'), 5, False),
        ):
            tbtn = QPushButton('+ ' + label)
            tbtn.setObjectName('pmTemplateBtn')
            tbtn.clicked.connect(lambda _=False, idx=preset_idx, am=is_auto: self._prompt_new_project(idx, auto_match=am))
            sl.addWidget(tbtn)

        sl.addStretch()

        # Local library location card
        loc_card = QFrame()
        loc_card.setObjectName('pmLocCard')
        loc_card.setStyleSheet('QFrame#pmLocCard { background: #171724; border: 1px solid #292840; border-radius: 9px; }')
        ll = QVBoxLayout(loc_card)
        ll.setContentsMargins(10, 9, 10, 9)
        ll.setSpacing(6)
        loc_title = QLabel(tr('Local Library Folder'))
        loc_title.setStyleSheet('color: #b7aed8; font-size: 8.2pt; font-weight: 600; background: transparent; border: 0;')
        ll.addWidget(loc_title)
        self.library_path_label = QLabel(str(self.store.library_dir))
        self.library_path_label.setWordWrap(True)
        self.library_path_label.setStyleSheet('color: #84809e; font-size: 7.5pt; background: transparent; border: 0;')
        ll.addWidget(self.library_path_label)
        loc_row = QHBoxLayout()
        loc_row.setSpacing(5)
        chg_btn = QPushButton(tr('Change…'))
        chg_btn.setObjectName('pmSecondaryBtn')
        chg_btn.setStyleSheet('padding: 3px 8px; font-size: 8pt; min-height: 22px;')
        chg_btn.clicked.connect(self._change_library_folder)
        open_dir_btn = QPushButton(tr('Reveal'))
        open_dir_btn.setObjectName('pmSecondaryBtn')
        open_dir_btn.setStyleSheet('padding: 3px 8px; font-size: 8pt; min-height: 22px;')
        open_dir_btn.clicked.connect(lambda: self._reveal_in_explorer(self.store.library_dir))
        loc_row.addWidget(chg_btn, 1)
        loc_row.addWidget(open_dir_btn, 1)
        ll.addLayout(loc_row)
        sl.addWidget(loc_card)

        body.addWidget(sidebar)

        # Right content stack (Grid / List / Empty)
        self.content_stack = QStackedWidget(self)

        # Page 0: Visual Thumbnail Card Grid
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setObjectName('pmGridScroll')
        self.grid_scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_host.setStyleSheet('background: #0d0d15;')
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(18, 16, 18, 16)
        self.grid_layout.setHorizontalSpacing(14)
        self.grid_layout.setVerticalSpacing(14)
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.grid_scroll.setWidget(self.grid_host)
        self.content_stack.addWidget(self.grid_scroll)

        # Page 1: Detailed List View
        list_wrap = QWidget()
        list_wrap.setStyleSheet('background: #0d0d15;')
        lw = QVBoxLayout(list_wrap)
        lw.setContentsMargins(16, 14, 16, 14)
        self.list_tree = QTreeWidget()
        self.list_tree.setObjectName('pmListTree')
        self.list_tree.setAlternatingRowColors(True)
        self.list_tree.setRootIsDecorated(False)
        self.list_tree.setHeaderLabels([
            tr('Project Name'), tr('Canvas and frame rate'), tr('Clips'), tr('Duration'), tr('Modified'),
        ])
        self.list_tree.itemSelectionChanged.connect(self._on_list_selection_changed)
        self.list_tree.itemDoubleClicked.connect(self._on_list_double_clicked)
        self.list_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_tree.customContextMenuRequested.connect(self._on_list_context_menu)
        lw.addWidget(self.list_tree)
        self.content_stack.addWidget(list_wrap)

        # Page 2: Clean Empty State
        empty_wrap = QWidget()
        empty_wrap.setStyleSheet('background: #0d0d15;')
        el = QVBoxLayout(empty_wrap)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.setSpacing(10)
        self.empty_title = QLabel(tr('No projects in this view yet'))
        self.empty_title.setStyleSheet('color: #dedaf2; font-size: 12pt; font-weight: 600;')
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint = QLabel(tr('Create a new project or open an existing .lumen project file to add it to your library.'))
        self.empty_hint.setStyleSheet('color: #8a86a6; font-size: 9pt;')
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_btns = QHBoxLayout()
        empty_btns.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_new = QPushButton(tr('+ New Project'))
        e_new.setObjectName('pmPrimaryBtn')
        e_new.clicked.connect(lambda: self._prompt_new_project(0, auto_match=True))
        e_open = QPushButton(tr('Open .lumen…'))
        e_open.setObjectName('pmSecondaryBtn')
        e_open.clicked.connect(self._browse_external_project)
        empty_btns.addWidget(e_new)
        empty_btns.addWidget(e_open)
        el.addWidget(self.empty_title)
        el.addWidget(self.empty_hint)
        el.addLayout(empty_btns)
        self.content_stack.addWidget(empty_wrap)

        body.addWidget(self.content_stack, 1)
        root.addLayout(body, 1)

        # ── Bottom Footer Bar (DaVinci Action Bar) ────────────────────────────
        footer = QFrame(self)
        footer.setObjectName('pmFooter')
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(16, 10, 16, 10)
        fl.setSpacing(8)

        self.launch_check = QCheckBox(tr('Show Project Manager on startup'))
        self.launch_check.setChecked(self.store.show_on_launch)
        self.launch_check.toggled.connect(self.store.set_show_on_launch)
        fl.addWidget(self.launch_check)

        self.selected_path_label = QLabel('')
        self.selected_path_label.setStyleSheet('color: #7d7999; font-size: 8pt; background: transparent;')
        fl.addWidget(self.selected_path_label, 1)

        self.rename_btn = QPushButton(tr('Rename'))
        self.rename_btn.setObjectName('pmSecondaryBtn')
        self.rename_btn.clicked.connect(self._rename_selected)
        fl.addWidget(self.rename_btn)

        self.duplicate_btn = QPushButton(tr('Duplicate'))
        self.duplicate_btn.setObjectName('pmSecondaryBtn')
        self.duplicate_btn.clicked.connect(self._duplicate_selected)
        fl.addWidget(self.duplicate_btn)

        self.delete_btn = QPushButton(tr('Delete'))
        self.delete_btn.setObjectName('pmDangerBtn')
        self.delete_btn.clicked.connect(self._delete_selected)
        fl.addWidget(self.delete_btn)

        self.close_btn = QPushButton(tr('Continue to Workspace') if launch_mode else tr('Close'))
        self.close_btn.setObjectName('pmSecondaryBtn')
        self.close_btn.clicked.connect(self.reject)
        fl.addWidget(self.close_btn)

        self.open_btn = QPushButton(tr('Open Project'))
        self.open_btn.setObjectName('pmPrimaryBtn')
        self.open_btn.clicked.connect(self._open_selected)
        fl.addWidget(self.open_btn)

        root.addWidget(footer)

        self.reload_library()

    def reload_library(self):
        self._entries = self.store.list_projects(rescan=True)
        self.library_path_label.setText(str(self.store.library_dir))
        total = len(self._entries)
        starred = sum(1 for e in self._entries if e.starred)
        recent = sum(1 for e in self._entries if e.last_opened_at > 0)
        self.count_badge.setText(tr('Local Library · {count} project(s)', count=total))
        self.nav_buttons['all'].setText(f"{tr('All Projects')} ({total})")
        self.nav_buttons['recent'].setText(f"{tr('Recently Opened')} ({recent})")
        self.nav_buttons['starred'].setText(f"{tr('Starred Favorites')} ({starred})")
        self._render_entries()

    def _filtered_entries(self) -> list[ProjectLibraryEntry]:
        q = self.search_input.text().strip().lower()
        items = list(self._entries)
        if self._filter_mode == 'starred':
            items = [e for e in items if e.starred]
        elif self._filter_mode == 'recent':
            items = [e for e in items if e.last_opened_at > 0]
            items.sort(key=lambda e: e.last_opened_at, reverse=True)
        if q:
            items = [e for e in items if q in e.name.lower() or q in e.path.lower() or q in e.aspect_label.lower()]
        sort_key = self.sort_combo.currentData()
        if sort_key == 'name':
            items.sort(key=lambda e: e.name.lower())
        elif sort_key == 'resolution':
            items.sort(key=lambda e: (e.width * e.height, e.updated_at), reverse=True)
        elif self._filter_mode != 'recent':
            items.sort(key=lambda e: (e.updated_at, e.last_opened_at), reverse=True)
        return items

    def _render_entries(self, *_):
        items = self._filtered_entries()
        if not items:
            self._selected_path = None
            self.content_stack.setCurrentIndex(2)
            self._sync_footer_buttons()
            return

        if self._selected_path not in {e.path for e in items}:
            self._selected_path = items[0].path

        if self._view_mode == 'grid':
            self.content_stack.setCurrentIndex(0)
            while self.grid_layout.count():
                item = self.grid_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            self._cards.clear()
            avail = max(480, self.width() - 255)
            cols = max(2, avail // 236)
            self._last_grid_cols = cols
            for idx, entry in enumerate(items):
                card = ProjectCardWidget(entry, selected=(entry.path == self._selected_path), parent=self.grid_host)
                card.clicked.connect(self._select_path)
                card.doubleClicked.connect(self._open_path)
                card.starToggled.connect(self._toggle_star)
                card.contextRequested.connect(self._show_context_menu)
                self._cards[entry.path] = card
                self.grid_layout.addWidget(card, idx // cols, idx % cols)
        else:
            self.content_stack.setCurrentIndex(1)
            self.list_tree.blockSignals(True)
            self.list_tree.clear()
            for entry in items:
                star = '★ ' if entry.starred else '   '
                row = QTreeWidgetItem([
                    star + entry.name,
                    entry.resolution_label,
                    str(entry.clip_count),
                    entry.duration_display,
                    entry.updated_display,
                ])
                row.setData(0, Qt.ItemDataRole.UserRole, entry.path)
                row.setToolTip(0, entry.path)
                self.list_tree.addTopLevelItem(row)
                if entry.path == self._selected_path:
                    row.setSelected(True)
            for col in range(5):
                self.list_tree.resizeColumnToContents(col)
            self.list_tree.blockSignals(False)

        self._sync_footer_buttons()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._view_mode == 'grid' and self._entries:
            cols = max(2, max(480, self.width() - 255) // 236)
            if cols != self._last_grid_cols:
                self._render_entries()

    def _set_filter(self, mode: str):
        self._filter_mode = mode
        for k, btn in self.nav_buttons.items():
            btn.setChecked(k == mode)
        self._render_entries()

    def _set_view_mode(self, mode: str):
        self._view_mode = mode
        self.grid_view_btn.setChecked(mode == 'grid')
        self.list_view_btn.setChecked(mode == 'list')
        self._render_entries()

    def _select_path(self, path: str):
        self._selected_path = path
        for p, card in self._cards.items():
            card.set_selected(p == path)
        self._sync_footer_buttons()

    def _sync_footer_buttons(self):
        has_sel = bool(self._selected_path)
        for btn in (self.open_btn, self.rename_btn, self.duplicate_btn, self.delete_btn):
            btn.setEnabled(has_sel)
        self.selected_path_label.setText(self._selected_path or '')

    def _on_list_selection_changed(self):
        sel = self.list_tree.selectedItems()
        self._selected_path = sel[0].data(0, Qt.ItemDataRole.UserRole) if sel else None
        self._sync_footer_buttons()

    def _on_list_double_clicked(self, item: QTreeWidgetItem, _col: int):
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if path:
            self._open_path(str(path))

    def _on_list_context_menu(self, pos: QPoint):
        item = self.list_tree.itemAt(pos)
        if item is not None:
            path = str(item.data(0, Qt.ItemDataRole.UserRole) or '')
            if path:
                self._selected_path = path
                self._show_context_menu(path, self.list_tree.viewport().mapToGlobal(pos))

    def _show_context_menu(self, path: str, global_pos: QPoint):
        entry = next((e for e in self._entries if e.path == path), None)
        if entry is None:
            return
        menu = QMenu(self)
        menu.addAction(tr('Open Project'), lambda: self._open_path(path))
        menu.addAction(tr('Remove from Favorites') if entry.starred else tr('Add to Favorites'),
                       lambda: self._toggle_star(path))
        menu.addSeparator()
        menu.addAction(tr('Rename…'), self._rename_selected)
        menu.addAction(tr('Duplicate'), self._duplicate_selected)
        menu.addAction(tr('Reveal in Folder'), lambda: self._reveal_in_explorer(Path(path).parent))
        menu.addSeparator()
        menu.addAction(tr('Delete…'), self._delete_selected)
        menu.exec(global_pos)

    def _open_selected(self):
        if self._selected_path:
            self._open_path(self._selected_path)

    def _open_path(self, path: str):
        if self._on_open_project(path):
            self.accept()

    def _browse_external_project(self):
        if self._on_browse_open():
            self.accept()

    def _prompt_new_project(self, preset_index: int = 0, *, auto_match: bool = True):
        default_name = tr('Project {n}', n=len(self._entries) + 1)
        dlg = _NewProjectDialog(default_name, preset_index=preset_index, auto_match=auto_match, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, w, h, fn, fd, is_auto = dlg.values()
        if self._on_create_project(name, w, h, fn, fd, is_auto):
            self.accept()

    def _toggle_star(self, path: str):
        self.store.toggle_star(path)
        self.reload_library()

    def _is_path_open_in_studio(self, path: str) -> bool:
        try:
            target = Path(path).expanduser().resolve()
        except OSError:
            return False
        pages = [self.owner]
        tabs = getattr(self.owner, '_project_tabs', None)
        if tabs is not None:
            pages = list(tabs.pages())
        for page in pages:
            pp = getattr(page, 'project_path', None)
            if pp is not None:
                try:
                    if Path(pp).expanduser().resolve() == target:
                        return True
                except OSError:
                    pass
        return False

    def _rename_selected(self):
        if not self._selected_path:
            return
        entry = next((e for e in self._entries if e.path == self._selected_path), None)
        if entry is None:
            return
        if self._is_path_open_in_studio(entry.path):
            QMessageBox.information(self, tr('Project is currently open'), tr('Switch to another project or close its tab before renaming or deleting this project.'))
            return
        new_name, ok = QInputDialog.getText(self, tr('Rename Project'), tr('New project name:'), text=entry.name)
        if not ok or not new_name.strip() or new_name.strip() == entry.name:
            return
        try:
            updated = self.store.rename_project(entry.path, new_name.strip())
            self._selected_path = updated.path
            self.reload_library()
        except Exception as exc:
            QMessageBox.warning(self, tr('Could not rename project'), tr_error(exc))

    def _duplicate_selected(self):
        if not self._selected_path:
            return
        try:
            created = self.store.duplicate_project(self._selected_path, copy_suffix=tr('Copy'))
            self._selected_path = created.path
            self.reload_library()
        except Exception as exc:
            QMessageBox.warning(self, tr('Could not duplicate project'), tr_error(exc))

    def _delete_selected(self):
        if not self._selected_path:
            return
        entry = next((e for e in self._entries if e.path == self._selected_path), None)
        if entry is None:
            return
        if self._is_path_open_in_studio(entry.path):
            QMessageBox.information(self, tr('Project is currently open'), tr('Switch to another project or close its tab before renaming or deleting this project.'))
            return
        ans = QMessageBox.question(
            self,
            tr('Delete Project?'),
            tr('Permanently delete project “{name}” from disk?\n(Source videos and audio files are never touched.)', name=entry.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.delete_project(entry.path)
            self._selected_path = None
            self.reload_library()
        except Exception as exc:
            QMessageBox.warning(self, tr('Could not delete project'), tr_error(exc))

    def _change_library_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, tr('Choose Local Project Library Folder'), str(self.store.library_dir))
        if chosen:
            try:
                self.store.set_library_dir(chosen)
                self.reload_library()
            except Exception as exc:
                QMessageBox.warning(self, tr('Could not change library folder'), tr_error(exc))

    def _reveal_in_explorer(self, folder: Path):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if sys.platform == 'win32':
                os.startfile(str(folder))  # type: ignore[attr-defined]
        except Exception:
            pass


class ProjectManagerMixin:
    """Adds DaVinci-style Home Project Manager button & library integration to MainWindow."""

    def _resolve_project_library_config_dir(self) -> Path:
        ws = getattr(self, 'workspace_settings', None)
        if ws is not None:
            try:
                fname = ws.fileName()
                if fname and Path(fname).suffix.lower() in ('.ini', '.conf'):
                    return Path(fname).parent
            except Exception:
                pass
        return default_project_library_config_dir()

    def init_project_manager(self):
        self.project_library = ProjectLibraryStore(self._resolve_project_library_config_dir())
        self._project_manager_dialog: ProjectManagerDialog | None = None

    def build_home_project_button(self) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName('homeProjectButton')
        btn.setProperty('compactTopBar', True)
        icon_path = _ASSETS_DIR / 'ui' / 'icon-home.svg'
        if icon_path.is_file():
            btn.setIcon(QIcon(str(icon_path)))
            btn.setIconSize(QSize(15, 15))
        else:
            btn.setText('⌂')
        btn.setFixedSize(28, 24)
        btn.setAccessibleName(tr('Project Manager'))
        btn.setToolTip(tr('Project Manager (Home) · Visual project library, create, search & organize projects (Ctrl+Shift+H)'))
        btn.clicked.connect(lambda: self.open_project_manager(launch_mode=False))
        return btn

    def record_current_project_in_library(self, *, mark_opened: bool = False):
        store = getattr(self, 'project_library', None)
        path = getattr(self, 'project_path', None)
        if store is None or path is None:
            return
        thumb = None
        if hasattr(self, 'video'):
            if not self.video.image.isNull():
                thumb = self.video.image
            elif not self.video.proxy_image.isNull():
                thumb = self.video.proxy_image
        store.record_project(path, self.project, mark_opened=mark_opened, thumbnail_image=thumb)

    def create_managed_project(
        self,
        name: str,
        width: int,
        height: int,
        fps_num: int,
        fps_den: int,
        auto_match_first_clip: bool = False,
    ) -> bool:
        if self.jobs:
            QMessageBox.information(self, tr('Work in progress'), tr('Cancel or finish the current job before changing projects.'))
            return False
        if not self.confirm_discard():
            return False
        from .ui import _default_caption_font_family
        try:
            entry = self.project_library.create_project(
                name,
                width=width,
                height=height,
                fps_num=fps_num,
                fps_den=fps_den,
                caption_font_family=_default_caption_font_family(),
                auto_match_first_clip=bool(auto_match_first_clip),
            )
        except Exception as exc:
            QMessageBox.warning(self, tr('Could not create project'), tr_error(exc))
            return False
        ok = self.open_project_path(entry.path, confirm_discard=False)
        if ok and not auto_match_first_clip and height > width and hasattr(self, 'apply_layout_mode'):
            self.apply_layout_mode('portrait', persist=False)
        return ok

    def open_project_manager(self, *, launch_mode: bool = False, modal: bool = True) -> ProjectManagerDialog | None:
        if getattr(self, 'closing', False):
            return None
        if self.project_path is not None:
            self.record_current_project_in_library(mark_opened=False)
        dlg = ProjectManagerDialog(
            self,
            self.project_library,
            on_open_project=lambda p: self.open_project_path(p),
            on_create_project=self.create_managed_project,
            on_browse_open=self._browse_open_from_manager,
            launch_mode=launch_mode,
            parent=self,
        )
        self._project_manager_dialog = dlg
        if modal:
            dlg.exec()
            self._project_manager_dialog = None
            return None
        dlg.show()
        return dlg

    def _browse_open_from_manager(self) -> bool:
        if self.jobs:
            QMessageBox.information(self, tr('Work in progress'), tr('Cancel or finish the current job before changing projects.'))
            return False
        if not self._can_review_project() or not self.confirm_discard():
            return False
        state = self._dialog_state()
        path, _ = QFileDialog.getOpenFileName(self, tr('Open project'), '', tr('Lumen project (*.lumen);;JSON (*.json)'))
        if not path or not self._still_reviewing(state):
            return False
        return self.open_project_path(path, confirm_discard=False)

    def open_project_manager_on_launch(self):
        if getattr(self, 'closing', False):
            return
        if not self.project_library.show_on_launch:
            return
        self.open_project_manager(launch_mode=True, modal=True)

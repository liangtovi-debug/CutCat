"""Rich Text Multi-Span & Vector Callout Graphics Studio Dialog."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget,
)

from .i18n import tr
from .rich_text import render_rich_text_png
from .ui_style import apply_ui_layout_tokens
from .vector_graphics import VECTOR_GRAPHIC_KINDS, render_vector_graphic_png


def _pil_to_pixmap(pil_img) -> QPixmap:
    rgba = pil_img.convert('RGBA')
    data = rgba.tobytes('raw', 'RGBA')
    qimg = QImage(data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


class MotionGraphicsDialog(QDialog):
    """Create multi-span Rich Text titles or Vector Graphics callouts and insert directly on timeline."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Rich Text & Vector Motion Graphics Studio'))
        self.resize(640, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)

        self.tabs = QTabWidget()

        # Tab 1: Rich Text Multi-Span Studio
        rt_tab = QWidget()
        rl = QVBoxLayout(rt_tab)
        self.rt_preview = QLabel()
        self.rt_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rt_preview.setMinimumHeight(140)
        self.rt_preview.setStyleSheet('background: #10131C; border: 1px solid #242A3E; border-radius: 8px;')
        rl.addWidget(self.rt_preview)

        rt_form = QFormLayout()
        self.rt_markup = QLineEdit('[b]CutCat[/b] [color=#FFE047][size=1.15]Studio[/size][/color]')
        self.rt_markup.textChanged.connect(self._update_rt_preview)
        rt_form.addRow(tr('Rich markup ([b], [color=#...], [size=...])'), self.rt_markup)

        self.rt_grad_check = QCheckBox(tr('Enable vertical gradient fill (#FFFFFF → #8B5CF6)'))
        self.rt_grad_check.toggled.connect(self._update_rt_preview)
        rt_form.addRow('', self.rt_grad_check)

        self.rt_glow_check = QCheckBox(tr('Enable neon outer glow'))
        self.rt_glow_check.setChecked(True)
        self.rt_glow_check.toggled.connect(self._update_rt_preview)
        rt_form.addRow('', self.rt_glow_check)

        self.rt_extrude = QSpinBox()
        self.rt_extrude.setRange(0, 16); self.rt_extrude.setValue(4)
        self.rt_extrude.valueChanged.connect(self._update_rt_preview)
        rt_form.addRow(tr('3D extrusion depth (px)'), self.rt_extrude)

        self.rt_arc = QDoubleSpinBox()
        self.rt_arc.setRange(-120.0, 120.0); self.rt_arc.setSingleStep(10.0); self.rt_arc.setSuffix('°')
        self.rt_arc.valueChanged.connect(self._update_rt_preview)
        rt_form.addRow(tr('Curved arc angle'), self.rt_arc)
        rl.addLayout(rt_form)
        self.tabs.addTab(rt_tab, tr('Rich Text Title'))

        # Tab 2: Vector Graphics & Callout Generator
        vg_tab = QWidget()
        vl = QVBoxLayout(vg_tab)
        self.vg_preview = QLabel()
        self.vg_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vg_preview.setMinimumHeight(140)
        self.vg_preview.setStyleSheet('background: #10131C; border: 1px solid #242A3E; border-radius: 8px;')
        vl.addWidget(self.vg_preview)

        vg_form = QFormLayout()
        self.vg_kind = QComboBox()
        kind_labels = {
            'arrow': tr('Pointer Arrow Callout'),
            'highlight_box': tr('Glowing Highlight Box'),
            'spotlight_circle': tr('Spotlight Attention Ring'),
            'progress_bar': tr('Progress Bar Graphic'),
            'number_counter': tr('KPI / Number Counter Card'),
            'speech_bubble': tr('Speech Bubble Callout'),
            'lower_third_bar': tr('Broadcast Lower-Third Bar'),
        }
        for k in VECTOR_GRAPHIC_KINDS:
            self.vg_kind.addItem(kind_labels.get(k, k), k)
        self.vg_kind.currentIndexChanged.connect(self._update_vg_preview)
        vg_form.addRow(tr('Vector shape'), self.vg_kind)

        self.vg_text = QLineEdit('KEY POINT')
        self.vg_text.textChanged.connect(self._update_vg_preview)
        vg_form.addRow(tr('Primary text'), self.vg_text)

        self.vg_sub = QLineEdit('CutCat Studio Graphics')
        self.vg_sub.textChanged.connect(self._update_vg_preview)
        vg_form.addRow(tr('Secondary label'), self.vg_sub)

        self.vg_pct = QDoubleSpinBox()
        self.vg_pct.setRange(0.0, 100.0); self.vg_pct.setValue(72.0); self.vg_pct.setSuffix('%')
        self.vg_pct.valueChanged.connect(self._update_vg_preview)
        vg_form.addRow(tr('Progress value'), self.vg_pct)
        vl.addLayout(vg_form)
        self.tabs.addTab(vg_tab, tr('Vector Callouts & Shapes'))

        layout.addWidget(self.tabs, 1)

        buttons = QDialogButtonBox()
        insert_btn = QPushButton(tr('Insert Graphic on Timeline'))
        insert_btn.setObjectName('primary')
        cancel_btn = QPushButton(tr('Cancel'))
        buttons.addButton(insert_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(cancel_btn, QDialogButtonBox.ButtonRole.RejectRole)
        insert_btn.clicked.connect(self._insert)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._update_rt_preview()
        self._update_vg_preview()
        apply_ui_layout_tokens(self)

    def _update_rt_preview(self, *_):
        img = render_rich_text_png(
            self.rt_markup.text(),
            gradient_bottom='#8B5CF6' if self.rt_grad_check.isChecked() else None,
            glow_color='#7C5CFF' if self.rt_glow_check.isChecked() else None,
            extrude_depth=int(self.rt_extrude.value()),
            arc_degrees=float(self.rt_arc.value()),
        )
        pix = _pil_to_pixmap(img).scaled(560, 132, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.rt_preview.setPixmap(pix)

    def _update_vg_preview(self, *_):
        img = render_vector_graphic_png(
            str(self.vg_kind.currentData()),
            text=self.vg_text.text(),
            subtext=self.vg_sub.text(),
            progress_pct=float(self.vg_pct.value()),
        )
        pix = _pil_to_pixmap(img).scaled(560, 132, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.vg_preview.setPixmap(pix)

    def _insert(self):
        win = self._window
        out_dir = (win.project_path.parent / 'graphics') if win.project_path else (Path.home() / '.cutcat' / 'graphics')
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:4]
        if self.tabs.currentIndex() == 0:
            out_png = out_dir / f'richtext_{stamp}.png'
            render_rich_text_png(
                self.rt_markup.text(), out_png,
                gradient_bottom='#8B5CF6' if self.rt_grad_check.isChecked() else None,
                glow_color='#7C5CFF' if self.rt_glow_check.isChecked() else None,
                extrude_depth=int(self.rt_extrude.value()),
                arc_degrees=float(self.rt_arc.value()),
            )
            label = tr('Rich Text Graphic')
        else:
            kind = str(self.vg_kind.currentData())
            out_png = out_dir / f'vector_{kind}_{stamp}.png'
            render_vector_graphic_png(
                kind, out_png,
                text=self.vg_text.text(),
                subtext=self.vg_sub.text(),
                progress_pct=float(self.vg_pct.value()),
            )
            label = tr('Vector Graphic')
        fps = max(1, int(round(float(win.project.fps))))
        start = max(0, int(win.timeline.playhead))
        dur = fps * 3
        ov = win.edit(lambda: win.editor.add_overlay(str(out_png), start, dur, name=label))
        if ov is not None:
            win.select_overlay(ov.id)
            win.statusBar().showMessage(tr('Inserted {name} at f{frame} (single Undo).', name=label, frame=start), 4000)
        self.accept()


def open_motion_graphics_dialog(window):
    dlg = MotionGraphicsDialog(window)
    dlg.exec()
    dlg.deleteLater()

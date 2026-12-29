"""Route A Non-Destructive Live FX Stack Inspector & Wave 13 Portrait Digital Makeup Studio."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .i18n import tr
from .live_fx_stack import (
    LIVE_FX_KINDS, LiveFxNode, LiveFxStack, apply_live_fx_stack_rgb, default_params_for_kind,
)
from .media import probe
from .portrait_makeup import (
    LIPSTICK_FINISHES, PortraitMakeupConfig, apply_portrait_makeup_rgb, render_portrait_makeup_video,
)
from .ui_color_advanced import _rgb_to_pixmap, _sample_window_preview_rgb
from .ui_style import apply_ui_layout_tokens


def _live_fx_out_dir(window) -> Path:
    proj_path = getattr(window, 'project_path', None)
    base = (Path(proj_path).expanduser().parent / 'cutcat_live_fx') if proj_path else (Path(tempfile.gettempdir()) / 'cutcat_live_fx')
    base.mkdir(parents=True, exist_ok=True)
    return base


class LiveFxStackStudioDialog(QDialog):
    """2-Tab Real-Time Non-Destructive Timeline FX Stack & Portrait Digital Makeup Designer."""

    def __init__(self, window, initial_tab: int = 0):
        super().__init__(window)
        self._window = window
        self._video_media = [m for m in window.project.media if m.has_video and Path(m.path).is_file()]
        self._sample_rgb = _sample_window_preview_rgb(window, 420, 236)
        self._clip = self._resolve_target_clip()
        existing = getattr(self._clip, 'live_fx_stack', None) if self._clip is not None else None
        self._stack: LiveFxStack = existing if isinstance(existing, LiveFxStack) else LiveFxStack()

        self.setWindowTitle(tr('Non-Destructive Live FX Stack & Portrait Makeup Studio'))
        self.resize(840, 660)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_stack_tab(), tr('Live Non-Destructive Clip FX Stack'))
        self.tabs.addTab(self._build_makeup_tab(), tr('Portrait Digital Makeup & Hair'))
        self.tabs.setCurrentIndex(max(0, min(1, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

        self._reload_stack_list()
        self._refresh_stack_preview()
        self._refresh_makeup_preview()
        apply_ui_layout_tokens(self)

    def _resolve_target_clip(self):
        sel_id = getattr(self._window, 'selected_clip_id', None)
        clips = list(getattr(self._window.project, 'clips', ()))
        if sel_id:
            found = next((c for c in clips if c.id == sel_id), None)
            if found is not None:
                return found
        return next((c for c in clips if self._window.project.is_video_track(c.track)), None)

    # --- Tab 1: Non-Destructive Live FX Stack ---
    def _build_stack_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        hint = QLabel(tr('Attach real-time non-destructive effects directly onto the selected timeline clip (zero temp MP4 files). Spatial nodes (Loupe / Bokeh) also expose draggable handles on the main monitor!'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.stack_preview = QLabel()
        self.stack_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack_preview.setMinimumHeight(205)
        self.stack_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.stack_preview)

        add_row = QHBoxLayout()
        self.kind_combo = QComboBox()
        for k, lbl in LIVE_FX_KINDS:
            self.kind_combo.addItem(tr(lbl), k)
        btn_add = QPushButton(tr('+ Add Live FX Node'))
        btn_add.clicked.connect(self._add_node)
        add_row.addWidget(self.kind_combo, 1)
        add_row.addWidget(btn_add)
        layout.addLayout(add_row)

        mid = QHBoxLayout()
        self.node_list = QListWidget()
        self.node_list.currentRowChanged.connect(self._sync_selected_node_controls)
        mid.addWidget(self.node_list, 2)

        ctl_box = QVBoxLayout()
        self.node_enabled = QCheckBox(tr('Node Enabled'))
        self.node_enabled.setChecked(True)
        self.node_enabled.toggled.connect(self._update_selected_node)
        ctl_box.addWidget(self.node_enabled)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel(tr('Mix Opacity')))
        self.node_opacity = QDoubleSpinBox()
        self.node_opacity.setRange(0.0, 1.0); self.node_opacity.setSingleStep(0.1); self.node_opacity.setValue(1.0)
        self.node_opacity.valueChanged.connect(self._update_selected_node)
        op_row.addWidget(self.node_opacity)
        ctl_box.addLayout(op_row)

        btn_up = QPushButton(tr('Move Up'))
        btn_up.clicked.connect(lambda: self._move_node(-1))
        btn_dn = QPushButton(tr('Move Down'))
        btn_dn.clicked.connect(lambda: self._move_node(1))
        btn_kf = QPushButton(tr('Add Start -> End Keyframe Sweep'))
        btn_kf.clicked.connect(self._add_node_keyframe_sweep)
        btn_kf_clr = QPushButton(tr('Clear Node Keyframes'))
        btn_kf_clr.clicked.connect(self._clear_node_keyframes)
        btn_rm = QPushButton(tr('Remove Selected Node'))
        btn_rm.clicked.connect(self._remove_node)
        btn_clr = QPushButton(tr('Clear All Live FX'))
        btn_clr.clicked.connect(self._clear_stack)
        for b in (btn_up, btn_dn, btn_kf, btn_kf_clr, btn_rm, btn_clr):
            ctl_box.addWidget(b)
        ctl_box.addStretch(1)
        mid.addLayout(ctl_box, 1)
        layout.addLayout(mid, 1)

        btn_commit = QPushButton(tr('Apply Non-Destructive Live FX Stack to Timeline Clip (1 Undo)'))
        btn_commit.clicked.connect(self._commit_stack)
        layout.addWidget(btn_commit)
        return tab

    def _reload_stack_list(self):
        self.node_list.clear()
        label_map = dict(LIVE_FX_KINDS)
        for idx, node in enumerate(self._stack.nodes, 1):
            state = 'ON' if node.enabled else 'OFF'
            kf_tag = f' · {len(node.keyframes)} KF' if node.keyframes else ''
            item = QListWidgetItem(f'{idx}. [{state}] {tr(label_map.get(node.kind, node.kind))} ({int(node.opacity * 100)}%{kf_tag})')
            item.setData(Qt.ItemDataRole.UserRole, node.id)
            self.node_list.addItem(item)
        if self.node_list.count() > 0:
            self.node_list.setCurrentRow(self.node_list.count() - 1)

    def _selected_node_id(self) -> str | None:
        it = self.node_list.currentItem()
        return str(it.data(Qt.ItemDataRole.UserRole)) if it is not None else None

    def _sync_selected_node_controls(self):
        nid = self._selected_node_id()
        node = next((n for n in self._stack.nodes if n.id == nid), None)
        if node is None:
            return
        self.node_enabled.blockSignals(True); self.node_enabled.setChecked(node.enabled); self.node_enabled.blockSignals(False)
        self.node_opacity.blockSignals(True); self.node_opacity.setValue(node.opacity); self.node_opacity.blockSignals(False)

    def _add_node(self):
        kind = str(self.kind_combo.currentData() or 'cst_transform')
        node = LiveFxNode(kind=kind, params=default_params_for_kind(kind))
        self._stack = self._stack.with_added(node)
        self._reload_stack_list()
        self._refresh_stack_preview()

    def _update_selected_node(self):
        nid = self._selected_node_id()
        if not nid:
            return
        self._stack = self._stack.with_updated(nid, enabled=self.node_enabled.isChecked(), opacity=self.node_opacity.value())
        row = self.node_list.currentRow()
        self._reload_stack_list()
        if 0 <= row < self.node_list.count():
            self.node_list.setCurrentRow(row)
        self._refresh_stack_preview()

    def _move_node(self, delta: int):
        nid = self._selected_node_id()
        if not nid:
            return
        self._stack = self._stack.with_moved(nid, delta)
        self._reload_stack_list()
        self._refresh_stack_preview()

    def _add_node_keyframe_sweep(self):
        nid = self._selected_node_id()
        node = next((n for n in self._stack.nodes if n.id == nid), None)
        if node is None:
            return
        dur = max(24, int(getattr(self._clip, 'duration', 90) or 90))
        if node.kind == 'callout_loupe':
            kfs = (
                {'frame': 0, 'params': {'target_x': 0.30, 'target_y': 0.45, 'zoom_factor': 2.0}, 'easing': 'ease_in_out'},
                {'frame': dur, 'params': {'target_x': 0.70, 'target_y': 0.50, 'zoom_factor': 3.2}, 'easing': 'ease_in_out'},
            )
        elif node.kind == 'bokeh_tilt_shift':
            kfs = (
                {'frame': 0, 'params': {'focus_x': 0.25, 'focus_radius': 0.22, 'blur_radius': 22.0}, 'easing': 'ease_in_out'},
                {'frame': dur, 'params': {'focus_x': 0.75, 'focus_radius': 0.34, 'blur_radius': 14.0}, 'easing': 'ease_in_out'},
            )
        elif node.kind in ('camera_shake', 'retro_glitch'):
            kfs = (
                {'frame': 0, 'params': {'intensity': 0.15}, 'easing': 'ease_in'},
                {'frame': dur // 2, 'params': {'intensity': 0.90}, 'easing': 'ease_out'},
                {'frame': dur, 'params': {'intensity': 0.20}, 'easing': 'ease_in_out'},
            )
        else:
            kfs = (
                {'frame': 0, 'params': {'exposure_ev': -0.35}, 'easing': 'ease_in_out'},
                {'frame': dur, 'params': {'exposure_ev': 0.35}, 'easing': 'ease_in_out'},
            )
        self._stack = self._stack.with_updated(node.id, keyframes=kfs)
        self._reload_stack_list()
        self._refresh_stack_preview()
        self.status_lbl.setText(tr('Added animated keyframe sweep ({n} keyframes) to selected Live FX node.', n=len(kfs)))

    def _clear_node_keyframes(self):
        nid = self._selected_node_id()
        if not nid:
            return
        self._stack = self._stack.with_updated(nid, keyframes=())
        self._reload_stack_list()
        self._refresh_stack_preview()

    def _remove_node(self):
        nid = self._selected_node_id()
        if not nid:
            return
        self._stack = self._stack.with_removed(nid)
        self._reload_stack_list()
        self._refresh_stack_preview()

    def _clear_stack(self):
        self._stack = LiveFxStack()
        self._reload_stack_list()
        self._refresh_stack_preview()

    def _refresh_stack_preview(self):
        out = apply_live_fx_stack_rgb(self._sample_rgb, self._stack, frame_idx=15, fps=30.0)
        self.stack_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 200, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _commit_stack(self):
        clip = self._resolve_target_clip()
        if clip is None:
            QMessageBox.information(self, tr('Live Non-Destructive Clip FX Stack'), tr('Please place a video clip on the timeline first.'))
            return
        stk = self._stack if not self._stack.is_default() else None
        self._window.edit(lambda: self._window.editor.update_clip(clip.id, live_fx_stack=stk))
        if hasattr(self._window, '_sync_canvas_gizmo'):
            self._window._sync_canvas_gizmo()
        self.status_lbl.setText(tr('Committed {n} non-destructive Live FX node(s) onto timeline clip (1 Undo).', n=len(self._stack.nodes)))

    # --- Tab 2: Portrait Digital Makeup & Hair / Catchlight ---
    def _build_makeup_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.mk_preview = QLabel()
        self.mk_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mk_preview.setMinimumHeight(205)
        self.mk_preview.setStyleSheet('background:#07080B; border:1px solid #262C3C; border-radius:6px;')
        layout.addWidget(self.mk_preview)

        form = QFormLayout()
        r_lip = QHBoxLayout()
        self.mk_lip = QDoubleSpinBox(); self.mk_lip.setRange(0.0, 1.0); self.mk_lip.setSingleStep(0.1); self.mk_lip.setValue(0.45)
        self.mk_lip_hex = QLineEdit('#C84B5A')
        self.mk_lip_fin = QComboBox()
        for k, lbl in LIPSTICK_FINISHES:
            self.mk_lip_fin.addItem(tr(lbl), k)
        r_lip.addWidget(self.mk_lip); r_lip.addWidget(self.mk_lip_hex); r_lip.addWidget(self.mk_lip_fin, 1)
        form.addRow(tr('Lipstick Strength / Shade / Finish'), r_lip)

        r_face = QHBoxLayout()
        self.mk_blush = QDoubleSpinBox(); self.mk_blush.setRange(0.0, 1.0); self.mk_blush.setSingleStep(0.1); self.mk_blush.setValue(0.28)
        self.mk_shadow = QDoubleSpinBox(); self.mk_shadow.setRange(0.0, 1.0); self.mk_shadow.setSingleStep(0.1); self.mk_shadow.setValue(0.22)
        self.mk_catch = QDoubleSpinBox(); self.mk_catch.setRange(0.0, 1.0); self.mk_catch.setSingleStep(0.1); self.mk_catch.setValue(0.50)
        r_face.addWidget(QLabel(tr('Blush'))); r_face.addWidget(self.mk_blush)
        r_face.addWidget(QLabel(tr('Eyeshadow'))); r_face.addWidget(self.mk_shadow)
        r_face.addWidget(QLabel(tr('Catchlight'))); r_face.addWidget(self.mk_catch)
        form.addRow(tr('Cheek & Eye Makeup'), r_face)

        r_hair = QHBoxLayout()
        self.mk_hair = QDoubleSpinBox(); self.mk_hair.setRange(0.0, 1.0); self.mk_hair.setSingleStep(0.1); self.mk_hair.setValue(0.0)
        self.mk_hair_hex = QLineEdit('#5E3828')
        r_hair.addWidget(QLabel(tr('Tint Strength'))); r_hair.addWidget(self.mk_hair)
        r_hair.addWidget(QLabel(tr('Hair Color Hex'))); r_hair.addWidget(self.mk_hair_hex)
        form.addRow(tr('Hair Color Tint'), r_hair)

        r_ext1 = QHBoxLayout()
        self.mk_brow = QDoubleSpinBox(); self.mk_brow.setRange(0.0, 1.0); self.mk_brow.setSingleStep(0.1); self.mk_brow.setValue(0.0)
        self.mk_liner = QDoubleSpinBox(); self.mk_liner.setRange(0.0, 1.0); self.mk_liner.setSingleStep(0.1); self.mk_liner.setValue(0.0)
        self.mk_contacts = QDoubleSpinBox(); self.mk_contacts.setRange(0.0, 1.0); self.mk_contacts.setSingleStep(0.1); self.mk_contacts.setValue(0.0)
        self.mk_contacts_hex = QLineEdit('#4F83B8')
        self.mk_contacts_hex.setMaximumWidth(78)
        r_ext1.addWidget(QLabel(tr('Eyebrow'))); r_ext1.addWidget(self.mk_brow)
        r_ext1.addWidget(QLabel(tr('Eyeliner'))); r_ext1.addWidget(self.mk_liner)
        r_ext1.addWidget(QLabel(tr('Contacts'))); r_ext1.addWidget(self.mk_contacts); r_ext1.addWidget(self.mk_contacts_hex)
        form.addRow(tr('Brow / Liner / Contacts'), r_ext1)

        r_ext2 = QHBoxLayout()
        self.mk_contour = QDoubleSpinBox(); self.mk_contour.setRange(0.0, 1.0); self.mk_contour.setSingleStep(0.1); self.mk_contour.setValue(0.0)
        self.mk_aegyo = QDoubleSpinBox(); self.mk_aegyo.setRange(0.0, 1.0); self.mk_aegyo.setSingleStep(0.1); self.mk_aegyo.setValue(0.0)
        self.mk_found = QDoubleSpinBox(); self.mk_found.setRange(0.0, 1.0); self.mk_found.setSingleStep(0.1); self.mk_found.setValue(0.0)
        r_ext2.addWidget(QLabel(tr('Contour'))); r_ext2.addWidget(self.mk_contour)
        r_ext2.addWidget(QLabel(tr('Aegyo-Sal'))); r_ext2.addWidget(self.mk_aegyo)
        r_ext2.addWidget(QLabel(tr('Foundation'))); r_ext2.addWidget(self.mk_found)
        form.addRow(tr('Sculpt & Complexion'), r_ext2)
        layout.addLayout(form)

        for w in (self.mk_lip, self.mk_blush, self.mk_shadow, self.mk_catch, self.mk_hair,
                  self.mk_brow, self.mk_liner, self.mk_contacts, self.mk_contour, self.mk_aegyo, self.mk_found):
            w.valueChanged.connect(self._refresh_makeup_preview)
        self.mk_lip_fin.currentIndexChanged.connect(self._refresh_makeup_preview)
        self.mk_lip_hex.textChanged.connect(self._refresh_makeup_preview)
        self.mk_hair_hex.textChanged.connect(self._refresh_makeup_preview)
        self.mk_contacts_hex.textChanged.connect(self._refresh_makeup_preview)

        act = QHBoxLayout()
        btn_live = QPushButton(tr('Attach Makeup as Live Non-Destructive Clip FX'))
        btn_live.clicked.connect(self._attach_makeup_live)
        btn_mp4 = QPushButton(tr('Render Portrait Makeup MP4 & Import'))
        btn_mp4.clicked.connect(self._render_makeup_mp4)
        act.addWidget(btn_live)
        act.addWidget(btn_mp4)
        layout.addLayout(act)
        return tab

    def _makeup_cfg(self) -> PortraitMakeupConfig:
        return PortraitMakeupConfig(
            lipstick=self.mk_lip.value(),
            lipstick_hex=self.mk_lip_hex.text().strip() or '#C84B5A',
            lipstick_finish=str(self.mk_lip_fin.currentData() or 'velvet'),
            blush=self.mk_blush.value(),
            eyeshadow=self.mk_shadow.value(),
            catchlight=self.mk_catch.value(),
            hair_tint=self.mk_hair.value(),
            hair_hex=self.mk_hair_hex.text().strip() or '#5E3828',
            eyebrow=self.mk_brow.value(),
            eyeliner=self.mk_liner.value(),
            contacts=self.mk_contacts.value(),
            contacts_hex=self.mk_contacts_hex.text().strip() or '#4F83B8',
            contour=self.mk_contour.value(),
            aegyo_sal=self.mk_aegyo.value(),
            foundation=self.mk_found.value(),
        )

    def _refresh_makeup_preview(self):
        out = apply_portrait_makeup_rgb(self._sample_rgb, self._makeup_cfg())
        self.mk_preview.setPixmap(_rgb_to_pixmap(out).scaled(420, 200, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _attach_makeup_live(self):
        cfg = self._makeup_cfg()
        node = LiveFxNode(kind='portrait_makeup', params={
            'lipstick': cfg.lipstick, 'lipstick_hex': cfg.lipstick_hex, 'lipstick_finish': cfg.lipstick_finish,
            'blush': cfg.blush, 'eyeshadow': cfg.eyeshadow, 'catchlight': cfg.catchlight,
            'hair_tint': cfg.hair_tint, 'hair_hex': cfg.hair_hex,
            'eyebrow': cfg.eyebrow, 'eyeliner': cfg.eyeliner,
            'contacts': cfg.contacts, 'contacts_hex': cfg.contacts_hex,
            'contour': cfg.contour, 'aegyo_sal': cfg.aegyo_sal, 'foundation': cfg.foundation,
        })
        self._stack = self._stack.with_added(node)
        self._reload_stack_list()
        self._commit_stack()

    def _render_makeup_mp4(self):
        if not self._video_media:
            QMessageBox.information(self, tr('Portrait Digital Makeup & Hair'), tr('Please import a video clip first.'))
            return
        m = self._video_media[0]
        out = _live_fx_out_dir(self._window) / f'{Path(m.path).stem}_makeup_{uuid4().hex[:6]}.mp4'
        try:
            render_portrait_makeup_video(m.path, out, self._makeup_cfg())
            probed = probe(out)
            media = replace(probed, path=str(out.resolve()), name=f'{out.stem} [Makeup]{out.suffix}')
            self._window.edit(lambda: self._window.editor.add_media(media))
            self.status_lbl.setText(tr('Portrait makeup video rendered & imported -> {name}', name=out.name))
        except Exception as exc:
            QMessageBox.warning(self, tr('Portrait Digital Makeup & Hair'), str(exc))


def open_live_fx_stack_dialog(window, initial_tab: int = 0) -> None:
    dlg = LiveFxStackStudioDialog(window, initial_tab=initial_tab)
    dlg.exec()

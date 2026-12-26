"""Mask, Opacity, Blend Mode & Spatial Keying inspector panel."""
from __future__ import annotations

import copy

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog, QHBoxLayout, QListWidgetItem, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .clip_composite import ClipComposite
from .clip_mask import (
    BLEND_MODES, ClipMask, MASK_SHAPES, SPATIAL_KEY_MODES, SpatialKeySettings,
)
from .color_widgets import ResolveSliderBar
from .i18n import locale_events, tr, tr_error
from .i18n_widgets import QCheckBox, QGroupBox, QLabel
from .ui_asset_gallery import AssetGallery, TITLE
from .ui_card_icons import mask_shape_icon


_MASK_SHAPE_SPECS = (
    ('none', 'No mask', 'Disable clip video mask'),
    ('ellipse', 'Mask ellipse', 'Circular / elliptical feathered alpha mask'),
    ('rectangle', 'Mask rectangle', 'Rectangular mask with adjustable corner roundness'),
    ('linear', 'Linear wipe', 'Smooth linear gradient split / wipe mask'),
    ('mirror', 'Mirror Band', 'Dual-edge symmetric cinema band mask'),
    ('heart', 'Heart', 'Heart-shaped romantic portrait mask'),
    ('star', 'Star', '5-point radial star mask'),
)

_BLEND_MODE_SPECS = (
    ('normal', 'Normal'),
    ('screen', 'Screen'),
    ('multiply', 'Multiply'),
    ('overlay', 'Overlay'),
    ('lighten', 'Lighten'),
    ('darken', 'Darken'),
    ('addition', 'Additive'),
)

_SKEY_MODE_SPECS = (
    ('none', 'Off', 'Disable spatial keying on this clip'),
    ('chroma', 'Chroma Key', 'Green/blue screen chroma keying with spill suppression'),
    ('luma', 'Luma Key', 'Key out dark or bright backgrounds (sparks, smoke, anime flashes)'),
    ('color_key', 'Color Key', 'Exact RGB color keying for graphics and flat backgrounds'),
)


class MaskKeyPanelMixin:
    """3rd sub-tab inside Picture inspector: Opacity/Blend + Video Mask + Spatial Keying + HSL Qualifier."""

    def build_mask_key_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName('maskKeyPanel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self._mk_syncing = False

        # ── 1. Opacity & Blend Mode Card ─────────────────────────────────────
        comp_box = QGroupBox(tr('Opacity & Blend Mode'))
        comp_box.setToolTip(tr('Real alpha opacity & blend compositing over lower video tracks (Screen, Multiply, Overlay, etc.).'))
        comp_v = QVBoxLayout(comp_box)
        comp_v.setSpacing(5)

        op_hdr = QHBoxLayout(); op_hdr.setContentsMargins(0, 0, 0, 0)
        op_lbl = QLabel(tr('Opacity'))
        self.mk_opacity_label = QLabel('100%')
        self.mk_opacity_label.setObjectName('sectionHint')
        op_hdr.addWidget(op_lbl, 1); op_hdr.addWidget(self.mk_opacity_label)
        comp_v.addLayout(op_hdr)

        self.mk_opacity_slider = ResolveSliderBar(0.0, 100.0, 100.0, step=1.0, accent='#b99eff')
        self.mk_opacity_slider.setToolTip(tr('Clip picture opacity (0% transparent to 100% opaque). Double-click to reset to 100%.'))
        self.mk_opacity_slider.previewed.connect(lambda v: self.mk_opacity_label.setText(f'{int(round(v))}%'))
        self.mk_opacity_slider.committed.connect(self._on_mk_opacity_committed)
        comp_v.addWidget(self.mk_opacity_slider)

        self.mk_blend_buttons: dict[str, QPushButton] = {}
        for row_specs in (_BLEND_MODE_SPECS[:4], _BLEND_MODE_SPECS[4:]):
            brow = QHBoxLayout(); brow.setSpacing(3); brow.setContentsMargins(0, 0, 0, 0)
            for bkey, blbl in row_specs:
                btn = self._button(tr(blbl), lambda _=False, k=bkey: self.apply_blend_mode(k))
                btn.setObjectName('soundCatChip')
                btn.setCheckable(True)
                btn.setChecked(bkey == 'normal')
                btn.setMinimumWidth(0)
                btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                btn.setToolTip(tr('Blend mode: {mode}', mode=tr(blbl)))
                brow.addWidget(btn, 1)
                self.mk_blend_buttons[bkey] = btn
            comp_v.addLayout(brow)
        layout.addWidget(comp_box)

        # ── 2. Video Mask Card (Power-Window-Style Alpha Mask) ───────
        mask_box = QGroupBox(tr('Video Mask'))
        mask_box.setToolTip(tr('Shape alpha mask with feathering, rotation and invert; reveals lower video tracks smoothly.'))
        mask_v = QVBoxLayout(mask_box)
        mask_v.setSpacing(5)

        self.mask_shape_gallery = AssetGallery(
            'maskShapeGallery', no_plus=True, min_cell_w=64, max_cols=4, max_rows=2,
        )
        self.mask_shape_gallery.setAccessibleName(tr('Mask shapes'))
        self._populate_mask_shapes()
        self.mask_shape_gallery.itemClicked.connect(self._on_mask_shape_clicked)
        self.mask_shape_gallery.itemActivated.connect(self._on_mask_shape_clicked)
        mask_v.addWidget(self.mask_shape_gallery)

        pro_mask_row = QHBoxLayout(); pro_mask_row.setContentsMargins(0, 2, 0, 0); pro_mask_row.setSpacing(4)
        self.bezier_pen_mask_button = self._button(tr('Bezier Pen Mask…'), self.open_bezier_mask_dialog)
        self.bezier_pen_mask_button.setObjectName('soundCatChip')
        self.bezier_pen_mask_button.setMinimumWidth(0)
        self.bezier_pen_mask_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.bezier_pen_mask_button.setToolTip(tr('Draw a freeform cubic Bezier spline mask with tangent handles and frame-by-frame rotoscope keyframes.'))
        self.planar_tracker_button = self._button(tr('Planar Tracker…'), self.open_planar_tracker_dialog)
        self.planar_tracker_button.setObjectName('soundCatChip')
        self.planar_tracker_button.setMinimumWidth(0)
        self.planar_tracker_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.planar_tracker_button.setToolTip(tr('Track a 4-point planar surface (screen, billboard, book) with homography corner-pin replacement.'))
        pro_mask_row.addWidget(self.bezier_pen_mask_button, 1)
        pro_mask_row.addWidget(self.planar_tracker_button, 1)
        mask_v.addLayout(pro_mask_row)

        self.mask_sliders: dict[str, ResolveSliderBar] = {}
        self.mask_value_labels: dict[str, QLabel] = {}
        self._mask_specs = (
            ('center_x', 'Center X', 0.0, 1.0, 0.5, 0.01, '%', '#9c7dff'),
            ('center_y', 'Center Y', 0.0, 1.0, 0.5, 0.01, '%', '#9c7dff'),
            ('width', 'Width', 0.02, 2.0, 0.6, 0.02, '%', '#7fa8ff'),
            ('height', 'Height', 0.02, 2.0, 0.6, 0.02, '%', '#7fa8ff'),
            ('rotation', 'Rotation', -180.0, 180.0, 0.0, 1.0, '°', '#63d8ff'),
            ('feather', 'Feather', 0.0, 1.0, 0.05, 0.01, '%', '#f094c8'),
            ('roundness', 'Corner Radius', 0.0, 1.0, 0.0, 0.02, '%', '#ffd166'),
        )
        self.mask_param_box = QWidget()
        mp_v = QVBoxLayout(self.mask_param_box); mp_v.setContentsMargins(0, 0, 0, 0); mp_v.setSpacing(4)
        for key, label, lo, hi, neut, step, unit, accent in self._mask_specs:
            hdr = QHBoxLayout(); hdr.setContentsMargins(0, 0, 0, 0)
            l_name = QLabel(tr(label))
            l_val = QLabel('')
            l_val.setObjectName('sectionHint')
            hdr.addWidget(l_name, 1); hdr.addWidget(l_val)
            mp_v.addLayout(hdr)
            sl = ResolveSliderBar(lo, hi, neut, step=step, accent=accent)
            sl.setToolTip(tr('Drag to adjust; double-click to reset to default.'))
            sl.previewed.connect(lambda v, k=key, u=unit: self._set_mk_val_text(self.mask_value_labels[k], v, u))
            sl.committed.connect(lambda v, k=key: self._commit_mask_field(k, v))
            mp_v.addWidget(sl)
            self.mask_sliders[key] = sl
            self.mask_value_labels[key] = l_val

        m_act = QHBoxLayout(); m_act.setContentsMargins(0, 2, 0, 0); m_act.setSpacing(4)
        self.mask_invert_check = QCheckBox(tr('Invert mask'))
        self.mask_invert_check.setMinimumWidth(0)
        self.mask_invert_check.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mask_invert_check.toggled.connect(lambda chk: self._commit_mask_field('invert', bool(chk)))
        self.mask_reset_button = self._button(tr('Reset mask'), self.reset_clip_mask)
        self.mask_reset_button.setObjectName('soundCatChip')
        self.mask_reset_button.setMinimumWidth(0)
        self.mask_reset_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        m_act.addWidget(self.mask_invert_check, 1); m_act.addWidget(self.mask_reset_button, 1)
        mp_v.addLayout(m_act)
        self.mask_track_button = self._button(tr('Track object'), self.track_mask_object, True)
        self.mask_track_button.setToolTip(tr(
            'Track the position of a static mask. Size stays fixed. Review every frame. This does not guarantee redaction.'))
        mp_v.addWidget(self.mask_track_button)
        row = QHBoxLayout()
        self.mask_previous = self._button('‹', lambda: self._jump_mask_key(-1))
        self.mask_next = self._button('›', lambda: self._jump_mask_key(1))
        self.mask_previous.setToolTip(tr('Previous mask key'))
        self.mask_next.setToolTip(tr('Next mask key'))
        self.mask_key_status = QLabel('')
        self.mask_key_status.setWordWrap(True)
        for button in (self.mask_previous, self.mask_next):
            button.setFixedWidth(32)
        row.addWidget(self.mask_previous)
        row.addWidget(self.mask_key_status, 1)
        row.addWidget(self.mask_next)
        mp_v.addLayout(row)
        key_actions = QHBoxLayout()
        self.mask_add_key = self._button(tr('Add key'), lambda: self._edit_mask_key('add'))
        self.mask_delete_key = self._button(tr('Remove key'), lambda: self._edit_mask_key('remove'))
        self.mask_clear_keys = self._button(tr('Clear path'), lambda: self._edit_mask_key('clear'))
        for button in (self.mask_add_key, self.mask_delete_key, self.mask_clear_keys):
            button.setMinimumWidth(0)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.setObjectName('soundCatChip')
            key_actions.addWidget(button, 1)
        mp_v.addLayout(key_actions)
        mask_v.addWidget(self.mask_param_box)
        layout.addWidget(mask_box)

        # ── 3. Spatial Keying Card (Chroma / Luma / Color Key + Despill) ─────
        key_box = QGroupBox(tr('Spatial Keying'))
        key_box.setToolTip(tr('Real Chroma Key (with green/blue Despill), Luma Key, and RGB Color Key compositing over lower video.'))
        key_v = QVBoxLayout(key_box)
        key_v.setSpacing(5)

        self.skey_mode_buttons: dict[str, QPushButton] = {}
        for row_specs in (_SKEY_MODE_SPECS[:2], _SKEY_MODE_SPECS[2:]):
            krow = QHBoxLayout(); krow.setSpacing(3); krow.setContentsMargins(0, 0, 0, 0)
            for mkey, mlbl, mtip in row_specs:
                btn = self._button(tr(mlbl), lambda _=False, m=mkey: self.apply_spatial_key_mode(m))
                btn.setObjectName('soundCatChip')
                btn.setCheckable(True)
                btn.setChecked(mkey == 'none')
                btn.setMinimumWidth(0)
                btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                btn.setToolTip(tr(mtip))
                krow.addWidget(btn, 1)
                self.skey_mode_buttons[mkey] = btn
            key_v.addLayout(krow)

        # Quick color chips for Chroma / Color key
        self.skey_chroma_box = QWidget()
        ch_v = QVBoxLayout(self.skey_chroma_box); ch_v.setContentsMargins(0, 2, 0, 0); ch_v.setSpacing(4)
        col_row = QHBoxLayout(); col_row.setSpacing(3); col_row.setContentsMargins(0, 0, 0, 0)
        for hex_c, clbl in (('#00b140', 'Green'), ('#0047ab', 'Blue'), ('#d62828', 'Red')):
            cbtn = self._button(tr(clbl), lambda _=False, hx=hex_c: self._commit_skey_field('key_color', hx))
            cbtn.setObjectName('soundCatChip')
            cbtn.setMinimumWidth(0)
            cbtn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            col_row.addWidget(cbtn, 1)
        self.skey_pick_color_btn = self._button(tr('Pick…'), self._pick_spatial_key_color)
        self.skey_pick_color_btn.setObjectName('soundCatChip')
        self.skey_pick_color_btn.setMinimumWidth(0)
        self.skey_pick_color_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        col_row.addWidget(self.skey_pick_color_btn, 1)
        ch_v.addLayout(col_row)

        self.skey_sliders: dict[str, ResolveSliderBar] = {}
        self.skey_value_labels: dict[str, QLabel] = {}
        for skey, slbl, lo, hi, neut, step, acc in (
            ('similarity', 'Similarity', 0.01, 1.0, 0.25, 0.01, '#4ee0b0'),
            ('blend', 'Edge Softness', 0.0, 1.0, 0.12, 0.01, '#63d8ff'),
            ('despill', 'Despill', 0.0, 1.0, 0.35, 0.02, '#b99eff'),
        ):
            hdr = QHBoxLayout(); hdr.setContentsMargins(0, 0, 0, 0)
            l_name = QLabel(tr(slbl))
            l_val = QLabel('')
            l_val.setObjectName('sectionHint')
            hdr.addWidget(l_name, 1); hdr.addWidget(l_val)
            ch_v.addLayout(hdr)
            sl = ResolveSliderBar(lo, hi, neut, step=step, accent=acc)
            sl.previewed.connect(lambda v, k=skey: self._set_mk_val_text(self.skey_value_labels[k], v, '%'))
            sl.committed.connect(lambda v, k=skey: self._commit_skey_field(k, v))
            ch_v.addWidget(sl)
            self.skey_sliders[skey] = sl
            self.skey_value_labels[skey] = l_val
        key_v.addWidget(self.skey_chroma_box)

        # Luma key sliders
        self.skey_luma_box = QWidget()
        lu_v = QVBoxLayout(self.skey_luma_box); lu_v.setContentsMargins(0, 2, 0, 0); lu_v.setSpacing(4)
        for skey, slbl, lo, hi, neut, step, acc in (
            ('luma_threshold', 'Luma Threshold', 0.0, 1.0, 0.15, 0.01, '#ffd166'),
            ('luma_tolerance', 'Luma Tolerance', 0.0, 1.0, 0.12, 0.01, '#ffb266'),
            ('luma_softness', 'Luma Softness', 0.0, 1.0, 0.08, 0.01, '#b99eff'),
        ):
            hdr = QHBoxLayout(); hdr.setContentsMargins(0, 0, 0, 0)
            l_name = QLabel(tr(slbl))
            l_val = QLabel('')
            l_val.setObjectName('sectionHint')
            hdr.addWidget(l_name, 1); hdr.addWidget(l_val)
            lu_v.addLayout(hdr)
            sl = ResolveSliderBar(lo, hi, neut, step=step, accent=acc)
            sl.previewed.connect(lambda v, k=skey: self._set_mk_val_text(self.skey_value_labels[k], v, '%'))
            sl.committed.connect(lambda v, k=skey: self._commit_skey_field(k, v))
            lu_v.addWidget(sl)
            self.skey_sliders[skey] = sl
            self.skey_value_labels[skey] = l_val
        key_v.addWidget(self.skey_luma_box)

        k_act = QHBoxLayout(); k_act.setContentsMargins(0, 2, 0, 0); k_act.setSpacing(4)
        self.skey_invert_check = QCheckBox(tr('Invert key'))
        self.skey_invert_check.setMinimumWidth(0)
        self.skey_invert_check.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.skey_invert_check.toggled.connect(lambda chk: self._commit_skey_field('invert', bool(chk)))
        self.skey_reset_button = self._button(tr('Reset key'), self.reset_clip_spatial_key)
        self.skey_reset_button.setObjectName('soundCatChip')
        self.skey_reset_button.setMinimumWidth(0)
        self.skey_reset_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        k_act.addWidget(self.skey_invert_check, 1); k_act.addWidget(self.skey_reset_button, 1)
        key_v.addLayout(k_act)
        layout.addWidget(key_box)

        # ── 3b. AI Transparent Portrait Cutout Card (Multi-Track Alpha Overlay) ──
        from .ui_studio_widgets import ToggleSwitch
        cut_box = QGroupBox(tr('AI Portrait Cutout'))
        cut_box.setToolTip(tr('One-click no-green-screen AI portrait cutout with transparent alpha compositing over lower video tracks.'))
        cut_v = QVBoxLayout(cut_box); cut_v.setSpacing(5)
        self.mk_cutout_toggle = ToggleSwitch(tr('Enable transparent cutout'), switch_on_right=True)
        self.mk_cutout_toggle.setMinimumWidth(0)
        self.mk_cutout_toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mk_cutout_toggle.toggled.connect(self._toggle_mask_portrait_cutout)
        cut_v.addWidget(self.mk_cutout_toggle)
        cut_row = QHBoxLayout(); cut_row.setSpacing(4); cut_row.setContentsMargins(0, 0, 0, 0)
        self.mk_cutout_strength = ResolveSliderBar(0.0, 1.0, 1.0, step=0.05, accent='#2DD4BF')
        self.mk_cutout_strength.setAccessibleName(tr('Cutout strength'))
        self.mk_cutout_strength.committed.connect(self._commit_mask_portrait_cutout_strength)
        self.mk_cutout_refine_btn = self._button(tr('Refine cutout…'), self._refine_cutout)
        self.mk_cutout_refine_btn.setObjectName('soundCatChip')
        self.mk_cutout_refine_btn.setMinimumWidth(0)
        self.mk_cutout_refine_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        cut_row.addWidget(self.mk_cutout_strength, 2)
        cut_row.addWidget(self.mk_cutout_refine_btn, 1)
        cut_v.addLayout(cut_row)
        layout.addWidget(cut_box)

        # ── 4. HSL Spatial Qualifier & Animated Power Window Card ────────────
        dav_box = QGroupBox(tr('HSL Qualifier & Window'))
        dav_box.setToolTip(tr('Precision 3D/HSL color-space isolation + keyframed Ellipse/Rectangle Power Window inside the float32 color engine.'))
        dav_v = QVBoxLayout(dav_box); dav_v.setSpacing(5)
        self.mk_qualifier_status = QLabel(tr('HSL Qualifier: Off'))
        self.mk_qualifier_status.setObjectName('sectionHint')
        dav_v.addWidget(self.mk_qualifier_status)
        dav_row = QHBoxLayout(); dav_row.setSpacing(4); dav_row.setContentsMargins(0, 0, 0, 0)
        self.mk_open_qualifier_btn = self._button(tr('HSL Qualifier…'), self.open_qualifier)
        self.mk_open_window_btn = self._button(tr('Power Window…'), self.open_window_animation)
        from .ui_object_tracking import open_object_tracker
        self.mk_object_tracker_btn = self._button(tr('Object Tracker…'), lambda: open_object_tracker(self))
        for btn in (self.mk_open_qualifier_btn, self.mk_open_window_btn, self.mk_object_tracker_btn):
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        dav_row.addWidget(self.mk_open_qualifier_btn, 1); dav_row.addWidget(self.mk_open_window_btn, 1)
        dav_v.addLayout(dav_row)
        dav_v.addWidget(self.mk_object_tracker_btn)
        layout.addWidget(dav_box)

        layout.addStretch()
        locale_events.changed.connect(self._retranslate_mask_key_panel)
        return panel

    @staticmethod
    def _set_mk_val_text(lbl: QLabel, value: float, unit: str) -> None:
        if unit == '°':
            lbl.setText(f'{int(round(value))}°')
        else:
            lbl.setText(f'{int(round(value * 100))}%')

    def _populate_mask_shapes(self) -> None:
        self.mask_shape_gallery.clear()
        for key, label, tip in _MASK_SHAPE_SPECS:
            item = QListWidgetItem(mask_shape_icon(key), tr(label))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setData(TITLE, tr(label))
            item.setToolTip(tr(tip))
            self.mask_shape_gallery.addItem(item)
        self.mask_shape_gallery.reflow()

    def _retranslate_mask_key_panel(self) -> None:
        if hasattr(self, 'mask_shape_gallery'):
            self._populate_mask_shapes()
            self.refresh_mask_key_controls()

    def _selected_mask_clip(self):
        c = self.selected_parameter_clip()
        if c is None or not self.project.is_video_track(c.track):
            return None
        media = next((m for m in self.project.media if m.id == c.media_id), None)
        return c if (media and media.has_video) else None

    def refresh_mask_key_controls(self) -> None:
        if not hasattr(self, 'mask_shape_gallery'):
            return
        c = self._selected_mask_clip()
        locked = bool(c and self.project.is_track_edit_locked(c.track))
        editable = c is not None and not locked
        self._mk_syncing = True
        try:
            comp = c.composite if c else ClipComposite()
            mask = c.mask if c else ClipMask()
            skey = c.spatial_key if c else SpatialKeySettings()

            # Opacity & Blend Mode
            op_pct = round(float(comp.opacity) * 100.0, 1)
            self.mk_opacity_slider.set_value(op_pct)
            self.mk_opacity_slider.setEnabled(editable)
            self.mk_opacity_label.setText(f'{int(round(op_pct))}%')
            for bkey, btn in self.mk_blend_buttons.items():
                btn.blockSignals(True)
                btn.setChecked(bkey == comp.blend_mode)
                btn.setEnabled(editable)
                btn.blockSignals(False)

            # Mask shapes & parameters
            self.mask_shape_gallery.setEnabled(editable)
            for row in range(self.mask_shape_gallery.count()):
                if self.mask_shape_gallery.item(row).data(Qt.ItemDataRole.UserRole) == mask.shape:
                    self.mask_shape_gallery.setCurrentRow(row)
                    break
            mask_on = mask.is_active()
            self.mask_param_box.setVisible(mask_on)
            for key, _lbl, _lo, _hi, _n, _st, unit, _acc in self._mask_specs:
                val = float(getattr(mask, key))
                self.mask_sliders[key].set_value(val)
                self.mask_sliders[key].setEnabled(editable and mask_on)
                self._set_mk_val_text(self.mask_value_labels[key], val, unit)
            self.mask_invert_check.setChecked(bool(mask.invert))
            self.mask_invert_check.setEnabled(editable and mask_on)
            self.mask_reset_button.setEnabled(editable and mask_on)
            self.refresh_mask_position()

            # AI Portrait Cutout sync
            if hasattr(self, 'mk_cutout_toggle'):
                cut_fx = next((e for e in (c.effects if c else ()) if e.kind == 'portrait_cutout'), None)
                cut_on = bool(cut_fx and cut_fx.enabled and cut_fx.amount > 0)
                self.mk_cutout_toggle.blockSignals(True)
                self.mk_cutout_toggle.setChecked(cut_on)
                self.mk_cutout_toggle.setEnabled(editable)
                self.mk_cutout_toggle.blockSignals(False)
                self.mk_cutout_strength.set_value(float(cut_fx.amount) if cut_fx else 1.0)
                self.mk_cutout_strength.setEnabled(editable and cut_on)
                self.mk_cutout_refine_btn.setEnabled(editable and cut_on)

            # Spatial Keying
            for mkey, btn in self.skey_mode_buttons.items():
                btn.blockSignals(True)
                btn.setChecked(mkey == skey.mode)
                btn.setEnabled(editable)
                btn.blockSignals(False)
            self.skey_chroma_box.setVisible(skey.mode in ('chroma', 'color_key'))
            self.skey_luma_box.setVisible(skey.mode == 'luma')
            skey_on = skey.is_active()
            for kname, sl in self.skey_sliders.items():
                val = float(getattr(skey, kname))
                sl.set_value(val)
                sl.setEnabled(editable and skey_on)
                self._set_mk_val_text(self.skey_value_labels[kname], val, '%')
            self.skey_invert_check.setChecked(bool(skey.invert))
            self.skey_invert_check.setEnabled(editable and skey_on)
            self.skey_reset_button.setEnabled(editable and skey_on)
            self.skey_pick_color_btn.setStyleSheet(
                f'QPushButton#soundCatChip {{ border-left: 6px solid {skey.key_color}; }}'
            )

            # HSL Qualifier status
            q_on = bool(c and c.grade.qualifier.enabled)
            win_shape = c.grade.qualifier.window_shape if c else 'none'
            self.mk_qualifier_status.setText(
                tr('HSL Qualifier: Active · Window: {shape}', shape=win_shape) if q_on
                else tr('HSL Qualifier: Off')
            )
            self.mk_open_qualifier_btn.setEnabled(editable)
            self.mk_open_window_btn.setEnabled(editable)
        finally:
            self._mk_syncing = False

    def _on_mk_opacity_committed(self, value_pct: float) -> None:
        if self._mk_syncing:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        updated = copy.deepcopy(c.composite)
        updated.opacity = max(0.0, min(1.0, round(float(value_pct) / 100.0, 4)))
        if updated != c.composite:
            self.edit(lambda: self.editor.update_clip(c.id, composite=updated))

    def apply_blend_mode(self, blend_mode: str) -> None:
        if self._mk_syncing or blend_mode not in BLEND_MODES:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            self.refresh_mask_key_controls()
            return
        updated = copy.deepcopy(c.composite)
        updated.blend_mode = blend_mode
        if updated != c.composite:
            self.edit(lambda: self.editor.update_clip(c.id, composite=updated))
        else:
            self.refresh_mask_key_controls()

    def _on_mask_shape_clicked(self, item: QListWidgetItem) -> None:
        shape = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if shape in MASK_SHAPES:
            self._commit_mask_field('shape', str(shape))

    def refresh_mask_position(self):
        if not hasattr(self, 'mask_add_key') or not hasattr(self, 'timeline'):
            return
        clip = self._selected_mask_clip()
        if not clip or not clip.mask.is_active():
            return
        local = self.timeline.playhead - clip.start
        editable = not self.project.is_track_edit_locked(clip.track) and 0 <= local < clip.duration
        keys = [key.frame for key in clip.mask.center_keys if 0 <= key.frame < clip.duration]
        self.mask_key_status.setText(tr('Position keys · {count}', count=len(keys)))
        self.mask_previous.setEnabled(any(k < local for k in keys))
        self.mask_next.setEnabled(any(k > local for k in keys))
        self.mask_track_button.setEnabled(editable and local < clip.duration-1 and not clip.stabilization.enabled)
        self.mask_add_key.setEnabled(editable and local not in keys and len(clip.mask.center_keys) < 128)
        self.mask_delete_key.setEnabled(editable and local in keys)
        self.mask_clear_keys.setEnabled(editable and bool(clip.mask.center_keys))
        for name, val in zip(('center_x', 'center_y'), clip.mask.center_at(local)):
            self.mask_sliders[name].set_value(val)
            self._set_mk_val_text(self.mask_value_labels[name], val, '%')
            room = local in keys or len(clip.mask.center_keys) < 128
            self.mask_sliders[name].setEnabled((editable and room) or (not clip.mask.center_keys and
                                                                       not self.project.is_track_edit_locked(clip.track)))

    def _jump_mask_key(self, direction):
        clip = self._selected_mask_clip()
        if clip:
            local = self.timeline.playhead - clip.start
            keys = [k.frame for k in clip.mask.center_keys if 0 <= k.frame < clip.duration
                    and (k.frame - local) * direction > 0]
            if keys:
                self.seek_frame(clip.start + (min(keys) if direction > 0 else max(keys)))

    def _edit_mask_key(self, action, *, name=None, value=None):
        from .mask_tracking import set_center
        clip = self._selected_mask_clip()
        if not clip or not clip.mask.is_active() or self.project.is_track_edit_locked(clip.track):
            return
        frame = self.timeline.playhead - clip.start
        if not 0 <= frame < clip.duration:
            return
        updated = copy.deepcopy(clip.mask)
        x, y = updated.center_at(frame)
        if action == 'add':
            if len(updated.center_keys) >= 128 and all(k.frame != frame for k in updated.center_keys):
                self.statusBar().showMessage(tr('Clear some mask keys before tracking.'), 5000)
                return
            updated = set_center(updated, frame, value if name == 'center_x' else x,
                                 value if name == 'center_y' else y)
        else:
            updated.center_keys = [] if action == 'clear' else [k for k in updated.center_keys if k.frame != frame]
            if not updated.center_keys:
                updated.center_x, updated.center_y = x, y
        if updated != clip.mask:
            self.edit(lambda: self.editor.update_clip(clip.id, mask=updated))

    def track_mask_object(self):
        from .mask_tracking import track_mask
        clip = self._selected_mask_clip()
        if (not clip or self.closing or self.jobs or not self._preview_tab_is_current()
                or not clip.mask.is_active() or self.project.is_track_edit_locked(clip.track)):
            return
        from .object_tracking import _identity
        from .ui_object_tracking import apply_checked_tracking
        editor, clip_id = self.editor, clip.id
        context = self._tracking_context(), self.selection_generation
        start = self.timeline.playhead
        snapshot = copy.deepcopy(self.project)

        def current():
            return not self.closing and self.editor is editor and self._preview_tab_is_current()

        def operation(cancel, progress):
            source = _identity(snapshot, clip_id)
            return source, track_mask(snapshot, clip_id, start, cancel, progress)

        def accept(outcome):
            source, updated = outcome
            try:
                if (not current() or context != (self._tracking_context(), self.selection_generation)
                        or self.timeline.playhead != start or self._selected_mask_clip() is not clip
                        or self.project != snapshot or _identity(self.project, clip_id) != source):
                    self.statusBar().showMessage(tr('Tracking discarded. The project, selection or playhead changed. Reopen the tracker.'), 6500)
                    return
                if apply_checked_tracking(self, clip_id, 'mask_position', clip_id, {'mask': updated}):
                    self.statusBar().showMessage(tr('Tracked {count} mask position keys. Size stays fixed. Review every frame.',
                                                    count=len(updated.center_keys)), 7000)
            except Exception as exc:
                self.statusBar().showMessage(tr_error(exc), 6500)

        return self.start_job(tr('Tracking mask position…'), operation, accept, 'mask_tracking', is_current=current)

    def _commit_mask_field(self, field_name: str, value) -> None:
        if self._mk_syncing:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        updated = copy.deepcopy(c.mask)
        if field_name in ('center_x', 'center_y') and updated.center_keys:
            self._edit_mask_key('add', name=field_name, value=value)
            return
        if getattr(updated, field_name) == value:
            return
        setattr(updated, field_name, value)
        self.edit(lambda: self.editor.update_clip(c.id, mask=updated))

    def reset_clip_mask(self) -> None:
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        if not c.mask.is_default():
            self.edit(lambda: self.editor.update_clip(c.id, mask=ClipMask()))

    def apply_spatial_key_mode(self, mode: str) -> None:
        if self._mk_syncing or mode not in SPATIAL_KEY_MODES:
            return
        c = self._selected_mask_clip()
        if c is not None and c.spatial_key.mode == mode:
            self.refresh_mask_key_controls()
            return
        self._commit_skey_field('mode', mode)

    def _pick_spatial_key_color(self) -> None:
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        chosen = QColorDialog.getColor(QColor(c.spatial_key.key_color), self, tr('Pick Spatial Key Color'))
        if chosen.isValid():
            self._commit_skey_field('key_color', chosen.name().lower())

    def _commit_skey_field(self, field_name: str, value) -> None:
        if self._mk_syncing:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        updated = copy.deepcopy(c.spatial_key)
        if getattr(updated, field_name) == value:
            return
        setattr(updated, field_name, value)
        self.edit(lambda: self.editor.update_clip(c.id, spatial_key=updated))

    def _toggle_mask_portrait_cutout(self, enabled: bool) -> None:
        if self._mk_syncing:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        from uuid import uuid4
        from .model import ClipEffect
        effects = copy.deepcopy(c.effects)
        existing = next((e for e in effects if e.kind == 'portrait_cutout'), None)
        if enabled:
            if existing is not None:
                existing.enabled = True
                if existing.amount <= 0:
                    existing.amount = 1.0
            else:
                effects.append(ClipEffect(id=uuid4().hex, kind='portrait_cutout', amount=1.0, enabled=True))
        else:
            if existing is not None:
                existing.enabled = False
        if effects != c.effects:
            self.edit(lambda: self.editor.update_clip(c.id, effects=effects))

    def _commit_mask_portrait_cutout_strength(self, value: float) -> None:
        if self._mk_syncing:
            return
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        effects = copy.deepcopy(c.effects)
        existing = next((e for e in effects if e.kind == 'portrait_cutout'), None)
        if existing is None:
            return
        val = max(0.0, min(1.0, float(value)))
        if abs(existing.amount - val) < 1e-4:
            return
        existing.amount = val
        existing.enabled = val > 0.0
        self.edit(lambda: self.editor.update_clip(c.id, effects=effects))

    def reset_clip_spatial_key(self) -> None:
        c = self._selected_mask_clip()
        if not c or self.project.is_track_edit_locked(c.track):
            return
        if not c.spatial_key.is_default():
            self.edit(lambda: self.editor.update_clip(c.id, spatial_key=SpatialKeySettings()))

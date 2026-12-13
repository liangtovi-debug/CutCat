"""Wink-inspired full portrait beauty panel mixin for CutCat Studio."""
from __future__ import annotations

import copy
from time import monotonic

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QListWidgetItem, QPushButton, QScrollArea, QSizePolicy,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .beauty import BEAUTY_FIELDS, BeautySettings, WINK_BEAUTY_PRESETS
from .color_widgets import ResolveSliderBar
from .i18n import locale_events, tr
from .i18n_widgets import QCheckBox, QLabel
from .ui_asset_gallery import AssetGallery, TITLE
from .ui_card_icons import beauty_preset_icon


_WINK_PRESET_SPECS = (
    ('natural_clear', 'Natural Clear', 'Balanced skin smoothing, subtle brightening & fresh clarity'),
    ('korean_cool', 'Korean Porcelain', 'Cool bright porcelain tone, slim contour & subtle glow'),
    ('peach_vitality', 'Peach Glow', 'Warm rosy blush, lip tint, big-eye focus & water glow'),
    ('editorial_sculpt', 'Editorial Sculpt', '3D facial depth, crisp micro-texture & HD sharpen'),
    ('anime_glow', 'Anime Radiance', 'Clean denoise, crisp line clarity & dreamy luminous glow'),
    ('reset', 'Original', 'Turn off portrait beauty and reset all sliders to 0%'),
)

_WINK_GROUPS = (
    ('skin', 'Skin', '#f094c8', (
        ('smooth', 'Skin Smooth', 'Edge-preserving bilateral skin smoothing without plastic blur'),
        ('whiten', 'Brighten', 'Natural brightening and porcelain skin luminance lift'),
        ('rosy', 'Rosy Tone', 'Healthy warm blush midtone enhancement'),
        ('even_tone', 'Even Tone', 'Reduce yellow dullness for an even clear complexion'),
        ('clarity', 'Texture', 'Preserve fine skin and facial micro-texture'),
        ('contour', '3D Sculpt', 'Enhance highlight-shadow depth and facial dimension'),
    )),
    ('reshape', 'Reshape', '#a98bff', (
        ('slim_face', 'Slim Face', 'Optical inward contour slimming along the jawline'),
        ('big_eyes', 'Big Eyes', 'Optical central eye-area focus magnification'),
        ('bright_eyes', 'Bright Eyes', 'Crisp eye sparkle and local contrast lift'),
        ('whiten_teeth', 'Whiten Teeth', 'Highlight de-yellowing for clean bright teeth'),
        ('dark_circles', 'Eye Bags', 'Soften under-eye shadows and smooth texture'),
        ('lip_tint', 'Lip Tint', 'Natural rose-coral warmth for lips and cheeks'),
    )),
    ('hd', 'HD Restore', '#63d8ff', (
        ('hd_sharpen', 'HD Clarify', 'Wink-style adaptive detail and edge restoration'),
        ('denoise', 'Denoise', 'Clean low-light grain and compression artifacts'),
        ('glow', 'Water Glow', 'Luminous screen-blended soft skin radiance'),
    )),
)


class BeautyPanelMixin:
    """Top-level Wink portrait beauty tab shared by Simple & Professional modes."""

    def build_beauty_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName('beautyPanel')
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(7)
        scroll.setWidget(panel)

        self.beauty_clip_name = QLabel(tr('Select a picture clip on the timeline.'))
        self.beauty_clip_name.setWordWrap(True)
        self.beauty_clip_name.setToolTip(tr(
            'Wink-style portrait beauty runs locally via FFmpeg in preview and H.264/HEVC export.'
        ))
        layout.addWidget(self.beauty_clip_name)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)
        self.beauty_enabled = QCheckBox(tr('Enable portrait beauty'))
        self.beauty_enabled.setMinimumWidth(0)
        self.beauty_enabled.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_enabled.setToolTip(tr('Toggle all Wink portrait beauty adjustments on the selected clip'))
        self.beauty_enabled.toggled.connect(self._on_beauty_enabled_toggled)
        top_row.addWidget(self.beauty_enabled, 1)

        self.beauty_active_badge = QLabel(tr('Off'))
        self.beauty_active_badge.setObjectName('sectionHint')
        self.beauty_active_badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_row.addWidget(self.beauty_active_badge)
        layout.addLayout(top_row)

        # 6 visual Wink 1-click presets
        self.beauty_preset_gallery = AssetGallery(
            'beautyPresetGallery',
            no_plus=True,
            min_cell_w=82,
            max_cols=3,
            max_rows=2,
        )
        self.beauty_preset_gallery.setAccessibleName(tr('Portrait beauty presets'))
        self._populate_beauty_presets()
        self.beauty_preset_gallery.itemClicked.connect(self._on_beauty_preset_clicked)
        self.beauty_preset_gallery.itemActivated.connect(self._on_beauty_preset_clicked)
        layout.addWidget(self.beauty_preset_gallery)

        # 3 Wink sub-categories: Skin | Reshape | HD Restore
        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(0, 0, 0, 0)
        sub_row.setSpacing(4)
        self.beauty_sub_buttons: dict[str, QPushButton] = {}
        self.beauty_stack = QStackedWidget()
        self.beauty_sliders: dict[str, ResolveSliderBar] = {}
        self.beauty_value_labels: dict[str, QLabel] = {}
        self._beauty_label_widgets: dict[str, tuple[QLabel, str, str]] = {}
        self._beauty_syncing = False
        self._beauty_active_sub = 'skin'
        self._beauty_live_preview_ts = 0.0

        for idx, (group_key, group_label, accent, field_specs) in enumerate(_WINK_GROUPS):
            btn = QPushButton(tr(group_label))
            btn.setObjectName('soundCatChip')
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=group_key: self._select_beauty_subtab(k))
            self.beauty_sub_buttons[group_key] = btn
            sub_row.addWidget(btn, 1)

            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(2, 4, 2, 2)
            page_layout.setSpacing(6)
            for field_name, title_key, tip_key in field_specs:
                row_box = QWidget()
                row_v = QVBoxLayout(row_box)
                row_v.setContentsMargins(0, 0, 0, 0)
                row_v.setSpacing(2)
                header = QHBoxLayout()
                header.setContentsMargins(0, 0, 0, 0)
                header.setSpacing(4)
                lbl = QLabel(tr(title_key))
                lbl.setToolTip(tr(tip_key))
                val_lbl = QLabel('0%')
                val_lbl.setObjectName('sectionHint')
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                header.addWidget(lbl, 1)
                header.addWidget(val_lbl)
                row_v.addLayout(header)

                slider = ResolveSliderBar(0.0, 1.0, 0.0, step=0.02, accent=accent)
                slider.setAccessibleName(tr(title_key))
                slider.setToolTip(f"{tr(tip_key)}\n{tr('Double-click to reset to 0%')}")
                slider.previewed.connect(
                    lambda v, fn=field_name: self._on_beauty_slider_previewed(fn, v)
                )
                slider.committed.connect(
                    lambda v, fn=field_name: self._on_beauty_slider_committed(fn, v)
                )
                row_v.addWidget(slider)
                row_box.setToolTip(tr(tip_key))
                page_layout.addWidget(row_box)

                self.beauty_sliders[field_name] = slider
                self.beauty_value_labels[field_name] = val_lbl
                self._beauty_label_widgets[field_name] = (lbl, title_key, tip_key)
            page_layout.addStretch()
            self.beauty_stack.addWidget(page)

        layout.addLayout(sub_row)
        layout.addWidget(self.beauty_stack)

        # Bottom action row: Sync to track + Reset
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 2, 0, 0)
        actions.setSpacing(6)
        self.beauty_sync_track_button = self._button(tr('Sync to track'), self.sync_beauty_to_track)
        self.beauty_sync_track_button.setMinimumWidth(0)
        self.beauty_sync_track_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_sync_track_button.setToolTip(tr(
            'Apply current portrait beauty settings to all video clips on this track in one undo step'
        ))
        self.beauty_reset_button = self._button(tr('Reset beauty'), self.reset_clip_beauty)
        self.beauty_reset_button.setMinimumWidth(0)
        self.beauty_reset_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_reset_button.setToolTip(tr('Reset all portrait beauty sliders on the selected clip'))
        actions.addWidget(self.beauty_sync_track_button, 1)
        actions.addWidget(self.beauty_reset_button, 1)
        layout.addLayout(actions)

        layout.addStretch()
        locale_events.changed.connect(self._retranslate_beauty_panel)
        return scroll

    def _populate_beauty_presets(self) -> None:
        self.beauty_preset_gallery.clear()
        for key, label, tip in _WINK_PRESET_SPECS:
            item = QListWidgetItem(beauty_preset_icon(key), tr(label))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setData(TITLE, tr(label))
            item.setToolTip(tr(tip))
            self.beauty_preset_gallery.addItem(item)
        self.beauty_preset_gallery.reflow()

    def _retranslate_beauty_panel(self) -> None:
        if not hasattr(self, 'beauty_preset_gallery'):
            return
        self._populate_beauty_presets()
        for group_key, group_label, _accent, _fields in _WINK_GROUPS:
            if group_key in self.beauty_sub_buttons:
                self.beauty_sub_buttons[group_key].setText(tr(group_label))
        for field_name, (lbl, title_key, tip_key) in self._beauty_label_widgets.items():
            lbl.setText(tr(title_key))
            lbl.setToolTip(tr(tip_key))
            slider = self.beauty_sliders[field_name]
            slider.setAccessibleName(tr(title_key))
            slider.setToolTip(f"{tr(tip_key)}\n{tr('Double-click to reset to 0%')}")
        self.refresh_beauty_controls()

    def _select_beauty_subtab(self, group_key: str) -> None:
        keys = [spec[0] for spec in _WINK_GROUPS]
        if group_key not in keys:
            return
        self._beauty_active_sub = group_key
        for k, btn in self.beauty_sub_buttons.items():
            btn.setChecked(k == group_key)
        self.beauty_stack.setCurrentIndex(keys.index(group_key))

    def _selected_beauty_clip(self):
        getter = getattr(self, 'selected_parameter_clip', self.selected_clip)
        clip = getter()
        if clip is None or clip.track not in self.editor.project.video_tracks:
            return None
        return clip

    def _beauty_edit_allowed(self, clip) -> bool:
        if clip is None:
            return False
        if self.project.is_track_edit_locked(clip.track):
            return False
        return True

    def refresh_beauty_controls(self) -> None:
        if not hasattr(self, 'beauty_sliders'):
            return
        clip = self._selected_beauty_clip()
        editable = self._beauty_edit_allowed(clip)
        self._beauty_syncing = True
        try:
            if clip is None:
                self.beauty_clip_name.setText(tr('Select a picture clip on the timeline.'))
                settings = BeautySettings()
            else:
                media = next((m for m in self.editor.project.media if m.id == clip.media_id), None)
                self.beauty_clip_name.setText(media.name if media else clip.media_id)
                settings = clip.beauty

            self.beauty_enabled.setChecked(bool(settings.enabled))
            self.beauty_enabled.setEnabled(editable)
            self.beauty_preset_gallery.setEnabled(editable)
            self.beauty_sync_track_button.setEnabled(editable)
            self.beauty_reset_button.setEnabled(editable)

            active_count = 0
            for field_name in BEAUTY_FIELDS:
                val = float(getattr(settings, field_name, 0.0))
                if val > 0.0:
                    active_count += 1
                slider = self.beauty_sliders[field_name]
                slider.set_value(val)
                slider.setEnabled(editable)
                self.beauty_value_labels[field_name].setText(f'{int(round(val * 100))}%')

            if settings.is_active():
                self.beauty_active_badge.setText(tr('Active · {count} params', count=active_count))
            elif settings.enabled:
                self.beauty_active_badge.setText(tr('Enabled · 0%'))
            else:
                self.beauty_active_badge.setText(tr('Off'))
        finally:
            self._beauty_syncing = False

    def _on_beauty_slider_previewed(self, field_name: str, value: float) -> None:
        if field_name in self.beauty_value_labels:
            self.beauty_value_labels[field_name].setText(f'{int(round(value * 100))}%')
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        now = monotonic()
        if now - getattr(self, '_beauty_live_preview_ts', 0.0) < 0.035:
            return
        self._beauty_live_preview_ts = now
        preview = copy.deepcopy(clip.beauty)
        val = max(0.0, min(1.0, round(float(value), 4)))
        setattr(preview, field_name, val)
        if val > 0.0:
            preview.enabled = True
        qm = getattr(self, 'quick_monitor', None)
        if qm is not None:
            if not qm.refresh_live_frame(beauty_override=preview, beauty_clip_id=clip.id) and self.project.clips and self.isVisible():
                qm.seek(self.timeline.playhead, moved=True, prefer_scrub=True)

    def _commit_beauty_settings(self, updated: BeautySettings, message: str) -> bool:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return False
        result = self.edit(lambda: self.editor.update_clip(clip.id, beauty=updated))
        if result is None:
            return False
        if getattr(self, 'preview_mode', 'graded') == 'bypass' and updated.is_active():
            message = f"{message} ({tr('Before mode active — switch to After to view beauty')})"
        self.statusBar().showMessage(message, 4000)
        return True

    def _on_beauty_enabled_toggled(self, checked: bool) -> None:
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = copy.deepcopy(clip.beauty)
        if updated.enabled == bool(checked):
            return
        updated.enabled = bool(checked)
        self._commit_beauty_settings(
            updated,
            tr('Portrait beauty enabled.') if checked else tr('Portrait beauty turned off.'),
        )

    def _on_beauty_slider_committed(self, field_name: str, value: float) -> None:
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = copy.deepcopy(clip.beauty)
        val = max(0.0, min(1.0, round(float(value), 4)))
        if abs(getattr(updated, field_name) - val) < 1e-6 and (val == 0.0 or updated.enabled):
            return
        setattr(updated, field_name, val)
        if val > 0.0:
            updated.enabled = True
        self._commit_beauty_settings(updated, tr('Portrait beauty updated.'))

    def _on_beauty_preset_clicked(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if key:
            self.apply_beauty_preset(str(key))

    def apply_beauty_preset(self, preset_key: str) -> bool:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            self.statusBar().showMessage(tr('Select a picture clip on the timeline first.'))
            return False
        spec = WINK_BEAUTY_PRESETS.get(preset_key)
        if spec is None:
            return False
        updated = BeautySettings(**spec)
        if updated == clip.beauty:
            return False
        msg = tr('Portrait beauty reset.') if preset_key == 'reset' else tr('Applied portrait beauty preset.')
        return self._commit_beauty_settings(updated, msg)

    def reset_clip_beauty(self) -> bool:
        return self.apply_beauty_preset('reset')

    def sync_beauty_to_track(self) -> bool:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            self.statusBar().showMessage(tr('Select a picture clip on the timeline first.'))
            return False
        targets = [c for c in self.editor.project.clips if c.track == clip.track]
        if not targets:
            return False
        payload = {c.id: {'beauty': copy.deepcopy(clip.beauty)} for c in targets}
        result = self.edit(lambda: self.editor.update_clips_batch(payload))
        if result is None:
            return False
        self.statusBar().showMessage(tr('Synced portrait beauty to {count} clips on this track.', count=len(targets)), 5000)
        return True

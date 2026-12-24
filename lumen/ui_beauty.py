"""Wink v3 Studio portrait beauty panel mixin for CutCat Studio.

Features modeled directly on Wink's intuitive portrait retouching workflow:
- "Distinguish Faces" toggle + live circular detected-face avatar chips
- Clickable purple [ ] corner-bracket face lock boxes on the preview monitor
- Hold-to-Compare Original button (0ms instant bypass while pressed)
- Master Beauty Strength slider (scales entire recipe live)
- 7 free built-in Wink recipes + persistent local "My Recipes" save/apply/delete
- 4 crisp anatomical sub-tabs: Skin | Face Reshape | Makeup | Light & HD (19 controls)
"""
from __future__ import annotations

import copy
from time import monotonic

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QListWidgetItem, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .beauty import (
    BEAUTY_FIELDS, ADVANCED_FIELDS, SIDE_FIELDS, BeautySettings, WINK_BEAUTY_PRESETS,
    delete_custom_beauty_recipe, load_custom_beauty_recipes, save_custom_beauty_recipe,
)
from .color_widgets import ResolveSliderBar
from .face_detect import DetectedFace, crop_face_avatar_rgb_u8, detect_faces_rgb_u8
from .i18n import locale_events, tr
from .i18n_widgets import QCheckBox, QLabel
from .ui_asset_gallery import AssetGallery, TITLE
from .ui_card_icons import beauty_preset_icon
from .ui_studio_widgets import AdaptiveStackedWidget, CollapsibleDrawer, ToggleSwitch


_WINK_PRESET_SPECS = (
    ('natural_clear', 'Natural Clear', 'Balanced skin smoothing, subtle brightening, soft fill light & fresh clarity'),
    ('peach_vitality', 'Peach Milk', 'Signature milky peach skin, rosy apple cheeks, lip tint & gentle glow'),
    ('korean_cool', 'Korean Porcelain', 'Cool bright porcelain tone, slim V-jaw, bright eyes & subtle glow'),
    ('pure_allure', 'Pure Allure', 'Milky smooth skin, soft flushed cheeks, glossy rose lips & luminous fill light'),
    ('editorial_sculpt', 'Editorial Sculpt', '3D facial depth, cheekbone/nose refine, crisp micro-texture & HD sharpen'),
    ('anime_glow', 'Anime Radiance', 'Clean denoise, bright eyes, crisp line clarity & dreamy luminous glow'),
    ('reset', 'Original', 'Turn off portrait beauty and reset all sliders to 0%'),
)

_WINK_GROUPS = (
    ('skin', 'Skin', '#f094c8', (
        ('smooth', 'Skin Smooth', 'Protected bilateral & normalized skin smoothing keeping eyes/brows sharp'),
        ('whiten', 'Brighten', 'Skin-targeted porcelain luminance lift without graying black backgrounds'),
        ('even_tone', 'Even Tone', 'LAB local luminance compression and anti-yellow complexion evening'),
        ('dark_circles', 'Eye Bags', 'Soften and lift under-eye shadows below detected eyes'),
        ('clarity', 'Texture', 'Recover natural micro-texture so smoothed skin never looks plastic'),
        ('glow', 'Water Glow', 'Luminous pearlescent screen-blended skin radiance'),
    )),
    ('reshape', 'Face', '#a98bff', (
        ('slim_face', 'Slim Face', 'Yaw-aware jawline contour slimming localized to the face ROI'),
        ('slim_cheekbone', 'Cheekbone', 'Subtle outer cheekbone refinement beside eyes and nose'),
        ('small_face', 'Small Face', 'Delicate overall facial oval refinement without background warp'),
        ('big_eyes', 'Big Eyes', 'Exact radial eye magnification anchored on detected pupils'),
        ('eye_height', 'Eye Height', 'Fine vertical eye opening control anchored to both eye landmarks'),
        ('eye_length', 'Eye Length', 'Fine horizontal eye length control inside the face ROI'),
        ('eye_distance', 'Eye Distance', 'Adjust perceived eye spacing with a bounded face-local warp'),
        ('brow_high', 'Brow Height', 'Raise the estimated brow region above each eye'),
        ('bright_eyes', 'Bright Eyes', 'Iris luminance lift and crisp lash/brow sparkle'),
        ('slim_nose', 'Slim Nose', 'Delicate nose-wing contour refinement anchored at the nose tip'),
        ('nose_shrink', 'Nose Shrink', 'Reduce the width and height of the nose tip'),
        ('nose_bridge', 'Nose Bridge', 'Lift the nose bridge highlight for a more dimensional profile'),
        ('nose_mountain', 'Nose Root', 'Shape the upper bridge contour with a restrained local highlight'),
        ('mouth_width', 'Mouth Width', 'Fine mouth-width adjustment locked to the detected mouth mask'),
    )),
    ('makeup', 'Makeup', '#ff8aa8', (
        ('rosy', 'Peach Blush', 'Healthy translucent peach-pink blush anchored on apple cheeks'),
        ('rouge', 'Rouge', 'Independent cheek rouge intensity, separate from skin whitening'),
        ('lip_tint', 'Lip Tint', 'Mouth-locked rose-coral gloss without tinting red clothes or props'),
        ('lip_plump', 'Lip Plump', 'Increase lip height while keeping the mouth center fixed'),
        ('whiten_teeth', 'Whiten Teeth', 'Conservative inner-mouth de-yellowing and teeth brightening'),
        ('contour', '3D Sculpt', 'T-zone highlight and outer jawline shadow for facial dimension'),
        ('eyebrow', 'Eyebrow', 'Darken and define eyebrows within the brow semantic mask'),
        ('eyeliner', 'Eyeliner', 'Add a restrained eye-line definition without leaking into skin'),
        ('eyeshadow', 'Eyeshadow', 'Add a soft color wash around the eye socket'),
        ('eyelash', 'Eyelash', 'Increase lash contrast using the protected eye and brow masks'),
        ('eye_pupil', 'Eye Sparkle', 'Lift iris and catchlight brightness inside detected eyes'),
        ('hair_volume', 'Hair Volume', 'Lift the crown using head geometry. Check fine background edges near the hair.'),
    )),
    ('hd', 'Light & HD', '#63d8ff', (
        ('relight', 'Face Relight', '3D studio softbox fill light centered on the detected face'),
        ('hd_sharpen', 'HD Clarify', 'Skin-protected adaptive edge restoration for crisp hair and eyes'),
        ('denoise', 'Portrait denoise', 'Clean low-light chroma grain and compression artifacts'),
    )),
)


def _circular_avatar_icon(rgb_u8: np.ndarray, *, selected: bool, size: int = 34) -> QIcon:
    h, w = rgb_u8.shape[:2]
    buf = np.ascontiguousarray(rgb_u8)
    src = QImage(buf.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    clip = QPainterPath()
    clip.addEllipse(2.0, 2.0, size - 4.0, size - 4.0)
    p.setClipPath(clip)
    p.drawImage(2, 2, src.scaled(size - 4, size - 4, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation))
    p.setClipping(False)
    pen_color = QColor('#7C5CFF') if selected else QColor('#363D52')
    p.setPen(QPen(pen_color, 2.2 if selected else 1.3))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(1.5, 1.5, size - 3.0, size - 3.0)
    p.end()
    return QIcon(pm)


class BeautyPanelMixin:
    """Top-level Wink v3 portrait beauty tab shared by Simple & Professional modes."""

    def build_beauty_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName('beautyPanel')
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(7)
        scroll.setWidget(panel)

        # Studio 2.2 Screen C top row: Modern ToggleSwitch ("Enable portrait beauty") + Hold-to-Compare pill
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)
        self.beauty_enabled = ToggleSwitch(tr('Enable portrait beauty'), switch_on_right=True)
        self.beauty_enabled.setMinimumWidth(0)
        self.beauty_enabled.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_enabled.setToolTip(tr('Toggle all portrait beauty adjustments on the selected clip'))
        self.beauty_enabled.toggled.connect(self._on_beauty_enabled_toggled)
        top_row.addWidget(self.beauty_enabled, 1)

        self.beauty_compare_button = QPushButton(tr('Hold Before'))
        self.beauty_compare_button.setObjectName('soundCatChip')
        self.beauty_compare_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.beauty_compare_button.setToolTip(tr('Press and hold to compare against the original unretouched picture'))
        self.beauty_compare_button.pressed.connect(self._on_beauty_compare_pressed)
        self.beauty_compare_button.released.connect(self._on_beauty_compare_released)
        top_row.addWidget(self.beauty_compare_button)
        layout.addLayout(top_row)

        # Keep clip name & active badge updated for state/tests without adding header bulk
        self.beauty_clip_name = QLabel(tr('Select a picture clip on the timeline.'))
        self.beauty_clip_name.setStyleSheet('color: #7C8299; font-size: 8pt;')
        self.beauty_clip_name.setWordWrap(True)
        self.beauty_clip_name.setMinimumWidth(0)
        self.beauty_clip_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.beauty_clip_name.setToolTip(tr(
            'Local portrait beauty with YuNet face tracking runs in preview and H.264/HEVC/AV1 export.'
        ))
        self.beauty_clip_name.hide()
        self.beauty_active_badge = QLabel(tr('Off'))
        self.beauty_active_badge.setObjectName('sectionHint')
        self.beauty_active_badge.hide()
        layout.addWidget(self.beauty_clip_name)
        layout.addWidget(self.beauty_active_badge)

        # Wink-style "Distinguish Faces" Card (housed neatly in bottom collapsible drawer)
        face_card = QFrame()
        face_card.setObjectName('beautyFaceCard')
        face_card.setStyleSheet(
            '#beautyFaceCard { background: #151822; border: 1px solid #222634; border-radius: 8px; }'
        )
        face_v = QVBoxLayout(face_card)
        face_v.setContentsMargins(8, 6, 8, 6)
        face_v.setSpacing(5)
        face_hdr = QHBoxLayout()
        face_hdr.setContentsMargins(0, 0, 0, 0)
        face_hdr.setSpacing(6)
        self.beauty_distinguish_faces = ToggleSwitch(tr('Distinguish faces'))
        self.beauty_distinguish_faces.setChecked(True)
        self.beauty_distinguish_faces.setMinimumWidth(0)
        self.beauty_distinguish_faces.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_distinguish_faces.setToolTip(tr(
            'Auto-detect faces & 5 landmarks locally; click a face avatar or monitor box to retouch one person'
        ))
        self.beauty_distinguish_faces.toggled.connect(self._on_beauty_distinguish_toggled)
        face_hdr.addWidget(self.beauty_distinguish_faces, 1)
        self.beauty_face_status = QLabel(tr('No face'))
        self.beauty_face_status.setObjectName('sectionHint')
        face_hdr.addWidget(self.beauty_face_status)
        face_v.addLayout(face_hdr)

        self.beauty_face_avatar_host = QWidget()
        self.beauty_face_avatar_layout = QHBoxLayout(self.beauty_face_avatar_host)
        self.beauty_face_avatar_layout.setContentsMargins(0, 0, 0, 0)
        self.beauty_face_avatar_layout.setSpacing(6)
        face_v.addWidget(self.beauty_face_avatar_host)
        self.mesh_enabled = ToggleSwitch(tr('478-point face mesh'))
        self.mesh_enabled.setToolTip(tr('Follow eyes, eyebrows, iris and lips with a local Face Landmarker model.'))
        self.mesh_enabled.toggled.connect(self._mesh_changed)
        face_v.addWidget(self.mesh_enabled)
        import_row = QHBoxLayout()
        self.load_mesh = self._button(tr('Import mesh'), lambda: self._import_portrait_model('face'))
        self.load_pose = self._button(tr('Import pose'), lambda: self._import_portrait_model('body'))
        for button in (self.load_mesh, self.load_pose):
            button.setMinimumWidth(0)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            import_row.addWidget(button, 1)
        face_v.addLayout(import_row)
        self.waist_label = QLabel('')
        self.waist_slider = ResolveSliderBar(0., 1., 0., step=.02, accent='#7C5CFF')
        self.waist_slider.setAccessibleName(tr('Waist shaping'))
        self.waist_slider.setToolTip(tr('One upright person with visible shoulders and hips. Low confidence skips this frame.'))
        self.waist_slider.committed.connect(lambda v: self._on_beauty_slider_committed('waist_slim', v))
        self.waist_slider.previewed.connect(self._preview_waist)
        face_v.addWidget(self.waist_label)
        face_v.addWidget(self.waist_slider)
        from .portrait_models import MODELS, model_root
        self._portrait_assets = {k for k, (name, _, _) in MODELS.items() if (model_root()/name).is_file()}
        from .ui_semantic_portrait import SemanticPortraitPanel
        self.semantic_portrait = SemanticPortraitPanel(self)
        from .ui_beauty_precision import PrecisionPanel
        self.beauty_precision = PrecisionPanel(self)

        # Studio 2.2 Screen C: Single clean row of 4 editorial portrait preset cards
        self.beauty_preset_gallery = AssetGallery(
            'beautyPresetGallery',
            no_plus=True,
            min_cell_w=62,
            max_cols=4,
            max_rows=1,
        )
        self.beauty_preset_gallery.setAccessibleName(tr('Portrait beauty presets'))
        self._populate_beauty_presets()
        self.beauty_preset_gallery.itemClicked.connect(self._on_beauty_preset_clicked)
        self.beauty_preset_gallery.itemActivated.connect(self._on_beauty_preset_clicked)
        layout.addWidget(self.beauty_preset_gallery)

        # Master Beauty Strength Slider (compact single-line Wink style)
        ms_row = QHBoxLayout()
        ms_row.setContentsMargins(0, 1, 0, 1)
        ms_row.setSpacing(6)
        self.beauty_master_label = QLabel(tr('Master strength'))
        self.beauty_master_label.setFixedWidth(72)
        self.beauty_master_label.setStyleSheet('color: #C7CEE2; font-size: 8.5pt; font-weight: 600;')
        self.beauty_master_label.setToolTip(tr('Scale the overall intensity of the active beauty recipe (0% - 100%)'))
        self.beauty_master_value = QLabel('100%')
        self.beauty_master_value.setObjectName('sectionHint')
        self.beauty_master_value.setFixedWidth(38)
        self.beauty_master_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.beauty_master_value.setStyleSheet(
            'background: #161922; border: 1px solid #232836; border-radius: 5px;'
            ' color: #D8DDF0; font-size: 8pt; padding: 1px 2px;'
        )
        self.beauty_master_slider = ResolveSliderBar(0.0, 1.0, 1.0, step=0.02, accent='#7C5CFF')
        self.beauty_master_slider.setAccessibleName(tr('Master strength'))
        self.beauty_master_slider.setToolTip(tr('Drag to scale all beauty adjustments smoothly; double-click resets to 100%'))
        self.beauty_master_slider.previewed.connect(self._on_beauty_master_previewed)
        self.beauty_master_slider.committed.connect(self._on_beauty_master_committed)
        ms_row.addWidget(self.beauty_master_label)
        ms_row.addWidget(self.beauty_master_slider, 1)
        ms_row.addWidget(self.beauty_master_value)
        layout.addLayout(ms_row)

        # 4 Wink sub-categories: Skin | Face | Makeup | Light & HD
        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(0, 0, 0, 0)
        sub_row.setSpacing(3)
        self.beauty_sub_buttons: dict[str, QPushButton] = {}
        self.beauty_stack = AdaptiveStackedWidget()
        self.beauty_sliders: dict[str, ResolveSliderBar] = {}
        self.beauty_value_labels: dict[str, QLabel] = {}
        self._beauty_label_widgets: dict[str, tuple[QLabel, str, str]] = {}
        self._beauty_syncing = False
        self._beauty_active_sub = 'skin'
        self._beauty_live_preview_ts = 0.0
        self._beauty_detected_faces: tuple[DetectedFace, ...] = ()
        self._beauty_face_cache_key = None
        self._beauty_face_avatars: list[QIcon] = []
        self._beauty_face_buttons: list[QPushButton] = []
        self._beauty_comparing_before = False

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
            page_layout.setSpacing(5)
            for field_name, title_key, tip_key in field_specs:
                # Studio 2.0 Wink-style compact single-line slider row with numeric pill
                row_box = QWidget()
                row_h = QHBoxLayout(row_box)
                row_h.setContentsMargins(0, 1, 0, 1)
                row_h.setSpacing(6)
                lbl = QLabel(tr(title_key))
                lbl.setFixedWidth(72)
                lbl.setToolTip(tr(tip_key))
                lbl.setStyleSheet('color: #C7CEE2; font-size: 8.5pt;')
                val_lbl = QLabel('0%')
                val_lbl.setObjectName('sectionHint')
                val_lbl.setFixedWidth(38)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                val_lbl.setStyleSheet(
                    'background: #161922; border: 1px solid #232836; border-radius: 5px;'
                    ' color: #D8DDF0; font-size: 8pt; padding: 1px 2px;'
                )

                slider = ResolveSliderBar(0.0, 1.0, 0.0, step=0.02, accent='#7C5CFF')
                slider.setAccessibleName(tr(title_key))
                slider.setToolTip(f"{tr(tip_key)}\n{tr('Double-click to reset to 0%')}")
                slider.previewed.connect(
                    lambda v, fn=field_name: self._on_beauty_slider_previewed(fn, v)
                )
                slider.committed.connect(
                    lambda v, fn=field_name: self._on_beauty_slider_committed(fn, v)
                )
                row_h.addWidget(lbl)
                row_h.addWidget(slider, 1)
                row_h.addWidget(val_lbl)
                row_box.setToolTip(tr(tip_key))
                page_layout.addWidget(row_box)

                self.beauty_sliders[field_name] = slider
                self.beauty_value_labels[field_name] = val_lbl
                self._beauty_label_widgets[field_name] = (lbl, title_key, tip_key)
            page_layout.addStretch()
            self.beauty_stack.addWidget(page)

        layout.addLayout(sub_row)
        layout.addWidget(self.beauty_stack)

        # Persistent "My Recipes" bar (Save / Apply / Delete custom Wink recipes locally!)
        recipe_row = QHBoxLayout()
        recipe_row.setContentsMargins(0, 0, 0, 0)
        recipe_row.setSpacing(4)
        self.beauty_custom_combo = QComboBox()
        self.beauty_custom_combo.setMinimumWidth(0)
        self.beauty_custom_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.beauty_custom_combo.setToolTip(tr('Apply one of your saved local beauty recipes'))
        self.beauty_custom_combo.activated.connect(self._on_custom_recipe_activated)
        self.beauty_save_recipe_button = QPushButton(tr('Save recipe'))
        self.beauty_save_recipe_button.setObjectName('soundCatChip')
        self.beauty_save_recipe_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.beauty_save_recipe_button.setToolTip(tr('Save current beauty settings as a reusable local recipe'))
        self.beauty_save_recipe_button.clicked.connect(self.save_current_beauty_recipe)
        self.beauty_delete_recipe_button = QPushButton('×')
        self.beauty_delete_recipe_button.setObjectName('soundCatChip')
        self.beauty_delete_recipe_button.setFixedWidth(26)
        self.beauty_delete_recipe_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.beauty_delete_recipe_button.setToolTip(tr('Delete selected custom beauty recipe'))
        self.beauty_delete_recipe_button.clicked.connect(self.delete_selected_beauty_recipe)
        recipe_row.addWidget(self.beauty_custom_combo, 1)
        recipe_row.addWidget(self.beauty_save_recipe_button)
        recipe_row.addWidget(self.beauty_delete_recipe_button)
        # Action row: Sync to track + Reset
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

        # Studio 2.2 Screen C bottom collapsible drawer: Multi-face Tracking / 478-pt Mesh & Recipes
        self.beauty_advanced_drawer = CollapsibleDrawer(tr('Multi-face Tracking / 478-pt Mesh'), expanded=False)
        adv_l = self.beauty_advanced_drawer.body_layout
        adv_l.addLayout(recipe_row)
        adv_l.addLayout(actions)
        adv_l.addWidget(face_card)
        adv_l.addWidget(self.semantic_portrait)
        adv_l.addWidget(self.beauty_precision)
        layout.addWidget(self.beauty_advanced_drawer)

        layout.addStretch()
        self._reload_custom_beauty_recipes_combo()
        self._rebuild_face_avatar_chips()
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

    def _reload_custom_beauty_recipes_combo(self) -> None:
        if not hasattr(self, 'beauty_custom_combo'):
            return
        self.beauty_custom_combo.blockSignals(True)
        try:
            self.beauty_custom_combo.clear()
            recipes = load_custom_beauty_recipes()
            if not recipes:
                self.beauty_custom_combo.addItem(tr('My recipes (none saved)'), '')
            else:
                self.beauty_custom_combo.addItem(tr('My recipes ({count})…', count=len(recipes)), '')
                for item in recipes:
                    self.beauty_custom_combo.addItem(item['name'], item['id'])
        finally:
            self.beauty_custom_combo.blockSignals(False)

    def _retranslate_beauty_panel(self) -> None:
        if not hasattr(self, 'beauty_preset_gallery'):
            return
        self._populate_beauty_presets()
        self.beauty_compare_button.setText(tr('Hold Before'))
        self.beauty_distinguish_faces.setText(tr('Distinguish faces'))
        self.beauty_master_label.setText(tr('Master strength'))
        self.beauty_save_recipe_button.setText(tr('Save recipe'))
        self._reload_custom_beauty_recipes_combo()
        self.beauty_precision.retranslate()
        for group_key, group_label, _accent, _fields in _WINK_GROUPS:
            if group_key in self.beauty_sub_buttons:
                self.beauty_sub_buttons[group_key].setText(tr(group_label))
        for field_name, (lbl, title_key, tip_key) in self._beauty_label_widgets.items():
            lbl.setText(tr(title_key))
            lbl.setToolTip(tr(tip_key))
            slider = self.beauty_sliders[field_name]
            slider.setAccessibleName(tr(title_key))
            slider.setToolTip(f"{tr(tip_key)}\n{tr('Double-click to reset to 0%')}")
        self._rebuild_face_avatar_chips()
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

    def _is_beauty_tab_active(self) -> bool:
        return (
            hasattr(self, 'side_tabs')
            and hasattr(self, 'beauty_panel')
            and self.side_tabs.currentWidget() is self.beauty_panel
        )

    def _on_beauty_tab_visibility_changed(self, *_args) -> None:
        if self._is_beauty_tab_active():
            self.refresh_beauty_face_overlay(force=True)
        elif hasattr(self, 'video'):
            self.video.clear_beauty_face_boxes()

    def refresh_beauty_face_overlay(self, *, force: bool = False) -> None:
        """Detect faces on the displayed frame (cached per frame) and sync avatars + monitor [ ] boxes."""
        if not hasattr(self, 'video') or not hasattr(self, 'beauty_face_avatar_layout'):
            return
        if not self._is_beauty_tab_active():
            self.video.clear_beauty_face_boxes()
            return
        clip = self._selected_beauty_clip()
        if clip is None or not self.project.clips:
            self._beauty_detected_faces = ()
            self._beauty_face_avatars = []
            self._beauty_face_cache_key = None
            self.video.clear_beauty_face_boxes()
            self._rebuild_face_avatar_chips()
            return

        # Obtain the displayed QImage (preferring proxy_image, else current full preview image)
        img = self.video.proxy_image if (self.video.proxy_frame is not None and not self.video.proxy_image.isNull()) else self.video.image
        if img is None or img.isNull() or img.width() < 32 or img.height() < 32:
            self.video.clear_beauty_face_boxes()
            return

        frame_id = self.video.proxy_frame if self.video.proxy_frame is not None else self.timeline.playhead
        cache_key = (clip.id, frame_id, img.width(), img.height())
        if force or cache_key != self._beauty_face_cache_key:
            rgb_img = img.convertToFormat(QImage.Format.Format_RGB888)
            stride = rgb_img.bytesPerLine()
            raw = bytes(rgb_img.constBits())
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rgb_img.height(), stride)[:, :rgb_img.width() * 3]
            arr = np.ascontiguousarray(arr.reshape(rgb_img.height(), rgb_img.width(), 3))
            faces = detect_faces_rgb_u8(arr, score_threshold=0.42, max_side=640, max_faces=6)
            self._beauty_detected_faces = faces
            self._beauty_face_cache_key = cache_key
            self._beauty_face_avatars = [
                crop_face_avatar_rgb_u8(arr, f, size=64) for f in faces
            ]
            self._rebuild_face_avatar_chips()

        # Draw Wink purple [ ] boxes on monitor when Distinguish Faces is enabled
        settings = clip.beauty
        if settings.distinguish_faces and self._beauty_detected_faces:
            iw, ih = img.width(), img.height()
            boxes = []
            for f in self._beauty_detected_faces:
                nx, ny, nw, nh = f.normalized_box(iw, ih)
                sel = (settings.target_face_index < 0 or settings.target_face_index == f.index)
                boxes.append((f.index, nx, ny, nw, nh, sel))
            self.video.set_beauty_face_boxes(boxes, on_click=self._on_monitor_face_clicked)
        else:
            self.video.clear_beauty_face_boxes()

    def _rebuild_face_avatar_chips(self) -> None:
        if not hasattr(self, 'beauty_face_avatar_layout'):
            return
        lay = self.beauty_face_avatar_layout
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._beauty_face_buttons = []

        clip = self._selected_beauty_clip()
        settings = clip.beauty if clip is not None else BeautySettings()
        editable = self._beauty_edit_allowed(clip) and settings.distinguish_faces
        faces = self._beauty_detected_faces

        if not faces:
            self.beauty_face_status.setText(tr('Auto skin'))
            hint = QLabel(tr('No face box detected on current frame — skin-aware beauty still active'))
            hint.setObjectName('sectionHint')
            hint.setWordWrap(True)
            hint.setMinimumWidth(0)
            lay.addWidget(hint, 1)
            return

        self.beauty_face_status.setText(tr('{count} face(s)', count=len(faces)))
        all_btn = QPushButton(tr('All'))
        all_btn.setObjectName('soundCatChip')
        all_btn.setCheckable(True)
        all_btn.setChecked(settings.target_face_index < 0)
        all_btn.setEnabled(editable)
        all_btn.setFixedSize(48, 34)
        all_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        all_btn.setToolTip(tr('Apply beauty to all detected faces'))
        all_btn.clicked.connect(lambda _=False: self._select_target_face(-1))
        lay.addWidget(all_btn)
        self._beauty_face_buttons.append(all_btn)

        for idx, (f, avatar_arr) in enumerate(zip(faces, self._beauty_face_avatars)):
            selected = settings.target_face_index == idx
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setChecked(selected)
            btn.setEnabled(editable)
            btn.setFixedSize(36, 36)
            btn.setIcon(_circular_avatar_icon(avatar_arr, selected=selected, size=34))
            btn.setIconSize(QSize(34, 34))
            btn.setStyleSheet('QPushButton { background: transparent; border: none; padding: 0; }')
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tr('Retouch Face #{num} only (click again for All)', num=idx + 1))
            btn.clicked.connect(lambda _=False, fi=idx: self._select_target_face(fi))
            lay.addWidget(btn)
            self._beauty_face_buttons.append(btn)
        lay.addStretch(1)

    def _on_monitor_face_clicked(self, face_idx: int) -> None:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        # Toggle between isolating this person and All faces
        new_idx = -1 if clip.beauty.target_face_index == face_idx else face_idx
        self._select_target_face(new_idx)

    def _select_target_face(self, face_idx: int) -> None:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = copy.deepcopy(clip.beauty)
        if updated.target_face_index == face_idx:
            return
        updated.target_face_index = int(face_idx)
        updated.distinguish_faces = True
        label = tr('Targeting all detected faces.') if face_idx < 0 else tr('Targeting Face #{num} only.', num=face_idx + 1)
        self._commit_beauty_settings(updated, label)
        self._rebuild_face_avatar_chips()
        self.refresh_beauty_face_overlay()

    def _on_beauty_distinguish_toggled(self, checked: bool) -> None:
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = copy.deepcopy(clip.beauty)
        if updated.distinguish_faces == bool(checked):
            return
        updated.distinguish_faces = bool(checked)
        if not checked:
            updated.target_face_index = -1
        self._commit_beauty_settings(
            updated,
            tr('Face distinction enabled.') if checked else tr('Face distinction turned off.'),
        )
        self._rebuild_face_avatar_chips()
        self.refresh_beauty_face_overlay()

    def _on_beauty_compare_pressed(self) -> None:
        self._beauty_comparing_before = True
        qm = getattr(self, 'quick_monitor', None)
        if qm is not None:
            qm.refresh_live_frame(force_bypass=True, prefer_crisp=True)

    def _on_beauty_compare_released(self) -> None:
        if not self._beauty_comparing_before:
            return
        self._beauty_comparing_before = False
        qm = getattr(self, 'quick_monitor', None)
        if qm is not None:
            if self.preview_revision == self.revision and self.loaded_preview_mode == self.preview_mode:
                # The full preview disables quick_monitor refresh. Remove
                # the temporary comparison instead of leaving it on top.
                self.video.clear_proxy()
            else:
                qm.refresh_live_frame(force_bypass=False, prefer_crisp=True)

    def _import_portrait_model(self, kind):
        from .portrait_models import install, MODELS
        name = MODELS[kind][0]
        title = tr('Choose local model · {name}', name=name)
        src, _ = QFileDialog.getOpenFileName(self, title, '', name + ' (' + name + ')')
        if not src:
            return
        try:
            install(kind, src)
        except Exception:
            QMessageBox.warning(self, title, tr('Import failed. Check the original model file and version.'))
            return
        self._portrait_assets.add(kind)
        self.refresh_beauty_controls()
        self.statusBar().showMessage(tr('Verified and installed {name} locally.', name=name), 6000)

    def _mesh_changed(self, checked):
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if self._beauty_edit_allowed(clip):
            updated = copy.deepcopy(clip.beauty)
            updated.use_face_mesh = bool(checked)
            self._commit_beauty_settings(updated, tr('Portrait beauty updated.'))

    def _preview_waist(self, value):
        self.waist_label.setText(tr('Waist shaping · {value}%', value=round(value * 100)))
        self._on_beauty_slider_previewed('waist_slim', value)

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
            self.beauty_compare_button.setEnabled(editable and settings.is_active())
            self.beauty_distinguish_faces.setChecked(bool(settings.distinguish_faces))
            self.beauty_distinguish_faces.setEnabled(editable)
            self.mesh_enabled.setChecked(settings.use_face_mesh)
            self.mesh_enabled.setEnabled(editable and ('face' in self._portrait_assets or settings.use_face_mesh))
            self.waist_slider.set_value(settings.waist_slim)
            self.waist_slider.setEnabled(editable and ('body' in self._portrait_assets or settings.waist_slim > 0.))
            self.waist_label.setText(tr('Waist shaping · {value}%', value=round(settings.waist_slim * 100)))
            self.semantic_portrait.refresh(settings, editable)
            self.beauty_master_slider.set_value(float(settings.master_strength))
            self.beauty_master_slider.setEnabled(editable)
            self.beauty_master_value.setText(f'{int(round(float(settings.master_strength) * 100))}%')
            self.beauty_preset_gallery.setEnabled(editable)
            self.beauty_custom_combo.setEnabled(editable)
            self.beauty_save_recipe_button.setEnabled(editable and settings.is_active())
            self.beauty_delete_recipe_button.setEnabled(editable and self.beauty_custom_combo.currentIndex() > 0)
            self.beauty_sync_track_button.setEnabled(editable)
            self.beauty_reset_button.setEnabled(editable)

            self.beauty_precision.refresh(settings,editable)
            active_count = sum(getattr(settings,k)!=0 for k in ADVANCED_FIELDS) + int(bool(settings.retouch_strokes))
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
        self._rebuild_face_avatar_chips()
        if self._is_beauty_tab_active():
            self.refresh_beauty_face_overlay()

    def _push_live_beauty_preview(self, clip, preview: BeautySettings) -> None:
        now = monotonic()
        if now - getattr(self, '_beauty_live_preview_ts', 0.0) < 0.035:
            return
        self._beauty_live_preview_ts = now
        qm = getattr(self, 'quick_monitor', None)
        if qm is not None:
            if not qm.refresh_live_frame(beauty_override=preview, beauty_clip_id=clip.id) and self.project.clips and self.isVisible():
                qm.seek(self.timeline.playhead, moved=True, prefer_scrub=True)

    def _on_beauty_master_previewed(self, value: float) -> None:
        self.beauty_master_value.setText(f'{int(round(value * 100))}%')
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        preview = copy.deepcopy(clip.beauty)
        preview.master_strength = max(0.0, min(1.0, round(float(value), 4)))
        self._push_live_beauty_preview(clip, preview)

    def _on_beauty_master_committed(self, value: float) -> None:
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = copy.deepcopy(clip.beauty)
        val = max(0.0, min(1.0, round(float(value), 4)))
        if abs(updated.master_strength - val) < 1e-6:
            return
        updated.master_strength = val
        self._commit_beauty_settings(updated, tr('Master beauty strength updated.'))

    def _on_beauty_slider_previewed(self, field_name: str, value: float) -> None:
        if field_name in self.beauty_value_labels:
            self.beauty_value_labels[field_name].setText(f'{int(round(value * 100))}%')
        if self._beauty_syncing:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        preview = copy.deepcopy(clip.beauty)
        val = max(-1. if field_name in SIDE_FIELDS else 0., min(1., round(float(value), 4)))
        setattr(preview, field_name, val)
        if val != 0.:
            preview.enabled = True
        self._push_live_beauty_preview(clip, preview)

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
        val = max(-1. if field_name in SIDE_FIELDS else 0., min(1., round(float(value), 4)))
        if abs(getattr(updated, field_name) - val) < 1e-6 and (val == 0.0 or updated.enabled):
            return
        setattr(updated, field_name, val)
        if val != 0.:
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
        if preset_key != 'reset':
            # Preserve the user's current Distinguish Faces selection when switching recipes
            updated.distinguish_faces = clip.beauty.distinguish_faces
            updated.target_face_index = clip.beauty.target_face_index
            updated.use_face_mesh = clip.beauty.use_face_mesh
            updated.waist_slim = clip.beauty.waist_slim
            for key in (*ADVANCED_FIELDS,'retouch_strokes'):
                setattr(updated,key,copy.deepcopy(getattr(clip.beauty,key)))
            for field in ('use_selfie_mask', 'use_feature_mask', 'tint_region', 'tint_rgb', 'tint_mix'):
                setattr(updated, field, getattr(clip.beauty, field))
        if updated == clip.beauty:
            return False
        msg = tr('Portrait beauty reset.') if preset_key == 'reset' else tr('Applied portrait beauty preset.')
        return self._commit_beauty_settings(updated, msg)

    def save_current_beauty_recipe(self, name: str | None = None) -> dict | None:
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip) or not clip.beauty.is_active():
            return None
        if name is None:
            text, ok = QInputDialog.getText(
                self, tr('Save beauty recipe'), tr('Recipe name:'),
                text=tr('My Beauty Look'),
            )
            if not ok or not text.strip():
                return None
            name = text.strip()
        recipe=copy.deepcopy(clip.beauty)
        recipe.retouch_strokes=[]
        entry = save_custom_beauty_recipe(name, recipe)
        self._reload_custom_beauty_recipes_combo()
        idx = self.beauty_custom_combo.findData(entry['id'])
        if idx >= 0:
            self.beauty_custom_combo.setCurrentIndex(idx)
        self.beauty_delete_recipe_button.setEnabled(idx > 0)
        self.statusBar().showMessage(tr('Saved beauty recipe "{name}".', name=entry['name']), 4000)
        return entry

    def _on_custom_recipe_activated(self, index: int) -> None:
        rid = self.beauty_custom_combo.itemData(index)
        self.beauty_delete_recipe_button.setEnabled(bool(rid))
        if not rid:
            return
        recipes = load_custom_beauty_recipes()
        found = next((r for r in recipes if r['id'] == rid), None)
        if found is None:
            return
        clip = self._selected_beauty_clip()
        if not self._beauty_edit_allowed(clip):
            return
        updated = BeautySettings.from_dict(found['settings'])
        updated.retouch_strokes = copy.deepcopy(clip.beauty.retouch_strokes)
        updated.distinguish_faces = clip.beauty.distinguish_faces
        updated.target_face_index = clip.beauty.target_face_index
        self._commit_beauty_settings(updated, tr('Applied saved recipe "{name}".', name=found['name']))

    def delete_selected_beauty_recipe(self) -> bool:
        rid = self.beauty_custom_combo.currentData()
        if not rid:
            return False
        deleted = delete_custom_beauty_recipe(str(rid))
        self._reload_custom_beauty_recipes_combo()
        self.beauty_delete_recipe_button.setEnabled(False)
        if deleted:
            self.statusBar().showMessage(tr('Deleted saved beauty recipe.'), 3500)
        return deleted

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
        payload = {}
        for target in targets:
            spec=copy.deepcopy(clip.beauty)
            spec.retouch_strokes=copy.deepcopy(target.beauty.retouch_strokes)
            payload[target.id]={'beauty':spec}
        result = self.edit(lambda: self.editor.update_clips_batch(payload))
        if result is None:
            return False
        self.statusBar().showMessage(tr('Synced portrait beauty to {count} clips on this track.', count=len(targets)), 5000)
        return True

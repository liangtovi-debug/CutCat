"""Real, frame-based sticker and ordered-effect controls for the Qt editor.

Controls stage edits until Apply. Every command is one model transaction and
therefore one undo step; loading a selection never mutates the project.
"""
from __future__ import annotations

import copy
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt, QSettings, QSize
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidgetItem, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .ae_plugins import (
    AEPluginEntry, DEFAULT_USER_PLUGIN_DIR, build_clip_effects_for_plugin,
    default_windows_ae_plugin_dirs, detect_aerender_executable,
    render_aep_via_aerender, scan_ae_plugins,
)
from .color_widgets import ResolveSliderBar
from .i18n import get_locale, locale_events, tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QListWidgetItem, QTableWidget
from .ui_card_icons import effect_card_icon, transition_card_icon
from .ui_asset_gallery import AssetGallery, DETAIL, TITLE

from .model import ClipEffect, Overlay, OverlayKeyframe
from .overlay_render import (
    OverlayRenderError, format_custom_chroma_kind, parse_chroma_key_color,
    render_chroma_matte_frame,
)


class EffectsPanelMixin:
    def export_hdr_cut_ui(self, *, use_grade=False):
        from .hdr_cut import _timeline, export_hdr_cut
        if self.closing or not self._preview_tab_is_current():
            return
        if self.jobs:
            self.statusBar().showMessage(tr('Finish or cancel the current task before exporting HDR.'), 5000)
            return
        state = self.editor, self.editor.revision, self.revision, self._preview_tab_epoch
        project = copy.deepcopy(self.project)
        try:
            clips, media = _timeline(project, allow_captions=use_grade)
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, tr('HDR export'), tr_error(exc))
            return
        if any(media[c.media_id].color_transfer not in ('arib-std-b67', 'smpte2084') for c in clips):
            QMessageBox.warning(self, tr('HDR export'), tr('The source must already be tagged HLG or PQ.'))
            return
        grade = None
        if use_grade:
            from .ui_hdr_grade import HDRGradeDialog
            dialog = HDRGradeDialog(self)
            if not dialog.exec() or self.closing:
                return
            grade = dialog.value()
        path, _ = QFileDialog.getSaveFileName(
            self, tr('HDR output trim · OCIO') if use_grade else tr('Original HDR cuts · lossless HEVC Main 10 · large files'),
            'HDR-master.mov', tr('HEVC Main 10 video (*.mov)'),
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not path or self.closing:
            return
        if (self.jobs or not self._preview_tab_is_current()
                or state != (self.editor, self.editor.revision, self.revision, self._preview_tab_epoch)):
            self.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
            return
        if not path.lower().endswith('.mov'):
            path += '.mov'
        def operation(cancel, progress):
            return export_hdr_cut(project, path, cancel=cancel, progress=progress, grade=grade)
        def done(output):
            self.statusBar().showMessage(tr('Verified HDR master saved to {path}', path=str(output)), 8000)
        return self.start_job(tr('Checking HDR sources and exporting hard cuts…'), operation, done, 'export')

    def export_portrait_webm_ui(self):
        if self.closing or not self._preview_tab_is_current():
            return
        if self.jobs:
            self.statusBar().showMessage(tr('Finish or cancel the current task before exporting a portrait.'), 5000)
            return
        clip = self.selected_parameter_clip()
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)
        if (media is None or media.compound_id or not media.has_video
                or not self.project.is_video_track(clip.track)):
            self.statusBar().showMessage(tr('Select a video clip from a local file first.'), 6000)
            return
        state = self.editor, self.editor.revision, self.revision, self._preview_tab_epoch
        path, _ = QFileDialog.getSaveFileName(
            self, tr('Export portrait with automatic cutout · no audio, background or timeline effects'),
            Path(media.path).stem + '-portrait.webm', tr('Transparent VP9 video (*.webm)'),
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not path or self.closing:
            return
        if (self.jobs or not self._preview_tab_is_current() or self.selected_parameter_clip() is not clip
                or state != (self.editor, self.editor.revision, self.revision, self._preview_tab_epoch)):
            self.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
            return
        if not path.lower().endswith('.webm'):
            path += '.webm'
        project, clip_id = copy.deepcopy(self.project), clip.id
        def operation(cancel, progress):
            from .alpha_webm import export_portrait_webm
            return export_portrait_webm(project, clip_id, path, cancel=cancel, progress=progress)
        def done(output):
            self.statusBar().showMessage(tr('Exported transparent portrait to {path}', path=str(output)), 8000)
        return self.start_job(tr('Exporting transparent portrait…'), operation, done, 'export')

    def build_effects_panels(self):
        """Build independent top-level panels, keeping their edit state separate."""
        self.overlay_selection = ''
        self.effect_selection = ''
        self.effect_clip_selection = ''
        self._fx_clip_syncing = False
        self._effect_panel_clip_id = ''
        self._effect_panel_session = None
        self._effect_panel_snapshot = None
        self._loaded_effect_context = None
        self.sticker_job = None
        self.stickers_panel = self._build_stickers()
        self.stickers_panel.setObjectName('stickersPanel')
        self.clip_effects_panel = self._build_clip_effects()
        self.clip_effects_panel.setObjectName('clipEffectsPanel')
        locale_events.changed.connect(self._update_overlay_cards)
        locale_events.changed.connect(self._update_effect_cards)

    @staticmethod
    def _frame_spin(minimum=0, maximum=100_000_000):
        spin = QSpinBox(); spin.setRange(minimum, maximum)
        spin.setKeyboardTracking(False)
        return spin

    @staticmethod
    def _transform_spins():
        fields = {}
        for key, low, high, value, suffix in [
            ('x', -16384, 16384, 0, ' px'),
            ('y', -16384, 16384, 0, ' px'),
            ('scale', .01, 16, 1, ' ×'),
            ('opacity', 0, 1, 1, ''),
        ]:
            spin = QDoubleSpinBox(); spin.setRange(low, high)
            spin.setDecimals(3 if key in ('scale', 'opacity') else 1)
            spin.setSingleStep(.05 if key in ('scale', 'opacity') else 1)
            spin.setValue(value); spin.setSuffix(suffix); spin.setKeyboardTracking(False)
            fields[key] = spin
        return fields

    def _build_stickers(self):
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        panel = QWidget(); layout = QVBoxLayout(panel); scroll.setWidget(panel)
        layout.setSpacing(7)
        note = QLabel(tr('Sticker pack · double-click or use +'))
        note.setToolTip(tr('Original local stickers · no downloads\nStickers sit above picture, below subtitles. Build preview after edits.'))
        note.setWordWrap(True); layout.addWidget(note)
        self.sticker_choice = QComboBox(); self.sticker_choice.setIconSize(QSize(28, 28))
        self.sticker_gallery = AssetGallery('stickerGallery')
        self.sticker_gallery.enable_drag_mime('application/x-cutcat-sticker-id')
        self.sticker_gallery.setAccessibleName(tr('Sticker library'))
        self._populate_original_stickers()
        self.sticker_choice.hide()
        layout.addWidget(self.sticker_choice)
        layout.addWidget(self.sticker_gallery)
        self.sticker_gallery.currentRowChanged.connect(self._on_sticker_gallery_selected)
        self.sticker_gallery.itemDoubleClicked.connect(lambda *_: self.add_original_sticker())
        self.sticker_gallery.addRequested.connect(self.add_original_sticker)
        self.sticker_choice.currentIndexChanged.connect(self._on_sticker_choice_synced)
        self.add_original_sticker_button = self._button(tr('Add original sticker'), self.add_original_sticker, True)
        self.more_stickers_button = self._button(tr('More original stickers'), self._enable_extended_stickers)
        self.more_stickers_button.setToolTip(tr('Load the extended local sticker pack'))
        self.import_sticker_button = self._icon_button(tr('Import PNG / animation pack…'), 'icon-folder-plus.svg', self.import_sticker_dialog)
        actions = QHBoxLayout()
        actions.addWidget(self.add_original_sticker_button, 1)
        actions.addWidget(self.import_sticker_button)
        layout.addLayout(actions)
        # Reserve a separate row for loading the pack and its longer success label.
        layout.addWidget(self.more_stickers_button)
        self.overlay_list = AssetGallery('timelineStickers', compact=True)
        self.overlay_list.setAccessibleName(tr('Timeline stickers'))
        self.overlay_list.currentItemChanged.connect(self.load_overlay)
        layout.addWidget(self.overlay_list)
        self.overlay_asset_label = QLabel(tr('Choose a sticker or import a local asset.'))
        self.overlay_asset_label.setWordWrap(True); layout.addWidget(self.overlay_asset_label)
        self.overlay_controls = QWidget(); layout.addWidget(self.overlay_controls)
        controls = QVBoxLayout(self.overlay_controls); controls.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout(); controls.addLayout(form)
        self.overlay_start = self._frame_spin()
        self.overlay_duration = self._frame_spin(1); self.overlay_duration.setValue(60)
        self.overlay_z = self._frame_spin(-(2**31), 2**31 - 1)
        self.overlay_enabled = QCheckBox(tr('Show sticker')); self.overlay_enabled.setChecked(True)
        form.addRow(tr('Start · project frame'), self.overlay_start)
        form.addRow(tr('Duration · frames'), self.overlay_duration)
        form.addRow(tr('Layer · higher is on top'), self.overlay_z)
        form.addRow(self.overlay_enabled)
        row = QHBoxLayout()
        row.addWidget(self._button(tr('Apply timing / layer'), self.apply_overlay_timing))
        self.delete_overlay_button = self._button(tr('Delete sticker'), self.delete_overlay)
        row.addWidget(self.delete_overlay_button); controls.addLayout(row)
        base = QGroupBox(tr('First-frame transform')); base_form = QFormLayout(base)
        self.overlay_transform = self._transform_spins()
        for key, label in [('x', tr('Left')), ('y', tr('Top')), ('scale', tr('Scale')), ('opacity', tr('Opacity'))]:
            base_form.addRow(label, self.overlay_transform[key])
        base_form.addRow(self._button(tr('Apply first-frame transform'), self.apply_overlay_transform))
        controls.addWidget(base)
        self.keyframe_toggle = QCheckBox(tr('Advanced · transform keyframes'))
        self.keyframe_toggle.setToolTip(tr('Animate sticker position, uniform scale and opacity over relative frames.'))
        controls.addWidget(self.keyframe_toggle)
        self.keyframe_panel = QGroupBox(tr('Sticker animation'))
        advanced = QVBoxLayout(self.keyframe_panel)
        note = QLabel(tr('Values interpolate linearly between keys. Frame 0 is the starting pose; the final pose holds to the end.'))
        note.setWordWrap(True); advanced.addWidget(note)
        self.overlay_keyframes = QTableWidget(0, 5)
        self.overlay_keyframes.setHorizontalHeaderLabels([tr('Frame'), tr('Left'), tr('Top'), tr('Scale'), tr('Opacity')])
        self.overlay_keyframes.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.overlay_keyframes.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.overlay_keyframes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.overlay_keyframes.verticalHeader().hide()
        self.overlay_keyframes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.overlay_keyframes.setMinimumHeight(115); self.overlay_keyframes.setMaximumHeight(165)
        self.overlay_keyframes.itemSelectionChanged.connect(self.load_overlay_keyframe)
        advanced.addWidget(self.overlay_keyframes)
        keyform = QFormLayout(); advanced.addLayout(keyform)
        self.overlay_keyframe_frame = self._frame_spin()
        keyform.addRow(tr('Relative frame'), self.overlay_keyframe_frame)
        self.overlay_keyframe_values = self._transform_spins()
        for key, label in [('x', tr('Left')), ('y', tr('Top')), ('scale', tr('Scale')), ('opacity', tr('Opacity'))]:
            keyform.addRow(label, self.overlay_keyframe_values[key])
        row = QHBoxLayout()
        row.addWidget(self._button(tr('Add / replace key'), self.apply_overlay_keyframe))
        self.delete_keyframe_button = self._button(tr('Delete key'), self.delete_overlay_keyframe)
        row.addWidget(self.delete_keyframe_button); advanced.addLayout(row)
        controls.addWidget(self.keyframe_panel)
        self.keyframe_toggle.toggled.connect(self.keyframe_panel.setVisible)
        self.keyframe_panel.hide()
        layout.addStretch(); return scroll

    def _populate_original_stickers(self):
        # Resource discovery stays in the asset module so installed apps and
        # source checkouts resolve the same owned, packaged resources.
        try:
            from .sticker_assets import builtin_stickers
            entries = builtin_stickers()
        except (ImportError, OSError):
            entries = []
        self._append_sticker_entries(entries)

    def _append_sticker_entries(self, entries):
        from .sticker_assets import load_sticker
        for entry in entries:
            if isinstance(entry, dict):
                title, path = entry['name'], entry['path']
            else:
                title, path = entry
            if self.sticker_choice.findData(str(path)) >= 0:
                continue
            try:
                thumbnail = QIcon(str(load_sticker(path).frames[0]))
            except ValueError:
                thumbnail = QIcon()
            title = tr(title)
            self.sticker_choice.addItem(thumbnail, title, str(path))
            card = QListWidgetItem(thumbnail, title)
            card.setToolTip(tr('Double-click to add to timeline'))
            self.sticker_gallery.addItem(card)
        self.sticker_gallery.reflow()
        if not self.sticker_choice.count():
            self.sticker_choice.addItem(tr('No bundled assets available'), None)
        elif self.sticker_gallery.count():
            self.sticker_gallery.setCurrentRow(0)

    def _enable_extended_stickers(self):
        try:
            from .sticker_assets import extended_stickers
            self._append_sticker_entries(extended_stickers())
        except (ImportError, OSError):
            return
        self.more_stickers_button.setEnabled(False)
        self.more_stickers_button.setText(tr('Extended sticker pack loaded'))

    def _on_sticker_gallery_selected(self, row: int):
        if 0 <= row < self.sticker_choice.count() and self.sticker_choice.currentIndex() != row:
            self.sticker_choice.setCurrentIndex(row)

    def _on_sticker_choice_synced(self, row: int):
        if hasattr(self, 'sticker_gallery') and 0 <= row < self.sticker_gallery.count() and self.sticker_gallery.currentRow() != row:
            self.sticker_gallery.blockSignals(True)
            self.sticker_gallery.setCurrentRow(row)
            self.sticker_gallery.blockSignals(False)

    def sticker_display_name(self, path):
        index = self.sticker_choice.findData(str(path))
        return self.sticker_choice.itemText(index) if index >= 0 else Path(path).stem

    def _build_clip_effects(self):
        class _EffectsPanelWrapper(QWidget):
            def __init__(self, scroll_area):
                super().__init__()
                self._scroll = scroll_area
            def verticalScrollBar(self): return self._scroll.verticalScrollBar()
            def horizontalScrollBar(self): return self._scroll.horizontalScrollBar()
            def viewport(self): return self._scroll.viewport()
            def ensureWidgetVisible(self, *args, **kwargs): return self._scroll.ensureWidgetVisible(*args, **kwargs)

        scroll = QScrollArea(); scroll.setWidgetResizable(True); self.clip_effects_scroll = scroll
        wrapper = _EffectsPanelWrapper(scroll); wrapper.setObjectName('clipEffectsPanel')
        outer = QVBoxLayout(wrapper); outer.setContentsMargins(7, 6, 7, 6); outer.setSpacing(6)

        # Studio 2.2 Screen A header: Effects Library title + live search bar (pinned above scroll!)
        fx_top = QHBoxLayout(); fx_top.setContentsMargins(0, 0, 0, 0); fx_top.setSpacing(6)
        fx_heading = QLabel(tr('Effects Library')); fx_heading.setProperty('sectionHeading', True)
        self.effect_search = QLineEdit()
        self.effect_search.setPlaceholderText(tr('Search effects, transitions or FX plugins…'))
        self.effect_search.setClearButtonEnabled(True)
        self.effect_search.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.effect_search.setAccessibleName(tr('Search effects, transitions or FX plugins…'))
        self.effect_search.textChanged.connect(self._populate_effect_gallery)
        self.effect_search.textChanged.connect(self._populate_live_fx_gallery)
        fx_top.addWidget(fx_heading)
        fx_top.addWidget(self.effect_search, 1)
        outer.addLayout(fx_top)

        # Studio 2.2 Screen A single-row sleek pill category bar (pinned above scroll!)
        self._effect_category = 'all'
        self._effect_cat_specs = (
            ('all', 'All', None),
            ('favorites', '★', None),
            ('live_fx', 'Live FX', set()),
            ('video_fx', 'FX Video', {
                'blur', 'vignette', 'film_grain', 'rgb_split', 'directional_blur',
                'dream_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic',
                'fisheye_lens', 'ghost_trail', 'mirror_split',
                'sepia_tone', 'monochrome', 'sharpen', 'saturation_boost', 'negative',
            }),
            ('portrait_fx', 'FX Portrait', {
                'chroma_key_green', 'chroma_key_blue', 'chroma_key:#00b140',
                'portrait_glow', 'portrait_silhouette', 'portrait_cutout',
            }),
            ('transitions', 'Transitions', set()),
            ('ae_plugins', 'FX Plug', set()),
        )
        cat_grid = QGridLayout()
        cat_grid.setContentsMargins(0, 0, 0, 0)
        cat_grid.setSpacing(3)
        self.effect_cat_buttons = {}
        # 2 compact rows (4 pills top, 3 pills bottom) so EN & ZH labels never clip at 1366px or 200% HiDPI
        for idx, (key, label, _kinds) in enumerate(self._effect_cat_specs):
            pill = QPushButton(tr(label))
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setChecked(key == 'all')
            if key == 'favorites':
                pill.setToolTip(tr('★ Favorites & Recently Used'))
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _=False, k=key: self._select_effect_category(k))
            if idx < 4:
                cat_grid.addWidget(pill, 0, idx * 3, 1, 3)
            else:
                cat_grid.addWidget(pill, 1, (idx - 4) * 4, 1, 4)
            self.effect_cat_buttons[key] = pill
        outer.addLayout(cat_grid)

        outer.addWidget(scroll, 1)
        panel = QWidget(); layout = QVBoxLayout(panel); scroll.setWidget(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.effects_clip_label = QLabel(tr('Select a picture clip on the timeline.'))
        self.effects_clip_label.setStyleSheet('color: #7D849B; font-size: 8pt;')
        self.effects_clip_label.setWordWrap(True)
        self.effects_clip_label.setToolTip(tr('Effects run top to bottom after clip color correction, before picture compositing. Reorder to change the result.'))
        self.effects_clip_label.hide()
        layout.addWidget(self.effects_clip_label)

        # Inline Live FX direct-mount panel (visible when 'Live FX' category is active)
        self.live_fx_panel = QWidget()
        lfx_vbox = QVBoxLayout(self.live_fx_panel)
        lfx_vbox.setContentsMargins(0, 0, 0, 0)
        lfx_vbox.setSpacing(5)
        self.live_fx_gallery = AssetGallery('liveFxGallery', min_cell_w=88, max_rows=3)
        self.live_fx_gallery.enable_drag_mime('application/x-cutcat-livefx-kind')
        self.live_fx_gallery.setAccessibleName(tr('Live FX'))
        self.live_fx_gallery.addRequested.connect(self._apply_selected_live_fx_node)
        self.live_fx_gallery.itemDoubleClicked.connect(lambda *_: self._apply_selected_live_fx_node())
        self.live_fx_gallery.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.live_fx_gallery.customContextMenuRequested.connect(lambda pt: self._open_fx_favorite_menu(self.live_fx_gallery, 'live_fx', pt))
        lfx_vbox.addWidget(self.live_fx_gallery)
        lfx_cta_row = QHBoxLayout()
        lfx_cta_row.setContentsMargins(0, 0, 0, 0)
        lfx_cta_row.setSpacing(4)
        self.live_fx_apply_button = self._button(tr('Mount Live FX to clip'), self._apply_selected_live_fx_node, True)
        self.live_fx_apply_button.setMinimumWidth(0)
        self.live_fx_apply_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.live_fx_studio_button = self._button(tr('Live FX Studio…'), lambda: self.open_live_fx_stack_dialog(0))
        self.live_fx_studio_button.setObjectName('soundCatChip')
        self.live_fx_studio_button.setMinimumWidth(0)
        self.live_fx_studio_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        lfx_cta_row.addWidget(self.live_fx_apply_button, 1)
        lfx_cta_row.addWidget(self.live_fx_studio_button, 1)
        lfx_vbox.addLayout(lfx_cta_row)
        self._populate_live_fx_gallery()
        locale_events.changed.connect(self._populate_live_fx_gallery)
        self.live_fx_panel.hide()
        layout.addWidget(self.live_fx_panel)

        # Inline Transitions gallery view (visible when 'Transitions' category is active)
        self.effects_transitions_panel = QWidget()
        tr_vbox = QVBoxLayout(self.effects_transitions_panel)
        tr_vbox.setContentsMargins(0, 0, 0, 0)
        tr_vbox.setSpacing(5)
        self.effects_transition_gallery = AssetGallery('inlineTransitionGallery', min_cell_w=88, max_rows=3)
        self.effects_transition_gallery.enable_drag_mime('application/x-cutcat-transition')
        self.effects_transition_gallery.setAccessibleName(tr('Video transitions · video only'))
        self.effects_transition_gallery.addRequested.connect(self._apply_selected_inline_transition)
        self.effects_transition_gallery.itemDoubleClicked.connect(lambda *_: self._apply_selected_inline_transition())
        tr_vbox.addWidget(self.effects_transition_gallery)
        self._populate_inline_transition_gallery()
        locale_events.changed.connect(self._populate_inline_transition_gallery)
        self.effects_transitions_panel.hide()
        layout.addWidget(self.effects_transitions_panel)

        # Inline AE Plugins Compatibility view (visible when 'AE Plugins' category is active)
        self.ae_plugins_panel = QWidget()
        ae_vbox = QVBoxLayout(self.ae_plugins_panel)
        ae_vbox.setContentsMargins(0, 0, 0, 0)
        ae_vbox.setSpacing(5)
        ae_bar = QHBoxLayout()
        ae_bar.setContentsMargins(0, 0, 0, 0)
        ae_bar.setSpacing(3)
        self.ae_scan_button = self._button(tr('Scan Plugins'), self.rescan_ae_plugins)
        self.ae_import_button = self._button(tr('Import…'), self.import_ae_plugin_file)
        self.ae_bridge_button = self._button(tr('Plugin Bridge…'), self.open_ae_bridge_dialog)
        for btn, tip in (
            (self.ae_scan_button, tr('Scan local external FX (.aex / .ffx), OpenFX, .cube LUT and CutCat .ccfx.json plugin folders.')),
            (self.ae_import_button, tr('Import a .ccfx.json FX plugin preset, .cube LUT, or register an external plugin folder.')),
            (self.ae_bridge_button, tr('Configure external plugin folders and local external render bridge.')),
        ):
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setToolTip(tip)
            ae_bar.addWidget(btn, 1)
        ae_vbox.addLayout(ae_bar)
        self.ae_plugin_gallery = AssetGallery('aePluginGallery', min_cell_w=92, max_rows=3)
        self.ae_plugin_gallery.enable_drag_mime('application/x-cutcat-ae-plugin')
        self.ae_plugin_gallery.setAccessibleName(tr('FX Plugins'))
        self.ae_plugin_gallery.addRequested.connect(self._apply_selected_ae_plugin)
        self.ae_plugin_gallery.itemDoubleClicked.connect(lambda *_: self._apply_selected_ae_plugin())
        ae_vbox.addWidget(self.ae_plugin_gallery)
        ae_apply_row = QHBoxLayout(); ae_apply_row.setContentsMargins(0, 0, 0, 0); ae_apply_row.setSpacing(4)
        self.ae_apply_button = self._button(tr('Apply plugin to clip'), self._apply_selected_ae_plugin, True)
        self.ae_apply_button.setMinimumWidth(0)
        self.ae_apply_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.ae_add_track_button = self._button(tr('Add plugin to FX track'), self._apply_selected_ae_plugin_to_fx_track)
        self.ae_add_track_button.setObjectName('soundCatChip')
        self.ae_add_track_button.setMinimumWidth(0)
        self.ae_add_track_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.ae_add_track_button.setToolTip(tr('Place this FX plugin on a dedicated FX track above the video so you can freely drag its length.'))
        ae_apply_row.addWidget(self.ae_apply_button, 1); ae_apply_row.addWidget(self.ae_add_track_button, 1)
        ae_vbox.addLayout(ae_apply_row)
        self._ae_plugins: list[AEPluginEntry] = []
        self.rescan_ae_plugins(notify=False)
        locale_events.changed.connect(self._populate_ae_plugin_gallery)
        self.ae_plugins_panel.hide()
        layout.addWidget(self.ae_plugins_panel)

        # Selected FX track clip editor (shown when an FX track adjustment clip is selected on Timeline)
        self.fx_track_editor = QGroupBox(tr('Selected FX track clip'))
        fxe_v = QVBoxLayout(self.fx_track_editor); fxe_v.setSpacing(5)
        self.fx_clip_info = QLabel('')
        self.fx_clip_info.setObjectName('sectionHint')
        self.fx_clip_info.setWordWrap(True)
        fxe_v.addWidget(self.fx_clip_info)
        self.fx_clip_enabled = QCheckBox(tr('Enable FX clip'))
        self.fx_clip_enabled.toggled.connect(self._on_fx_clip_enabled_toggled)
        fxe_v.addWidget(self.fx_clip_enabled)
        fx_amt_hdr = QHBoxLayout(); fx_amt_hdr.setContentsMargins(0, 0, 0, 0)
        fx_amt_hdr.addWidget(QLabel(tr('Intensity')), 1)
        self.fx_clip_amount_label = QLabel('0.40')
        self.fx_clip_amount_label.setObjectName('sectionHint')
        fx_amt_hdr.addWidget(self.fx_clip_amount_label)
        fxe_v.addLayout(fx_amt_hdr)
        self.fx_clip_amount_slider = ResolveSliderBar(0.0, 1.0, 0.4, step=0.02, accent='#c084fc')
        self.fx_clip_amount_slider.previewed.connect(lambda v: self.fx_clip_amount_label.setText(f'{v:.2f}'))
        self.fx_clip_amount_slider.committed.connect(self._on_fx_clip_amount_committed)
        fxe_v.addWidget(self.fx_clip_amount_slider)
        self.fx_mix_button = self._button(tr('◆ FX mix at playhead…'), self.edit_fx_mix)
        self.fx_mix_button.setMinimumWidth(0)
        self.fx_mix_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fxe_v.addWidget(self.fx_mix_button)
        fx_btns = QHBoxLayout(); fx_btns.setContentsMargins(0, 0, 0, 0); fx_btns.setSpacing(4)
        self.fx_clip_split_btn = self._button(tr('Split at playhead'), self.split_selected_effect_clip)
        self.fx_clip_delete_btn = self._button(tr('Delete FX clip'), self.delete_selected_effect_clip)
        for btn in (self.fx_clip_split_btn, self.fx_clip_delete_btn):
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fx_btns.addWidget(self.fx_clip_split_btn, 1); fx_btns.addWidget(self.fx_clip_delete_btn, 1)
        fxe_v.addLayout(fx_btns)
        self.fx_track_editor.hide()
        layout.addWidget(self.fx_track_editor)

        self.effects_controls = QWidget(); layout.addWidget(self.effects_controls)
        controls = QVBoxLayout(self.effects_controls); controls.setContentsMargins(0, 0, 0, 0)
        self.effect_kind = QComboBox()
        # Keep blur=0 and vignette=1 for strict backward test compatibility.
        self.effect_kind.addItem(tr('Gaussian blur'), 'blur')
        self.effect_kind.addItem(tr('Vignette'), 'vignette')
        self.effect_kind.addItem(tr('Chroma key · Green screen'), 'chroma_key_green')
        self.effect_kind.addItem(tr('Chroma key · Blue screen'), 'chroma_key_blue')
        self.effect_kind.addItem(tr('Chroma key · Custom color'), 'chroma_key:#00b140')
        self.effect_kind.addItem(tr('RGB Split · Chromatic glitch'), 'rgb_split')
        self.effect_kind.addItem(tr('Film grain · 35mm cinema'), 'film_grain')
        self.effect_kind.addItem(tr('Directional blur · Speed pan'), 'directional_blur')
        self.effect_kind.addItem(tr('Dream glow · Optical bloom'), 'dream_glow')
        self.effect_kind.addItem(tr('VHS retro · CRT scanlines'), 'vhs_retro')
        self.effect_kind.addItem(tr('Neon edge · Anime sketch'), 'neon_edge')
        self.effect_kind.addItem(tr('Pixel mosaic · Retro block'), 'pixel_mosaic')
        self.effect_kind.addItem(tr('Fisheye lens · Wide warp'), 'fisheye_lens')
        self.effect_kind.addItem(tr('Ghost trail · Motion echo'), 'ghost_trail')
        self.effect_kind.addItem(tr('Mirror split · Symmetry'), 'mirror_split')
        self.effect_kind.addItem(tr('Portrait halo · Warm glow'), 'portrait_glow')
        self.effect_kind.addItem(tr('Portrait silhouette · Rim contrast'), 'portrait_silhouette')
        self.effect_kind.addItem(tr('AI portrait cutout · no green screen'), 'portrait_cutout')
        self.effect_kind.addItem(tr('Sepia tone · warm film'), 'sepia_tone')
        self.effect_kind.addItem(tr('Monochrome · black and white'), 'monochrome')
        self.effect_kind.addItem(tr('Sharpen · crisp detail'), 'sharpen')
        self.effect_kind.addItem(tr('Saturation boost · vivid color'), 'saturation_boost')
        self.effect_kind.addItem(tr('Negative · invert color'), 'negative')
        self.effect_kind.hide()
        controls.addWidget(self.effect_kind)
        self.effect_gallery = AssetGallery('effectGallery', min_cell_w=80, max_cols=3, outer_scroll=scroll)
        self.effect_gallery.enable_drag_mime('application/x-cutcat-effect-kind')
        self.effect_gallery.setAccessibleName(tr('Effect library'))
        self.effect_gallery.addRequested.connect(self.add_clip_effect)
        self.effect_gallery.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.effect_gallery.customContextMenuRequested.connect(lambda pt: self._open_fx_favorite_menu(self.effect_gallery, 'effects', pt))
        self._populate_effect_gallery()
        self.effect_gallery.currentRowChanged.connect(self._on_effect_gallery_selected)
        self.effect_gallery.itemDoubleClicked.connect(lambda *_: self.add_clip_effect())
        self.effect_kind.currentIndexChanged.connect(self._on_effect_kind_synced)
        locale_events.changed.connect(self._populate_effect_gallery)
        controls.addWidget(self.effect_gallery)

        # Studio 2.2 Screen A pinned bottom dual action bar (always visible right below gallery!)
        self.effect_cta_bar = QWidget()
        fx_cta_row = QHBoxLayout(self.effect_cta_bar); fx_cta_row.setContentsMargins(0, 2, 0, 0); fx_cta_row.setSpacing(6)
        self.effect_add_track_button = self._button(tr('Add to FX track'), self.add_effect_to_fx_track, False)
        self.effect_add_track_button.setObjectName('secondaryAccent')
        self.effect_add_track_button.setMinimumWidth(0)
        self.effect_add_track_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.effect_add_track_button.setToolTip(tr('Add the selected effect to a dedicated FX track above video tracks. Drag its edges freely to adjust duration over all lower clips.'))
        self.effect_add_button = self._button(tr('Apply to clip'), self.add_clip_effect, True)
        self.effect_add_button.setMinimumWidth(0)
        self.effect_add_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fx_cta_row.addWidget(self.effect_add_track_button, 1)
        fx_cta_row.addWidget(self.effect_add_button, 1)
        outer.addWidget(self.effect_cta_bar)
        self.effect_list = AssetGallery('appliedEffects', compact=True, collapse_empty=True)
        self.effect_list.setAccessibleName(tr('Applied effects'))
        self.effect_list.currentItemChanged.connect(self.load_clip_effect)
        self.effect_list.itemClicked.connect(self.load_clip_effect)
        self.effect_list.itemActivated.connect(self.load_clip_effect)
        controls.addWidget(self.effect_list)
        self.effect_editor = QGroupBox(tr('Selected effect')); form = QFormLayout(self.effect_editor)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.effect_amount_label = QLabel(tr('Amount'))
        self.effect_amount = QDoubleSpinBox(); self.effect_amount.setKeyboardTracking(False)
        self.effect_amount.setDecimals(2)
        self.effect_amount_slider = ResolveSliderBar(0.0, 1.0, 0.0, step=0.05, accent='#9c7dff')
        self.effect_amount_slider.setToolTip(tr('Drag to adjust; double-click to reset to default.'))
        self.effect_amount_slider.previewed.connect(lambda v: (self.effect_amount.blockSignals(True), self.effect_amount.setValue(v), self.effect_amount.blockSignals(False), self._staged_effect_fields.add('amount')))
        self.effect_amount_slider.committed.connect(lambda v: (self.effect_amount.blockSignals(True), self.effect_amount.setValue(v), self.effect_amount.blockSignals(False), self._staged_effect_fields.add('amount')))
        self.effect_amount.valueChanged.connect(lambda v: self.effect_amount_slider.set_value(v))
        self.effect_enabled = QCheckBox(tr('Enable effect'))
        self.effect_color_label = QLabel(tr('Key color'))
        self.effect_color_row = QWidget()
        color_layout = QHBoxLayout(self.effect_color_row)
        color_layout.setContentsMargins(0, 0, 0, 0)
        color_layout.setSpacing(6)
        self.effect_color_button = QPushButton('#00FF00')
        self.effect_color_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.effect_color_button.setToolTip(tr('Choose any custom chroma key color (HEX / RGB)'))
        self.effect_color_button.clicked.connect(self.choose_chroma_key_color)
        self.effect_eyedropper_button = self._button(tr('Pick'), self.toggle_chroma_eyedropper)
        self.effect_eyedropper_button.setToolTip(tr('Sample a key color directly from the preview monitor'))
        color_layout.addWidget(self.effect_color_button, 1)
        color_layout.addWidget(self.effect_eyedropper_button)
        self.effect_color_label.hide(); self.effect_color_row.hide()
        self._staged_effect_kind = None
        form.addRow(self.effect_color_label, self.effect_color_row)
        form.addRow(self.effect_amount_label, self.effect_amount)
        form.addRow(self.effect_amount_slider)
        self.effect_radius_label = QLabel(tr('Vignette radius'))
        self.effect_feather_label = QLabel(tr('Vignette feather'))
        self.effect_radius = QDoubleSpinBox(); self.effect_feather = QDoubleSpinBox()
        for spin in (self.effect_radius, self.effect_feather):
            spin.setRange(.25, 2); spin.setDecimals(3); spin.setSingleStep(.05)
            spin.setValue(1); spin.setKeyboardTracking(False)
        self._staged_effect_fields = set()
        for name, spin in (('amount', self.effect_amount), ('radius', self.effect_radius),
                           ('feather', self.effect_feather)):
            spin.valueChanged.connect(lambda _value, name=name: self._staged_effect_fields.add(name))
            # Explicitly retyping the displayed value can reset an imported
            # full-precision value that rounds to the same visible number.
            spin.lineEdit().textEdited.connect(lambda _text, name=name: self._staged_effect_fields.add(name))
        radius_tip = tr('Larger radius protects a wider center; smaller radius darkens more of the image. 1.000 preserves the original radius.')
        feather_tip = tr('Higher feather spreads darkening inward; lower feather keeps more of the center clear. 1.000 preserves the original falloff.')
        for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
        for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
        form.addRow(self.effect_radius_label, self.effect_radius)
        form.addRow(self.effect_feather_label, self.effect_feather)
        self.effect_vignette_note = QLabel(tr('Stage settings, then Apply and build preview.'), self.effect_editor)
        self.effect_vignette_note.setWordWrap(True)
        self.effect_vignette_note.setToolTip(tr('Centered mathematical vignette, not physical lens simulation. Shape changes use per-pixel CPU processing and can slow preview/export. No live preview or animated controls. Default shape preserves legacy rendering; changing shape switches preview/H.264 to RGB processing and can change color.'))
        self.effect_vignette_note.hide()
        self.effect_studio_note = QLabel('', self.effect_editor)
        self.effect_studio_note.setWordWrap(True)
        self.effect_studio_note.hide()
        self.effect_matte_button = self._button(tr('Inspect alpha matte'), self.inspect_chroma_matte)
        self.effect_matte_button.setMinimumWidth(0)
        self.effect_matte_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.effect_matte_button.setToolTip(tr('Render the current frame straight-alpha matte (white = keep, black = transparent)'))
        self.effect_matte_button.hide()
        form.addRow(self.effect_matte_button)
        self.cutout_refine_button = self._button(tr('Refine cutout…'), self._refine_cutout)
        self.cutout_refine_button.setMinimumWidth(0)
        self.cutout_refine_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cutout_refine_button.hide()
        form.addRow(self.cutout_refine_button)
        form.addRow(self.effect_enabled)
        self.effect_apply_button = self._button(tr('Apply effect settings'), self.apply_clip_effect)
        self.effect_apply_button.setMinimumWidth(0)
        self.effect_apply_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        form.addRow(self.effect_apply_button)
        row = QHBoxLayout()
        self.effect_up_button = self._button(tr('Move up'), lambda: self.move_clip_effect(-1))
        self.effect_down_button = self._button(tr('Move down'), lambda: self.move_clip_effect(1))
        for b in (self.effect_up_button, self.effect_down_button):
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row.addWidget(self.effect_up_button); row.addWidget(self.effect_down_button); form.addRow(row)
        del_fx_btn = self._button(tr('Delete effect'), self.delete_clip_effect)
        del_fx_btn.setMinimumWidth(0)
        del_fx_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        form.addRow(del_fx_btn)
        controls.addWidget(self.effect_editor)
        self.effects_transition_button = self._button(tr('Video transitions…'), self.add_video_transition_dialog)
        self.effects_transition_button.setMinimumWidth(0)
        self.effects_transition_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.effects_transition_button.setIcon(QIcon(str(Path(__file__).parent / 'assets/ui/icon-transition.svg')))
        self.effects_transition_button.setToolTip(tr('Select two adjacent video clips on the same track to add or edit a transition.'))
        self.effects_transitions_panel.layout().addWidget(self.effects_transition_button)
        layout.addStretch(); return wrapper

    def selected_overlay(self):
        return next((o for o in self.project.overlays if o.id == self.overlay_selection), None)

    def selected_effect(self):
        # The independent panel may retain a read-only selection while a
        # caption or sticker is active. Mutations must also use effect_clip().
        if len(self.selected_clip_ids) > 1 and self.selected_parameter_clip() is None:
            return None
        clip = self._effect_panel_clip()
        return next((e for e in clip.effects if e.id == self.effect_selection), None) if clip else None

    def _effect_panel_clip(self):
        if self._effect_panel_session != (id(self.editor), self.editor.session_id):
            return None
        return next((c for c in self.project.clips if c.id == self._effect_panel_clip_id), None)

    def effect_clip(self):
        """An effect owns an explicit clip anchor, not a clip selection.

        Never use the primary anchor of a multi-selection as an implicit edit
        target. The retained anchor is valid only while an effect is active.
        """
        if self.active_selection_type not in ('clip', 'effect'):
            return None
        panel_clip = self._effect_panel_clip()
        if panel_clip is None:
            return None
        clip = self.selected_parameter_clip()
        if clip is not None and clip.id == panel_clip.id:
            return clip
        if self.active_selection_type == 'effect' and not self.selected_clip_ids:
            return panel_clip if panel_clip.id == self.selection else None
        return None

    def _refresh_effect_enabled(self):
        clip = self._effect_panel_clip()
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)
        self.effects_controls.setEnabled(bool(clip and self.project.is_video_track(clip.track) and media and media.has_video)
                                         and (len(self.selected_clip_ids) <= 1 or self.selected_parameter_clip() is not None))
        editable = self._picture_clip_selected()
        self.effect_kind.setEnabled(editable); self.effect_add_button.setEnabled(editable)
        if hasattr(self, 'effect_gallery'):
            self.effect_gallery.setEnabled(editable)
        self.effect_editor.setEnabled(editable and self.selected_effect() is not None)
        self.effect_editor.setVisible(bool(self.effect_selection))

    @staticmethod
    def _card_label(kind):
        names = {
            'blur': 'Gaussian blur', 'vignette': 'Vignette',
            'chroma_key_green': 'Green screen', 'chroma_key_blue': 'Blue screen',
            'portrait_soften': 'Skin smoothing', 'chroma_key': 'Custom key',
            'rgb_split': 'RGB split', 'film_grain': 'Film grain',
            'directional_blur': 'Speed blur',
            'dream_glow': 'Dream glow', 'vhs_retro': 'VHS retro',
            'neon_edge': 'Neon edge', 'pixel_mosaic': 'Mosaic',
            'fisheye_lens': 'Fisheye', 'ghost_trail': 'Ghost trail',
            'mirror_split': 'Mirror', 'portrait_glow': 'Portrait glow',
            'portrait_silhouette': 'Silhouette', 'portrait_cutout': 'AI portrait cutout',
            'sepia_tone': 'Sepia tone', 'monochrome': 'Monochrome', 'sharpen': 'Sharpen',
            'saturation_boost': 'Saturation boost', 'negative': 'Negative',
            'face_brighten': 'Skin brighten', 'face_clarity': 'Eye clarity',
        }
        return tr(names.get(kind.split(':')[0], kind))

    def _select_effect_category(self, key: str):
        self._effect_category = key
        for cat_key, pill in getattr(self, 'effect_cat_buttons', {}).items():
            pill.blockSignals(True)
            pill.setChecked(cat_key == key)
            pill.blockSignals(False)
        is_lfx = key == 'live_fx'
        is_tr = key == 'transitions'
        is_ae = key == 'ae_plugins'
        if hasattr(self, 'live_fx_panel'):
            self.live_fx_panel.setVisible(is_lfx)
        if hasattr(self, 'effects_transitions_panel'):
            self.effects_transitions_panel.setVisible(is_tr)
        if hasattr(self, 'ae_plugins_panel'):
            self.ae_plugins_panel.setVisible(is_ae)
        if hasattr(self, 'effects_controls'):
            self.effects_controls.setVisible(not is_lfx and not is_tr and not is_ae)
        if hasattr(self, 'effect_cta_bar'):
            self.effect_cta_bar.setVisible(not is_lfx and not is_tr and not is_ae)
        if is_lfx:
            self._populate_live_fx_gallery()
        elif is_tr:
            self._populate_inline_transition_gallery()
        elif is_ae:
            self._populate_ae_plugin_gallery()
        else:
            self._populate_effect_gallery()

    def _populate_live_fx_gallery(self, *_):
        if not hasattr(self, 'live_fx_gallery'):
            return
        from .live_fx_stack import LIVE_FX_KINDS
        from .ui_inline_live_fx import node_short_label
        icon_map = {
            'cst_transform': 'saturation_boost',
            'lens_undistort': 'fisheye_lens',
            'camera_shake': 'directional_blur',
            'retro_glitch': 'vhs_retro',
            'callout_loupe': 'sharpen',
            'bokeh_tilt_shift': 'dream_glow',
            'watermark': 'vignette',
            'portrait_makeup': 'portrait_glow',
            'pro_color_lab': 'saturation_boost',
            'brush_liquefy': 'fisheye_lens',
            'particle_fx': 'dream_glow',
            'occlusion_beauty_v4': 'portrait_soften',
            'camera_3d': 'mirror_split',
            'roto_brush': 'portrait_silhouette',
        }
        cur = ''
        cur_item = self.live_fx_gallery.currentItem()
        if cur_item is not None:
            cur = str(cur_item.data(Qt.ItemDataRole.UserRole) or '')
        query = (self.effect_search.text().strip().casefold() if hasattr(self, 'effect_search') else '')
        self.live_fx_gallery.blockSignals(True)
        self.live_fx_gallery.clear()
        from .asset_favorites import default_favorites_store
        fav_store = default_favorites_store()
        for idx, (kind, full_desc) in enumerate(LIVE_FX_KINDS):
            short = node_short_label(kind)
            if query and query not in short.casefold() and query not in full_desc.casefold() and query not in kind.casefold():
                continue
            label = f'★ {short}' if fav_store.is_favorite('live_fx', kind) else short
            item = QListWidgetItem(effect_card_icon(icon_map.get(kind, 'dream_glow')), label)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            item.setToolTip(f'{tr(full_desc)}\n{tr("Double-click or click + to mount non-destructive Live FX onto selected clip")}')
            self.live_fx_gallery.addItem(item)
            if kind == cur:
                self.live_fx_gallery.setCurrentRow(self.live_fx_gallery.count() - 1)
        if self.live_fx_gallery.currentRow() < 0 and self.live_fx_gallery.count():
            self.live_fx_gallery.setCurrentRow(0)
        self.live_fx_gallery.blockSignals(False)
        self.live_fx_gallery.reflow()

    def _open_fx_favorite_menu(self, gallery, bucket: str, pt):
        item = gallery.itemAt(pt)
        if item is None:
            return
        key = str(item.data(Qt.ItemDataRole.UserRole) or '')
        if not key:
            return
        from .asset_favorites import default_favorites_store
        store = default_favorites_store()
        starred = store.is_favorite(bucket, key)
        menu = QtWidgets.QMenu(gallery)
        act = menu.addAction(tr('Remove from ★ Favorites') if starred else tr('Add to ★ Favorites'))
        if menu.exec(gallery.viewport().mapToGlobal(pt)) is act:
            store.toggle_favorite(bucket, key)
            self._populate_effect_gallery()
            self._populate_live_fx_gallery()

    def _apply_selected_live_fx_node(self, *_):
        item = self.live_fx_gallery.currentItem() if hasattr(self, 'live_fx_gallery') else None
        if item is None:
            return
        kind = str(item.data(Qt.ItemDataRole.UserRole) or '')
        if not kind:
            return
        clip = self.selected_parameter_clip()
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)
        if clip is None or media is None or not media.has_video or not self.project.is_video_track(clip.track):
            self.statusBar().showMessage(tr('Select a picture clip on the timeline.'), 5000)
            return
        from .asset_favorites import default_favorites_store
        from .live_fx_stack import LiveFxNode, LiveFxStack
        from .ui_inline_live_fx import node_short_label
        default_favorites_store().record_recent('live_fx', kind)
        cur_stack = getattr(clip, 'live_fx_stack', None)
        base = cur_stack if isinstance(cur_stack, LiveFxStack) else LiveFxStack()
        new_stack = base.with_added(LiveFxNode(kind=kind))
        self.edit(lambda: self.editor.update_clip(clip.id, live_fx_stack=new_stack))
        if hasattr(self, '_refresh_canvas_fx_overlay'):
            self._refresh_canvas_fx_overlay()
        self.statusBar().showMessage(
            tr('Mounted Live FX "{name}" onto clip (1 Undo).', name=node_short_label(kind)),
            4500,
        )

    def _populate_inline_transition_gallery(self, *_):
        if not hasattr(self, 'effects_transition_gallery'):
            return
        from .video_transition import TRANSITION_KINDS
        from .ui_video_transition import _TRANSITION_SHORT_LABELS
        cur = ''
        cur_item = self.effects_transition_gallery.currentItem()
        if cur_item is not None:
            cur = str(cur_item.data(Qt.ItemDataRole.UserRole) or '')
        self.effects_transition_gallery.blockSignals(True)
        self.effects_transition_gallery.clear()
        for idx, kind in enumerate(TRANSITION_KINDS):
            short = tr(_TRANSITION_SHORT_LABELS.get(kind, kind))
            item = QListWidgetItem(transition_card_icon(kind), short)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            item.setToolTip(tr('{name}\nDouble-click or click + to apply between adjacent video clips.', name=short))
            self.effects_transition_gallery.addItem(item)
            if kind == cur:
                self.effects_transition_gallery.setCurrentRow(idx)
        if self.effects_transition_gallery.currentRow() < 0 and self.effects_transition_gallery.count():
            self.effects_transition_gallery.setCurrentRow(0)
        self.effects_transition_gallery.blockSignals(False)
        self.effects_transition_gallery.reflow()

    def _apply_selected_inline_transition(self, *_):
        item = self.effects_transition_gallery.currentItem() if hasattr(self, 'effects_transition_gallery') else None
        if item is None:
            return
        kind = str(item.data(Qt.ItemDataRole.UserRole) or 'cross_dissolve')
        # Resolve pair: either two selected adjacent video clips, or selected clip + touching right neighbor.
        left = right = None
        if self.active_selection_type == 'clip' and len(self.selected_clip_ids) == 2:
            clips = sorted((c for c in self.project.clips if c.id in self.selected_clip_ids), key=lambda c: c.start)
            if len(clips) == 2 and self.project.is_video_track(clips[0].track) and clips[0].track == clips[1].track and clips[0].end == clips[1].start:
                left, right = clips
        if left is None:
            cur = self.selected_parameter_clip()
            if cur is not None and self.project.is_video_track(cur.track):
                neighbor = next((c for c in self.project.clips if c.track == cur.track and c.start == cur.end), None)
                if neighbor is not None:
                    left, right = cur, neighbor
        if left is None or right is None:
            self.statusBar().showMessage(tr('Select two adjacent video clips on the same track to add or edit a transition.'), 6000)
            return
        duration = min(12, max(2, min(left.duration, right.duration)))
        existing = next(
            (t for t in self.project.video_transitions if t.left_clip_id == left.id and t.right_clip_id == right.id),
            None,
        )
        if existing is not None:
            self.edit(lambda: self.editor.update_video_transition(existing.id, existing.duration_frames, kind=kind))
        else:
            self.edit(lambda: self.editor.add_video_transition(left.id, right.id, duration, kind=kind))

    def _ae_plugin_settings(self) -> QSettings:
        return QSettings('Lumen Edit', 'AEPlugins')

    def _saved_ae_extra_dirs(self) -> tuple[str, ...]:
        raw = self._ae_plugin_settings().value('extra_dirs', [])
        if isinstance(raw, str):
            return (raw,) if raw else ()
        return tuple(str(p) for p in (raw or ()) if p)

    def _saved_aerender_path(self) -> str:
        return str(self._ae_plugin_settings().value('aerender_path', '') or '')

    def rescan_ae_plugins(self, *_args, notify: bool = True):
        self._ae_plugins = scan_ae_plugins(self._saved_ae_extra_dirs())
        self._populate_ae_plugin_gallery()
        if notify and hasattr(self, 'statusBar'):
            self.statusBar().showMessage(
                tr('Scanned {count} compatible FX plugins & presets.', count=len(self._ae_plugins)),
                5000,
            )

    def _populate_ae_plugin_gallery(self, *_):
        if not hasattr(self, 'ae_plugin_gallery'):
            return
        is_zh = get_locale() == 'zh-CN'
        cur_id = ''
        cur_item = self.ae_plugin_gallery.currentItem()
        if cur_item is not None:
            cur_id = str(cur_item.data(Qt.ItemDataRole.UserRole) or '')
        self.ae_plugin_gallery.blockSignals(True)
        self.ae_plugin_gallery.clear()
        for idx, entry in enumerate(getattr(self, '_ae_plugins', ())):
            title = entry.name_zh if is_zh else entry.name_en
            note = entry.note_zh if is_zh else entry.note_en
            mode_tag = (
                tr('Native real-time') if entry.mode == 'native'
                else (tr('Native FX equivalent') if entry.mode == 'native_equiv' else tr('Requires external bridge'))
            )
            icon_kind = entry.effects[0]['kind'] if entry.effects else 'ae_plugin'
            item = QListWidgetItem(effect_card_icon(icon_kind if entry.mode == 'native' and entry.kind == 'ccfx' else 'ae_plugin'), title)
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setToolTip(f'{title} · {entry.vendor}\n[{mode_tag}]\n{note}')
            self.ae_plugin_gallery.addItem(item)
            if entry.id == cur_id:
                self.ae_plugin_gallery.setCurrentRow(idx)
        if self.ae_plugin_gallery.currentRow() < 0 and self.ae_plugin_gallery.count():
            self.ae_plugin_gallery.setCurrentRow(0)
        self.ae_plugin_gallery.blockSignals(False)
        self.ae_plugin_gallery.reflow()

    def _selected_ae_plugin(self) -> AEPluginEntry | None:
        item = self.ae_plugin_gallery.currentItem() if hasattr(self, 'ae_plugin_gallery') else None
        if item is None:
            return None
        pid = str(item.data(Qt.ItemDataRole.UserRole) or '')
        return next((e for e in getattr(self, '_ae_plugins', ()) if e.id == pid), None)

    def _apply_selected_ae_plugin(self, *_):
        entry = self._selected_ae_plugin()
        if entry is None:
            return
        if entry.mode == 'aerender':
            self.open_ae_bridge_dialog(highlight_plugin=entry)
            return
        clip = self.selected_parameter_clip()
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)
        if clip is None or not media or not media.has_video or not self.project.is_video_track(clip.track):
            self.statusBar().showMessage(tr('Select a picture clip on the timeline.'), 5000)
            return
        new_effects = build_clip_effects_for_plugin(entry)
        updates = {}
        if new_effects:
            updates['effects'] = [*copy.deepcopy(clip.effects), *new_effects]
        if entry.lut_path:
            cube = self._check_look_lut(entry.lut_path)
            if cube is None:
                return
            grade = copy.deepcopy(clip.grade)
            grade.enabled = True
            grade.lut_path = entry.lut_path
            grade.lut_before_grade = False
            updates['grade'] = grade
        if not updates:
            return
        revision = self.editor.revision
        self.edit(lambda: self.editor.update_clip(clip.id, **updates))
        if self.editor.revision == revision:
            return
        if entry.lut_path and cube.look_domain == 'unknown':
            from .lut_contract import LOOK_NOTICE
            self.statusBar().showMessage(tr(LOOK_NOTICE), 15000)
            return
        name = entry.name_zh if get_locale() == 'zh-CN' else entry.name_en
        self.statusBar().showMessage(tr('Applied FX plugin "{name}" (single Undo).', name=name), 5000)

    def import_ae_plugin_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr('Import FX plugin preset or .cube LUT'),
            '',
            tr('FX Plugins & Presets (*.ccfx.json *.cube *.aex *.ffx)'),
        )
        if not path:
            return
        src = Path(path)
        DEFAULT_USER_PLUGIN_DIR.mkdir(parents=True, exist_ok=True)
        if src.name.lower().endswith(('.ccfx.json', '.cube')):
            dest = DEFAULT_USER_PLUGIN_DIR / src.name
            if src.resolve() != dest.resolve():
                dest.write_bytes(src.read_bytes())
        else:
            # Register parent folder of .aex/.ffx without duplicating binary DLLs.
            settings = self._ae_plugin_settings()
            dirs = list(self._saved_ae_extra_dirs())
            folder = str(src.parent)
            if folder not in dirs:
                dirs.append(folder)
                settings.setValue('extra_dirs', dirs)
        self.rescan_ae_plugins(notify=True)

    def open_ae_bridge_dialog(self, *_args, highlight_plugin: AEPluginEntry | None = None):
        dlg = QDialog(self)
        dlg.setWindowTitle(tr('External FX Plugin Compatibility & Bridge'))
        dlg.resize(540, 400)
        box = QVBoxLayout(dlg)
        info = QLabel(tr(
            'CutCat applies local equivalents of supported presets. Binary .aex plug-ins require a configured external bridge. '
            'Render a trusted .aep composition using a local external renderer with a MOV output module.'
        ))
        info.setWordWrap(True)
        box.addWidget(info)
        if highlight_plugin is not None:
            hl = QLabel(highlight_plugin.note_zh if get_locale() == 'zh-CN' else highlight_plugin.note_en)
            hl.setWordWrap(True)
            hl.setStyleSheet('color: #f0c97d;')
            box.addWidget(hl)
        form = QFormLayout()
        dirs_text = '\n'.join(str(p) for p in [*default_windows_ae_plugin_dirs(), *(Path(d) for d in self._saved_ae_extra_dirs())]) or str(DEFAULT_USER_PLUGIN_DIR)
        dirs_lbl = QLabel(dirs_text)
        dirs_lbl.setWordWrap(True)
        dirs_lbl.setStyleSheet('color: #9e9aba; font-size: 8.5pt;')
        form.addRow(tr('Scanned plugin folders'), dirs_lbl)
        add_dir_btn = self._button(tr('Add plugin folder…'), lambda: None)
        def _add_folder():
            folder = QFileDialog.getExistingDirectory(dlg, tr('Choose external FX plugin folder'))
            if not folder:
                return
            settings = self._ae_plugin_settings()
            dirs = list(self._saved_ae_extra_dirs())
            if folder not in dirs:
                dirs.append(folder)
                settings.setValue('extra_dirs', dirs)
            self.rescan_ae_plugins(notify=True)
            dirs_lbl.setText('\n'.join(str(p) for p in [*default_windows_ae_plugin_dirs(), *(Path(d) for d in self._saved_ae_extra_dirs())]))
        add_dir_btn.clicked.connect(_add_folder)
        form.addRow(add_dir_btn)
        detected = detect_aerender_executable((self._saved_aerender_path(),))
        aerender_edit = QLineEdit(str(detected) if detected else self._saved_aerender_path())
        aerender_edit.setPlaceholderText(tr('Optional path to external renderer (aerender.exe)'))
        def _pick_aerender():
            chosen, _ = QFileDialog.getOpenFileName(dlg, tr('Locate external renderer executable'), '', 'Renderer (*.exe)')
            if chosen:
                aerender_edit.setText(chosen)
                self._ae_plugin_settings().setValue('aerender_path', chosen)
        ae_row = QHBoxLayout()
        ae_row.addWidget(aerender_edit, 1)
        ae_row.addWidget(self._button(tr('Choose…'), _pick_aerender))
        form.addRow(tr('External Renderer Bridge'), ae_row)
        def render_external():
            from PySide6.QtWidgets import QInputDialog
            if self.jobs or self.closing:
                return
            exe = Path(aerender_edit.text())
            if not exe.is_file() or exe.name.lower() not in ('aerender.exe','aerender'):
                QMessageBox.warning(dlg, tr('External Renderer Bridge'), tr('Choose your local external renderer first.'))
                return
            aep,_ = QFileDialog.getOpenFileName(dlg, tr('Choose a trusted composition project'), '', 'Composition (*.aep)')
            if not aep:
                return
            comp,ok = QInputDialog.getText(dlg, tr('External Composition'), tr('Composition name'))
            if not ok or not comp.strip():
                return
            dest,_ = QFileDialog.getSaveFileName(dlg,tr('Render composition to a new MOV'),'composition.mov','MOV (*.mov)')
            if not dest:
                return
            if QMessageBox.question(dlg, tr('External Composition'),
                    tr('Run {program} on {project}? Only continue with a trusted application and project.',
                       program=str(exe),project=aep),
                    QMessageBox.Yes | QMessageBox.No,QMessageBox.No) != QMessageBox.Yes:
                return
            if self.jobs or self.closing:
                return
            editor,session = self.editor,self.editor.session_id
            def run(cancel,progress):
                return render_aep_via_aerender(exe, Path(aep), comp, Path(dest), cancel=cancel)
            def done(path):
                if self.editor is editor and editor.session_id==session:
                    from .media import probe
                    self.start_job(tr('Inspecting media…'),lambda stop, progress: probe(path),
                        lambda m: self.edit(lambda:self.editor.import_media_batch([m])),
                        'import', is_current=lambda: self.editor is editor and editor.session_id==session)
            dlg.accept()
            self.start_job(tr('Rendering external composition…'),run,done,'external_ae')
        form.addRow(self._button(tr('Render composition and add to media…'),render_external))
        box.addLayout(form)
        close_btn = self._button(tr('Close'), dlg.accept, True)
        box.addWidget(close_btn)
        dlg.exec()

    def _populate_effect_gallery(self, *_):
        if not hasattr(self, 'effect_gallery'):
            return
        for key, label, _kinds in getattr(self, '_effect_cat_specs', ()):
            pill = getattr(self, 'effect_cat_buttons', {}).get(key)
            if pill is not None:
                pill.setText(tr(label))
        allowed = None
        for key, _label, kinds in getattr(self, '_effect_cat_specs', ()):
            if key == getattr(self, '_effect_category', 'all'):
                allowed = kinds
                break
        cur_kind = self.effect_kind.currentData() or ''
        query = (self.effect_search.text().strip().casefold() if hasattr(self, 'effect_search') else '')
        from .asset_favorites import default_favorites_store
        fav_store = default_favorites_store()
        fav_only = getattr(self, '_effect_category', 'all') == 'favorites'
        fav_set = set(fav_store.list_favorites('effects'))
        rec_set = set(fav_store.list_recent('effects'))
        self.effect_gallery.blockSignals(True)
        self.effect_gallery.clear()
        matched_row = -1
        for i in range(self.effect_kind.count()):
            full = self.effect_kind.itemText(i)
            kind = self.effect_kind.itemData(i) or ''
            if fav_only:
                if fav_set:
                    if kind not in fav_set:
                        continue
                elif rec_set and kind not in rec_set:
                    continue
            elif allowed is not None and kind not in allowed:
                continue
            short = self._card_label(kind)
            if query and query not in str(short).casefold() and query not in str(full).casefold() and query not in kind.casefold():
                continue
            card_title = f'★ {short}' if kind in fav_set else short
            item = QListWidgetItem(effect_card_icon(kind), card_title)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            item.setToolTip(f'{full}\n{tr("Double-click to add to selected clip · Right-click to ★ Favorite")}')
            self.effect_gallery.addItem(item)
            if kind == cur_kind:
                matched_row = self.effect_gallery.count() - 1
        if matched_row >= 0:
            self.effect_gallery.setCurrentRow(matched_row)
        elif self.effect_gallery.count():
            self.effect_gallery.setCurrentRow(0)
            first_kind = self.effect_gallery.item(0).data(Qt.ItemDataRole.UserRole)
            idx = self.effect_kind.findData(first_kind)
            if idx >= 0 and self.effect_kind.currentIndex() != idx:
                self.effect_kind.blockSignals(True)
                self.effect_kind.setCurrentIndex(idx)
                self.effect_kind.blockSignals(False)
        self.effect_gallery.blockSignals(False)
        self.effect_gallery.reflow()

    def _on_effect_gallery_selected(self, row: int):
        item = self.effect_gallery.item(row) if 0 <= row < self.effect_gallery.count() else None
        if item is None:
            return
        kind = item.data(Qt.ItemDataRole.UserRole)
        idx = self.effect_kind.findData(kind)
        if idx >= 0 and self.effect_kind.currentIndex() != idx:
            self.effect_kind.setCurrentIndex(idx)

    def _on_effect_kind_synced(self, row: int):
        if not hasattr(self, 'effect_gallery') or not (0 <= row < self.effect_kind.count()):
            return
        kind = self.effect_kind.itemData(row)
        for i in range(self.effect_gallery.count()):
            if self.effect_gallery.item(i).data(Qt.ItemDataRole.UserRole) == kind:
                if self.effect_gallery.currentRow() != i:
                    self.effect_gallery.blockSignals(True)
                    self.effect_gallery.setCurrentRow(i)
                    self.effect_gallery.blockSignals(False)
                break

    def _picture_clip_selected(self):
        clip = self.effect_clip()
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)
        return bool(clip and self.project.is_video_track(clip.track) and media and media.has_video)

    def refresh_effects(self):
        """Reconcile IDs after undo, delete or project replacement without edits."""
        overlay = self.selected_overlay()
        if not overlay: self.overlay_selection = ''
        self.overlay_list.blockSignals(True); self.overlay_list.clear()
        for item in sorted(self.project.overlays, key=lambda o: (o.start, o.z_order, o.id)):
            text = tr('{name}{hidden}\nf{start}–{end} · layer {layer}', name=self.sticker_display_name(item.asset_path), hidden=tr(' · hidden') if not item.enabled else '', start=item.start, end=item.start + item.duration, layer=item.z_order)
            row = QListWidgetItem(text); row.setData(Qt.ItemDataRole.UserRole, item.id)
            source = self.sticker_choice.findData(item.asset_path)
            row.setIcon(self.sticker_choice.itemIcon(source) if source >= 0 else QIcon(str(Path(__file__).parent / 'assets/ui/icon-tab-sticker.svg')))
            self.overlay_list.addItem(row)
            if item.id == self.overlay_selection: self.overlay_list.setCurrentItem(row)
        self.overlay_list.blockSignals(False)
        self.overlay_list.setVisible(bool(self.overlay_list.count()))
        self.overlay_list.reflow()
        self._update_overlay_cards()
        self.load_overlay(activate=False)
        self.refresh_clip_effects()
        busy = self.sticker_job is not None
        self.add_original_sticker_button.setEnabled(not busy and self.sticker_choice.currentData() is not None)
        self.import_sticker_button.setEnabled(not busy)

    @staticmethod
    def _effect_kind_label(kind):
        fixed = {
            'blur': tr('Gaussian blur'),
            'vignette': tr('Vignette'),
            'chroma_key_green': tr('Chroma key · Green screen'),
            'chroma_key_blue': tr('Chroma key · Blue screen'),
            'portrait_soften': tr('Portrait beauty · Soften'),
            'rgb_split': tr('RGB Split · Chromatic glitch'),
            'film_grain': tr('Film grain · 35mm cinema'),
            'directional_blur': tr('Directional blur · Speed pan'),
            'dream_glow': tr('Dream glow · Optical bloom'),
            'vhs_retro': tr('VHS retro · CRT scanlines'),
            'neon_edge': tr('Neon edge · Anime sketch'),
            'pixel_mosaic': tr('Pixel mosaic · Retro block'),
            'fisheye_lens': tr('Fisheye lens · Wide warp'),
            'ghost_trail': tr('Ghost trail · Motion echo'),
            'mirror_split': tr('Mirror split · Symmetry'),
            'portrait_glow': tr('Portrait halo · Warm glow'),
            'portrait_silhouette': tr('Portrait silhouette · Rim contrast'),
            'portrait_cutout': tr('AI portrait cutout · no green screen'),
            'sepia_tone': tr('Sepia tone · Warm film'),
            'monochrome': tr('Monochrome · Black and white'),
            'sharpen': tr('Sharpen · Crisp detail'),
            'saturation_boost': tr('Saturation boost · Vivid color'),
            'negative': tr('Negative · Invert color'),
            'face_brighten': tr('Face brighten · Rosy skin'),
            'face_clarity': tr('Face clarity · Eye sharpen'),
        }
        if kind in fixed:
            return fixed[kind]
        custom = parse_chroma_key_color(kind)
        if custom is not None:
            return tr('Chroma key · {color}', color=custom.upper())
        return kind

    def refresh_clip_effects(self):
        session = (id(self.editor), self.editor.session_id)
        if self._effect_panel_session != session:
            self._effect_panel_clip_id = ''; self.effect_selection = ''
            self._effect_panel_session = session
        selected = self.selected_parameter_clip()
        if selected is not None:
            self._effect_panel_clip_id = selected.id
        clip = self._effect_panel_clip()
        if clip is None:
            self._effect_panel_clip_id = ''; self.effect_selection = ''
        self._refresh_effect_enabled()
        if clip:
            media = next((m for m in self.project.media if m.id == clip.media_id), None)
            picture = self.project.is_video_track(clip.track) and media and media.has_video
            self.effects_clip_label.setText(tr('Clip: {name}\n{description}', name=media.name if media else clip.id, description=tr('Ordered picture effects') if picture else tr('Choose a picture clip; audio clips have no image effects.')))
        else:
            self.effects_clip_label.setText(tr('Select a picture clip on the timeline.'))
        snapshot = (session, clip.id if clip else '', clip.effects if clip else [])
        if snapshot == self._effect_panel_snapshot:
            return  # Navigation never discards an unchanged panel's draft.
        self._effect_panel_snapshot = copy.deepcopy(snapshot)
        if not clip or not any(e.id == self.effect_selection for e in clip.effects):
            self.effect_selection = ''
        self.effect_list.blockSignals(True); self.effect_list.clear()
        for index, effect in enumerate(clip.effects if clip else []):
            label = self._effect_kind_label(effect.kind)
            amount = f'{effect.amount:g} px' if effect.kind == 'blur' else f'{effect.amount:g}'
            item = QListWidgetItem(tr('{index}. {label} · {amount}{bypassed}', index=index + 1, label=label, amount=amount, bypassed=tr(' · bypassed') if not effect.enabled else ''))
            item.setIcon(effect_card_icon(effect.kind))
            item.setData(Qt.ItemDataRole.UserRole, effect.id); self.effect_list.addItem(item)
            if effect.id == self.effect_selection: self.effect_list.setCurrentItem(item)
        self.effect_list.blockSignals(False)
        self.effect_list.reflow()
        self._update_effect_cards()
        self.load_clip_effect(activate=False)
        self.refresh_fx_track_clip_editor()

    def _update_overlay_cards(self, *_):
        overlays = {o.id: o for o in self.project.overlays}
        for i in range(self.overlay_list.count()):
            card = self.overlay_list.item(i)
            overlay = overlays.get(card.data(Qt.ItemDataRole.UserRole))
            if overlay:
                name = self.sticker_display_name(overlay.asset_path)
                card.setData(TITLE, name + ('' if overlay.enabled else tr(' · hidden')))
                card.setData(DETAIL, tr('Layer {layer} · f{start}–{end}', layer=overlay.z_order,
                                        start=overlay.start, end=overlay.start + overlay.duration))
                card.setToolTip(f'{card.data(TITLE)}\n{card.data(DETAIL)}\n{overlay.asset_path}')

    def _update_effect_cards(self, *_):
        clip = self._effect_panel_clip()
        if clip:
            for i, effect in enumerate(clip.effects):
                card = self.effect_list.item(i)
                if card is None or card.data(Qt.ItemDataRole.UserRole) != effect.id:
                    continue
                card.setData(TITLE, f'{i+1}. {self._card_label(effect.kind)}')
                amount = f'{effect.amount:g} px' if effect.kind == 'blur' else f'{effect.amount:g}'
                card.setData(DETAIL, amount + ('' if effect.enabled else tr(' · bypassed')))
                card.setToolTip(f'{self._effect_kind_label(effect.kind)}\n{card.data(DETAIL)}')

    def _clear_caption_selection(self):
        self.caption_list.blockSignals(True); self.caption_list.setCurrentRow(-1); self.caption_list.blockSignals(False)
        self.timeline.caption_selection = ''

    def load_overlay(self, *_args, activate=True):
        if activate:
            item = self.overlay_list.currentItem()
            self.overlay_selection = item.data(Qt.ItemDataRole.UserRole) if item else ''
        overlay = self.selected_overlay(); self.overlay_controls.setEnabled(overlay is not None)
        self.overlay_controls.setVisible(overlay is not None)
        if overlay:
            if activate:
                self.active_selection_type = 'overlay'; self._clear_caption_selection()
                self.clear_clip_selection()
                self.refresh_inspector(); self.refresh_clip_effects()
                self.timeline.selection = ''; self.timeline.overlay_selection = overlay.id
                self.update_playback_controls()
            self.overlay_start.setValue(overlay.start); self.overlay_duration.setValue(overlay.duration)
            self.overlay_z.setValue(overlay.z_order); self.overlay_enabled.setChecked(overlay.enabled)
            self.overlay_asset_label.setText(f'{self.sticker_display_name(overlay.asset_path)} · {Path(overlay.asset_path).name}')
            self.overlay_asset_label.setToolTip(overlay.asset_path)
            first = overlay.keyframes[0]
            for key, spin in self.overlay_transform.items(): spin.setValue(getattr(first, key))
            self.overlay_keyframe_frame.setMaximum(overlay.duration - 1)
            previous = self.overlay_keyframe_frame.value()
            self.overlay_keyframes.blockSignals(True); self.overlay_keyframes.setRowCount(len(overlay.keyframes))
            selected_row = 0
            for row, keyframe in enumerate(overlay.keyframes):
                for col, key in enumerate(('frame', 'x', 'y', 'scale', 'opacity')):
                    cell = QTableWidgetItem(f'{getattr(keyframe, key):g}')
                    cell.setData(Qt.ItemDataRole.UserRole, keyframe.frame)
                    self.overlay_keyframes.setItem(row, col, cell)
                if keyframe.frame == previous: selected_row = row
            self.overlay_keyframes.selectRow(selected_row); self.overlay_keyframes.blockSignals(False)
            self.load_overlay_keyframe()
        else:
            self.overlay_keyframes.setRowCount(0)
            self.overlay_asset_label.setText(tr('Choose a sticker or import a local asset.'))
            self.overlay_asset_label.setToolTip('')
        self.timeline.overlay_selection = self.overlay_selection if self.active_selection_type == 'overlay' else ''
        self.timeline.update()
        if hasattr(self, 'video'):
            self.video.update()

    def select_overlay(self, overlay_id):
        self.overlay_selection = overlay_id
        self.open_asset_panel(self.stickers_panel)
        for index in range(self.overlay_list.count()):
            item = self.overlay_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == overlay_id:
                self.overlay_list.setCurrentItem(item); self.load_overlay(); return
        self.load_overlay(activate=False)

    def load_caption(self, *_args):
        super().load_caption(*_args)
        if self.selected_caption():
            self.timeline.overlay_selection = ''; self.timeline.update()

    def add_original_sticker(self):
        path = self.sticker_choice.currentData()
        if path: self.import_sticker_path(path)

    def import_sticker_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose a local sticker'), '', tr('Stickers (*.png *.json)'))
        if path: self.import_sticker_path(path)

    def import_sticker_path(self, path):
        if self.sticker_job: return
        from .sticker_assets import load_sticker
        revision = self.revision; start = self.timeline.playhead
        duration = max(1, round(float(self.project.fps) * 2))
        width, height = self.project.width, self.project.height
        path = str(Path(path).expanduser().absolute())
        def operation(cancel, progress):
            asset = load_sticker(path, cancel=cancel); progress(1); return asset
        def success(asset):
            if self.revision != revision:
                QMessageBox.warning(self, tr('Sticker import is stale'), tr('The project changed while the sticker was loading. No sticker was added. Import it again into the current edit.')); return
            scale = max(.01, min(1., width * .28 / asset.width, height * .28 / asset.height))
            key = OverlayKeyframe(frame=0, x=round(width * .06), y=round(height * .08), scale=scale, opacity=1.)
            overlay = Overlay(id=uuid4().hex, asset_path=path, asset_sha256=asset.digest,
                              start=start, duration=duration,
                              z_order=max((o.z_order for o in self.project.overlays), default=-1) + 1,
                              enabled=True, keyframes=[key])
            before = self.revision
            self.edit(lambda: self.editor.add_overlay(overlay))
            if self.revision != before: self.select_overlay(overlay.id)
        self.start_job(tr('Loading local sticker…'), operation, success, 'sticker')

    def apply_overlay_timing(self):
        overlay = self.selected_overlay()
        if not overlay: return
        values = dict(start=self.overlay_start.value(), duration=self.overlay_duration.value(),
                      z_order=self.overlay_z.value(), enabled=self.overlay_enabled.isChecked())
        if max(k.frame for k in overlay.keyframes) >= values['duration']:
            QMessageBox.warning(self, tr('Keep animation keys inside the sticker'), tr('The new duration would leave animation keys outside the sticker. Move or delete those keys first; your animation has been preserved.'))
            self.load_overlay(activate=False); return
        if all(getattr(overlay, key) == value for key, value in values.items()): return
        self.edit(lambda: self.editor.update_overlay(overlay.id, **values)); self.load_overlay(activate=False)

    def apply_overlay_transform(self):
        overlay = self.selected_overlay()
        if not overlay: return
        keys = copy.deepcopy(overlay.keyframes)
        if keys[0].frame != 0:
            keys.insert(0, copy.deepcopy(keys[0])); keys[0].frame = 0
        for key, spin in self.overlay_transform.items(): setattr(keys[0], key, spin.value())
        if keys == overlay.keyframes: return
        self.edit(lambda: self.editor.update_overlay(overlay.id, keyframes=keys)); self.load_overlay(activate=False)

    def delete_overlay(self):
        overlay = self.selected_overlay()
        if overlay: self.edit(lambda: self.editor.delete_overlay(overlay.id))

    def load_overlay_keyframe(self):
        overlay = self.selected_overlay(); row = self.overlay_keyframes.currentRow()
        if not overlay or not 0 <= row < len(overlay.keyframes):
            self.delete_keyframe_button.setEnabled(False); return
        keyframe = overlay.keyframes[row]
        self.overlay_keyframe_frame.setValue(keyframe.frame)
        for key, spin in self.overlay_keyframe_values.items(): spin.setValue(getattr(keyframe, key))
        self.delete_keyframe_button.setEnabled(keyframe.frame != 0 and len(overlay.keyframes) > 1)

    def apply_overlay_keyframe(self):
        overlay = self.selected_overlay()
        if not overlay: return
        keyframe = OverlayKeyframe(frame=self.overlay_keyframe_frame.value(),
                                  **{key: spin.value() for key, spin in self.overlay_keyframe_values.items()})
        keys = [copy.deepcopy(key) for key in overlay.keyframes if key.frame != keyframe.frame] + [keyframe]
        keys.sort(key=lambda key: key.frame)
        if keys == overlay.keyframes: return
        self.edit(lambda: self.editor.update_overlay(overlay.id, keyframes=keys))

    def delete_overlay_keyframe(self):
        overlay = self.selected_overlay(); row = self.overlay_keyframes.currentRow()
        if not overlay or not 0 <= row < len(overlay.keyframes): return
        frame = overlay.keyframes[row].frame
        if frame == 0 or len(overlay.keyframes) <= 1: return
        keys = [copy.deepcopy(key) for key in overlay.keyframes if key.frame != frame]
        self.edit(lambda: self.editor.update_overlay(overlay.id, keyframes=keys))

    def load_clip_effect(self, *_args, activate=True):
        if activate:
            if (len(self.selected_clip_ids) > 1 and self.selected_parameter_clip() is None) or self._effect_panel_clip() is None:
                return
            item = self.effect_list.currentItem()
            self.effect_selection = item.data(Qt.ItemDataRole.UserRole) if item else ''
        clip = self._effect_panel_clip()
        # Loading disabled controls is read-only even during multi-selection.
        # If undo changes the model then, never revive the preceding draft.
        effect = next((e for e in clip.effects if e.id == self.effect_selection), None) if clip else None
        if activate and effect:
            self.active_selection_type = 'effect'; self._clear_caption_selection()
            self.set_selected_clip_ids((), anchor=clip.id)
            self.refresh_inspector()
            self.timeline.overlay_selection = ''; self.timeline.update()
            self.update_playback_controls()
        self._refresh_effect_enabled()
        chroma_hex = parse_chroma_key_color(effect.kind) if effect is not None else None
        has_shape_controls = effect is not None and effect.kind not in (
            'blur', 'negative', 'sepia_tone', 'monochrome', 'saturation_boost',
            'sharpen', 'portrait_cutout')
        for widget in (self.effect_radius_label, self.effect_radius):
            widget.setVisible(has_shape_controls)
        for widget in (self.effect_feather_label, self.effect_feather):
            widget.setVisible(has_shape_controls and effect.kind != 'mirror_split')
        for widget in (self.effect_color_label, self.effect_color_row, self.effect_matte_button):
            widget.setVisible(chroma_hex is not None)
        self.cutout_refine_button.setVisible(effect is not None and effect.kind == 'portrait_cutout')
        self.effect_vignette_note.hide()
        self.effect_studio_note.hide()
        if effect:
            index = next(i for i, entry in enumerate(clip.effects) if entry.id == effect.id)
            self.effect_up_button.setEnabled(index > 0)
            self.effect_down_button.setEnabled(index < len(clip.effects) - 1)
        context = (self._effect_panel_session, clip.id, effect) if effect else None
        if effect and context == self._loaded_effect_context:
            return  # Explicitly returning to this effect preserves staged values.
        self._loaded_effect_context = copy.deepcopy(context)
        self._loaded_effect_values = {}
        self._staged_effect_fields = set()
        self._staged_effect_kind = None
        if hasattr(self, 'video') and hasattr(self.video, 'cancel_color_pick'):
            self.video.cancel_color_pick()
        if effect:
            blur = effect.kind == 'blur'
            self.effect_amount_label.setText(tr('Intensity'))
            self.effect_studio_note.clear()
            if blur:
                self.effect_amount_label.setText(tr('Blur radius · sigma'))
            elif effect.kind == 'vignette':
                self.effect_amount_label.setText(tr('Edge darkening'))
                self.effect_radius_label.setText(tr('Vignette radius'))
                self.effect_feather_label.setText(tr('Vignette feather'))
                radius_tip = tr('Larger radius protects a wider center; smaller radius darkens more of the image. 1.000 preserves the original radius.')
                feather_tip = tr('Higher feather spreads darkening inward; lower feather keeps more of the center clear. 1.000 preserves the original falloff.')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
            elif chroma_hex is not None:
                self._update_chroma_color_swatch(chroma_hex)
                self.effect_amount_label.setText(tr('Key similarity'))
                self.effect_radius_label.setText(tr('Edge blend'))
                self.effect_feather_label.setText(tr('Spill suppression'))
                radius_tip = tr('Controls alpha edge smoothness around the keyed subject (0.25 crisp – 2.00 soft).')
                feather_tip = tr('Removes green or blue color spill from hair and clothing edges (0.25 off – 2.00 strong).')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
                self.effect_studio_note.setText(tr('Keys out the screen color into transparent alpha so lower tracks (V1) show through. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'portrait_soften':
                self.effect_amount_label.setText(tr('Skin soften'))
                self.effect_radius_label.setText(tr('Soften range'))
                self.effect_feather_label.setText(tr('Detail clarity'))
                radius_tip = tr('Controls texture smoothing tolerance while preserving sharp contours (0.25 tight – 2.00 broad).')
                feather_tip = tr('Contrast-adaptive sharpening to keep eyes, hair, and lineart crisp (0.25 off – 2.00 sharp).')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
                self.effect_studio_note.setText(tr('Edge-preserving skin smoothing with adaptive detail clarity. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'rgb_split':
                self.effect_amount_label.setText(tr('Split distance'))
                self.effect_radius_label.setText(tr('Vertical tilt'))
                self.effect_feather_label.setText(tr('Green dispersion'))
                radius_tip = tr('Tilts red/blue chromatic shift vertically (1.00 = pure horizontal split).')
                feather_tip = tr('Adds subtle green-channel prism dispersion (1.00 = anchored green).')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
                self.effect_studio_note.setText(tr('Splits RGB color channels for AMV beat-hit and chromatic glitch impact. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'film_grain':
                self.effect_amount_label.setText(tr('Grain intensity'))
                self.effect_radius_label.setText(tr('Color grain'))
                self.effect_feather_label.setText(tr('Grain softness'))
                radius_tip = tr('Controls monochrome vs. color film speckle (0.25 monochrome silver – 2.00 rich vintage color).')
                feather_tip = tr('Switches between fine crisp grain (< 1.00) and soft organic 35mm cinema grain (>= 1.00).')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
                self.effect_studio_note.setText(tr('Deterministic 35mm organic film grain that adds cinema texture and reduces sky banding. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'directional_blur':
                self.effect_amount_label.setText(tr('Blur strength'))
                self.effect_radius_label.setText(tr('Direction angle'))
                self.effect_feather_label.setText(tr('Streak spread'))
                radius_tip = tr('Sweeps motion streak direction (1.00 = horizontal pan, 1.25 = 45° slash, 1.50 = vertical drop).')
                feather_tip = tr('Scales directional streak length (0.25 tight – 2.00 extreme speed lines).')
                for widget in (self.effect_radius_label, self.effect_radius): widget.setToolTip(radius_tip)
                for widget in (self.effect_feather_label, self.effect_feather): widget.setToolTip(feather_tip)
                self.effect_studio_note.setText(tr('Directional speed-pan motion blur for AMV transitions and action impacts. Supported in Preview & H.264/HEVC.'))
            elif effect.kind in ('dream_glow', 'portrait_glow'):
                self.effect_amount_label.setText(tr('Glow strength'))
                self.effect_radius_label.setText(tr('Glow radius'))
                self.effect_feather_label.setText(tr('Warmth / boost'))
                self.effect_studio_note.setText(tr('Optical highlight bloom glow. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'vhs_retro':
                self.effect_amount_label.setText(tr('Tape intensity'))
                self.effect_radius_label.setText(tr('Color bleed'))
                self.effect_feather_label.setText(tr('Scanlines'))
                self.effect_studio_note.setText(tr('Retro VHS chroma bleed, analog noise and CRT scanlines. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'neon_edge':
                self.effect_amount_label.setText(tr('Neon blend'))
                self.effect_radius_label.setText(tr('Edge detail'))
                self.effect_feather_label.setText(tr('Line intensity'))
                self.effect_studio_note.setText(tr('Glowing neon edge contours blended onto the image. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'pixel_mosaic':
                self.effect_amount_label.setText(tr('Block size'))
                self.effect_radius_label.setText(tr('Width scale'))
                self.effect_feather_label.setText(tr('Height scale'))
                self.effect_studio_note.setText(tr('Retro pixel mosaic quantization. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'fisheye_lens':
                self.effect_amount_label.setText(tr('Warp strength'))
                self.effect_radius_label.setText(tr('Barrel / pincushion'))
                self.effect_feather_label.setText(tr('Edge curvature'))
                self.effect_studio_note.setText(tr('Wide-angle fisheye / pincushion lens distortion. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'ghost_trail':
                self.effect_amount_label.setText(tr('Trail persistence'))
                self.effect_radius_label.setText(tr('Echo spread'))
                self.effect_feather_label.setText(tr('Decay mode'))
                self.effect_studio_note.setText(tr('Temporal motion trail persistence. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'mirror_split':
                self.effect_amount_label.setText(tr('Mirror blend'))
                self.effect_radius_label.setText(tr('Horizontal / vertical'))
                self.effect_feather_label.setText(tr('Symmetry balance'))
                self.effect_studio_note.setText(tr('Symmetrical split-screen mirror reflection (>= 1.00 horizontal, < 1.00 vertical). Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'portrait_silhouette':
                self.effect_amount_label.setText(tr('Silhouette contrast'))
                self.effect_radius_label.setText(tr('Rim punch'))
                self.effect_feather_label.setText(tr('Shadow depth'))
                self.effect_studio_note.setText(tr('High-contrast backlit silhouette portrait look. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'face_brighten':
                self.effect_amount_label.setText(tr('Brighten level'))
                self.effect_radius_label.setText(tr('Luminance lift'))
                self.effect_feather_label.setText(tr('Rosy warmth'))
                self.effect_studio_note.setText(tr('Natural facial skin brightening with subtle rosy warmth and smoothing. Supported in Preview & H.264/HEVC.'))
            elif effect.kind == 'face_clarity':
                self.effect_amount_label.setText(tr('Clarity strength'))
                self.effect_radius_label.setText(tr('Local contrast'))
                self.effect_feather_label.setText(tr('Micro-sharpen'))
                self.effect_studio_note.setText(tr('Adaptive eye and facial feature clarity enhancement. Supported in Preview & H.264/HEVC.'))
            self.effect_editor.setToolTip(self.effect_studio_note.text() or self.effect_vignette_note.toolTip())
            self.effect_amount.setRange(0, 30 if blur else 1)
            self.effect_amount.setSingleStep(.5 if blur else .05)
            self.effect_amount.setSuffix(' px' if blur else '')
            if hasattr(self, 'effect_amount_slider'):
                self.effect_amount_slider.low = 0.0
                self.effect_amount_slider.high = 30.0 if blur else 1.0
                self.effect_amount_slider.step = 0.5 if blur else 0.05
                self.effect_amount_slider.set_value(effect.amount)
            self.effect_amount.setValue(effect.amount); self.effect_enabled.setChecked(effect.enabled)
            self.effect_radius.setValue(effect.radius); self.effect_feather.setValue(effect.feather)
            # Imported values retain their full precision unless that control
            # actually changes. Applying another field must not round them.
            self._loaded_effect_values = {
                'amount': self.effect_amount.value(), 'radius': self.effect_radius.value(),
                'feather': self.effect_feather.value(),
            }
            self._staged_effect_fields.clear()

    def select_clip_effect(self, effect_id):
        clip = self._effect_panel_clip()
        if (len(self.selected_clip_ids) > 1 and self.selected_parameter_clip() is None) or clip is None or not any(e.id == effect_id for e in clip.effects):
            return
        self.effect_selection = effect_id
        self.open_asset_panel(self.clip_effects_panel)
        for index in range(self.effect_list.count()):
            item = self.effect_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == effect_id:
                self.effect_list.setCurrentItem(item); self.load_clip_effect(); return

    def _update_chroma_color_swatch(self, hex_color: str):
        color = QColor(hex_color)
        luminance = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
        text_color = '#0f0e17' if luminance > 140 else '#f5f4fb'
        self.effect_color_button.setText(hex_color.upper())
        self.effect_color_button.setStyleSheet(
            f'QPushButton {{ background: {hex_color}; color: {text_color}; '
            'font-family: Consolas, monospace; font-weight: 600; border: 1px solid #3c3857; '
            'border-radius: 6px; padding: 4px 8px; min-height: 22px; }'
        )

    def _stage_chroma_key_color(self, hex_color: str):
        kind = format_custom_chroma_kind(hex_color)
        self._staged_effect_kind = kind
        self._update_chroma_color_swatch(parse_chroma_key_color(kind))

    def choose_chroma_key_color(self):
        effect = self.selected_effect()
        if effect is None:
            return
        current_kind = self._staged_effect_kind or effect.kind
        current_hex = parse_chroma_key_color(current_kind) or '#00b140'
        picked = QColorDialog.getColor(QColor(current_hex), self, tr('Choose chroma key color'))
        if picked.isValid():
            self._stage_chroma_key_color(picked.name().lower())

    def toggle_chroma_eyedropper(self):
        if not hasattr(self, 'video') or not hasattr(self.video, 'start_color_pick'):
            return
        if self.video.is_color_picking():
            self.video.cancel_color_pick()
            return
        self.video.start_color_pick(self._stage_chroma_key_color)

    def _refine_cutout(self):
        from .ui_matte_refine import open_cutout_editor
        return open_cutout_editor(self)

    def inspect_chroma_matte(self):
        clip = self.effect_clip()
        effect = self.selected_effect()
        if not clip or not effect:
            return
        staged_kind = self._staged_effect_kind or effect.kind
        if parse_chroma_key_color(staged_kind) is None:
            return
        staged = ClipEffect(
            id=effect.id,
            kind=staged_kind,
            amount=self.effect_amount.value(),
            enabled=self.effect_enabled.isChecked(),
            radius=self.effect_radius.value(),
            feather=self.effect_feather.value(),
        )
        frame = getattr(self.timeline, 'playhead', clip.start)
        try:
            qimg, stats = render_chroma_matte_frame(self.project, clip.id, frame, override_effect=staged)
        except (OverlayRenderError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, tr('Alpha matte unavailable'), str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(tr('Alpha matte preview · f{frame}', frame=stats['frame']))
        dialog.resize(680, 470)
        box = QVBoxLayout(dialog)
        info = QLabel(tr(
            'White = opaque subject ({fg:.1f}%) · Black = transparent key ({bg:.1f}%) · Gray = soft edge ({edge:.1f}%)',
            fg=stats['foreground_pct'], bg=stats['background_pct'], edge=stats['feather_pct'],
        ))
        info.setWordWrap(True)
        box.addWidget(info)
        preview = QLabel()
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setStyleSheet('background: #0d1117; border: 1px solid #2b2940; border-radius: 8px;')
        pix = QPixmap.fromImage(qimg).scaled(640, 360, Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
        preview.setPixmap(pix)
        box.addWidget(preview, 1)
        close_btn = self._button(tr('Close'), dialog.accept, True)
        box.addWidget(close_btn)
        dialog.exec()

    def add_clip_effect(self):
        if not self._picture_clip_selected(): return
        clip = self.effect_clip(); kind = self.effect_kind.currentData()
        defaults = {
            'blur': 3.0, 'vignette': 0.4, 'chroma_key_green': 0.35, 'chroma_key_blue': 0.35,
            'portrait_soften': 0.45, 'rgb_split': 0.35, 'film_grain': 0.30, 'directional_blur': 0.35,
            'dream_glow': 0.48, 'vhs_retro': 0.45, 'neon_edge': 0.55, 'pixel_mosaic': 0.35,
            'fisheye_lens': 0.42, 'ghost_trail': 0.50, 'mirror_split': 1.0,
            'portrait_glow': 0.45, 'portrait_silhouette': 0.55,
            'portrait_cutout': 1.0,
            'face_brighten': 0.40, 'face_clarity': 0.45,
            'sepia_tone': 0.65, 'monochrome': 1.0, 'sharpen': 0.45,
            'saturation_boost': 0.45, 'negative': 1.0,
        }
        amount = 0.35 if parse_chroma_key_color(kind) is not None else defaults.get(kind, 0.4)
        from .asset_favorites import default_favorites_store
        if kind:
            default_favorites_store().record_recent('effects', str(kind))
        effect = ClipEffect(id=uuid4().hex, kind=kind, amount=amount, enabled=True)
        revision = self.revision
        self.edit(lambda: self.editor.add_effect(clip.id, effect))
        if self.revision != revision: self.select_clip_effect(effect.id)

    def apply_clip_effect(self):
        clip = self.effect_clip(); effect = self.selected_effect()
        if not clip or not effect: return
        changes = {'enabled': self.effect_enabled.isChecked()}
        if self._staged_effect_kind is not None and self._staged_effect_kind != effect.kind:
            changes['kind'] = self._staged_effect_kind
        for name, spin in (('amount', self.effect_amount), ('radius', self.effect_radius),
                           ('feather', self.effect_feather)):
            if effect.kind == 'blur' and name != 'amount': continue
            if name in self._staged_effect_fields or spin.value() != self._loaded_effect_values.get(name):
                changes[name] = spin.value()
        if all(getattr(effect, name) == value for name, value in changes.items()): return
        self.edit(lambda: self.editor.update_effect(clip.id, effect.id, **changes))

    def move_clip_effect(self, delta):
        clip = self.effect_clip(); effect = self.selected_effect()
        if not clip or not effect: return
        index = next(i for i, entry in enumerate(clip.effects) if entry.id == effect.id) + delta
        if 0 <= index < len(clip.effects):
            self.edit(lambda: self.editor.move_effect(clip.id, effect.id, index))

    def delete_clip_effect(self):
        clip = self.effect_clip(); effect = self.selected_effect()
        if clip and effect: self.edit(lambda: self.editor.delete_effect(clip.id, effect.id))

    def _default_effect_for_kind(self, kind: str) -> ClipEffect:
        defaults = {
            'blur': 3.0, 'vignette': 0.4, 'chroma_key_green': 0.35, 'chroma_key_blue': 0.35,
            'portrait_soften': 0.45, 'rgb_split': 0.35, 'film_grain': 0.30, 'directional_blur': 0.35,
            'dream_glow': 0.48, 'vhs_retro': 0.45, 'neon_edge': 0.55, 'pixel_mosaic': 0.35,
            'fisheye_lens': 0.42, 'ghost_trail': 0.50, 'mirror_split': 1.0,
            'portrait_glow': 0.45, 'portrait_silhouette': 0.55,
            'portrait_cutout': 1.0,
            'face_brighten': 0.40, 'face_clarity': 0.45,
            'sepia_tone': 0.65, 'monochrome': 1.0, 'sharpen': 0.45,
            'saturation_boost': 0.45, 'negative': 1.0,
        }
        amount = 0.35 if parse_chroma_key_color(kind) is not None else defaults.get(kind, 0.4)
        return ClipEffect(id=uuid4().hex, kind=kind, amount=amount, enabled=True)

    def _new_fx_span(self):
        """Preserve the existing duration even within the last few frames."""
        start = max(0, int(self.timeline.playhead))
        duration = max(1, round(float(self.project.fps) * 3))
        end = self.project.duration_frames
        if end:
            start = min(start, end - 1)
            duration = min(duration, end - start)
        return start, duration

    def add_effect_to_fx_track(self):
        kind = self.effect_kind.currentData() or 'dream_glow'
        effect = self._default_effect_for_kind(kind)
        label = tr(self._card_label(kind))
        start, duration = self._new_fx_span()
        ec = self.edit(lambda: self.editor.add_effect_clip([effect], start=start, duration=duration, name=label))
        if ec is not None:
            self.select_effect_track_clip(ec.id)
            self.statusBar().showMessage(tr('Added "{name}" to FX track — drag edges freely to adjust duration.', name=label), 5000)

    def _apply_selected_ae_plugin_to_fx_track(self):
        row = self.ae_plugin_gallery.currentRow()
        if not 0 <= row < len(self._ae_plugins):
            return
        entry = self._ae_plugins[row]
        fx_list = build_clip_effects_for_plugin(entry)
        if not fx_list:
            self.open_ae_bridge_dialog(highlight_plugin=entry)
            return
        label = entry.name_zh if get_locale() == 'zh-CN' else entry.name
        start, duration = self._new_fx_span()
        ec = self.edit(lambda: self.editor.add_effect_clip(fx_list, start=start, duration=duration, name=label, color='#7c6bff'))
        if ec is not None:
            self.select_effect_track_clip(ec.id)
            self.statusBar().showMessage(tr('Added FX plugin "{name}" to FX track.', name=label), 5000)

    def selected_effect_track_clip(self):
        ec_id = getattr(self, 'effect_clip_selection', '')
        return next((ec for ec in getattr(self.project, 'effect_clips', ()) if ec.id == ec_id), None)

    def select_effect_track_clip(self, ec_id: str):
        self.effect_clip_selection = ec_id
        self.active_selection_type = 'effect_clip'
        self.timeline.effect_clip_selection = ec_id
        self.timeline.selection = ''
        self.timeline.caption_selection = ''
        self.timeline.overlay_selection = ''
        self.open_asset_panel(self.clip_effects_panel)
        self.refresh_fx_track_clip_editor()
        self.refresh_split_control()
        self.shortcuts.update_enabled()
        if hasattr(self, 'delete_clips_button'):
            self.delete_clips_button.setEnabled(bool(self.selected_effect_track_clip()))
        self.timeline.update()

    def refresh_fx_track_clip_editor(self):
        if not hasattr(self, 'fx_track_editor'):
            return
        ec = self.selected_effect_track_clip()
        if ec is None:
            self.effect_clip_selection = ''
            if hasattr(self, 'timeline'):
                self.timeline.effect_clip_selection = ''
            self.fx_track_editor.hide()
            return
        self._fx_clip_syncing = True
        try:
            self.fx_track_editor.show()
            sec = ec.duration / float(self.project.fps)
            self.fx_clip_info.setText(tr(
                'FX {track} · {name} · f{start}–{end} ({sec:.2f}s)',
                track=ec.track + 1, name=ec.name, start=ec.start, end=ec.end, sec=sec,
            ))
            self.fx_clip_enabled.setChecked(bool(ec.enabled))
            primary = ec.effects[0] if ec.effects else None
            if primary is not None:
                hi = 30.0 if primary.kind == 'blur' else 1.0
                self.fx_clip_amount_slider.high = hi
                self.fx_clip_amount_slider.step = 0.5 if primary.kind == 'blur' else 0.02
                self.fx_clip_amount_slider.set_value(primary.amount)
                self.fx_clip_amount_label.setText(f'{primary.amount:.2f}')
        finally:
            self._fx_clip_syncing = False

    def edit_fx_mix(self):
        from PySide6.QtWidgets import QInputDialog
        from .clip_motion import ClipMotionKeyframe, evaluate_clip_motion
        entry = self.selected_effect_track_clip()
        if not entry or not entry.start <= self.timeline.playhead < entry.end:
            self.statusBar().showMessage(tr('Playhead must be inside the selected clip'), 5000)
            return
        if any(fx.kind=='portrait_cutout' for fx in entry.effects):
            self.statusBar().showMessage(tr('Adjust portrait cutout on the source clip.'),5000)
            return
        frame = self.timeline.playhead - entry.start
        editor, revision = self.editor, self.editor.revision
        amount = evaluate_clip_motion(entry.mix_keys,frame)[3] if entry.mix_keys else 1.
        choices = [(tr('Linear'), 'linear'), (tr('Ease in-out · smooth'), 'ease_in_out'),(tr('Hold'), 'hold')]
        if any(k.frame==frame for k in entry.mix_keys):
            choices.append((tr('Remove key'), 'remove'))
        if entry.mix_keys:
            choices.append((tr('Clear FX mix keys'), 'clear'))
        title = tr('◆ FX mix at playhead…')
        label, ok = QInputDialog.getItem(self, title, tr('Outgoing interpolation'), [k for k,v in choices],0,False)
        if not ok:
            return
        option = dict(choices)[label]
        keys = [k for k in entry.mix_keys if k.frame != frame]
        if option == 'clear':
            keys = []
        elif option != 'remove':
            value, ok = QInputDialog.getDouble(self,title,tr('FX mix (%)'),amount*100,0,100,1)
            if not ok:
                return
            keys.append(ClipMotionKeyframe(frame,opacity=value/100,interpolation=option))
            keys.sort(key=lambda k:k.frame)
        if self.editor is editor and self.editor.revision == revision and self.selected_effect_track_clip() is entry:
            self.edit(lambda:self.editor.update_effect_clip(entry.id,mix_keys=keys))

    def _on_fx_clip_enabled_toggled(self, checked: bool):
        if self._fx_clip_syncing:
            return
        ec = self.selected_effect_track_clip()
        if ec is not None and ec.enabled != bool(checked):
            self.edit(lambda: self.editor.update_effect_clip(ec.id, enabled=bool(checked)))

    def _on_fx_clip_amount_committed(self, value: float):
        if self._fx_clip_syncing:
            return
        ec = self.selected_effect_track_clip()
        if ec is None or not ec.effects:
            return
        updated_fx = copy.deepcopy(ec.effects)
        updated_fx[0].amount = round(float(value), 3)
        self.edit(lambda: self.editor.update_effect_clip(ec.id, effects=updated_fx))

    def split_selected_effect_clip(self):
        ec = self.selected_effect_track_clip()
        if ec is None:
            return
        frame = int(self.timeline.playhead)
        if not ec.start < frame < ec.end:
            self.statusBar().showMessage(tr('Move playhead inside the FX clip to split it.'), 4000)
            return
        res = self.edit(lambda: self.editor.split_effect_clip(ec.id, frame))
        if res:
            self.select_effect_track_clip(res[1].id)

    def delete_selected_effect_clip(self):
        ec = self.selected_effect_track_clip()
        if ec is None:
            return
        self.effect_clip_selection = ''
        self.timeline.effect_clip_selection = ''
        self.edit(lambda: self.editor.delete_effect_clip(ec.id))
        self.refresh_fx_track_clip_editor()

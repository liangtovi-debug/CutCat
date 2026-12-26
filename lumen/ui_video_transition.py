"""Explicit, staged two-source picture transitions, independent of clip effects."""
from copy import copy
from PySide6.QtCore import QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout, QListWidgetItem, QMessageBox, QApplication, QAbstractItemView, QSizePolicy
from .i18n import tr, tr_error
from .i18n_widgets import QDialog, QLabel, QPushButton, QSpinBox, QComboBox, QFormLayout, QMenu, QScrollArea, QWidget
from .ui_asset_gallery import AssetGallery
from .ui_card_icons import transition_card_icon
from .ui_recovery import project_fingerprint
from .video_transition import VideoTransition, plan_video_transitions

_TRANSITION_SHORT_LABELS = {
    'cross_dissolve': 'Dissolve',
    'dip_to_black': 'Dip Black',
    'dip_to_white': 'Dip White',
    'flash_cut': 'Flash White',
    'flash_zoom': 'Flash Zoom',
    'zoom_in': 'Zoom In',
    'zoom_out': 'Zoom Out',
    'whip_left': 'Whip Left',
    'whip_right': 'Whip Right',
    'whip_up': 'Whip Up',
    'whip_down': 'Whip Down',
    'glitch_cut': 'RGB Glitch',
    'wipe_left': 'Wipe Left',
    'wipe_right': 'Wipe Right',
    'wipe_up': 'Wipe Up',
    'wipe_down': 'Wipe Down',
    'iris_open': 'Iris Open',
    'iris_close': 'Iris Close',
    'barn_door_open': 'Barn Door',
    'light_leak_warm': 'Warm Leak',
    'light_leak_cool': 'Cool Leak',
    'film_burn': 'Film Burn',
    'rgb_split_cut': 'RGB Split',
    'chromatic_zoom': 'Chroma Zoom',
    'spin_cw': 'Spin CW',
    'spin_ccw': 'Spin CCW',
    'radial_blur': 'Radial Blur',
    'pixelate_cut': 'Pixelate',
    'page_curl': 'Page Curl',
    'flip_horizontal': 'Flip H',
    'flip_vertical': 'Flip V',
    'luma_fade': 'Luma Fade',
    'morph_smooth': 'Morph Blend',
    'curtain_open': 'Curtain',
    'diamond_wipe': 'Diamond',
    'clock_wipe': 'Clock Wipe',
}

_TRANSITION_CATEGORIES = (
    ('all', 'All', None),
    ('dissolve_flash', 'Flash', {
        'cross_dissolve', 'dip_to_black', 'dip_to_white', 'flash_cut', 'flash_zoom',
        'light_leak_warm', 'light_leak_cool', 'film_burn', 'luma_fade', 'morph_smooth',
    }),
    ('zoom', 'Zoom', {'zoom_in', 'zoom_out', 'flash_zoom', 'chromatic_zoom', 'spin_cw', 'spin_ccw', 'radial_blur'}),
    ('whip_glitch', 'Whip / Glitch', {
        'whip_left', 'whip_right', 'whip_up', 'whip_down', 'glitch_cut',
        'rgb_split_cut', 'pixelate_cut', 'flip_horizontal', 'flip_vertical',
    }),
    ('wipe_iris', 'Wipe / Iris', {
        'wipe_left', 'wipe_right', 'wipe_up', 'wipe_down', 'iris_open', 'iris_close',
        'barn_door_open', 'page_curl', 'curtain_open', 'diamond_wipe', 'clock_wipe',
    }),
)

STALE = 'Transition context changed. Close and reopen this editor.'
PAIR = 'Select exactly two adjacent video clips on the same track.'
AUDIO = 'Video only: audio still cuts at the original boundary.'
LIMITS = 'Constant speeds and spatial picture effects are supported. Use opaque clips with matching project FPS. Disable animated windows, motion, keying, temporal effects, stabilization and interpolation.'


def selected_pair(window):
    if window.active_selection_type != 'clip' or len(window.selected_clip_ids) != 2:
        raise ValueError(PAIR)
    clips = sorted((c for c in window.project.clips if c.id in window.selected_clip_ids), key=lambda c: c.start)
    if len(clips) != 2:
        raise ValueError(PAIR)
    left, right = clips
    if not window.project.is_video_track(left.track) or left.track != right.track or left.start + left.duration != right.start:
        raise ValueError(PAIR)
    return left, right


class VideoTransitionDialog(QDialog):
    def __init__(self, window, transition=None):
        super().__init__(window)
        self.window = window
        self.transition_id = transition.id if transition else None
        if transition:
            clips = {c.id: c for c in window.project.clips}
            left, right = clips[transition.left_clip_id], clips[transition.right_clip_id]
        else:
            left, right = selected_pair(window)
        self.left_id, self.right_id, self.cut = left.id, right.id, right.start
        self._speeds = (left.speed, right.speed)
        self._closed = False
        self.job = None
        self._committed = False
        self._validation_error = ''
        self.context = self._context()
        self.setWindowTitle(tr('Video transitions · video only'))
        self.resize(580, 560)
        layout = QVBoxLayout(self)
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True)
        content = QWidget(); body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 8, 0)
        self.scroll.setWidget(content); layout.addWidget(self.scroll, 1)
        media = {m.id: m for m in window.project.media}
        pair_label = QLabel(tr('Left: {left}\nRight: {right}\nTrack V{track} · cut at frame {cut}',
            left=media[left.media_id].name, right=media[right.media_id].name, track=window.project.video_tracks.index(left.track) + 1, cut=self.cut))
        pair_label.setWordWrap(True); body.addWidget(pair_label)
        form = QFormLayout()
        self.kind_choice = QComboBox()
        self.kind_choice.addItem(tr('Cross Dissolve'), 'cross_dissolve')
        self.kind_choice.addItem(tr('Dip to Black'), 'dip_to_black')
        self.kind_choice.addItem(tr('Dip to White (Flash)'), 'dip_to_white')
        self.kind_choice.addItem(tr('Impact Flash White'), 'flash_cut')
        self.kind_choice.addItem(tr('Flash Zoom (AMV)'), 'flash_zoom')
        self.kind_choice.addItem(tr('Zoom In (Push)'), 'zoom_in')
        self.kind_choice.addItem(tr('Zoom Out (Pull)'), 'zoom_out')
        self.kind_choice.addItem(tr('Whip Slide Left'), 'whip_left')
        self.kind_choice.addItem(tr('Whip Slide Right'), 'whip_right')
        self.kind_choice.addItem(tr('Whip Slide Up'), 'whip_up')
        self.kind_choice.addItem(tr('Whip Slide Down'), 'whip_down')
        self.kind_choice.addItem(tr('Glitch RGB Cut'), 'glitch_cut')
        self.kind_choice.addItem(tr('Wipe Left'), 'wipe_left')
        self.kind_choice.addItem(tr('Wipe Right'), 'wipe_right')
        self.kind_choice.addItem(tr('Wipe Up'), 'wipe_up')
        self.kind_choice.addItem(tr('Wipe Down'), 'wipe_down')
        self.kind_choice.addItem(tr('Iris Open (Circle)'), 'iris_open')
        self.kind_choice.addItem(tr('Iris Close (Circle)'), 'iris_close')
        self.kind_choice.addItem(tr('Barn Door Open'), 'barn_door_open')
        self.kind_choice.addItem(tr('Light Leak Warm'), 'light_leak_warm')
        self.kind_choice.addItem(tr('Light Leak Cool'), 'light_leak_cool')
        self.kind_choice.addItem(tr('Film Burn Flash'), 'film_burn')
        self.kind_choice.addItem(tr('RGB Split Cut'), 'rgb_split_cut')
        self.kind_choice.addItem(tr('Chromatic Zoom'), 'chromatic_zoom')
        self.kind_choice.addItem(tr('Spin Clockwise'), 'spin_cw')
        self.kind_choice.addItem(tr('Spin Counter-Clockwise'), 'spin_ccw')
        self.kind_choice.addItem(tr('Radial Blur Cut'), 'radial_blur')
        self.kind_choice.addItem(tr('Pixelate Mosaic Cut'), 'pixelate_cut')
        self.kind_choice.addItem(tr('Page Curl Reveal'), 'page_curl')
        self.kind_choice.addItem(tr('3D Flip Horizontal'), 'flip_horizontal')
        self.kind_choice.addItem(tr('3D Flip Vertical'), 'flip_vertical')
        self.kind_choice.addItem(tr('Luma Fade'), 'luma_fade')
        self.kind_choice.addItem(tr('Smooth Morph Blend'), 'morph_smooth')
        self.kind_choice.addItem(tr('Theater Curtain Open'), 'curtain_open')
        self.kind_choice.addItem(tr('Diamond Wipe'), 'diamond_wipe')
        self.kind_choice.addItem(tr('Clock Wipe'), 'clock_wipe')
        if transition:
            idx = self.kind_choice.findData(transition.kind)
            if idx >= 0:
                self.kind_choice.setCurrentIndex(idx)
        self.kind_choice.currentIndexChanged.connect(self._on_kind_choice_synced)
        self.kind_choice.hide()
        body.addWidget(self.kind_choice)
        self._transition_category = 'all'
        cat_row = QWidget()
        cat_layout = QHBoxLayout(cat_row)
        cat_layout.setContentsMargins(0, 0, 0, 0)
        cat_layout.setSpacing(4)
        self.transition_cat_buttons = {}
        for key, label, _kinds in _TRANSITION_CATEGORIES:
            pill = QPushButton(tr(label))
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setChecked(key == 'all')
            pill.setAutoDefault(False)
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _=False, k=key: self._select_transition_category(k))
            cat_layout.addWidget(pill, 1)
            self.transition_cat_buttons[key] = pill
        body.addWidget(cat_row)
        self.transition_gallery = AssetGallery('transitionGallery', no_plus=True, min_cell_w=92, max_rows=3)
        self.transition_gallery.setAccessibleName(tr('Transition style'))
        self._populate_transition_gallery()
        self.transition_gallery.currentRowChanged.connect(self._on_transition_gallery_selected)
        self.transition_gallery.itemDoubleClicked.connect(lambda *_: self.apply_settings())
        body.addWidget(self.transition_gallery)
        self.duration = QSpinBox(); self.duration.setRange(2, 100_000_000)
        self.duration.setKeyboardTracking(False); self.duration.setAccessibleName(tr('Transition duration · frames'))
        self.duration.setValue(transition.duration_frames if transition else min(12, max(2, min(left.duration, right.duration))))
        dur_row = QHBoxLayout(); dur_row.setContentsMargins(0, 0, 0, 0); dur_row.setSpacing(4)
        dur_row.addWidget(self.duration, 1)
        self._duration_chips = []
        for frames in (6, 12, 18, 24):
            chip = QPushButton(f'{frames}f')
            chip.setObjectName('soundCatChip')
            chip.setAutoDefault(False)
            chip.setMaximumWidth(46)
            chip.setToolTip(tr('Set transition duration to {frames} frames', frames=frames))
            chip.clicked.connect(lambda _=False, v=frames: self.duration.setValue(v))
            dur_row.addWidget(chip)
            self._duration_chips.append(chip)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow(tr('Transition duration · frames'), dur_row); body.addLayout(form)
        self.window_note = QLabel(); self.window_note.setWordWrap(True); body.addWidget(self.window_note)
        for text in (AUDIO, LIMITS, 'No project changes until Apply.'):
            label = QLabel(tr(text)); label.setWordWrap(True); body.addWidget(label)
        for label in content.findChildren(QLabel):
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        body.addStretch()
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        buttons = QHBoxLayout(); self.apply_button = QPushButton(tr('Apply transition'))
        self.cancel_button = QPushButton(tr('Cancel'))
        self.apply_button.setAutoDefault(False); self.cancel_button.setAutoDefault(False)
        self.apply_button.clicked.connect(self.apply_settings); self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.apply_button); buttons.addWidget(self.cancel_button); layout.addLayout(buttons)
        self.duration.valueChanged.connect(self.refresh_draft)
        self.timer = QTimer(self); self.timer.setInterval(150); self.timer.timeout.connect(self.refresh_draft); self.timer.start()
        self.finished.connect(self.closed)
        self.refresh_draft()

    def _select_transition_category(self, key: str):
        self._transition_category = key
        for cat_key, pill in self.transition_cat_buttons.items():
            pill.blockSignals(True)
            pill.setChecked(cat_key == key)
            pill.blockSignals(False)
        self._populate_transition_gallery()

    def _populate_transition_gallery(self):
        allowed = None
        for key, _label, kinds in _TRANSITION_CATEGORIES:
            if key == self._transition_category:
                allowed = kinds
                break
        cur_kind = self.kind_choice.currentData() or 'cross_dissolve'
        self.transition_gallery.blockSignals(True)
        self.transition_gallery.clear()
        matched_row = -1
        for i in range(self.kind_choice.count()):
            kind = self.kind_choice.itemData(i)
            if allowed is not None and kind not in allowed:
                continue
            full = self.kind_choice.itemText(i)
            short = tr(_TRANSITION_SHORT_LABELS.get(kind, full))
            item = QListWidgetItem(transition_card_icon(kind), short)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            item.setToolTip(f'{full}\n{tr("Click to choose; double-click to apply")}')
            self.transition_gallery.addItem(item)
            if kind == cur_kind:
                matched_row = self.transition_gallery.count() - 1
        if matched_row >= 0:
            self.transition_gallery.setCurrentRow(matched_row)
        elif self.transition_gallery.count():
            self.transition_gallery.setCurrentRow(0)
            first_kind = self.transition_gallery.item(0).data(Qt.ItemDataRole.UserRole)
            idx = self.kind_choice.findData(first_kind)
            if idx >= 0 and self.kind_choice.currentIndex() != idx:
                self.kind_choice.blockSignals(True)
                self.kind_choice.setCurrentIndex(idx)
                self.kind_choice.blockSignals(False)
        self.transition_gallery.blockSignals(False)
        self.transition_gallery.reflow()

    def _on_transition_gallery_selected(self, row: int):
        item = self.transition_gallery.item(row) if 0 <= row < self.transition_gallery.count() else None
        if item is None:
            return
        kind = item.data(Qt.ItemDataRole.UserRole)
        idx = self.kind_choice.findData(kind)
        if idx >= 0 and self.kind_choice.currentIndex() != idx:
            self.kind_choice.setCurrentIndex(idx)

    def _on_kind_choice_synced(self, row: int):
        if hasattr(self, 'transition_gallery') and 0 <= row < self.kind_choice.count():
            kind = self.kind_choice.itemData(row)
            for i in range(self.transition_gallery.count()):
                if self.transition_gallery.item(i).data(Qt.ItemDataRole.UserRole) == kind:
                    if self.transition_gallery.currentRow() != i:
                        self.transition_gallery.blockSignals(True)
                        self.transition_gallery.setCurrentRow(i)
                        self.transition_gallery.blockSignals(False)
                    break
        self.refresh_draft()

    def _context(self):
        w = self.window
        return (id(w.editor), w.editor.session_id, id(w.project), w.editor.revision, w.revision,
                w.selection_generation, w.active_selection_type, w.selected_clip_ids,
                getattr(w, 'transition_selection', ''), project_fingerprint(w.project), w.closing)

    def refresh_draft(self):
        if self._closed:
            return
        d = self.duration.value(); before = d // 2; after = d - before
        self.window_note.setText(tr('Centered window: [{start}, {end}) · {duration} frames. Required handles: left post-roll {post}, right pre-roll {pre} frames.',
            start=self.cut-before, end=self.cut+after, duration=d,
            post=str(after * self._speeds[0]), pre=str(before * self._speeds[1])))
        error = ''
        try:
            if self._context() != self.context:
                if self.job is not None:
                    self.job.cancel.set()
                raise ValueError(STALE)
            self.window.editor.guard_track_editable(next(c.track for c in self.window.project.clips if c.id == self.left_id))
            kind = self.kind_choice.currentData() or 'cross_dissolve'
            candidate = VideoTransition(self.transition_id or 'draft-transition', self.left_id, self.right_id, d, kind=kind)
            project = copy(self.window.project)
            project.video_transitions = [t for t in project.video_transitions if t.id != self.transition_id] + [candidate]
            plan_video_transitions(project)
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
        if not error and self.job is not None:
            self.status.setText(tr('Checking transition source handles…'))
        else:
            self.status.setText(tr_error(error or self._validation_error) if error or self._validation_error else tr('Apply, then Build Preview to review the transition.'))
        self.apply_button.setEnabled(not error and self.job is None)
        self.duration.setEnabled(self.job is None)
        if hasattr(self, 'transition_gallery'):
            self.transition_gallery.setEnabled(self.job is None)
            for pill in self.transition_cat_buttons.values():
                pill.setEnabled(self.job is None)
        for chip in self._duration_chips:
            chip.setEnabled(self.job is None)

    def apply_settings(self):
        if self._closed or self.job is not None:
            return
        self.refresh_draft()
        if not self.apply_button.isEnabled():
            return
        w = self.window
        kind = self.kind_choice.currentData() or 'cross_dissolve'
        if self.transition_id:
            current = next((t for t in w.project.video_transitions if t.id == self.transition_id), None)
            if current and current.duration_frames == self.duration.value() and current.kind == kind:
                self.accept(); return
        # Capture the exact candidate on the owning thread. Source copy/probe is
        # deliberately not part of Editor._commit or this Qt event callback.
        try:
            request = w.editor.prepare_video_transition(self.left_id, self.right_id,
                self.duration.value(), transition_id=self.transition_id, kind=kind)
        except Exception as exc:
            self._validation_error = str(exc); self.refresh_draft(); return
        self._validation_error = ''
        def operation(cancel, progress):
            from .video_transition_preflight import validate_video_transition_request
            try:
                return validate_video_transition_request(request, cancel=cancel), None
            except Exception as exc:
                return None, str(exc)
        def before_start(job):
            self.job = job
            job.finished.connect(lambda: self.validation_finished(job))
        w.start_job(tr('Checking transition source handles…'), operation,
                    self.validation_ready, 'video_transition', before_start=before_start)
        self.refresh_draft()

    def validation_ready(self, outcome):
        if self._closed or self.job is None or self.job.cancel.is_set():
            return
        try:
            current = self._context() == self.context
        except (ValueError, TypeError, KeyError):
            current = False
        if not current:
            self.job.cancel.set(); self.refresh_draft(); return
        certificate, error = outcome
        if error is not None:
            self._validation_error = error
            return
        result = self.window.edit(lambda: self.window.editor.commit_video_transition(certificate))
        if result is not None:
            self._committed = True
            self.accept()
            self.window.select_video_transition(result.id)

    def validation_finished(self, job):
        if self.job is job:
            self.job = None
        if not self._closed:
            self.refresh_draft()

    def closed(self, *_):
        self._closed = True
        self.timer.stop()
        if self.job is not None and not self._committed:
            self.job.cancel.set()


class VideoTransitionMixin:
    def build_video_transition_controls(self, layout):
        # Keep the existing one-row timeline header. An extra controls row
        # exceeds the small-window splitter minimum and hides the track area.
        self.video_transition_button = self._icon_button(tr('Video transitions…'), 'icon-transition.svg', lambda: None, width=42)
        self.video_transition_button.setToolTip(tr(AUDIO))
        menu = QMenu(self.video_transition_button)
        for title, callback in [('Add Cross Dissolve…', self.add_video_transition_dialog),
                                ('Edit transition…', self.edit_video_transition_dialog),
                                ('Remove transition', self.remove_selected_video_transition)]:
            menu.addAction(tr(title), callback)
        self.video_transition_button.setMenu(menu)
        layout.addWidget(self.video_transition_button)

    def selected_video_transition(self):
        if self.active_selection_type != 'transition':
            return None
        return next((t for t in self.project.video_transitions if t.id == getattr(self, 'transition_selection', '')), None)

    def select_video_transition(self, transition_id):
        if not any(t.id == transition_id for t in self.project.video_transitions):
            return
        self.clear_clip_selection()
        self.transition_selection = transition_id
        self.selection_generation += 1
        self.active_selection_type = 'transition'
        self.timeline.caption_selection = ''; self.timeline.overlay_selection = ''
        self.timeline.transition_selection = transition_id
        self.timeline.update(); self.refresh_inspector(); self.refresh_clip_effects()
        self.update_playback_controls()

    def _open_video_transition_dialog(self, transition=None):
        try:
            dialog = VideoTransitionDialog(self, transition)
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc)); return
        dialog.exec()

    def add_video_transition_dialog(self):
        self._open_video_transition_dialog()

    def edit_video_transition_dialog(self):
        transition = self.selected_video_transition()
        if transition is not None:
            self._open_video_transition_dialog(transition)
        else:
            self.statusBar().showMessage(tr('Select a transition marker at a cut first.'), 6000)

    def remove_selected_video_transition(self):
        if self._destructive_focus_blocked() or isinstance(QApplication.focusWidget(), QAbstractItemView):
            return
        transition = self.selected_video_transition()
        if transition is not None:
            self.edit(lambda: self.editor.delete_video_transition(transition.id))


def transition_rect(timeline, transition):
    right = next((c for c in timeline.project.clips if c.id == transition.right_clip_id), None)
    if right is None:
        return QRectF()
    row = timeline.project.track_row_index(right.track)
    return QRectF(88 + right.start * timeline.scale - 8, 34 + row * 53 + 13, 16, 19)


def paint_transitions(timeline, painter):
    for transition in timeline.project.video_transitions:
        rect = transition_rect(timeline, transition)
        context = timeline.selection_context() if callable(getattr(timeline, 'selection_context', None)) else None
        selected = transition.id == getattr(timeline, 'transition_selection', '') and (context is None or context[1] == 'transition')
        fills = {'cross_dissolve': '#6c4fd6', 'dip_to_black': '#20202e', 'dip_to_white': '#d8d2f0',
                 'flash_cut': '#e6d598', 'flash_zoom': '#d49a4a',
                 'zoom_in': '#954ce0', 'zoom_out': '#7a3ec4',
                 'whip_left': '#2b6cd6', 'whip_right': '#2b6cd6', 'whip_up': '#2b86d6', 'whip_down': '#2b86d6',
                 'glitch_cut': '#c93878',
                 'wipe_left': '#2e7d8f', 'wipe_right': '#2e7d8f', 'wipe_up': '#2e8f6b', 'wipe_down': '#2e8f6b',
                 'iris_open': '#5a4fa8', 'iris_close': '#5a4fa8', 'barn_door_open': '#4c6fa8'}
        borders = {'cross_dissolve': '#b49cff', 'dip_to_black': '#7f7c99', 'dip_to_white': '#ffffff',
                   'flash_cut': '#fff6c7', 'flash_zoom': '#ffd480',
                   'zoom_in': '#e0b0ff', 'zoom_out': '#cba6ff',
                   'whip_left': '#8bc4ff', 'whip_right': '#8bc4ff', 'whip_up': '#8be2ff', 'whip_down': '#8be2ff',
                   'glitch_cut': '#ff8ec4',
                   'wipe_left': '#7ce0f5', 'wipe_right': '#7ce0f5', 'wipe_up': '#7cf5c4', 'wipe_down': '#7cf5c4',
                   'iris_open': '#b6abff', 'iris_close': '#b6abff', 'barn_door_open': '#9ec8ff'}
        painter.setBrush(QColor(fills.get(transition.kind, '#6c4fd6')))
        painter.setPen(QPen(QColor('#fff0b0' if selected else borders.get(transition.kind, '#b49cff')), 2 if selected else 1))
        painter.drawRoundedRect(rect, 3, 3)
        painter.drawLine(rect.topLeft(), rect.bottomRight())
        painter.drawLine(rect.bottomLeft(), rect.topRight())

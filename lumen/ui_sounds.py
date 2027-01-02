"""Offline sound browser; auditions are isolated from timeline playback/export."""
from __future__ import annotations
from pathlib import Path
from uuid import uuid4
from PySide6.QtCore import QObject, QSize, QStandardPaths, Qt, QUrl, Signal
from PySide6.QtGui import QIcon
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QMediaDevices
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QMessageBox, QPushButton,
                               QSizePolicy, QStyle, QStyleOptionButton, QStylePainter, QVBoxLayout)
from .i18n import get_locale, locale_events, tr, tr_error
from .i18n_widgets import (QComboBox, QLabel, QLineEdit, QListWidgetItem,
                           QScrollArea, QSlider, QSpinBox, QWidget)
from .model import Media, SoundProvenance
from .sound_library import (builtin_sounds, extended_builtin_sounds, import_sound, local_sounds,
                            search_sounds, verify_sound)
from .sound_sources import SOURCE_FIELDS
from .ui_card_icons import sound_filter_icon, sound_waveform_icon
from .ui_asset_gallery import AssetGallery, DETAIL

CATEGORIES = [('all', 'All sounds'), ('ui', 'UI sounds'), ('transitions', 'Transitions'),
              ('impacts', 'Impacts'), ('notifications', 'Notifications'),
              ('atmosphere', 'Atmosphere'), ('foley', 'Foley'), ('local', 'My imports')]


class _SoundCategoryButton(QPushButton):
    """Prefer icon + label, then just the label or icon when space is tight."""
    def paintEvent(self, event):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        available = self.width() - 10
        if option.fontMetrics.horizontalAdvance(option.text) > available:
            option.text = {'Notifications': 'Alerts', 'Atmosphere': 'Ambient'}.get(option.text, option.text)
        if option.fontMetrics.horizontalAdvance(option.text) > available:
            option.text = ''
        elif option.fontMetrics.horizontalAdvance(option.text) + option.iconSize.width() + 5 > available:
            option.icon = QIcon()
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)


class SoundAudition(QObject):
    """A fresh player per request prevents late events resurrecting old playback."""
    changed = Signal(str)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.player = None
        self.audio = QAudioOutput(self)
        self.sound_id = ''
        self.generation = 0
        self.volume = .35

    def stop(self):
        self.generation += 1
        player = self.player
        self.player = None
        self.sound_id = ''
        if player:
            player.stop(); player.setAudioOutput(None); player.setSource(QUrl()); player.deleteLater()
        self.changed.emit('')

    def set_volume(self, value):
        self.volume = max(0., min(1., value))
        if self.audio:
            self.audio.setVolume(self.volume)

    def play(self, entry):
        self.stop()
        verify_sound(entry)
        generation = self.generation
        self.player = player = QMediaPlayer(self)
        self.audio.setVolume(self.volume); player.setAudioOutput(self.audio)
        self.sound_id = entry.id
        def status(value):
            if generation != self.generation or player is not self.player:
                return
            if value == QMediaPlayer.MediaStatus.EndOfMedia:
                self.stop()
        def error(*_):
            if generation == self.generation and player is self.player:
                message = player.errorString()
                self.stop(); self.failed.emit(message)
        player.mediaStatusChanged.connect(status)
        player.errorOccurred.connect(error)
        player.setSource(QUrl.fromLocalFile(str(entry.path)))
        self.changed.emit(entry.id)
        player.play()


class SoundsPanelMixin:
    def build_sounds_panel(self):
        self.sound_job = None
        if self.sound_library_root is None:
            self.sound_library_root = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / 'sound-library'
        self.sound_audition = SoundAudition(self)
        self._sound_was_playing = False
        self.sound_audition.changed.connect(self._sound_audition_changed)
        self.sound_audition.failed.connect(lambda error: self.show_sound_status(tr('Audition failed: {error}', error=error)))
        wrapper = QWidget(); wrapper.setObjectName('soundsPanel'); outer = QVBoxLayout(wrapper); outer.setContentsMargins(7, 6, 7, 6)
        outer.setSpacing(6)
        # Studio 2.2 Screen B header: SFX Library heading + import icon
        sfx_head = QHBoxLayout(); sfx_head.setContentsMargins(0, 0, 0, 0); sfx_head.setSpacing(6)
        sfx_title = QLabel(tr('Sound library')); sfx_title.setProperty('sectionHeading', True)
        self.sound_import_button = self._icon_button(tr('Import local sound…'), 'icon-folder-plus.svg', self.import_sound_dialog, width=26)
        self.sound_import_button.setToolTip(tr('Local audio only · up to 60 seconds / 64 MiB. Import makes a safe WAV copy; originals stay untouched. Only import audio you have rights to use.'))
        sfx_head.addWidget(sfx_title)
        sfx_head.addStretch()
        sfx_head.addWidget(self.sound_import_button)
        outer.addLayout(sfx_head)

        self.sound_search = QLineEdit(); self.sound_search.setPlaceholderText(tr('Search sounds in Chinese or English…'))
        self.sound_search.setClearButtonEnabled(True)
        self.sound_search.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.sound_search.setAccessibleName(tr('Search sounds'))
        self.sound_search.setToolTip(tr('Original synthesis and curated external CC0 sounds. Browse, audition, then insert a full sound on a music track.'))
        outer.addWidget(self.sound_search)

        scroll = QScrollArea(); scroll.setWidgetResizable(True); self.sounds_scroll = scroll; outer.addWidget(scroll, 1)
        panel = QWidget(); scroll.setWidget(panel); layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.sound_category = QComboBox(panel)
        for key, label in CATEGORIES:
            self.sound_category.addItem(tr(label), key)
        self.sound_category.hide()

        cat_grid = QGridLayout()
        cat_grid.setContentsMargins(0, 0, 0, 0)
        cat_grid.setSpacing(4)
        self._sound_cat_pills = {}
        for idx, (key, label) in enumerate(CATEGORIES):
            pill = _SoundCategoryButton(tr(label))
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setChecked(idx == 0)
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pill.setToolTip(tr(label))
            pill.clicked.connect(lambda _=False, k=key: self._select_sound_category_pill(k))
            cat_grid.addWidget(pill, idx // 4, idx % 4)
            self._sound_cat_pills[key] = pill
        layout.addLayout(cat_grid)

        # Studio 2.2 Screen B: 2-column wide waveform cards
        self.sound_list = AssetGallery('soundGallery', sound=True, min_cell_w=128, max_cols=2, outer_scroll=scroll)
        self.sound_list.enable_drag_mime('application/x-cutcat-sound-id')
        self.sound_list.setAccessibleName(tr('Sound library'))
        self.sound_list.setAccessibleDescription(tr('Click to audition or stop · + to insert'))
        self.sound_list.itemClicked.connect(self._toggle_sound_card)
        self.sound_list.addRequested.connect(self.insert_sound)
        layout.addWidget(self.sound_list, 1)

        # Keep sound_details updated for tests/accessibility, hidden from cluttering cards
        self.sound_details = QLabel(); self.sound_details.setTextFormat(Qt.TextFormat.PlainText)
        self.sound_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sound_details.setWordWrap(True); self.sound_details.hide(); layout.addWidget(self.sound_details)

        # Studio 2.2 Screen B clean single-row footer: [Track ▾] [Position ▾] [▶][■] [Insert sound]
        self.sound_preview_button = self._icon_button(tr('Audition'), 'icon-play.svg', self.preview_sound, width=24)
        self.sound_stop_button = self._icon_button(tr('Stop audition'), 'icon-stop-audition.svg', self.sound_audition.stop, width=24)
        self.sound_volume = QSlider(Qt.Orientation.Horizontal); self.sound_volume.setRange(0, 100); self.sound_volume.setValue(35)
        self.sound_volume.setToolTip(tr('Audition volume only. Timeline gain is unchanged.'))
        self.sound_volume.valueChanged.connect(lambda value: self.sound_audition.set_volume(value / 100))
        self.sound_volume.setAccessibleName(tr('Audition volume'))
        self.sound_volume.setFixedWidth(52)
        self.sound_volume.hide()

        self.sound_track = QComboBox(); self.sound_track.addItem(tr('Music 1'), 2); self.sound_track.addItem(tr('Music 2'), 3)
        self.sound_track.setProperty('compactMediaControl', True)
        self.sound_track.setAccessibleName(tr('Target track')); self.sound_track.setToolTip(tr('Target track'))
        self.sound_position = QComboBox()
        self.sound_position.setProperty('compactMediaControl', True)
        self.sound_position.addItem(tr('At playhead'), 'playhead')
        self.sound_position.addItem(tr('Append to selected track'), 'append')
        self.sound_position.addItem(tr('At exact frame'), 'frame')
        self.sound_position.setAccessibleName(tr('Insert position')); self.sound_position.setToolTip(tr('Insert position'))
        self.sound_insert_button = self._button(tr('Insert sound'), self.insert_sound, True)
        self.sound_insert_button.setToolTip(tr('No ripple or overwrite. Overlaps on the same track are rejected. Save the project and keep its .assets folder beside it to carry inserted sounds.'))

        self.sound_start = QSpinBox(); self.sound_start.setRange(0, 100_000_000); self.sound_start.setEnabled(False)
        self.sound_frame_row = QWidget(); frame_layout = QHBoxLayout(self.sound_frame_row); frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.addWidget(QLabel(tr('Start · project frame'))); frame_layout.addWidget(self.sound_start); self.sound_frame_row.hide()
        self.sound_position.currentIndexChanged.connect(lambda _: (self.sound_start.setEnabled(self.sound_position.currentData() == 'frame'), self.sound_frame_row.setVisible(self.sound_position.currentData() == 'frame')))
        outer.addWidget(self.sound_frame_row)

        bottom_row = QHBoxLayout(); bottom_row.setContentsMargins(0, 2, 0, 0); bottom_row.setSpacing(5)
        bottom_row.addWidget(self.sound_track, 1)
        bottom_row.addWidget(self.sound_position, 1)
        bottom_row.addWidget(self.sound_preview_button)
        bottom_row.addWidget(self.sound_stop_button)
        bottom_row.addWidget(self.sound_volume)
        bottom_row.addWidget(self.sound_insert_button)
        outer.addLayout(bottom_row)
        layout.addStretch()
        self.sound_status = QLabel(); self.sound_status.setWordWrap(True); self.sound_status.hide(); outer.addWidget(self.sound_status)
        self.sound_list.currentItemChanged.connect(self.select_sound)
        self.sound_search.textChanged.connect(self.filter_sounds)
        self.sound_category.currentIndexChanged.connect(self.filter_sounds)
        self.load_sound_catalog()
        locale_events.changed.connect(self.filter_sounds)
        return wrapper

    def show_sound_status(self, message):
        self.sound_status.setText(message)
        self.sound_status.setVisible(bool(message))

    def _select_sound_category_pill(self, key):
        idx = self.sound_category.findData(key)
        if idx >= 0:
            self.sound_category.setCurrentIndex(idx)
            self._sync_sound_category_pills()

    def _sync_sound_category_pills(self):
        active = self.sound_category.currentData()
        for key, label in CATEGORIES:
            pill = self._sound_cat_pills.get(key)
            if pill is not None:
                pill.setText(tr(label))
                pill.setToolTip(tr(label))
                pill.setChecked(key == active)

    def _toggle_sound_card(self, item):
        if self.sound_audition.sound_id == item.data(Qt.ItemDataRole.UserRole):
            self.sound_audition.stop()
        else:
            self.preview_sound()

    def _sound_audition_changed(self, sound_id):
        if self._sound_was_playing and not sound_id:
            self.show_sound_status(tr('Audition stopped. The timeline is unchanged.'))
        self._sound_was_playing = bool(sound_id)
        self.sound_list.playing_id = sound_id
        self.sound_list.viewport().update()
        self.update_sound_controls()

    def load_sound_catalog(self):
        self.sound_entries = []
        errors = []
        for load in (builtin_sounds, extended_builtin_sounds, lambda: local_sounds(self.sound_library_root)):
            try:
                self.sound_entries.extend(load())
            except (ValueError, OSError) as exc:
                errors.append(tr_error(exc))
        if errors:
            self.show_sound_status(tr('Sound library unavailable: {error}', error='; '.join(errors)))
        self.filter_sounds()

    def selected_sound(self):
        item = self.sound_list.currentItem()
        sid = item.data(Qt.ItemDataRole.UserRole) if item else None
        return next((entry for entry in self.sound_entries if entry.id == sid), None)

    def filter_sounds(self, *_):
        self._sync_sound_category_pills()
        old = self.selected_sound()
        self.sound_audition.stop()
        entries = self.sound_entries
        category = self.sound_category.currentData()
        if category == 'local':
            entries = [entry for entry in entries if entry.origin == 'user-imported']
            category = 'all'
        entries = search_sounds(entries, self.sound_search.text(), category)
        self.sound_list.blockSignals(True); self.sound_list.clear()
        for entry in entries:
            name = entry.name_zh if get_locale() == 'zh-CN' else entry.name_en
            palette = 'local' if entry.origin == 'user-imported' else entry.category
            item = QListWidgetItem(sound_waveform_icon(palette, entry.waveform), name)
            item.setData(DETAIL, f'{entry.duration:.2f}s')
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setToolTip(f'{name} ({entry.duration:.2f}s)\n' + ' / '.join(entry.tags)
                            + '\n' + tr('Click to audition or stop · + to insert'))
            self.sound_list.addItem(item)
            if old and entry.id == old.id:
                self.sound_list.setCurrentItem(item)
        if self.sound_list.currentRow() < 0 and entries:
            self.sound_list.setCurrentRow(0)
        self.sound_list.blockSignals(False)
        self.sound_list.reflow()
        if self.sound_list.currentItem():
            self.sound_list.scrollToItem(self.sound_list.currentItem())
        self.select_sound()

    def select_sound(self, *_):
        self.sound_audition.stop()
        entry = self.selected_sound()
        if entry:
            if entry.origin == 'external-cc0':
                rights = tr('External sound · {license}\nAuthor: {author}\nSource: {source_name}',
                            license=entry.license, author=entry.author, source_name=entry.source_name)
                self.sound_details.setToolTip(tr('Source: {source_url}\nLicense: {license_url}\nOriginal file: {source_file}',
                    source_url=entry.source_url, license_url=entry.license_url, source_file=entry.source_file))
            else:
                rights = tr('Original procedural sound · CC0') if entry.origin == 'procedural' else tr('Your local import · rights not verified')
                self.sound_details.setToolTip('')
            self.sound_details.setText(tr('{count} sounds · {duration:.2f}s · {rate} Hz\n{rights}', count=self.sound_list.count(), duration=entry.duration, rate=entry.sample_rate, rights=rights))
        else:
            self.sound_details.setToolTip('')
            self.sound_details.setText(tr('No sounds match. Try another keyword or category.'))
        self.update_sound_controls()

    def update_sound_controls(self, *_):
        if not hasattr(self, 'sound_preview_button'):
            return
        present = self.selected_sound() is not None
        playing = bool(self.sound_audition.sound_id)
        self.sound_preview_button.setEnabled(present)
        self.sound_stop_button.setEnabled(playing)
        self.sound_volume.setVisible(playing)
        self.sound_insert_button.setEnabled(present)
        self.sound_import_button.setEnabled(self.sound_job is None)

    def preview_sound(self):
        entry = self.selected_sound()
        if entry is None:
            return
        self.sound_audition.stop()
        if not QMediaDevices.audioOutputs():
            self.show_sound_status(tr('No audio output device is available. Connect one to audition. Insertion and export still work.'))
            return
        self.player.pause()
        if hasattr(self, 'close_tts_preview'):
            self.close_tts_preview()
        try:
            self.sound_audition.play(entry)
            self.show_sound_status(tr('Audition only · not part of the timeline.'))
        except (ValueError, OSError) as exc:
            self.show_sound_status(tr('Audition failed: {error}', error=tr_error(exc)))

    def insert_sound(self):
        entry = self.selected_sound()
        if entry is None:
            return
        self.sound_audition.stop()
        try:
            verify_sound(entry)
            track = self.sound_track.currentData()
            mode = self.sound_position.currentData()
            start = (max((clip.end for clip in self.project.clips if clip.track == track), default=0) if mode == 'append'
                     else self.sound_start.value() if mode == 'frame' else self.timeline.playhead)
            name = entry.name_zh if get_locale() == 'zh-CN' else entry.name_en
            media = Media(uuid4().hex, str(entry.path), name, entry.duration, has_video=False, has_audio=True,
                          sound_provenance=SoundProvenance(entry.id, entry.origin, entry.license,
                              entry.source_sha256, entry.sha256, entry.sample_rate, entry.sample_count,
                              **{name: getattr(entry, name) for name in SOURCE_FIELDS}))
            clip = self.editor.add_sound_clip(media, track, start)
            self.changed(); self.select_clip(clip.id)
            self.show_sound_status(tr('Inserted at frame {frame}. Build preview to hear the mix.', frame=start))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, tr('Cannot insert sound'), tr_error(exc))

    def import_sound_dialog(self):
        if self.sound_job:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('Import local sound'), '', tr('Audio (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.aif *.aiff)'))
        if path:
            self.import_sound_path(path)

    def import_sound_path(self, path):
        if self.sound_job:
            return
        self.sound_audition.stop()
        root = self.sound_library_root
        def operation(cancel, progress):
            entry = import_sound(path, root, cancel)
            progress(1); return entry
        def success(entry):
            self.load_sound_catalog()
            self.sound_search.clear(); self.sound_category.setCurrentIndex(self.sound_category.findData('local'))
            for row in range(self.sound_list.count()):
                if self.sound_list.item(row).data(Qt.ItemDataRole.UserRole) == entry.id:
                    self.sound_list.setCurrentRow(row); break
            self.show_sound_status(tr('Imported a local WAV copy. Select Insert sound to add it to this project.'))
        self.start_job(tr('Importing sound…'), operation, success, 'sound')

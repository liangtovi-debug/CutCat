"""Studio Audio quick-polish controls and visual dB gain meter for the Audio inspector."""
from __future__ import annotations

import weakref

from PySide6.QtCore import QObject, QRectF, Qt, QSignalBlocker
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QListWidgetItem, QPushButton, QSizePolicy, QWidget,
)
from shiboken6 import isValid

from .i18n import locale_events, tr
from .i18n_widgets import QComboBox
from .ui_asset_gallery import AssetGallery, ITEM_ENABLED
from .ui_card_icons import tool_card_icon

_AUDIO_TOOL_SPECS = (
    ('normalize', 'Normalize', 'Normalize audio (−14 LUFS)…'),
    ('duck', 'Auto-duck', 'Auto-duck music under voice (−8 dB)'),
    ('beat', 'Beats', 'Detect music beats…'),
    ('silence', 'Silence', 'Remove silent pauses…'),
    ('gain_curve', 'Vol curve', 'Clip volume keyframes…'),
    ('separate', 'Separate', 'Separate source audio…'),
    ('loudness', 'Loudness', 'Analyze loudness & peaks…'),
    ('sound_lib', 'SFX lib', 'Browse local sound effects library'),
)

_GAIN_PILL_SPECS = (
    ('-12', -12.0, 'BGM Soft (−12 dB)'),
    ('-6', -6.0, 'Background (−6 dB)'),
    ('0 dB', 0.0, 'Dialogue Unity (0 dB)'),
    ('+3', 3.0, 'Voice Lift (+3 dB)'),
    ('+6', 6.0, 'Loud Punch (+6 dB)'),
)


class AudioGainMeterBar(QWidget):
    """Compact obsidian-lavender studio gain meter (-48 dB .. +24 dB)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._gain_db = 0.0
        self._muted = False
        self._has_audio = False
        self.setMinimumHeight(28)
        self.setMaximumHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_level(self, gain_db: float, *, muted: bool = False, has_audio: bool = True):
        self._gain_db = float(gain_db)
        self._muted = bool(muted)
        self._has_audio = bool(has_audio)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(QColor('#141222'))
        painter.setPen(QPen(QColor('#2c2845'), 1))
        painter.drawRoundedRect(rect, 6, 6)

        bar = rect.adjusted(6, 6, -6, -6)
        painter.setBrush(QColor('#1e1b30'))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(bar, 4, 4)

        if self._has_audio and not self._muted:
            # Map -48..+24 dB -> 0..1 (0 dB sits at 66.7%)
            norm = max(0.0, min(1.0, (self._gain_db + 48.0) / 72.0))
            fill_w = bar.width() * norm
            if fill_w > 1.5:
                fill = QRectF(bar.left(), bar.top(), fill_w, bar.height())
                grad = QLinearGradient(bar.topLeft(), bar.topRight())
                grad.setColorAt(0.0, QColor('#2ad4b6'))
                grad.setColorAt(0.62, QColor('#8b6dff'))
                grad.setColorAt(0.82, QColor('#f5b942'))
                grad.setColorAt(1.0, QColor('#ff5e7a'))
                painter.setBrush(grad)
                painter.drawRoundedRect(fill, 4, 4)

        # 0 dB unity tick mark
        zero_x = bar.left() + bar.width() * (48.0 / 72.0)
        painter.setPen(QPen(QColor(255, 255, 255, 140), 1))
        painter.drawLine(round(zero_x), round(bar.top()), round(zero_x), round(bar.bottom()))

        # Readout badge text
        if not self._has_audio:
            label = tr('No audio stream')
        elif self._muted:
            label = tr('Muted')
        else:
            zone = (
                tr('Hot') if self._gain_db > 6.0 else
                tr('Boost') if self._gain_db > 0.5 else
                tr('BGM') if self._gain_db <= -8.0 else
                tr('Unity')
            )
            sign = '+' if self._gain_db > 0 else ''
            label = f'{sign}{self._gain_db:.1f} dB · {zone}'
        painter.setPen(QColor('#f2f0fc'))
        font = painter.font()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(bar.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)


def _populate_audio_tools_gallery(window, *_):
    gallery = getattr(window, 'audio_tools_gallery', None)
    if gallery is None or not isValid(gallery):
        return
    prev_enabled = {
        str(gallery.item(i).data(Qt.ItemDataRole.UserRole) or ''): gallery.item(i).data(ITEM_ENABLED)
        for i in range(gallery.count())
    }
    gallery.clear()
    for key, label, tip in _AUDIO_TOOL_SPECS:
        item = QListWidgetItem(tool_card_icon(key), tr(label))
        item.setData(Qt.ItemDataRole.UserRole, key)
        item.setToolTip(tr(tip))
        if key in prev_enabled and prev_enabled[key] is not None:
            item.setData(ITEM_ENABLED, prev_enabled[key])
        gallery.addItem(item)
    gallery.reflow()
    for _text, db_val, tip in _GAIN_PILL_SPECS:
        pill = getattr(window, 'audio_gain_pills', {}).get(db_val)
        if pill is not None and isValid(pill):
            pill.setToolTip(tr(tip))


def _trigger_audio_tool(window, key: str):
    if key == 'normalize':
        window.normalize_selected_clip_loudness()
    elif key == 'duck':
        window.auto_duck_selected_music()
    elif key == 'beat':
        window.detect_beats_for_selected_clip()
    elif key == 'silence':
        window.remove_silence_selected_clip()
    elif key == 'gain_curve':
        from .ui_audio_gain import open_audio_gain
        open_audio_gain(window)
    elif key == 'separate':
        window.open_source_audio_separation()
    elif key == 'loudness':
        from .ui_audio_analysis import open_audio_analysis
        open_audio_analysis(window)
    elif key == 'sound_lib' and hasattr(window, 'sounds_panel'):
        window.side_tabs.setCurrentWidget(window.sounds_panel)


class _AudioToolsLocaleBridge(QObject):
    def __init__(self, window, parent):
        super().__init__(parent)
        self._wref = weakref.ref(window)

    def on_locale_changed(self, *_):
        w = self._wref()
        if w is not None and isValid(w):
            _populate_audio_tools_gallery(w)


def build_audio_polish_controls(window, aform):
    """Attach CapCut-style Studio Audio meter bar, visual tool cards, and quick gain/fade pills."""
    from PySide6.QtWidgets import QFormLayout
    aform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    window.audio_gain_meter = AudioGainMeterBar()
    aform.addRow(window.audio_gain_meter)

    window.audio_tools_gallery = AssetGallery('audioQuickTools', action=True, min_cell_w=66, max_rows=2, max_cols=4)
    window.audio_tools_gallery.setAccessibleName(tr('Audio quick tools'))
    _populate_audio_tools_gallery(window)
    window.audio_tools_gallery.actionTriggered.connect(lambda key: _trigger_audio_tool(window, key))
    bridge = _AudioToolsLocaleBridge(window, window.audio_tools_gallery)
    locale_events.changed.connect(bridge.on_locale_changed)
    aform.addRow(window.audio_tools_gallery)

    # Hidden legacy combo retained for programmatic/test callers; visually replaced by quick dB pills.
    window.audio_gain_preset = QComboBox()
    window.audio_gain_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    window.audio_gain_preset.setMinimumContentsLength(8)
    window.audio_gain_preset.addItem(tr('Quick gain preset…'), None)
    window.audio_gain_preset.addItem(tr('BGM Soft (−12 dB)'), -12.0)
    window.audio_gain_preset.addItem(tr('Background (−6 dB)'), -6.0)
    window.audio_gain_preset.addItem(tr('Dialogue Unity (0 dB)'), 0.0)
    window.audio_gain_preset.addItem(tr('Voice Lift (+3 dB)'), 3.0)
    window.audio_gain_preset.addItem(tr('Loud Punch (+6 dB)'), 6.0)
    window.audio_gain_preset.currentIndexChanged.connect(lambda *_: _apply_gain_preset(window))
    window.audio_gain_preset.hide()
    aform.addRow(window.audio_gain_preset)

    window.audio_voice_preset = QComboBox()
    window.audio_voice_preset.setAccessibleName(tr('Voice and audio processing preset'))
    window.audio_voice_preset.addItem(tr('Original audio · no preset'), '')
    from .audio_presets import AUDIO_PRESET_ORDER, AUDIO_PRESETS
    for key in AUDIO_PRESET_ORDER:
        window.audio_voice_preset.addItem(tr(AUDIO_PRESETS[key][0]), key)
    window.audio_voice_preset.currentIndexChanged.connect(lambda *_: window.apply_audio_preset())
    aform.addRow(tr('Voice effects'), window.audio_voice_preset)
    window.voice_stems_button = window._button(tr('Local voice processing…'), lambda: _voice_stems(window))
    window.voice_stems_button.setToolTip(tr('Use the source selection before gain and effects. Add WAV files to the audio library.'))
    aform.addRow(window.voice_stems_button)

    gain_row = QWidget()
    gl = QHBoxLayout(gain_row)
    gl.setContentsMargins(0, 0, 0, 0)
    gl.setSpacing(3)
    window.audio_gain_pills = {}
    for text, db_val, tip in _GAIN_PILL_SPECS:
        pill = QPushButton(text)
        pill.setObjectName('soundCatChip')
        pill.setCheckable(True)
        pill.setMinimumWidth(0)
        pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        pill.setCursor(Qt.CursorShape.PointingHandCursor)
        pill.setToolTip(tr(tip))
        pill.clicked.connect(lambda _checked=False, v=db_val: _apply_gain_value(window, v))
        gl.addWidget(pill, 1)
        window.audio_gain_pills[db_val] = pill
    aform.addRow(tr('Quick level'), gain_row)

    fade_row = QWidget()
    fl = QHBoxLayout(fade_row)
    fl.setContentsMargins(0, 0, 0, 0)
    fl.setSpacing(4)
    window.audio_fade_half_btn = QPushButton(tr('0.5s'))
    window.audio_fade_one_btn = QPushButton(tr('1.0s'))
    window.audio_fade_clear_btn = QPushButton(tr('Clear'))
    for btn, sec in (
        (window.audio_fade_half_btn, 0.5),
        (window.audio_fade_one_btn, 1.0),
        (window.audio_fade_clear_btn, 0.0),
    ):
        btn.setObjectName('soundCatChip')
        btn.setMinimumWidth(0)
        btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _checked=False, s=sec: window.apply_audio_fades_selected(s))
        fl.addWidget(btn, 1)
    aform.addRow(tr('Quick fades'), fade_row)

    # Hidden legacy smart buttons synced with audio_tools_gallery for test compatibility.
    smart_box = QWidget()
    grid = QGridLayout(smart_box)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(4)
    window.audio_normalize_btn = window._button(tr('Normalize −14'), window.normalize_selected_clip_loudness)
    window.audio_duck_btn = window._button(tr('Duck −8 dB'), window.auto_duck_selected_music)
    window.audio_beat_btn = window._button(tr('Detect beats'), window.detect_beats_for_selected_clip)
    window.audio_silence_btn = window._button(tr('Trim silences'), window.remove_silence_selected_clip)
    grid.addWidget(window.audio_normalize_btn, 0, 0)
    grid.addWidget(window.audio_duck_btn, 0, 1)
    grid.addWidget(window.audio_beat_btn, 1, 0)
    grid.addWidget(window.audio_silence_btn, 1, 1)
    smart_box.hide()
    aform.addRow(smart_box)


def _apply_gain_value(window, val: float):
    clip = window.selected_parameter_clip()
    if clip is None:
        return
    window.gain.setValue(float(val))


def _apply_gain_preset(window):
    val = window.audio_gain_preset.currentData()
    if val is None:
        return
    window.audio_gain_preset.blockSignals(True)
    window.audio_gain_preset.setCurrentIndex(0)
    window.audio_gain_preset.blockSignals(False)
    _apply_gain_value(window, float(val))


def _voice_stems(window):
    from copy import deepcopy
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    from .audio_media_import import AudioImportError
    from .local_voice_stems import process_clip_audio
    if window.jobs or window.closing:
        return
    clip = window.selected_parameter_clip()
    if not clip:
        return
    media = next((m for m in window.project.media if m.id == clip.media_id), None)
    if not media or not media.has_audio or not clip.source_audio_enabled or media.compound_id:
        return
    editor = window.editor
    revision = editor.revision
    fps = window.project.fps
    clip, media = deepcopy(clip), deepcopy(media)
    title = tr('Local voice processing…')
    choices = [tr('Mid / side stereo split · no model'), tr('Demucs · vocals and accompaniment'),
               tr('RNNoise · speech denoise')]
    label, ok = QInputDialog.getItem(window, title,
        tr('Process up to ten minutes of source audio into new WAV files. The timeline stays unchanged.'),
        choices, 0, False)
    if not ok:
        return
    mode = ('mid_side', 'demucs', 'rnnoise')[choices.index(label)]
    model = executable = None
    if mode == 'demucs':
        executable, _ = QFileDialog.getOpenFileName(window, tr('Choose a trusted local Demucs executable'))
        if not executable:
            return
        model, _ = QFileDialog.getOpenFileName(window, tr('Choose a trusted Demucs checkpoint'), '', 'Demucs (*.th)')
        if not model:
            return
        if QMessageBox.question(window, title, tr('Run the selected application with this checkpoint and the extracted audio? Use only trusted executables and weights.'),
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
    elif mode == 'rnnoise':
        model, _ = QFileDialog.getOpenFileName(window, tr('Choose a local RNNoise model'), '', 'RNNoise (*.rnnn)')
        if not model:
            return
    if window.closing or window.jobs or window.editor is not editor or editor.revision != revision:
        return
    cache = window._audio_import_cache_dir()
    labels = {'mid':tr('Mid channel'), 'side':tr('Side channel'), 'vocals':tr('Vocals'),
              'instrumental':tr('Accompaniment'), 'denoised':tr('Denoised speech')}
    def operation(cancel, progress):
        try:
            results = process_clip_audio(media, clip, fps, cache, mode, model=model,
                                         executable=executable, cancel=cancel, progress=progress)
        except AudioImportError as error:
            return [], [tr(str(error))]
        for item in results:
            base, _, key = item.name.rpartition(' · ')
            item.name = f'{base} · {labels[key]}'
        return results, []
    window._start_media_import(operation, audio=True)


def apply_audio_preset(window):
    """Apply the selected preset (including clearing it) to one emitting source."""
    selection = window.audio_voice_preset
    clip = window.selected_parameter_clip()
    if window.loading_controls or clip is None or selection.currentIndex() < 0:
        return
    media = next((m for m in window.project.media if m.id == clip.media_id), None)
    if not media or not media.has_audio or not clip.source_audio_enabled:
        return
    key = selection.currentData()
    if key == clip.audio_preset:
        return
    result = window.edit(lambda: window.editor.update_clip(clip.id, audio_preset=key))
    if result is not None:
        window.statusBar().showMessage(tr('Applied audio preset: {name}.', name=selection.currentText()), 5000)


def refresh_audio_polish_controls(window, clip, media):
    if not hasattr(window, 'audio_gain_meter'):
        return
    has_audio = bool(clip is not None and media is not None and media.has_audio and clip.source_audio_enabled)
    is_audio_track = bool(clip is not None and window.project.is_audio_track(clip.track))
    muted = bool(clip is not None and window.project.clip_manually_muted(clip))
    gain_db = float(clip.gain_db) if clip is not None else 0.0
    if hasattr(window, 'audio_voice_preset'):
        choice = window.audio_voice_preset
        with QSignalBlocker(choice):
            choice.setCurrentIndex(max(0, choice.findData(clip.audio_preset if has_audio else '')))
        choice.setEnabled(has_audio and not window.project.is_track_edit_locked(clip.track))
        window.voice_stems_button.setEnabled(has_audio and not media.compound_id and not window.jobs)
    window.audio_gain_meter.set_level(gain_db, muted=muted, has_audio=has_audio)
    for btn in (window.audio_gain_preset, window.audio_fade_half_btn,
                window.audio_fade_one_btn, window.audio_fade_clear_btn,
                window.audio_normalize_btn, window.audio_beat_btn, window.audio_silence_btn):
        btn.setEnabled(has_audio)
    window.audio_duck_btn.setEnabled(has_audio and is_audio_track)
    for db_val, pill in getattr(window, 'audio_gain_pills', {}).items():
        pill.setEnabled(has_audio)
        pill.blockSignals(True)
        pill.setChecked(has_audio and not muted and abs(gain_db - db_val) < 0.05)
        pill.blockSignals(False)
    gallery = getattr(window, 'audio_tools_gallery', None)
    if gallery is not None:
        can_curve = bool(hasattr(window, 'audio_gain_button') and window.audio_gain_button.isEnabled())
        can_sep = bool(hasattr(window, 'separate_source_audio_button') and window.separate_source_audio_button.isEnabled())
        states = {
            'normalize': has_audio,
            'duck': has_audio and is_audio_track,
            'beat': has_audio,
            'silence': has_audio,
            'gain_curve': can_curve,
            'separate': can_sep,
            'loudness': bool(window.project.clips),
            'sound_lib': True,
        }
        for i in range(gallery.count()):
            item = gallery.item(i)
            key = str(item.data(Qt.ItemDataRole.UserRole) or '')
            item.setData(ITEM_ENABLED, states.get(key, True))
        gallery.viewport().update()

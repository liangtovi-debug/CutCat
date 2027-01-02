"""Studio Audio quick-polish controls and visual dB gain meter for the Audio inspector."""
from __future__ import annotations

import weakref

from PySide6.QtCore import QObject, QRectF, Qt, QSignalBlocker
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QListWidgetItem, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)
from shiboken6 import isValid

from .color_widgets import ResolveSliderBar
from .i18n import locale_events, tr
from .i18n_widgets import QComboBox, QLabel
from .ui_asset_gallery import AssetGallery, ITEM_ENABLED
from .ui_card_icons import tool_card_icon
from .ui_studio_widgets import CollapsibleDrawer, SmartAudioCard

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
    ('-12dB', -12.0, 'BGM Soft (−12 dB)'),
    ('-6dB', -6.0, 'Background (−6 dB)'),
    ('0dB', 0.0, 'Dialogue Unity (0 dB)'),
    ('+3dB', 3.0, 'Voice Lift (+3 dB)'),
)

_SMART_AUDIO_CARD_SPECS = (
    ('silence', 'Remove Silence', 'Auto-trim pauses'),
    ('normalize', 'Loudness Norm', '−14 LUFS target'),
    ('duck', 'Auto-Ducking', '−8 dB under voice'),
    ('beat', 'Beat Detection', 'Mark rhythm beats'),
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

        bar = rect.adjusted(5, 4, -5, -4)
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

        # Readout badge text centered inside full widget rect so it never clips vertically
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
        painter.drawText(rect.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)


def _populate_audio_tools_gallery(window, *_):
    gallery = getattr(window, 'audio_tools_gallery', None)
    if gallery is not None and isValid(gallery):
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
    if hasattr(window, 'audio_mute_pill') and isValid(window.audio_mute_pill):
        window.audio_mute_pill.setText(tr('Mute'))
    for key, title_k, sub_k in _SMART_AUDIO_CARD_SPECS:
        card = getattr(window, 'smart_audio_cards', {}).get(key)
        if card is not None and isValid(card):
            card.set_card_labels(tr(title_k), tr(sub_k))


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
        window.open_asset_panel(window.sounds_panel)


class _AudioToolsLocaleBridge(QObject):
    def __init__(self, window, parent):
        super().__init__(parent)
        self._wref = weakref.ref(window)

    def on_locale_changed(self, *_):
        w = self._wref()
        if w is not None and isValid(w):
            _populate_audio_tools_gallery(w)


def build_audio_polish_controls(window, aform):
    """Studio 2.2 Screen B Audio Inspector:
    Volume & Gain pills + slider | Fade In & Out sliders | 2x2 Smart Audio Cards | Voice & Advanced Drawer.
    """
    from PySide6.QtWidgets import QFormLayout
    aform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

    def _section_label(text_key: str) -> QLabel:
        lbl = QLabel(tr(text_key))
        lbl.setStyleSheet('color: #9DA4BC; font-size: 8.5pt; font-weight: 600; padding-top: 4px;')
        return lbl

    # ── 1. Volume & Gain (Screen B: [Mute | -12dB | -6dB | 0dB | +3dB] + sleek slider + meter) ──
    aform.addRow(_section_label('Volume & Gain'))
    gain_row = QWidget()
    gl = QHBoxLayout(gain_row)
    gl.setContentsMargins(0, 0, 0, 0)
    gl.setSpacing(3)
    window.audio_mute_pill = QPushButton(tr('Mute'))
    window.audio_mute_pill.setObjectName('soundCatChip')
    window.audio_mute_pill.setCheckable(True)
    window.audio_mute_pill.setMinimumWidth(0)
    window.audio_mute_pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    window.audio_mute_pill.setCursor(Qt.CursorShape.PointingHandCursor)
    window.audio_mute_pill.clicked.connect(lambda checked=False: window.mute.setChecked(bool(checked)))
    gl.addWidget(window.audio_mute_pill, 1)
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
    aform.addRow(gain_row)

    gain_sl_row = QWidget()
    gsl = QHBoxLayout(gain_sl_row); gsl.setContentsMargins(0, 1, 0, 1); gsl.setSpacing(6)
    window.audio_gain_slider = ResolveSliderBar(-36.0, 18.0, 0.0, step=0.5, accent='#7C5CFF')
    window.audio_gain_slider.setAccessibleName(tr('Gain'))
    window.audio_gain_readout = QLabel('0.0 dB')
    window.audio_gain_readout.setFixedWidth(54)
    window.audio_gain_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.audio_gain_readout.setStyleSheet(
        'background: #161922; border: 1px solid #232836; border-radius: 5px;'
        ' color: #D8DDF0; font-size: 8pt; padding: 1px 3px;'
    )
    window.audio_gain_slider.previewed.connect(
        lambda v: window.audio_gain_readout.setText(f'{v:+.1f} dB' if v > 0 else f'{v:.1f} dB')
    )
    window.audio_gain_slider.committed.connect(lambda v: _apply_gain_value(window, float(v)))
    gsl.addWidget(window.audio_gain_slider, 1)
    gsl.addWidget(window.audio_gain_readout)
    aform.addRow(gain_sl_row)

    window.audio_gain_meter = AudioGainMeterBar()
    window.audio_gain_meter.setMinimumHeight(24)
    window.audio_gain_meter.setMaximumHeight(26)
    aform.addRow(window.audio_gain_meter)

    # ── 2. Fade In & Out (Screen B: single-line Fade In & Fade Out sliders with 0.0s readout) ──
    aform.addRow(_section_label('Fade In & Out'))

    def _make_fade_row(label_key: str, is_in: bool):
        row_w = QWidget()
        rh = QHBoxLayout(row_w); rh.setContentsMargins(0, 1, 0, 1); rh.setSpacing(6)
        lbl = QLabel(tr(label_key))
        lbl.setFixedWidth(44)
        lbl.setStyleSheet('color: #A4ACC4; font-size: 8.5pt;')
        sl = ResolveSliderBar(0.0, 5.0, 0.0, step=0.1, accent='#7C5CFF')
        sl.setAccessibleName(tr(label_key))
        val = QLabel('0.0s')
        val.setFixedWidth(44)
        val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        val.setStyleSheet(
            'background: #161922; border: 1px solid #232836; border-radius: 5px;'
            ' color: #D8DDF0; font-size: 8pt; padding: 1px 2px;'
        )
        sl.previewed.connect(lambda v, vl=val: vl.setText(f'{v:.1f}s'))
        def _commit(v, fade_in_flag=is_in):
            fps = float(window.project.fps) if hasattr(window, 'project') else 30.0
            frames = max(0, int(round(float(v) * fps)))
            spin = window.fade_in if fade_in_flag else window.fade_out
            spin.setValue(frames)
        sl.committed.connect(_commit)
        rh.addWidget(lbl)
        rh.addWidget(sl, 1)
        rh.addWidget(val)
        return row_w, sl, val

    fi_row, window.audio_fade_in_slider, window.audio_fade_in_readout = _make_fade_row('Fade in', True)
    fo_row, window.audio_fade_out_slider, window.audio_fade_out_readout = _make_fade_row('Fade out', False)
    aform.addRow(fi_row)
    aform.addRow(fo_row)

    # ── 2b. Audio Playback Speed (0.25× – 4.0× pitch-preserved fast/slow-mo) ──
    aform.addRow(_section_label('Audio Speed · Fast / Slow'))
    window.audio_speed_pills = {}
    for row_specs in (
        (('0.5×', '0.5'), ('0.75×', '0.75'), ('1.0×', '1'), ('1.25×', '1.25')),
        (('1.5×', '1.5'), ('2.0×', '2'), ('3.0×', '3'), ('4.0×', '4')),
    ):
        sp_row = QWidget()
        spl = QHBoxLayout(sp_row)
        spl.setContentsMargins(0, 0, 0, 0)
        spl.setSpacing(3)
        for lbl_txt, rate_str in row_specs:
            pill = QPushButton(lbl_txt)
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.setToolTip(tr('Set audio clip playback speed to {rate}× (pitch-preserved)', rate=rate_str))
            pill.clicked.connect(lambda _checked=False, r=rate_str: _apply_audio_speed_value(window, r))
            spl.addWidget(pill, 1)
            window.audio_speed_pills[rate_str] = pill
        aform.addRow(sp_row)

    speed_sl_row = QWidget()
    ssl = QHBoxLayout(speed_sl_row); ssl.setContentsMargins(0, 1, 0, 1); ssl.setSpacing(6)
    window.audio_speed_slider = ResolveSliderBar(0.25, 4.0, 1.0, step=0.05, accent='#2DD4BF')
    window.audio_speed_slider.setAccessibleName(tr('Audio playback speed'))
    window.audio_speed_readout = QLabel('1.00×')
    window.audio_speed_readout.setFixedWidth(54)
    window.audio_speed_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.audio_speed_readout.setStyleSheet(
        'background: #161922; border: 1px solid #232836; border-radius: 5px;'
        ' color: #D8DDF0; font-size: 8pt; padding: 1px 3px;'
    )
    window.audio_speed_slider.previewed.connect(
        lambda v: window.audio_speed_readout.setText(f'{float(v):.2f}×')
    )
    window.audio_speed_slider.committed.connect(
        lambda v: _apply_audio_speed_value(window, f'{float(v):.2f}')
    )
    window.audio_speed_ramp_btn = window._button(tr('Curve…'), window.open_speed_ramp_dialog)
    window.audio_speed_ramp_btn.setObjectName('soundCatChip')
    window.audio_speed_ramp_btn.setFixedWidth(54)
    window.audio_speed_ramp_btn.setToolTip(tr('Speed Ramp Curve…'))
    ssl.addWidget(window.audio_speed_slider, 1)
    ssl.addWidget(window.audio_speed_readout)
    ssl.addWidget(window.audio_speed_ramp_btn)
    aform.addRow(speed_sl_row)

    # ── 3. Smart Audio 2x2 Action Cards (Screen B exact layout!) ──
    aform.addRow(_section_label('Smart Audio'))
    cards_box = QWidget()
    cgrid = QGridLayout(cards_box)
    cgrid.setContentsMargins(0, 2, 0, 2)
    cgrid.setSpacing(6)
    window.smart_audio_cards = {}
    for idx, (key, title_k, sub_k) in enumerate(_SMART_AUDIO_CARD_SPECS):
        card = SmartAudioCard(tr(title_k), tr(sub_k), tool_card_icon(key), checkable=(key == 'duck'))
        card.clicked.connect(lambda _=False, k=key: _trigger_audio_tool(window, k))
        cgrid.addWidget(card, idx // 2, idx % 2)
        window.smart_audio_cards[key] = card
    aform.addRow(cards_box)

    # ── 4. Voice & Advanced Audio (Voice preset + Separation + Gain Curve + Loudness) ──
    aform.addRow(_section_label('Voice & Advanced Audio'))
    window.audio_voice_preset = QComboBox()
    window.audio_voice_preset.setAccessibleName(tr('Voice and audio processing preset'))
    window.audio_voice_preset.addItem(tr('Original audio · no preset'), '')
    from .audio_presets import AUDIO_PRESET_ORDER, AUDIO_PRESETS
    for key in AUDIO_PRESET_ORDER:
        window.audio_voice_preset.addItem(tr(AUDIO_PRESETS[key][0]), key)
    window.audio_voice_preset.currentIndexChanged.connect(lambda *_: window.apply_audio_preset())
    aform.addRow(window.audio_voice_preset)

    adv_btn_row = QWidget()
    ab = QHBoxLayout(adv_btn_row); ab.setContentsMargins(0, 0, 0, 0); ab.setSpacing(4)
    window.voice_stems_button = window._button(tr('Split or denoise…'), lambda: _voice_stems(window))
    window.voice_stems_button.setObjectName('soundCatChip')
    window.voice_stems_button.setMinimumWidth(0)
    window.voice_stems_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    window.voice_stems_button.setToolTip(tr(
        'Split the center band or stereo channels, reduce noise or choose a local model. '
        'Add WAVs to the library without changing the timeline.'))
    sep_chip = window._button(tr('Separate'), lambda: _trigger_audio_tool(window, 'separate'))
    sep_chip.setObjectName('soundCatChip')
    sep_chip.setMinimumWidth(0)
    sep_chip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    curve_chip = window._button(tr('Vol curve'), lambda: _trigger_audio_tool(window, 'gain_curve'))
    curve_chip.setObjectName('soundCatChip')
    curve_chip.setMinimumWidth(0)
    curve_chip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    aform.addRow(window.voice_stems_button)
    window.audio_fx_rack_button = window._button(tr('Pro DSP Rack (FFT EQ / Reverb)…'), window.open_audio_fx_rack_dialog)
    window.audio_fx_rack_button.setObjectName('soundCatChip')
    window.audio_fx_rack_button.setMinimumWidth(0)
    window.audio_fx_rack_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    window.audio_fx_rack_button.setToolTip(tr('Open 5-band Parametric EQ with live FFT spectrum, De-Esser, Noise Gate, Reverb, Voice FX, and external VST3/CLAP/AU scanner.'))
    aform.addRow(window.audio_fx_rack_button)
    ab.addWidget(sep_chip, 1)
    ab.addWidget(curve_chip, 1)
    aform.addRow(adv_btn_row)

    # ── 5. Inline Track Mixer Drawer (AI Denoise / 3-Band EQ / Compressor + Full Mixer) ──
    window.audio_mixer_drawer = CollapsibleDrawer(tr('Track Mixer · Denoise / EQ / Comp'), expanded=False)
    mix_v = window.audio_mixer_drawer.body_layout
    window.audio_strip_sliders = {}
    window.audio_strip_readouts = {}
    for field_key, lbl_key, lo, hi, neut, step, suffix, accent in (
        ('denoise_db', 'Speech denoise', 0.0, 24.0, 0.0, 1.0, ' dB', '#2DD4BF'),
        ('bass_db', 'Bass · 100 Hz', -12.0, 12.0, 0.0, 0.5, ' dB', '#7C5CFF'),
        ('mid_db', 'Mid · 1 kHz', -12.0, 12.0, 0.0, 0.5, ' dB', '#7C5CFF'),
        ('treble_db', 'Treble · 8 kHz', -12.0, 12.0, 0.0, 0.5, ' dB', '#7C5CFF'),
        ('ratio', 'Compressor', 1.0, 8.0, 1.0, 0.5, ':1', '#F59E0B'),
    ):
        r_w = QWidget()
        rh = QHBoxLayout(r_w); rh.setContentsMargins(0, 0, 0, 0); rh.setSpacing(5)
        l_n = QLabel(tr(lbl_key)); l_n.setFixedWidth(74); l_n.setStyleSheet('color: #A4ACC4; font-size: 8pt;')
        sl = ResolveSliderBar(lo, hi, neut, step=step, accent=accent)
        sl.setAccessibleName(tr(lbl_key))
        val = QLabel(f'{neut:.1f}{suffix}')
        val.setFixedWidth(48)
        val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        val.setStyleSheet('background: #161922; border: 1px solid #232836; border-radius: 5px; color: #D8DDF0; font-size: 7.5pt; padding: 1px 2px;')
        sl.previewed.connect(lambda v, vl=val, suf=suffix: vl.setText(f'{v:+.1f}{suf}' if (v > 0 and suf == ' dB' and lo < 0) else f'{v:.1f}{suf}'))
        sl.committed.connect(lambda v, fk=field_key: _commit_inline_strip_field(window, fk, float(v)))
        rh.addWidget(l_n); rh.addWidget(sl, 1); rh.addWidget(val)
        mix_v.addWidget(r_w)
        window.audio_strip_sliders[field_key] = sl
        window.audio_strip_readouts[field_key] = (val, suffix, lo)
    mix_btns = QHBoxLayout(); mix_btns.setContentsMargins(0, 2, 0, 0); mix_btns.setSpacing(4)
    from .ui_mixer import open_mixer
    window.audio_open_mixer_btn = window._button(tr('Full Mixer…'), lambda: open_mixer(window))
    window.audio_reset_strip_btn = window._button(tr('Reset Strip'), lambda: _reset_inline_strip(window))
    for b in (window.audio_open_mixer_btn, window.audio_reset_strip_btn):
        b.setObjectName('soundCatChip')
        b.setMinimumWidth(0)
        b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    mix_btns.addWidget(window.audio_open_mixer_btn, 1)
    mix_btns.addWidget(window.audio_reset_strip_btn, 1)
    mix_v.addLayout(mix_btns)
    aform.addRow(window.audio_mixer_drawer)

    extra_audio_row = QWidget()
    eal = QHBoxLayout(extra_audio_row); eal.setContentsMargins(0, 1, 0, 1); eal.setSpacing(4)
    window.audio_crossfade_btn = window._button(tr('Crossfade'), window.add_audio_crossfade_ui)
    window.audio_crossfade_btn.setToolTip(tr('Add smooth equal-power audio crossfade across an adjacent cut'))
    window.audio_voiceover_btn = window._button(tr('Voiceover…'), window.open_voiceover_ui)
    window.audio_voiceover_btn.setToolTip(tr('Record microphone voiceover directly onto an audio track'))
    for b in (window.audio_crossfade_btn, window.audio_voiceover_btn):
        b.setObjectName('soundCatChip')
        b.setMinimumWidth(0)
        b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    eal.addWidget(window.audio_crossfade_btn, 1)
    eal.addWidget(window.audio_voiceover_btn, 1)
    aform.addRow(extra_audio_row)

    # Hidden legacy widgets retained & synced for programmatic/test callers
    window.audio_tools_gallery = AssetGallery('audioQuickTools', action=True, min_cell_w=66, max_rows=2, max_cols=4)
    window.audio_tools_gallery.setAccessibleName(tr('Audio quick tools'))
    _populate_audio_tools_gallery(window)
    window.audio_tools_gallery.actionTriggered.connect(lambda key: _trigger_audio_tool(window, key))
    bridge = _AudioToolsLocaleBridge(window, window.audio_tools_gallery)
    locale_events.changed.connect(bridge.on_locale_changed)
    window.audio_tools_gallery.hide()
    aform.addRow(window.audio_tools_gallery)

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

    fade_row = QWidget()
    fl = QHBoxLayout(fade_row); fl.setContentsMargins(0, 0, 0, 0); fl.setSpacing(4)
    window.audio_fade_half_btn = QPushButton(tr('0.5s'))
    window.audio_fade_one_btn = QPushButton(tr('1.0s'))
    window.audio_fade_clear_btn = QPushButton(tr('Clear'))
    for btn, sec in (
        (window.audio_fade_half_btn, 0.5),
        (window.audio_fade_one_btn, 1.0),
        (window.audio_fade_clear_btn, 0.0),
    ):
        btn.setObjectName('soundCatChip')
        btn.clicked.connect(lambda _checked=False, s=sec: window.apply_audio_fades_selected(s))
        fl.addWidget(btn, 1)
    fade_row.hide()
    aform.addRow(fade_row)

    smart_box = QWidget()
    grid = QGridLayout(smart_box); grid.setContentsMargins(0, 0, 0, 0); grid.setSpacing(4)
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

    # Direct consolidated quick-access to Real-Time Track Audio DSP & Submix Bus (plays live & renders on export)
    window.audio_realtime_dsp_btn = QPushButton(tr('Real-Time Track DSP & Submix Bus…'))
    window.audio_realtime_dsp_btn.setObjectName('soundCatChip')
    window.audio_realtime_dsp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    window.audio_realtime_dsp_btn.setToolTip(tr('Open Real-Time 48 kHz Track EQ / Gate / Compressor / Reverb Send Bus (applies to scrub, playback & export)'))
    window.audio_realtime_dsp_btn.clicked.connect(lambda: window.open_pro_studio_hub_dialog(2))
    aform.addRow(window.audio_realtime_dsp_btn)


def _commit_inline_strip_field(window, field_name: str, value: float):
    from dataclasses import replace
    from .audio_bus import DEFAULT_STRIP, track_key
    clip = window.selected_parameter_clip()
    if clip is None or window.project.is_track_edit_locked(clip.track):
        return
    key = track_key(clip.track)
    strips = dict(window.project.audio_strips)
    cur = strips.get(key, DEFAULT_STRIP)
    updated = replace(cur, **{field_name: float(value)})
    if updated == cur:
        return
    if updated == DEFAULT_STRIP:
        strips.pop(key, None)
    else:
        strips[key] = updated
    window.edit(lambda: window.editor.set_mixer_gains(window.project.master_gain_db, {}, strips=strips))


def _reset_inline_strip(window):
    from .audio_bus import track_key
    clip = window.selected_parameter_clip()
    if clip is None or window.project.is_track_edit_locked(clip.track):
        return
    key = track_key(clip.track)
    if key not in window.project.audio_strips:
        return
    strips = dict(window.project.audio_strips)
    strips.pop(key, None)
    window.edit(lambda: window.editor.set_mixer_gains(window.project.master_gain_db, {}, strips=strips))


def _apply_gain_value(window, val: float):
    clip = window.selected_parameter_clip()
    if clip is None:
        return
    window.gain.setValue(float(val))


def _apply_audio_speed_value(window, rate_text: str):
    from fractions import Fraction
    from .timing import parse_speed
    clip = window.selected_parameter_clip()
    if clip is None or window.project.is_track_edit_locked(clip.track):
        return
    try:
        rate = parse_speed(str(rate_text).strip())
    except ValueError:
        try:
            rate = parse_speed(Fraction(str(round(float(rate_text), 3))).limit_denominator(100))
        except Exception:
            return
    if rate != clip.speed:
        window.edit(lambda: window.editor.set_clip_speed(clip.id, rate))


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
    from .local_voice_stems import local_stamp, process_clip_audio

    if window.jobs or window.closing or window.active_selection_type != 'clip':
        return
    clip = window.selected_parameter_clip()
    project = window.project
    if not clip or project.is_track_edit_locked(clip.track):
        return
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if not media or not media.has_audio or not clip.source_audio_enabled or media.compound_id:
        return
    context = window._tracking_context(), window.selection_generation
    fps = project.fps
    clip, media = deepcopy(clip), deepcopy(media)
    title = tr('Split or denoise audio')
    try:
        source_stamp = local_stamp(media.path)
    except AudioImportError as error:
        QMessageBox.warning(window, title, tr(str(error)))
        return

    def current():
        if (window.closing or not window._preview_tab_is_current() or window.project is not project
                or (window._tracking_context(), window.selection_generation) != context
                or window.active_selection_type != 'clip' or project.fps != fps
                or project.is_track_edit_locked(clip.track) or window.selected_parameter_clip() != clip
                or next((m for m in project.media if m.id == media.id), None) != media):
            return False
        try:
            source_stamp.check()
            return local_stamp(media.path).path == source_stamp.path
        except AudioImportError:
            return False

    choices = {
        tr('Center band + residual · spectral estimate, no model'): 'spectral_vocal',
        tr('FFT noise reduction · no model'): 'fft_denoise',
        tr('Mid / Side · stereo sum and difference, no model'): 'mid_side',
        tr('Demucs · estimate vocals and backing with a local model'): 'demucs',
        tr('RNNoise · reduce speech noise with a local model'): 'rnnoise',
    }
    label, ok = QInputDialog.getItem(window, title, tr(
        'Use the first audio stream at clip speed, before gain and effects.\n'
        'Up to 10 minutes. Add stereo 48 kHz WAVs to the library only.\n\n'
        'Center band and Mid / Side do not isolate vocals.\n'
        'They also pick up other sounds in the center.\n'
        'Stems can exceed 0 dBFS. Check gain before mixing.\n\n'
        'Demucs and RNNoise require trusted local files.'),
        list(choices), 0, False)
    if not ok or label not in choices:
        return
    mode = choices[label]
    model = executable = model_stamp = executable_stamp = None
    prompt = None
    try:
        if mode == 'demucs':
            executable, _ = QFileDialog.getOpenFileName(window, tr('Choose a trusted local Demucs executable'))
            if not executable:
                return
            executable_stamp = local_stamp(executable)
            model, _ = QFileDialog.getOpenFileName(window, tr('Choose a trusted Demucs checkpoint'), '', 'Demucs (*.th)')
            if not model:
                return
            model_stamp = local_stamp(model)
            prompt = tr('Run Demucs with this model and extracted audio? Only use a trusted program and trusted '
                        'weights. Both can run code. CutCat cannot prevent a third-party program from using the network.')
        elif mode == 'rnnoise':
            model, _ = QFileDialog.getOpenFileName(window, tr('Choose a local RNNoise model'), '', 'RNNoise (*.rnnn)')
            if not model:
                return
            model_stamp = local_stamp(model)
            prompt = tr('Load the selected RNNoise model in FFmpeg? Only use a trusted model. '
                        'CutCat has not verified its origin.')
        if prompt is not None:
            if QMessageBox.question(window, title, prompt, QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) != QMessageBox.Yes:
                return
            model_stamp.check()
            if executable_stamp is not None:
                executable_stamp.check()
    except AudioImportError as error:
        QMessageBox.warning(window, title, tr(str(error)))
        return
    if window.closing or window.jobs:
        return
    if not current():
        QMessageBox.warning(window, title, tr('Audio import discarded because the selection or project changed.'))
        return
    cache = window._audio_import_cache_dir()
    # Match the complete, ordered backend contract before adding any files.
    # Media names may themselves contain the separator.
    outputs = {
        'mid_side': (('mid', tr('Mid channel')), ('side', tr('Side channel'))),
        'spectral_vocal': (('center_band', tr('Center band (estimate)')), ('residual', tr('Residual'))),
        'demucs': (('vocals', tr('Demucs vocal estimate')), ('instrumental', tr('Demucs backing estimate'))),
        'rnnoise': (('denoised', tr('RNNoise denoised audio')),),
        'fft_denoise': (('denoised', tr('FFT denoised audio')),),
    }[mode]

    def operation(cancel, progress):
        try:
            results = process_clip_audio(
                media, clip, fps, cache, mode, model=model, executable=executable, cancel=cancel,
                progress=progress, source_stamp=source_stamp, model_stamp=model_stamp,
                executable_stamp=executable_stamp)
        except AudioImportError as error:
            return [], [tr(str(error))]
        if (len(results) != len(outputs) or
                any(not item.name.endswith(f' · {role}') for item, (role, _) in zip(results, outputs))):
            return [], [tr('Local audio processing returned incomplete stems.')]
        for item, (_, name) in zip(results, outputs, strict=True):
            item.name = f"{item.name.rpartition(' · ')[0]} · {name}"
        return results, []

    window._start_media_import(operation, audio=True, accept_if=current, require_all=True)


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
        window.voice_stems_button.setEnabled(
            has_audio and not media.compound_id and not window.jobs and window.active_selection_type == 'clip'
            and not window.project.is_track_edit_locked(clip.track))
    window.audio_gain_meter.set_level(gain_db, muted=muted, has_audio=has_audio)
    if hasattr(window, 'audio_mute_pill'):
        window.audio_mute_pill.setEnabled(has_audio)
        window.audio_mute_pill.blockSignals(True)
        window.audio_mute_pill.setChecked(has_audio and muted)
        window.audio_mute_pill.blockSignals(False)
    if hasattr(window, 'audio_gain_slider'):
        window.audio_gain_slider.setEnabled(has_audio)
        window.audio_gain_slider.set_value(max(-36.0, min(18.0, gain_db)))
        window.audio_gain_readout.setText(tr('Muted') if muted else (f'{gain_db:+.1f} dB' if gain_db > 0 else f'{gain_db:.1f} dB'))
    if hasattr(window, 'audio_fade_in_slider'):
        fps = max(1.0, float(window.project.fps))
        fi_sec = (float(clip.fade_in) / fps) if clip is not None else 0.0
        fo_sec = (float(clip.fade_out) / fps) if clip is not None else 0.0
        window.audio_fade_in_slider.setEnabled(has_audio)
        window.audio_fade_in_slider.set_value(min(5.0, fi_sec))
        window.audio_fade_in_readout.setText(f'{fi_sec:.1f}s')
        window.audio_fade_out_slider.setEnabled(has_audio)
        window.audio_fade_out_slider.set_value(min(5.0, fo_sec))
        window.audio_fade_out_readout.setText(f'{fo_sec:.1f}s')
    if hasattr(window, 'audio_speed_slider'):
        speed_editable = bool(has_audio and clip is not None and not window.project.is_track_edit_locked(clip.track))
        spd_val = float(clip.speed) if clip is not None else 1.0
        window.audio_speed_slider.setEnabled(speed_editable)
        window.audio_speed_slider.set_value(max(0.25, min(4.0, spd_val)))
        window.audio_speed_readout.setText(f'{spd_val:.2f}×')
        if hasattr(window, 'audio_speed_ramp_btn'):
            window.audio_speed_ramp_btn.setEnabled(speed_editable)
        for rate_str, pill in getattr(window, 'audio_speed_pills', {}).items():
            pill.setEnabled(speed_editable)
            pill.blockSignals(True)
            pill.setChecked(speed_editable and abs(spd_val - float(rate_str)) < 0.01)
            pill.blockSignals(False)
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
    cards = getattr(window, 'smart_audio_cards', {})
    if cards:
        cards['silence'].setEnabled(has_audio)
        cards['normalize'].setEnabled(has_audio)
        cards['duck'].setEnabled(has_audio and is_audio_track)
        cards['duck'].blockSignals(True)
        cards['duck'].setChecked(bool(clip is not None and is_audio_track and getattr(clip, 'gain_keyframes', ())))
        cards['duck'].blockSignals(False)
        cards['beat'].setEnabled(has_audio)
    if hasattr(window, 'audio_strip_sliders'):
        from .audio_bus import DEFAULT_STRIP, track_key
        strip_editable = bool(has_audio and clip is not None and not window.project.is_track_edit_locked(clip.track))
        strip = window.project.audio_strips.get(track_key(clip.track), DEFAULT_STRIP) if clip is not None else DEFAULT_STRIP
        for fk, sl in window.audio_strip_sliders.items():
            v = float(getattr(strip, fk, 0.0))
            sl.setEnabled(strip_editable)
            sl.set_value(v)
            lbl_w, suf, lo = window.audio_strip_readouts[fk]
            lbl_w.setText(f'{v:+.1f}{suf}' if (v > 0 and suf == ' dB' and lo < 0) else f'{v:.1f}{suf}')
        if hasattr(window, 'audio_reset_strip_btn'):
            window.audio_reset_strip_btn.setEnabled(strip_editable and clip is not None and track_key(clip.track) in window.project.audio_strips)
    if hasattr(window, 'audio_realtime_dsp_btn'):
        track_dsp_map = getattr(window.project, 'track_audio_dsp', None) or {}
        dsp_on = bool(clip is not None and clip.track in track_dsp_map)
        window.audio_realtime_dsp_btn.setText(
            tr('● Track DSP Active (Live + Export)…') if dsp_on else tr('Real-Time Track DSP & Submix Bus…')
        )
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

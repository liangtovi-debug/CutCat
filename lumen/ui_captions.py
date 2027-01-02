"""Caption editing and opt-in, offline transcription controls for the Qt window."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, is_dataclass, replace
from fractions import Fraction
import json
from pathlib import Path
import re
from threading import Event
import unicodedata
from uuid import uuid4

from PySide6.QtCore import Qt, QSettings, QUrl, QRect, QRectF, QEvent, QTimer, Signal
from PySide6.QtGui import (
    QColor, QFont, QKeySequence, QLinearGradient, QPainter, QPainterPath,
    QPen, QShortcut,
)
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
    QColorDialog, QListWidget, QListWidgetItem, QPushButton, QSpinBox,
    QToolButton, QDoubleSpinBox, QFileDialog, QMessageBox, QScrollArea, QSizePolicy)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QMediaDevices
from .i18n import locale_events, tr, tr_error
from .i18n_widgets import (QFormLayout, QLabel, QLineEdit, QPlainTextEdit,
                           QComboBox, QGroupBox, QCheckBox)
from .ui_asset_gallery import AssetGallery, ITEM_ENABLED
from .ui_card_icons import caption_animation_icon, caption_style_icon, tool_card_icon
from .model import Caption, validate_captions
from .subtitles import read_srt, srt_frame_time, srt_has_blank_line, write_srt
from .timing import round_half_up, source_to_local, duration_frames


def tts_pack_label(pack):
    """Keep proper pack names and persisted keys separate from UI labels."""
    if pack.experimental:
        return tr('{name} · experimental · documented voices: {count}',
                  name=pack.display_name, count=len(pack.voices))
    return tr('{name} · documented voices: {count}',
              name=pack.display_name, count=len(pack.voices))


def tts_pack_notice(pack):
    if pack.experimental:
        return tr('Experimental local pack · {rate} kHz · at most {limit} characters per audition or saved take. Listening quality is not certified. Unsupported characters stop generation; edit the reading text explicitly or choose another pack. No automatic text rewriting. Long or slow takes may use several GiB of memory; split long reading text.',
                  rate=pack.sample_rate / 1000, limit=pack.max_text_chars)
    return tr('Local English/Chinese synthesis · {rate} kHz. Listen to an audition before saving a take.',
              rate=pack.sample_rate / 1000)


def _caption_snapshot(caption):
    return (caption.id, caption.start, caption.duration, caption.text, caption.language)


@dataclass(frozen=True)
class _PendingSpeechContext:
    """Bind a saved take to one edit session and immutable source assumptions.

    Editor identity survives undo/redo, whose snapshots replace Project objects.
    The tuple identity also prevents a reentrant dialog from consuming a newer take.
    """
    editor: object
    fps: Fraction
    pending: tuple
    caption: tuple
    media: str


def segments_to_captions(segments, fps, *, source_in=0, duration=None, start=0,
                         time_map=None, collapsed=None):
    """Intersect exact source times, inverse-map, then quantize each edge once.

    ``collapsed`` optionally receives nonempty source cues discarded because
    both output boundaries round to the same frame. Legacy/media-bin calls
    retain their 1x mapping. No existing timeline captions are retimed.
    """
    try:
        if isinstance(fps, bool):
            raise ValueError
        rate = Fraction(str(fps)) if isinstance(fps, float) else Fraction(fps)
        if not Fraction(1, 1000) <= rate <= 1000:
            raise ValueError
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError('Frame rate must be finite and in 0.001..1000') from exc
    origin = time_map.source_in if time_map is not None else Fraction(source_in)
    endpoint = (time_map.source_out if time_map is not None else
                origin + duration if duration is not None else None)
    output_duration = duration_frames(time_map) if time_map is not None else duration
    def position(seconds):
        if isinstance(seconds, bool):
            raise ValueError('Caption time must be finite and nonnegative')
        try:
            value = Fraction(str(seconds)) if isinstance(seconds, float) else Fraction(seconds)
            if value < 0:
                raise ValueError
            return value * rate
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError('Caption time must be finite and nonnegative') from exc
    captions = []
    source_ranges = []
    for segment in segments:
        left = max(origin, position(segment.start_seconds))
        right = position(segment.end_seconds)
        if endpoint is not None:
            right = min(endpoint, right)
        if right <= left or not segment.text.strip():
            continue
        source_ranges.append((left, right))
        local_left = source_to_local(time_map, left) if time_map is not None else left - origin
        local_right = source_to_local(time_map, right) if time_map is not None else right - origin
        first = max(0, round_half_up(local_left))
        last = max(0, round_half_up(local_right))
        if output_duration is not None:
            first = min(output_duration, first); last = min(output_duration, last)
        if last <= first:
            if collapsed is not None: collapsed.append(segment)
            continue
        language = segment.language if segment.language not in ('auto', '', None) else 'und'
        captions.append(Caption(uuid4().hex, start + first, last - first,
                                segment.text, language))
    ordered_ranges = sorted(source_ranges)
    if any(left[1] > right[0] for left, right in zip(ordered_ranges, ordered_ranges[1:])):
        raise ValueError('Recognition cues overlap in source timings; review the transcript before importing.')
    validate_captions(captions)
    return captions


class _WrappedCaptionNote(QLabel):
    """Keep a spanning form note tall enough after scroll/form width changes.

    QFormLayout may retain the old height-for-width result when switching tabs
    after a resize. An explicit content-height minimum follows the final width,
    and is lowered again when the form widens; it does not fix a pixel height.
    """
    def _fit_wrapped_height(self):
        if not self.wordWrap():
            return
        rect = self.contentsRect()
        margin = self.margin()
        width = max(1, rect.width() - 2 * margin)
        flags = int(self.alignment()) | int(Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs)
        needed = self.fontMetrics().boundingRect(QRect(0, 0, width, 100000), flags, self.text()).height()
        margins = self.contentsMargins()
        height = needed + 2 * margin + margins.top() + margins.bottom()
        if self.minimumHeight() != height:
            self.setMinimumHeight(height)
            self.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_wrapped_height()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit_wrapped_height()

    def _refresh_translations(self, locale=None):
        super()._refresh_translations(locale)
        self._fit_wrapped_height()


class _InspectorNote(_WrappedCaptionNote):
    """Keep guidance in view when neighboring tools make the inspector pan."""
    def __init__(self, text, scroll):
        super().__init__(text)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self._pan = scroll.horizontalScrollBar()
        self._pan.valueChanged.connect(self._fit_viewport)
        self._pan.rangeChanged.connect(self._fit_viewport)

    def _fit_viewport(self, *_):
        left = self._pan.value()
        self.setContentsMargins(left, 0, self._pan.maximum() - left, 0)
        self._fit_wrapped_height()


class VoiceComboBox(QComboBox):
    """Documented IDs only; value/setValue retain old programmatic UI callers."""
    def value(self):
        return self.currentData()

    def setValue(self, voice_id):
        index = self.findData(voice_id)
        if index < 0:
            raise ValueError('Voice is not in the currently displayed verified catalog.')
        self.setCurrentIndex(index)


_CAPTION_FIND_INLINE_ROWS = 128
_CAPTION_FIND_INLINE_CHARS = 64_000
_CAPTION_FIND_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='cutcat-captions')
_CAPTION_WHITESPACE = re.compile(r'\s+')
_HAN_IDEOGRAPH_NAMES = ('CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-')


def _is_han_ideograph(char):
    return char == '〇' or unicodedata.name(char, '').startswith(_HAN_IDEOGRAPH_NAMES)


def _join_han_line_wraps(text):
    # Match the integration branch: a single LF between Han characters is a
    # visual wrap. Inline spaces, blank lines and non-Han boundaries survive.
    chunks = []
    offset = 0
    for gap in _CAPTION_WHITESPACE.finditer(text):
        start, end = gap.span()
        if (start > 0 and end < len(text) and gap[0].strip(' \t') == '\n'
                and _is_han_ideograph(text[start - 1]) and _is_han_ideograph(text[end])):
            chunks.append(text[offset:start])
            offset = end
    if not chunks:
        return None
    chunks.append(text[offset:])
    return ''.join(chunks)


def _caption_search_key(text):
    return ' '.join(unicodedata.normalize('NFC', text.casefold()).split())


def _caption_matching_rows(texts, term, cancel=None):
    # The worker reads only immutable strings; it does not touch Qt or
    # retain a reference to the window/project. Cancellation is per cue.
    han_search = any(_is_han_ideograph(char) for char in term)
    rows = []
    for row, text in enumerate(texts):
        if cancel is not None and cancel.is_set():
            return []
        matched = term in _caption_search_key(text)
        if not matched and han_search and '\n' in text:
            joined = _join_han_line_wraps(text)
            matched = joined is not None and term in _caption_search_key(joined)
        if matched:
            rows.append(row)
    return rows


class _CaptionFindLineEdit(QLineEdit):
    focusLeft = Signal()

    def focusOutEvent(self, event):
        self.focusLeft.emit()
        super().focusOutEvent(event)


class _CaptionStylePreviewWidget(QWidget):
    """Compact WYSIWYG stroked-subtitle preview card (display-only)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = ''
        self._font_family = ''
        self._font_size = 42
        self._color = '#FFFFFF'
        self._outline_color = '#000000'
        self._outline_width = 2
        self._animation_label = ''
        self.setMinimumHeight(56)
        self.setMaximumHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_style_preview(self, *, text: str, font_family: str, font_size: int,
                          color: str, outline_color: str, outline_width: int,
                          animation_label: str = ''):
        self._text = text
        self._font_family = font_family
        self._font_size = int(font_size)
        self._color = color
        self._outline_color = outline_color
        self._outline_width = int(outline_width)
        self._animation_label = animation_label
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, QColor('#1d1a31'))
        grad.setColorAt(0.65, QColor('#121020'))
        grad.setColorAt(1.0, QColor('#0a0912'))
        painter.setBrush(grad)
        painter.setPen(QPen(QColor('#312d4b'), 1))
        painter.drawRoundedRect(rect, 8, 8)

        sample = (self._text or '').strip().splitlines()[0] if (self._text or '').strip() else tr('CutCat Subtitle Preview')
        if len(sample) > 22:
            sample = sample[:21] + '…'
        # Scale visual px smoothly from 1080p/720p output font_size into card height
        px = max(13, min(26, int(round(self._font_size * 0.42))))
        font = QFont(self._font_family or self.font().family())
        font.setPixelSize(px)
        font.setBold(True)
        path = QPainterPath()
        path.addText(0, 0, font, sample)
        bounds = path.boundingRect()
        if bounds.width() > 0 and bounds.height() > 0:
            max_w = max(40.0, rect.width() - 20.0)
            scale = min(1.0, max_w / bounds.width())
            painter.save()
            cx = rect.center().x()
            cy = rect.center().y()
            painter.translate(cx - bounds.center().x() * scale, cy - bounds.center().y() * scale)
            painter.scale(scale, scale)
            if self._outline_width > 0:
                stroke_px = max(1.0, min(8.0, self._outline_width * 0.95))
                pen = QPen(QColor(self._outline_color), stroke_px * 2.0,
                           Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.strokePath(path, pen)
            painter.fillPath(path, QColor(self._color))
            painter.restore()
        if self._animation_label:
            badge_font = QFont(self.font())
            badge_font.setPointSizeF(7.5)
            painter.save()
            painter.setFont(badge_font)
            bw = min(int(rect.width() * 0.45), painter.fontMetrics().horizontalAdvance(self._animation_label) + 12)
            bh = 16
            pill = QRectF(rect.right() - bw - 5, rect.top() + 4, bw, bh)
            painter.setBrush(QColor(124, 92, 255, 195))
            painter.setPen(QPen(QColor('#cbbaff'), 1))
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(QColor('#ffffff'))
            lbl = painter.fontMetrics().elidedText(self._animation_label, Qt.TextElideMode.ElideRight, bw - 8)
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, lbl)
            painter.restore()


def _animation_options():
    """Shared persistent ID, card title and full description."""
    return (
        ('none', tr('Static'), tr('None (Static)')),
        ('fade', tr('Fade'), tr('Fade In & Out')),
        ('slide_up', tr('Slide Up'), tr('Slide Up')),
        ('slide_down', tr('Slide Down'), tr('Slide Down')),
        ('pop_in', tr('Pop Bounce'), tr('Pop Bounce')),
        ('typewriter', tr('Typewriter'), tr('Typewriter')),
        ('slide_left', tr('Slide Left'), tr('Slide Left')),
        ('slide_right', tr('Slide Right'), tr('Slide Right')),
        ('zoom_in', tr('Zoom In'), tr('Zoom In')),
        ('glitch_in', tr('Glitch'), tr('Glitch Flicker')),
        ('karaoke', tr('Karaoke'), tr('Karaoke Highlight')),
    )


@dataclass(frozen=True)
class _CueFields:
    start: int
    duration: int
    text: str
    language: str
    layer: int
    easing: str

    @classmethod
    def saved(cls, cue):
        if cue is None:
            return cls(0, 60, '', 'und', 0, 'ease-out')
        return cls(cue.start, cue.duration, cue.text, cue.language, cue.layer, cue.slide_easing)


@dataclass(frozen=True)
class _CueDraft:
    original: _CueFields
    fields: _CueFields
    anchor: int
    position: int


class CaptionPanelMixin:
    def build_caption_panel(self):
        self._caption_session = None
        self._caption_drafts: dict[str | None, _CueDraft] = {}
        self._caption_fields_style = None
        self._caption_fields_cue = None
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        panel = QWidget(); layout = QVBoxLayout(panel); scroll.setWidget(panel)
        note = QLabel(tr('Subtitles · independent timeline track\nClip edits do not move captions. Build preview after editing.')); note.setWordWrap(True); layout.addWidget(note)
        self.caption_quick_tools = AssetGallery('captionQuickTools', action=True, min_cell_w=66, max_rows=1, max_cols=4)
        self.caption_quick_tools.setAccessibleName(tr('Caption quick tools'))
        self._populate_caption_quick_tools()
        self.caption_quick_tools.actionTriggered.connect(self._trigger_caption_quick_tool)
        locale_events.changed.connect(self._populate_caption_quick_tools)
        layout.addWidget(self.caption_quick_tools)

        from .ui_studio_widgets import CollapsibleDrawer
        from .fancy_title_cards import ALL_FANCY_TITLE_STYLES, render_title_style_icon
        self.title_templates_drawer = CollapsibleDrawer(tr('Fancy Title & Subtitle Styles (24)'), expanded=True)
        self.fancy_title_gallery = AssetGallery('fancyTitleGallery', min_cell_w=92, max_rows=3)
        self.fancy_title_gallery.enable_drag_mime('application/x-cutcat-title-preset')
        self.fancy_title_gallery.setAccessibleName(tr('Fancy Title & Subtitle Styles (24)'))
        self._fancy_title_map = {tpl.key: tpl for tpl in ALL_FANCY_TITLE_STYLES}
        for tpl in ALL_FANCY_TITLE_STYLES:
            item = QListWidgetItem(render_title_style_icon(tpl), tr(tpl.name))
            item.setData(Qt.ItemDataRole.UserRole, tpl.key)
            item.setToolTip(tr('Insert "{name}" title template at playhead', name=tr(tpl.name)))
            self.fancy_title_gallery.addItem(item)
        self.fancy_title_gallery.addRequested.connect(self._insert_selected_fancy_title)
        self.fancy_title_gallery.itemDoubleClicked.connect(lambda *_: self._insert_selected_fancy_title())
        self.title_templates_drawer.body_layout.addWidget(self.fancy_title_gallery)
        layout.addWidget(self.title_templates_drawer)
        from .ui_inline_creative_panels import InlineFlowerTextCard
        self.inline_flower_text_card = InlineFlowerTextCard(self)
        layout.addWidget(self.inline_flower_text_card)
        find_row = QHBoxLayout()
        self.caption_find = _CaptionFindLineEdit()
        self.caption_find.setPlaceholderText(tr('Find in captions'))
        self.caption_find.setClearButtonEnabled(True)
        self.caption_find.setMinimumWidth(0)
        self.caption_find_previous = QToolButton()
        self.caption_find_next = QToolButton()
        for button, arrow in ((self.caption_find_previous, Qt.ArrowType.UpArrow),
                              (self.caption_find_next, Qt.ArrowType.DownArrow)):
            button.setArrowType(arrow)
            button.setEnabled(False)
        self.caption_find_previous.setToolTip(tr('Previous matching caption'))
        self.caption_find_next.setToolTip(tr('Next matching caption'))
        self.caption_find_count = QLabel()
        find_row.addWidget(self.caption_find, 1)
        for control in (self.caption_find_previous, self.caption_find_next, self.caption_find_count):
            find_row.addWidget(control)
        layout.addLayout(find_row)
        self._caption_find_rows = []
        self._caption_find_texts = ()
        self._caption_find_chars = 0
        self._caption_find_pending = None
        self._caption_find_enter_intent = None
        self._caption_find_timer = QTimer(self)
        self._caption_find_timer.setInterval(24)
        self._caption_find_timer.timeout.connect(self._poll_caption_find)
        self.caption_list = QListWidget(); self.caption_list.setMinimumHeight(110)
        self.caption_list.currentItemChanged.connect(self.load_caption); layout.addWidget(self.caption_list)
        self.caption_list.itemDoubleClicked.connect(
            lambda item: self.locate_selected_caption() if item is self.caption_list.currentItem() else None)
        self.caption_locate_button = self._button(tr('Locate caption'), self.locate_selected_caption)
        self.caption_locate_button.setToolTip(tr('Jump to this caption’s saved start. Also available by double-click or Enter in the caption list.'))
        self.caption_locate_button.setEnabled(False)
        locate_row = QHBoxLayout()
        locate_row.addStretch()
        locate_row.addWidget(self.caption_locate_button)
        layout.addLayout(locate_row)
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.caption_list)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self.locate_selected_caption)
        self.caption_find.textChanged.connect(self._refresh_caption_find)
        self.caption_find.returnPressed.connect(self._enter_caption_find)
        self.caption_find.focusLeft.connect(self._clear_caption_find_enter_intent)
        self.caption_find_previous.clicked.connect(lambda: self._go_to_caption_match(-1))
        self.caption_find_next.clicked.connect(lambda: self._go_to_caption_match(1))
        self.caption_list.currentRowChanged.connect(self._clear_caption_find_enter_intent)
        self.caption_list.currentRowChanged.connect(self._update_caption_find_position)
        form = QFormLayout(); layout.addLayout(form)
        self.caption_start = QSpinBox(); self.caption_start.setRange(0, 100_000_000)
        self.caption_duration = QSpinBox(); self.caption_duration.setRange(1, 100_000_000); self.caption_duration.setValue(60)
        self.caption_text = QPlainTextEdit(); self.caption_text.setPlaceholderText(tr('Caption text')); self.caption_text.setMaximumHeight(90)
        self.caption_language = QLineEdit('und')
        self.caption_layer = QComboBox()
        self.caption_layer.addItem(tr('Dialogue'), 0)
        for layer in range(1,8):
            self.caption_layer.addItem(tr('Title layer {n}', n=layer), layer)
        form.addRow(tr('Text layer'), self.caption_layer)
        self.caption_easing = QComboBox()
        self.caption_easing.addItem(tr('Ease out · smooth stop'), 'ease-out')
        self.caption_easing.addItem(tr('Ease in-out · smooth'), 'ease-in-out')
        self.caption_easing.addItem(tr('Linear'), 'linear')
        self.caption_easing.addItem(tr('Ease in · smooth start'), 'ease-in')
        form.addRow(tr('Slide easing'), self.caption_easing)
        form.addRow(tr('Start · frames'), self.caption_start); form.addRow(tr('Duration · frames'), self.caption_duration)
        form.addRow(tr('Text'), self.caption_text); form.addRow(tr('Language code'), self.caption_language)
        row = QHBoxLayout()
        for title, action in [(tr('Add'), self.add_caption), (tr('Update'), self.update_caption), (tr('Delete'), self.delete_caption)]:
            row.addWidget(self._button(title, action))
        layout.addLayout(row)
        self.caption_resume_new = self._button(tr('Resume new subtitle'), self._resume_new_caption)
        self.caption_resume_new.hide()
        layout.addWidget(self.caption_resume_new)
        self.caption_draft_note = _InspectorNote(tr('Drafts last only in this session. Click Add or Update for each subtitle before saving.'), scroll)
        self.caption_draft_note.hide()
        layout.addWidget(self.caption_draft_note)
        row = QHBoxLayout(); row.addWidget(self._button(tr('Import SRT…'), self.import_srt)); row.addWidget(self._button(tr('Export SRT…'), self.export_srt)); layout.addLayout(row)
        layout.addWidget(self._button(tr('Auto-split long captions'), self.auto_split_long_captions_ui))
        style = QGroupBox(tr('Subtitle appearance')); sf = QFormLayout(style)
        sf.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.caption_style_preview = _CaptionStylePreviewWidget()
        sf.addRow(self.caption_style_preview)
        self.caption_style_preset = QComboBox()
        self.caption_style_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.caption_style_preset.setMinimumContentsLength(10)
        self.caption_style_preset.addItem(tr('Choose 1-click subtitle style…'), '')
        self.caption_style_preset.addItem(tr('Bilibili / Douyin Yellow'), 'viral_yellow')
        self.caption_style_preset.addItem(tr('Cinema Crisp White'), 'cinema_white')
        self.caption_style_preset.addItem(tr('Anime Lavender Glow'), 'anime_lavender')
        self.caption_style_preset.addItem(tr('Variety Bold Large'), 'variety_bold')
        self.caption_style_preset.addItem(tr('Cyberpunk Cyan Neon'), 'cyber_cyan')
        self.caption_style_preset.addItem(tr('Makoto Sky Anime'), 'makoto_sky')
        self.caption_style_preset.addItem(tr('Sunset Warm Gold'), 'sunset_gold')
        self.caption_style_preset.addItem(tr('Minimal Documentary'), 'minimal_doc')
        self.caption_style_preset.addItem(tr('Neon Magenta Glow'), 'neon_magenta')
        self.caption_style_preset.addItem(tr('Black & Gold Luxury'), 'black_gold')
        self.caption_style_preset.addItem(tr('Electric Lime Pop'), 'electric_lime')
        self.caption_style_preset.addItem(tr('Anime Flame Red'), 'flame_red')
        self.caption_style_preset.addItem(tr('Sakura Sweet Pink'), 'sakura_pink')
        self.caption_style_preset.addItem(tr('Retro Film Yellow'), 'retro_film')
        self.caption_style_preset.addItem(tr('Ice Crystal Blue'), 'ice_crystal')
        self.caption_style_preset.addItem(tr('Chinese Ink Classic'), 'ink_china')
        self.caption_style_preset.currentIndexChanged.connect(self._apply_caption_style_preset)
        self.caption_style_preset.hide()
        sf.addRow(self.caption_style_preset)
        self.caption_style_gallery = AssetGallery('captionStyleGallery', min_cell_w=86, max_rows=2)
        self.caption_style_gallery.enable_drag_mime('application/x-cutcat-caption-style')
        self.caption_style_gallery.setAccessibleName(tr('Subtitle style presets'))
        self._populate_caption_style_gallery()
        self.caption_style_gallery.itemClicked.connect(self._on_caption_style_activated)
        self.caption_style_gallery.itemActivated.connect(self._on_caption_style_activated)
        self.caption_style_gallery.addRequested.connect(self._on_caption_style_add)
        locale_events.changed.connect(self._populate_caption_style_gallery)
        sf.addRow(self.caption_style_gallery)
        self._caption_color_value = '#FFFFFF'
        self._caption_outline_color_value = '#000000'
        self.caption_color_button = QPushButton('#FFFFFF')
        self.caption_color_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.caption_color_button.setToolTip(tr('Choose subtitle text fill color'))
        self.caption_color_button.clicked.connect(lambda: self._pick_caption_color(outline=False))
        self.caption_outline_color_button = QPushButton('#000000')
        self.caption_outline_color_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.caption_outline_color_button.setToolTip(tr('Choose subtitle stroke outline color'))
        self.caption_outline_color_button.clicked.connect(lambda: self._pick_caption_color(outline=True))
        self.caption_outline_width = QSpinBox()
        self.caption_outline_width.setRange(0, 100)
        self.caption_outline_width.setSuffix(' px')
        self.caption_outline_width.setKeyboardTracking(False)
        self.caption_outline_width.valueChanged.connect(self._update_caption_style_preview)
        self.caption_font = QLineEdit(); self.caption_size = QSpinBox(); self.caption_size.setRange(1, 1000)
        self.caption_font.textChanged.connect(self._update_caption_style_preview)
        self.caption_size.valueChanged.connect(self._update_caption_style_preview)
        self.caption_margin = QSpinBox(); self.caption_margin.setRange(0, 16384)
        self.caption_offset_x = QSpinBox(); self.caption_offset_x.setRange(-16384, 16384); self.caption_offset_x.setSuffix(' px')
        self.caption_offset_x.setToolTip(tr('Horizontal offset from canvas center in project pixels (or drag captions directly on the monitor).'))
        self.caption_safe_margin = QSpinBox(); self.caption_safe_margin.setRange(0, 20); self.caption_safe_margin.setValue(5); self.caption_safe_margin.setSuffix(' %')
        self.caption_max_lines = QSpinBox(); self.caption_max_lines.setRange(1, 20); self.caption_max_lines.setValue(6)
        self.caption_animation = QComboBox()
        self.caption_animation.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.caption_animation.setMinimumContentsLength(6)
        for key, _, full in _animation_options():
            self.caption_animation.addItem(full, key)
        self.caption_animation.setToolTip(tr('Entrance and exit animation applied to subtitles in preview and export (including 10-bit ProRes).'))
        self.caption_animation.currentIndexChanged.connect(self._on_caption_animation_synced)
        self.caption_animation.hide()
        self.caption_anim_gallery = AssetGallery('captionAnimGallery', no_plus=True, min_cell_w=86, max_rows=2)
        self.caption_anim_gallery.setAccessibleName(tr('Subtitle animation'))
        self._populate_caption_anim_gallery()
        self.caption_anim_gallery.currentRowChanged.connect(self._on_caption_anim_gallery_selected)
        self.caption_anim_gallery.itemDoubleClicked.connect(lambda *_: self.apply_caption_style())
        locale_events.changed.connect(self._populate_caption_anim_gallery)
        self.caption_animation_frames = QSpinBox()
        self.caption_animation_frames.setRange(2, 60)
        self.caption_animation_frames.setValue(8)
        self.caption_animation_frames.setSuffix(' f')
        self.caption_animation_frames.setKeyboardTracking(False)
        self.caption_animation_frames.setToolTip(tr('Entrance/exit animation length in project frames (2–60).'))
        self.caption_animation_frames.valueChanged.connect(self._update_caption_style_preview)
        self.caption_font_directory = QLineEdit(); self.caption_font_directory.setPlaceholderText(tr('Optional local font folder'))
        font_row = QHBoxLayout(); font_row.addWidget(self.caption_font_directory); font_row.addWidget(self._button(tr('Choose…'), self.choose_caption_font_directory))
        from .ui_studio_widgets import ToggleSwitch
        self.caption_box_enabled = ToggleSwitch(tr('Background bubble box'), switch_on_right=True)
        self.caption_box_enabled.setMinimumWidth(0)
        self.caption_box_enabled.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.caption_box_enabled.setToolTip(tr('Draw a translucent dark bubble box behind subtitles for readability.'))
        self.caption_shadow_enabled = ToggleSwitch(tr('Drop shadow'), switch_on_right=True)
        self.caption_shadow_enabled.setMinimumWidth(0)
        self.caption_shadow_enabled.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.caption_shadow_enabled.setToolTip(tr('Add crisp drop shadow behind subtitle glyphs.'))
        self._caption_karaoke_color_value = '#FFD84D'
        self.caption_karaoke_color_btn = self._button('#FFD84D', self.choose_caption_karaoke_color)
        self._style_caption_color_button(self.caption_karaoke_color_btn, self._caption_karaoke_color_value)
        sf.addRow(tr('Text color'), self.caption_color_button)
        sf.addRow(tr('Outline color'), self.caption_outline_color_button)
        sf.addRow(tr('Outline width'), self.caption_outline_width)
        sf.addRow(self.caption_box_enabled)
        sf.addRow(self.caption_shadow_enabled)
        sf.addRow(tr('Karaoke highlight'), self.caption_karaoke_color_btn)
        sf.addRow(self.caption_animation)
        sf.addRow(QLabel(tr('Subtitle animation')))
        sf.addRow(self.caption_anim_gallery)
        self.caption_karaoke_note = _InspectorNote(tr(
            'Highlights use evenly spaced steps across each subtitle (up to 20). Timing is estimated, without speech alignment.'), scroll)
        self.caption_karaoke_note.hide()
        sf.addRow(self.caption_karaoke_note)
        sf.addRow(tr('Animation duration'), self.caption_animation_frames)
        sf.addRow(tr('Font folder'), font_row)
        sf.addRow(tr('Font family'), self.caption_font); sf.addRow(tr('Size · output pixels'), self.caption_size); sf.addRow(tr('Bottom margin'), self.caption_margin)
        sf.addRow(tr('Horizontal offset'), self.caption_offset_x)
        pos_row = QHBoxLayout(); pos_row.setSpacing(6)
        self.caption_pos_label = QLabel(tr('Drag captions directly on the preview monitor to reposition'))
        self.caption_pos_label.setStyleSheet('color: #a8a2cc; font-size: 8.2pt;')
        self.caption_pos_label.setWordWrap(True)
        self.caption_reset_pos_btn = self._button(tr('Reset pos'), self.reset_selected_caption_position)
        self.caption_reset_pos_btn.setToolTip(tr('Reset selected caption back to global style position'))
        self.caption_apply_pos_all_btn = self._button(tr('Apply to all'), self.apply_selected_caption_position_to_all)
        self.caption_apply_pos_all_btn.setToolTip(tr('Apply the dragged caption position to all captions'))
        self.caption_track_button = self._button(tr('Track caption to face'), self.track_selected_caption_to_face)
        self.caption_track_button.setToolTip(tr('Detect a local face through this caption cue and save per-frame caption positions.'))
        pos_row.addWidget(self.caption_reset_pos_btn)
        pos_row.addWidget(self.caption_apply_pos_all_btn)
        sf.addRow(self.caption_pos_label)
        sf.addRow(tr('Monitor position'), pos_row)
        sf.addRow(self.caption_track_button)
        sf.addRow(tr('Safe horizontal margin'), self.caption_safe_margin)
        sf.addRow(tr('Maximum lines'), self.caption_max_lines)
        self.caption_wrap_note = _WrappedCaptionNote(tr('Wrapping affects preview/export only. Original caption/SRT text stays unchanged. Text that cannot fit requires smaller type or shorter cues.'))
        self.caption_wrap_note.setWordWrap(True); sf.addRow(self.caption_wrap_note)
        sf.addRow(self._button(tr('Apply appearance'), self.apply_caption_style)); layout.addWidget(style)
        self.caption_text.textChanged.connect(self._update_caption_style_preview)
        for signal in (self.caption_text.textChanged, self.caption_language.textChanged,
                       self.caption_start.valueChanged, self.caption_duration.valueChanged,
                       self.caption_layer.currentIndexChanged, self.caption_easing.currentIndexChanged):
            signal.connect(self._update_caption_draft_note)
        locale_events.changed.connect(self._update_caption_style_preview)
        asr = QGroupBox(tr('Transcribe locally')); af = QFormLayout(asr)
        note = QLabel(tr('Select a timeline clip and generate editable captions. Audio stays on this device.'))
        note.setWordWrap(True); af.addRow(note)
        self.asr_button = self._button(tr('Generate captions'), self.transcribe_selected, True)
        af.addRow(self.asr_button)
        advanced = QCheckBox(tr('Advanced transcription settings'))
        af.addRow(advanced)
        options = QWidget(); details = QFormLayout(options)
        help_text = QLabel(tr('Leave both paths blank to use the installed local model, or select both files to use your own.'))
        help_text.setWordWrap(True); details.addRow(help_text)
        self.asr_runtime = QLineEdit(); self.asr_model = QLineEdit()
        for label, field in [(tr('Runtime'), self.asr_runtime), (tr('Model'), self.asr_model)]:
            row = QHBoxLayout(); row.addWidget(field); row.addWidget(self._button(tr('Choose…'), lambda checked=False, f=field: self.choose_asr_file(f))); details.addRow(label, row)
        self.asr_source = QComboBox(); self.asr_source.addItems([tr('Selected timeline clip · trim + speed + position'), tr('Selected media-bin source · start at zero')])
        self.asr_source.currentIndexChanged.connect(lambda *_: self.update_playback_controls())
        self.asr_language = QLineEdit('auto'); self.asr_language.setPlaceholderText('auto, en, es, zh…')
        details.addRow(tr('Source'), self.asr_source); details.addRow(tr('Language'), self.asr_language)
        options.hide()
        advanced.toggled.connect(options.setVisible)
        af.addRow(options); layout.addWidget(asr)
        self._asr_bin_generation = 0
        media_bin = getattr(self, 'bin', None)
        if media_bin is not None:
            media_bin.currentItemChanged.connect(self._asr_bin_changed)
        speech = QGroupBox(tr('Voice · subtitle reading')); tf = QFormLayout(speech)
        tf.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        note = _WrappedCaptionNote(tr('Choose and verify an existing local TTS pack. No downloads or cloud calls. Voice origins are upstream labels; every listed voice can receive English or Chinese text. Auditions never change the timeline.')); note.setWordWrap(True); note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum); tf.addRow(note)
        from .voice_catalog import PACKS
        self.tts_settings = QSettings('Lumen Edit', 'Local voice browser')
        raw_favorites = self.tts_settings.value('favorites', '[]')
        try:
            saved = json.loads(raw_favorites) if isinstance(raw_favorites, str) else []
            allowed = {v.key for pack in PACKS.values() for v in pack.voices}
            self.tts_favorites = {key for key in saved if isinstance(key, str) and key in allowed} if isinstance(saved, list) else set()
        except (ValueError, TypeError): self.tts_favorites = set()
        self._tts_verified_pack = None
        self._tts_verify_request = 0
        self._tts_preview_task = None
        self.tts_preview_path = None
        self._tts_preview_request = 0
        self.tts_preview_player = QMediaPlayer(self)
        self.tts_preview_audio = QAudioOutput(self); self.tts_preview_audio.setVolume(.8)
        self.tts_preview_player.setAudioOutput(self.tts_preview_audio)
        self.tts_preview_player.errorOccurred.connect(self.tts_preview_error)
        self.tts_pack = QComboBox()
        self.tts_pack.setMinimumContentsLength(12)
        self.tts_pack.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for version, pack in PACKS.items(): self.tts_pack.addItem(tts_pack_label(pack), version)
        tf.addRow(tr('Pack version'), self.tts_pack)
        self.tts_pack_info = _WrappedCaptionNote(); self.tts_pack_info.setWordWrap(True); tf.addRow(self.tts_pack_info)
        self.tts_model = QLineEdit(); self.tts_model.setPlaceholderText(tr('Existing local TTS model-pack folder'))
        self.tts_choose_button = self._button(tr('Choose…'), self.choose_tts_model)
        row = QHBoxLayout(); row.addWidget(self.tts_model); row.addWidget(self.tts_choose_button); tf.addRow(tr('Local pack'), row)
        self.tts_verify_button = self._button(tr('Verify pack and runtime'), self.verify_tts_pack); tf.addRow(self.tts_verify_button)
        self.tts_pack_status = QLabel(tr('Select a folder and verify it before choosing a voice.')); self.tts_pack_status.setWordWrap(True); tf.addRow(self.tts_pack_status)
        self.tts_origin = QComboBox(); self.tts_language = QComboBox()
        self.tts_language.addItem(tr('English + Chinese text'), ''); self.tts_language.addItem(tr('English text'), 'en'); self.tts_language.addItem(tr('Chinese text'), 'zh')
        self.tts_language.setToolTip(tr('Text-language capability is pack-wide. This filter never hides a bilingual voice based on its origin.'))
        tf.addRow(tr('Voice origin'), self.tts_origin); tf.addRow(tr('Text language'), self.tts_language)
        self.tts_favorites_only = QCheckBox(tr('Favorites only')); tf.addRow(self.tts_favorites_only)
        self.tts_voice = VoiceComboBox(); self.tts_voice.setMinimumContentsLength(12)
        self.tts_voice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tts_voice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.tts_favorite_button = self._button(tr('☆ Favorite'), self.toggle_tts_favorite)
        row = QHBoxLayout(); row.addWidget(self.tts_voice, 1); row.addWidget(self.tts_favorite_button); tf.addRow(tr('Voice'), row)
        self.tts_voice_name = QLabel(); self.tts_voice_name.setWordWrap(True); tf.addRow(self.tts_voice_name)
        self.tts_speed = QDoubleSpinBox(); self.tts_speed.setRange(.5, 2.); self.tts_speed.setSingleStep(.05); self.tts_speed.setValue(1.); self.tts_speed.setSuffix(' ×')
        tf.addRow(tr('Synthesis speed'), self.tts_speed)
        self.tts_pause = QSpinBox(); self.tts_pause.setRange(20, 100); self.tts_pause.setSingleStep(10); self.tts_pause.setValue(20); self.tts_pause.setSuffix(' %')
        self.tts_pause.setToolTip(tr('Preserve 20–100% of engine-detected pauses. Higher values leave more breathing room; this does not add a pause at every punctuation mark or change pronunciation. 20% preserves older behavior.'))
        tf.addRow(tr('Pause preservation'), self.tts_pause)
        self.tts_preview_text = QPlainTextEdit('Hello. This is a local voice preview. 你好，这是本地语音试听。')
        self.tts_preview_text.setMaximumHeight(85); tf.addRow(tr('Audition text · full'), self.tts_preview_text)
        self.tts_copy_preview_button = self._button(tr('Use selected subtitle for audition'), self.copy_caption_to_audition); tf.addRow(self.tts_copy_preview_button)
        self.tts_preview_button = self._button(tr('Generate audition'), self.preview_tts_voice)
        self.tts_preview_play_button = self._button(tr('Replay'), self.play_tts_preview)
        self.tts_preview_stop_button = self._button(tr('Stop / cancel'), self.stop_tts_preview)
        tf.addRow(self.tts_preview_button)
        row = QHBoxLayout(); row.addWidget(self.tts_preview_play_button); row.addWidget(self.tts_preview_stop_button); tf.addRow(row)
        self.tts_preview_status = QLabel(tr('Auditions are temporary local WAVs, separate from saved takes.')); self.tts_preview_status.setWordWrap(True); tf.addRow(self.tts_preview_status)
        self.tts_track = QComboBox(); self.tts_track.addItem(tr('Choose audio lane…'), None); self.tts_track.addItem(tr('Music 1 · audio lane 2'), 2); self.tts_track.addItem(tr('Music 2 · audio lane 3'), 3)
        tf.addRow(tr('Destination lane'), self.tts_track)
        self.tts_button = self._button(tr('Generate voice to new WAV…'), self.speak_selected, True); tf.addRow(self.tts_button)
        self.tts_insert_button = self._button(tr('Insert saved full voice'), self.insert_pending_speech); self.tts_insert_button.setEnabled(False); tf.addRow(self.tts_insert_button)
        self.tts_status = QLabel(tr('Full voice is never shortened automatically.')); self.tts_status.setWordWrap(True); self.tts_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); tf.addRow(self.tts_status)
        self.tts_pack.currentIndexChanged.connect(self.tts_pack_changed)
        self.tts_model.textChanged.connect(self.invalidate_tts_pack)
        self.tts_origin.currentIndexChanged.connect(self.refresh_tts_voices)
        self.tts_language.currentIndexChanged.connect(self.refresh_tts_voices)
        self.tts_favorites_only.toggled.connect(self.refresh_tts_voices)
        self.tts_voice.currentIndexChanged.connect(self.tts_voice_changed)
        self.tts_speed.valueChanged.connect(self.invalidate_tts_audition)
        self.tts_pause.valueChanged.connect(self.invalidate_tts_audition)
        self.tts_preview_text.textChanged.connect(self.invalidate_tts_audition)
        self.tts_pack_changed()
        layout.addWidget(speech)
        from .ui_online_voices import open_online_voice_directory
        self.online_voice_directory_button = self._button(tr('Online voice directory…'),
            lambda: open_online_voice_directory(self))
        layout.addWidget(self.online_voice_directory_button)
        layout.addStretch(); return scroll

    def selected_caption(self):
        item = self.caption_list.currentItem()
        cid = item.data(Qt.ItemDataRole.UserRole) if item else None
        return next((c for c in self.project.captions if c.id == cid), None)

    def refresh_captions(self):
        same_editor = self._caption_session == self.editor.session_id
        selected = self.selected_caption() if same_editor else None
        cid = selected.id if selected else None
        self.caption_list.blockSignals(True); self.caption_list.clear()
        captions = sorted(self.project.captions, key=lambda c: c.start)
        self._caption_find_texts = tuple(c.text for c in captions)
        self._caption_find_chars = sum(map(len, self._caption_find_texts))
        for caption in captions:
            prefix = f'T{caption.layer} · ' if caption.layer else ''
            item = QListWidgetItem(f'{prefix}f{caption.start}–{caption.end}  ·  {caption.text.replace(chr(10), " / ")}')
            item.setData(Qt.ItemDataRole.UserRole, caption.id); self.caption_list.addItem(item)
            if caption.id == cid: self.caption_list.setCurrentItem(item)
        self.caption_list.blockSignals(False)
        self._refresh_caption_find()
        # A text update, undo or save refreshes the list. Keep any staged
        # appearance when the underlying global style hasn't changed.
        style = self.project.caption_style
        if not same_editor or style != self._caption_fields_style:
            self._load_caption_style(style)
        self.load_caption()
        self._update_caption_style_preview()

    def _load_caption_style(self, style):
        self._caption_fields_style = replace(style)
        self._caption_color_value = style.color.upper()
        self._caption_outline_color_value = style.outline_color.upper()
        self._style_caption_color_button(self.caption_color_button, self._caption_color_value)
        self._style_caption_color_button(self.caption_outline_color_button, self._caption_outline_color_value)
        self.caption_outline_width.setValue(style.outline_width)
        self.caption_font_directory.setText(style.font_directory)
        self.caption_font.setText(style.font_family); self.caption_size.setValue(style.font_size); self.caption_margin.setValue(style.margin_bottom)
        if hasattr(self, 'caption_offset_x'):
            self.caption_offset_x.setValue(int(getattr(style, 'offset_x', 0) or 0))
        self.caption_safe_margin.setValue(style.safe_margin_percent); self.caption_max_lines.setValue(style.max_lines)
        anim_idx = self.caption_animation.findData(getattr(style, 'animation', 'none'))
        self.caption_animation.blockSignals(True)
        self.caption_animation.setCurrentIndex(anim_idx if anim_idx >= 0 else 0)
        self.caption_animation.blockSignals(False)
        self._sync_animation_card()
        self.caption_animation_frames.blockSignals(True)
        self.caption_animation_frames.setValue(getattr(style, 'animation_frames', 8))
        self.caption_animation_frames.blockSignals(False)
        if hasattr(self, 'caption_box_enabled'):
            self.caption_box_enabled.blockSignals(True)
            self.caption_box_enabled.setChecked(bool(getattr(style, 'box_enabled', False)))
            self.caption_box_enabled.blockSignals(False)
            self.caption_shadow_enabled.blockSignals(True)
            self.caption_shadow_enabled.setChecked(bool(getattr(style, 'shadow_enabled', False)))
            self.caption_shadow_enabled.blockSignals(False)
            self._caption_karaoke_color_value = str(getattr(style, 'karaoke_highlight_color', '#FFD84D')).upper()
            self._style_caption_color_button(self.caption_karaoke_color_btn, self._caption_karaoke_color_value)

    def _set_caption_find_rows(self, rows):
        self._caption_find_rows = rows
        self.caption_find_previous.setEnabled(bool(rows))
        self.caption_find_next.setEnabled(bool(rows))
        self._update_caption_find_position()

    def cancel_caption_find(self):
        self._clear_caption_find_enter_intent()
        self._caption_find_timer.stop()
        pending = self._caption_find_pending
        self._caption_find_pending = None
        if pending is not None:
            cancel, future, _, _ = pending
            cancel.set()
            future.cancel()

    def _refresh_caption_find(self, *_):
        # New input or a rebuilt cue list invalidates every old row.
        self.cancel_caption_find()
        term = _caption_search_key(self.caption_find.text())
        if not term or self.closing:
            self._set_caption_find_rows([])
            return
        texts = self._caption_find_texts
        if (len(texts) <= _CAPTION_FIND_INLINE_ROWS
                and self._caption_find_chars <= _CAPTION_FIND_INLINE_CHARS):
            self._set_caption_find_rows(_caption_matching_rows(texts, term))
            return
        cancel = Event()
        future = _CAPTION_FIND_POOL.submit(_caption_matching_rows, texts, term, cancel)
        self._caption_find_pending = cancel, future, self.editor, self.project
        self._set_caption_find_rows([])
        self._caption_find_timer.start()

    def _poll_caption_find(self):
        pending = self._caption_find_pending
        if pending is None:
            return
        _, future, editor, project = pending
        if self.closing or self.editor is not editor or self.project is not project:
            self.cancel_caption_find()
            self._set_caption_find_rows([])
            return
        if not future.done():
            return
        intent = self._caption_find_enter_intent
        self._clear_caption_find_enter_intent()
        self._caption_find_pending = None
        self._caption_find_timer.stop()
        try:
            rows = future.result()
        except Exception:
            self.caption_find_count.setText(tr('Caption search unavailable.'))
            return
        self._set_caption_find_rows(rows)
        if (intent is not None and intent[0] is pending
                and intent[1] == self._preview_tab_epoch and self.caption_find.hasFocus()):
            self._go_to_caption_match(1)

    def _clear_caption_find_enter_intent(self, *_):
        self._caption_find_enter_intent = None

    def _enter_caption_find(self):
        pending = self._caption_find_pending
        if pending is None:
            self._go_to_caption_match(1)
        elif not self.closing and self._preview_tab_is_current() and self.caption_find.hasFocus():
            # Coalesce pending presses. Only this exact search, while the user
            # stays in Find on this project tab, may perform one navigation.
            self._caption_find_enter_intent = pending, self._preview_tab_epoch

    def _update_caption_find_position(self, *_):
        if self._caption_find_pending is not None:
            self.caption_find_count.setText(tr('Searching…'))
            return
        rows = self._caption_find_rows
        current = self.caption_list.currentRow()
        if current in rows:
            self.caption_find_count.setText(f'{rows.index(current) + 1} / {len(rows)}')
        elif _caption_search_key(self.caption_find.text()):
            self.caption_find_count.setText(tr('{count} matches', count=len(rows)))
        else:
            self.caption_find_count.clear()

    def _go_to_caption_match(self, direction):
        if self.closing or not self._preview_tab_is_current() or not self._caption_find_rows:
            return
        rows = self._caption_find_rows
        current = self.caption_list.currentRow()
        if direction > 0:
            target = next((row for row in rows if row > current), rows[0])
        else:
            target = next((row for row in reversed(rows) if row < current), rows[-1])
        if target != current and self._caption_has_unapplied_changes():
            self.statusBar().showMessage(
                tr('Apply the current caption changes before jumping to another match.'), 5000)
            return
        self.caption_list.setCurrentRow(target)
        self.caption_list.scrollToItem(self.caption_list.item(target))
        self.locate_selected_caption()

    def _cue_fields(self):
        return _CueFields(self.caption_start.value(), self.caption_duration.value(),
                          self.caption_text.toPlainText(), self.caption_language.text(),
                          self.caption_layer.currentIndex(), self.caption_easing.currentData())

    def _caption_has_unapplied_changes(self):
        return self._cue_fields() != _CueFields.saved(self.selected_caption())

    def _resume_new_caption(self):
        if None not in self._caption_drafts:
            return
        self.caption_list.setCurrentRow(-1)
        # Selecting a clip may already have cleared the list with signals blocked.
        if self._caption_fields_cue is not None:
            self.load_caption()
        self.caption_text.setFocus()

    def _update_caption_draft_note(self, *_):
        self.caption_resume_new.setVisible(None in self._caption_drafts)
        pending = bool(self._caption_drafts) or self._cue_fields() != _CueFields.saved(self._caption_fields_cue)
        self.caption_draft_note.setVisible(pending)

    def _load_cue_fields(self, values, draft=None):
        self.caption_layer.setCurrentIndex(values.layer)
        self.caption_easing.setCurrentIndex(self.caption_easing.findData(values.easing))
        self.caption_start.setValue(values.start)
        self.caption_duration.setValue(values.duration)
        self.caption_text.setPlainText(values.text)
        self.caption_language.setText(values.language)
        if draft is not None:
            cursor = self.caption_text.textCursor()
            cursor.setPosition(draft.anchor)
            cursor.setPosition(draft.position, cursor.MoveMode.KeepAnchor)
            self.caption_text.setTextCursor(cursor)

    def locate_selected_caption(self):
        if self.closing or not self._preview_tab_is_current():
            return
        caption = self.selected_caption()
        if caption is None or not 0 <= caption.start < self.project.duration_frames:
            return
        self.seek_frame(caption.start)
        rect = self.timeline.caption_rect(caption)
        # Scroll to the cue's start, not its midpoint: a long subtitle may
        # run beyond the viewport even after its playhead is visible.
        self.timeline_scroll.ensureVisible(round(rect.left()), round(rect.center().y()), 32, 22)

    def load_caption(self, *_):
        caption = self.selected_caption()
        self.caption_locate_button.setEnabled(caption is not None)
        previous = self._caption_fields_cue
        previous_id = previous.id if previous else None
        cid = caption.id if caption else None  # None is the unbound, new-cue form.
        fresh = self._caption_session != self.editor.session_id
        original, saved = _CueFields.saved(previous), _CueFields.saved(caption)
        if fresh:
            self._caption_drafts.clear()
            self._caption_session = self.editor.session_id
        elif previous_id != cid:
            # Never commit on selection. Save the cursor's direction, too.
            fields = self._cue_fields()
            if fields != original:
                cursor = self.caption_text.textCursor()
                self._caption_drafts[previous_id] = _CueDraft(original, fields, cursor.anchor(), cursor.position())
        if self._caption_drafts:
            # Undo and batch replacement can delete or change a hidden cue.
            # Never resurrect a stale draft if its ID is subsequently reused.
            valid = {cue.id for cue in self.project.captions
                     if (draft := self._caption_drafts.get(cue.id)) and draft.original == _CueFields.saved(cue)}
            for key in self._caption_drafts.keys() - valid - {None}:
                del self._caption_drafts[key]
        # Preserve the live document across unrelated edits and tracking changes.
        if fresh or previous_id != cid or original != saved:
            self._caption_fields_cue = replace(caption) if caption else None
            draft = self._caption_drafts.pop(cid, None)
            self._load_cue_fields(draft.fields if draft else saved, draft)
        self._update_caption_draft_note()
        if caption is None:
            self.timeline.caption_selection = ""
            self._sync_caption_position_controls(None)
            if hasattr(self, 'video'):
                self.video.update()
            return
        self.active_selection_type = "caption"; self.clear_clip_selection()
        self.refresh_inspector(); self.refresh_clip_effects()
        self.timeline.caption_selection = caption.id; self.timeline.update()
        self.update_playback_controls()
        self._update_caption_style_preview()
        self._sync_caption_position_controls(caption)
        if hasattr(self, 'video'):
            self.video.update()

    def _sync_caption_position_controls(self, caption=None):
        if not hasattr(self, 'caption_pos_label'):
            return
        cap = caption if caption is not None else self.selected_caption()
        has_custom = bool(cap is not None and (cap.tracking_keyframes or cap.pos_x is not None or cap.pos_y is not None))
        if cap and cap.tracking_keyframes:
            self.caption_pos_label.setText(tr('Face tracking · {count} keys', count=len(cap.tracking_keyframes)))
        elif has_custom:
            px = int(round((cap.pos_x if cap.pos_x is not None else 0.5) * 100))
            py = int(round((cap.pos_y if cap.pos_y is not None else 0.85) * 100))
            self.caption_pos_label.setText(tr('Custom monitor position: X {x}% · Y {y}%', x=px, y=py))
        else:
            self.caption_pos_label.setText(tr('Drag captions directly on the preview monitor to reposition'))
        self.caption_reset_pos_btn.setEnabled(has_custom)
        self.caption_apply_pos_all_btn.setEnabled(has_custom)

    def reset_selected_caption_position(self):
        cap = self.selected_caption()
        if cap is None:
            return
        if cap.tracking_keyframes or cap.pos_x is not None or cap.pos_y is not None:
            self.edit(lambda: self.editor.update_caption(cap.id, pos_x=None, pos_y=None, tracking_keyframes=[]))

    def _tracking_context(self):
        return (self.editor, self.editor.session_id, self.editor.revision, self.revision, self._preview_tab_epoch)

    def auto_reframe_selected(self):
        from .tracking_motion import portrait_draft
        c = self.selected_parameter_clip()
        if self.jobs or c is None or not self.project.is_video_track(c.track):
            self.statusBar().showMessage(tr('Select a video clip and finish any current task first.'), 5000)
            return
        snapshot, context = copy.deepcopy(self.project), self._tracking_context()
        def current():
            return self._preview_tab_is_current() and self._tracking_context() == context
        self.start_job(tr('Tracking face for portrait framing…'),
                       lambda cancel, progress: portrait_draft(snapshot, c.id, cancel, progress),
                       lambda p: self._open_movie_draft(p, label='9:16 · Auto reframe'),
                       'face_reframe', is_current=current)

    def track_selected_caption_to_face(self):
        from .tracking_motion import follow_face, caption_keys
        cue = self.selected_caption()
        if self.jobs or cue is None or self._caption_has_unapplied_changes():
            self.statusBar().showMessage(tr('Select a saved subtitle and finish any current task first.'), 5000)
            return
        snapshot, context = copy.deepcopy(self.project), self._tracking_context()
        clip = max((c for c in snapshot.clips if snapshot.is_video_track(c.track)
                    and c.start <= cue.start < c.end), key=lambda c:c.track, default=None)
        if clip is None or clip.end < cue.end or clip.composite.split_side or clip.stabilization.enabled:
            self.statusBar().showMessage(tr('Select a subtitle inside one unsplit, unstabilized video shot.'), 7000)
            return
        media = next(m for m in snapshot.media if m.id == clip.media_id)
        def current():
            return (self._preview_tab_is_current() and self._tracking_context() == context
                    and self.selected_caption() is cue and not self._caption_has_unapplied_changes())
        def operation(cancel, progress):
            samples = follow_face(media, clip, snapshot.fps, cue.start, cue.duration, cancel, progress)
            return caption_keys(snapshot, clip, media, cue.start, samples)
        def success(keys):
            if self.edit(lambda: self.editor.update_caption(cue.id, tracking_keyframes=keys)):
                self.statusBar().showMessage(tr('Face tracking · {count} keys', count=len(keys)), 5000)
        self.start_job(tr('Tracking subtitle position…'), operation, success, 'face_caption', is_current=current)

    def apply_selected_caption_position_to_all(self):
        cap = self.selected_caption()
        if cap is None or (cap.pos_x is None and cap.pos_y is None):
            return
        pw, ph = self.project.width, self.project.height
        new_ox = int(round(((cap.pos_x if cap.pos_x is not None else 0.5) - 0.5) * pw))
        new_mb = max(0, min(ph - 10, int(round((1.0 - (cap.pos_y if cap.pos_y is not None else 0.85)) * ph - self.project.caption_style.font_size * 0.6))))
        self.edit(lambda: self.editor.apply_caption_position_to_all(new_ox, new_mb))

    def select_caption(self, cid):
        self.open_asset_panel(self.captions_panel)
        for index in range(self.caption_list.count()):
            item = self.caption_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == cid:
                self.caption_list.setCurrentItem(item); self.load_caption(); break

    def _insert_caption(self, fields):
        caption = self.edit(lambda: self.editor.add_caption(
            fields.start, fields.duration, fields.text, fields.language.strip() or 'und',
            layer=fields.layer, slide_easing=fields.easing))
        if caption:
            if self._caption_fields_cue is None:
                # The new-cue draft has just been committed. Do not stash it
                # again when the list selects the inserted cue.
                self._load_cue_fields(_CueFields.saved(None))
            self.select_caption(caption.id)
        return caption

    def add_caption(self):
        self._insert_caption(self._cue_fields())

    def update_caption(self):
        caption = self.selected_caption()
        if caption:
            self.edit(lambda: self.editor.update_caption(caption.id, start=self.caption_start.value(), duration=self.caption_duration.value(), text=self.caption_text.toPlainText(), language=self.caption_language.text().strip() or 'und', layer=self.caption_layer.currentIndex(), slide_easing=self.caption_easing.currentData()))

    def delete_caption(self):
        caption = self.selected_caption()
        if caption: self.edit(lambda: self.editor.delete_caption(caption.id))

    @staticmethod
    def _style_caption_color_button(button: QPushButton, hex_color: str):
        c = QColor(hex_color)
        lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        fg = '#0f0e17' if lum > 140 else '#f5f4fb'
        button.setText(hex_color.upper())
        button.setStyleSheet(
            f'QPushButton {{ background: {hex_color}; color: {fg}; '
            'font-family: Consolas, monospace; font-weight: 600; border: 1px solid #3c3857; '
            'border-radius: 6px; padding: 3px 8px; min-height: 22px; }'
        )

    def _pick_caption_color(self, *, outline: bool):
        current = self._caption_outline_color_value if outline else self._caption_color_value
        title = tr('Choose subtitle outline color') if outline else tr('Choose subtitle text color')
        picked = QColorDialog.getColor(QColor(current), self, title)
        if not picked.isValid():
            return
        hex_val = picked.name().upper()
        if outline:
            self._caption_outline_color_value = hex_val
            self._style_caption_color_button(self.caption_outline_color_button, hex_val)
        else:
            self._caption_color_value = hex_val
            self._style_caption_color_button(self.caption_color_button, hex_val)
        self._update_caption_style_preview()

    def _update_caption_style_preview(self, *_):
        if not hasattr(self, 'caption_style_preview'):
            return
        anim_key = self.caption_animation.currentData() if hasattr(self, 'caption_animation') else 'none'
        karaoke = anim_key == 'karaoke'
        self.caption_karaoke_note.setVisible(karaoke)
        self.caption_animation_frames.setEnabled(anim_key not in ('none', 'karaoke'))
        anim_badge = ''
        if karaoke:
            anim_badge = tr('Karaoke')
        elif anim_key and anim_key != 'none':
            anim_badge = f'{self.caption_animation.currentText()} · {self.caption_animation_frames.value()}f'
        sample = self.caption_text.toPlainText()
        self.caption_style_preview.set_style_preview(
            text=sample,
            font_family=self.caption_font.text().strip(),
            font_size=self.caption_size.value(),
            color=self._caption_color_value,
            outline_color=self._caption_outline_color_value,
            outline_width=self.caption_outline_width.value(),
            animation_label=anim_badge,
        )

    def choose_caption_karaoke_color(self):
        chosen = QColorDialog.getColor(QColor(self._caption_karaoke_color_value), self, tr('Karaoke highlight'))
        if chosen.isValid():
            self._caption_karaoke_color_value = chosen.name().upper()
            self._style_caption_color_button(self.caption_karaoke_color_btn, self._caption_karaoke_color_value)

    def apply_caption_style(self):
        extra = {}
        if hasattr(self, 'caption_box_enabled'):
            extra.update(
                box_enabled=self.caption_box_enabled.isChecked(),
                shadow_enabled=self.caption_shadow_enabled.isChecked(),
                karaoke_highlight_color=self._caption_karaoke_color_value,
            )
        self.edit(lambda: self.editor.update_caption_style(
            font_family=self.caption_font.text().strip(), font_size=self.caption_size.value(),
            color=self._caption_color_value, outline_color=self._caption_outline_color_value,
            outline_width=self.caption_outline_width.value(),
            margin_bottom=self.caption_margin.value(),
            offset_x=self.caption_offset_x.value() if hasattr(self, 'caption_offset_x') else 0,
            font_directory=self.caption_font_directory.text().strip(),
            safe_margin_percent=self.caption_safe_margin.value(), max_lines=self.caption_max_lines.value(),
            animation=self.caption_animation.currentData() or 'none',
            animation_frames=self.caption_animation_frames.value(), **extra))

    def _populate_caption_quick_tools(self, *_):
        if not hasattr(self, 'caption_quick_tools'):
            return
        specs = (
            ('new_cap', tr('New text'), tr('Add caption at playhead')),
            ('ai_asr', tr('Auto captions'), tr('Generate captions')),
            ('split_long', tr('Smart split'), tr('Auto-split long captions')),
            ('srt_import', tr('Import SRT'), tr('Import SRT…')),
        )
        self.caption_quick_tools.clear()
        for key, label, tip in specs:
            item = QListWidgetItem(tool_card_icon(key), label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(tip)
            self.caption_quick_tools.addItem(item)
        self.caption_quick_tools.reflow()
        self._refresh_caption_quick_tools()

    def _refresh_caption_quick_tools(self):
        gallery = getattr(self, 'caption_quick_tools', None)
        if gallery is None:
            return
        can_asr = bool(hasattr(self, 'asr_button') and self.asr_button.isEnabled())
        for i in range(gallery.count()):
            item = gallery.item(i)
            key = str(item.data(Qt.ItemDataRole.UserRole) or '')
            item.setData(ITEM_ENABLED, can_asr if key == 'ai_asr' else True)
        gallery.viewport().update()

    def _trigger_caption_quick_tool(self, key: str):
        if key == 'new_cap':
            self.quick_add_caption_at_playhead()
        elif key == 'ai_asr':
            self.transcribe_selected()
        elif key == 'split_long':
            self.auto_split_long_captions_ui()
        elif key == 'srt_import':
            self.import_srt()

    def quick_add_caption_at_playhead(self):
        self.open_asset_panel(self.captions_panel)
        start = max(0, int(self.timeline.playhead))
        # Never use another cue's text (or its staged edits) as a new
        # subtitle. A rejected insertion must not mutate even the empty form.
        fields = self._cue_fields() if self._caption_fields_cue is None else _CueFields.saved(None)
        text = fields.text if fields.text.strip() else str(tr('New subtitle'))
        if not self._insert_caption(replace(fields, start=start, text=text)):
            return
        self.caption_text.setFocus()
        self.caption_text.selectAll()

    def _populate_caption_style_gallery(self, *_):
        if not hasattr(self, 'caption_style_gallery'):
            return
        cur_key = ''
        cur_item = self.caption_style_gallery.currentItem()
        if cur_item is not None:
            cur_key = str(cur_item.data(Qt.ItemDataRole.UserRole) or '')
        specs = (
            ('viral_yellow', tr('Viral Yellow'), tr('Bilibili / Douyin Yellow')),
            ('cinema_white', tr('Cinema White'), tr('Cinema Crisp White')),
            ('anime_lavender', tr('Anime Glow'), tr('Anime Lavender Glow')),
            ('variety_bold', tr('Variety Bold'), tr('Variety Bold Large')),
            ('cyber_cyan', tr('Cyber Cyan'), tr('Cyberpunk Cyan Neon')),
            ('makoto_sky', tr('Makoto Sky'), tr('Makoto Sky Anime')),
            ('sunset_gold', tr('Sunset Gold'), tr('Sunset Warm Gold')),
            ('minimal_doc', tr('Minimal Doc'), tr('Minimal Documentary')),
            ('neon_magenta', tr('Neon Pink'), tr('Neon Magenta Glow')),
            ('black_gold', tr('Black Gold'), tr('Black & Gold Luxury')),
            ('electric_lime', tr('Acid Lime'), tr('Electric Lime Pop')),
            ('flame_red', tr('Flame Red'), tr('Anime Flame Red')),
            ('sakura_pink', tr('Sakura Pink'), tr('Sakura Sweet Pink')),
            ('retro_film', tr('Retro Film'), tr('Retro Film Yellow')),
            ('ice_crystal', tr('Ice Blue'), tr('Ice Crystal Blue')),
            ('ink_china', tr('Ink Classic'), tr('Chinese Ink Classic')),
        )
        self.caption_style_gallery.blockSignals(True)
        self.caption_style_gallery.clear()
        for idx, (key, short, full) in enumerate(specs):
            item = QListWidgetItem(caption_style_icon(key), short)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(f'{full}\n{tr("Click to apply subtitle style")}')
            self.caption_style_gallery.addItem(item)
            if key == cur_key:
                self.caption_style_gallery.setCurrentRow(idx)
        self.caption_style_gallery.blockSignals(False)
        self.caption_style_gallery.reflow()

    def _on_caption_style_activated(self, item):
        if item is None:
            return
        key = str(item.data(Qt.ItemDataRole.UserRole) or '')
        idx = self.caption_style_preset.findData(key)
        if idx >= 0:
            self.caption_style_preset.setCurrentIndex(idx)

    def _on_caption_style_add(self):
        self._on_caption_style_activated(self.caption_style_gallery.currentItem())

    def _populate_caption_anim_gallery(self, *_):
        if not hasattr(self, 'caption_anim_gallery'):
            return
        gallery = self.caption_anim_gallery
        gallery.blockSignals(True)
        gallery.clear()
        for key, short, full in _animation_options():
            item = QListWidgetItem(caption_animation_icon(key), short)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(f'{full}\n{tr("Click to choose; double-click to apply")}')
            gallery.addItem(item)
        gallery.blockSignals(False)
        self._sync_animation_card()
        gallery.reflow()

    def _sync_animation_card(self):
        gallery = self.caption_anim_gallery
        key = self.caption_animation.currentData()
        for row in range(gallery.count()):
            if gallery.item(row).data(Qt.ItemDataRole.UserRole) == key:
                if row != gallery.currentRow():
                    blocked = gallery.blockSignals(True)
                    gallery.setCurrentRow(row)
                    gallery.blockSignals(blocked)
                return

    def _on_caption_anim_gallery_selected(self, row: int):
        if row >= 0:
            key = self.caption_anim_gallery.item(row).data(Qt.ItemDataRole.UserRole)
            index = self.caption_animation.findData(key)
            if index >= 0:
                self.caption_animation.setCurrentIndex(index)

    def _on_caption_animation_synced(self, row: int):
        self._sync_animation_card()
        self._update_caption_style_preview()

    def _apply_caption_style_preset(self, *_):
        preset = self.caption_style_preset.currentData()
        if not preset:
            return
        if hasattr(self, 'caption_style_gallery'):
            self.caption_style_gallery.blockSignals(True)
            for i in range(self.caption_style_gallery.count()):
                if self.caption_style_gallery.item(i).data(Qt.ItemDataRole.UserRole) == preset:
                    self.caption_style_gallery.setCurrentRow(i)
                    break
            self.caption_style_gallery.blockSignals(False)
        self.caption_style_preset.blockSignals(True)
        self.caption_style_preset.setCurrentIndex(0)
        self.caption_style_preset.blockSignals(False)
        presets = {
            'viral_yellow': dict(font_size=52, color='#FFE600', outline_color='#000000', outline_width=4, margin_bottom=64, animation='pop_in', animation_frames=8),
            'cinema_white': dict(font_size=38, color='#FFFFFF', outline_color='#101014', outline_width=2, margin_bottom=44, animation='fade', animation_frames=8),
            'anime_lavender': dict(font_size=46, color='#F6F0FF', outline_color='#5C3CC4', outline_width=3, margin_bottom=52, animation='slide_up', animation_frames=8),
            'variety_bold': dict(font_size=62, color='#FFFFFF', outline_color='#D92B4B', outline_width=5, margin_bottom=72, animation='pop_in', animation_frames=7),
            'cyber_cyan': dict(font_size=50, color='#7CF8FF', outline_color='#1A1040', outline_width=4, margin_bottom=58, animation='typewriter', animation_frames=10),
            'makoto_sky': dict(font_size=44, color='#FFFFFF', outline_color='#2E7BB8', outline_width=3, margin_bottom=48, animation='slide_up', animation_frames=9),
            'sunset_gold': dict(font_size=46, color='#FFD89B', outline_color='#5A2218', outline_width=3, margin_bottom=52, animation='fade', animation_frames=8),
            'minimal_doc': dict(font_size=34, color='#F5F5F7', outline_color='#000000', outline_width=1, margin_bottom=36, animation='none', animation_frames=8),
            'neon_magenta': dict(font_size=50, color='#FF78E8', outline_color='#4B0E6E', outline_width=4, margin_bottom=58, animation='glitch_in', animation_frames=9),
            'black_gold': dict(font_size=44, color='#F5D27A', outline_color='#16120B', outline_width=3, margin_bottom=48, animation='zoom_in', animation_frames=10),
            'electric_lime': dict(font_size=54, color='#B4FF39', outline_color='#0B2B14', outline_width=4, margin_bottom=64, animation='pop_in', animation_frames=7),
            'flame_red': dict(font_size=56, color='#FF643B', outline_color='#2E0804', outline_width=5, margin_bottom=64, animation='slide_left', animation_frames=8),
            'sakura_pink': dict(font_size=46, color='#FFD6EB', outline_color='#D44A8A', outline_width=4, margin_bottom=54, animation='slide_up', animation_frames=9),
            'retro_film': dict(font_size=42, color='#F2D074', outline_color='#3D2712', outline_width=3, margin_bottom=46, animation='fade', animation_frames=10),
            'ice_crystal': dict(font_size=48, color='#DDF8FF', outline_color='#1C6CA8', outline_width=3, margin_bottom=54, animation='slide_right', animation_frames=8),
            'ink_china': dict(font_size=44, color='#F7F1E1', outline_color='#2A241E', outline_width=3, margin_bottom=46, animation='fade', animation_frames=12),
        }
        if preset not in presets:
            return
        if all(getattr(self.project.caption_style, k, None) == v for k, v in presets[preset].items()):
            return
        self.edit(lambda: self.editor.update_caption_style(**presets[preset]))

    def auto_split_long_captions_ui(self):
        count = self.edit(lambda: self.editor.auto_split_long_captions(max_chars=18))
        if count:
            self.statusBar().showMessage(tr('Split {count} long captions into crisp short cues.', count=count), 6000)

    def choose_caption_font_directory(self):
        path = QFileDialog.getExistingDirectory(self, tr("Choose local caption fonts"))
        if path: self.caption_font_directory.setText(path)

    def import_caption_batch(self, captions):
        if not captions:
            QMessageBox.information(self, tr('No captions'), tr('No caption cues were found.')); return
        validate_captions(captions)
        replace = False
        try:
            validate_captions([*self.project.captions, *captions])
        except ValueError as exc:
            # Never infer that overlapping imported text can replace user work.
            if not self.project.captions: raise
            editor, project = self.editor, self.project
            reviewed = editor.revision, self.revision, self._preview_tab_epoch
            answer = QMessageBox.question(self, tr('Replace subtitle track?'), tr('{error}\n\nReplace ALL existing captions with this import? This is one undoable edit.', error=tr_error(exc)), QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes or self.closing:
                return
            # Recognition may add subtitles inside the question's event loop.
            if (self.editor is not editor or self.project is not project
                    or not self._preview_tab_is_current()
                    or reviewed != (editor.revision, self.revision, self._preview_tab_epoch)):
                self.statusBar().showMessage(tr(
                    'Subtitles were not replaced because the project changed. Review the timeline and import again.'), 8000)
                return
            replace = True
        self.edit(lambda: self.editor.import_captions(captions, replace=replace))

    def add_recognized_captions(self, captions):
        """Append only nonconflicting cues. Recognition never replaces edits."""
        if not captions:
            QMessageBox.information(self, tr('No captions'), tr('No caption cues were found.'))
            return
        validate_captions(captions)
        existing = sorted(self.project.captions, key=lambda cue: cue.start)
        pending = []
        index = 0
        for cue in sorted(captions, key=lambda cue: cue.start):
            # These are half-open frame ranges: touching an edge is not overlap.
            while index < len(existing) and existing[index].end <= cue.start:
                index += 1
            if index == len(existing) or cue.end <= existing[index].start:
                pending.append(cue)

        skipped = len(captions) - len(pending)
        if not pending:
            self.statusBar().showMessage(tr(
                'Skipped {skipped} generated captions because they overlap existing subtitles. Existing subtitles were kept.',
                skipped=skipped), 12000)
            return

        # A capacity or ID error is not a conflict and must not offer replacement.
        validate_captions([*existing, *pending])
        revision = self.editor.revision
        self.edit(lambda: self.editor.import_captions(pending))
        if self.editor.revision == revision:
            return
        if skipped:
            message = tr('Added {added} captions; skipped {skipped} that overlap existing subtitles.',
                         added=len(pending), skipped=skipped)
        else:
            message = tr('Added {added} captions.', added=len(pending))
        self.statusBar().showMessage(message, 12000)

    def import_srt(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Import UTF-8 subtitles'), '', 'SubRip (*.srt)')
        if not path: return
        try: self.import_caption_batch(read_srt(path, self.project.fps))
        except Exception as exc: QMessageBox.warning(self, tr('Cannot import subtitles'), tr_error(exc))

    def export_srt(self):
        if self.closing or not self._preview_tab_is_current():
            return
        editor, project = self.editor, self.project
        reviewed = editor.revision, self.revision, self._preview_tab_epoch
        for number, cue in enumerate(sorted(project.captions, key=lambda c: c.start), 1):
            if not srt_has_blank_line(cue.text):
                continue
            message = tr('Caption {number} at {time} contains a blank line. Remove the blank line before exporting SRT.',
                         number=number, time=srt_frame_time(cue.start, project.fps))
            answer = QMessageBox.question(
                self, tr('Cannot export subtitles'), message + '\n\n' + tr('Locate this caption?'),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if (answer == QMessageBox.StandardButton.Yes and not self.closing
                    and self.editor is editor and self.project is project
                    and self._preview_tab_is_current()
                    and reviewed == (editor.revision, self.revision, self._preview_tab_epoch)):
                selected = self.selected_caption()
                if (selected is None or selected.id != cue.id) and self._caption_has_unapplied_changes():
                    self.statusBar().showMessage(
                        tr('Apply the current caption changes before locating another caption.'), 7000)
                    return
                self.select_caption(cue.id)
                item = self.caption_list.currentItem()
                if item and item.data(Qt.ItemDataRole.UserRole) == cue.id:
                    self.caption_list.scrollToItem(item)
                    self.locate_selected_caption()
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr('Export subtitles to a new file'), '', 'SubRip (*.srt)',
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path or self.closing:
            return
        # An ASR result can edit the project during the dialog's event loop.
        if (self.editor is not editor or self.project is not project
                or not self._preview_tab_is_current()
                or reviewed != (editor.revision, self.revision, self._preview_tab_epoch)):
            self.statusBar().showMessage(tr(
                'The project changed while export was open. Review the timeline and start export again.'), 7000)
            return
        target = Path(path)
        if target.suffix.lower() != '.srt':
            target = target.with_name(target.name + '.srt')
        try:
            write_srt(target, project.captions, project.fps)
            self.statusBar().showMessage(tr('Subtitles saved: {path}', path=str(target)), 12000)
        except FileExistsError:
            QMessageBox.warning(self, tr('Cannot export subtitles'), tr(
                'This editor does not overwrite exports or source files. Choose a new filename.'))
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot export subtitles'), tr_error(exc))

    def choose_asr_file(self, field):
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose existing local file'))
        if path: field.setText(path)

    def _asr_bin_changed(self, *_):
        self._asr_bin_generation += 1

    def transcribe_selected(self):
        if self.closing or any(getattr(self, name, None) for name in
                               ('asr_job', 'tts_job', 'assistant_job', 'semantic_job')):
            return
        try:
            from .asr import ASRConfig, transcribe
            bin_generation = self._asr_bin_generation
            clip = copy.deepcopy(self.selected_clip()) if self.asr_source.currentIndex() == 0 else None
            if self.asr_source.currentIndex() == 0:
                if clip is None: raise ValueError('Select a timeline clip to transcribe.')
                media_id = clip.media_id
            else:
                item = self.bin.currentItem()
                if not item: raise ValueError('Select a source in the media bin.')
                media_id = item.data(Qt.ItemDataRole.UserRole)
            media = next(m for m in self.project.media if m.id == media_id)
            if not media.has_audio: raise ValueError('This source has no audio stream to transcribe.')
            runtime_text, model_text = self.asr_runtime.text().strip(), self.asr_model.text().strip()
            language = self.asr_language.text().strip() or 'auto'
            from .model_consumer import CLI, CaptionGuard, manual_runtime_snapshot, selected_pack, verify_selected
            pack = selected_pack(self, check_disk=True)
            config = None
            if pack and not runtime_text:
                raise ValueError(CLI)
            if runtime_text or model_text:
                if not (runtime_text and model_text):
                    raise ValueError('Choose both local transcription files, or clear both fields to use the installed model.')
                runtime, model = Path(runtime_text).expanduser(), Path(model_text).expanduser()
                if not pack and (not runtime.is_file() or not model.is_file()):
                    raise ValueError('Choose an existing whisper.cpp runtime and model file first. Nothing is downloaded automatically.')
                config = ASRConfig(runtime_path=runtime, model_path=model, language=language, threads=4)
            source_duration = self.project.media_frames(media)
            if source_duration < 1:
                raise ValueError("Source is shorter than one full project frame.")
            project_context = self.editor, self.project, self.revision
            tab_epoch = self._preview_tab_epoch
            fps = self.project.fps; source = media.path
            selection_context = (self.selected_clip_ids, self.selection_generation)
            settings_key = (self.asr_runtime.text(), self.asr_model.text(),
                            self.asr_language.text(), self.asr_source.currentIndex())
            if pack:
                # An approved data file does not authorize an arbitrary executable.
                # Prompt once per job, with a non-interpreted, complete path.
                runtime_id = manual_runtime_snapshot(runtime)
                question = QMessageBox(self)
                question.setIcon(QMessageBox.Icon.Warning)
                question.setTextFormat(Qt.TextFormat.PlainText)
                question.setWindowTitle(tr('Trust this speech runtime for one transcription?'))
                question.setText(tr('CutCat has not verified this program or its libraries. It will run with your permissions and access the extracted audio. Continue only if you trust the source.'))
                question.setInformativeText(str(runtime))
                question.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                question.setDefaultButton(QMessageBox.StandardButton.No)
                answer = question.exec()
                question.deleteLater()
                if (answer != QMessageBox.StandardButton.Yes or self.closing or getattr(self, 'asr_job', None)
                        or settings_key != (self.asr_runtime.text(), self.asr_model.text(),
                                            self.asr_language.text(), self.asr_source.currentIndex())
                        or project_context != (self.editor, self.project, self.revision)
                        or tab_epoch != self._preview_tab_epoch or not self._preview_tab_is_current()
                        or (clip is not None and selection_context != (self.selected_clip_ids, self.selection_generation))
                        or (clip is None and bin_generation != self._asr_bin_generation)):
                    return
            def operation(cancel, progress):
                bounds = ({'source_start': clip.source_in / fps,
                           'source_end': clip.source_out / fps} if clip else {})
                resolved = config
                if resolved is None:
                    from .asr_builtin import packaged_asr_config
                    resolved = replace(packaged_asr_config(cancel), language=language)
                elif pack:
                    guard = CaptionGuard(runtime, runtime_id, model, verify_selected(model, cancel))
                    guard.check()
                    resolved = replace(config, caption_guard=guard)
                segments = transcribe(source, resolved, progress=progress, cancel=cancel, **bounds)
                collapsed = []
                captions = segments_to_captions(segments, fps, time_map=clip.timing if clip else None,
                                               duration=clip.duration if clip else source_duration,
                                               start=clip.start if clip else 0, collapsed=collapsed)
                return captions, len(collapsed)
            def success(result):
                if (self.editor is not project_context[0] or self.project is not project_context[1]
                        or self.revision != project_context[2]
                        or self._preview_tab_epoch != tab_epoch or not self._preview_tab_is_current()):
                    QMessageBox.warning(self, tr('Transcript is stale'), tr('The project changed during transcription. No captions were added. Run transcription again for the current edit.')); return
                if clip is not None and (self.active_selection_type != 'clip' or
                        selection_context != (self.selected_clip_ids, self.selection_generation)):
                    QMessageBox.warning(self, tr('Transcript is stale'), tr('The project changed during transcription. No captions were added. Run transcription again for the current edit.')); return
                if clip is None and bin_generation != self._asr_bin_generation:
                    QMessageBox.warning(self, tr('Transcript is stale'), tr('The project changed during transcription. No captions were added. Run transcription again for the current edit.')); return
                current_settings = (self.asr_runtime.text(), self.asr_model.text(),
                                    self.asr_language.text(), self.asr_source.currentIndex())
                if settings_key != current_settings:
                    QMessageBox.warning(self, tr('Transcript is stale'), tr('Transcription settings changed. No captions were added. Run transcription again with the current settings.')); return
                captions, collapsed_count = result
                try:
                    if captions or not collapsed_count:
                        self.add_recognized_captions(captions)
                    if collapsed_count:
                        QMessageBox.information(self, tr('Recognition timing'), tr('{count} recognition cue(s) were shorter than one output frame after speed mapping and were omitted. Review the generated captions.', count=collapsed_count))
                except Exception as exc: QMessageBox.warning(self, tr('Cannot add transcript'), tr_error(exc))
            self.start_job(tr('Transcribing locally…'), operation, success, 'asr')
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot transcribe'), tr_error(exc))

    def _tts_pack_key(self):
        return str(Path(self.tts_model.text().strip()).expanduser().resolve()), self.tts_pack.currentData()

    def invalidate_tts_pack(self, *_):
        self._tts_verified_pack = None
        self._tts_verify_request += 1
        self.close_tts_preview()
        self.tts_pack_status.setText(tr('Select a folder and verify it before choosing a voice.'))
        self.update_tts_controls()

    def tts_pack_changed(self, *_):
        from .voice_catalog import get_pack
        self.invalidate_tts_pack()
        pack = get_pack(self.tts_pack.currentData())
        self.tts_pack_info.setText(tts_pack_notice(pack))
        self.tts_pack_info._fit_wrapped_height()
        self.tts_voice.blockSignals(True); self.tts_voice.clear(); self.tts_voice.blockSignals(False)
        self.tts_origin.blockSignals(True); self.tts_origin.clear(); self.tts_origin.addItem(tr('All voice origins'), '')
        for origin in dict.fromkeys(v.origin for v in pack.voices): self.tts_origin.addItem(tr(origin), origin)
        self.tts_origin.blockSignals(False)
        self.refresh_tts_voices()

    def refresh_tts_voices(self, *_):
        from .voice_catalog import filter_voices
        previous = self.tts_voice.currentData()
        voices = filter_voices(self.tts_pack.currentData(), origin=self.tts_origin.currentData() or '',
                               text_language=self.tts_language.currentData() or '', favorites=self.tts_favorites,
                               favorites_only=self.tts_favorites_only.isChecked())
        self.tts_voice.blockSignals(True); self.tts_voice.clear()
        for voice in voices: self.tts_voice.addItem(tr('{favorite}{name} · {origin} · #{voice_id}', favorite='★ ' if voice.key in self.tts_favorites else '', name=voice.name, origin=tr(voice.origin), voice_id=voice.voice_id), voice.voice_id)
        index = self.tts_voice.findData(previous)
        self.tts_voice.setCurrentIndex(index if index >= 0 else (0 if voices else -1))
        self.tts_voice.blockSignals(False); self.tts_voice_changed()

    def tts_voice_changed(self, *_):
        from .voice_catalog import get_voice
        self.close_tts_preview()
        voice_id = self.tts_voice.currentData()
        if voice_id is None:
            self.tts_voice_name.setText(tr('No voices match these filters.'))
            self.tts_favorite_button.setText(tr('☆ Favorite'))
        else:
            voice = get_voice(self.tts_pack.currentData(), voice_id)
            self.tts_voice_name.setText(tr('{version} / {name} · accepts English and Chinese text', version=voice.pack_version, name=voice.name))
            self.tts_favorite_button.setText(tr('★ Unfavorite') if voice.key in self.tts_favorites else tr('☆ Favorite'))
        self.update_tts_controls()

    def toggle_tts_favorite(self):
        from .voice_catalog import get_voice
        if self.tts_voice.currentData() is None: return
        voice = get_voice(self.tts_pack.currentData(), self.tts_voice.currentData())
        if voice.key in self.tts_favorites: self.tts_favorites.remove(voice.key)
        else: self.tts_favorites.add(voice.key)
        self.tts_settings.setValue('favorites', json.dumps(sorted(self.tts_favorites)))
        self.tts_settings.sync(); self.refresh_tts_voices()

    def update_tts_controls(self):
        if not hasattr(self, 'tts_preview_button'): return
        idle = self.tts_job is None
        inference_idle = idle and not any(getattr(self, key, None) for key in ('assistant_job', 'semantic_job', 'asr_job'))
        valid = self._tts_verified_pack == self._tts_pack_key()
        selected = self.tts_voice.currentData() is not None
        for widget in (self.tts_model, self.tts_choose_button, self.tts_pack): widget.setEnabled(idle)
        self.tts_verify_button.setEnabled(idle and bool(self.tts_model.text().strip()))
        for widget in (self.tts_origin, self.tts_language, self.tts_favorites_only, self.tts_voice): widget.setEnabled(idle and valid)
        self.tts_favorite_button.setEnabled(idle and valid and selected)
        self.tts_preview_text.setEnabled(idle); self.tts_speed.setEnabled(idle); self.tts_pause.setEnabled(idle); self.tts_copy_preview_button.setEnabled(idle)
        self.tts_preview_button.setEnabled(inference_idle and valid and selected)
        self.tts_button.setEnabled(inference_idle and valid and selected)
        self.tts_preview_play_button.setEnabled(idle and self.tts_preview_path is not None)
        self.tts_preview_stop_button.setEnabled(self._tts_preview_task is not None or self.tts_preview_path is not None)

    def choose_tts_model(self):
        path = QFileDialog.getExistingDirectory(self, tr('Choose an existing local TTS pack'))
        if path: self.tts_model.setText(path)

    def verify_tts_pack(self):
        if self.tts_job: return
        from .tts import validate_pack
        from .voice_catalog import get_pack
        key = self._tts_pack_key()
        if not self.tts_model.text().strip(): return
        self.invalidate_tts_pack()
        request = self._tts_verify_request
        self.tts_pack_status.setText(tr('Verifying the complete local pack and optional runtime…'))
        def operation(cancel, progress):
            progress(0)
            result = validate_pack(*key, cancel=cancel)
            progress(1); return result
        def success(result):
            if request != self._tts_verify_request or result != self._tts_pack_key(): return
            self._tts_verified_pack = result
            self.tts_pack_status.setText(tr('Verified local {name} assets and optional runtime. No assets were downloaded. Listening quality is not certified.', name=get_pack(result[1]).display_name))
        job = self.start_job(tr('Verifying local voice pack…'), operation, success, 'tts')
        job.failed.connect(lambda _: self.tts_pack_status.setText(tr('Verification failed. Check the folder, version and installed runtime.')) if request == self._tts_verify_request else None)
        job.finished.connect(lambda: self.tts_pack_status.setText(tr('Verification canceled. Voices remain disabled.')) if request == self._tts_verify_request and job.cancel.is_set() else None)

    def _tts_config(self):
        from .tts import TTSConfig
        if not self.tts_model.text().strip() or not Path(self.tts_model.text().strip()).expanduser().is_dir():
            raise ValueError('Choose an existing local TTS model-pack folder. Nothing is downloaded.')
        if self._tts_verified_pack != self._tts_pack_key():
            raise ValueError('Verify the selected local pack and runtime first.')
        if self.tts_voice.currentData() is None: raise ValueError('Choose a documented voice in the browser.')
        return TTSConfig(model_dir=self._tts_pack_key()[0], voice_id=self.tts_voice.currentData(),
                         speed=self.tts_speed.value(), threads=2, pack_version=self.tts_pack.currentData(), silence_scale=self.tts_pause.value() / 100)

    def copy_caption_to_audition(self):
        self.tts_preview_text.setPlainText(self.caption_text.toPlainText())

    def invalidate_tts_audition(self, *_):
        self.close_tts_preview()
        self.tts_preview_status.setText(tr('Audition settings changed. Generate a new audition to hear them.'))
        self.update_tts_controls()

    def close_tts_preview(self):
        if not hasattr(self, 'tts_preview_player'): return
        self._tts_preview_request += 1
        if self._tts_preview_task is not None: self._tts_preview_task.cancel.set()
        self.tts_preview_player.stop(); self.tts_preview_player.setSource(QUrl())
        if self.tts_preview_path is not None:
            # Only this owned audition path is removed; user-saved takes are never touched.
            path = Path(self.tts_preview_path)
            if path.parent == self.cache / 'voice-auditions':
                try: path.unlink(missing_ok=True)
                except OSError: pass  # Some native players release their file handle asynchronously.
            self.tts_preview_path = None

    def stop_tts_preview(self):
        if self._tts_preview_task is not None: self._tts_preview_task.cancel.set()
        self.tts_preview_player.stop()
        self.tts_preview_status.setText(tr('Audition stopped. The timeline is unchanged.'))

    def tts_preview_error(self, *_):
        self.tts_preview_status.setText(tr('Local audition playback: {error}', error=tr_error(self.tts_preview_player.errorString())))

    def play_tts_preview(self):
        if hasattr(self, "sound_audition"): self.sound_audition.stop()
        if self.tts_preview_path is None or not Path(self.tts_preview_path).is_file(): return
        if not QMediaDevices.audioOutputs():
            self.tts_preview_status.setText(tr('Full audition is ready, but no local audio output device is available. Connect a device, then replay.'))
            return
        self.quick_monitor.stop(keep_picture=True)
        self.player.pause()
        self.tts_preview_player.setSource(QUrl.fromLocalFile(str(self.tts_preview_path)))
        self.tts_preview_player.setPosition(0); self.tts_preview_player.play()

    def review_tts_text(self, text):
        from .tts_text_review import reading_warnings
        from .voice_catalog import get_pack
        pack = get_pack(self.tts_pack.currentData())
        if len(text) > pack.max_text_chars:
            QMessageBox.warning(self, tr('Text exceeds this pack’s limit'),
                tr('{name} accepts at most {limit} characters per audition or saved take. Shorten the reading text explicitly or choose another pack. Nothing was truncated or generated.',
                   name=pack.display_name, limit=pack.max_text_chars))
            return False
        warnings = reading_warnings(text)
        if not warnings:
            return True
        message = '\n\n'.join(tr(warning) for warning in warnings)
        message += '\n\n' + tr('Continue with the original reading text? No text or subtitles will be changed automatically.')
        return QMessageBox.question(self, tr('Review speech pronunciation'), message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def preview_tts_voice(self):
        if self.tts_job: return
        try:
            from .tts import synthesize
            from .model import normalize_caption_text
            config = self._tts_config()
            text = normalize_caption_text(self.tts_preview_text.toPlainText())
            if not self.review_tts_text(text): return
            self.close_tts_preview()
            request = self._tts_preview_request
            directory = self.cache / 'voice-auditions'; directory.mkdir(exist_ok=True)
            target = directory / (uuid4().hex + '.wav')
            self.tts_preview_status.setText(tr('Generating the full audition locally…'))
            completed = []
            def operation(cancel, progress):
                try: return synthesize(text, config, str(target), progress=progress, cancel=cancel)
                except Exception:
                    target.unlink(missing_ok=True); raise
            def success(result):
                if request != self._tts_preview_request: return
                completed.append(True); self.tts_preview_path = target
                self.tts_preview_status.setText(tr('Full audition: {duration:.3f}s · {version} / voice {voice_id}. Timeline unchanged.', duration=result.duration, version=config.pack_version, voice_id=config.voice_id))
                self.play_tts_preview()
            def before_start(job):
                self._tts_preview_task = job
                def finished():
                    if self._tts_preview_task is job: self._tts_preview_task = None
                    if not completed:
                        target.unlink(missing_ok=True)
                        self.tts_preview_status.setText(tr('Audition canceled.') if job.cancel.is_set() else tr('Audition failed. Check the reported error and try again.'))
                    self.update_tts_controls()
                job.finished.connect(finished)
            self.start_job(tr('Auditioning local voice…'), operation, success, 'tts', before_start=before_start)
            self.update_tts_controls()
        except Exception as exc:
            self.tts_preview_status.setText(tr_error(exc))
            QMessageBox.warning(self, tr('Cannot audition voice'), tr_error(exc))

    def speak_selected(self):
        if self.tts_job: return
        try:
            from .tts import TTSConfig, synthesize
            from .model import Media, SpeechProvenance, normalize_caption_text
            caption = copy.deepcopy(self.selected_caption())
            if caption is None: raise ValueError('Select a subtitle to read first.')
            text = normalize_caption_text(self.caption_text.toPlainText())
            model = Path(self.tts_model.text().strip()).expanduser()
            if not self.tts_model.text().strip() or not model.is_dir():
                raise ValueError('Choose an existing local TTS model-pack folder. Nothing is downloaded.')
            track = self.tts_track.currentData()
            if track not in (2, 3): raise ValueError('Choose Music 1 or Music 2 as the destination audio lane.')
            config = self._tts_config()
            if not self.review_tts_text(text): return
            path, _ = QFileDialog.getSaveFileName(self, tr('Save generated voice to a NEW WAV'), '', tr('Wave audio (*.wav)'))
            if not path: return
            target = Path(path).expanduser().resolve()
            if target.suffix.lower() != '.wav': raise ValueError('Choose a new filename ending in .wav.')
            protected = {Path(m.path).resolve() for m in self.project.media}
            if self.project_path: protected.add(Path(self.project_path).resolve())
            if target in protected or target.exists(): raise ValueError('Voice output must be a new file. Existing files and project sources cannot be overwritten.')
            if target.is_relative_to(self.cache.resolve()): raise ValueError('Choose a durable media folder outside the temporary preview cache.')
            revision = self.revision
            editor, fps = self.editor, self.project.fps
            def operation(cancel, progress):
                result = synthesize(text, config, str(target), progress=progress, cancel=cancel)
                details = asdict(result.provenance) if is_dataclass(result.provenance) else dict(result.provenance)
                details.update(source_caption_id=caption.id, source_start=caption.start, source_duration=caption.duration)
                provenance = SpeechProvenance(**details)
                return Media(uuid4().hex, str(result.path), target.name, result.duration, has_video=False, has_audio=True, speech_provenance=provenance)
            def success(media):
                self.tts_status.setText(tr('Saved full voice: {path}', path=media.path))
                if self.revision != revision or self.editor is not editor or self.project.fps != fps:
                    QMessageBox.warning(self, tr('Voice saved; project changed'), tr('The project changed during synthesis. No audio was inserted. The full WAV remains saved at:\n{path}\nGenerate a new take for the current caption.', path=media.path)); return
                self.pending_speech = (media, caption, revision)
                self._pending_speech_context = _PendingSpeechContext(
                    editor, fps, self.pending_speech, _caption_snapshot(caption),
                    json.dumps(asdict(media), sort_keys=True))
                self.insert_pending_speech(track=track)
            self.start_job(tr('Generating local voice…'), operation, success, 'tts')
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot generate voice'), tr_error(exc))

    def _pending_speech_matches(self, pending):
        context = getattr(self, '_pending_speech_context', None)
        if (self.pending_speech is not pending or context is None or context.pending is not pending
                or self.editor is not context.editor or self.project.fps != context.fps):
            return False
        media, caption, _ = pending
        current = next((cue for cue in self.project.captions if cue.id == caption.id), None)
        return (current is not None and _caption_snapshot(current) == context.caption
                and _caption_snapshot(caption) == context.caption
                and json.dumps(asdict(media), sort_keys=True) == context.media)

    def _discard_pending_speech(self, pending):
        # Never discard a newer take created while a modal dialog was open.
        if self.pending_speech is pending:
            self.pending_speech = None
            self._pending_speech_context = None
        self.update_playback_controls()

    def _verify_pending_speech_file(self, media):
        from .tts import _hash
        try:
            if _hash(Path(media.path), None) == media.speech_provenance.output_sha256.lower():
                return True
        except (OSError, ValueError):
            pass
        QMessageBox.warning(self, tr('Cannot insert saved voice'), tr('The saved WAV is missing, changed or cannot be verified. No audio was inserted. Restore the original WAV and retry:\n{path}', path=media.path))
        self.update_playback_controls()
        return False

    def insert_pending_speech(self, checked=False, *, track=None):
        pending = self.pending_speech
        if pending is None: return
        media, caption, original_revision = pending
        if not self._pending_speech_matches(pending):
            QMessageBox.warning(self, tr('Saved voice is stale'), tr('The project session, frame rate or original caption changed. No audio was inserted. The WAV is preserved at:\n{path}\nGenerate a new take for the current caption.', path=media.path))
            self._discard_pending_speech(pending); return
        revision = self.revision
        rechecked = revision != original_revision
        track = self.tts_track.currentData() if track is None else track
        if track not in (2, 3):
            QMessageBox.warning(self, tr('Choose audio lane'), tr('Choose Music 1 or Music 2 before inserting the saved full voice.')); return
        if not self._verify_pending_speech_file(media): return
        if rechecked:
            self.tts_status.setText(tr('Saved voice rechecked after a timeline edit. The original caption and full WAV are unchanged.\n{path}', path=media.path))
        frames = self.project.media_frames(media)
        end = caption.start + frames
        conflicts = [c for c in self.project.clips if c.track == track and c.start < end and caption.start < c.end]
        summary = tr('Voice: {duration:.6f} seconds ({frames} timeline frames). Caption: {caption_frames} frames ({caption_seconds:.6f} seconds).', duration=media.duration, frames=frames, caption_frames=caption.duration, caption_seconds=caption.duration / float(self.project.fps))
        if conflicts:
            ranges = ', '.join(f'f{c.start}–f{c.end}' for c in conflicts)
            QMessageBox.warning(self, tr('Audio lane overlap'), tr('{summary}\nFull voice f{start}–f{end} overlaps lane {track}: {ranges}.\nNothing was inserted. Choose a free audio lane, or move/trim the blocking clip without changing this caption, then click Insert saved full voice. The full WAV remains saved.\n{path}', summary=summary, start=caption.start, end=end, track=track, ranges=ranges, path=media.path))
            self.update_playback_controls(); return
        if frames > caption.duration:
            answer = QMessageBox.question(self, tr('Keep the full voice?'), tr('{summary}\nThe voice extends {extra_frames} frames beyond this caption. Keep the FULL audio on lane {track}? The caption stays unchanged. No truncation or automatic speed change.\nNo cancels insertion; the WAV remains saved.\n{path}', summary=summary, extra_frames=frames - caption.duration, track=track, path=media.path), QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                self.update_playback_controls(); return
        if self.revision != revision or not self._pending_speech_matches(pending):
            QMessageBox.warning(self, tr('Saved voice is stale'), tr('The project changed while confirming insertion. The WAV remains saved at:\n{path}', path=media.path))
            self._discard_pending_speech(pending); return
        # Modal consent can outlive filesystem changes without any project edit.
        if frames > caption.duration and not self._verify_pending_speech_file(media): return
        clip = self.edit(lambda: self.editor.add_speech_clip(media, caption.id, track, start=caption.start))
        if clip:
            self._discard_pending_speech(pending); self.select_clip(clip.id)
            if hasattr(self, 'audio_panel'):
                self.side_tabs.setCurrentWidget(self.audio_panel)
            if rechecked:
                self.tts_status.setText(tr('Inserted rechecked full voice after a timeline edit ({duration:.6f}s): {path}', duration=media.duration, path=media.path))
            else:
                self.tts_status.setText(tr('Inserted full voice ({duration:.6f}s): {path}', duration=media.duration, path=media.path))
        self.update_playback_controls()

    def _insert_selected_fancy_title(self, *_):
        item = self.fancy_title_gallery.currentItem() if hasattr(self, 'fancy_title_gallery') else None
        if item is None:
            return
        tpl = getattr(self, '_fancy_title_map', {}).get(str(item.data(Qt.ItemDataRole.UserRole) or ''))
        if tpl is not None:
            self.insert_title_template(tpl)

    def insert_title_template(self, tpl):
        """Insert a styled Title Card / Lower-Third template at the current playhead in 1 Undo."""
        from dataclasses import fields
        from .i18n import get_locale
        from .model import CaptionStyle
        fps = max(1, int(round(float(self.project.fps))))
        start = max(0, int(self.timeline.playhead))
        dur = max(1, int(round(tpl.duration_sec * fps)))
        is_zh = str(get_locale()).lower().startswith('zh')
        text = tpl.sample_zh if is_zh else tpl.sample_en
        lang = 'zh' if is_zh else 'en'
        valid_fields = {f.name for f in fields(CaptionStyle)}
        raw_ov = dict(tpl.style_overrides)
        if 'outline' in raw_ov and 'outline_width' not in raw_ov:
            raw_ov['outline_width'] = raw_ov.pop('outline')
        if raw_ov.get('animation') == 'pop':
            raw_ov['animation'] = 'pop_in'
        style_kwargs = {k: v for k, v in raw_ov.items() if k in valid_fields}

        def _commit():
            cap = self.editor.add_caption(start, dur, text, language=lang)
            if style_kwargs:
                self.editor.update_caption_style(**style_kwargs)
            return cap

        cap = self.edit(_commit)
        if cap is not None:
            self.select_caption(cap.id)
            self.statusBar().showMessage(
                tr('Inserted title template "{name}" at f{frame} (single Undo).', name=tr(tpl.name), frame=start),
                4000,
            )

    def inspect_speech(self):
        clip = self.selected_clip()
        if not clip: return
        media = next(m for m in self.project.media if m.id == clip.media_id)
        if media.speech_provenance:
            QMessageBox.information(self, tr('Immutable voice provenance'), json.dumps(asdict(media.speech_provenance), ensure_ascii=False, indent=2))

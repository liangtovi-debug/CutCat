"""Native Qt editor. The main timeline viewer uses the shared render graph."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from fractions import Fraction
import math
import os
import shutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl, QRectF, QEvent, QSize
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QFont, QAction, QImage, QFontDatabase, QTextLayout, QIcon, QPixmap, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QSplitter, QListWidget, QListWidgetItem, QComboBox, QDoubleSpinBox,
    QSpinBox, QCheckBox, QFileDialog, QMessageBox, QFormLayout, QGroupBox,
    QScrollArea, QSlider, QProgressBar, QTabWidget, QToolBar, QInputDialog, QDialog,
    QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QAbstractItemView,
    QFrame, QStylePainter, QStyleOptionButton, QStyle,
)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QVideoSink

# Keep a narrow compatibility seam for older automation clients that supplied
# a QInputDialog preset callback before the ProjectSpecDialog redesign.
_ORIGINAL_QINPUT_GET_ITEM = QInputDialog.getItem

from .color_widgets import ColorWheel, ResolveMasterWheel, WheelControl, CurveEditor, ResolveSliderBar
from .ui_selective_color import SelectiveCurveControl, SELECTIVE_CURVE_KEYS
from .model import Project, Editor, Grade, Clip, CaptionStyle, ProjectCopyUnsupportedError, MAX_CAPTION_FRAME
from .ui_component_setup import open_component_setup, restore_component_preferences
from .stabilization_settings import StabilizationSettings
from .restoration_settings import RestorationSettings
from .clip_transform import ClipTransform
from .clip_composite import ClipComposite
from .media import probe
from .render import ExportCancellation, RenderEngine
from .ui_work_cache import (WorkCacheError, cache_matches, preview_target, release_previews,
                            selected_workspace, workspace_error)
from .ui_color_export import choose_export_settings
from .ui_grade_transfer import GradeTransferPanelMixin
from .ui_white_balance import WhiteBalancePanelMixin
from .preview_color import PreviewColorError, preview_frame_image
from .color_scopes import Scopes
from .ui_color_reference import ColorReferenceMixin, PreviewStatusLabel, ResponsiveMonitorBar, VideoViewer, frame_provenance
from .ui_recovery import RecoveryMixin, project_fingerprint
from .ui_captions import CaptionPanelMixin
from .ui_effects import EffectsPanelMixin
from .ui_sounds import SoundsPanelMixin
from .ui_ai import LocalAIPanelMixin
from .ui_workspace import WorkspaceModeMixin, BASIC_GRADE_FIELDS
from .ui_media_bins import MEDIA_BATCH_MIME, MEDIA_MIME, MediaBinsMixin, media_drag_ids
from .timeline_markers import is_auto_beat_marker
from .ui_timeline_markers import TimelineMarkersMixin
from .ui_timeline_marker_band import (MARKER_BAND_BOTTOM, MARKER_BAND_HEIGHT, marker_band_top, marker_band_rect, marker_rect, marker_at, marker_tooltip, paint_marker_band)
from .ui_track_edit_locks import TrackEditLocksMixin, TrackLockNote, locked_clips, LOCK_REASON
from .ui_clip_copy_paste import ClipClipboardMixin
from .ui_source_audio_separation import SourceAudioSeparationMixin
from .ui_source_audio_reattach import SourceAudioReattachMixin
from .ui_linked_av import (LinkedAVMixin, av_link, linked_pair, link_badge, LINK_TRIM_HELP)
from .ui_linked_av_roll import LinkedAVRollMixin
from .ui_interval_preview import plain_label
from .ui_clip_groups import (ClipGroupsMixin, clip_group, group_membership_token,
                             reconcile_group_ids, GROUP_TRIM_HELP)
from .ui_color_input import InputColorPanelMixin, log_stabilization_tip
from .beauty import has_active_beauty
from .clip_mask import has_active_mask, has_active_spatial_key
from .effect_track import MAX_FX_TRACKS
from .timing import ClipTimeMap, duration_frames, parse_speed, parse_source_position
from .shortcuts import ShortcutController, COMMANDS
from .audio_waveform import map_peaks
from .ui_audio_waveform import WaveformController
from .ui_audio_meter import AudioLevelMeter
from .ui_thumbnails import ThumbnailController, thumbnail_color_info
from .ui_video_transition import VideoTransitionMixin, transition_rect, paint_transitions
from .ui_audio_analysis import open_audio_analysis, close_audio_analysis
from .ui_master_gain import open_master_gain, close_master_gain
from .ui_audio_gain import open_audio_gain, close_audio_gain, can_open_audio_gain
from .ui_mixer import open_mixer
from .ui_proxy_media import open_proxy_media
from .ui_ripple_delete import open_ripple_delete, close_ripple_delete
from .ui_asset_gallery import AssetGallery, ITEM_ENABLED
from .ai_config_store import load_movie_engine, save_movie_engine
from .ui_layouts import LAYOUT_MODES, WorkspaceLayoutsMixin
from .ui_studio_widgets import AdaptiveStackedWidget, CollapsibleDrawer, ToggleSwitch
from .ui_project_manager import ProjectManagerMixin
from .ui_beauty import BeautyPanelMixin
from .ui_mask_key import MaskKeyPanelMixin
from .ui_card_icons import beauty_tab_icon, color_look_icon, mask_shape_icon, tool_card_icon
from .color_look_presets import COLOR_LOOK_LABELS, COLOR_LOOK_PRESETS
from .ui_gap_close import open_gap_close, close_gap_close
from .ui_loudness_proposal import close_loudness_proposal
from .ui_source_viewer import open_source_viewer, invalidate_source_viewer, stop_source_audition
from .ui_quick_monitor import QuickMonitor
from .ui_quick_movie import MOVIE_ENGINES, QuickMovieMixin, ONE_SENTENCE, ONE_CLICK
from .ui_rhythm import refresh_rhythm_hint, rhythm_error


from .ui_style import STYLE, apply_ui_layout_tokens
from .branding import APP_VERSION, display_name
from .update_checker import UpdateChecker
from .i18n import tr, tr_error, get_locale, set_locale, locale_events
from .i18n_widgets import (QMainWindow, QWidget, QLabel, QPushButton, QListWidget,
    QListWidgetItem, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox, QFormLayout,
    QGroupBox, QScrollArea, QSlider, QProgressBar, QTabWidget, QToolBar, QLineEdit,
    QPlainTextEdit, QTextEdit, QAction, QMenu)



class _EditMenu(QMenu):
    """Bind an explicit menu gesture to the selection at menu-open time.

    Some Qt backends drop both focus and activeWindow while closing a popup.
    Never infer permission from that empty focus or retain it after delivery.
    """
    def __init__(self, title, editor):
        super().__init__(title, editor.menuBar())
        self.editor = editor
        self.origin = None
        self.delivering = False
        self.aboutToShow.connect(self._capture)

    def _capture(self):
        self.origin = None
        w = self.editor
        focus = QApplication.focusWidget()
        if w.shortcuts.delete_focus_allowed(focus):
            self.origin = (focus, self._selection(focus))

    def _selection(self, focus):
        w = self.editor
        keyframe = None
        if focus is w.overlay_keyframes:
            row = focus.currentRow()
            cell = focus.item(row, 0) if row >= 0 else None
            keyframe = (row, cell.data(Qt.ItemDataRole.UserRole) if cell is not None else None)
        return (id(w.editor), w.editor.session_id, w.editor.revision, w.revision, w._preview_tab_epoch,
                w.timeline.selection_context(), w.timeline.caption_selection, w.timeline.overlay_selection,
                w.timeline.effect_clip_selection, w.timeline.transition_selection, w.effect_selection, keyframe)

    def matches(self, focus):
        return self.delivering and self.origin is not None and self.origin == (focus, self._selection(focus))

    def mouseReleaseEvent(self, event):
        action = self.editor.shortcuts.actions['edit.delete']
        self.delivering = (event.button() == Qt.MouseButton.LeftButton and self.isVisible()
                           and self.actionAt(event.position().toPoint()) is action)
        try:
            super().mouseReleaseEvent(event)
        finally:
            self.delivering = False

    def keyPressEvent(self, event):
        self.delivering = (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                           and self.activeAction() is self.editor.shortcuts.actions['edit.delete'])
        try:
            super().keyPressEvent(event)
        finally:
            self.delivering = False


class ExactSourcePositionEdit(QLineEdit):
    """Exact project-frame source position; no integer-spinbox phase loss."""
    def setValue(self, value):
        self.setText(str(Fraction(value)))

    def value(self):
        return parse_source_position(self.text().strip())


def exact_speed_text(value) -> str:
    """Use a terminating decimal when exact, otherwise keep the fraction."""
    value = Fraction(value)
    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2; twos += 1
    while denominator % 5 == 0:
        denominator //= 5; fives += 1
    if denominator != 1:
        return str(value)
    places = max(twos, fives)
    if places == 0:
        return str(value.numerator)
    scale = 10 ** places
    whole, tail = divmod(value.numerator * (scale // value.denominator), scale)
    return f'{whole}.{tail:0{places}d}'.rstrip('0').rstrip('.')


def _default_caption_font_family() -> str:
    """Pick an installed local SFNT caption font so new Windows/macOS projects export cleanly."""
    from .caption_render import font_identity, CaptionRenderError
    candidates = (
        ('Microsoft YaHei', 'Arial', 'DejaVu Sans') if sys.platform == 'win32'
        else ('Arial Unicode MS', 'PingFang SC', 'Noto Sans CJK SC', 'Songti SC',
              'Helvetica', 'DejaVu Sans') if sys.platform == 'darwin'
        else ('DejaVu Sans', 'Noto Sans CJK SC', 'Arial')
    )
    for candidate in candidates:
        try:
            style = CaptionStyle(font_family=candidate)
            face = font_identity(style)
            if sys.platform == 'darwin' and candidate not in ('Helvetica', 'DejaVu Sans'):
                # Qt can substitute fonts on screen. Burn-in requires one real
                # face that both the bounded preview and full export can use.
                if face != font_identity(style, check=lambda: None):
                    continue
                from fontTools.ttLib import TTFont, TTLibError
                from .caption_render import _guarded_font_file
                try:
                    with _guarded_font_file(face[0], lambda: None, expected_identity=face) as data:
                        with TTFont(data, fontNumber=face[-1], lazy=True) as font:
                            cmap = font.getBestCmap() or {}
                            if any(ord(ch) not in cmap for ch in '剪辑猫字幕ABC123'):
                                continue
                except (OSError, KeyError, ValueError, TTLibError):
                    continue
            return candidate
        except CaptionRenderError:
            continue
    return CaptionStyle().font_family


def _default_project() -> Project:
    return Project(caption_style=CaptionStyle(font_family=_default_caption_font_family()))


def _font_has_brand_glyphs(font: QFont) -> bool:
    """Check the actual Qt shaping result, including native font fallback."""
    layout = QTextLayout('剪辑猫', font)
    layout.beginLayout()
    line = layout.createLine()
    line.setLineWidth(1000)
    layout.endLayout()
    glyphs = [index for run in layout.glyphRuns() for index in run.glyphIndexes()]
    return len(glyphs) == 3 and all(index != 0 for index in glyphs)


_ASSETS_DIR = Path(__file__).resolve().parent / 'assets'


def _ui_icon(name: str) -> QIcon:
    path = _ASSETS_DIR / 'ui' / name
    return QIcon(str(path)) if path.is_file() else QIcon()


def _make_icon_label(name: str, size: int = 15, tooltip: str = '') -> QLabel:
    label = QLabel()
    icon = _ui_icon(name)
    if not icon.isNull():
        label.setPixmap(icon.pixmap(size, size))
    label.setFixedSize(size + 4, size + 4)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if tooltip:
        label.setToolTip(tooltip)
    return label


class IconButton(QPushButton):
    """Compact icon-only button that preserves real text(), i18n, tooltips, and accessibility."""
    def __init__(self, text, icon_name: str, *, pause_icon: str | None = None,
                 icon_size: int = 18, width: int = 34, parent=None):
        self._primary_icon = _ui_icon(icon_name)
        self._pause_icon = _ui_icon(pause_icon) if pause_icon else None
        self._icon_width = width
        super().__init__(text, parent)
        self.setProperty('iconOnly', True)
        self.setIcon(self._primary_icon)
        self.setIconSize(QSize(icon_size, icon_size))
        self.setAccessibleName(text)
        self.setToolTip(text)

    def setText(self, text):
        super().setText(text)
        self.setAccessibleName(text)
        if getattr(self, '_pause_icon', None) is not None:
            raw = getattr(text, 'source', str(text))
            self.setIcon(self._pause_icon if raw == 'Pause' or str(text) in ('Pause', '暂停') else self._primary_icon)

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(self._icon_width, max(28, hint.height()))

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ''
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)


def _make_brand_logo() -> QLabel:
    logo = QLabel()
    logo.setObjectName('brandLogo')
    png_path = _ASSETS_DIR / 'app' / 'cutcat.png'
    if png_path.is_file():
        pixmap = QPixmap(str(png_path)).scaled(
            24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        logo.setPixmap(pixmap)
    logo.setFixedSize(26, 26)
    logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return logo


def _make_brand_label(ui_language: str | None = None) -> QLabel:
    """Use only locally available fonts; never download or bundle a font."""
    ui_language = ui_language or get_locale()
    label = QLabel(display_name(ui_language))
    label.setObjectName('brandTitle')
    label.setProperty('compactTopBar', True)
    label.setStyleSheet('font-size: 11.5pt; font-weight: 700; color: #f2f0fa; padding-right: 4px;')
    _update_brand_label(label, ui_language)
    return label


def _update_brand_label(label, ui_language=None):
    ui_language = ui_language or get_locale()
    label.setText(display_name(ui_language))
    label.setToolTip('')
    label.setAccessibleDescription('')
    label.ensurePolished()
    font = QFont(label.font())
    if ui_language.replace('_', '-').split('-', 1)[0].lower() == 'zh' and not _font_has_brand_glyphs(font):
        preferred = ['PingFang SC', 'Microsoft YaHei UI', 'Microsoft YaHei',
                     'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
        for family in dict.fromkeys(preferred + QFontDatabase.families()):
            candidate = QFont(font)
            candidate.setFamily(family)
            if _font_has_brand_glyphs(candidate):
                label.setFont(candidate)
                break
        else:
            label.setText('CutCat')
            label.setToolTip(tr('Chinese display name unavailable: install a local font '
                             'covering Simplified Chinese, then restart. No font is bundled '
                             'or downloaded automatically.'))
            label.setAccessibleDescription(label.toolTip())
    return label


def timecode(frame: int, project: Project) -> str:
    # Frame readout is authoritative; seconds are a readable aid, not edit storage.
    seconds = frame / float(project.fps)
    return f'{int(seconds // 60):02}:{seconds % 60:06.3f}  ·  f{frame}'


class Job(QThread):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(float)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.cancel = threading.Event()

    def run(self):
        try:
            value = self.operation(self.cancel, self.progress.emit)
            if not self.cancel.is_set():
                self.result.emit(value)
        except Exception as exc:
            if not self.cancel.is_set():
                self.failed.emit(str(exc))


@dataclass
class _TrimGesture:
    clip_id: str
    edge: str
    press_x: float
    scale: float
    project: Project
    editor: Editor
    context: tuple
    editor_revision: int
    editor_session: str
    fingerprint: str
    selection_context: object
    clip_ids: tuple[str, ...]
    membership: tuple
    generation: int
    snap_playhead: int
    candidates: tuple[Clip, ...] = ()
    candidate: Clip | None = None
    delta: int = 0
    error: str = ''
    request: tuple[int, bool] | None = None
    snap_frame: int | None = None


@dataclass
class _MoveGesture:
    clip_ids: tuple[str, ...]
    anchor_id: str
    primary_id: str
    press_x: float
    press_y: float
    scale: float
    project: Project
    editor: Editor
    context: tuple
    editor_revision: int
    editor_session: str
    fingerprint: str
    selection_context: object
    generation: int
    originals: tuple[Clip, ...]
    snap_playhead: int
    membership: tuple = ()
    collapse_on_release: bool = False
    candidates: tuple[Clip, ...] = ()
    delta: int = 0
    target_track: int = 0
    create_new_track: str = ''
    dragged: bool = False
    horizontal_dragged: bool = False
    snap_frame: int | None = None
    error: str = ''
    duplicate_on_drop: bool = False


_TIMELINE_MIN_ZOOM_STEP = -40


def _timeline_zoom_scale(step: int) -> float:
    # Keep the existing integer scales for close editing. Each step below one
    # adds a gradual zoom-out instead of stopping at one pixel per frame.
    return float(step) if step >= 1 else 1.25 ** (step - 1)


class Timeline(QWidget):
    _RULER_HEIGHT = 34
    _MIN_UPPER_BLANK = 68
    _MIN_LOWER_BLANK = 72

    marker_selected = Signal(str)
    marker_edit_requested = Signal(str)
    transition_selected = Signal(str)
    overlay_selected = Signal(str)
    caption_selected = Signal(str)
    selected = Signal(str)
    selection_toggled = Signal(str)
    seeked = Signal(int)
    moved = Signal(str, int, int)
    moved_to_new_track = Signal(str, int, str)
    magnetic_moved = Signal(str, int)
    group_moved = Signal(object, int)
    caption_drag_committed = Signal(str, int, int, int)
    overlay_drag_committed = Signal(str, int, int, int)
    trimmed = Signal(str, str, int)
    grouped_trim_blocked = Signal()
    linked_trim_blocked = Signal()
    track_edit_lock_changed = Signal(int, bool)
    track_mute_toggled = Signal(int, bool)
    track_solo_toggled = Signal(int)
    razor_split_requested = Signal(str, int)
    effect_razor_split_requested = Signal(str, int)
    marquee_selected = Signal(object)
    track_edit_blocked = Signal()
    context_menu_requested = Signal(object, str)
    zoom_requested = Signal(int)
    zoom_at_requested = Signal(int, float)
    clip_duplicated = Signal(str, int, int, str)
    effect_clip_selected = Signal(str)
    effect_clip_moved = Signal(str, int, int)
    effect_clip_trimmed = Signal(str, str, int)
    adjustment_layer_edit_requested = Signal(str)
    compound_open_requested = Signal(str)
    fade_drag_committed = Signal(str, str, int)
    gain_drag_committed = Signal(str, float)
    audio_envelope_committed = Signal(str, object)
    roll_tool_committed = Signal(str, int)
    slip_tool_committed = Signal(str, int)
    slide_tool_committed = Signal(str, int)
    rate_stretch_committed = Signal(str, int)
    transition_duration_committed = Signal(str, int)
    clip_keyframe_moved = Signal(str, str, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = Project()
        self.trim_drag = None
        self._trim_generation = 0
        self.drag = None
        self._move_generation = 0
        self._fade_drag = None
        self._gain_drag = None
        self._env_drag = None
        self._pro_edit_drag = None
        self._smart_cache_spans = []
        self.show_smart_render_bar = True
        self._live_audio_levels = (0.0, 0.0)
        self._selected_clip_ids = ()
        # MainWindow supplies its live editor and UI revision. Standalone
        # timelines use a disposable Editor solely for validated previews.
        self.edit_context = lambda: (None, None)
        self.selection_context = lambda: None
        self.media_drop_handler = None
        self.media_drop_plan = None
        self.media_auto_drop_plan = None
        self.media_auto_drop_handler = None
        self.asset_drop_handler = None
        self.external_files_drop_handler = None
        self._media_drop_preview = None
        self._asset_drop_preview = None
        self.selection = ''
        self.preview_selection = (None, None)
        self.marker_selection = ''
        self.caption_selection = ''
        self.overlay_selection = ''
        self.effect_clip_selection = ''
        self._min_fx_tracks = 0
        self._fx_drag = None
        self._caption_drag = None
        self._overlay_drag = None
        self._trans_drag = None
        self._kf_drag = None
        self.show_inline_keyframes = True
        self.sticker_names = {}
        self.playhead = 0
        self.ruler_drag = False
        self._ruler_seek_frame = None
        self.marquee_origin = None
        self.marquee_rect = QRectF()
        self.scale = 4.0
        self.waveforms = WaveformController(self, self.update)
        self.thumbnails = ThumbnailController(self, self.update)
        self.waveform_refresh = QTimer(self)
        self.waveform_refresh.setInterval(500)
        self.waveform_refresh.timeout.connect(self.refresh_waveforms)
        self.snapping_enabled = True
        self.magnetic_enabled = False
        self.tool_mode = 'select'
        self.ripple_trim_enabled = False
        self._razor_hover_frame = None
        self._razor_hover_rect = None
        self.track_stride = 53
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(self.min_content_height())
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.track_lock_buttons = []
        for track in range(4):
            button = IconButton('', 'icon-unlock.svg', icon_size=12, width=22, parent=self)
            button.setObjectName(f'trackEditLock{track}')
            button.setProperty('compactTimelineControl', True)
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.setGeometry(58, 34 + track * 53 + 22, 22, 20)
            button.setStyleSheet('QPushButton { padding: 0px; min-height: 0px; background: transparent; border: 1px solid transparent; border-radius: 5px; } QPushButton:hover { background: #1D212F; border-color: #363E56; } QPushButton:checked { background: #36281C; border: 1px solid #E6B86A; }')
            button.clicked.connect(lambda checked, track=track: self._toggle_track_lock(track, checked))
            self.track_lock_buttons.append(button)
        locale_events.changed.connect(self._retranslate_timeline)
        self._retranslate_timeline()

    def _toggle_track_lock(self, track, checked):
        self.cancel_gestures()
        self.track_edit_lock_changed.emit(track, checked)
        self.refresh_track_lock_buttons()

    def _make_track_lock_button(self, track):
        button = IconButton('', 'icon-unlock.svg', icon_size=12, width=22, parent=self)
        button.setObjectName(f'trackEditLock{track}')
        button.setProperty('compactTimelineControl', True)
        button.setCheckable(True)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setStyleSheet('QPushButton { padding: 0px; min-height: 0px; background: transparent; border: 1px solid transparent; border-radius: 5px; } QPushButton:hover { background: #1D212F; border-color: #363E56; } QPushButton:checked { background: #36281C; border: 1px solid #E6B86A; }')
        button.clicked.connect(lambda checked, track=track: self._toggle_track_lock(track, checked))
        button.show()
        return button

    def _track_display_label(self, track):
        if track in self.project.video_tracks:
            idx = self.project.video_tracks.index(track) + 1
            return f'V{idx} / A{idx}'
        if track in self.project.audio_tracks:
            idx = self.project.audio_tracks.index(track) + 1
            return tr('Music 1') if idx == 1 else (tr('Music 2') if idx == 2 else f'{tr("Music")} {idx}')
        return f'T{track}'

    def _track_short_badge(self, track) -> str:
        if track in self.project.video_tracks:
            return f'V{self.project.video_tracks.index(track) + 1}'
        if track in self.project.audio_tracks:
            return f'A{self.project.audio_tracks.index(track) + 1}'
        return f'T{track}'

    def _make_track_solo_button(self, track):
        button = QPushButton('S', self)
        button.setObjectName(f'trackSolo{track}')
        button.setProperty('compactTimelineControl', True)
        button.setCheckable(True)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setStyleSheet('QPushButton { padding: 0px; min-height: 0px; font-size: 7.5pt; font-weight: 700; color: #7C849C; background: transparent; border: 1px solid transparent; border-radius: 4px; } QPushButton:hover { color: #ECEEF5; background: #1D212F; border-color: #363E56; } QPushButton:checked { color: #16120A; background: #F5C451; border: 1px solid #FFE08A; }')
        button.clicked.connect(lambda _checked, track=track: self.track_solo_toggled.emit(track))
        button.show()
        return button

    def _make_track_mute_button(self, track):
        button = QPushButton('M', self)
        button.setObjectName(f'trackMute{track}')
        button.setProperty('compactTimelineControl', True)
        button.setCheckable(True)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setStyleSheet('QPushButton { padding: 0px; min-height: 0px; font-size: 7.5pt; font-weight: 700; color: #7C849C; background: transparent; border: 1px solid transparent; border-radius: 4px; } QPushButton:hover { color: #ECEEF5; background: #1D212F; border-color: #363E56; } QPushButton:checked { color: #FFD4D4; background: #4A232B; border: 1px solid #E06C75; }')
        button.clicked.connect(lambda checked, track=track: self.track_mute_toggled.emit(track, checked))
        button.show()
        return button

    def set_tool_mode(self, mode: str):
        mode = mode if mode in ('select', 'razor', 'roll', 'slip', 'slide', 'rate_stretch') else 'select'
        if self.tool_mode != mode:
            self.cancel_gestures()
            self.tool_mode = mode
        if mode != 'razor':
            self._razor_hover_frame = None
            self._razor_hover_rect = None
        if mode == 'razor':
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif mode in ('roll', 'slip', 'slide', 'rate_stretch'):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.unsetCursor()
        self.update()

    def set_ripple_trim_enabled(self, enabled: bool):
        self.ripple_trim_enabled = bool(enabled)
        self.update()

    def set_track_stride(self, stride: int):
        stride = max(40, min(80, int(stride)))
        if stride != self.track_stride:
            self.track_stride = stride
            self.refresh_track_lock_buttons()
            self.setMinimumHeight(self.min_content_height())
            self.updateGeometry()
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'track_lock_buttons'):
            self.refresh_track_lock_buttons()
        self.update()

    def cycle_track_height(self) -> int:
        cycle = (53, 72, 40)
        nxt = cycle[(cycle.index(self.track_stride) + 1) % len(cycle)] if self.track_stride in cycle else 53
        self.set_track_stride(nxt)
        return nxt

    def refresh_track_lock_buttons(self):
        if not hasattr(self, '_track_lock_map'):
            self._track_lock_map = {idx: btn for idx, btn in enumerate(self.track_lock_buttons)}
        if not hasattr(self, '_track_mute_map'):
            self._track_mute_map = {}
        if not hasattr(self, '_track_solo_map'):
            self._track_solo_map = {}
        ordered = self.project.timeline_rows
        for tid, btn in list(self._track_lock_map.items()):
            if tid not in ordered:
                btn.hide()
        for tid, btn in list(self._track_mute_map.items()):
            if tid not in ordered:
                btn.hide()
        for tid, btn in list(self._track_solo_map.items()):
            if tid not in ordered:
                btn.hide()
        vtop = self.video_tracks_top()
        stride = self.track_stride
        btn_y_off = max(6, (stride - 7 - 20) // 2)
        for row, track in enumerate(ordered):
            button = self._track_lock_map.get(track)
            if button is None:
                button = self._make_track_lock_button(track)
                self._track_lock_map[track] = button
                self.track_lock_buttons.append(button)
            button.setGeometry(67, vtop + row * stride + btn_y_off, 18, 20)
            button.show()
            locked = self.project.is_track_edit_locked(track)
            button.blockSignals(True)
            button.setChecked(locked)
            button.blockSignals(False)
            button.setText(tr('Locked') if locked else tr('Lock'))
            button.setIcon(_ui_icon('icon-lock.svg' if locked else 'icon-unlock.svg'))
            button.setAccessibleName(tr('Edit lock · {track}', track=self._track_display_label(track)))
            button.setAccessibleDescription(tr('Track is locked for editing. Activate to unlock; playback and export are unchanged.') if locked else tr('Track is editable. Activate to lock editing; playback and export are unchanged.'))
            button.setToolTip(button.accessibleDescription())

            mbtn = self._track_mute_map.get(track)
            if mbtn is None:
                mbtn = self._make_track_mute_button(track)
                self._track_mute_map[track] = mbtn
            mbtn.setGeometry(47, vtop + row * stride + btn_y_off, 18, 20)
            mbtn.show()
            all_muted = track in self.project.muted_tracks
            mbtn.blockSignals(True)
            mbtn.setChecked(all_muted)
            mbtn.blockSignals(False)
            mbtn.setAccessibleName(tr('Mute track {track}', track=self._track_display_label(track)))
            action = tr('Unmute all on this track') if all_muted else tr('Mute all on this track')
            mbtn.setAccessibleDescription(action)
            mbtn.setToolTip(action)

            sbtn = self._track_solo_map.get(track)
            if sbtn is None:
                sbtn = self._make_track_solo_button(track)
                self._track_solo_map[track] = sbtn
            sbtn.setGeometry(27, vtop + row * stride + btn_y_off, 18, 20)
            sbtn.show()
            is_solo = getattr(self.project, 'solo_track_id', None) == track
            sbtn.blockSignals(True)
            sbtn.setChecked(is_solo)
            sbtn.blockSignals(False)
            sbtn.setAccessibleName(tr('Solo track {track}', track=self._track_display_label(track)))
            s_tip = tr('Clear track solo') if is_solo else tr('Solo this track (mute other tracks)')
            sbtn.setAccessibleDescription(s_tip)
            sbtn.setToolTip(s_tip)

        # Keyboard and accessibility callers address buttons by track ID.
        self.track_lock_buttons[:] = [self._track_lock_map[t] for t in self.project.all_tracks]

    def _retranslate_timeline(self, *_):
        self.refresh_track_lock_buttons()
        self.setToolTip(str(tr('Click a clip to inspect. Drag its body to move with snapping. Drag either edge to trim by whole frames without moving other clips; Esc cancels. Click ruler to seek.')) + '\n' + str(tr('Shift-click clips to toggle selection. Drag a selected clip body to move the group horizontally.')) + '\n' + str(tr('Persistent groups select, move and delete together. Ungroup before trimming or editing one member.')) + '\n' + str(tr(LINK_TRIM_HELP)) + '\n' + str(tr('Source waveform: pre-gain / pre-fade; approximate source-time view, not processed output.')))
        self.setAccessibleName(tr('Timeline clips'))
        self._refresh_group_accessibility()
        self.update()

    def _refresh_group_accessibility(self):
        self.setAccessibleDescription(tr(
            '{groups} persistent groups; {selected} clips selected. Grouped clips move and delete together. Ungroup to edit separately.',
            groups=len(self.project.clip_groups), selected=len(self.selected_clip_ids)) + ' ' + tr(
            '{markers} project markers; open Timeline markers to inspect all annotations.',
            markers=len(self.project.timeline_markers)) + ' ' + tr(
            '{links} linked A/V pairs. Select both together; active V/A roles edit parameters independently.',
            links=len(self.project.av_links)))

    @property
    def selection(self):
        return self._selection

    @selection.setter
    def selection(self, value):
        if getattr(self, '_selection', '') != value:
            self.cancel_gestures()
        self._selection = value

    @property
    def selected_clip_ids(self):
        return self._selected_clip_ids

    @selected_clip_ids.setter
    def selected_clip_ids(self, values):
        values = reconcile_group_ids(self.project, values)
        if self._selected_clip_ids != values:
            self.cancel_gestures()
            self._selected_clip_ids = values
            self._refresh_group_accessibility()
            self.update()

    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, value):
        if getattr(self, '_scale', value) != value:
            self.cancel_gestures()
        self._scale = value

    def fx_track_count(self) -> int:
        indices = getattr(self.project, 'fx_track_indices', ())
        highest = (max(indices) + 1) if indices else 0
        return max(highest, getattr(self, '_min_fx_tracks', 0))

    def _upper_lane_layout(self) -> dict:
        """Pack non-main video clips, subtitles, stickers, and FX layers onto unified lanes above V1.

        Uses frame-pinned caching during paintEvent plus exact structural memoization
        so 300+ item timelines render at 60+ fps without repeated O(N^2) packing.
        """
        pinned = getattr(self, '_paint_upper_layout', None)
        if pinned is not None:
            return pinned
        video_tracks = tuple(self.project.video_tracks)
        base_upper = max(1, len(video_tracks) - 1)
        vid_to_lane = {tid: idx for idx, tid in enumerate(video_tracks[1:])}
        min_fx_tracks = int(getattr(self, '_min_fx_tracks', 0) or 0)
        eff_clips = getattr(self.project, 'effect_clips', ())
        cache_key = (
            id(self.project),
            video_tracks,
            min_fx_tracks,
            tuple((c.track, c.start, c.end) for c in self.project.clips if c.track in vid_to_lane),
            tuple((cap.id, cap.layer, cap.start, cap.end) for cap in self.project.captions),
            tuple((ov.id, ov.z_order, ov.start, ov.end) for ov in self.project.overlays),
            tuple((ec.id, ec.track, ec.start, ec.end) for ec in eff_clips),
        )
        cached = getattr(self, '_upper_layout_cache', None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        from bisect import bisect_right, insort
        occupied_starts: dict[int, list[int]] = {}
        occupied_ends: dict[int, list[int]] = {}

        def _lane_free(lane: int, start: int, end: int) -> bool:
            starts = occupied_starts.get(lane)
            if not starts:
                return True
            ends = occupied_ends[lane]
            idx = bisect_right(starts, start)
            if idx > 0 and ends[idx - 1] > start:
                return False
            if idx < len(starts) and starts[idx] < end:
                return False
            return True

        def _reserve(lane: int, start: int, end: int) -> None:
            starts = occupied_starts.setdefault(lane, [])
            ends = occupied_ends.setdefault(lane, [])
            idx = bisect_right(starts, start)
            starts.insert(idx, start)
            ends.insert(idx, end)

        for clip in self.project.clips:
            lane = vid_to_lane.get(clip.track)
            if lane is not None:
                _reserve(lane, clip.start, clip.end)

        caption_lanes: dict[str, int] = {}
        for cap in sorted(self.project.captions, key=lambda c: (c.layer, c.start, c.id)):
            lane = max(0, int(cap.layer))
            while not _lane_free(lane, cap.start, cap.end):
                lane += 1
            _reserve(lane, cap.start, cap.end)
            caption_lanes[cap.id] = lane

        overlay_lanes: dict[str, int] = {}
        for ov in sorted(self.project.overlays, key=lambda o: (o.z_order, o.start, o.id)):
            lane = max(0, int(ov.z_order)) if ov.z_order >= 0 else 0
            while not _lane_free(lane, ov.start, ov.end):
                lane += 1
            _reserve(lane, ov.start, ov.end)
            overlay_lanes[ov.id] = lane

        fx_lanes: dict[str, int] = {}
        for ec in sorted(eff_clips, key=lambda e: (e.track, e.start, e.id)):
            lane = max(0, int(ec.track))
            while not _lane_free(lane, ec.start, ec.end):
                lane += 1
            _reserve(lane, ec.start, ec.end)
            fx_lanes[ec.id] = lane

        # When user explicitly clicks +FX, guarantee an extra unified upper lane above existing tracks
        min_fx_lanes = base_upper + min_fx_tracks if min_fx_tracks > 0 else 0
        max_used = max(
            [base_upper - 1, min_fx_lanes - 1,
             *caption_lanes.values(), *overlay_lanes.values(), *fx_lanes.values()],
            default=0,
        )
        upper_count = max(base_upper, max_used + 1)
        result = {
            'upper_count': upper_count,
            'base_upper': base_upper,
            'caption_lanes': caption_lanes,
            'overlay_lanes': overlay_lanes,
            'fx_lanes': fx_lanes,
        }
        self._upper_layout_cache = (cache_key, result)
        return result

    def upper_lane_count(self) -> int:
        return self._upper_lane_layout()['upper_count']

    def _effective_viewport_height(self) -> int:
        parent = self.parentWidget()
        if parent is not None and parent.height() > 120:
            return parent.height()
        return max(self.height(), 320)

    def _upper_blank_height(self) -> int:
        vp_h = self._effective_viewport_height()
        if vp_h < 180:
            return 12
        return self._MIN_UPPER_BLANK

    def main_track_y(self) -> int:
        """Anchor the main storyline V1 near the vertical center with open drop space above and below."""
        pinned_y = getattr(self, '_paint_v1_y', None)
        if pinned_y is not None:
            return pinned_y
        stride = self.track_stride
        upper = self.upper_lane_count()
        min_v1_y = self._RULER_HEIGHT + self._upper_blank_height() + upper * stride
        vp_h = self._effective_viewport_height()
        desired_v1_y = int(round(vp_h * 0.46 - stride * 0.5))
        return max(min_v1_y, desired_v1_y)

    def upper_tracks_top(self) -> int:
        return self.main_track_y() - self.upper_lane_count() * self.track_stride

    def upper_lane_y(self, lane: int) -> int:
        return self.main_track_y() - (max(0, int(lane)) + 1) * self.track_stride

    def upper_lane_at_y(self, y: float) -> int:
        if y >= self.main_track_y():
            return 0
        return max(0, min(7, int((self.main_track_y() - y) // self.track_stride)))

    def video_tracks_top(self) -> int:
        return self.main_track_y() - max(0, len(self.project.video_tracks) - 1) * self.track_stride

    def tracks_bottom(self) -> int:
        return self.main_track_y() + (1 + len(self.project.audio_tracks)) * self.track_stride

    def min_content_height(self) -> int:
        upper = self.upper_lane_count()
        audio = len(self.project.audio_tracks)
        return self._RULER_HEIGHT + self._MIN_UPPER_BLANK + (upper + 1 + audio) * self.track_stride + self._MIN_LOWER_BLANK

    def effect_clip_rect(self, ec) -> QRectF:
        lane = self._upper_lane_layout()['fx_lanes'].get(ec.id, max(0, int(ec.track)))
        top = self.upper_lane_y(lane) + max(2, (self.track_stride - 10 - 32) // 2)
        return QRectF(88 + ec.start * self.scale, top, max(8.0, ec.duration * self.scale), 32.0)

    def effect_clip_edge_at(self, ec, pos):
        rect = self.effect_clip_rect(ec)
        if not rect.contains(pos):
            return None
        left, right = abs(pos.x() - rect.left()), abs(pos.x() - rect.right())
        if min(left, right) > 7:
            return None
        return 'left' if left <= right else 'right'

    def rect_for(self, clip):
        return QRectF(88 + clip.start * self.scale, self.video_tracks_top() + self.project.track_row_index(clip.track) * self.track_stride, max(2, clip.duration * self.scale), self.track_stride - 10)

    def set_project(self, project, selection='', selected_clip_ids=None):
        self._set_media_drop_preview(None)
        previous = self.project
        if previous is not project:
            self.cancel_marquee()
        self.project = project
        self.selection = selection
        if selected_clip_ids is not None:
            self.selected_clip_ids = selected_clip_ids
        elif previous is not project or not selection or selection not in self.selected_clip_ids:
            self.selected_clip_ids = (selection,) if selection else ()
        self._trim_is_current()
        self._move_is_current()
        if self.marker_selection not in {m.id for m in project.timeline_markers}:
            self.marker_selection = ''
        self.setMinimumHeight(self.min_content_height())
        self._retranslate_timeline()
        self.setMinimumWidth(max(700, int(150 + max(project.duration_frames, 120) * self.scale)))
        self.refresh_waveforms()
        self.update()

    def refresh_waveforms(self):
        if not self.isVisible():
            return
        media = {m.id: m for m in self.project.media}
        visible = self.visibleRegion().boundingRect()
        paths = [media[c.media_id].path for c in self.project.clips
                 if c.media_id in media and media[c.media_id].has_audio
                 and not getattr(media[c.media_id], 'compound_id', '')
                 and self.rect_for(c).intersects(QRectF(visible))]
        self.waveforms.request(paths, self.project)

    def showEvent(self, event):
        super().showEvent(event)
        self.thumbnails.resume()
        self.waveform_refresh.start()
        self.refresh_waveforms()

    def hideEvent(self, event):
        self.cancel_gestures()
        self.waveform_refresh.stop()
        self.waveforms.suspend()
        self.thumbnails.suspend()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.cancel_gestures()
        self.waveform_refresh.stop()
        self.waveforms.close()
        self.thumbnails.close()
        super().closeEvent(event)

    def cancel_trim(self):
        self._trim_generation += 1
        if self.trim_drag is not None:
            self.trim_drag = None
            self.unsetCursor()
            self._retranslate_timeline()

    def cancel_move(self):
        self._move_generation += 1
        if self.drag is not None:
            self.drag = None
            self.unsetCursor()
            self.update()

    def cancel_marquee(self):
        if self.marquee_origin is not None:
            self.marquee_origin = None
            self.marquee_rect = QRectF()
            self.update()

    def cancel_gestures(self):
        self.cancel_marquee()
        self._set_media_drop_preview(None)
        self.ruler_drag = False
        self._ruler_seek_frame = None
        if self._fx_drag is not None:
            self._fx_drag = None
            self.unsetCursor()
            self.update()
        if self._caption_drag is not None or self._overlay_drag is not None:
            self._caption_drag = None
            self._overlay_drag = None
            self.unsetCursor()
            self.update()
        if self._fade_drag is not None or self._gain_drag is not None or self._env_drag is not None or self._pro_edit_drag is not None:
            self._fade_drag = None
            self._gain_drag = None
            self._env_drag = None
            self._pro_edit_drag = None
            self.unsetCursor()
            self.update()
        self.cancel_trim()
        self.cancel_move()

    def set_smart_cache_spans(self, spans):
        self._smart_cache_spans = list(spans or ())
        self.update()

    def set_show_smart_render_bar(self, show: bool):
        self.show_smart_render_bar = bool(show)
        self.update()

    def set_live_audio_levels(self, left: float, right: float):
        lvl = (max(0.0, min(1.0, float(left))), max(0.0, min(1.0, float(right))))
        if abs(lvl[0] - self._live_audio_levels[0]) > 0.01 or abs(lvl[1] - self._live_audio_levels[1]) > 0.01:
            self._live_audio_levels = lvl
            self.update(0, 34, 88, max(0, self.height() - 34))

    def _edit_token(self):
        editor, revision = self.edit_context()
        return (editor, revision, editor.revision if editor is not None else None,
                editor.session_id if editor is not None else None)

    def _trim_is_current(self):
        gesture = self.trim_drag
        if gesture is None:
            return False
        try:
            valid = (self.project is gesture.project
                and self.selection == gesture.clip_id
                and self.selected_clip_ids == gesture.clip_ids
                and group_membership_token(self.project) == gesture.membership
                and self._trim_generation == gesture.generation
                and self.selection_context() == gesture.selection_context
                and self.scale == gesture.scale
                and self._edit_token() == gesture.context
                and gesture.editor.project is self.project
                and gesture.editor.revision == gesture.editor_revision
                and gesture.editor.session_id == gesture.editor_session
                and project_fingerprint(self.project) == gesture.fingerprint
                and any(c.id == gesture.clip_id for c in self.project.clips))
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            self.cancel_trim()
        return valid

    def _move_is_current(self):
        gesture = self.drag
        if gesture is None:
            return False
        try:
            valid = (self.project is gesture.project
                and self.selection == gesture.primary_id
                and self.selected_clip_ids == gesture.clip_ids
                and group_membership_token(self.project) == gesture.membership
                and self.selection_context() == gesture.selection_context
                and self._move_generation == gesture.generation
                and self.scale == gesture.scale
                and self._edit_token() == gesture.context
                and gesture.editor.project is self.project
                and gesture.editor.revision == gesture.editor_revision
                and gesture.editor.session_id == gesture.editor_session
                and project_fingerprint(self.project) == gesture.fingerprint
                and set(gesture.clip_ids) <= {c.id for c in self.project.clips})
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            self.cancel_move()
        return valid

    def _magnetic_drag(self, gesture):
        if not self.magnetic_enabled or len(gesture.clip_ids) != 1:
            return False
        return gesture.originals[0].track == gesture.target_track == self.project.video_tracks[0]

    def _preview_move(self, pos):
        if not self._move_is_current():
            return
        gesture = self.drag
        distance = pos.x() - gesture.press_x
        gesture.horizontal_dragged |= abs(distance) >= 4
        anchor = next(c for c in gesture.originals if c.id == gesture.anchor_id)
        target_track = anchor.track
        create_new_track = ''
        if len(gesture.clip_ids) == 1 and (
                gesture.horizontal_dragged or abs(pos.y() - gesture.press_y) >= 4):
            vtop = self.video_tracks_top()
            tracks_bottom = self.tracks_bottom()
            relative_y = pos.y() - vtop
            # A drag in the ruler (y < 34) keeps its original lane.
            if 0 <= relative_y < self.track_stride * self.project.track_count:
                row = int(relative_y / self.track_stride)
                track = self.project.track_at_row(row)
                if self.project.is_video_track(anchor.track) == self.project.is_video_track(track):
                    target_track = track
            elif (self.project.is_video_track(anchor.track)
                  and self._RULER_HEIGHT <= pos.y() < vtop
                  and pos.y() <= gesture.press_y - 12):
                # Dragging a video clip into the open upper blank zone auto-creates a new video track.
                create_new_track = 'video'
            elif (self.project.is_audio_track(anchor.track)
                  and pos.y() >= tracks_bottom
                  and pos.y() >= gesture.press_y + 12):
                # Dragging an audio clip into the open lower blank zone auto-creates a new audio track.
                create_new_track = 'audio'
        gesture.dragged |= gesture.horizontal_dragged or target_track != anchor.track or bool(create_new_track)
        # Changing lanes alone must not snap to a different time.
        delta = round(distance / gesture.scale) if gesture.horizontal_dragged else 0
        raw_delta = delta
        snap_frame = None
        edges = []
        if self.snapping_enabled and gesture.horizontal_dragged:
            moving = set(gesture.clip_ids)
            # An owned beat translates with its audio clip, so it cannot
            # anchor any other member of this same translation either.
            # Keep the playback cursor from retargeting a pending drop.
            edges = [0, gesture.snap_playhead]
            edges.extend(m.start_frame for m in self.project.timeline_markers
                         if m.soundtrack_clip_id not in moving)
            for clip in self.project.clips:
                if clip.id not in moving:
                    edges.extend((clip.start, clip.end))
            # A single anchor produces one shared delta. Selected clips never
            # become snap targets for one another or change their spacing.
            nearest, frame = min(((edge - source, edge) for edge in edges
                                  for source in (anchor.start, anchor.end)),
                                 key=lambda target: abs(target[0] - delta))
            if abs(nearest - delta) * gesture.scale <= 8:
                delta, snap_frame = nearest, frame
        if (delta == gesture.delta and target_track == gesture.target_track
                and create_new_track == gesture.create_new_track
                and snap_frame == gesture.snap_frame and gesture.candidates):
            return
        def preview(amount):
            if create_new_track:
                gesture.editor.guard_track_editable(anchor.track)
                if anchor.start + amount < 0:
                    raise ValueError("Selected clips cannot start before frame zero")
                candidate = copy.deepcopy(anchor)
                candidate.start += amount
                return (candidate,)
            if (self.magnetic_enabled and len(gesture.clip_ids) == 1
                    and anchor.track == target_track == self.project.video_tracks[0]):
                return tuple(gesture.editor.magnetic_move(anchor.id, amount, preview=True))
            if len(gesture.clip_ids) > 1 or target_track == anchor.track:
                return tuple(gesture.editor.preview_move_clips(gesture.clip_ids, amount))
            gesture.editor.guard_track_editable(anchor.track)
            gesture.editor.guard_track_editable(target_track)
            candidate_project = copy.deepcopy(self.project)
            candidate = next(c for c in candidate_project.clips if c.id == anchor.id)
            candidate.start += amount
            candidate.track = target_track
            candidate_project.validate()
            return (candidate,)

        primary_delta = delta
        try:
            try:
                gesture.candidates = preview(delta)
            except (ValueError, TypeError):
                # Keep a valid pointer position ahead of any secondary snap.
                if primary_delta != raw_delta:
                    delta, snap_frame = raw_delta, None
                try:
                    if primary_delta == raw_delta:
                        raise
                    gesture.candidates = preview(raw_delta)
                except (ValueError, TypeError):
                    # Both positions are blocked. Try at most one other
                    # nearby alignment: validating a drop may copy the
                    # project, so never scan arbitrary candidates per event.
                    alternate = min(
                        ((edge - source, edge) for source in (anchor.start, anchor.end)
                         for edge in edges if edge - source not in (primary_delta, raw_delta)),
                        key=lambda target: abs(target[0] - raw_delta), default=None,
                    )
                    if alternate is None or abs(alternate[0] - raw_delta) * gesture.scale > 8:
                        raise
                    try:
                        gesture.candidates = preview(alternate[0])
                    except (ValueError, TypeError):
                        pass
                    else:
                        delta, snap_frame = alternate
                    if delta == raw_delta:
                        raise
            gesture.error = ''
        except (ValueError, TypeError) as exc:
            # Show the rejected pointer position, not an invented/clamped drop.
            attempted = tuple(copy.deepcopy(c) for c in gesture.originals)
            for candidate in attempted:
                candidate.start += delta
                if len(attempted) == 1:
                    candidate.track = target_track
            gesture.candidates = attempted
            gesture.error = str(exc)
            snap_frame = None
        gesture.delta, gesture.target_track, gesture.create_new_track = delta, target_track, create_new_track
        gesture.snap_frame = snap_frame
        self.update()

    def move_preview_text(self):
        gesture = self.drag
        if gesture is None or not gesture.dragged:
            return ''
        if gesture.error:
            return tr('Cannot move: {error} · Esc to cancel', error=tr_error(gesture.error))
        if gesture.create_new_track == 'video':
            return tr('+ Release to create Video Track V{n} · {delta} frames · Esc to cancel',
                      n=len(self.project.video_tracks) + 1, delta=f'{gesture.delta:+d}')
        if gesture.create_new_track == 'audio':
            return tr('+ Release to create Audio Track A{n} · {delta} frames · Esc to cancel',
                      n=len(self.project.audio_tracks) + 1, delta=f'{gesture.delta:+d}')
        if self._magnetic_drag(gesture):
            return tr('Reorder V1 · {count} clips · connected items follow', count=len(gesture.candidates))
        return tr('{count} clips · {delta} frames · Esc to cancel',
                  count=len(gesture.clip_ids), delta=f'{gesture.delta:+d}')

    def trim_edge_at(self, clip, pos):
        """Six logical pixels, not device pixels; left wins a narrow-clip tie."""
        rect = self.rect_for(clip)
        if not rect.contains(pos):
            return None
        left, right = abs(pos.x() - rect.left()), abs(pos.x() - rect.right())
        if min(left, right) > 6:
            return None
        return 'left' if left <= right else 'right'

    def _preview_trim(self, x, *, force=False):
        if not self._trim_is_current():
            return
        gesture = self.trim_drag
        delta = round((x - gesture.press_x) / gesture.scale)
        request = (delta, self.snapping_enabled)
        if not force and request == gesture.request and (gesture.candidate is not None or gesture.error):
            return
        gesture.request = request
        gesture.delta = delta
        gesture.snap_frame = None
        linked = len(gesture.clip_ids) == 2 and linked_pair(self.project, gesture.clip_ids)

        def preview(amount):
            if linked:
                clips = gesture.editor.preview_trim_linked_av(gesture.clip_id, gesture.edge, amount)
                return next(c for c in clips if c.id == gesture.clip_id), clips
            if self.ripple_trim_enabled:
                clip, _shift = gesture.editor.preview_ripple_trim_edge(gesture.clip_id, gesture.edge, amount)
                return clip, (clip,)
            clip = gesture.editor.preview_trim_edge(gesture.clip_id, gesture.edge, amount)
            return clip, (clip,)

        try:
            snap = delta
            snap_frame = None
            anchor = None
            if self.snapping_enabled and delta:
                anchor = next(c for c in self.project.clips if c.id == gesture.clip_id)
                edge = anchor.start if gesture.edge == 'left' else anchor.end
                limit = self.project.duration_frames
                # Use the playhead at mouse-down so ongoing playback cannot
                # retarget the same drag between preview and mouse release.
                points = [gesture.snap_playhead]
                points.extend(m.start_frame for m in self.project.timeline_markers
                              if m.end_frame is None and 0 <= m.start_frame < limit)
                moving = set(gesture.clip_ids)
                for clip in self.project.clips:
                    if clip.id not in moving:
                        points.extend((clip.start, clip.end))
                point = min(points, key=lambda frame: (abs(frame - edge - delta), frame))
                if abs(point - edge - delta) * gesture.scale <= 8:
                    snap = point - edge
                    snap_frame = point
            def preview_raw_or_adjacent():
                nonlocal snap_frame
                try:
                    return preview(delta)
                except (ValueError, TypeError):
                    extending_right = gesture.edge == 'right' and delta > 0
                    extending_left = gesture.edge == 'left' and delta < 0
                    if anchor is not None and (extending_right or extending_left):
                        boundaries = (
                            clip.start if extending_right else clip.end
                            for clip in self.project.clips
                            if clip.id not in moving and clip.track == anchor.track
                            and (clip.start >= edge if extending_right else clip.end <= edge)
                        )
                        # When a cross-track target would overlap a clip, try
                        # only the first obstacle on this track, within the
                        # ordinary snap radius. Never clamp farther away.
                        adjacent = (min if extending_right else max)(boundaries, default=None)
                        if (adjacent is not None and adjacent not in (edge + delta, edge + snap)
                                and abs(adjacent - edge - delta) * gesture.scale <= 8):
                            try:
                                candidate, candidates = preview(adjacent - edge)
                            except (ValueError, TypeError):
                                pass
                            else:
                                boundary = candidate.end if extending_right else candidate.start
                                if boundary == adjacent:
                                    gesture.delta, snap_frame = adjacent - edge, adjacent
                                    return candidate, candidates
                    raise

            if snap != delta:
                try:
                    gesture.candidate, gesture.candidates = preview(snap)
                    gesture.delta = snap
                except (ValueError, TypeError):
                    # Invalid optional targets must never authorize an overlap.
                    snap_frame = None
                    gesture.candidate, gesture.candidates = preview_raw_or_adjacent()
            else:
                gesture.candidate, gesture.candidates = preview_raw_or_adjacent()
            if snap_frame is not None:
                boundary = gesture.candidate.start if gesture.edge == 'left' else gesture.candidate.end
                if boundary == snap_frame:
                    gesture.snap_frame = snap_frame
            gesture.error = ''
        except (ValueError, TypeError) as exc:
            gesture.candidate = None
            gesture.candidates = ()
            gesture.error = str(exc)
        # The full impact/rejection remains available when the drawn label is elided.
        self.setToolTip(self.trim_preview_text())
        self.setAccessibleDescription(self.trim_preview_text())
        self.update()

    def trim_preview_rects(self):
        """Both exact attempted outlines, even when a candidate is rejected."""
        gesture = self.trim_drag
        if gesture is None:
            return ()
        if gesture.candidates:
            return tuple(self.rect_for(c) for c in gesture.candidates)
        result = []
        for clip in self.project.clips:
            if clip.id not in gesture.clip_ids:
                continue
            rect = self.rect_for(clip)
            if gesture.edge == 'left':
                rect.setLeft(rect.left() + gesture.delta * gesture.scale)
            else:
                rect.setRight(rect.right() + gesture.delta * gesture.scale)
            result.append(rect.normalized())
        return tuple(result)

    def trim_preview_label_rect(self, text, anchor):
        """Keep the preview label inside visible content, clear of track locks."""
        visible = QRectF(self.visibleRegion().boundingRect())
        left_limit = max(88.0, visible.left()) + 6
        right_limit = visible.right() - 6
        width = min(self.fontMetrics().horizontalAdvance(text) + 28,
                    max(0, right_limit - left_limit))
        left = max(left_limit, min(anchor.left(), right_limit - width))
        return QRectF(left, anchor.top() + 3, width, 25)

    def trim_preview_text(self):
        gesture = self.trim_drag
        if gesture is None:
            return ''
        if gesture.error:
            if len(gesture.clip_ids) == 2:
                return tr('Cannot trim linked V+A: {delta} frames · {error} · Esc to cancel',
                          delta=f'{gesture.delta:+d}', error=tr_error(gesture.error))
            return tr('Cannot trim: {error} · Esc to cancel', error=tr_error(gesture.error))
        if gesture.candidate is None:
            return ''
        if len(gesture.clip_ids) == 2:
            link = linked_pair(self.project, gesture.clip_ids)
            candidates = {clip.id: clip for clip in gesture.candidates}
            if link is None or not {link.video_clip_id, link.audio_clip_id} <= candidates.keys():
                return ''
            return tr('V {video_duration}f · A {audio_duration}f · {delta} frames · Linked V+A · {edge} · J/L offsets preserved · Fades stay edge-anchored; audio output may change · Esc to cancel',
                      video_duration=candidates[link.video_clip_id].duration,
                      audio_duration=candidates[link.audio_clip_id].duration,
                      edge=tr('Trim left') if gesture.edge == 'left' else tr('Trim right'),
                      delta=f'{gesture.delta:+d}')
        return tr('{edge} · {delta} frames · Duration {duration} frames · Esc to cancel',
                  edge=tr('Trim left') if gesture.edge == 'left' else tr('Trim right'),
                  delta=f'{gesture.delta:+d}', duration=gesture.candidate.duration)

    def focusOutEvent(self, event):
        self.cancel_gestures()
        super().focusOutEvent(event)

    def group_tooltip(self, clip_id):
        group = clip_group(self.project, clip_id)
        link = av_link(self.project, clip_id)
        if link is not None:
            return tr('Linked A/V · video {video_id} · audio {audio_id}. Select a role for parameter edits; unlink for independent timing.', video_id=link.video_clip_id, audio_id=link.audio_clip_id)
        if group is None:
            return ''
        return tr('Group {number} · {count} clips. Ungroup to edit separately.',
                  number=self.project.clip_groups.index(group) + 1,
                  count=len(group.clip_ids))

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            marker = marker_at(self, event.pos())
            if marker is not None:
                QtWidgets.QToolTip.showText(event.globalPos(), marker_tooltip(self, marker), self)
                return True
            for ec in reversed(getattr(self.project, 'effect_clips', ())):
                if self.effect_clip_rect(ec).contains(event.pos()):
                    QtWidgets.QToolTip.showText(
                        event.globalPos(),
                        tr('FX {track} · {name} — drag body to move, drag edges freely to adjust duration over lower video tracks.',
                           track=ec.track + 1, name=ec.name),
                        self,
                    )
                    return True
            for overlay in sorted(self.project.overlays, key=lambda o: (o.z_order, o.id), reverse=True):
                if self.overlay_rect(overlay).contains(event.pos()):
                    QtWidgets.QToolTip.showText(
                        event.globalPos(),
                        tr('Sticker · drag body to move in time, drag edges to adjust duration.'),
                        self,
                    )
                    return True
            for caption in reversed(self.project.captions):
                if self.caption_rect(caption).contains(event.pos()):
                    QtWidgets.QToolTip.showText(
                        event.globalPos(),
                        tr('Subtitle · drag to move or stack across layers, drag edges to adjust duration.'),
                        self,
                    )
                    return True
            for clip in reversed(self.project.clips):
                if self.rect_for(clip).contains(event.pos()):
                    text = self.group_tooltip(clip.id)
                    if text:
                        QtWidgets.QToolTip.showText(event.globalPos(), text, self)
                        return True
                    break
        if event.type() == QEvent.Type.WindowDeactivate and hasattr(self, 'trim_drag'):
            self.cancel_gestures()
        return super().event(event)

    def keyPressEvent(self, event):
        if (event.key() == Qt.Key.Key_Escape and
                (self.trim_drag is not None or self.drag is not None or self.marquee_origin is not None
                 or self._fx_drag is not None or self._caption_drag is not None or self._overlay_drag is not None)):
            self.cancel_gestures()
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event):
        if self.trim_drag is None:
            self.unsetCursor()
        super().leaveEvent(event)

    def paint_clip_filmstrip(self, painter, clip, media, rect):
        """Draw non-blocking background-decoded video frame thumbnails inside a clip."""
        inner = rect.adjusted(2, 2, -2, -2)
        if inner.width() < 24 or inner.height() < 16:
            return
        tile_w, tile_h = 64, int(inner.height())
        if tile_h < 16:
            return
        visible = inner.intersected(QRectF(self.visibleRegion().boundingRect()))
        if visible.isEmpty():
            return
        fps = float(self.project.fps)
        count = max(1, min(12, math.ceil(inner.width() / tile_w)))
        step_x = inner.width() / count
        painter.save()
        painter.setClipRect(visible)
        for i in range(count):
            tx = inner.left() + i * step_x
            if tx + step_x < visible.left() or tx > visible.right():
                continue
            frac = (i + 0.5) / count
            sec = float(clip.source_in + clip.duration * frac * clip.speed) / fps
            pixmap = self.thumbnails.get(media.path, sec, tile_w, tile_h, color_info=thumbnail_color_info(media))
            if pixmap is not None:
                painter.drawPixmap(QRectF(tx, inner.top(), step_x + 0.5, inner.height()), pixmap, QRectF(pixmap.rect()))
        painter.restore()

    def paint_source_waveform(self, painter, clip, media, rect):
        peaks = self.waveforms.get(media.path)
        if peaks is None:
            status = self.waveforms.status(media.path)
            label = {'loading': 'Waveform loading…', 'unavailable': 'Waveform unavailable',
                     'limited': 'Waveform view limit'}.get(status, 'Waveform unavailable')
            painter.save()
            painter.setPen(QColor('#a6b8bd'))
            painter.drawText(rect.adjusted(7, 21, -5, -3), Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(tr(label), Qt.TextElideMode.ElideRight, max(0, int(rect.width() - 12))))
            painter.restore()
            return
        visible = rect.adjusted(5, 22, -5, -4).intersected(QRectF(self.visibleRegion().boundingRect()))
        if visible.width() < 1 or visible.height() < 1:
            return
        left, right = visible.left(), visible.right()
        count = min(4096, max(1, int(visible.width())))
        values = map_peaks(peaks, clip, self.project.fps, media.audio_offset,
                          (left - rect.left()) / self.scale,
                          (right - rect.left()) / self.scale, count)
        painter.save()
        painter.setClipRect(visible)
        painter.setPen(QPen(QColor('#36524E' if clip.muted else '#2DD4BF'), 1))
        middle = visible.center().y()
        half = visible.height() / 2
        for i, value in enumerate(values):
            x = left + (i + 0.5) * visible.width() / count
            amplitude = min(1.0, float(value)) * half
            painter.drawLine(self._point(x, middle - amplitude), self._point(x, middle + amplitude))
        painter.restore()

    def ruler_ticks(self, left: int, right: int):
        pixels_per_second = self.scale * float(self.project.fps)
        step = max(1, math.ceil(75 / pixels_per_second))
        slot_width = step * pixels_per_second
        # Draw the slot before the dirty left edge as its label or half tick
        # can still be visible. No off-screen walk through a long timeline.
        first = max(0, math.floor((left - 88) / slot_width) - 1)
        last = math.floor((min(right, self.width() - 1) - 88) / slot_width)
        return step, range(first * step, (last + 1) * step, step)

    def paintEvent(self, event):
        self._trim_is_current()
        self._move_is_current()
        self._paint_upper_layout = None
        self._paint_v1_y = None
        self._paint_upper_layout = self._upper_lane_layout()
        self._paint_v1_y = self.main_track_y()
        try:
            self._paint_timeline_body(event)
        finally:
            self._paint_upper_layout = None
            self._paint_v1_y = None

    def _paint_timeline_body(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(event.rect(), QColor('#0A0C11'))
        p.setFont(self.font())
        fps = float(self.project.fps)
        dirty = event.rect()
        region = QRectF(dirty).adjusted(-8, -8, 8, 8)
        step_seconds, ticks = self.ruler_ticks(dirty.left(), dirty.right())
        track_bottom = self.timeline_content_bottom()
        # Sleek Studio 2.0 ruler header band
        p.fillRect(0, 0, self.width(), 33, QColor('#0F1219'))
        p.setPen(QColor('#1E222E')); p.drawLine(0, 33, self.width(), 33)
        # Smart Background Render Cache status bar (Red = needs cache, Amber = rendering, Blue = cached)
        if self.show_smart_render_bar and self._smart_cache_spans:
            from .smart_render_cache import CACHE_STATE_COLORS
            p.save()
            p.setPen(Qt.PenStyle.NoPen)
            for span in self._smart_cache_spans:
                col_hex = CACHE_STATE_COLORS.get(getattr(span, 'state', 'clean'))
                if not col_hex:
                    continue
                sx = 88.0 + float(span.start_frame) * self.scale
                sw = max(4.0, float(span.end_frame - span.start_frame) * self.scale)
                bar_r = QRectF(sx, 0.5, sw, 3.5)
                if dirty.intersects(bar_r.toAlignedRect()):
                    p.setBrush(QColor(col_hex))
                    p.drawRoundedRect(bar_r, 1.5, 1.5)
            p.restore()
        # Center-anchored unified overlay layout:
        #   [Ruler 0..33]
        #   [Open Upper Blank Drop Zone: 34..utop]
        #   [Unified Upper Overlay Lanes above V1: video PiP + subtitles + stickers + FX]
        #   [★ Main Track V1 centered vertically]
        #   [Audio Lanes below V1: A1, A2, ...]
        #   [Open Lower Blank Drop Zone: tbot..bottom]
        upper_layout = self._upper_lane_layout()
        upper_count = upper_layout['upper_count']
        base_upper = upper_layout['base_upper']
        utop = self.upper_tracks_top()
        vtop = self.video_tracks_top()
        v1_y = self.main_track_y()
        tbot = self.tracks_bottom()
        canvas_bottom = max(self.height(), track_bottom)
        lane_h = self.track_stride - 7

        # Upper open blank drop zone (drag video / subtitle / sticker / FX here to auto-add upper lane)
        if utop > self._RULER_HEIGHT:
            p.fillRect(0, self._RULER_HEIGHT, self.width(), utop - self._RULER_HEIGHT, QColor('#080A0F'))
            p.setPen(QPen(QColor('#1D2234'), 1, Qt.PenStyle.DashLine))
            p.drawLine(88, utop - 2, self.width(), utop - 2)
            if utop - self._RULER_HEIGHT >= 30:
                p.setPen(QColor('#3E4661'))
                hint_r = QRectF(100, self._RULER_HEIGHT + 4, max(120, self.width() - 120), utop - self._RULER_HEIGHT - 8)
                p.drawText(hint_r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           tr('↑ Drop video, subtitle, sticker, or FX into open space to add an upper lane'))

        # Extra dynamic overlay-only unified upper lanes (when overlapping subtitles/stickers/FX stack above V_top)
        for lane in range(upper_count - 1, base_upper - 1, -1):
            ly = self.upper_lane_y(lane)
            lane_bg = QColor('#10111B') if lane % 2 == 0 else QColor('#0D0E17')
            p.fillRect(88, ly, max(0, self.width() - 88), lane_h, lane_bg)
            p.setPen(QColor('#1A1D2B')); p.drawLine(88, ly + lane_h, self.width(), ly + lane_h)

        # Permanent clip track lanes (upper shared video/overlay lanes, centered V1 main spine, audio lanes below)
        main_v1 = self.project.video_tracks[0] if self.project.video_tracks else -1
        for row_idx in range(self.project.track_count):
            ry = vtop + row_idx * self.track_stride
            tid = self.project.track_at_row(row_idx)
            is_main_v1 = (tid == main_v1)
            if is_main_v1:
                lane_bg = QColor('#17142C') if self.magnetic_enabled else QColor('#131624')
            else:
                lane_bg = QColor('#101218') if row_idx % 2 == 0 else QColor('#0D0F15')
            p.fillRect(88, ry, max(0, self.width() - 88), lane_h, lane_bg)
            if is_main_v1:
                guide_c = QColor('#7C5CFF') if self.magnetic_enabled else QColor('#343054')
                p.setPen(QPen(guide_c, 1.4 if self.magnetic_enabled else 1.0))
                p.drawLine(88, ry, self.width(), ry)
                p.drawLine(88, ry + lane_h, self.width(), ry + lane_h)
            else:
                p.setPen(QColor('#191D28')); p.drawLine(88, ry + lane_h, self.width(), ry + lane_h)

        # Lower open blank drop zone (drag audio / SFX here to auto-add audio track)
        if canvas_bottom > tbot:
            p.fillRect(0, tbot, self.width(), canvas_bottom - tbot, QColor('#080A0F'))
            p.setPen(QPen(QColor('#172A30'), 1, Qt.PenStyle.DashLine))
            p.drawLine(88, tbot + 1, self.width(), tbot + 1)
            if canvas_bottom - tbot >= 30:
                p.setPen(QColor('#2E4C56'))
                lhint_r = QRectF(100, tbot + 6, max(120, self.width() - 120), min(46, canvas_bottom - tbot - 10))
                p.drawText(lhint_r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           tr('↓ Drop audio or sound effects into open space to add an audio track'))

        for sec in ticks:
            x = 88 + sec * fps * self.scale
            p.setPen(QColor('#151923')); p.drawLine(int(x), 34, int(x), canvas_bottom)
            p.setPen(QColor('#353B4E')); p.drawLine(int(x), 23, int(x), 33)
            p.setPen(QColor('#7A8198')); p.drawText(int(x) + 4, 15, f'{sec // 60}:{sec % 60:02}')
            # Minor half-step tick
            half_x = x + (step_seconds * 0.5) * fps * self.scale
            if half_x < self.width():
                p.setPen(QColor('#242938')); p.drawLine(int(half_x), 28, int(half_x), 33)
        start, end = self.preview_selection
        p.save()
        p.setClipRect(QRectF(88, 0, max(0, self.width() - 88), 33))
        if start is not None and end is not None and start < end:
            p.fillRect(QRectF(88 + start * self.scale, 24, (end - start) * self.scale, 8), QColor('#46348F'))
        p.setPen(QPen(QColor('#9D84FF'), 2))
        for frame, label in ((start, 'I'), (end, 'O')):
            if frame is not None:
                x = 88 + frame * self.scale
                p.drawLine(int(x), 2, int(x), 32)
                p.drawText(int(x) + 3, 11, label)
        p.restore()
        # Left gutter separator
        p.setPen(QColor('#1B2030')); p.drawLine(87, 34, 87, canvas_bottom)
        # Left headers for extra dynamic unified overlay lanes (above V_top)
        for lane in range(upper_count - 1, base_upper - 1, -1):
            ly = self.upper_lane_y(lane)
            p.fillRect(0, ly, 87, lane_h, QColor('#11121D'))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#A78BFA'))
            p.drawRoundedRect(QRectF(2, ly + 6, 3.0, max(16, lane_h - 12)), 1.5, 1.5)
            p.setPen(QColor('#1E2130')); p.drawLine(0, ly + lane_h, 87, ly + lane_h)
            p.setPen(QColor('#CFC7EE'))
            p.drawText(QRectF(10, ly, 72, lane_h), Qt.AlignmentFlag.AlignVCenter,
                       f'✦ {tr("Layer {n}", n=lane + 1)}')
        # Permanent left track headers: ONLY Video & Audio tracks
        lane_h = self.track_stride - 7
        for row_idx, tid in enumerate(self.project.timeline_rows):
            y = vtop + row_idx * self.track_stride
            is_main_v1 = (tid == main_v1)
            header_bg = (QColor('#18152D') if self.magnetic_enabled else QColor('#141724')) if is_main_v1 else QColor('#11141C')
            p.fillRect(0, y, 87, lane_h, header_bg)
            if is_main_v1:
                accent = QColor('#9D7BFF') if self.magnetic_enabled else QColor('#8B6AFF')
            else:
                accent = QColor('#7C5CFF') if self.project.is_video_track(tid) else QColor('#1F9D8B')
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawRoundedRect(QRectF(2, y + 6, 3.5 if is_main_v1 else 3.0, max(16, lane_h - 12)), 1.5, 1.5)
            p.setPen(QColor('#2B254A') if is_main_v1 else QColor('#1D212D')); p.drawLine(0, y + lane_h, 87, y + lane_h)
            p.setPen(QColor('#EDE9FE') if is_main_v1 else QColor('#C8CEDF'))
            p.drawText(QRectF(7, y, 22, lane_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._track_short_badge(tid))
            if is_main_v1 and self.magnetic_enabled:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor('#A78BFA'))
                p.drawEllipse(QRectF(10, y + lane_h - 8, 5, 5))
            # Live per-track mini vertical LED audio meter on unmuted audio tracks
            if not self.project.is_video_track(tid):
                trk_muted = tid in getattr(self.project, 'muted_tracks', ())
                led_h = max(14.0, lane_h - 14.0)
                led_top = y + 7.0
                p.fillRect(QRectF(81.5, led_top, 3.5, led_h), QColor('#161B26'))
                lvl = 0.0 if trk_muted else max(self._live_audio_levels)
                if lvl > 0.01:
                    fh = led_h * lvl
                    lcol = '#EF4444' if lvl >= 0.92 else ('#F59E0B' if lvl >= 0.72 else '#34D399')
                    p.fillRect(QRectF(81.5, led_top + led_h - fh, 3.5, fh), QColor(lcol))
        # Draw stretchable FX adjustment layer clips on their dedicated FX tracks (viewport-culled)
        for ec in sorted(getattr(self.project, 'effect_clips', ()), key=lambda item: (item.track, item.start)):
            er = self.effect_clip_rect(ec)
            if not region.intersects(er):
                continue
            fx_selected = ec.id == self.effect_clip_selection
            if fx_selected:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(192, 132, 252, 85), 4))
                p.drawRoundedRect(er.adjusted(-1, -1, 1, 1), 7, 7)
            fill_hex = ec.color if ec.enabled else '#272434'
            base_c = QColor(fill_hex)
            fill_c = base_c.darker(155) if ec.enabled else base_c
            border_c = QColor('#e8ccff') if fx_selected else (base_c.lighter(125) if ec.enabled else QColor('#585470'))
            p.setBrush(fill_c)
            p.setPen(QPen(border_c, 1.8 if fx_selected else 1.1))
            p.drawRoundedRect(er, 6, 6)
            p.save(); p.setClipRect(er.adjusted(5, 0, -5, 0))
            p.setPen(QColor(255, 255, 255, 34))
            p.drawLine(self._point(er.left() + 4, er.top() + 1), self._point(er.right() - 4, er.top() + 1))
            p.setPen(QColor('#f6eeff') if ec.enabled else QColor('#9a96b2'))
            sec_tag = f' · {ec.duration / fps:.1f}s' if er.width() >= 92 else ''
            fx_label = f'✦ {ec.name}{sec_tag}' + (f' ({tr("Off")})' if not ec.enabled else '')
            p.drawText(er.adjusted(7, 0, -7, 0), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(fx_label, Qt.TextElideMode.ElideRight, max(0, int(er.width() - 14))))
            for key in ec.mix_keys:
                if 0 <= key.frame < ec.duration:
                    p.save()
                    p.translate(er.left() + key.frame*self.scale, er.bottom()-6)
                    p.rotate(45)
                    p.fillRect(QRectF(-2.5,-2.5,5,5),QColor('#ffe1ac'))
                    p.restore()
            p.restore()
            if er.width() >= 14:
                p.setPen(QPen(QColor('#eed8ff' if fx_selected else '#b794f4'), 2 if fx_selected else 1.3))
                inset = min(3.0, er.width() / 4.0)
                for hx in (er.left() + inset, er.right() - inset):
                    p.drawLine(self._point(hx, er.top() + 8), self._point(hx, er.bottom() - 8))
        media = {m.id: m for m in self.project.media}
        # A long timeline can contain hundreds of offscreen clips. Only
        # visit cards intersecting this paint, including their glow/handles.
        rows = {track:index for index,track in enumerate(self.project.timeline_rows)}
        for c in sorted(self.project.clips, key=lambda c: (rows.get(c.track,0), c.start)):
            r = self.rect_for(c)
            if not region.intersects(r):
                continue
            is_vid = self.project.is_video_track(c.track)
            source = media.get(c.media_id)
            is_compound = bool(source is not None and getattr(source, 'compound_id', ''))
            clip_enabled = bool(getattr(c, 'enabled', True))
            label_key = str(getattr(c, 'color_label', '') or '')
            _label_hex = {
                'violet': '#7C5CFF', 'blue': '#3B82F6', 'teal': '#14B8A6',
                'green': '#22C55E', 'amber': '#F59E0B', 'coral': '#F97316',
                'rose': '#F43F5E', 'gray': '#64748B',
            }.get(label_key, '')
            if not clip_enabled:
                color = '#171923'
            elif self.project.is_track_edit_locked(c.track):
                color = '#383028'
            elif is_compound:
                color = '#123338'
            else:
                color = '#1E2A45' if is_vid else '#112829'
            selected = c.id in self.selected_clip_ids or c.id == self.selection
            if selected:
                glow = (QColor(45, 212, 191, 70) if is_compound
                        else (QColor(124, 92, 255, 72) if is_vid else QColor(45, 212, 191, 68)))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(glow, 3.5))
                p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), 8, 8)
            if not clip_enabled:
                border_color = '#707793' if selected else '#383E52'
            elif _label_hex:
                border_color = _label_hex
            elif is_compound:
                border_color = '#2DD4BF' if selected else '#1F8A7B'
            else:
                border_color = ('#7C5CFF' if is_vid else '#2DD4BF') if selected else ('#32446B' if is_vid else '#1F7068')
            p.setBrush(QColor(color)); p.setPen(QPen(QColor(border_color), 1.8 if selected else 1.0))
            p.drawRoundedRect(r, 7, 7)
            if _label_hex and r.width() >= 14:
                p.save()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(_label_hex))
                p.drawRoundedRect(QRectF(r.left() + 1.5, r.top() + 3.0, 3.5, max(4.0, r.height() - 6.0)), 1.5, 1.5)
                p.restore()
            has_video_thumb = source is not None and source.has_video and not is_compound and is_vid and r.width() >= 36
            if has_video_thumb:
                self.paint_clip_filmstrip(p, c, source, r)
            has_waveform = source is not None and source.has_audio and not is_compound and not has_video_thumb
            if has_waveform:
                self.paint_source_waveform(p, c, source, r)
            p.save(); p.setClipRect(r.adjusted(5, 0, -5, 0))
            if has_video_thumb:
                p.fillRect(r.adjusted(2, 2, -2, -23), QColor(12, 12, 20, 175))
            if r.width() >= 12:
                p.setPen(QColor(255, 255, 255, 26))
                p.drawLine(self._point(r.left() + 5, r.top() + 1), self._point(r.right() - 5, r.top() + 1))
            p.setPen(QColor('#858BA3') if not clip_enabled else QColor('#f4f2fc'))
            badge_width = self.group_badge_width(p, c, r)
            right_inset = badge_width + 8 if badge_width else 4
            clip_title = (media.get(c.media_id).name if c.media_id in media else tr('Missing'))
            if not clip_enabled:
                clip_title = f'[{tr("Disabled")}] {clip_title}'
            p.drawText(r.adjusted(7, 0, -right_inset, -21 if (has_waveform or has_video_thumb) else 0),
                       Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(
                           clip_title,
                           Qt.TextElideMode.ElideRight, max(0, int(r.width() - 7 - right_inset))))
            p.restore()
            fade_in_val = (self._fade_drag['frames']
                           if self._fade_drag and self._fade_drag['clip_id'] == c.id and self._fade_drag['edge'] == 'in'
                           else c.fade_in)
            fade_out_val = (self._fade_drag['frames']
                            if self._fade_drag and self._fade_drag['clip_id'] == c.id and self._fade_drag['edge'] == 'out'
                            else c.fade_out)
            if fade_in_val or fade_out_val:
                p.save()
                p.setPen(QPen(QColor('#c4a8ff'), 1.3))
                if fade_in_val:
                    fi_w = min(r.width() * 0.5, fade_in_val * self.scale)
                    tri = QPainterPath()
                    tri.moveTo(r.topLeft()); tri.lineTo(r.topLeft() + self._point(fi_w, 0)); tri.lineTo(r.bottomLeft()); tri.closeSubpath()
                    p.fillPath(tri, QColor(185, 158, 255, 42))
                    p.drawLine(r.bottomLeft(), r.topLeft() + self._point(fi_w, 0))
                if fade_out_val:
                    fo_w = min(r.width() * 0.5, fade_out_val * self.scale)
                    tri = QPainterPath()
                    tri.moveTo(r.topRight()); tri.lineTo(r.topRight() - self._point(fo_w, 0)); tri.lineTo(r.bottomRight()); tri.closeSubpath()
                    p.fillPath(tri, QColor(185, 158, 255, 42))
                    p.drawLine(r.topRight() - self._point(fo_w, 0), r.bottomRight())
                p.restore()
            if selected and r.width() >= 32 and not self.project.is_track_edit_locked(c.track):
                p.save()
                fi_hx = r.left() + min(r.width() * 0.45, fade_in_val * self.scale)
                fo_hx = r.right() - min(r.width() * 0.45, fade_out_val * self.scale)
                p.setBrush(QColor('#e9ddff'))
                p.setPen(QPen(QColor('#5b3cc4'), 1.0))
                p.drawEllipse(QRectF(fi_hx - 3.0, r.top() + 2.0, 6.0, 6.0))
                p.drawEllipse(QRectF(fo_hx - 3.0, r.top() + 2.0, 6.0, 6.0))
                p.restore()
            if not is_vid and r.width() >= 36 and r.height() >= 30:
                eff_db = (self._gain_drag['gain_db']
                          if self._gain_drag and self._gain_drag['clip_id'] == c.id
                          else float(c.gain_db))
                env_active = self._env_drag is not None and self._env_drag['clip_id'] == c.id
                akfs = getattr(c, 'audio_gain_keyframes', ())
                p.save()
                if env_active:
                    fps_e = max(1.0, float(self.project.fps))
                    pts_src = self._env_drag['points']
                    active_idx = self._env_drag['index']
                    poly_pts = []
                    for s_i, db_i in pts_src:
                        kx = max(r.left() + 4.0, min(r.right() - 4.0, r.left() + (s_i * fps_e / 48000.0) * self.scale))
                        ky = self._gain_line_y(c, r, override_db=eff_db + float(db_i))
                        poly_pts.append(self._point(kx, ky))
                    p.setPen(QPen(QColor('#6EE7B7'), 2.0))
                    for pi in range(len(poly_pts) - 1):
                        p.drawLine(poly_pts[pi], poly_pts[pi + 1])
                    for pi, pt_k in enumerate(poly_pts):
                        if pi == active_idx:
                            p.setBrush(QColor('#34D399'))
                            p.setPen(QPen(QColor('#FFFFFF'), 1.5))
                            p.drawEllipse(pt_k, 4.8, 4.8)
                        else:
                            p.setBrush(QColor('#10B981'))
                            p.setPen(QPen(QColor('#FFFFFF'), 0.9))
                            p.drawEllipse(pt_k, 3.2, 3.2)
                elif len(akfs) >= 2 and not (self._gain_drag and self._gain_drag['clip_id'] == c.id):
                    fps_e = max(1.0, float(self.project.fps))
                    poly_pts = []
                    for k in sorted(akfs, key=lambda item: item.sample):
                        kx = max(r.left() + 4.0, min(r.right() - 4.0, r.left() + (k.sample * fps_e / 48000.0) * self.scale))
                        ky = self._gain_line_y(c, r, override_db=eff_db + float(k.offset_db))
                        poly_pts.append(self._point(kx, ky))
                    p.setPen(QPen(QColor('#34D399'), 1.8))
                    for pi in range(len(poly_pts) - 1):
                        p.drawLine(poly_pts[pi], poly_pts[pi + 1])
                    p.setBrush(QColor('#10B981'))
                    p.setPen(QPen(QColor('#FFFFFF'), 0.9))
                    for pt_k in poly_pts:
                        p.drawEllipse(pt_k, 3.2, 3.2)
                else:
                    gy = self._gain_line_y(c, r, override_db=eff_db)
                    line_col = '#67f5db' if (self._gain_drag and self._gain_drag['clip_id'] == c.id) else '#2DD4BF'
                    p.setPen(QPen(QColor(line_col), 1.6 if self._gain_drag and self._gain_drag['clip_id'] == c.id else 1.1))
                    p.drawLine(self._point(r.left() + 6, gy), self._point(r.right() - 6, gy))
                p.restore()
            self.paint_group_badge(p, c, r)
            if is_vid:
                self.paint_clip_feature_badges(p, c, r)
                fx_stk = getattr(c, 'live_fx_stack', None)
                if fx_stk is not None and fx_stk.has_active_nodes() and r.width() >= 48:
                    n_fx = sum(1 for nd in fx_stk.nodes if nd.enabled and nd.opacity > 1e-3)
                    badge_txt = f'FX×{n_fx}'
                    bw = p.fontMetrics().horizontalAdvance(badge_txt) + 10
                    bx = r.right() - bw - 5
                    by = r.top() + 3
                    p.save()
                    p.setPen(QPen(QColor('#C4B5FD'), 0.8))
                    p.setBrush(QColor(124, 92, 255, 215))
                    p.drawRoundedRect(QRectF(bx, by, bw, 15), 4, 4)
                    p.setPen(QColor('#FFFFFF'))
                    p.drawText(QRectF(bx, by, bw, 15), Qt.AlignmentFlag.AlignCenter, badge_txt)
                    p.restore()
                # Amber-gold Speed Ramp visual curve overlay & speed pill when clip speed != 1x
                spd_f = float(c.speed)
                if abs(spd_f - 1.0) > 0.01 and r.width() >= 44:
                    p.save()
                    spd_txt = f'⚡ {spd_f:.2g}×'
                    sw_p = p.fontMetrics().horizontalAdvance(spd_txt) + 10
                    sx_p = r.right() - sw_p - 5
                    sy_p = r.bottom() - 18
                    # Draw subtle amber velocity wave across clip bottom
                    wave_y = r.bottom() - 6.0 if spd_f < 1.0 else r.bottom() - 12.0
                    p.setPen(QPen(QColor(245, 158, 11, 210), 1.6))
                    p.drawLine(self._point(r.left() + 6.0, wave_y), self._point(max(r.left() + 8.0, sx_p - 4.0), wave_y))
                    p.setPen(QPen(QColor('#FDE68A'), 0.8))
                    p.setBrush(QColor(180, 83, 9, 220))
                    p.drawRoundedRect(QRectF(sx_p, sy_p, sw_p, 14), 4, 4)
                    p.setPen(QColor('#FFFBEB'))
                    p.drawText(QRectF(sx_p, sy_p, sw_p, 14), Qt.AlignmentFlag.AlignCenter, spd_txt)
                    p.restore()
            # Visual diamond keyframe markers painted directly on timeline clips (Motion / Mask / Live FX / Audio Gain)
            if r.width() >= 18:
                kf_sets = []
                if is_vid and getattr(c, 'motion_keyframes', ()):
                    kf_sets.append(([k.frame for k in c.motion_keyframes], '#38BDF8', r.bottom() - 7))
                if is_vid and getattr(c.mask, 'center_keys', ()):
                    kf_sets.append(([k.frame for k in c.mask.center_keys], '#FBBF24', r.bottom() - 14))
                stk = getattr(c, 'live_fx_stack', None)
                if is_vid and stk is not None and getattr(stk, 'nodes', ()):
                    lfx_frames = sorted({int(kf['frame']) for n in stk.nodes for kf in (n.keyframes or ())})
                    if lfx_frames:
                        kf_sets.append((lfx_frames, '#C084FC', r.bottom() - 14))
                if getattr(c, 'audio_gain_keyframes', ()):
                    fps_k = max(1.0, float(self.project.fps))
                    kf_sets.append(([int(round(k.sample * fps_k / 48000.0)) for k in c.audio_gain_keyframes], '#2DD4BF', r.bottom() - 7))
                for kframes, kcol, ky in kf_sets:
                    xs = [r.left() + kf * self.scale for kf in sorted(kframes) if 0 <= kf < c.duration]
                    if len(xs) >= 2:
                        p.setPen(QPen(QColor(kcol), 1.0, Qt.PenStyle.DotLine))
                        p.drawLine(self._point(xs[0], ky), self._point(xs[-1], ky))
                    for kx in xs:
                        if r.left() + 3 <= kx <= r.right() - 3:
                            p.save()
                            p.translate(kx, ky)
                            p.rotate(45)
                            p.setPen(QPen(QColor('#0B0D14'), 0.8))
                            p.setBrush(QColor(kcol))
                            p.drawRect(QRectF(-3.0, -3.0, 6.0, 6.0))
                            p.restore()
            pair = av_link(self.project, c.id)
            pair_selected = pair is not None and pair == linked_pair(self.project, self.selected_clip_ids)
            if ((c.id == self.selection and pair is None or pair_selected)
                    and not locked_clips(self.project, reconcile_group_ids(self.project, (c.id,)))
                    and clip_group(self.project, c.id) is None):
                p.setPen(QPen(QColor('#dfd4ff'), 2))
                inset = min(3, r.width() / 4)
                for handle_x in (r.left() + inset, r.right() - inset):
                    p.drawLine(self._point(handle_x, r.top() + 14), self._point(handle_x, r.bottom() - 14))
        # Paint emerald bowtie badges for Audio Crossfades bridging adjacent clips
        if getattr(self.project, 'audio_crossfades', ()):
            clips_by_id = {c.id: c for c in self.project.clips}
            for xf in self.project.audio_crossfades:
                lc = clips_by_id.get(xf.left_clip_id)
                if lc is None:
                    continue
                cut_x = 88 + lc.end * self.scale
                if xf.mode == 'legacy':
                    half_w = max(12.0 + p.fontMetrics().horizontalAdvance(tr('Old')) / 2, 16.)
                else:
                    half_w = max(8.0, min(28.0, xf.duration_frames * self.scale * 0.5))
                ry = self.video_tracks_top() + self.project.track_row_index(xf.track) * self.track_stride
                lh = self.track_stride - 10
                xr = QRectF(cut_x - half_w, ry + 3, half_w * 2, max(12, lh - 6))
                p.save()
                legacy = xf.mode == 'legacy'
                p.setBrush(QColor(194, 132, 33, 95) if legacy else QColor(20, 184, 166, 95))
                p.setPen(QPen(QColor('#FBBF24' if legacy else '#2DD4BF'), 1.2))
                p.drawRoundedRect(xr, 4, 4)
                if legacy:
                    p.drawText(xr, Qt.AlignmentFlag.AlignCenter, tr('Old'))
                else:
                    p.drawLine(xr.topLeft() + self._point(2, 2), xr.bottomRight() - self._point(2, 2))
                    p.drawLine(xr.bottomLeft() + self._point(2, -2), xr.topRight() + self._point(-2, 2))
                p.restore()
        paint_transitions(self, p)
        # Subtitles and Stickers render directly inside the unified upper lanes above V1!
        for caption in self.project.captions:
            r = self.caption_rect(caption)
            if not region.intersects(r):
                continue
            cap_sel = caption.id == self.caption_selection
            p.setBrush(QColor('#593F1A')); p.setPen(QPen(QColor('#F6C86E' if cap_sel else '#B57F32'), 1.8 if cap_sel else 1.1))
            p.drawRoundedRect(r, 5, 5)
            p.save(); p.setClipRect(r.adjusted(4, 0, -4, 0)); p.setPen(QColor('#FFF8E7'))
            cap_txt = f'T  {caption.text.replace(chr(10), " / ")}'
            p.drawText(r.adjusted(6, 0, -5, 0), Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(cap_txt, Qt.TextElideMode.ElideRight, max(0, int(r.width() - 11)))); p.restore()
            if cap_sel and r.width() >= 14:
                p.setPen(QPen(QColor('#FFE6A8'), 1.8))
                inset = min(3.0, r.width() / 4.0)
                for hx in (r.left() + inset, r.right() - inset):
                    p.drawLine(self._point(hx, r.top() + 5), self._point(hx, r.bottom() - 5))
        for overlay in sorted(self.project.overlays, key=lambda o: (o.z_order, o.id)):
            r = self.overlay_rect(overlay)
            if not region.intersects(r):
                continue
            ov_sel = overlay.id == self.overlay_selection
            p.setBrush(QColor('#5A3878' if overlay.enabled else '#31303f'))
            p.setPen(QPen(QColor('#F5A6D4' if ov_sel else '#9B6EC4'), 2 if ov_sel else 1.1))
            p.drawRoundedRect(r, 5, 5)
            p.save(); p.setClipRect(r.adjusted(4, 0, -4, 0)); p.setPen(QColor('#FFF0FA'))
            ov_txt = f'✦  {self.sticker_names.get(overlay.asset_path, Path(overlay.asset_path).stem)}' + (tr(' · hidden') if not overlay.enabled else '')
            p.drawText(r.adjusted(6, 0, -5, 0), Qt.AlignmentFlag.AlignVCenter, p.fontMetrics().elidedText(ov_txt, Qt.TextElideMode.ElideRight, max(0, int(r.width() - 11)))); p.restore()
            if ov_sel and r.width() >= 14:
                p.setPen(QPen(QColor('#f5d0fe'), 1.8))
                inset = min(3.0, r.width() / 4.0)
                for hx in (r.left() + inset, r.right() - inset):
                    p.drawLine(self._point(hx, r.top() + 5), self._point(hx, r.bottom() - 5))
        paint_marker_band(self, p)
        x = 88 + self.playhead * self.scale
        p.setPen(QPen(QColor(124, 92, 255, 55), 5)); p.drawLine(int(x), 24, int(x), canvas_bottom)
        p.setPen(QPen(QColor('#7C5CFF'), 1.8)); p.drawLine(int(x), 23, int(x), canvas_bottom)
        cap = QPainterPath()
        cap.moveTo(x - 5.5, 16)
        cap.lineTo(x + 5.5, 16)
        cap.lineTo(x + 5.5, 22)
        cap.lineTo(x, 27)
        cap.lineTo(x - 5.5, 22)
        cap.closeSubpath()
        p.setPen(QPen(QColor('#B9A6FF'), 1)); p.setBrush(QColor('#7C5CFF'))
        p.drawPath(cap)
        if not self.marquee_rect.isEmpty():
            p.setBrush(QColor(127, 94, 232, 55))
            p.setPen(QPen(QColor('#a285ff'), 1.5, Qt.PenStyle.DashLine))
            p.drawRect(self.marquee_rect)
        if not self.project.clips:
            p.setPen(QColor('#7f7c96'))
            p.drawText(QRectF(112, v1_y, max(200, self.width() - 130), lane_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       tr('Import media, then add it to a track. Your source files stay untouched.'))
        gesture = self.trim_drag
        if gesture is not None:
            original = next(c for c in self.project.clips if c.id == gesture.clip_id)
            rect = self.rect_for(gesture.candidate or original)
            color = QColor('#ff9a8b' if gesture.error else '#9cffe2')
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            for outline in self.trim_preview_rects():
                p.drawRoundedRect(outline, 4, 4)
            if gesture.snap_frame is not None:
                self._paint_snap_guide(p, gesture.snap_frame, track_bottom, color)
            text = self.trim_preview_text()
            label = self.trim_preview_label_rect(text, rect)
            p.fillRect(label, QColor('#111820'))
            p.setPen(color)
            p.drawText(label.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(label.width() - 16))))
        gesture = self.drag
        if gesture is not None and gesture.dragged and gesture.candidates:
            # Show glowing drop-strip inside the open upper or lower blank zone during single-clip drag
            if len(gesture.clip_ids) == 1:
                orig_anchor = gesture.originals[0]
                is_vid_drag = self.project.is_video_track(orig_anchor.track)
                armed = bool(gesture.create_new_track)
                if is_vid_drag:
                    strip_y = max(float(self._RULER_HEIGHT + 6), float(utop) - 36.0)
                    strip_r = QRectF(88.0, strip_y, max(120.0, float(self.width() - 92)), 28.0)
                    strip_col = QColor('#A78BFA')
                    strip_txt = tr('+ New Video Track V{n}', n=len(self.project.video_tracks) + 1)
                else:
                    strip_y = float(tbot + 8)
                    strip_r = QRectF(88.0, strip_y, max(120.0, float(self.width() - 92)), 28.0)
                    strip_col = QColor('#2DD4BF')
                    strip_txt = tr('+ New Audio Track A{n}', n=len(self.project.audio_tracks) + 1)
                p.save()
                bg_strip = QColor(strip_col); bg_strip.setAlpha(52 if armed else 20)
                pen_strip = QColor(strip_col); pen_strip.setAlpha(235 if armed else 110)
                p.setBrush(bg_strip)
                p.setPen(QPen(pen_strip, 1.6 if armed else 1.0, Qt.PenStyle.DashLine))
                p.drawRoundedRect(strip_r, 5, 5)
                p.setPen(QColor('#F5F3FF' if is_vid_drag else '#CCFBF1') if armed else pen_strip)
                p.drawText(strip_r.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, strip_txt)
                p.restore()
            color = QColor('#ff9a8b' if gesture.error else ('#a78bfa' if gesture.create_new_track == 'video' else ('#2dd4bf' if gesture.create_new_track == 'audio' else '#9cffe2')))
            fill = QColor(color)
            fill.setAlpha(52 if gesture.create_new_track else 35)
            p.setBrush(fill)
            p.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            if gesture.create_new_track:
                cand = gesture.candidates[0]
                ghost_y = max(float(self._RULER_HEIGHT + 6), float(utop) - 36.0) if gesture.create_new_track == 'video' else float(tbot + 8)
                ghost_h = 28.0
                ghost_r = QRectF(88.0 + cand.start * self.scale, ghost_y, max(24.0, cand.duration * self.scale), ghost_h)
                p.drawRoundedRect(ghost_r, 5, 5)
                rect = ghost_r
            else:
                for candidate in gesture.candidates:
                    p.drawRoundedRect(self.rect_for(candidate), 4, 4)
                anchor = next(c for c in gesture.candidates if c.id == gesture.anchor_id)
                rect = self.rect_for(anchor)
            if gesture.snap_frame is not None and not gesture.error:
                self._paint_snap_guide(p, gesture.snap_frame, canvas_bottom, color)
            text = self.move_preview_text()
            visible = QRectF(self.visibleRegion().boundingRect())
            width = min(p.fontMetrics().horizontalAdvance(text) + 28, max(1, visible.width() - 12))
            left = max(visible.left() + 6, min(rect.left(), visible.right() - width - 6))
            label_y = (rect.bottom() + 4) if gesture.create_new_track == 'video' else (rect.top() + 3)
            label = QRectF(left, label_y, width, 24)
            p.fillRect(label, QColor('#111820'))
            p.setPen(color)
            p.drawText(label.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(width - 16))))

        if self._caption_drag is not None and self._caption_drag.get('dragged'):
            cd = self._caption_drag
            cap_top = max(float(self._RULER_HEIGHT + 6), float(self.upper_lane_y(cd['layer'])) + max(4, (self.track_stride - 10 - 26) // 2))
            cr = QRectF(88.0 + cd['start'] * self.scale, cap_top,
                        max(6.0, cd['duration'] * self.scale), 26.0)
            col = QColor('#ff9a8b' if cd.get('blocked') else '#F6C86E')
            fill = QColor(col); fill.setAlpha(48)
            p.setBrush(fill)
            p.setPen(QPen(col, 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(cr, 5, 5)
            if cd.get('snap_frame') is not None and not cd.get('blocked'):
                self._paint_snap_guide(p, cd['snap_frame'], canvas_bottom, col)
            tag = (tr_error(cd['blocked']) if cd.get('blocked')
                   else f'{cd["start"] / fps:.2f}s · {cd["duration"] / fps:.2f}s'
                   + (f' · L{cd["layer"] + 1}' if cd['layer'] > 0 else ''))
            pw = max(72.0, p.fontMetrics().horizontalAdvance(tag) + 16)
            pill = QRectF(max(92.0, cr.left()), max(36.0, cr.top() - 22.0), pw, 20.0)
            p.fillRect(pill, QColor('#1A140B'))
            p.setPen(col)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)

        if self._overlay_drag is not None and self._overlay_drag.get('dragged'):
            od = self._overlay_drag
            ov_lane = max(0, int(od.get('z_order', 0)))
            ov_top = max(float(self._RULER_HEIGHT + 6), float(self.upper_lane_y(ov_lane)) + max(4, (self.track_stride - 10 - 26) // 2))
            or_r = QRectF(88.0 + od['start'] * self.scale, ov_top,
                          max(6.0, od['duration'] * self.scale), 26.0)
            col = QColor('#F5A6D4')
            fill = QColor(col); fill.setAlpha(48)
            p.setBrush(fill)
            p.setPen(QPen(col, 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(or_r, 5, 5)
            if od.get('snap_frame') is not None:
                self._paint_snap_guide(p, od['snap_frame'], canvas_bottom, col)
            tag = f'{od["start"] / fps:.2f}s · {od["duration"] / fps:.2f}s' + (f' · L{ov_lane + 1}' if ov_lane > 0 else '')
            pw = max(72.0, p.fontMetrics().horizontalAdvance(tag) + 16)
            pill = QRectF(max(92.0, or_r.left()), max(36.0, or_r.top() - 22.0), pw, 20.0)
            p.fillRect(pill, QColor('#1E1328'))
            p.setPen(col)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)

        if self._fx_drag is not None:
            fd = self._fx_drag
            fx_top = max(float(self._RULER_HEIGHT + 6), float(self.upper_lane_y(fd['track'])) + max(2, (self.track_stride - 10 - 32) // 2))
            fr = QRectF(88 + fd['start'] * self.scale, fx_top,
                        max(8.0, fd['duration'] * self.scale), 32.0)
            color = QColor('#9cffe2')
            fill = QColor(color); fill.setAlpha(45)
            p.setBrush(fill)
            p.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(fr, 6, 6)
            if fd.get('snap_frame') is not None:
                self._paint_snap_guide(p, fd['snap_frame'], canvas_bottom, color)

        rects = self.media_drop_preview_rects()
        if rects:
            is_new_lane = (self._media_drop_preview is not None and self._media_drop_preview[0] is None)
            accent = QColor('#a78bfa' if is_new_lane else '#9cffe2')
            fill = QColor(167, 139, 250, 52) if is_new_lane else QColor(156, 255, 226, 40)
            p.setPen(QPen(accent, 2, Qt.PenStyle.DashLine))
            p.setBrush(fill)
            for rect in rects:
                p.drawRoundedRect(rect, 4, 4)
            if is_new_lane and len(self._media_drop_preview) >= 3:
                kind = self._media_drop_preview[2]
                badge_txt = tr('+ New Video Track') if kind == 'video' else tr('+ New Audio Track')
                r0 = rects[0]
                bw = max(116.0, p.fontMetrics().horizontalAdvance(badge_txt) + 16)
                pill = QRectF(r0.left() + 4, r0.top() + 3, bw, 20)
                p.fillRect(pill, QColor('#18132E'))
                p.setPen(accent)
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, badge_txt)
        if self._asset_drop_preview is not None:
            ar, acol, alabel = self._asset_drop_preview
            c = QColor(acol)
            fill = QColor(c); fill.setAlpha(48)
            p.setPen(QPen(c, 2, Qt.PenStyle.DashLine))
            p.setBrush(fill)
            p.drawRoundedRect(ar, 5, 5)
            bw = max(84.0, p.fontMetrics().horizontalAdvance(alabel) + 16)
            pill = QRectF(ar.left() + 4, ar.top() + 3, min(bw, max(84.0, ar.width() - 6)), 19)
            p.fillRect(pill, QColor('#141724'))
            p.setPen(c)
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, alabel)

        if self._fade_drag is not None:
            fc = next((x for x in self.project.clips if x.id == self._fade_drag['clip_id']), None)
            if fc is not None:
                fr = self.rect_for(fc)
                tag = tr('Fade in: {f}f', f=self._fade_drag['frames']) if self._fade_drag['edge'] == 'in' else tr('Fade out: {f}f', f=self._fade_drag['frames'])
                pill = QRectF(fr.left() + 6, fr.top() + 3, min(140.0, max(78.0, p.fontMetrics().horizontalAdvance(tag) + 16)), 20)
                p.fillRect(pill, QColor('#121622')); p.setPen(QColor('#d9c8ff'))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
        if self._gain_drag is not None:
            gc = next((x for x in self.project.clips if x.id == self._gain_drag['clip_id']), None)
            if gc is not None:
                gr = self.rect_for(gc)
                gdb = self._gain_drag['gain_db']
                tag = f'{gdb:+.1f} dB' if gdb > 0 else f'{gdb:.1f} dB'
                pill = QRectF(gr.center().x() - 36, gr.top() + 3, 72, 20)
                p.fillRect(pill, QColor('#102426')); p.setPen(QColor('#67f5db'))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
        if self._env_drag is not None:
            ec = next((x for x in self.project.clips if x.id == self._env_drag['clip_id']), None)
            if ec is not None and 0 <= self._env_drag['index'] < len(self._env_drag['points']):
                er = self.rect_for(ec)
                s_cur, db_cur = self._env_drag['points'][self._env_drag['index']]
                pt_cur = self._env_kf_pos(ec, er, s_cur, db_cur)
                tag = f'{db_cur:+.1f} dB' if db_cur != 0 else '0.0 dB'
                pw = max(66.0, p.fontMetrics().horizontalAdvance(tag) + 14)
                px = max(er.left() + 2.0, min(er.right() - pw - 2.0, pt_cur.x() - pw * 0.5))
                py = max(er.top() + 2.0, pt_cur.y() - 24.0)
                pill = QRectF(px, py, pw, 19)
                p.save()
                p.setBrush(QColor('#0B2620'))
                p.setPen(QPen(QColor('#34D399'), 1.1))
                p.drawRoundedRect(pill, 4, 4)
                p.setPen(QColor('#A7F3D0'))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
                p.restore()
        if self._pro_edit_drag is not None:
            pc = next((x for x in self.project.clips if x.id == self._pro_edit_drag['clip_id']), None)
            if pc is not None:
                pr = self.rect_for(pc)
                tool = self._pro_edit_drag['tool']
                delta = self._pro_edit_drag['delta']
                if tool == 'rate_stretch':
                    new_d = max(2, int(pc.duration) + int(delta))
                    src_span = float(pc.timing.source_end - pc.timing.source_in)
                    if src_span <= 0:
                        src_span = float(pc.duration) * float(pc.speed)
                    spd = max(0.25, min(4.0, src_span / float(new_d)))
                    tag = f'⚡ {spd:.2f}× · {new_d}f'
                else:
                    tname = {'roll': tr('Roll'), 'slip': tr('Slip'), 'slide': tr('Slide')}.get(tool, '')
                    tag = f'{tname}: {delta:+d}f'
                pill = QRectF(pr.left() + 6, pr.top() + 3, max(92.0, p.fontMetrics().horizontalAdvance(tag) + 16), 22)
                p.fillRect(pill, QColor('#1c1433')); p.setPen(QPen(QColor('#a78bfa'), 1.2)); p.drawRect(pill)
                p.setPen(QColor('#f3ecff')); p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
        if self._trans_drag is not None:
            tr_obj = next((t for t in self.project.video_transitions if t.id == self._trans_drag['id']), None)
            if tr_obj is not None:
                tr_r = transition_rect(self, tr_obj)
                tag = tr('Transition: {f}f', f=int(self._trans_drag['dur']))
                pill = QRectF(tr_r.center().x() - 48, max(36.0, tr_r.top() - 24), 96, 20)
                p.fillRect(pill, QColor('#241545')); p.setPen(QPen(QColor('#c084fc'), 1.2)); p.drawRect(pill)
                p.setPen(QColor('#f5f3ff')); p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
        if self._kf_drag is not None:
            kc = next((x for x in self.project.clips if x.id == self._kf_drag['clip_id']), None)
            if kc is not None:
                kr = self.rect_for(kc)
                nf = int(self._kf_drag['new_frame'])
                kx = kr.left() + nf * self.scale
                tag = f'◆ f{nf}'
                pill = QRectF(max(kr.left(), kx - 26), max(36.0, kr.top() - 22), 52, 19)
                p.fillRect(pill, QColor('#102038')); p.setPen(QPen(QColor('#38BDF8'), 1.2)); p.drawRect(pill)
                p.setPen(QColor('#E0F2FE')); p.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)

        if self.tool_mode == 'razor' and self._razor_hover_frame is not None and self._razor_hover_rect is not None:
            rx = round(88 + self._razor_hover_frame * self.scale)
            rr = self._razor_hover_rect
            p.save()
            p.setPen(QPen(QColor('#FF5C8A'), 2))
            p.drawLine(int(rx), int(rr.top()) - 3, int(rx), int(rr.bottom()) + 3)
            p.setBrush(QColor('#FF5C8A'))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(rx - 3.5, rr.top() - 5.5, 7, 7))
            p.restore()

    def _paint_snap_guide(self, painter, frame, track_bottom, color):
        x = round(88 + frame * self.scale)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QPen(color, 2))
        painter.drawLine(x, 34, x, track_bottom)
        painter.restore()

    def _caption_rows(self):
        return max((c.layer for c in self.project.captions), default=-1) + 1

    def _overlay_row_map(self) -> dict[str, int]:
        return dict(self._upper_lane_layout()['overlay_lanes'])

    def _overlay_rows(self) -> int:
        if not self.project.overlays:
            return 0
        return max(self._overlay_row_map().values(), default=0) + 1

    def _floating_band_top(self, kind: str) -> int:
        # Kept for compatibility: floating subtitles/stickers now live in the unified upper lanes above V1.
        return self.upper_lane_y(0)

    def timeline_content_bottom(self) -> int:
        return self.tracks_bottom() + self._MIN_LOWER_BLANK

    def caption_rect(self, caption):
        lane = self._upper_lane_layout()['caption_lanes'].get(caption.id, max(0, int(caption.layer)))
        top = self.upper_lane_y(lane) + max(4, (self.track_stride - 10 - 26) // 2)
        return QRectF(88 + caption.start * self.scale, top, max(4.0, caption.duration * self.scale), 26.0)

    def overlay_rect(self, overlay):
        default_lane = max(0, int(overlay.z_order)) if overlay.z_order >= 0 else 0
        lane = self._upper_lane_layout()['overlay_lanes'].get(overlay.id, default_lane)
        top = self.upper_lane_y(lane) + max(4, (self.track_stride - 10 - 26) // 2)
        return QRectF(88 + overlay.start * self.scale, top, max(4.0, overlay.duration * self.scale), 26.0)

    def caption_edge_at(self, caption, pos):
        rect = self.caption_rect(caption)
        if not rect.contains(pos):
            return None
        left, right = abs(pos.x() - rect.left()), abs(pos.x() - rect.right())
        if min(left, right) > 6:
            return None
        return 'left' if left <= right else 'right'

    def overlay_edge_at(self, overlay, pos):
        rect = self.overlay_rect(overlay)
        if not rect.contains(pos):
            return None
        left, right = abs(pos.x() - rect.left()), abs(pos.x() - rect.right())
        if min(left, right) > 6:
            return None
        return 'left' if left <= right else 'right'

    def _snap_edges_for_floating(self, *, exclude_caption_id: str = '', exclude_overlay_id: str = '') -> list[int]:
        edges = [0, self.playhead]
        edges.extend(m.start_frame for m in self.project.timeline_markers)
        for clip in self.project.clips:
            edges.extend((clip.start, clip.end))
        for cap in self.project.captions:
            if cap.id != exclude_caption_id:
                edges.extend((cap.start, cap.end))
        for ov in self.project.overlays:
            if ov.id != exclude_overlay_id:
                edges.extend((ov.start, ov.end))
        return edges

    def paint_clip_feature_badges(self, painter, clip, rect):
        """Draw sleek studio clip badges (Compound, Beauty, Mask, Spatial Key, Effects, Interp)."""
        if rect.width() < 48:
            return
        badges = []
        source = next((m for m in self.project.media if m.id == clip.media_id), None)
        if source is not None and getattr(source, 'compound_id', ''):
            badges.append((f'⧉ {tr("Compound")}', '#4ee0c4', '#ccfff4'))
        if has_active_beauty(clip):
            badges.append((f'✨ {tr("Beauty")}', '#f48fc6', '#ffdcf0'))
        if has_active_mask(clip):
            badges.append((f'◐ {tr("Mask")}', '#7dd3fc', '#dcf4ff'))
        if has_active_spatial_key(clip):
            badges.append((f'⌖ {tr("Key")}', '#4ade80', '#d8ffe4'))
        fx_count = sum(1 for e in clip.effects if e.enabled)
        if fx_count > 0:
            fx_text = f'✦ {tr("Effects")}' if fx_count == 1 else f'✦ {tr("Effects")}×{fx_count}'
            badges.append((fx_text, '#b794ff', '#ece2ff'))
        if getattr(clip, 'frame_interpolation', 'none') != 'none':
            badges.append((f'⚡ {tr("Interp")}', '#5ce0ff', '#d6f8ff'))
        if not badges:
            return
        painter.save()
        painter.setClipRect(rect.adjusted(3, 2, -3, -2))
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        fm = painter.fontMetrics()
        bx = rect.left() + 6
        by = rect.bottom() - 16
        for text, border_hex, text_hex in badges:
            bw = fm.horizontalAdvance(text) + 10
            if bx + bw > rect.right() - 6:
                break
            pill = QRectF(bx, by, bw, 13.5)
            painter.setBrush(QColor(14, 14, 24, 212))
            painter.setPen(QPen(QColor(border_hex), 0.9))
            painter.drawRoundedRect(pill, 4, 4)
            painter.setPen(QColor(text_hex))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
            bx += bw + 4
        painter.restore()

    @staticmethod
    def _point(x, y):
        from PySide6.QtCore import QPointF
        return QPointF(x, y)

    def group_badge_width(self, painter, clip, rect):
        group = clip_group(self.project, clip.id)
        link = av_link(self.project, clip.id)
        if (group is None and link is None) or rect.width() < 42:
            return 0
        label = link_badge(self.project, clip) if link else tr('G{number}', number=self.project.clip_groups.index(group) + 1)
        return min(rect.width() - 8, painter.fontMetrics().horizontalAdvance(label) + 8)

    def paint_group_badge(self, painter, clip, rect):
        group = clip_group(self.project, clip.id)
        link = av_link(self.project, clip.id)
        if group is None and link is None:
            return
        painter.save()
        painter.setClipRect(rect.adjusted(1, 1, -1, -1))
        painter.setPen(QPen(QColor('#d1b4ff'), 2))
        painter.drawLine(rect.bottomLeft() + self._point(4, -3),
                         rect.bottomRight() + self._point(-4, -3))
        if rect.width() >= 42:
            label = link_badge(self.project, clip) if link else tr('G{number}', number=self.project.clip_groups.index(group) + 1)
            width = self.group_badge_width(painter, clip, rect)
            height = min(rect.height() - 8, painter.fontMetrics().height() + 2)
            badge = QRectF(rect.right() - width - 4, rect.top() + 3, width, height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor('#443657'))
            painter.drawRoundedRect(badge, 3, 3)
            painter.setPen(QColor('#eadcff'))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    def _fade_handle_at(self, clip, pos):
        if self.project.is_track_edit_locked(clip.track):
            return None
        r = self.rect_for(clip)
        if r.width() < 32 or not (r.top() - 2 <= pos.y() <= r.top() + 12):
            return None
        in_x = r.left() + min(r.width() * 0.45, clip.fade_in * self.scale)
        out_x = r.right() - min(r.width() * 0.45, clip.fade_out * self.scale)
        if abs(pos.x() - in_x) <= 7.0 and (clip.id == self.selection or clip.fade_in > 0):
            return 'in'
        if abs(pos.x() - out_x) <= 7.0 and (clip.id == self.selection or clip.fade_out > 0):
            return 'out'
        return None

    def _gain_line_y(self, clip, r: QRectF, *, override_db: float | None = None) -> float:
        db = float(clip.gain_db if override_db is None else override_db)
        frac = (max(-24.0, min(12.0, db)) + 24.0) / 36.0
        return r.bottom() - 6.0 - frac * max(6.0, r.height() - 16.0)

    def _gain_line_at(self, clip, pos) -> bool:
        if not self.project.is_audio_track(clip.track) or self.project.is_track_edit_locked(clip.track):
            return False
        r = self.rect_for(clip)
        if r.width() < 40 or r.height() < 30:
            return False
        if not (r.left() + 10.0 <= pos.x() <= r.right() - 10.0):
            return False
        return abs(pos.y() - self._gain_line_y(clip, r)) <= 4.5

    def _y_to_gain_db(self, r: QRectF, y: float) -> float:
        span = max(6.0, r.height() - 16.0)
        frac = max(0.0, min(1.0, (r.bottom() - 6.0 - y) / span))
        db = -24.0 + frac * 36.0
        if abs(db) <= 0.6:
            return 0.0
        return round(db, 1)

    def _clip_total_samples(self, clip) -> int:
        fps_e = max(1.0, float(self.project.fps))
        return max(4800, int(round((clip.duration / fps_e) * 48000.0)))

    def _env_kf_pos(self, clip, r: QRectF, sample: int, offset_db: float):
        fps_e = max(1.0, float(self.project.fps))
        kx = max(r.left() + 4.0, min(r.right() - 4.0, r.left() + (sample * fps_e / 48000.0) * self.scale))
        ky = self._gain_line_y(clip, r, override_db=float(clip.gain_db) + float(offset_db))
        return self._point(kx, ky)

    def _pos_to_env_sample_db(self, clip, r: QRectF, pos) -> tuple[int, float]:
        fps_e = max(1.0, float(self.project.fps))
        total_s = self._clip_total_samples(clip)
        local_f = max(0.0, min(float(clip.duration), (pos.x() - r.left()) / max(0.001, self.scale)))
        sample = max(0, min(total_s, int(round((local_f / fps_e) * 48000.0))))
        abs_db = self._y_to_gain_db(r, pos.y())
        offset_db = round(max(-24.0, min(12.0, abs_db - float(clip.gain_db))), 1)
        if abs(offset_db) <= 0.5:
            offset_db = 0.0
        return sample, offset_db

    def _env_point_at(self, clip, pos) -> int | None:
        if not self.project.is_audio_track(clip.track) or self.project.is_track_edit_locked(clip.track):
            return None
        akfs = sorted(getattr(clip, 'audio_gain_keyframes', ()), key=lambda item: item.sample)
        if not akfs:
            return None
        r = self.rect_for(clip)
        if r.width() < 36 or r.height() < 30:
            return None
        best_idx = None
        best_dist = 8.0
        for idx, k in enumerate(akfs):
            pt = self._env_kf_pos(clip, r, k.sample, k.offset_db)
            dist = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def _env_curve_at(self, clip, pos) -> bool:
        if not self.project.is_audio_track(clip.track) or self.project.is_track_edit_locked(clip.track):
            return False
        r = self.rect_for(clip)
        if r.width() < 36 or r.height() < 30:
            return False
        if not (r.left() + 4.0 <= pos.x() <= r.right() - 4.0):
            return False
        akfs = sorted(getattr(clip, 'audio_gain_keyframes', ()), key=lambda item: item.sample)
        if len(akfs) < 2:
            return abs(pos.y() - self._gain_line_y(clip, r)) <= 8.0
        pts = [self._env_kf_pos(clip, r, k.sample, k.offset_db) for k in akfs]
        if pos.x() <= pts[0].x():
            return abs(pos.y() - pts[0].y()) <= 8.0
        if pos.x() >= pts[-1].x():
            return abs(pos.y() - pts[-1].y()) <= 8.0
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if p0.x() <= pos.x() <= p1.x():
                t = (pos.x() - p0.x()) / max(1e-4, p1.x() - p0.x())
                ly = p0.y() + (p1.y() - p0.y()) * t
                return abs(pos.y() - ly) <= 8.0
        return False

    def _points_to_audio_keyframes(self, points: list[tuple[int, float]]) -> list:
        from .audio_gain import AudioGainKeyframe, MAX_AUDIO_GAIN_KEYFRAMES
        ordered = sorted(points, key=lambda item: int(item[0]))
        dedup: list[tuple[int, float]] = []
        for s, db in ordered:
            s_i = max(0, int(s))
            db_f = round(max(-24.0, min(12.0, float(db))), 1)
            if dedup and abs(dedup[-1][0] - s_i) < 120:
                dedup[-1] = (s_i, db_f)
            else:
                dedup.append((s_i, db_f))
        return [
            AudioGainKeyframe(sample=s, offset_db=db, interpolation='linear')
            for s, db in dedup[:MAX_AUDIO_GAIN_KEYFRAMES]
        ]

    def _insert_env_point_for_clip(self, clip, pos, *, start_drag: bool) -> bool:
        if not self.project.is_audio_track(clip.track) or self.project.is_track_edit_locked(clip.track):
            return False
        r = self.rect_for(clip)
        if r.width() < 36 or r.height() < 30:
            return False
        sample, offset_db = self._pos_to_env_sample_db(clip, r, pos)
        total_s = self._clip_total_samples(clip)
        existing = [(k.sample, float(k.offset_db)) for k in sorted(getattr(clip, 'audio_gain_keyframes', ()), key=lambda item: item.sample)]
        if len(existing) == 0:
            # Seed clean start/end anchors so inserting one point draws an immediate rubber-band curve
            pts = [(0, 0.0), (sample, offset_db), (total_s, 0.0)]
            pts.sort(key=lambda item: item[0])
        else:
            pts = list(existing)
            pts.append((sample, offset_db))
            pts.sort(key=lambda item: item[0])
        # Find inserted index
        ins_idx = min(range(len(pts)), key=lambda i: abs(pts[i][0] - sample))
        if start_drag:
            self._env_drag = {'clip_id': clip.id, 'index': ins_idx, 'points': pts}
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            self.update()
        else:
            self.audio_envelope_committed.emit(clip.id, self._points_to_audio_keyframes(pts))
        return True

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() != Qt.MouseButton.LeftButton: return
        self.cancel_gestures()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if pos.y() < 34:
            marker = marker_at(self, pos)
            if marker is not None:
                self.marker_selection = marker.id
                self.marker_selected.emit(marker.id)
                self.update()
                return
            if pos.x() >= 88:
                self.ruler_drag = True
                self._seek_at(pos.x(), ruler=True)
            return
        if self.tool_mode == 'razor' and pos.x() >= 88:
            raw_frame = max(0, round((pos.x() - 88) / self.scale))
            if self.snapping_enabled and abs((88 + self.playhead * self.scale) - pos.x()) <= 7:
                raw_frame = self.playhead
            for ec in reversed(getattr(self.project, 'effect_clips', ())):
                if self.effect_clip_rect(ec).contains(pos):
                    if ec.start < raw_frame < ec.end:
                        self.effect_razor_split_requested.emit(ec.id, raw_frame)
                    return
            for c in reversed(self.project.clips):
                if self.rect_for(c).contains(pos):
                    if c.start < raw_frame < c.end:
                        self.razor_split_requested.emit(c.id, raw_frame)
                    return
            return
        for ec in reversed(getattr(self.project, 'effect_clips', ())):
            if self.effect_clip_rect(ec).contains(pos):
                self.effect_clip_selection = ec.id
                self.effect_clip_selected.emit(ec.id)
                edge = self.effect_clip_edge_at(ec, pos)
                self._fx_drag = {
                    'id': ec.id, 'mode': edge or 'move',
                    'press_x': pos.x(), 'press_y': pos.y(),
                    'orig_start': ec.start, 'orig_duration': ec.duration, 'orig_track': ec.track,
                    'start': ec.start, 'duration': ec.duration, 'track': ec.track,
                    'delta': 0, 'snap_frame': None,
                }
                if edge:
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update()
                return
        for transition in reversed(self.project.video_transitions):
            tr_rect = transition_rect(self, transition)
            if tr_rect.contains(pos):
                self.transition_selection = transition.id
                self.transition_selected.emit(transition.id)
                edge = None
                if abs(pos.x() - tr_rect.left()) <= 7.0:
                    edge = 'left'
                elif abs(pos.x() - tr_rect.right()) <= 7.0:
                    edge = 'right'
                if edge is not None:
                    clips_by_id = {c.id: c for c in self.project.clips}
                    lc = clips_by_id.get(transition.left_clip_id)
                    rc = clips_by_id.get(transition.right_clip_id)
                    if lc is not None and rc is not None:
                        max_d = max(2, min(lc.duration, rc.duration))
                        self._trans_drag = {
                            'id': transition.id, 'edge': edge,
                            'press_x': pos.x(), 'orig_dur': int(transition.duration_frames),
                            'dur': int(transition.duration_frames), 'max_dur': max_d,
                        }
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update(); return
        self.transition_selection = ""
        for overlay in sorted(self.project.overlays, key=lambda o: (o.z_order, o.id), reverse=True):
            if self.overlay_rect(overlay).contains(pos):
                edge = self.overlay_edge_at(overlay, pos)
                ov_id, ov_start, ov_dur, ov_z = overlay.id, overlay.start, overlay.duration, overlay.z_order
                self.overlay_selection = ov_id
                self.overlay_selected.emit(ov_id)
                if any(o.id == ov_id for o in self.project.overlays):
                    self._overlay_drag = {
                        'id': ov_id, 'mode': edge or 'move',
                        'press_x': pos.x(), 'press_y': pos.y(),
                        'orig_start': ov_start, 'orig_duration': ov_dur, 'orig_z_order': ov_z,
                        'start': ov_start, 'duration': ov_dur, 'z_order': ov_z,
                        'snap_frame': None, 'dragged': False,
                    }
                    if edge:
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update(); return
        for caption in reversed(self.project.captions):
            if self.caption_rect(caption).contains(pos):
                edge = self.caption_edge_at(caption, pos)
                cap_id, cap_start, cap_dur, cap_layer = caption.id, caption.start, caption.duration, caption.layer
                self.caption_selection = cap_id
                self.caption_selected.emit(cap_id)
                if any(c.id == cap_id for c in self.project.captions):
                    self._caption_drag = {
                        'id': cap_id, 'mode': edge or 'move',
                        'press_x': pos.x(), 'press_y': pos.y(),
                        'orig_start': cap_start, 'orig_duration': cap_dur, 'orig_layer': cap_layer,
                        'start': cap_start, 'duration': cap_dur, 'layer': cap_layer,
                        'snap_frame': None, 'dragged': False, 'blocked': '',
                    }
                    if edge:
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update(); return
        for c in reversed(self.project.clips):
            if self.rect_for(c).contains(pos):
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self.selection_toggled.emit(c.id)
                    self.update()
                    return
                if locked_clips(self.project, reconcile_group_ids(self.project, (c.id,))) or (
                        c.id in self.selected_clip_ids and locked_clips(self.project, self.selected_clip_ids)):
                    if c.id not in self.selected_clip_ids:
                        self.selection = c.id
                        self.selected_clip_ids = (c.id,)
                        self.selected.emit(c.id)
                    self.setToolTip(tr(LOCK_REASON))
                    self.track_edit_blocked.emit()
                    self.update()
                    return
                if self.tool_mode in ('roll', 'slip', 'slide', 'rate_stretch'):
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self._pro_edit_drag = {
                        'tool': self.tool_mode, 'clip_id': c.id,
                        'press_x': pos.x(), 'delta': 0,
                        'orig_dur': int(c.duration),
                    }
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self.update()
                    return
                kf_hit = self._clip_keyframe_at(c, pos)
                if kf_hit is not None:
                    kf_kind, old_f = kf_hit
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self._kf_drag = {
                        'clip_id': c.id, 'kind': kf_kind,
                        'old_frame': int(old_f), 'new_frame': int(old_f),
                    }
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self.update()
                    return
                fade_edge = self._fade_handle_at(c, pos)
                if fade_edge is not None:
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self._fade_drag = {
                        'clip_id': c.id, 'edge': fade_edge,
                        'frames': c.fade_in if fade_edge == 'in' else c.fade_out,
                    }
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self.update()
                    return
                env_idx = self._env_point_at(c, pos)
                if env_idx is not None:
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    pts = [(k.sample, float(k.offset_db)) for k in sorted(getattr(c, 'audio_gain_keyframes', ()), key=lambda item: item.sample)]
                    self._env_drag = {'clip_id': c.id, 'index': env_idx, 'points': pts}
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                    self.update()
                    return
                if ((event.modifiers() & Qt.KeyboardModifier.AltModifier)
                        and self.project.is_audio_track(c.track)
                        and self._env_curve_at(c, pos)):
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    if self._insert_env_point_for_clip(c, pos, start_drag=True):
                        return
                if self._gain_line_at(c, pos):
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self._gain_drag = {'clip_id': c.id, 'gain_db': float(c.gain_db)}
                    self.setCursor(Qt.CursorShape.SizeVerCursor)
                    self.update()
                    return
                edge = self.trim_edge_at(c, pos)
                persistent_group = clip_group(self.project, c.id)
                pair = av_link(self.project, c.id)
                if edge and pair is not None and linked_pair(self.project, self.selected_clip_ids) != pair:
                    # Never collapse extras or silently turn a multi-pair edit
                    # into a trim of whichever member happened to be clicked.
                    self.setToolTip(tr(LINK_TRIM_HELP)); self.linked_trim_blocked.emit()
                    self.update(); return
                if edge and persistent_group is not None:
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self.setToolTip(tr(GROUP_TRIM_HELP))
                    self.grouped_trim_blocked.emit()
                    self.update()
                    return
                project, context, scale = self.project, self._edit_token(), self.scale
                try:
                    fingerprint = project_fingerprint(project)
                except (ValueError, TypeError):
                    return
                preserve_group = not edge and len(self.selected_clip_ids) > 1 and c.id in self.selected_clip_ids
                if not preserve_group:
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                activate_member = not preserve_group or linked_pair(self.project, self.selected_clip_ids)
                if activate_member:
                    # Changing the explicit A/V role cancels the previous
                    # gesture. Match the window's clicked-first pair ordering
                    # before capturing the generation; selection listeners
                    # below must still leave that generation unchanged.
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                generation, move_generation = self._trim_generation, self._move_generation
                if activate_member:
                    self.selected.emit(c.id)
                # Selection listeners can synchronously refresh or even replace
                # the project. Start only against the exact clicked context.
                try:
                    current_fingerprint = project_fingerprint(self.project)
                    if (self.project is not project
                            or c.id not in self.selected_clip_ids
                            or (not preserve_group and self.selection != c.id)
                            or self._edit_token() != context or self.scale != scale
                            or self._trim_generation != generation
                            or self._move_generation != move_generation
                            or current_fingerprint != fingerprint):
                        return
                    editor = context[0] if context[0] is not None else Editor(project)
                except (ValueError, TypeError):
                    return
                if locked_clips(self.project, self.selected_clip_ids):
                    self.setToolTip(tr(LOCK_REASON))
                    self.track_edit_blocked.emit()
                    self.update()
                    return
                if edge:
                    self.trim_drag = _TrimGesture(c.id, edge, pos.x(), scale, project,
                        editor, context, editor.revision, editor.session_id, fingerprint,
                        self.selection_context(), self.selected_clip_ids,
                        group_membership_token(project), generation, self.playhead)
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self._preview_trim(pos.x())
                    return
                ids = self.selected_clip_ids
                originals = tuple(copy.deepcopy(clip) for clip in project.clips if clip.id in ids)
                alt_dup = bool((event.modifiers() & Qt.KeyboardModifier.AltModifier) and len(ids) == 1)
                self.drag = _MoveGesture(ids, c.id, self.selection, pos.x(), pos.y(), scale,
                    project, editor, context, editor.revision, editor.session_id,
                    fingerprint, self.selection_context(), move_generation,
                    originals, self.playhead, membership=group_membership_token(project),
                    collapse_on_release=preserve_group and not any(clip_group(project, cid) or av_link(project, cid) for cid in ids),
                    target_track=c.track, duplicate_on_drop=alt_dup)
                if alt_dup:
                    self.setCursor(Qt.CursorShape.DragCopyCursor)
                self._preview_move(pos)
                self.update(); return
        if pos.x() >= 88:
            self.marquee_origin = pos
            self.marquee_rect = QRectF()
            self._seek_at(pos.x())

    def _seek_at(self, x, *, ruler=False):
        frame = max(0, min(self.project.duration_frames - 1, round((x - 88) / self.scale)))
        if ruler:
            # A press, sub-frame movement, and release can all land on the
            # same frame before its preview is ready. Dispatch it only once
            # within this gesture, not across separate clicks.
            if frame == self._ruler_seek_frame:
                return
            self._ruler_seek_frame = frame
        self.seeked.emit(frame)

    def wheelEvent(self, event):
        mods = event.modifiers()
        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            delta = event.angleDelta().y()
            if delta:
                px = float(event.position().x()) if hasattr(event, 'position') else float(event.pos().x())
                self.zoom_at_requested.emit(1 if delta > 0 else -1, px)
                event.accept()
                return
        super().wheelEvent(event)

    _ASSET_MIME_SPECS = (
        ('application/x-cutcat-transition', '#c084fc', 'Transition'),
        ('application/x-cutcat-effect-kind', '#b794ff', 'FX'),
        ('application/x-cutcat-livefx-kind', '#a78bfa', 'Live FX'),
        ('application/x-cutcat-ae-plugin', '#9b7dff', 'FX Plugin'),
        ('application/x-cutcat-sound-id', '#4fd2e8', 'Audio'),
        ('application/x-cutcat-sticker-id', '#f5a6d4', 'Sticker'),
        ('application/x-cutcat-title-preset', '#f6c86e', 'Title'),
        ('application/x-cutcat-caption-style', '#f6c86e', 'Subtitle'),
    )

    def _nearest_video_cut_seam(self, pos):
        """Find the nearest touching (left_clip, right_clip) video seam near ``pos``."""
        best = None
        best_dist = 1e9
        px, py = float(pos.x()), float(pos.y())
        by_track: dict[int, list] = {}
        for c in self.project.clips:
            if self.project.is_video_track(c.track):
                by_track.setdefault(c.track, []).append(c)
        for tid, clips in by_track.items():
            clips.sort(key=lambda c: c.start)
            for a, b in zip(clips, clips[1:]):
                if a.end != b.start:
                    continue
                ra = self.rect_for(a)
                seam_x = ra.right()
                seam_y = ra.center().y()
                dist = abs(px - seam_x) + abs(py - seam_y) * 1.5
                if dist < best_dist:
                    best_dist = dist
                    best = (a, b, ra)
        return best if best is not None and best_dist <= 220.0 else None

    def _set_media_drop_preview(self, preview):
        if self._media_drop_preview != preview:
            self._media_drop_preview = preview
            self.update()

    def _set_asset_drop_preview(self, preview):
        if self._asset_drop_preview != preview:
            self._asset_drop_preview = preview
            self.update()

    def media_drop_preview_rects(self):
        if self._media_drop_preview is None:
            return ()
        track = self._media_drop_preview[0]
        spans = self._media_drop_preview[1]
        kind = self._media_drop_preview[2] if len(self._media_drop_preview) >= 3 else 'video'
        vtop = self.video_tracks_top()
        utop = self.upper_tracks_top()
        tbot = self.tracks_bottom()
        if track is None:
            y = max(self._RULER_HEIGHT + 6, utop - 36) if kind == 'video' else (tbot + 8)
            h = 28
        else:
            y = vtop + self.project.track_row_index(track) * self.track_stride
            h = self.track_stride - 10
        return tuple(QRectF(88 + start * self.scale, y, max(2, duration * self.scale), h)
                     for start, duration in spans)

    def _media_drop_target(self, event):
        pos = event.position()
        vtop = self.video_tracks_top()
        if pos.x() < 88 or pos.y() < self._RULER_HEIGHT:
            return None
        ids = media_drag_ids(event.mimeData())
        if not ids:
            return None
        start = max(0, round((pos.x() - 88) / self.scale))
        tbot = self.tracks_bottom()
        if vtop <= pos.y() < tbot:
            track = self.project.track_at_row(int((pos.y() - vtop) / self.track_stride))
            return ids, track, start, False
        # Dropping anywhere in the open blank canvas above video tracks or below audio tracks auto-creates a track.
        return ids, None, start, True

    def _matched_asset_mime(self, mime):
        for fmt, color, tag in self._ASSET_MIME_SPECS:
            if mime.hasFormat(fmt):
                raw = bytes(mime.data(fmt)).decode('utf-8', errors='replace').strip()
                if raw:
                    return fmt, raw, color, tag
        return None

    def _asset_preview_for(self, fmt: str, color: str, tag: str, pos):
        if pos.x() < 88 or pos.y() < self._RULER_HEIGHT:
            return None
        start = max(0, round((pos.x() - 88) / self.scale))
        dur = max(12, int(round(float(self.project.fps) * 3.0)))
        utop = self.upper_tracks_top()
        v1_y = self.main_track_y()
        tbot = self.tracks_bottom()
        hover_upper_lane = self.upper_lane_at_y(pos.y()) if pos.y() < v1_y else 0
        upper_y = max(self._RULER_HEIGHT + 6, self.upper_lane_y(hover_upper_lane) + 6)
        if fmt == 'application/x-cutcat-transition':
            seam = self._nearest_video_cut_seam(pos)
            if seam is not None:
                a, _b, ra = seam
                pw = max(32.0, min(72.0, 12.0 * self.scale))
                rect = QRectF(ra.right() - pw * 0.5, ra.top() + 3, pw, ra.height() - 6)
                return rect, color, tr('+ Transition')
            rect = QRectF(88 + start * self.scale - 22, v1_y + 4, 44.0, self.track_stride - 12)
            return rect, color, tr('+ Transition')
        if fmt in ('application/x-cutcat-effect-kind', 'application/x-cutcat-ae-plugin'):
            y, h, lbl = upper_y, 32, tr('+ FX Track')
        elif fmt == 'application/x-cutcat-livefx-kind':
            y, h, lbl = v1_y + 4, self.track_stride - 12, tr('+ Live FX')
        elif fmt == 'application/x-cutcat-sound-id':
            if pos.y() >= tbot:
                y, h, lbl = tbot + 8, 28, tr('+ New Audio Track')
            else:
                a_row = self.project.track_row_index(self.project.audio_tracks[0]) if self.project.audio_tracks else 0
                y, h, lbl = self.video_tracks_top() + a_row * self.track_stride + 4, self.track_stride - 14, tr('+ Audio Track')
        elif fmt == 'application/x-cutcat-sticker-id':
            y, h, lbl = max(self._RULER_HEIGHT + 6, utop - 34) if pos.y() < utop else upper_y, 26, tr('+ Sticker')
        else:
            y, h, lbl = max(self._RULER_HEIGHT + 6, utop - 34) if pos.y() < utop else upper_y, 26, tr('+ Subtitle')
        rect = QRectF(88 + start * self.scale, y, max(44.0, dur * self.scale), h)
        return rect, color, lbl

    def dragEnterEvent(self, event):
        self._set_media_drop_preview(None)
        self._set_asset_drop_preview(None)
        mime = event.mimeData()
        if any(mime.hasFormat(fmt) for fmt in (MEDIA_MIME, MEDIA_BATCH_MIME)):
            # Keep tracking when entering over a ruler or a blocked frame;
            # dragMoveEvent will supply the actual allowed/forbidden feedback.
            if self.media_drop_plan is not None and media_drag_ids(mime):
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        if self._matched_asset_mime(mime) is not None and self.asset_drop_handler is not None:
            event.acceptProposedAction()
            return
        if (self.external_files_drop_handler is not None and mime.hasUrls()
                and any(u.isLocalFile() for u in mime.urls())):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        mime = event.mimeData()
        if any(mime.hasFormat(fmt) for fmt in (MEDIA_MIME, MEDIA_BATCH_MIME)):
            self._set_asset_drop_preview(None)
            target = self._media_drop_target(event)
            if target is None:
                self._set_media_drop_preview(None)
                event.ignore()
                return
            ids, track, start, force_new = target
            use_auto = (len(ids) == 1 or force_new) and self.media_auto_drop_plan is not None
            if use_auto:
                plan = self.media_auto_drop_plan(ids, track, start, force_new)
                if plan is not None:
                    resolved_track, kind, spans = plan
                    self._set_media_drop_preview((resolved_track, spans, kind))
                    event.acceptProposedAction()
                    return
                self._set_media_drop_preview(None)
                event.ignore()
                return
            spans = self.media_drop_plan(ids, track, start) if (track is not None and self.media_drop_plan) else ()
            if spans:
                self._set_media_drop_preview((track, spans))
                event.acceptProposedAction()
            else:
                self._set_media_drop_preview(None)
                event.ignore()
            return
        matched = self._matched_asset_mime(mime)
        if matched is not None and self.asset_drop_handler is not None:
            self._set_media_drop_preview(None)
            fmt, _raw, color, tag = matched
            preview = self._asset_preview_for(fmt, color, tag, event.position())
            if preview is not None:
                self._set_asset_drop_preview(preview)
                event.acceptProposedAction()
            else:
                self._set_asset_drop_preview(None)
                event.ignore()
            return
        if (self.external_files_drop_handler is not None and mime.hasUrls()
                and any(u.isLocalFile() for u in mime.urls())):
            self._set_media_drop_preview(None)
            pos = event.position()
            if pos.x() >= 88 and pos.y() >= self._RULER_HEIGHT:
                start = max(0, round((pos.x() - 88) / self.scale))
                rect = QRectF(88 + start * self.scale, self.main_track_y() + 4, max(84.0, 45 * self.scale), 34)
                self._set_asset_drop_preview((rect, '#7dd3fc', tr('+ Import & Place')))
                event.acceptProposedAction()
            else:
                self._set_asset_drop_preview(None)
                event.ignore()
            return
        self._set_media_drop_preview(None)
        self._set_asset_drop_preview(None)
        super().dragMoveEvent(event)

    def dragLeaveEvent(self, event):
        self._set_media_drop_preview(None)
        self._set_asset_drop_preview(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._set_media_drop_preview(None)
        self._set_asset_drop_preview(None)
        mime = event.mimeData()
        if any(mime.hasFormat(fmt) for fmt in (MEDIA_MIME, MEDIA_BATCH_MIME)):
            target = self._media_drop_target(event)
            if target is None:
                event.ignore()
                return
            ids, track, start, force_new = target
            use_auto = (len(ids) == 1 or force_new) and self.media_auto_drop_handler is not None
            if use_auto:
                if self.media_auto_drop_handler(ids, track, start, force_new):
                    event.acceptProposedAction()
                else:
                    event.ignore()
                return
            if track is not None and self.media_drop_handler is not None and self.media_drop_handler(ids, track, start):
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        matched = self._matched_asset_mime(mime)
        if matched is not None and self.asset_drop_handler is not None:
            pos = event.position()
            if pos.x() >= 88 and pos.y() >= 34:
                fmt, payload, _color, _tag = matched
                start = max(0, round((pos.x() - 88) / self.scale))
                if self.asset_drop_handler(fmt, payload, start, pos):
                    event.acceptProposedAction()
                    return
            event.ignore()
            return
        if (self.external_files_drop_handler is not None and mime.hasUrls()
                and any(u.isLocalFile() for u in mime.urls())):
            pos = event.position()
            if pos.x() >= 88 and pos.y() >= 34:
                paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
                start = max(0, round((pos.x() - 88) / self.scale))
                if paths and self.external_files_drop_handler(paths, start):
                    event.acceptProposedAction()
                    return
            event.ignore()
            return
        super().dropEvent(event)

    def contextMenuEvent(self, event):
        pos = event.position() if hasattr(event, 'position') else event.pos()
        clicked_id = ''
        for ec in reversed(getattr(self.project, 'effect_clips', ())):
            if self.effect_clip_rect(ec).contains(pos):
                self.effect_clip_selection = ec.id
                self.effect_clip_selected.emit(ec.id)
                self.update()
                self.context_menu_requested.emit(event.globalPos(), '')
                event.accept()
                return
        for c in reversed(self.project.clips):
            if self.rect_for(c).contains(pos):
                if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                    env_idx = self._env_point_at(c, pos)
                    if env_idx is not None:
                        pts = [(k.sample, float(k.offset_db)) for k in sorted(getattr(c, 'audio_gain_keyframes', ()), key=lambda item: item.sample)]
                        pts.pop(env_idx)
                        kfs = self._points_to_audio_keyframes(pts) if len(pts) >= 2 else []
                        self.audio_envelope_committed.emit(c.id, kfs)
                        event.accept()
                        return
                clicked_id = c.id
                if c.id not in self.selected_clip_ids:
                    self.selection = c.id
                    self.selected_clip_ids = (c.id,)
                    self.selected.emit(c.id)
                    self.update()
                break
        self.context_menu_requested.emit(event.globalPos(), clicked_id)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and marker_band_rect(self).contains(event.position()):
            marker = marker_at(self, event.position())
            if marker is not None:
                self.cancel_gestures()
                self.marker_selection = marker.id
                self.marker_edit_requested.emit(marker.id)
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton:
            for ec in reversed(getattr(self.project, 'effect_clips', ())):
                if self.effect_clip_rect(ec).contains(event.position()):
                    self.cancel_gestures()
                    self.effect_clip_selection = ec.id
                    self.adjustment_layer_edit_requested.emit(ec.id)
                    event.accept()
                    return
            media = {m.id: m for m in self.project.media}
            for c in reversed(self.project.clips):
                if self.rect_for(c).contains(event.position()):
                    if self._env_curve_at(c, event.position()):
                        self.cancel_gestures()
                        self.selection = c.id
                        self.selected_clip_ids = (c.id,)
                        self.selected.emit(c.id)
                        self._insert_env_point_for_clip(c, event.position(), start_drag=False)
                        event.accept()
                        return
                    src = media.get(c.media_id)
                    if src is not None and getattr(src, 'compound_id', ''):
                        self.cancel_gestures()
                        self.compound_open_requested.emit(c.id)
                        event.accept()
                        return
                    break
        super().mouseDoubleClickEvent(event)

    def _update_fx_drag(self, pos):
        fd = self._fx_drag
        if fd is None:
            return
        delta = round((pos.x() - fd['press_x']) / self.scale)
        snap_frame = None
        edges = [0, self.playhead]
        edges.extend(m.start_frame for m in self.project.timeline_markers)
        for clip in self.project.clips:
            edges.extend((clip.start, clip.end))
        for other in getattr(self.project, 'effect_clips', ()):
            if other.id != fd['id']:
                edges.extend((other.start, other.end))
        if fd['mode'] == 'move':
            raw_start = max(0, fd['orig_start'] + delta)
            dur = fd['orig_duration']
            if self.snapping_enabled and edges:
                cand_s = min(edges, key=lambda e: abs(e - raw_start))
                cand_e = min(edges, key=lambda e: abs(e - (raw_start + dur)))
                if abs(cand_s - raw_start) * self.scale <= 8:
                    raw_start, snap_frame = cand_s, cand_s
                elif abs(cand_e - (raw_start + dur)) * self.scale <= 8:
                    raw_start, snap_frame = max(0, cand_e - dur), cand_e
            max_row = min(MAX_FX_TRACKS - 1, max(0, self.upper_lane_count()))
            desired_track = max(0, min(max_row, self.upper_lane_at_y(pos.y())))
            end_f = raw_start + dur

            def _fx_lane_free(t_idx: int) -> bool:
                return not any(
                    other.id != fd['id'] and other.track == t_idx
                    and other.start < end_f and raw_start < other.end
                    for other in getattr(self.project, 'effect_clips', ())
                )

            new_track = desired_track
            if not _fx_lane_free(desired_track):
                search = list(range(desired_track + 1, MAX_FX_TRACKS)) + list(range(0, desired_track))
                free_t = next((t for t in search if _fx_lane_free(t)), None)
                if free_t is not None:
                    new_track = free_t
            fd['start'], fd['duration'], fd['track'], fd['delta'], fd['snap_frame'] = raw_start, dur, new_track, raw_start - fd['orig_start'], snap_frame
        elif fd['mode'] == 'left':
            raw_start = max(0, min(fd['orig_start'] + fd['orig_duration'] - 1, fd['orig_start'] + delta))
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_start))
                if abs(cand - raw_start) * self.scale <= 8 and 0 <= cand < fd['orig_start'] + fd['orig_duration']:
                    raw_start, snap_frame = cand, cand
            actual_delta = raw_start - fd['orig_start']
            fd['start'] = raw_start
            fd['duration'] = fd['orig_duration'] - actual_delta
            fd['delta'] = actual_delta
            fd['snap_frame'] = snap_frame
        else:  # right edge stretch/trim
            raw_end = max(fd['orig_start'] + 1, fd['orig_start'] + fd['orig_duration'] + delta)
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_end))
                if abs(cand - raw_end) * self.scale <= 8 and cand > fd['orig_start']:
                    raw_end, snap_frame = cand, cand
            actual_delta = raw_end - (fd['orig_start'] + fd['orig_duration'])
            fd['start'] = fd['orig_start']
            fd['duration'] = fd['orig_duration'] + actual_delta
            fd['delta'] = actual_delta
            fd['snap_frame'] = snap_frame
        self.update()

    def _update_caption_drag(self, pos):
        cd = self._caption_drag
        if cd is None:
            return
        dx = pos.x() - cd['press_x']
        dy = pos.y() - cd['press_y']
        if not cd['dragged'] and abs(dx) < 4 and (cd['mode'] != 'move' or abs(dy) < 10):
            return
        cd['dragged'] = True
        delta = round(dx / max(0.001, self.scale))
        snap_frame = None
        edges = self._snap_edges_for_floating(exclude_caption_id=cd['id']) if self.snapping_enabled else []
        others = [c for c in self.project.captions if c.id != cd['id']]
        if cd['mode'] == 'move':
            raw_start = max(0, min(MAX_CAPTION_FRAME - cd['orig_duration'], cd['orig_start'] + delta))
            dur = cd['orig_duration']
            if self.snapping_enabled and edges and abs(dx) >= 4:
                cand_s = min(edges, key=lambda e: abs(e - raw_start))
                cand_e = min(edges, key=lambda e: abs(e - (raw_start + dur)))
                if abs(cand_s - raw_start) * self.scale <= 8:
                    raw_start, snap_frame = max(0, min(MAX_CAPTION_FRAME - dur, cand_s)), cand_s
                elif abs(cand_e - (raw_start + dur)) * self.scale <= 8:
                    raw_start, snap_frame = max(0, min(MAX_CAPTION_FRAME - dur, cand_e - dur)), cand_e
            if abs(dx) < 4:
                raw_start = cd['orig_start']
            desired_layer = self.upper_lane_at_y(pos.y()) if abs(dy) >= 10 else cd['orig_layer']
            end_f = raw_start + dur

            def _layer_free(lyr: int) -> bool:
                return not any(o.layer == lyr and o.start < end_f and raw_start < o.end for o in others)

            if _layer_free(desired_layer):
                cd['layer'], cd['blocked'] = desired_layer, ''
            else:
                search = list(range(desired_layer + 1, 8)) + list(range(desired_layer - 1, -1, -1))
                free_lyr = next((lyr for lyr in search if _layer_free(lyr)), None)
                if free_lyr is not None:
                    cd['layer'], cd['blocked'] = free_lyr, ''
                else:
                    cd['layer'], cd['blocked'] = desired_layer, 'Captions on the subtitle track may not overlap'
            cd['start'], cd['duration'], cd['snap_frame'] = raw_start, dur, snap_frame
        elif cd['mode'] == 'left':
            orig_end = cd['orig_start'] + cd['orig_duration']
            left_limit = max((o.end for o in others if o.layer == cd['orig_layer'] and o.end <= cd['orig_start']), default=0)
            raw_start = max(left_limit, min(orig_end - 1, cd['orig_start'] + delta))
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_start))
                if abs(cand - raw_start) * self.scale <= 8 and left_limit <= cand < orig_end:
                    raw_start, snap_frame = cand, cand
            cd['start'] = raw_start
            cd['duration'] = orig_end - raw_start
            cd['layer'] = cd['orig_layer']
            cd['snap_frame'] = snap_frame
            cd['blocked'] = ''
        else:
            right_limit = min((o.start for o in others if o.layer == cd['orig_layer'] and o.start >= cd['orig_start'] + cd['orig_duration']),
                              default=MAX_CAPTION_FRAME)
            raw_end = max(cd['orig_start'] + 1, min(right_limit, cd['orig_start'] + cd['orig_duration'] + delta))
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_end))
                if abs(cand - raw_end) * self.scale <= 8 and cd['orig_start'] < cand <= right_limit:
                    raw_end, snap_frame = cand, cand
            cd['start'] = cd['orig_start']
            cd['duration'] = raw_end - cd['orig_start']
            cd['layer'] = cd['orig_layer']
            cd['snap_frame'] = snap_frame
            cd['blocked'] = ''
        self.update()

    def _update_overlay_drag(self, pos):
        od = self._overlay_drag
        if od is None:
            return
        dx = pos.x() - od['press_x']
        dy = pos.y() - od['press_y']
        if not od['dragged'] and abs(dx) < 4 and (od['mode'] != 'move' or abs(dy) < 10):
            return
        od['dragged'] = True
        delta = round(dx / max(0.001, self.scale))
        snap_frame = None
        edges = self._snap_edges_for_floating(exclude_overlay_id=od['id']) if self.snapping_enabled else []
        if od['mode'] == 'move':
            raw_start = max(0, od['orig_start'] + delta) if abs(dx) >= 4 else od['orig_start']
            dur = od['orig_duration']
            if self.snapping_enabled and edges and abs(dx) >= 4:
                cand_s = min(edges, key=lambda e: abs(e - raw_start))
                cand_e = min(edges, key=lambda e: abs(e - (raw_start + dur)))
                if abs(cand_s - raw_start) * self.scale <= 8:
                    raw_start, snap_frame = max(0, cand_s), cand_s
                elif abs(cand_e - (raw_start + dur)) * self.scale <= 8:
                    raw_start, snap_frame = max(0, cand_e - dur), cand_e
            new_z = self.upper_lane_at_y(pos.y()) if abs(dy) >= 10 else od['orig_z_order']
            od['start'], od['duration'], od['z_order'], od['snap_frame'] = raw_start, dur, new_z, snap_frame
        elif od['mode'] == 'left':
            orig_end = od['orig_start'] + od['orig_duration']
            raw_start = max(0, min(orig_end - 1, od['orig_start'] + delta))
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_start))
                if abs(cand - raw_start) * self.scale <= 8 and 0 <= cand < orig_end:
                    raw_start, snap_frame = cand, cand
            od['start'], od['duration'], od['snap_frame'] = raw_start, orig_end - raw_start, snap_frame
        else:
            raw_end = max(od['orig_start'] + 1, od['orig_start'] + od['orig_duration'] + delta)
            if self.snapping_enabled and edges:
                cand = min(edges, key=lambda e: abs(e - raw_end))
                if abs(cand - raw_end) * self.scale <= 8 and cand > od['orig_start']:
                    raw_end, snap_frame = cand, cand
            od['start'], od['duration'], od['snap_frame'] = od['orig_start'], raw_end - od['orig_start'], snap_frame
        self.update()

    def _clip_keyframe_at(self, clip, pos) -> tuple[str, int] | None:
        """Hit-test painted Motion / Live FX keyframe diamonds directly on a video clip."""
        if not self.project.is_video_track(clip.track):
            return None
        r = self.rect_for(clip)
        if r.width() < 18:
            return None
        px, py = float(pos.x()), float(pos.y())
        # Motion keyframes along r.bottom() - 7
        ky_m = r.bottom() - 7.0
        if abs(py - ky_m) <= 7.0:
            for k in getattr(clip, 'motion_keyframes', ()):
                kx = r.left() + k.frame * self.scale
                if abs(px - kx) <= 6.5:
                    return ('motion', int(k.frame))
        # Live FX keyframes along r.bottom() - 14
        ky_l = r.bottom() - 14.0
        stk = getattr(clip, 'live_fx_stack', None)
        if stk is not None and abs(py - ky_l) <= 7.0:
            for n in getattr(stk, 'nodes', ()):
                for kf in (n.keyframes or ()):
                    f = int(kf['frame'])
                    kx = r.left() + f * self.scale
                    if abs(px - kx) <= 6.5:
                        return (f'livefx:{n.id}', f)
        return None

    def mouseMoveEvent(self, event):
        if self._trans_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._trans_drag = None; self.unsetCursor(); self.update(); return
            dx = float(event.position().x() - self._trans_drag['press_x'])
            sign = 1.0 if self._trans_drag['edge'] == 'right' else -1.0
            delta = int(round((sign * dx * 2.0) / max(0.001, self.scale)))
            nd = max(2, min(int(self._trans_drag['max_dur']), int(self._trans_drag['orig_dur']) + delta))
            if nd != self._trans_drag['dur']:
                self._trans_drag['dur'] = nd
                self.update()
            return
        if self._kf_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._kf_drag = None; self.unsetCursor(); self.update(); return
            kc = next((x for x in self.project.clips if x.id == self._kf_drag['clip_id']), None)
            if kc is not None:
                kr = self.rect_for(kc)
                nf = max(0, min(max(0, int(kc.duration) - 1), int(round((event.position().x() - kr.left()) / max(0.001, self.scale)))))
                if nf != self._kf_drag['new_frame']:
                    self._kf_drag['new_frame'] = nf
                    self.update()
            return
        if self._fade_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._fade_drag = None; self.unsetCursor(); self.update(); return
            fc = next((x for x in self.project.clips if x.id == self._fade_drag['clip_id']), None)
            if fc is not None:
                fr = self.rect_for(fc)
                pos = event.position()
                if self._fade_drag['edge'] == 'in':
                    raw = round((pos.x() - fr.left()) / max(0.001, self.scale))
                    cap = max(0, fc.duration - fc.fade_out)
                else:
                    raw = round((fr.right() - pos.x()) / max(0.001, self.scale))
                    cap = max(0, fc.duration - fc.fade_in)
                self._fade_drag['frames'] = max(0, min(cap, raw))
                self.update()
            return
        if self._gain_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._gain_drag = None; self.unsetCursor(); self.update(); return
            gc = next((x for x in self.project.clips if x.id == self._gain_drag['clip_id']), None)
            if gc is not None:
                self._gain_drag['gain_db'] = self._y_to_gain_db(self.rect_for(gc), event.position().y())
                self.update()
            return
        if self._env_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._env_drag = None; self.unsetCursor(); self.update(); return
            ec = next((x for x in self.project.clips if x.id == self._env_drag['clip_id']), None)
            if ec is not None:
                pts = self._env_drag['points']
                idx = self._env_drag['index']
                if 0 <= idx < len(pts):
                    sample, offset_db = self._pos_to_env_sample_db(ec, self.rect_for(ec), event.position())
                    lo = (pts[idx - 1][0] + 240) if idx > 0 else 0
                    hi = (pts[idx + 1][0] - 240) if idx + 1 < len(pts) else self._clip_total_samples(ec)
                    sample = max(lo, min(max(lo, hi), sample))
                    pts[idx] = (sample, offset_db)
                    self.update()
            return
        if self._pro_edit_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._pro_edit_drag = None; self.unsetCursor(); self.update(); return
            delta = round((event.position().x() - self._pro_edit_drag['press_x']) / max(0.001, self.scale))
            if delta != self._pro_edit_drag['delta']:
                self._pro_edit_drag['delta'] = delta
                self.update()
            return
        if self._fx_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._fx_drag = None
                self.unsetCursor()
                self.update()
                return
            self._update_fx_drag(event.position())
            return
        if self._caption_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._caption_drag = None
                self.unsetCursor()
                self.update()
                return
            self._update_caption_drag(event.position())
            return
        if self._overlay_drag is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._overlay_drag = None
                self.unsetCursor()
                self.update()
                return
            self._update_overlay_drag(event.position())
            return
        if self.marquee_origin is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                p0, p1 = self.marquee_origin, event.position()
                rect = QRectF()
                if abs(p1.x() - p0.x()) >= 6 or abs(p1.y() - p0.y()) >= 6:
                    rect = QRectF(p0, p1).normalized()
                if self.marquee_rect != rect:
                    self.marquee_rect = rect
                    self.update()
            else:
                self.cancel_marquee()
            return
        if self.ruler_drag:
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._seek_at(event.position().x(), ruler=True)
            else:
                self.ruler_drag = False
            return
        if self.trim_drag is not None:
            if not event.buttons() & Qt.MouseButton.LeftButton:
                self.cancel_trim()
                return
            self._preview_trim(event.position().x())
            return
        if self.drag is not None:
            if not event.buttons() & Qt.MouseButton.LeftButton:
                self.cancel_move()
                return
            self._preview_move(event.position())
            return
        if self.tool_mode == 'razor':
            pos = event.position()
            hover_frame, hover_rect = None, None
            if pos.x() >= 88 and pos.y() >= 34:
                f = max(0, round((pos.x() - 88) / self.scale))
                if self.snapping_enabled and abs((88 + self.playhead * self.scale) - pos.x()) <= 7:
                    f = self.playhead
                for ec in reversed(getattr(self.project, 'effect_clips', ())):
                    er = self.effect_clip_rect(ec)
                    if er.contains(pos) and ec.start < f < ec.end:
                        hover_frame, hover_rect = f, er
                        break
                if hover_frame is None:
                    for clip in reversed(self.project.clips):
                        cr = self.rect_for(clip)
                        if cr.contains(pos) and clip.start < f < clip.end:
                            hover_frame, hover_rect = f, cr
                            break
            if (hover_frame, hover_rect) != (self._razor_hover_frame, self._razor_hover_rect):
                self._razor_hover_frame = hover_frame
                self._razor_hover_rect = hover_rect
                self.update()
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        if self.tool_mode in ('roll', 'slip', 'slide', 'rate_stretch'):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            return
        for ec in reversed(getattr(self.project, 'effect_clips', ())):
            if self.effect_clip_edge_at(ec, event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
        for overlay in sorted(self.project.overlays, key=lambda o: (o.z_order, o.id), reverse=True):
            if self.overlay_edge_at(overlay, event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
        for caption in reversed(self.project.captions):
            if self.caption_edge_at(caption, event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
        for clip in reversed(self.project.clips):
            if self._fade_handle_at(clip, event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
            if self._env_point_at(clip, event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                self.setToolTip(tr('Drag volume keyframe (time / dB) · Alt+Right-Click to delete'))
                return
            if self._gain_line_at(clip, event.position()):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                self.setToolTip(tr('Drag for clip gain · Alt+Click or Double-Click to add volume keyframe'))
                return
            if (not self.project.is_track_edit_locked(clip.track)
                    and clip_group(self.project, clip.id) is None
                    and not locked_clips(self.project, reconcile_group_ids(self.project, (clip.id,)))
                    and (av_link(self.project, clip.id) is None or
                         av_link(self.project, clip.id) == linked_pair(self.project, self.selected_clip_ids))
                    and self.trim_edge_at(clip, event.position()) is not None):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
        self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._trans_drag is not None:
            td = self._trans_drag
            self._trans_drag = None
            self.unsetCursor()
            self.update()
            if int(td['dur']) != int(td['orig_dur']):
                self.transition_duration_committed.emit(td['id'], int(td['dur']))
            return
        if self._kf_drag is not None:
            kd = self._kf_drag
            self._kf_drag = None
            self.unsetCursor()
            self.update()
            if int(kd['new_frame']) != int(kd['old_frame']):
                self.clip_keyframe_moved.emit(kd['clip_id'], kd['kind'], int(kd['old_frame']), int(kd['new_frame']))
            return
        if self._fade_drag is not None:
            fd = self._fade_drag
            self._fade_drag = None
            self.unsetCursor()
            self.update()
            self.fade_drag_committed.emit(fd['clip_id'], fd['edge'], int(fd['frames']))
            return
        if self._gain_drag is not None:
            gd = self._gain_drag
            self._gain_drag = None
            self.unsetCursor()
            self.update()
            self.gain_drag_committed.emit(gd['clip_id'], float(gd['gain_db']))
            return
        if self._env_drag is not None:
            ed = self._env_drag
            self._env_drag = None
            self.unsetCursor()
            self.update()
            self.audio_envelope_committed.emit(ed['clip_id'], self._points_to_audio_keyframes(ed['points']))
            return
        if self._pro_edit_drag is not None:
            pd = self._pro_edit_drag
            self._pro_edit_drag = None
            self.unsetCursor()
            self.update()
            delta = int(pd['delta'])
            if delta:
                if pd['tool'] == 'roll':
                    self.roll_tool_committed.emit(pd['clip_id'], delta)
                elif pd['tool'] == 'slip':
                    self.slip_tool_committed.emit(pd['clip_id'], delta)
                elif pd['tool'] == 'slide':
                    self.slide_tool_committed.emit(pd['clip_id'], delta)
                elif pd['tool'] == 'rate_stretch':
                    new_dur = max(2, int(pd.get('orig_dur', 2)) + delta)
                    self.rate_stretch_committed.emit(pd['clip_id'], new_dur)
            return
        if self._fx_drag is not None:
            self._update_fx_drag(event.position())
            fd = self._fx_drag
            self._fx_drag = None
            self.unsetCursor()
            self.update()
            if fd['mode'] == 'move':
                if fd['start'] != fd['orig_start'] or fd['track'] != fd['orig_track']:
                    self.effect_clip_moved.emit(fd['id'], fd['start'], fd['track'])
            elif fd['delta']:
                self.effect_clip_trimmed.emit(fd['id'], fd['mode'], fd['delta'])
            return
        if self._caption_drag is not None:
            self._update_caption_drag(event.position())
            cd = self._caption_drag
            self._caption_drag = None
            self.unsetCursor()
            self.update()
            if (cd.get('dragged') and not cd.get('blocked')
                    and (cd['start'], cd['duration'], cd['layer'])
                    != (cd['orig_start'], cd['orig_duration'], cd['orig_layer'])):
                self.caption_drag_committed.emit(cd['id'], int(cd['start']), int(cd['duration']), int(cd['layer']))
            return
        if self._overlay_drag is not None:
            self._update_overlay_drag(event.position())
            od = self._overlay_drag
            self._overlay_drag = None
            self.unsetCursor()
            self.update()
            if (od.get('dragged')
                    and (od['start'], od['duration'], od['z_order'])
                    != (od['orig_start'], od['orig_duration'], od['orig_z_order'])):
                self.overlay_drag_committed.emit(od['id'], int(od['start']), int(od['duration']), int(od['z_order']))
            return
        if self.marquee_origin is not None:
            rect = self.marquee_rect
            self.cancel_marquee()
            if not rect.isEmpty():
                hits = tuple(c.id for c in self.project.clips if self.rect_for(c).intersects(rect))
                if hits:
                    self.marquee_selected.emit(hits)
            return
        if self.ruler_drag:
            self.ruler_drag = False
            self._seek_at(event.position().x(), ruler=True)
            return
        if self.trim_drag is not None:
            self._preview_trim(event.position().x(), force=True)
            gesture = self.trim_drag
            if gesture is None:
                return
            self.cancel_trim()
            if gesture.delta and gesture.candidate is not None and not gesture.error:
                self.trimmed.emit(gesture.clip_id, gesture.edge, gesture.delta)
            return
        if self.drag is None: return
        self._preview_move(event.position())
        gesture = self.drag
        if gesture is None:
            return
        self.cancel_move()
        if not gesture.dragged:
            if gesture.collapse_on_release:
                self.selection = gesture.anchor_id
                self.selected_clip_ids = (gesture.anchor_id,)
                self.selected.emit(gesture.anchor_id)
            return
        if gesture.error or not gesture.candidates:
            return
        if gesture.duplicate_on_drop:
            candidate = gesture.candidates[0]
            self.clip_duplicated.emit(candidate.id, int(candidate.start), int(candidate.track), str(gesture.create_new_track or ''))
            return
        if gesture.create_new_track:
            candidate = gesture.candidates[0]
            self.moved_to_new_track.emit(candidate.id, candidate.start, gesture.create_new_track)
        elif self._magnetic_drag(gesture):
            if gesture.delta:
                self.magnetic_moved.emit(gesture.anchor_id, gesture.delta)
        elif len(gesture.clip_ids) > 1:
            if gesture.delta:
                self.group_moved.emit(gesture.clip_ids, gesture.delta)
        else:
            candidate = gesture.candidates[0]
            original = gesture.originals[0]
            if candidate.start != original.start or candidate.track != original.track:
                self.moved.emit(candidate.id, candidate.start, candidate.track)


class MainWindow(LinkedAVRollMixin, LinkedAVMixin, SourceAudioReattachMixin, SourceAudioSeparationMixin, ClipClipboardMixin, TimelineMarkersMixin, TrackEditLocksMixin, ClipGroupsMixin, MediaBinsMixin, VideoTransitionMixin, WhiteBalancePanelMixin, ColorReferenceMixin, GradeTransferPanelMixin, RecoveryMixin, SoundsPanelMixin, WorkspaceModeMixin, WorkspaceLayoutsMixin, ProjectManagerMixin, InputColorPanelMixin, LocalAIPanelMixin, QuickMovieMixin, MaskKeyPanelMixin, BeautyPanelMixin, EffectsPanelMixin, CaptionPanelMixin, QMainWindow):
    def __init__(self, *, workspace_settings=None, ui_language=None, shortcut_settings=None, shortcut_platform=None, sound_library_root=None, recovery_root=None, initial_project=None, protected_draft_projects=()):
        super().__init__()
        self.sound_library_root = Path(sound_library_root) if sound_library_root is not None else None
        self.init_workspace(workspace_settings)
        self.init_layout_modes()
        self.init_project_manager()
        saved_language = ui_language or self.workspace_settings.value('language', get_locale())
        try:
            set_locale(saved_language)
        except (ValueError, AttributeError):
            set_locale('zh-CN')
        self.setWindowTitle(tr('{brand} · independent desktop prototype', brand=display_name()))
        self.resize(1440, 960)
        self.setMinimumSize(1000, 700)
        self.setStyleSheet(STYLE)
        self._protected_draft_projects = frozenset(protected_draft_projects)
        self.editor = Editor(_default_project() if initial_project is None else initial_project)
        self.project_path = None
        self.selection = ''
        self.active_selection_type = 'clip'
        self.selection_generation = 0
        self._selection_editor_token = (id(self.editor), self.editor.session_id)
        self.dirty = False
        self.revision = 0
        self.preview_revision = -1
        self.preview_mode = "graded"
        self.loaded_preview_mode = None
        self.preview_paths = {}
        self.preview_request = 0
        self._preview_autoplay = None
        self._preview_autoplay_scheduled = None
        self._preview_tab_epoch = 0
        self.preview_pending = False
        self.init_reference_state()
        self.jobs = set()
        self.init_clip_clipboard()
        self.init_source_audio_separation()
        self.init_source_audio_reattach()
        self.init_linked_av()
        self.init_linked_roll()
        self._job_generation = 0
        self._progress_job = None
        self.preview_job = None
        self.export_job = None
        self.import_job = None
        self.asr_job = None
        self.tts_job = None
        self.audio_analysis_job = None
        self.audio_analysis_dialog = None
        self.mixer_dialog = None
        self.master_gain_dialog = None
        self.audio_gain_dialog = None
        self.ripple_delete_dialog = None
        self.gap_close_dialog = None
        self.timeline_markers_dialog = None
        self.source_viewer_dialog = None
        self.pending_speech = None
        self.cache = Path(tempfile.mkdtemp(prefix='lumen-preview-'))
        self._automatic_cache_identity = self.cache.lstat()
        self._workspace_previews = {}
        self.closing = False
        self._job_close_timer = QTimer(self)
        self._job_close_timer.setSingleShot(True)
        self._job_close_timer.timeout.connect(self.close)
        self.loading_controls = False
        self.scope_counter = 0
        self.setAcceptDrops(True)
        self._build_ui()
        self.update_checker = UpdateChecker(APP_VERSION, self)
        self.update_checker.available.connect(self._on_update_result)
        self.quick_monitor = QuickMonitor(self)
        from .ui_scope_feed import ScopeFeed
        self.scope_feed = ScopeFeed(self)
        self.video.frameChanged.connect(self.scope_feed.changed)
        self.scopes.shown.connect(self.scope_feed.shown)
        self.shortcuts = ShortcutController(self, shortcut_settings, shortcut_platform)
        self._build_menu()
        apply_ui_layout_tokens(self)
        self.finish_workspace_ui()
        saved_layout = str(self.workspace_settings.value('layout_mode', 'standard') or 'standard')
        if saved_layout in ('portrait', 'timeline_focus', 'color_studio'):
            self.apply_layout_mode(saved_layout, persist=False)
        self.refresh()
        try:
            restore_component_preferences(self)
        except (OSError, ValueError) as exc:
            self.ai_model_status.setText(tr("Local component preferences need attention: {error}", error=tr_error(exc)))
        self.init_recovery(recovery_root)
        locale_events.changed.connect(self._retranslate_core)
        if self.shortcuts.load_warning:
            self.statusBar().showMessage(self.shortcuts.load_warning, 12000)
        if not os.environ.get('PYTEST_CURRENT_TEST'):
            QTimer.singleShot(6000, self._check_updates_on_start)

    @property
    def project(self): return self.editor.project

    def _button(self, text, fn, primary=False):
        b = QPushButton(text); b.clicked.connect(fn)
        if primary: b.setObjectName('primary')
        return b

    def _icon_button(self, text, icon_name, fn, *, object_name='iconAction', pause_icon=None, width=34):
        b = IconButton(text, icon_name, pause_icon=pause_icon, width=width)
        b.setObjectName(object_name)
        b.clicked.connect(fn)
        return b

    def _check_updates_on_start(self):
        enabled = self.workspace_settings.value('updates/check_on_start', True)
        if str(enabled).lower() not in ('0', 'false', 'no', 'off'):
            self.update_checker.check()

    def check_for_updates(self, *, manual=True):
        self._manual_update_check = bool(manual)
        self.statusBar().showMessage(tr('Checking for updates…'), 5000)
        self.update_checker.check()

    def _on_update_result(self, release):
        if release is None:
            if getattr(self, '_manual_update_check', False):
                self.statusBar().showMessage(tr('You are using the latest CutCat release.'), 5000)
            return
        self._pending_update_release = release
        self.update_notice_button.setText(tr('Update available · {tag}', tag=release.tag))
        self.update_notice_button.setToolTip(release.name)
        self.update_notice_button.show()
        self.statusBar().showMessage(tr('A new CutCat release is available: {tag}', tag=release.tag), 8000)

    def open_update_page(self):
        release = getattr(self, '_pending_update_release', None)
        if release is None:
            return
        if getattr(release, 'download_url', ''):
            ans = QMessageBox.question(
                self,
                tr('Update available · {tag}', tag=release.tag),
                tr('Download the verified Windows release archive directly into Downloads/CutCatUpdates, or open the GitHub release page?'),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self.download_pending_update_ui(release)
                return
            if ans == QMessageBox.StandardButton.Cancel:
                return
        if release.url:
            QDesktopServices.openUrl(QUrl(release.url))

    def download_pending_update_ui(self, release=None):
        rel = release or getattr(self, '_pending_update_release', None)
        dl_url = str(getattr(rel, 'download_url', '') or '')
        if not dl_url:
            if rel is not None and rel.url:
                QDesktopServices.openUrl(QUrl(rel.url))
            return
        from .windows_desktop_installer import download_verified_release_update
        dest = Path.home() / 'Downloads' / 'CutCatUpdates'
        self.statusBar().showMessage(tr('Downloading verified CutCat update {tag}…', tag=rel.tag), 8000)
        try:
            res = download_verified_release_update(dl_url, dest)
            self.statusBar().showMessage(
                tr('Verified update saved to {path} (SHA-256: {sha}…).', path=res['path'], sha=res['sha256'][:16]),
                10000,
            )
        except Exception as exc:
            QMessageBox.warning(self, tr('Check for updates…'), str(exc))

    def install_desktop_integration_ui(self):
        from .windows_desktop_installer import install_desktop_integration
        if sys.platform != 'win32':
            QMessageBox.information(self, tr('Desktop Integration'), tr('Windows desktop shortcuts & .lumen association are available on Windows builds.'))
            return
        try:
            receipt = install_desktop_integration(sys.executable)
            self.statusBar().showMessage(
                tr('Desktop shortcuts & .lumen file association registered (no admin needed).'),
                8000,
            )
            QMessageBox.information(
                self,
                tr('Desktop Integration'),
                tr(
                    'Registered .lumen file association: {assoc}\nStart Menu: {sm}\nDesktop: {dk}',
                    assoc=tr('Yes') if receipt.association_registered else tr('No'),
                    sm=receipt.start_menu_shortcut or '—',
                    dk=receipt.desktop_shortcut or '—',
                ),
            )
        except Exception as exc:
            QMessageBox.warning(self, tr('Desktop Integration'), str(exc))

    def _build_ui(self):
        self.audio = QAudioOutput(self); self.audio.setVolume(.8)
        self.video = VideoViewer(); self.video.setMinimumSize(280, 64)
        from .ui_canvas_items import CanvasItemsController
        self.canvas_items = CanvasItemsController(self)
        self.video.set_canvas_items_controller(self.canvas_items)
        self.replace_preview_player()
        root = QWidget(); self.setCentralWidget(root); outer = QVBoxLayout(root); outer.setContentsMargins(6, 3, 6, 3); outer.setSpacing(2)
        # Unified top chrome bar: merge brand logo + QMenuBar + studio controls on one aligned centerline.
        self.top_bar_left = QWidget(); self.top_bar_left.setObjectName('topBarLeft')
        left_head = QHBoxLayout(self.top_bar_left); left_head.setContentsMargins(6, 0, 6, 0); left_head.setSpacing(5)
        self.brand_logo = _make_brand_logo()
        self.brand_label = _make_brand_label()
        left_head.addWidget(self.brand_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        left_head.addWidget(self.brand_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.menuBar().setCornerWidget(self.top_bar_left, Qt.Corner.TopLeftCorner)

        # Studio 2.2 sleek uncluttered top bar: unified Project+Layout pill | Simple/Pro | Home | AI Cut | Export
        self.top_bar_right = QWidget(); self.top_bar_right.setObjectName('topBarRight')
        head = QHBoxLayout(self.top_bar_right); head.setContentsMargins(4, 0, 6, 0); head.setSpacing(6)

        self.project_spec_pill = QFrame(self.top_bar_right)
        self.project_spec_pill.setObjectName('projectSpecPill')
        pill_l = QHBoxLayout(self.project_spec_pill)
        pill_l.setContentsMargins(4, 2, 3, 2)
        pill_l.setSpacing(4)
        self.canvas_preset_choice = QComboBox()
        self.canvas_preset_choice.setObjectName('canvasPreset')
        self.canvas_preset_choice.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.canvas_preset_choice.setProperty('fixedHeaderCombo', True)
        self.canvas_preset_choice.setProperty('compactTopBar', True)
        self.canvas_preset_choice.setAccessibleName(tr('Canvas aspect ratio'))
        self.canvas_preset_choice.setToolTip(tr('Switch project canvas aspect ratio and resolution (Undo supported).'))
        for label, dims in (
            ('16:9 · 720p', '1280x720'),
            ('16:9 · 1080p', '1920x1080'),
            ('16:9 · 2K', '2560x1440'),
            ('16:9 · 4K', '3840x2160'),
            ('9:16 · 1080p', '1080x1920'),
            ('9:16 · 4K', '2160x3840'),
            ('1:1 · 1080', '1080x1080'),
            ('4:3 · 1080p', '1440x1080'),
            ('3:4 · 1080p', '1080x1440'),
            ('21:9 · 1080p', '2520x1080'),
            ('2.39:1 · 1080p', '2580x1080'),
        ):
            self.canvas_preset_choice.addItem(label, dims)
        self.canvas_preset_choice.addItem(tr('Custom ratio / FPS…'), '__custom__')
        self.canvas_preset_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.canvas_preset_choice.setFixedWidth(108)
        self.canvas_preset_choice.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self.canvas_preset_choice.currentIndexChanged.connect(self._apply_canvas_preset)
        pill_l.addWidget(self.canvas_preset_choice, 0, Qt.AlignmentFlag.AlignVCenter)

        pill_div = QFrame(self.project_spec_pill)
        pill_div.setFixedSize(1, 14)
        pill_div.setStyleSheet('background: #282E40; border: 0;')
        pill_l.addWidget(pill_div, 0, Qt.AlignmentFlag.AlignVCenter)

        pill_l.addWidget(self.build_layout_switch(), 0, Qt.AlignmentFlag.AlignVCenter)
        self.layout_mode_choice.setFixedWidth(108)
        head.addWidget(self.project_spec_pill, 0, Qt.AlignmentFlag.AlignVCenter)

        head.addWidget(self.build_workspace_switch(), 0, Qt.AlignmentFlag.AlignVCenter)
        self.home_project_button = self.build_home_project_button()
        head.addWidget(self.home_project_button, 0, Qt.AlignmentFlag.AlignVCenter)

        # Keep language_choice live (accessible in View & Settings menu and programmatically) without crowding header
        lang_widget = self.build_language_switch()
        lang_widget.setParent(self.top_bar_right)
        lang_widget.setFixedWidth(96)
        lang_widget.hide()

        self.format_label = QLabel(''); self.format_label.setProperty('secondaryText', True)
        self.format_label.setObjectName('formatBadge')
        self.format_label.setWordWrap(False)
        self.format_label.setParent(self.top_bar_right)
        self.format_label.hide()

        # AI Engine & One-Click Movie controls are created here and mounted cleanly inside the Left AI Hub
        self.movie_engine_choice = self._new_movie_engine_choice()
        self.movie_engine_choice.setObjectName('movieEngine')
        self.movie_engine_choice.setProperty('compactMediaControl', True)
        self.movie_engine_choice.setMinimumWidth(0)
        self.movie_engine_choice.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.movie_engine_choice.setIconSize(QSize(12, 12))
        for idx in range(self.movie_engine_choice.count()):
            self.movie_engine_choice.setItemIcon(idx, _ui_icon('icon-tab-ai.svg'))
        self.quick_movie_button = self._button(tr(ONE_CLICK), self.make_one_click_movie)
        self.quick_movie_button.setObjectName('quickMovie')
        self.quick_movie_button.setMinimumWidth(0)
        self.quick_movie_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.quick_movie_button.setToolTip(tr('Use selected videos (or all imported videos) to build an editable movie draft; AI models decide optimal duration automatically.'))

        self.sentence_movie_button = self._button(tr(ONE_SENTENCE), self.open_sentence_movie)
        self.sentence_movie_button.setObjectName('sentenceMovie')
        self.sentence_movie_button.setProperty('compactTopBar', True)
        self.sentence_movie_button.hide()
        self.mascot_toggle_button = self._button('AI 助手' if str(get_locale() or '').lower().startswith('zh') else tr('AI Assistant'), self._toggle_mascot_workspace_panel)
        self.mascot_toggle_button.setObjectName('soundCatChip')
        self.mascot_toggle_button.setProperty('compactTopBar', True)
        self.mascot_toggle_button.setCheckable(True)
        self.mascot_toggle_button.setChecked(True)
        self.mascot_toggle_button.setToolTip(tr('Show or collapse the top-right AI 3D Assistant Workspace panel'))
        head.addWidget(self.mascot_toggle_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.export_button = self._button(tr('Export film'), self.export_dialog, True)
        self.export_button.setProperty('compactTopBar', True)
        self.export_button.setIcon(_ui_icon('icon-export.svg'))
        self.export_button.setIconSize(QSize(13, 13))
        head.addWidget(self.export_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.menuBar().setCornerWidget(self.top_bar_right, Qt.Corner.TopRightCorner)
        outer.addWidget(self.build_workspace_notice())
        self.vertical_split = QSplitter(Qt.Orientation.Vertical)
        self.vertical_split.setChildrenCollapsible(False)
        self.main_split = QSplitter(Qt.Orientation.Horizontal)
        self.main_split.setChildrenCollapsible(False)
        bin_card = QFrame(); bin_card.setObjectName('panelCard'); self.bin_card = bin_card
        bin_card_layout = QHBoxLayout(bin_card); bin_card_layout.setContentsMargins(0, 0, 0, 0); bin_card_layout.setSpacing(0)
        # Studio 2.1 Left 48px Vertical Asset Library Icon Rail — strictly decoupled from Right Property Inspector
        self.studio_icon_rail = QFrame(); self.studio_icon_rail.setObjectName('studioIconRail')
        self.studio_icon_rail.setFixedWidth(48)
        rail_layout = QVBoxLayout(self.studio_icon_rail); rail_layout.setContentsMargins(0, 6, 0, 6); rail_layout.setSpacing(2)
        self.studio_rail_buttons: dict[str, QtWidgets.QToolButton] = {}
        self._studio_rail_specs = (
            ('media', 'Media', 'icon-folder.svg'),
            ('sounds', 'SFX', 'icon-tab-sound.svg'),
            ('captions', 'Captions', 'icon-tab-caption.svg'),
            ('stickers', 'Stickers', 'icon-tab-sticker.svg'),
            ('effects', 'Effects', 'icon-tab-effects.svg'),
            ('ai', 'AI', 'icon-tab-ai.svg'),
        )
        for key, label_key, icon_name in self._studio_rail_specs:
            rbtn = QtWidgets.QToolButton(self.studio_icon_rail)
            rbtn.setObjectName('studioRailBtn')
            rbtn.setProperty('compactTopBar', True)
            rbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            rbtn.setIcon(_ui_icon(icon_name))
            rbtn.setIconSize(QSize(16, 16))
            rbtn.setText(str(tr(label_key)))
            rbtn.setToolTip(str(tr(label_key)))
            rbtn.setCheckable(True)
            rbtn.setChecked(key == 'media')
            rbtn.setFixedSize(48, 44)
            rbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            rbtn.clicked.connect(lambda _=False, k=key: self.open_asset_panel(k))
            self.studio_rail_buttons[key] = rbtn
            rail_layout.addWidget(rbtn)
        rail_layout.addStretch(1)
        locale_events.changed.connect(self._retranslate_studio_rail)
        bin_card_layout.addWidget(self.studio_icon_rail)
        self.left_asset_stack = QtWidgets.QStackedWidget(bin_card)
        self.left_asset_stack.setObjectName('leftAssetStack')
        self.left_asset_stack.setMinimumWidth(142)
        bin_panel = QWidget(); bin_layout = QVBoxLayout(bin_panel); bin_layout.setContentsMargins(7, 6, 7, 6); bin_layout.setSpacing(5)
        media_top = QHBoxLayout(); media_top.setSpacing(4); media_top.setContentsMargins(2, 0, 2, 2)
        media_heading = QLabel(tr('MEDIA')); media_heading.setProperty('sectionHeading', True); media_top.addWidget(media_heading)
        media_top.addStretch()
        import_btn = self._icon_button(tr('+ Import video /\naudio'), 'icon-plus.svg', self.import_dialog, object_name='mediaImportButton', width=30)
        media_top.addWidget(import_btn)
        self._media_header_bar = media_top
        bin_layout.addLayout(media_top)
        self.build_media_bins(bin_layout)
        footer_row = QHBoxLayout(); footer_row.setSpacing(4); footer_row.setContentsMargins(0, 2, 0, 0)
        self.track_choice = QComboBox(); footer_row.addWidget(self.track_choice, 1)
        self.refresh_track_choice()
        self.add_media_button = self._icon_button(tr('Add to\nselected track'), 'icon-add-track.svg', self.add_selected_media, width=28)
        footer_row.addWidget(self.add_media_button)
        self.source_viewer_button = self._icon_button(tr('Open source\nviewer…'), 'icon-monitor.svg', self.open_source_viewer, width=28)
        self.source_viewer_button.setAccessibleName(tr('Open source viewer…'))
        footer_row.addWidget(self.source_viewer_button)
        self.track_choice.currentIndexChanged.connect(lambda *_: self.refresh_track_lock_controls())
        relink_btn = self._icon_button(tr('Relink missing\nmedia…'), 'icon-relink.svg', self.relink_dialog, width=28)
        footer_row.addWidget(relink_btn)
        self.bin_proxy_button = self._icon_button(tr('Proxy media manager…'), 'icon-tab-clip.svg',
                                                  lambda: open_proxy_media(self), width=28)
        footer_row.addWidget(self.bin_proxy_button)
        self.import_apple_log_button = self._icon_button(tr('Apple Log 1'), 'icon-tab-color.svg', self.import_apple_log_dialog, width=28)
        self.import_apple_log_button.setToolTip(tr(
            '{name} \u2014 {warning}', name=tr('Apple Log 1'),
            warning=tr('Explicit assignment, not camera detection. Tested synthetic inputs only; no Apple Log 2 or manufacturer LUT matching claim.')))
        footer_row.addWidget(self.import_apple_log_button)
        # Tuck track target, relink, proxy, Apple Log & hints cleanly inside the collapsible Folders & Organize drawer
        drawer_target = self.media_organize_drawer.body_layout if hasattr(self, 'media_organize_drawer') else bin_layout
        drawer_target.addLayout(footer_row)
        self.apple_log_import_badge = QLabel(tr('BT.2020 · experimental'))
        self.apple_log_import_badge.setObjectName('appleLogBadge')
        self.apple_log_import_badge.setWordWrap(True)
        self.apple_log_import_badge.setToolTip(tr('Explicit assignment, not camera detection. Tested synthetic inputs only; no Apple Log 2 or manufacturer LUT matching claim.'))
        drawer_target.addWidget(self.apple_log_import_badge)
        media_help = QLabel(tr('Double-click to preview · Drag to timeline.\nDrop local files to import.'))
        media_help.setStyleSheet('color: #6B7187; font-size: 8pt; padding: 0 2px;')
        media_help.setWordWrap(True)
        drawer_target.addWidget(media_help)
        self.media_scroll = QScrollArea(); self.media_scroll.setWidgetResizable(True)
        self.media_scroll.setMinimumWidth(142)
        for control in bin_panel.findChildren(QtWidgets.QComboBox):
            control.setProperty('compactMediaControl', True)
        for control in bin_panel.findChildren(QtWidgets.QPushButton):
            if isinstance(control, IconButton):
                continue
            control.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            if not control.toolTip():
                control.setToolTip(getattr(control, '_translation_bindings', {}).get('setText', control.text()))
        self.media_scroll.setWidget(bin_panel)
        self.left_asset_stack.addWidget(self.media_scroll)
        bin_card_layout.addWidget(self.left_asset_stack, 1)
        self.main_split.addWidget(bin_card)
        viewer = QFrame(); viewer.setObjectName('panelCard'); self.viewer_card = viewer; view_layout = QVBoxLayout(viewer); view_layout.setContentsMargins(4, 2, 4, 2)
        # Keep real controls/font metrics intact and use compact gaps so the
        # video canvas and scopes both stay fully visible at 1000 x 700.
        view_layout.setSpacing(2)
        # Propagate the graph/header floor through the splitter. Otherwise a
        # resized splitter can clip children below the viewer's size hint.
        view_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        # Studio 2.2 Pure Cinema Monitor: Dual Source/Program splitter (Source hidden by default) + edge-to-edge scrub bar
        from .ui_dual_monitors import DockedSourceMonitor
        from .audio_scrub import PlayheadAudioScrubber
        self.audio_scrubber = PlayheadAudioScrubber(self)
        self.monitor_split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.monitor_split.setObjectName('dualMonitorSplit')
        self.docked_source_monitor = DockedSourceMonitor(self)
        self.docked_source_monitor.hide()
        self.monitor_split.addWidget(self.docked_source_monitor)
        self.monitor_split.addWidget(self.video)
        self.monitor_split.setStretchFactor(0, 1)
        self.monitor_split.setStretchFactor(1, 1)
        view_layout.addWidget(self.monitor_split, 5)
        self.scrub = QSlider(Qt.Orientation.Horizontal); self.scrub.valueChanged.connect(self.seek_frame)
        view_layout.addWidget(self.scrub)

        self.position_label = QLabel('00:00.000 · f0'); self.position_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.position_label.setObjectName('positionReadout')
        transport_panel = QWidget()
        transport_row = QHBoxLayout(transport_panel); transport_row.setSpacing(3); transport_row.setContentsMargins(2, 0, 0, 0)
        transport_row.addWidget(self.position_label)
        self.range_preview_button = self._icon_button(tr('Preview around playhead'), 'icon-range.svg', self.open_range_preview, width=26)
        self.range_preview_button.setToolTip(tr('Rendered range · Rec.709 SDR · 48 kHz stereo mix'))
        transport_row.addWidget(self.range_preview_button)
        self.preview_mode_choice = QComboBox()
        # Keep the shared formatter from allocating zero layout width here.
        self.preview_mode_choice.setProperty('fixedHeaderCombo', True)
        self.preview_mode_choice.setProperty('compactMediaControl', True)
        self.preview_mode_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preview_mode_choice.setMinimumContentsLength(4)
        self.preview_mode_choice.setFixedWidth(96)
        self.preview_mode_choice.addItems([tr('After'), tr('Before')])
        self.preview_mode_choice.setToolTip(tr('Viewer comparison only: Before bypasses quality restoration, every clip grade and LUT in a render snapshot. Input normalization, stabilization, effects and overlays stay active. Export always uses the stored project settings.'))
        self.preview_mode_choice.currentIndexChanged.connect(self.change_preview_mode)
        transport_row.addWidget(self.preview_mode_choice)
        playback_panel = QWidget()
        playback = QHBoxLayout(playback_panel); playback.setSpacing(3); playback.setContentsMargins(0, 0, 0, 0)
        prev_frame_button = self._icon_button(tr('−1 frame'), 'icon-prev-frame.svg', lambda: self.seek_frame(self.timeline.playhead - 1), width=26)
        next_frame_button = self._icon_button(tr('+1 frame'), 'icon-next-frame.svg', lambda: self.seek_frame(self.timeline.playhead + 1), width=26)
        prev_frame_button.setIconSize(QSize(14, 14)); next_frame_button.setIconSize(QSize(14, 14))
        self.play_button = self._icon_button(tr('Play'), 'icon-play.svg', self.toggle_play, object_name='playButton', pause_icon='icon-pause.svg', width=32)
        self.play_button.setToolTip(tr('Play') + ' / ' + tr('Pause'))
        playback.addWidget(prev_frame_button)
        playback.addWidget(self.play_button)
        playback.addWidget(next_frame_button)
        self.preview_button = self._icon_button(tr('Build and play'), 'icon-render-play.svg', self.build_and_play_preview, width=26)
        self.preview_button.setIconSize(QSize(14, 14))
        self.preview_button.setToolTip(tr('Render the full timeline preview, then play from the current playhead.'))
        playback.addWidget(self.preview_button)
        self.final_frame_preview_button = self._icon_button(tr('Final still…'), 'icon-still.svg', self.open_final_frame_preview, width=26)
        self.final_frame_preview_button.setIconSize(QSize(14, 14))
        self.final_frame_preview_button.setToolTip(tr('Final composite still · Rec.709 SDR · No audio'))
        playback.addWidget(self.final_frame_preview_button)
        self.canvas_gizmo_button = self._icon_button(tr('On-canvas transform box'), 'icon-transform.svg', self.toggle_canvas_gizmo, width=26)
        self.canvas_gizmo_button.setObjectName('canvasGizmoToggle')
        self.canvas_gizmo_button.setCheckable(True)
        self.canvas_gizmo_button.setChecked(False)
        self.canvas_gizmo_button.setToolTip(tr('On-canvas transform box: drag to move, corner-scale, or rotate the selected clip. Double-click to reset; hold Alt to bypass snapping.'))
        extras_panel = QWidget()
        monitor_extras = QHBoxLayout(extras_panel); monitor_extras.setSpacing(3); monitor_extras.setContentsMargins(0, 0, 0, 0)
        monitor_extras.addWidget(self.canvas_gizmo_button)
        self.scopes_toggle_button = self._icon_button(tr('Toggle video scopes (Parade / Vectorscope / Waveform)'), 'icon-tab-color.svg', self._toggle_scopes_panel, width=26)
        self.scopes_toggle_button.setObjectName('scopesToggle')
        self.scopes_toggle_button.setCheckable(True)
        self.scopes_toggle_button.setChecked(False)
        self.scopes_toggle_button.setToolTip(tr('Toggle video scopes (Parade / Vectorscope / Waveform)'))
        self.scopes_toggle_button.hide()
        monitor_extras.addWidget(self.scopes_toggle_button)
        self.live_quality_button = self._icon_button(tr('Live preview quality, decoder & DirectML mask size'), 'icon-monitor.svg', lambda: None, width=26)
        self.live_quality_button.setObjectName('liveQualityButton')
        self.live_quality_button.setToolTip(tr('Live preview quality, decoder & DirectML mask size'))
        monitor_extras.addWidget(self.live_quality_button)
        self.proxy_mode_pill = QPushButton(tr('Proxy'))
        self.proxy_mode_pill.setObjectName('soundCatChip')
        self.proxy_mode_pill.setCheckable(True)
        _proxy_on = str(self.workspace_settings.value('proxy/enabled', True)).lower() not in ('false', '0', 'off')
        self.proxy_mode_pill.setChecked(_proxy_on)
        self.proxy_mode_pill.setText(tr('Proxy') if _proxy_on else tr('Original'))
        # Respect the style's minimum height when these tools wrap to their
        # own row. A shorter fixed height can clip the bottom of the pill.
        self.proxy_mode_pill.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                           QtWidgets.QSizePolicy.Policy.Fixed)
        self.proxy_mode_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.proxy_mode_pill.setToolTip(tr('Toggle Proxy vs Original preview playback (final export always uses original high-res media).'))
        self.proxy_mode_pill.clicked.connect(self._toggle_proxy_preview_mode)
        monitor_extras.addWidget(self.proxy_mode_pill)
        zoom_panel = QWidget()
        zoom_row = QHBoxLayout(zoom_panel); zoom_row.setSpacing(2); zoom_row.setContentsMargins(0, 0, 0, 0)
        self.monitor_zoom_out_btn = self._icon_button(tr('Zoom out monitor'), 'icon-zoom-out.svg', lambda: self.video.step_view_zoom(-1), width=26)
        self.monitor_zoom_out_btn.setObjectName('monitorZoomOut')
        self.monitor_zoom_out_btn.setToolTip(tr('Zoom out preview monitor (mouse wheel also zooms)'))
        self.monitor_zoom_out_btn.hide()
        self.monitor_zoom_choice = QComboBox()
        self.monitor_zoom_choice.setObjectName('monitorZoomChoice')
        self.monitor_zoom_choice.setProperty('fixedHeaderCombo', True)
        self.monitor_zoom_choice.setProperty('compactMediaControl', True)
        self.monitor_zoom_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.monitor_zoom_choice.setMinimumContentsLength(4)
        self.monitor_zoom_choice.setFixedWidth(74)
        self.monitor_zoom_choice.setAccessibleName(tr('Preview zoom'))
        self.monitor_zoom_choice.setToolTip(tr('Zoom preview monitor to inspect color grading, beauty skin details, stickers, and subtitles.'))
        for zlabel, zval in (
            (tr('Fit'), 'fit'),
            ('50%', 0.5),
            ('75%', 0.75),
            ('100%', 1.0),
            ('150%', 1.5),
            ('200%', 2.0),
            ('300%', 3.0),
            ('400%', 4.0),
            ('600%', 6.0),
            (tr('1:1 px'), '1:1'),
        ):
            self.monitor_zoom_choice.addItem(zlabel, zval)
        self.monitor_zoom_choice.currentIndexChanged.connect(self._on_monitor_zoom_choice)
        self.monitor_zoom_in_btn = self._icon_button(tr('Zoom in monitor'), 'icon-zoom-in.svg', lambda: self.video.step_view_zoom(1), width=26)
        self.monitor_zoom_in_btn.setObjectName('monitorZoomIn')
        self.monitor_zoom_in_btn.setToolTip(tr('Zoom in preview monitor (drag to pan when zoomed)'))
        self.monitor_zoom_in_btn.hide()
        self.video.zoomChanged.connect(self._sync_monitor_zoom_choice)
        zoom_row.addWidget(self.monitor_zoom_out_btn)
        zoom_row.addWidget(self.monitor_zoom_choice)
        zoom_row.addWidget(self.monitor_zoom_in_btn)
        self.monitor_res_choice = QComboBox()
        self.monitor_res_choice.setObjectName('monitorResChoice')
        self.monitor_res_choice.setProperty('fixedHeaderCombo', True)
        self.monitor_res_choice.setProperty('compactMediaControl', True)
        self.monitor_res_choice.setFixedWidth(108)
        self.monitor_res_choice.setAccessibleName(tr('Preview resolution'))
        self.monitor_res_choice.setToolTip(tr('Switch live preview decode resolution (1/1 Full · 1/2 HD · 1/4 Fast). Final export always renders at full resolution.'))
        for rlbl, rval in ((tr('1/1 Full'), 1.0), (tr('1/2 HD'), 0.5), (tr('1/4 Fast'), 0.25)):
            self.monitor_res_choice.addItem(rlbl, rval)
        self.monitor_res_choice.setCurrentIndex(1)
        self.monitor_res_choice.currentIndexChanged.connect(self._on_monitor_res_choice)
        zoom_row.addWidget(self.monitor_res_choice)
        self.monitor_proxy_button = self._button(tr('Proxy'), self._toggle_monitor_proxy_mode)
        self.monitor_proxy_button.setObjectName('soundCatChip')
        self.monitor_proxy_button.setCheckable(True)
        self.monitor_proxy_button.setChecked(
            str(self.workspace_settings.value('proxy/enabled', True)).lower() not in ('false', '0', 'off')
        )
        self.monitor_proxy_button.setToolTip(tr('Toggle Proxy vs Original preview playback (exports always use originals)'))
        zoom_row.addWidget(self.monitor_proxy_button)
        self.monitor_gpu_button = self._button(tr('GPU'), self._toggle_monitor_gpu_surface)
        self.monitor_gpu_button.setObjectName('soundCatChip')
        self.monitor_gpu_button.setCheckable(True)
        _desktop_gl_default = (
            sys.platform == 'win32'
            and QApplication.instance() is not None
            and QApplication.platformName().lower() not in ('offscreen', 'minimal')
        )
        self.monitor_gpu_button.setChecked(_desktop_gl_default)
        self.monitor_gpu_button.setToolTip(tr('Toggle zero-copy OpenGL 3.3 GPU monitor surface presentation'))
        if _desktop_gl_default:
            self.video.enable_gpu_surface(True)
        zoom_row.addWidget(self.monitor_gpu_button)
        ref_panel = self.build_reference_controls()
        self.monitor_controls_bar = ResponsiveMonitorBar(
            transport_panel, playback_panel, extras_panel, zoom_panel, ref_panel)
        view_layout.addWidget(self.monitor_controls_bar)
        # Keep preview_label live for programmatic/tooltip/status inspection without cluttering cinema canvas
        self.preview_label = PreviewStatusLabel(tr('Import and add a clip to begin.')); self.preview_label.setProperty('secondaryText', True); self.preview_label.hide(); view_layout.addWidget(self.preview_label)
        self.scopes = Scopes(); self.scopes.setObjectName('scopesCard'); self.scopes.hide(); view_layout.addWidget(self.scopes, 4)
        self.main_split.addWidget(viewer)
        class _StudioInspectorTabs(QTabWidget):
            """Pure Right Property Inspector host; routes legacy Left Library panel calls cleanly."""

            def __init__(self, owner):
                super().__init__()
                self._owner = owner

            def setCurrentWidget(self, widget):
                if widget is not None and self._owner._is_left_asset_panel(widget):
                    self._owner.open_asset_panel(widget)
                    return
                super().setCurrentWidget(widget)

        self.side_tabs = _StudioInspectorTabs(self)
        self.side_tabs.setObjectName('sideTabs')
        self.side_tabs.setMinimumWidth(320)
        self.side_tabs.setIconSize(QSize(13, 13))
        self.side_tabs.tabBar().setExpanding(False)
        self.side_tabs.setUsesScrollButtons(True)
        if sys.platform == 'darwin':
            # Cocoa measures these styled tabs at 9pt but elides using the
            # wider system font. Keep the five short translated titles legible.
            self.side_tabs.tabBar().setStyleSheet('QTabBar::tab { min-width: 4.2em; }')
            self.side_tabs.setElideMode(Qt.TextElideMode.ElideNone)
        # Studio 2.2 Right Dock: 5 Flat Direct Top-Level Property Tabs (Picture | Color | Beauty | Audio | Mask)
        self.inspector = self._build_inspector()
        self.audio_panel = self._build_audio_panel()
        self.beauty_panel = self.build_beauty_panel()
        self.side_tabs.addTab(self.inspector, tr('Picture'))
        self.side_tabs.addTab(self.color_panel, tr('Grade'))
        self.side_tabs.addTab(self.beauty_panel, tr('Beauty'))
        self.side_tabs.addTab(self.audio_panel, tr('Audio'))
        self.side_tabs.addTab(self.mask_panel, tr('Mask'))
        # Wire _InspectorTabProxy after all 5 tabs are mounted
        self.inspector_tabs.bind_side_tabs(self.side_tabs, (self.inspector, self.color_panel, self.mask_panel))
        self.side_tabs.setCurrentWidget(self.color_panel)
        # Left Dock: ALL creation / asset library hubs (Media / Sounds / Captions / Stickers / Effects / AI)
        self.sounds_panel = self.build_sounds_panel()
        self.captions_panel = self.build_caption_panel()
        self.build_effects_panels()
        self.ai_panel = self.build_ai_panel()
        if hasattr(self, '_ai_quick_movie_row'):
            self._ai_quick_movie_row.addWidget(self.movie_engine_choice, 1)
            self._ai_quick_movie_row.addWidget(self.quick_movie_button, 1)
        self._left_asset_panels: dict[str, QWidget] = {
            'media': self.media_scroll,
            'sounds': self.sounds_panel,
            'captions': self.captions_panel,
            'stickers': self.stickers_panel,
            'effects': self.clip_effects_panel,
            'ai': self.ai_panel,
        }
        for _k in ('sounds', 'captions', 'stickers', 'effects', 'ai'):
            self.left_asset_stack.addWidget(self._left_asset_panels[_k])
        self.left_asset_stack.setCurrentWidget(self.media_scroll)
        saved_engine = load_movie_engine(self._ai_config_path)
        eng_idx = self.movie_engine_choice.findData(saved_engine)
        if eng_idx >= 0:
            self.movie_engine_choice.setCurrentIndex(eng_idx)
        self._vision_epoch = 0

        def invalidate_vision(*_):
            self._vision_epoch += 1

        self.bin.itemSelectionChanged.connect(invalidate_vision)
        self.movie_engine_choice.currentIndexChanged.connect(invalidate_vision)
        self.movie_engine_choice.currentIndexChanged.connect(self._refresh_agent_and_mcp_status)
        self.movie_engine_choice.currentIndexChanged.connect(
            lambda *_: save_movie_engine(str(self.movie_engine_choice.currentData() or 'quick'), self._ai_config_path)
        )
        self.left_asset_stack.currentChanged.connect(lambda _: self.sound_audition.stop())
        self.side_tabs.currentChanged.connect(lambda _: self.sound_audition.stop())
        self.side_tabs.currentChanged.connect(self._on_beauty_tab_visibility_changed)
        self.video.frameChanged.connect(lambda _img: self.refresh_beauty_face_overlay() if self._is_beauty_tab_active() else None)
        from .mascot.panel import MascotWorkspacePanel
        self.right_dock_host = QWidget()
        self.right_dock_host.setObjectName('rightDockHost')
        right_dock_layout = QVBoxLayout(self.right_dock_host)
        right_dock_layout.setContentsMargins(0, 0, 0, 0)
        right_dock_layout.setSpacing(6)
        self.mascot_panel = MascotWorkspacePanel(self, parent=self.right_dock_host)
        self.mascot_panel.pause_requested.connect(self.cancel_progress_job)
        right_dock_layout.addWidget(self.mascot_panel, 0)
        right_dock_layout.addWidget(self.side_tabs, 1)
        self.main_split.addWidget(self.right_dock_host)
        self.main_split.setSizes([350, 710, 380]); self.vertical_split.addWidget(self.main_split)
        timeline_panel = QFrame(); timeline_panel.setObjectName('timelineBar'); self.timeline_card = timeline_panel; timeline_layout = QVBoxLayout(timeline_panel); timeline_layout.setContentsMargins(6, 4, 6, 4); timeline_layout.setSpacing(3)
        timeline_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
        timeline_head = QHBoxLayout(); timeline_head.setSpacing(5)
        timeline_head.addWidget(self._icon_button(tr('Undo'), 'icon-undo.svg', self.undo, width=26))
        timeline_head.addWidget(self._icon_button(tr('Redo'), 'icon-redo.svg', self.redo, width=26))
        self.select_tool_button = self._button('V', lambda: self.set_timeline_tool_mode('select'))
        self.select_tool_button.setObjectName('timelineChip')
        self.select_tool_button.setCheckable(True)
        self.select_tool_button.setChecked(True)
        self.select_tool_button.setToolTip(tr('Select tool (V): click, drag, or marquee-select clips'))
        self.razor_tool_button = self._button('C', lambda: self.set_timeline_tool_mode('razor'))
        self.razor_tool_button.setObjectName('timelineChip')
        self.razor_tool_button.setCheckable(True)
        self.razor_tool_button.setToolTip(tr('Razor tool (C): click directly on any clip to slice at the cursor'))
        self.ripple_trim_button = self._button(tr('Ripple'), self.toggle_ripple_trim_mode)
        self.ripple_trim_button.setObjectName('timelineChip')
        self.ripple_trim_button.setCheckable(True)
        self.ripple_trim_button.setToolTip(tr('Ripple edge trim mode (R): trimming a clip edge automatically shifts later clips on the track'))
        timeline_head.addWidget(self.select_tool_button)
        timeline_head.addWidget(self.razor_tool_button)
        timeline_head.addWidget(self.ripple_trim_button)
        self.split_clip_button = self._icon_button(tr('Split at playhead'), 'icon-split.svg', self.split_selected, width=26)
        self.delete_clips_button = self._icon_button(tr('Delete selected clips'), 'icon-delete.svg', self.delete_selected, width=26)
        timeline_head.addWidget(self.split_clip_button)
        timeline_head.addWidget(self.delete_clips_button)
        self.snapping_button = self._icon_button(tr('Snapping'), 'icon-snap.svg', self.toggle_snapping, width=26)
        self.snapping_button.setCheckable(True)
        self.snapping_button.setChecked(True)
        self.snapping_button.setToolTip(tr('Snapping on'))
        timeline_head.addWidget(self.snapping_button)
        self.magnetic_button = self._button(tr('Magnetic'), self._toggle_magnetic_button)
        self.magnetic_button.setObjectName('timelineChip')
        self.magnetic_button.setCheckable(True)
        self.magnetic_button.setChecked(False)
        self.magnetic_button.setToolTip(tr('Magnetic main track V1: drag V1 clips to close gaps and move attached layers together'))
        timeline_head.addWidget(self.magnetic_button)
        self.add_video_track_button = self._button('+V', self.add_video_track_ui)
        self.add_video_track_button.setObjectName('timelineChip')
        self.add_video_track_button.setToolTip(tr('Add video track'))
        self.add_audio_track_button = self._button('+A', self.add_audio_track_ui)
        self.add_audio_track_button.setObjectName('timelineChip')
        self.add_audio_track_button.setToolTip(tr('Add audio track'))
        self.add_fx_track_button = self._button('+FX', self.add_fx_track_ui)
        self.add_fx_track_button.setObjectName('timelineChip')
        self.add_fx_track_button.setToolTip(tr('Add dedicated FX adjustment track above video tracks'))
        self.add_adj_layer_button = self._button(tr('+ Adj'), self.add_adjustment_layer_ui)
        self.add_adj_layer_button.setObjectName('timelineChip')
        self.add_adj_layer_button.setToolTip(tr('Add cross-track Color & 3D LUT Adjustment Layer at playhead (double-click to edit grade)'))
        self.voiceover_button = self._button(tr('🎙 Mic'), self.open_voiceover_ui)
        self.voiceover_button.setObjectName('timelineChip')
        self.voiceover_button.setToolTip(tr('Record microphone voiceover directly onto an audio track at the playhead'))
        self.group_clips_button = self._button(tr('Group'), self.toggle_group_selected_clips)
        self.group_clips_button.setObjectName('timelineChip')
        self.group_clips_button.setToolTip(tr('Group or ungroup selected timeline clips (Ctrl+G)'))
        self.compound_clip_button = self._button(tr('Compound'), self.toggle_compound_selected_clips)
        self.compound_clip_button.setObjectName('timelineChip')
        self.compound_clip_button.setToolTip(tr('Create a nested Compound Clip from selected clips, or decompose a selected Compound Clip'))
        self.timecode_label = QLabel('00:00:00:00 / 00:00:00:00')
        self.timecode_label.setObjectName('timecodeReadout')
        self.palette_button = self._button(tr('Commands'), self.open_command_palette)
        self.palette_button.setObjectName('timelineChip')
        self.palette_button.setToolTip(tr('Command Palette'))
        self.keyframe_dock_button = self._button(tr('◆ Keyframes'), self._toggle_keyframe_dock)
        self.keyframe_dock_button.setObjectName('timelineChip')
        self.keyframe_dock_button.setCheckable(True)
        self.keyframe_dock_button.setToolTip(tr('Show or hide the unified Keyframe & Bezier Curve Editor dock'))
        self.roll_tool_button = self._button('N', lambda: self.set_timeline_tool_mode('roll'))
        self.roll_tool_button.setObjectName('timelineChip')
        self.roll_tool_button.setCheckable(True)
        self.roll_tool_button.setToolTip(tr('Roll edit tool (N): drag a clip to roll its outgoing cut against the touching right clip'))
        self.slip_tool_button = self._button('Y', lambda: self.set_timeline_tool_mode('slip'))
        self.slip_tool_button.setObjectName('timelineChip')
        self.slip_tool_button.setCheckable(True)
        self.slip_tool_button.setToolTip(tr('Slip edit tool (Y): drag horizontally to shift source content while keeping timeline position fixed'))
        self.slide_tool_button = self._button('U', lambda: self.set_timeline_tool_mode('slide'))
        self.slide_tool_button.setObjectName('timelineChip')
        self.slide_tool_button.setCheckable(True)
        self.slide_tool_button.setToolTip(tr('Slide edit tool (U): drag a clip between touching neighbors while adjusting their cut points'))
        self.rate_stretch_tool_button = self._button('X', lambda: self.set_timeline_tool_mode('rate_stretch'))
        self.rate_stretch_tool_button.setObjectName('timelineChip')
        self.rate_stretch_tool_button.setCheckable(True)
        self.rate_stretch_tool_button.setToolTip(tr('Rate Stretch tool (X): drag a clip horizontally to change playback speed and duration together'))
        self.audio_scrub_button = self._button(tr('Scrub'), self.toggle_audio_scrub)
        self.audio_scrub_button.setObjectName('timelineChip')
        self.audio_scrub_button.setCheckable(True)
        self.audio_scrub_button.setToolTip(tr('Toggle live audio scrubbing when dragging the timeline playhead ruler'))
        self.dual_monitor_button = self._button(tr('Dual'), self.toggle_dual_monitors)
        self.dual_monitor_button.setObjectName('timelineChip')
        self.dual_monitor_button.setCheckable(True)
        self.dual_monitor_button.setToolTip(tr('Toggle side-by-side Source and Program Monitors for 3-point editing (F9 Insert / F10 Overwrite)'))
        from .ui_timeline_tools import TimelineTools
        self.timeline_tools = TimelineTools((
            self.add_video_track_button, self.add_audio_track_button, self.add_fx_track_button,
            self.add_adj_layer_button, self.voiceover_button, self.group_clips_button,
            self.compound_clip_button, self.palette_button, self.keyframe_dock_button,
            self.roll_tool_button, self.slip_tool_button, self.slide_tool_button, self.rate_stretch_tool_button,
            self.audio_scrub_button, self.dual_monitor_button,
        ))
        timeline_head.addWidget(self.timeline_tools)
        timeline_head.addWidget(self.timecode_label)
        timeline_head.addStretch()
        self.track_height_button = self._button('↕', self.cycle_timeline_track_height)
        self.track_height_button.setObjectName('timelineChip')
        self.track_height_button.setToolTip(tr('Cycle timeline track height (Compact / Normal / Tall)'))
        timeline_head.addWidget(self.track_height_button)
        timeline_head.addWidget(_make_icon_label('icon-zoom-out.svg', tooltip=tr('Zoom')))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(_TIMELINE_MIN_ZOOM_STEP, 20)
        self.zoom_slider.setValue(4)
        self.zoom_slider.setMinimumWidth(96)
        self.zoom_slider.setMaximumWidth(140)
        self.zoom_slider.valueChanged.connect(self.zoom_timeline)
        timeline_head.addWidget(self.zoom_slider)
        timeline_head.addWidget(_make_icon_label('icon-zoom-in.svg', tooltip=tr('Zoom')))
        timeline_layout.addLayout(timeline_head)
        from .ui_keyframe_dock import UnifiedKeyframeDock
        self.keyframe_dock = UnifiedKeyframeDock(self, timeline_panel)
        self.keyframe_dock.hide()
        timeline_layout.addWidget(self.keyframe_dock)
        self.timeline = Timeline(); self.timeline.sticker_names = {self.sticker_choice.itemData(i): self.sticker_choice.itemText(i) for i in range(self.sticker_choice.count())}; self.timeline.overlay_selected.connect(self.select_overlay); self.timeline.caption_selected.connect(self.select_caption); self.timeline.selected.connect(self.select_clip); self.timeline.seeked.connect(self.seek_frame); self.timeline.moved.connect(self.move_clip); self.timeline.moved_to_new_track.connect(self.move_clip_to_new_track_ui); self.timeline.caption_drag_committed.connect(self.on_timeline_caption_drag); self.timeline.overlay_drag_committed.connect(self.on_timeline_overlay_drag)
        self.build_video_transition_controls(timeline_head)
        self.timeline.transition_selected.connect(self.select_video_transition)
        self.timeline.edit_context = lambda: (self.editor, self.revision)
        self.timeline.magnetic_moved.connect(lambda cid, delta: self.edit(lambda: self.editor.magnetic_move(cid,delta)))
        self.timeline.selection_context = lambda: (self.selection, self.active_selection_type,
            self.selected_clip_ids, self.selection_generation)
        self.timeline.selection_toggled.connect(self.toggle_clip_selection)
        self.timeline.group_moved.connect(self.move_selected_clips)
        self.timeline.trimmed.connect(self.trim_clip_edge)
        self.timeline.grouped_trim_blocked.connect(self.explain_grouped_trim)
        self.timeline.linked_trim_blocked.connect(self.explain_linked_trim)
        self.timeline.track_edit_lock_changed.connect(self.toggle_track_edit_lock)
        self.timeline.track_mute_toggled.connect(self.set_track_muted_ui)
        self.timeline.track_solo_toggled.connect(self.solo_track_ui)
        self.timeline.razor_split_requested.connect(self.razor_split_clip_at)
        self.timeline.effect_razor_split_requested.connect(self.razor_split_effect_clip_at)
        self.timeline.marquee_selected.connect(self._apply_marquee_selection)
        self.timeline.track_edit_blocked.connect(self.explain_track_edit_lock)
        self.timeline.marker_selected.connect(self.navigate_timeline_marker)
        self.timeline.marker_edit_requested.connect(self.edit_timeline_marker)
        self.timeline.context_menu_requested.connect(self._open_timeline_context_menu)
        self.timeline.zoom_requested.connect(self._step_timeline_zoom)
        self.timeline.zoom_at_requested.connect(self._step_timeline_zoom_at)
        self.timeline.clip_duplicated.connect(self.duplicate_clip_at_ui)
        self.timeline.effect_clip_selected.connect(self.select_effect_track_clip)
        self.timeline.effect_clip_moved.connect(self.move_effect_clip_ui)
        self.timeline.effect_clip_trimmed.connect(self.trim_effect_clip_ui)
        self.timeline.adjustment_layer_edit_requested.connect(self.edit_adjustment_layer_ui)
        self.timeline.compound_open_requested.connect(self.open_compound_clip_tab)
        self.timeline.fade_drag_committed.connect(self.on_timeline_fade_drag)
        self.timeline.gain_drag_committed.connect(self.on_timeline_gain_drag)
        self.timeline.audio_envelope_committed.connect(self.on_timeline_audio_envelope_committed)
        from .smart_render_cache import SmartRenderCacheController
        self.smart_cache_controller = SmartRenderCacheController(parent=self)
        self.smart_cache_controller.spans_changed.connect(self.timeline.set_smart_cache_spans)
        self.smart_cache_controller.status_message.connect(lambda msg: self.statusBar().showMessage(msg, 4500))
        self.timeline.roll_tool_committed.connect(self.on_timeline_roll_tool)
        self.timeline.slip_tool_committed.connect(self.on_timeline_slip_tool)
        self.timeline.slide_tool_committed.connect(self.on_timeline_slide_tool)
        self.timeline.rate_stretch_committed.connect(self.on_timeline_rate_stretch)
        self.timeline.transition_duration_committed.connect(self.on_timeline_transition_duration_committed)
        self.timeline.clip_keyframe_moved.connect(self.on_timeline_clip_keyframe_moved)
        self.timeline.media_drop_handler = self._drop_media_on_timeline
        self.timeline.media_drop_plan = self._preview_media_on_timeline
        self.timeline.media_auto_drop_plan = self._preview_media_auto_on_timeline
        self.timeline.media_auto_drop_handler = self._drop_media_auto_on_timeline
        self.timeline.asset_drop_handler = self._drop_asset_on_timeline
        self.timeline.external_files_drop_handler = self._drop_external_files_on_timeline
        self.timeline_scroll = QScrollArea(); self.timeline_scroll.setWidget(self.timeline); self.timeline_scroll.setWidgetResizable(True); self.timeline_scroll.setMinimumHeight(100)
        self.audio_meter = AudioLevelMeter()
        self.audio_meter.attach_player(self.player)
        self.audio_meter.levels_updated.connect(self.timeline.set_live_audio_levels)
        timeline_body = QHBoxLayout(); timeline_body.setContentsMargins(0, 0, 0, 0); timeline_body.setSpacing(6)
        timeline_body.addWidget(self.timeline_scroll, 1)
        timeline_body.addWidget(self.audio_meter, 0)
        timeline_layout.addLayout(timeline_body, 1)
        self.vertical_split.addWidget(timeline_panel); self.vertical_split.setStretchFactor(0, 3); self.vertical_split.setStretchFactor(1, 2); self.vertical_split.setSizes([500, 300]); outer.addWidget(self.vertical_split, 1)
        progress_widget = QWidget()
        progress = QHBoxLayout(progress_widget); progress.setContentsMargins(0, 0, 4, 0); progress.setSpacing(6)
        self.progress_label = QLabel(tr('Ready · local files only')); self.progress_label.setStyleSheet('color: #747A91; font-size: 8.5pt;'); progress.addWidget(self.progress_label)
        self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 100); self.progress_bar.setValue(0); self.progress_bar.setFixedWidth(130); self.progress_bar.setTextVisible(False); self.progress_bar.hide(); progress.addWidget(self.progress_bar)
        self.cancel_button = self._icon_button(tr('Cancel job'), 'icon-stop.svg', self.cancel_progress_job, width=24); self.cancel_button.setEnabled(False); self.cancel_button.hide(); progress.addWidget(self.cancel_button)
        self.statusBar().addPermanentWidget(progress_widget)
        self.update_notice_button = QPushButton()
        self.update_notice_button.setObjectName('updateNotice')
        self.update_notice_button.clicked.connect(self.open_update_page)
        self.update_notice_button.hide()
        self.statusBar().addPermanentWidget(self.update_notice_button)
        self.statusBar().showMessage(tr('Start here: import → add to track → select clip → cut or color → build preview → export'))
        self._project_lut_notice()
        QTimer.singleShot(450, self._maybe_show_first_run_onboarding)

    def _on_monitor_zoom_choice(self, *_):
        val = self.monitor_zoom_choice.currentData()
        if val is None:
            return
        self.video.set_view_zoom(val)

    def _on_monitor_res_choice(self, *_):
        val = self.monitor_res_choice.currentData()
        if val is None:
            return
        from .source_playback import set_preview_resolution_scale
        scale = set_preview_resolution_scale(float(val))
        if hasattr(self, 'quick_monitor') and self.quick_monitor is not None:
            self.quick_monitor.refresh_live_frame()
        tag = tr('1/1 Full') if scale >= 0.9 else (tr('1/4 Fast') if scale <= 0.3 else tr('1/2 HD'))
        self.statusBar().showMessage(tr('Live preview resolution: {mode} (export always full-res).', mode=tag), 3000)

    def set_hardware_decode_ui(self, mode: str):
        from .source_playback import set_hardware_decode_mode
        active = set_hardware_decode_mode(mode)
        for k, act in getattr(self, 'hw_decode_actions', {}).items():
            act.setChecked(k == active)
        self.statusBar().showMessage(tr('Hardware decode acceleration set to: {mode}', mode=active), 3500)

    def _sync_monitor_zoom_choice(self, mode: str, factor: float):
        combo = getattr(self, 'monitor_zoom_choice', None)
        if combo is None:
            return
        combo.blockSignals(True)
        try:
            for idx in range(combo.count() - 1, -1, -1):
                if combo.itemData(idx) == '__custom_zoom__':
                    combo.removeItem(idx)
            if mode == 'fit':
                combo.setCurrentIndex(0)
            else:
                matched = -1
                for i in range(combo.count()):
                    data = combo.itemData(i)
                    if isinstance(data, (int, float)) and abs(float(data) - factor) < 0.03:
                        matched = i
                        break
                if matched >= 0:
                    combo.setCurrentIndex(matched)
                else:
                    combo.insertItem(1, f'{int(round(factor * 100))}%', '__custom_zoom__')
                    combo.setCurrentIndex(1)
        finally:
            combo.blockSignals(False)

    def _step_timeline_zoom(self, delta: int):
        target = max(self.zoom_slider.minimum(), min(self.zoom_slider.maximum(), self.zoom_slider.value() + int(delta)))
        self.zoom_slider.setValue(target)

    def _step_timeline_zoom_at(self, delta: int, cursor_x: float):
        """Zoom timeline smoothly while keeping the frame under the mouse cursor pinned at the same viewport pixel."""
        old_scale = max(1e-4, float(self.timeline.scale))
        bar = self.timeline_scroll.horizontalScrollBar()
        vp_offset = float(cursor_x) - float(bar.value())
        anchor_frame = max(0.0, (float(cursor_x) - 88.0) / old_scale)
        target = max(self.zoom_slider.minimum(), min(self.zoom_slider.maximum(), self.zoom_slider.value() + int(delta)))
        if target == self.zoom_slider.value():
            return
        self.zoom_slider.setValue(target)
        new_scale = max(1e-4, float(self.timeline.scale))
        new_cursor_x = 88.0 + anchor_frame * new_scale
        bar.setValue(max(bar.minimum(), min(bar.maximum(), int(round(new_cursor_x - vp_offset)))))

    def duplicate_clip_at_ui(self, cid: str, start: int, track: int, create_new_track: str = ''):
        dup = self.edit(lambda: self.editor.duplicate_clip_at(cid, int(start), int(track), create_new_track=create_new_track))
        if dup is not None:
            self.selection = dup.id
            self.selected_clip_ids = (dup.id,)
            self.refresh()
            self.statusBar().showMessage(tr('Duplicated clip via Alt+Drag (1 Undo).'), 3500)

    def extract_selected_clip_audio_direct(self):
        c = self.selected_clip()
        if c is None:
            return
        try:
            detached = self.edit(lambda: self.editor.extract_clip_audio_direct(c.id))
            if detached is not None:
                self.selection = detached.id
                self.selected_clip_ids = (detached.id,)
                self.refresh()
                self.statusBar().showMessage(tr('Extracted audio onto audio track (1 Undo).'), 4000)
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def toggle_reverse_selected_clip(self):
        c = self.selected_clip()
        if c is None:
            return
        new_flag = not bool(getattr(c, 'reversed', False))
        self.edit(lambda: self.editor.set_clip_reversed(c.id, new_flag))
        self.refresh()
        self.statusBar().showMessage(
            tr('Enabled instant reverse playback (1 Undo).') if new_flag else tr('Restored forward playback (1 Undo).'),
            4000,
        )

    def replace_selected_clip_footage(self):
        c = self.selected_clip()
        if c is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr('Replace Footage'), '',
            tr('Media Files (*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.wav *.mp3 *.flac *.png *.jpg *.jpeg);;All Files (*)'),
        )
        if not path:
            return
        try:
            from .media import probe
            probed = probe(path)
            self.edit(lambda: self.editor.replace_clip_media(c.id, probed))
            self.refresh()
            self.statusBar().showMessage(tr('Replaced clip footage while preserving grade, animation & effects (1 Undo).'), 5000)
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 6000)

    def _preview_media_on_timeline(self, ids: tuple[str, ...], track: int, start: int) -> tuple[tuple[int, int], ...]:
        if self.closing or not self._preview_tab_is_current():
            return ()
        return self.editor.preview_media_run(ids, track, start)

    def _notify_auto_matched_format(self, was_auto: bool, prev_spec: tuple[int, int, int, int]) -> None:
        if not was_auto or self.project.auto_match_first_clip:
            return
        cur_spec = (self.project.width, self.project.height, self.project.fps_num, self.project.fps_den)
        if cur_spec != prev_spec or was_auto:
            from .project_specs import format_fps_short, infer_aspect_label
            aspect = infer_aspect_label(self.project.width, self.project.height)
            fps_s = format_fps_short(self.project.fps_num, self.project.fps_den)
            if self.project.height > self.project.width and getattr(self, '_layout_mode', 'standard') == 'standard':
                self.apply_layout_mode('portrait', persist=False)
            elif self.project.width >= self.project.height and getattr(self, '_layout_mode', 'standard') == 'portrait':
                self.apply_layout_mode('standard', persist=False)
            self.statusBar().showMessage(
                tr('Project format auto-matched to first clip: {aspect} · {w}×{h} · {fps} fps',
                   aspect=aspect, w=self.project.width, h=self.project.height, fps=fps_s),
                8000,
            )

    def _drop_media_on_timeline(self, ids: tuple[str, ...], track: int, start: int) -> bool:
        if self.closing or not self._preview_tab_is_current():
            return False
        was_auto = bool(getattr(self.project, 'auto_match_first_clip', False))
        prev_spec = (self.project.width, self.project.height, self.project.fps_num, self.project.fps_den)
        # A drag is exact placement, not the separate append/insert action.
        try:
            clips = self.editor.add_media_run(ids, track, start)
        except ValueError as exc:
            self.statusBar().showMessage(tr(str(exc)), 8000)
            return False
        self.changed()
        self._notify_auto_matched_format(was_auto, prev_spec)
        self.select_clip(clips[0].id)
        if len(clips) > 1:
            self._apply_marquee_selection([c.id for c in clips])
        return True

    def _preview_media_auto_on_timeline(
        self, ids: tuple[str, ...], track: int | None, start: int, force_new: bool = False
    ):
        if self.closing or not self._preview_tab_is_current():
            return None
        try:
            return self.editor.plan_auto_media_drop(ids, track, start, force_new_track=force_new)
        except ValueError:
            return None

    def _drop_media_auto_on_timeline(
        self, ids: tuple[str, ...], track: int | None, start: int, force_new: bool = False
    ) -> bool:
        if self.closing or not self._preview_tab_is_current():
            return False
        was_auto = bool(getattr(self.project, 'auto_match_first_clip', False))
        prev_spec = (self.project.width, self.project.height, self.project.fps_num, self.project.fps_den)
        prev_tracks = (len(self.project.video_tracks), len(self.project.audio_tracks))
        try:
            clips = self.editor.add_media_run_auto_track(ids, track, start, force_new_track=force_new)
        except ValueError as exc:
            self.statusBar().showMessage(tr(str(exc)), 8000)
            return False
        self.changed()
        self._notify_auto_matched_format(was_auto, prev_spec)
        self.select_clip(clips[0].id)
        if len(clips) > 1:
            self._apply_marquee_selection([c.id for c in clips])
        new_tracks = (len(self.project.video_tracks), len(self.project.audio_tracks))
        if new_tracks != prev_tracks:
            kind = tr('video') if new_tracks[0] > prev_tracks[0] else tr('audio')
            self.statusBar().showMessage(tr('Automatically created a new {kind} track and placed clip.', kind=kind), 4500)
        return True

    def _drop_asset_on_timeline(self, fmt: str, payload: str, start: int, pos) -> bool:
        """Accept direct drags from Effects, Live FX, Plugins, Sounds, Stickers, and Captions/Titles onto the timeline."""
        if self.closing or not self._preview_tab_is_current():
            return False
        fps = max(1.0, float(self.project.fps))
        default_dur = max(1, int(round(fps * 3.0)))
        start = max(0, int(start))

        if fmt == 'application/x-cutcat-transition':
            seam = self.timeline._nearest_video_cut_seam(pos)
            if seam is None:
                self.statusBar().showMessage(tr('Drop a transition onto the cut seam between two touching video clips.'), 5000)
                return False
            left, right, _ra = seam
            dur = min(12, max(2, min(left.duration, right.duration)))
            existing = next(
                (t for t in self.project.video_transitions if t.left_clip_id == left.id and t.right_clip_id == right.id),
                None,
            )
            if existing is not None:
                res = self.edit(lambda: self.editor.update_video_transition(existing.id, existing.duration_frames, kind=payload))
            else:
                res = self.edit(lambda: self.editor.add_video_transition(left.id, right.id, dur, kind=payload))
            if res is not None:
                self.timeline.transition_selection = res.id
                self.statusBar().showMessage(tr('Dropped transition "{kind}" ({f}f) onto cut seam (1 Undo).', kind=payload, f=res.duration_frames), 4500)
                return True
            return False

        if fmt == 'application/x-cutcat-effect-kind':
            effect = self._default_effect_for_kind(payload)
            label = tr(self._card_label(payload)) if hasattr(self, '_card_label') else payload
            pref_track = self.timeline.upper_lane_at_y(pos.y()) if pos.y() < self.timeline.main_track_y() else 0
            ec = self.edit(lambda: self.editor.add_effect_clip([effect], start=start, duration=default_dur, track=pref_track, name=label))
            if ec is not None:
                self.select_effect_track_clip(ec.id)
                self.statusBar().showMessage(tr('Dropped effect "{name}" onto FX track.', name=label), 4500)
                return True
            return False

        if fmt == 'application/x-cutcat-livefx-kind':
            target_clip = None
            for c in reversed(self.project.clips):
                if self.project.is_video_track(c.track) and self.timeline.rect_for(c).contains(pos):
                    target_clip = c
                    break
            if target_clip is None:
                target_clip = next(
                    (c for c in self.project.clips if self.project.is_video_track(c.track) and c.start <= start < c.end),
                    None,
                )
            if target_clip is None:
                target_clip = self.selected_parameter_clip()
            if target_clip is None or not self.project.is_video_track(target_clip.track):
                self.statusBar().showMessage(tr('Drop a Live FX card onto a video clip on the timeline.'), 5000)
                return False
            from .live_fx_stack import LiveFxNode, LiveFxStack
            stk = copy.deepcopy(target_clip.live_fx_stack) if target_clip.live_fx_stack is not None else LiveFxStack()
            stk = LiveFxStack(nodes=(*stk.nodes, LiveFxNode(kind=payload)))
            updated = self.edit(lambda: self.editor.update_clip(target_clip.id, live_fx_stack=stk))
            if updated is not None:
                self.select_clip(target_clip.id)
                self.statusBar().showMessage(tr('Mounted Live FX "{kind}" onto clip.', kind=payload), 4500)
                return True
            return False

        if fmt == 'application/x-cutcat-ae-plugin':
            entry = next((e for e in getattr(self, '_ae_plugins', ()) if getattr(e, 'id', '') == payload or getattr(e, 'name', '') == payload), None)
            if entry is None:
                return False
            from .ae_plugins import build_clip_effects_for_plugin
            from .i18n import get_locale
            fx_list = build_clip_effects_for_plugin(entry)
            if not fx_list:
                self.open_ae_bridge_dialog(highlight_plugin=entry)
                return True
            label = entry.name_zh if get_locale() == 'zh-CN' else entry.name
            ec = self.edit(lambda: self.editor.add_effect_clip(fx_list, start=start, duration=default_dur, name=label, color='#7c6bff'))
            if ec is not None:
                self.select_effect_track_clip(ec.id)
                self.statusBar().showMessage(tr('Dropped plugin "{name}" onto FX track.', name=label), 4500)
                return True
            return False

        if fmt == 'application/x-cutcat-sound-id':
            from .i18n import get_locale
            from .sound_library import builtin_sounds, extended_builtin_sounds, verify_sound
            from .sound_sources import SOURCE_FIELDS
            entries = []
            for loader in (builtin_sounds, extended_builtin_sounds):
                try:
                    entries.extend(loader())
                except (ValueError, OSError):
                    continue
            entry = next((e for e in entries if e.id == payload), None)
            if entry is None:
                return False
            try:
                verify_sound(entry)
            except Exception as exc:
                self.statusBar().showMessage(tr_error(exc), 6000)
                return False
            label = entry.name_zh if get_locale() == 'zh-CN' else entry.name_en
            media = Media(
                uuid.uuid4().hex, str(entry.path), label, entry.duration,
                has_video=False, has_audio=True,
                sound_provenance=SoundProvenance(
                    entry.id, entry.origin, entry.license,
                    entry.source_sha256, entry.sha256, entry.sample_rate, entry.sample_count,
                    **{fld: getattr(entry, fld) for fld in SOURCE_FIELDS},
                ),
            )
            force_new_audio = bool(pos.y() >= self.timeline.tracks_bottom())
            clip = self.edit(lambda: self.editor.add_sound_clip_auto_track(media, start, force_new_track=force_new_audio))
            if clip is not None:
                self.select_clip(clip.id)
                self.statusBar().showMessage(tr('Dropped sound "{name}" onto audio track.', name=label), 4500)
                return True
            return False

        if fmt == 'application/x-cutcat-sticker-id':
            idx = self.sticker_choice.findData(payload)
            if idx >= 0:
                self.sticker_choice.setCurrentIndex(idx)
            prev_ph = self.timeline.playhead
            self.timeline.playhead = start
            try:
                self.add_original_sticker()
            finally:
                self.timeline.playhead = prev_ph
            return True

        if fmt in ('application/x-cutcat-title-preset', 'application/x-cutcat-caption-style'):
            end_f = start + default_dur
            pref_layer = self.timeline.upper_lane_at_y(pos.y()) if pos.y() < self.timeline.main_track_y() else 0
            chosen_layer = pref_layer
            for layer in (*range(pref_layer, 8), *range(0, pref_layer)):
                if not any(cap.layer == layer and start < cap.end and cap.start < end_f for cap in self.project.captions):
                    chosen_layer = layer
                    break
            text = tr('New title')
            if fmt == 'application/x-cutcat-title-preset':
                tpl = getattr(self, '_fancy_title_map', {}).get(payload)
                if tpl is not None:
                    text = tr(tpl.name)
            cap = self.edit(lambda: self.editor.add_caption(start, default_dur, text, layer=chosen_layer))
            if cap is not None:
                self.select_caption(cap.id)
                self.statusBar().showMessage(tr('Dropped subtitle onto timeline at layer {layer}.', layer=chosen_layer), 4500)
                return True
            return False

        return False

    def _drop_external_files_on_timeline(self, paths: list[str], start: int) -> bool:
        """Drop local files from Explorer directly onto the timeline: fast-import then auto-place."""
        if not paths or self.closing or self.import_job:
            return False
        before_ids = {m.id for m in self.project.media}
        self.import_paths(paths)
        job = getattr(self, 'import_job', None)
        if job is not None and hasattr(job, 'finished'):
            target_start = max(0, int(start))

            def _after_import():
                new_ids = tuple(m.id for m in self.project.media if m.id not in before_ids)
                if not new_ids:
                    return
                v_ids = tuple(mid for mid in new_ids if any(m.id == mid and m.has_video for m in self.project.media))
                a_ids = tuple(mid for mid in new_ids if any(m.id == mid and m.has_audio and not m.has_video for m in self.project.media))
                if v_ids:
                    self._drop_media_auto_on_timeline(v_ids, None, target_start, False)
                if a_ids:
                    self._drop_media_auto_on_timeline(a_ids, None, target_start, False)

            job.finished.connect(lambda: QTimer.singleShot(0, _after_import))
            return True
        return False

    def _sync_canvas_preset_combo(self):
        from .project_specs import infer_aspect_label, infer_resolution_key
        combo = self.canvas_preset_choice
        combo.blockSignals(True)
        try:
            # Remove any previous dynamic custom entry
            for idx in range(combo.count() - 1, -1, -1):
                if combo.itemData(idx) == '__current_custom__':
                    combo.removeItem(idx)
            key = f'{self.project.width}x{self.project.height}'
            preset_idx = combo.findData(key)
            if preset_idx >= 0:
                combo.setCurrentIndex(preset_idx)
            else:
                aspect = infer_aspect_label(self.project.width, self.project.height)
                res_k = infer_resolution_key(self.project.width, self.project.height)
                label = f'{aspect} · {self.project.width}×{self.project.height}' if len(f'{self.project.width}×{self.project.height}') <= 9 else f'{aspect} · {res_k.upper()}'
                insert_at = max(0, combo.count() - 1)
                combo.insertItem(insert_at, label, '__current_custom__')
                combo.setCurrentIndex(insert_at)
        finally:
            combo.blockSignals(False)

    def _open_custom_project_format_dialog(self):
        from .ui_project_manager import ProjectSpecDialog
        dlg = ProjectSpecDialog(
            self.project.name,
            auto_match=bool(getattr(self.project, 'auto_match_first_clip', False)) and not self.project.clips,
            show_name=False,
            title_text=tr('Project Format & Frame Rate'),
            accept_text=tr('Apply Format'),
            initial_width=self.project.width,
            initial_height=self.project.height,
            initial_fps_num=self.project.fps_num,
            initial_fps_den=self.project.fps_den,
            allow_fps_change=not bool(self.project.clips),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            self._sync_canvas_preset_combo()
            return
        _name, w, h, fn, fd, is_auto = dlg.values()
        if self.project.clips:
            fn, fd = self.project.fps_num, self.project.fps_den
            is_auto = False
        self.edit(lambda: self.editor.set_project_format(w, h, fn, fd, auto_match_first_clip=is_auto))
        if not is_auto:
            if h > w and getattr(self, '_layout_mode', 'standard') == 'standard':
                self.apply_layout_mode('portrait', persist=False)
            elif w > h and getattr(self, '_layout_mode', 'standard') == 'portrait':
                self.apply_layout_mode('standard', persist=False)

    def _apply_canvas_preset(self, *_):
        raw = self.canvas_preset_choice.currentData()
        if raw == '__custom__':
            self._open_custom_project_format_dialog()
            return
        if not raw or 'x' not in str(raw):
            return
        w, h = (int(part) for part in str(raw).split('x', 1))
        if (self.project.width, self.project.height) == (w, h) and not self.project.auto_match_first_clip:
            return
        self.edit(lambda: self.editor.set_canvas_size(w, h))
        if h > w and getattr(self, '_layout_mode', 'standard') == 'standard':
            self.apply_layout_mode('portrait', persist=False)
        elif w > h and getattr(self, '_layout_mode', 'standard') == 'portrait':
            self.apply_layout_mode('standard', persist=False)

    def _open_timeline_context_menu(self, global_pos, clip_id):
        menu = QtWidgets.QMenu(self)
        has_sel = bool(self.selected_clip_ids)
        single = len(self.selected_clip_ids) == 1
        clip = self.selected_clip() if single else None
        media = next((m for m in self.project.media if clip and m.id == clip.media_id), None)

        # 0. Dedicated FX Track Adjustment Clip actions when an FX clip is active
        fx_clip = self.selected_effect_track_clip() if self.active_selection_type == 'effect_clip' else None
        if fx_clip is not None:
            fx_split = menu.addAction(_ui_icon('icon-split.svg'), tr('Split FX clip at playhead'), self.split_selected_effect_clip)
            fx_split.setEnabled(fx_clip.start < self.timeline.playhead < fx_clip.end)
            fx_toggle_lbl = tr('Disable FX clip') if fx_clip.enabled else tr('Enable FX clip')
            menu.addAction(fx_toggle_lbl, lambda ec=fx_clip: self.edit(lambda: self.editor.update_effect_clip(ec.id, enabled=not ec.enabled)))
            menu.addAction(_ui_icon('icon-delete.svg'), tr('Delete FX clip'), self.delete_selected_effect_clip)
            menu.addSeparator()

        # 1. Core quick actions (always top-level for 1-click speed)
        split_act = menu.addAction(_ui_icon('icon-split.svg'), tr('Split at playhead'), self.split_selected)
        split_act.setEnabled(has_sel or fx_clip is not None)
        copy_act = menu.addAction(tr('Copy clips'), self.copy_selected_clips)
        copy_act.setEnabled(has_sel)
        paste_act = menu.addAction(tr('Paste clips'), self.paste_copied_clips)
        paste_act.setEnabled(bool(getattr(self, '_clip_clipboard', None)))
        ripple_act = menu.addAction(_ui_icon('icon-delete.svg'), tr('Ripple delete · this track'), self.ripple_delete_selected)
        ripple_act.setEnabled(single)
        delete_act = menu.addAction(_ui_icon('icon-delete.svg'), tr('Delete selected clips'), self.delete_selected)
        delete_act.setEnabled(has_sel)
        if single and clip is not None:
            menu.addSeparator()
            if self.project.is_video_track(clip.track) and media is not None and media.has_audio and clip.source_audio_enabled:
                menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Extract Audio (1-Click)'), self.extract_selected_clip_audio_direct)
            if self.project.is_video_track(clip.track) and media is not None and media.has_video:
                menu.addAction(_ui_icon('icon-still.svg'), tr('Freeze Frame at Playhead'), self.insert_freeze_frame_at_playhead)
            rev_lbl = tr('Disable Reverse Playback') if getattr(clip, 'reversed', False) else tr('Reverse Clip (Instant)')
            menu.addAction(rev_lbl, self.toggle_reverse_selected_clip)
            menu.addAction(tr('Replace Footage…'), self.replace_selected_clip_footage)
        if has_sel:
            en_act = menu.addAction(tr('Enable / disable selected clip (D)'), self.toggle_selected_clips_enabled)
            color_sub = menu.addMenu(tr('Clip Color Label'))
            for ck, clbl in (
                ('', 'Default'), ('violet', 'Violet'), ('blue', 'Blue'), ('teal', 'Teal'),
                ('green', 'Green'), ('amber', 'Amber'), ('coral', 'Coral'), ('rose', 'Rose'), ('gray', 'Gray'),
            ):
                color_sub.addAction(tr(clbl), lambda _=False, k=ck: self.set_selected_clips_color_label(k))
            if len(self.selected_clip_ids) == 2:
                menu.addAction(tr('Sync Clips by Audio Waveform'), self.sync_selected_clips_by_waveform)
        menu.addSeparator()

        # 1b. Compound Clip (Nesting) & Video Grouping (top-level for 1-click speed)
        is_compound_sel = bool(single and media is not None and getattr(media, 'compound_id', ''))
        if is_compound_sel:
            menu.addAction(tr('Open Compound Timeline'), lambda cid=clip.id: self.open_compound_clip_tab(cid))
            menu.addAction(tr('Decompose Compound Clip'), self.decompose_compound_clip_ui)
        elif has_sel:
            menu.addAction(tr('Create Compound Clip (Nest)'), self.create_compound_clip_ui)
        if self.can_ungroup_selected_clips():
            menu.addAction(tr('Ungroup clips'), self.ungroup_selected_clips)
        elif self.can_group_selected_clips():
            menu.addAction(tr('Group clips'), self.group_selected_clips)
        if has_sel or is_compound_sel:
            menu.addSeparator()

        # 2. Pro Trim & Attributes submenu
        edit_sub = menu.addMenu(_ui_icon('icon-tab-edit.svg'), tr('Edit & Trim'))
        edit_sub.addAction(self.shortcuts.actions['edit.split_all'])
        if clip is not None and clip.start < self.timeline.playhead < clip.end:
            edit_sub.addAction(self.shortcuts.actions['edit.ripple_trim_start'])
            edit_sub.addAction(self.shortcuts.actions['edit.ripple_trim_end'])
        if clip is not None:
            beat_cuts = [m.start_frame for m in self.project.timeline_markers
                         if clip.start < m.start_frame < clip.end]
            if beat_cuts:
                edit_sub.addAction(tr('Split at markers ({count} cuts)', count=len(beat_cuts)),
                                   self.split_selected_at_markers)
            edit_sub.addAction(tr('Duplicate clip (ripple)'), self.duplicate_selected_clip)
            edit_sub.addSeparator()
            edit_sub.addAction(tr('Copy clip attributes'), self.copy_selected_clip_attributes)
        if getattr(self, '_attr_snapshot', None):
            edit_sub.addAction(tr('Paste attributes…'), self.open_paste_attributes_dialog)

        # 3. Motion & Creative submenu
        sel_video = [c for c in self.project.clips if c.id in self.selected_clip_ids and self.project.is_video_track(c.track)]
        if sel_video or len(self.selected_clip_ids) == 2:
            creative_sub = menu.addMenu(_ui_icon('icon-tab-effects.svg'), tr('Motion & Creative'))
            if sel_video:
                preset_title = tr('Motion presets ({count} clips)', count=len(sel_video)) if len(sel_video) > 1 else tr('Motion presets')
                motion_menu = creative_sub.addMenu(preset_title)
                motion_menu.addAction(tr('Beat Punch Zoom'), lambda: self.apply_motion_preset('beat_punch'))
                motion_menu.addAction(tr('Impact Camera Shake'), lambda: self.apply_motion_preset('camera_shake'))
                motion_menu.addAction(tr('Breathing Float'), lambda: self.apply_motion_preset('breathing'))
                motion_menu.addAction(tr('Smooth Zoom In'), lambda: self.apply_motion_preset('zoom_in'))
                motion_menu.addAction(tr('Smooth Zoom Out'), lambda: self.apply_motion_preset('zoom_out'))
                motion_menu.addAction(tr('Pan Left → Right'), lambda: self.apply_motion_preset('pan_right'))
                motion_menu.addAction(tr('Fade In & Out'), lambda: self.apply_motion_preset('fade_in_out'))
                motion_menu.addSeparator()
                motion_menu.addAction(tr('Clear motion'), lambda: self.apply_motion_preset('clear'))
            if clip is not None and self.project.is_video_track(clip.track) and media is not None and media.has_video:
                creative_sub.addAction(_ui_icon('icon-transform.svg'), tr('Toggle on-canvas transform box'), self.toggle_canvas_gizmo)
                creative_sub.addAction(tr('Picture animation…'), self.open_clip_motion)
                creative_sub.addAction(tr('PiP & Split-Screen…'), self.open_pip_layout)
                creative_sub.addAction(tr('Speed Ramp Curve…'), self.open_speed_ramp_dialog)
                creative_sub.addAction(_ui_icon('icon-tab-color.svg'), tr('Sync grade to track'), lambda: self.apply_grade_batch('track'))
                creative_sub.addSeparator()
                creative_sub.addAction(_ui_icon('icon-still.svg'), tr('Insert 2s freeze frame at playhead…'), self.insert_freeze_frame_at_playhead)
                creative_sub.addAction(tr('Reverse clip (video + audio)…'), self.reverse_selected_clip)
            if len(self.selected_clip_ids) == 2:
                creative_sub.addSeparator()
                creative_sub.addAction(_ui_icon('icon-transition.svg'), tr('Add Cross Dissolve…'), self.add_video_transition_dialog)

        # 4. Smart AI & Audio submenu
        if has_sel:
            ai_sub = menu.addMenu(_ui_icon('icon-tab-ai.svg'), tr('Smart AI & Audio'))
            if clip is not None and self.project.is_video_track(clip.track) and media is not None and media.has_video:
                ai_sub.addAction(tr('Detect scene cuts (auto-split)…'), self.detect_scene_cuts_selected_clip)
                ai_sub.addAction(tr('Beat-Sync AMV Studio…'), self.open_beat_amv_studio)
            if media is not None and media.has_audio:
                ai_sub.addAction(tr('Detect music beats…'), self.detect_beats_for_selected_clip)
                ai_sub.addAction(tr('Remove silent pauses…'), self.remove_silence_selected_clip)
                ai_sub.addAction(tr('Normalize audio (−14 LUFS)…'), self.normalize_selected_clip_loudness)
                if clip is not None and self.project.is_audio_track(clip.track):
                    ai_sub.addAction(tr('Auto-duck music under voice (−8 dB)'), self.auto_duck_selected_music)
                ai_sub.addSeparator()
            if clip is not None:
                mute_label = tr('Unmute clip') if self.project.clip_manually_muted(clip) else tr('Mute clip')
                ai_sub.addAction(mute_label, self.toggle_selected_clip_mute)
                ai_sub.addAction(tr('Separate source audio…'), self.open_source_audio_separation)
            ai_sub.addAction(tr('Audio fade in/out (0.5s)'), lambda: self.apply_audio_fades_selected(0.5))
            ai_sub.addAction(tr('Clear audio fades'), lambda: self.apply_audio_fades_selected(0.0))
            if any(is_auto_beat_marker(m) for m in self.project.timeline_markers):
                ai_sub.addSeparator()
                ai_sub.addAction(tr('Clear beat markers'), self.clear_beat_markers)

        # 5. Tracks (Unlimited) submenu
        track_sub = menu.addMenu(_ui_icon('icon-add-track.svg'), tr('Tracks'))
        track_sub.addAction(_ui_icon('icon-tab-effects.svg'), tr('Add FX track'), self.add_fx_track_ui)
        track_sub.addAction(_ui_icon('icon-add-track.svg'), tr('Add video track'), self.add_video_track_ui)
        track_sub.addAction(_ui_icon('icon-add-track.svg'), tr('Add audio track'), self.add_audio_track_ui)
        occupied = {c.track for c in self.project.clips}
        if any(t >= 4 and t not in occupied for t in self.project.all_tracks):
            track_sub.addAction(tr('Remove empty extra tracks'), self.remove_empty_extra_tracks_ui)
        if clip is not None:
            track_sub.addSeparator()
            track_clips = [c for c in self.project.clips if c.track == clip.track]
            if len(track_clips) > 1:
                track_sub.addAction(tr('Select all clips on this track'),
                                    lambda t=clip.track: self.select_all_on_track(t))
                ordered_tc = sorted(track_clips, key=lambda c: c.start)
                if any(b.start > a.end for a, b in zip(ordered_tc, ordered_tc[1:])):
                    track_sub.addAction(tr('Close all gaps on this track'),
                                        lambda t=clip.track: self.close_all_gaps_on_track_ui(t))
            all_muted = clip.track in self.project.muted_tracks
            track_mute_label = tr('Unmute all on this track') if all_muted else tr('Mute all on this track')
            track_sub.addAction(track_mute_label, lambda t=clip.track, m=not all_muted: self.set_track_muted_ui(t, m))
            track_sub.addAction(tr('Solo this track (toggle)'), lambda t=clip.track: self.solo_track_ui(t))
        track_sub.addSeparator()
        track_sub.addAction(tr('Fit timeline to window'), self.fit_timeline_to_window)

        # 6. Export & Project submenu
        export_sub = menu.addMenu(_ui_icon('icon-export.svg'), tr('Export & Project'))
        export_sub.addAction(_ui_icon('icon-still.svg'), tr('Export current frame (PNG)…'), self.export_current_frame_png)
        export_sub.addAction(_ui_icon('icon-tab-audio.svg'), tr('Export mixed audio (WAV / MP3)…'), self.export_mixed_audio_ui)
        export_sub.addAction(_ui_icon('icon-export.svg'), tr('Project Exchange Package (FCPXML / XML / EDL / OTIO / Handoff)…'), self.open_project_exchange_dialog)
        export_sub.addAction(_ui_icon('icon-export.svg'), tr('Export timeline (FCPXML / EDL)…'), self.export_timeline_interchange_ui)
        export_sub.addSeparator()
        export_sub.addAction(_ui_icon('icon-delete.svg'), tr('Remove all unused project media'), self.clean_unused_media_ui)

        menu.exec(global_pos)

    def add_video_track_ui(self):
        tid = self.edit(lambda: self.editor.add_video_track())
        if tid is not None:
            self.refresh_track_choice()
            idx = self.project.video_tracks.index(tid) + 1
            self.statusBar().showMessage(tr('Added video track V{idx}.', idx=idx), 4000)

    def add_audio_track_ui(self):
        tid = self.edit(lambda: self.editor.add_audio_track())
        if tid is not None:
            self.refresh_track_choice()
            idx = self.project.audio_tracks.index(tid) + 1
            self.statusBar().showMessage(tr('Added audio track Music {idx}.', idx=idx), 4000)

    def add_fx_track_ui(self):
        current = self.timeline.fx_track_count()
        if current >= MAX_FX_TRACKS:
            self.statusBar().showMessage(tr('Maximum of {count} FX tracks reached.', count=MAX_FX_TRACKS), 4000)
            return
        self.timeline._min_fx_tracks = current + 1
        self.timeline.refresh_track_lock_buttons()
        self.timeline.setMinimumHeight(self.timeline.min_content_height())
        self.timeline.update()
        self.open_asset_panel(self.clip_effects_panel)
        self.statusBar().showMessage(tr('Added FX track {idx} above video tracks — add any effect and drag edges to stretch.', idx=current + 1), 5000)

    def add_adjustment_layer_ui(self):
        fps = max(1, int(round(float(self.project.fps))))
        start = max(0, int(self.timeline.playhead))
        dur = max(fps * 3, min(self.project.duration_frames - start, fps * 5)) if self.project.duration_frames > start else fps * 5
        ec = self.edit(lambda: self.editor.add_adjustment_layer(
            start=start, duration=max(1, dur), name=tr('Adjustment Layer')
        ))
        if ec is not None:
            self.select_effect_track_clip(ec.id)
            self.timeline.refresh_track_lock_buttons()
            self.timeline.setMinimumHeight(self.timeline.min_content_height())
            self.timeline.update()
            self.edit_adjustment_layer_ui(ec.id)

    def edit_adjustment_layer_ui(self, ec_id: str):
        ec = next((item for item in getattr(self.project, 'effect_clips', ()) if item.id == ec_id), None)
        if ec is None:
            return
        from .ui_adjustment_layer import open_adjustment_layer_dialog
        open_adjustment_layer_dialog(self, ec_id)

    def add_audio_crossfade_ui(self):
        from .ui_audio_crossfade import choose_crossfade
        choose_crossfade(self)

    def open_voiceover_ui(self):
        from .ui_voiceover import open_voiceover_dialog
        open_voiceover_dialog(self)

    def open_auto_reframe_ui(self):
        from .ui_auto_reframe import open_auto_reframe_dialog
        open_auto_reframe_dialog(self)

    def open_chapters_ui(self):
        from .ui_chapters import open_chapters_dialog
        open_chapters_dialog(self)

    def open_extra_export_ui(self):
        from .ui_export_extra import open_extra_export_dialog
        open_extra_export_dialog(self)

    def open_project_archive_ui(self):
        from .ui_project_archive import open_project_archive_dialog
        open_project_archive_dialog(self)

    def open_batch_relink_ui(self):
        from .ui_project_archive import run_batch_relink_offline_media
        run_batch_relink_offline_media(self)

    def open_multicam_ui(self):
        from .ui_multicam import open_multicam
        open_multicam(self)

    def open_transcript_edit_ui(self):
        from .ui_transcript_edit import open_transcript_edit
        open_transcript_edit(self)

    def move_effect_clip_ui(self, ec_id: str, start: int, track: int):
        ec = next((item for item in getattr(self.project, 'effect_clips', ()) if item.id == ec_id), None)
        if ec is not None and (ec.start, ec.track) != (start, track):
            self.edit(lambda: self.editor.move_effect_clip(ec_id, start, track, auto_stack=True))

    def trim_effect_clip_ui(self, ec_id: str, edge: str, delta: int):
        if delta:
            self.edit(lambda: self.editor.trim_effect_clip(ec_id, edge, delta))

    def _selected_compound_clip(self):
        if len(self.selected_clip_ids) != 1 or self.active_selection_type != 'clip':
            return None
        c = self.selected_clip()
        if c is None:
            return None
        m = next((media for media in self.project.media if media.id == c.media_id), None)
        if m is not None and getattr(m, 'compound_id', ''):
            return c
        return None

    def _refresh_compound_group_toolbar(self):
        if hasattr(self, 'group_clips_button'):
            can_ungroup = self.can_ungroup_selected_clips()
            can_group = self.can_group_selected_clips()
            self.group_clips_button.setText(tr('Ungroup') if can_ungroup else tr('Group'))
            self.group_clips_button.setEnabled(can_group or can_ungroup)
        if hasattr(self, 'compound_clip_button'):
            is_comp = self._selected_compound_clip() is not None
            has_clips = bool(self.selected_clip_ids) and self.active_selection_type == 'clip'
            self.compound_clip_button.setText(tr('Decompose') if is_comp else tr('Compound'))
            self.compound_clip_button.setEnabled(is_comp or has_clips)

    def toggle_group_selected_clips(self):
        if self.can_ungroup_selected_clips():
            self.ungroup_selected_clips()
        elif self.can_group_selected_clips():
            self.group_selected_clips()

    def toggle_compound_selected_clips(self):
        if self._selected_compound_clip() is not None:
            self.decompose_compound_clip_ui()
        else:
            self.create_compound_clip_ui()

    def create_compound_clip_ui(self):
        ids = tuple(self.selected_clip_ids)
        if not ids:
            self.statusBar().showMessage(tr('Select one or more timeline clips to create a Compound Clip.'), 4000)
            return
        name = tr('Compound Clip {n}', n=len(getattr(self.project, 'compounds', ())) + 1)
        clip = self.edit(lambda: self.editor.create_compound_clip(ids, name=name))
        if clip is not None:
            self.select_clip(clip.id)
            self.statusBar().showMessage(tr('Created Compound Clip "{name}" — double-click to edit its nested timeline.', name=name), 6000)

    def decompose_compound_clip_ui(self):
        c = self._selected_compound_clip()
        if c is None:
            return
        restored = self.edit(lambda: self.editor.decompose_compound_clip(c.id))
        if restored:
            self.set_selected_clip_ids(tuple(item.id for item in restored), anchor=restored[0].id)
            self.timeline.update(); self.refresh_inspector()
            self.statusBar().showMessage(tr('Decomposed Compound Clip into {count} clips.', count=len(restored)), 5000)

    def open_compound_clip_tab(self, clip_id: str | None = None):
        cid = clip_id or (self.selected_clip().id if self.selected_clip() else '')
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None:
            return
        media = next((m for m in self.project.media if m.id == clip.media_id), None)
        if media is None or not getattr(media, 'compound_id', ''):
            return
        spec = self.project.compound_by_id(media.compound_id)
        if spec is None:
            return
        from .ui_project_tabs import project_tab_host
        host = project_tab_host(self)
        for existing in host.pages():
            if getattr(existing, '_compound_parent', None) is self and getattr(existing, '_compound_id', '') == spec.id:
                host.tabs.setCurrentWidget(existing)
                return
        sub_project = Project.from_dict(spec.sub_project)
        sub_win = MainWindow(
            workspace_settings=self.workspace_settings,
            ui_language=get_locale(),
            initial_project=sub_project,
        )
        sub_win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        sub_win._compound_parent = self
        sub_win._compound_id = spec.id
        sub_win._custom_tab_title = f'⧉ {spec.name}'
        banner = QFrame()
        banner.setStyleSheet('QFrame { background: #14363c; border: 1px solid #35a898; border-radius: 6px; padding: 3px 8px; }')
        bh = QHBoxLayout(banner); bh.setContentsMargins(8, 3, 8, 3); bh.setSpacing(8)
        b_lbl = QLabel(tr('Editing nested Compound Clip: {name}', name=spec.name))
        b_lbl.setStyleSheet('color: #d6fff7; font-weight: 600;')
        bh.addWidget(b_lbl, 1)
        def _save_and_return():
            parent_win = sub_win._compound_parent
            if parent_win is not None and not parent_win.closing:
                res = parent_win.edit(lambda: parent_win.editor.update_compound_project(spec.id, copy.deepcopy(sub_win.project)))
                if res is None:
                    return
                sub_win.dirty = False
                sub_win._project_tabs_close_confirmed = True
                host.tabs.setCurrentWidget(parent_win)
                sub_win.close()
                parent_win.statusBar().showMessage(tr('Saved changes to Compound Clip "{name}".', name=spec.name), 5000)
        save_btn = sub_win._button(tr('Save & Return to Main Timeline'), _save_and_return, True)
        sub_win.compound_save_return_button = save_btn
        bh.addWidget(save_btn)
        sub_win.centralWidget().layout().insertWidget(0, banner)
        host.add_draft(sub_win)

    def remove_empty_extra_tracks_ui(self):
        removed = self.edit(lambda: self.editor.remove_empty_extra_tracks())
        if removed:
            self.refresh_track_choice()
            self.statusBar().showMessage(tr('Removed {count} empty extra tracks.', count=removed), 4000)

    def solo_track_ui(self, track: int):
        soloed = self.edit(lambda: self.editor.solo_track(track))
        if soloed is None:
            return
        msg = tr('Track solo enabled (other tracks muted).') if soloed else tr('Track solo cleared (previous mute settings restored).')
        self.statusBar().showMessage(msg, 4000)

    def refresh_track_choice(self):
        if not hasattr(self, 'track_choice'):
            return
        layout = (tuple(self.project.video_tracks), tuple(self.project.audio_tracks), get_locale())
        if layout == getattr(self, '_track_choice_layout', None):
            return
        self._track_choice_layout = layout
        prev_tid = self.track_choice.currentData()
        self.track_choice.blockSignals(True)
        self.track_choice.clear()
        for idx, tid in enumerate(self.project.video_tracks, 1):
            label = tr('V1 · base picture') if idx == 1 else (tr('V2 · upper picture') if idx == 2 else f'V{idx}')
            self.track_choice.addItem(label, tid)
        for idx, tid in enumerate(self.project.audio_tracks, 1):
            label = tr('Music 1') if idx == 1 else (tr('Music 2') if idx == 2 else f'{tr("Music")} {idx}')
            self.track_choice.addItem(label, tid)
        if prev_tid is not None:
            found = self.track_choice.findData(prev_tid)
            if found >= 0:
                self.track_choice.setCurrentIndex(found)
        self.track_choice.blockSignals(False)

    def select_all_on_track(self, track: int):
        ids = tuple(c.id for c in self.project.clips if c.track == track)
        if not ids:
            return
        self.set_selected_clip_ids(ids, anchor=ids[0])
        self.active_selection_type = 'clip'
        self.timeline.update(); self.refresh_inspector(); self.refresh_clip_effects()

    def set_track_muted_ui(self, track: int, muted: bool):
        count = self.edit(lambda: self.editor.set_track_muted(track, muted))
        if count:
            msg = tr('Muted {count} clips on this track.', count=count) if muted else tr('Unmuted {count} clips on this track.', count=count)
            self.statusBar().showMessage(msg, 5000)

    def auto_duck_selected_music(self):
        c = self.selected_clip()
        if not c:
            return
        keys = self.edit(lambda: self.editor.auto_duck_music(c.id, duck_db=-8.0))
        if keys:
            self.statusBar().showMessage(tr('Applied auto-ducking (−8 dB) with {count} volume keyframes.', count=len(keys)), 7000)

    def close_all_gaps_on_track_ui(self, track: int):
        if (getattr(self, 'magnetic_button', None) is not None
                and self.magnetic_button.isChecked()
                and self.project.video_tracks
                and track == self.project.video_tracks[0]):
            moved = self.edit(lambda: self.editor.magnetic_close_gaps_v1())
            self.statusBar().showMessage(tr('Magnetically packed V1 and synced {count} attached items (1 Undo).', count=int(moved or 0)), 5000)
            return
        closed = self.edit(lambda: self.editor.close_all_gaps_on_track(track))
        if closed:
            self.statusBar().showMessage(tr('Closed {count} gaps on this track.', count=closed), 5000)

    def remove_silence_selected_clip(self):
        clip = self.selected_clip()
        if not clip:
            return
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        expected_rev = self.revision

        def operation(cancel, progress):
            from .audio_silence import analyze_clip_silence
            progress(20)
            res = analyze_clip_silence(project_snapshot, clip_snapshot, cancel=cancel)
            progress(100)
            return res

        def done(result):
            if self.revision != expected_rev:
                return
            if result.removed_frames <= 0 or not result.keep_spans:
                self.statusBar().showMessage(tr('No significant silent pauses found in this clip.'), 6000)
                return
            pieces = self.edit(lambda: self.editor.keep_clip_segments_ripple(clip_snapshot.id, result.keep_spans))
            if pieces:
                sec = result.removed_frames / float(self.project.fps)
                self.statusBar().showMessage(
                    tr('Removed {sec:.1f}s of silence and kept {count} active segments.',
                       sec=sec, count=len(pieces)), 8000)

        self.start_job(tr('Detecting silent pauses…'), operation, done, 'silence_cut')

    def normalize_selected_clip_loudness(self, *, target_lufs: float = -14.0):
        clip = self.selected_clip()
        if not clip:
            return
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        editor = self.editor
        expected_rev = editor.revision, self.revision

        def operation(cancel, progress):
            from .audio_silence import measure_clip_integrated_lufs
            progress(25)
            lufs = measure_clip_integrated_lufs(project_snapshot, clip_snapshot, cancel=cancel)
            progress(100)
            return lufs

        def done(lufs):
            if self.editor is not editor or (editor.revision, self.revision) != expected_rev:
                return
            # The meter reads the source, not the clip with its existing gain.
            # Set an absolute gain so running the same command cannot stack it.
            desired_gain = round(target_lufs - float(lufs), 2)
            new_gain = max(-24.0, min(18.0, desired_gain))
            if new_gain != clip_snapshot.gain_db:
                if self.edit(lambda: self.editor.update_clip(clip_snapshot.id, gain_db=new_gain)) is None:
                    return
            if new_gain != desired_gain:
                message = tr('Gain limit: target not reached. Estimated clip loudness {level:.1f} LUFS (gain {gain:+.1f} dB).',
                             level=float(lufs) + new_gain, gain=new_gain)
            else:
                message = tr('Clip gain {gain:+.1f} dB. Estimated loudness before mixing: {level:.1f} LUFS.',
                             gain=new_gain, level=float(lufs) + new_gain)
            self.statusBar().showMessage(message, 8000)

        self.start_job(tr('Measuring loudness (EBU R128)…'), operation, done, 'lufs_norm')

    def copy_selected_clip_attributes(self):
        c = self.selected_clip()
        if not c:
            return
        from .paste_attributes import capture_clip_attributes
        try:
            self._attr_snapshot = capture_clip_attributes(self.project, c)
        except ValueError as exc:
            QMessageBox.warning(self, tr('Cannot copy clip attributes'), tr_error(exc))
            return
        if self._attr_snapshot.source_is_video and self._attr_snapshot.copied_grade is None:
            self.statusBar().showMessage(tr('Copied other attributes only. The source LUT could not be verified.'), 8000)
        else:
            self.statusBar().showMessage(tr('Copied clip attributes (color, effects, transform, motion, audio).'), 5000)
        self._refresh_clip_quick_tools()

    def open_paste_attributes_dialog(self):
        snap = getattr(self, '_attr_snapshot', None)
        if snap is None:
            self.statusBar().showMessage(tr('Copy attributes from a clip first before pasting.'), 5000)
            return
        from .ui_paste_attributes import PasteAttributesDialog
        dialog = PasteAttributesDialog(self, snap, parent=self)
        dialog.exec()

    def paste_clip_attributes(self):
        snap = getattr(self, '_attr_snapshot', None)
        if snap is None or not self.selected_clip_ids:
            return
        from .paste_attributes import build_attribute_updates
        targets = [c for c in self.project.clips if c.id in self.selected_clip_ids]
        try:
            updates = build_attribute_updates(self.project, targets, snap, include_audio=not snap.source_is_video)
        except ValueError as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc))
            return
        if not updates:
            return
        if len(updates) == 1:
            cid, props = next(iter(updates.items()))
            result = self.edit(lambda: self.editor.update_clip(cid, **props))
        else:
            result = self.edit(lambda: self.editor.update_clips_batch(updates))
        if result is not None:
            self.statusBar().showMessage(tr('Pasted selected attributes to {count} clip(s).', count=len(updates)), 5000)

    def detect_scene_cuts_selected_clip(self):
        clip = self.selected_clip()
        if not clip or not self.project.is_video_track(clip.track):
            return
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        expected_rev = self.revision

        def operation(cancel, progress):
            from .scene_detect import detect_clip_scene_cuts
            progress(20)
            res = detect_clip_scene_cuts(project_snapshot, clip_snapshot, cancel=cancel)
            progress(100)
            return res

        def done(result):
            if self.revision != expected_rev:
                return
            if not result.cut_frames:
                self.statusBar().showMessage(tr('No hard scene cuts detected in this clip.'), 6000)
                return
            pieces = self.edit(lambda: self.editor.split_clip_at_frames(clip_snapshot.id, result.cut_frames))
            if pieces:
                self.statusBar().showMessage(
                    tr('Detected {cuts} scene cuts and split clip into {count} shots.',
                       cuts=len(result.cut_frames), count=len(pieces)), 8000)

        self.start_job(tr('Detecting scene cuts…'), operation, done, 'scene_detect')

    def fit_timeline_to_window(self):
        dur = max(1, int(self.project.duration_frames))
        # Timeline reserves 88 px for track headings and 62 px after the end.
        view_w = max(1, self.timeline_scroll.viewport().width() - 150)
        limit = view_w / dur
        minimum = self.zoom_slider.minimum()
        ideal = next((step for step in range(self.zoom_slider.maximum(), minimum - 1, -1)
                      if _timeline_zoom_scale(step) <= limit), minimum)
        self.zoom_slider.setValue(ideal)
        self.timeline_scroll.horizontalScrollBar().setValue(0)

    def clean_unused_media_ui(self):
        removed = self.edit(self.editor.remove_all_unused_media)
        if removed:
            self.statusBar().showMessage(tr('Removed {count} unused media items from the project.', count=removed), 5000)
        elif removed == 0:
            self.statusBar().showMessage(tr('No unused media in this project.'), 4000)

    def apply_audio_fades_selected(self, fade_seconds: float = 0.5):
        targets = [c for c in self.project.clips if c.id in self.selected_clip_ids]
        if not targets:
            c = self.selected_clip()
            if c:
                targets = [c]
        if not targets:
            return
        req_frames = max(0, int(round(float(fade_seconds) * float(self.project.fps))))
        updates = {}
        for c in targets:
            max_fade = max(0, c.duration // 2)
            f = min(req_frames, max_fade)
            updates[c.id] = {'fade_in': f, 'fade_out': f}
        if len(updates) == 1:
            cid, props = next(iter(updates.items()))
            self.edit(lambda: self.editor.update_clip(cid, **props))
        else:
            self.edit(lambda: self.editor.update_clips_batch(updates))

    def insert_freeze_frame_at_playhead(self, duration_seconds: float = 2.0):
        clip = self.selected_clip()
        if not clip or not self.project.is_video_track(clip.track):
            return
        playhead = int(self.timeline.playhead)
        if not clip.start <= playhead < clip.end:
            playhead = clip.start
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        expected_rev = self.revision
        freeze_frames = max(1, int(round(float(duration_seconds) * float(self.project.fps))))

        def operation(cancel, progress):
            from .freeze_frame import generate_freeze_frame_asset
            progress(25)
            asset = generate_freeze_frame_asset(
                project_snapshot, clip_snapshot, playhead,
                duration_seconds=duration_seconds, cancel=cancel,
            )
            progress(100)
            return asset

        def done(asset):
            if self.revision != expected_rev:
                return
            fc = self.edit(lambda: self.editor.insert_freeze_frame_clip(
                clip_snapshot.id, playhead, asset, freeze_frames))
            if fc:
                self.select_clip(fc.id)
                self.statusBar().showMessage(tr('Inserted 2s freeze frame at frame {frame}.', frame=playhead), 6000)

        self.start_job(tr('Creating freeze frame…'), operation, done, 'freeze_frame')

    def reverse_selected_clip(self):
        clip = self.selected_clip()
        if not clip:
            return
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        expected_rev = self.revision

        def operation(cancel, progress):
            from .reverse_clip import generate_reversed_clip_asset
            progress(20)
            asset = generate_reversed_clip_asset(project_snapshot, clip_snapshot, cancel=cancel)
            progress(100)
            return asset

        def done(asset):
            if self.revision != expected_rev:
                return
            self.edit(lambda: self.editor.replace_clip_with_reversed_media(clip_snapshot.id, asset))
            self.statusBar().showMessage(tr('Reversed selected clip.'), 5000)

        self.start_job(tr('Reversing clip…'), operation, done, 'reverse_clip')

    def export_mixed_audio_ui(self, output_path: str | None = None):
        if self.closing or not self._preview_tab_is_current():
            return
        editor, project = self.editor, self.project
        reviewed = editor.revision, self.revision, self._preview_tab_epoch
        if not output_path:
            wav_filter = tr('WAV audio (*.wav)')
            mp3_filter = tr('MP3 audio (*.mp3)')
            output_path, selected_filter = QFileDialog.getSaveFileName(
                self, tr('Export mixed audio'), 'mixdown', f'{wav_filter};;{mp3_filter}',
                selectedFilter=wav_filter, options=QFileDialog.Option.DontConfirmOverwrite,
            )
            # Some native pickers supply the extension and some return the
            # typed basename. A recognized explicit audio suffix takes priority.
            if output_path and Path(output_path).suffix.lower() not in ('.wav', '.mp3'):
                output_path += '.mp3' if selected_filter == mp3_filter else '.wav'
        if not output_path or self.closing:
            return
        if (self.editor is not editor or self.project is not project
                or not self._preview_tab_is_current()
                or reviewed != (editor.revision, self.revision, self._preview_tab_epoch)):
            self.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
            return
        project_snapshot = copy.deepcopy(project)

        def operation(cancel, progress):
            from .audio_export import export_project_audio
            progress(.20)
            res = export_project_audio(project_snapshot, output_path, cancel=cancel)
            progress(1.0)
            return res

        def done(path):
            self.statusBar().showMessage(tr('Exported mixed audio to {path}', path=str(path)), 7000)

        self.start_job(tr('Exporting mixed audio…'), operation, done, 'export_audio')

    def export_timeline_interchange_ui(self, output_path: str | None = None):
        from .timeline_interchange import export_timeline_interchange
        state = self.editor, self.editor.revision
        if not output_path:
            output_path, _ = QFileDialog.getSaveFileName(
                self, tr('Export timeline (FCPXML / EDL)'), 'cutcat_timeline.fcpxml',
                tr('FCPXML / EDL (*.fcpxml *.edl)'), options=QFileDialog.Option.DontConfirmOverwrite
            )
        if not output_path:
            return None
        if self.closing or state != (self.editor, self.editor.revision):
            self.statusBar().showMessage(tr('The project changed. No timeline interchange file was saved.'), 6000)
            return None
        try:
            path = export_timeline_interchange(self.project, output_path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr('Could not export timeline interchange'), tr_error(exc))
            return None
        self.statusBar().showMessage(tr('Exported timeline interchange file to {path}', path=str(path)), 7000)
        return path

    def split_all_unlocked_at_playhead(self):
        frame = self.timeline.playhead
        if not self.editor.split_all_targets(frame):
            self.statusBar().showMessage(tr('No eligible unlocked clips span the playhead.'), 5000)
            return
        created = self.edit(lambda: self.editor.split_all_unlocked_at_frame(frame))
        if created:
            self.statusBar().showMessage(tr('Split {count} unlocked tracks at playhead.', count=len(created)), 5000)

    def ripple_trim_clip(self):
        clip = self.selected_clip() if self.active_selection_type == 'clip' else None
        return clip if clip is not None and not self.project.is_track_edit_locked(clip.track) else None

    def ripple_trim_start_selected(self):
        c = self.ripple_trim_clip()
        if not c or not (c.start < self.timeline.playhead < c.end):
            return
        self.edit(lambda: self.editor.ripple_trim_start_to_playhead(c.id, self.timeline.playhead))

    def ripple_trim_end_selected(self):
        c = self.ripple_trim_clip()
        if not c or not (c.start < self.timeline.playhead < c.end):
            return
        self.edit(lambda: self.editor.ripple_trim_end_to_playhead(c.id, self.timeline.playhead))

    def duplicate_selected_clip(self):
        c = self.selected_clip()
        if not c:
            return
        dup = self.edit(lambda: self.editor.duplicate_clip_ripple(c.id))
        if dup:
            self.select_clip(dup.id)

    def _apply_marquee_selection(self, ids):
        if not ids:
            return
        self.set_selected_clip_ids(tuple(ids), anchor=ids[0])
        self.active_selection_type = 'clip'
        self.timeline.update(); self.refresh_inspector(); self.refresh_clip_effects()

    def open_command_palette(self):
        from .ui_command_palette import CommandPaletteDialog
        dlg = CommandPaletteDialog(self)
        dlg.exec()

    def _update_timecode_label(self, frame: int | None = None):
        if not hasattr(self, 'timecode_label'):
            return
        from .timeline_interchange import frames_to_smpte
        cur = self.timeline.playhead if frame is None else int(frame)
        self.timecode_label.setText(
            f'{frames_to_smpte(cur, self.project.fps)} / {frames_to_smpte(self.project.duration_frames, self.project.fps)}'
        )

    def split_selected_at_markers(self):
        c = self.selected_clip()
        if not c:
            return
        cuts = [m.start_frame for m in self.project.timeline_markers if c.start < m.start_frame < c.end]
        if not cuts:
            return
        pieces = self.edit(lambda: self.editor.split_clip_at_frames(c.id, cuts))
        if pieces:
            self.statusBar().showMessage(tr('Split clip into {count} segments at timeline markers.', count=len(pieces)), 6000)

    def apply_motion_preset(self, preset: str):
        from .clip_motion import ClipMotionKeyframe
        targets = [c for c in self.project.clips if c.id in self.selected_clip_ids and self.project.is_video_track(c.track)]
        if not targets:
            c = self.selected_clip()
            if c and self.project.is_video_track(c.track):
                targets = [c]
        if not targets:
            return
        pan_px = round(self.project.width * 0.05, 1)
        updates = {}
        for c in targets:
            end_f = max(1, c.duration - 1)
            if preset == 'clear':
                keys = []
            elif preset == 'beat_punch':
                punch_end = min(10, end_f)
                keys = [
                    ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.22, opacity=1.0, interpolation='ease_out'),
                    ClipMotionKeyframe(frame=punch_end, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='hold'),
                ]
            elif preset == 'camera_shake':
                step = max(1, min(2, end_f // 5))
                amp = round(self.project.width * 0.015, 1)
                raw_pts = [
                    (0, amp, -amp * 0.7, 1.08),
                    (step, -amp * 0.85, amp * 0.6, 1.07),
                    (step * 2, amp * 0.6, amp * 0.4, 1.05),
                    (step * 3, -amp * 0.35, -amp * 0.3, 1.03),
                    (step * 4, amp * 0.15, 0.0, 1.01),
                    (min(end_f, step * 5), 0.0, 0.0, 1.0),
                ]
                seen_f = set()
                keys = []
                for f_idx, sx, sy, sc in raw_pts:
                    f_clamped = min(end_f, f_idx)
                    if f_clamped not in seen_f:
                        seen_f.add(f_clamped)
                        keys.append(ClipMotionKeyframe(frame=f_clamped, x=sx, y=sy, scale=sc, opacity=1.0, interpolation='ease_out'))
            elif preset == 'breathing':
                mid_f = max(1, end_f // 2)
                keys = [
                    ClipMotionKeyframe(frame=0, scale=1.0, interpolation='ease_in_out'),
                    ClipMotionKeyframe(frame=mid_f, scale=1.06, interpolation='ease_in_out'),
                ]
                if end_f > mid_f:
                    keys.append(ClipMotionKeyframe(frame=end_f, scale=1.02, interpolation='hold'))
            elif preset == 'zoom_in':
                keys = [
                    ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='ease_in_out'),
                    ClipMotionKeyframe(frame=end_f, x=0.0, y=0.0, scale=1.15, opacity=1.0, interpolation='hold'),
                ]
            elif preset == 'zoom_out':
                keys = [
                    ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.15, opacity=1.0, interpolation='ease_in_out'),
                    ClipMotionKeyframe(frame=end_f, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='hold'),
                ]
            elif preset == 'pan_right':
                keys = [
                    ClipMotionKeyframe(frame=0, x=-pan_px, y=0.0, scale=1.12, opacity=1.0, interpolation='ease_in_out'),
                    ClipMotionKeyframe(frame=end_f, x=pan_px, y=0.0, scale=1.12, opacity=1.0, interpolation='hold'),
                ]
            elif preset == 'fade_in_out':
                fade = min(12, max(1, end_f // 3))
                if end_f > fade * 2:
                    keys = [
                        ClipMotionKeyframe(frame=0, opacity=0.0, interpolation='ease_out'),
                        ClipMotionKeyframe(frame=fade, opacity=1.0, interpolation='hold'),
                        ClipMotionKeyframe(frame=end_f - fade, opacity=1.0, interpolation='ease_in'),
                        ClipMotionKeyframe(frame=end_f, opacity=0.0, interpolation='hold'),
                    ]
                else:
                    keys = [
                        ClipMotionKeyframe(frame=0, opacity=0.0, interpolation='ease_out'),
                        ClipMotionKeyframe(frame=end_f, opacity=1.0, interpolation='hold'),
                    ]
            else:
                return
            updates[c.id] = {'motion_keyframes': keys}
        if len(updates) == 1:
            cid, props = next(iter(updates.items()))
            self.edit(lambda: self.editor.update_clip(cid, **props))
        else:
            self.edit(lambda: self.editor.update_clips_batch(updates))

    def export_current_frame_png(self, output_path: str | None = None):
        if self.closing or not self._preview_tab_is_current() or getattr(self, 'export_still_job', None):
            return None
        editor, project = self.editor, self.project
        reviewed = editor.revision, self.revision, self._preview_tab_epoch
        # Freeze the requested playhead before opening the file picker. A
        # playback tick or stale monitor pixels cannot change this target.
        frame = self.timeline.playhead
        if not output_path:
            output_path, _ = QFileDialog.getSaveFileName(
                self, tr('Export current frame (PNG)'), f'frame_{frame}.png', tr('PNG image (*.png)'),
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
        if not output_path or self.closing:
            return None
        if (self.editor is not editor or self.project is not project or not self._preview_tab_is_current()
                or reviewed != (editor.revision, self.revision, self._preview_tab_epoch)):
            self.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
            return None
        requested = Path(output_path)
        if requested.suffix.lower() != '.png':
            requested = requested.with_name(requested.name + '.png')
        snapshot = copy.deepcopy(project)

        def operation(cancel, progress):
            from .final_frame_preview import capture_final_frame_preview
            out = requested.parent.resolve(strict=True) / requested.name
            collision = 'This editor does not overwrite exports or source files. Choose a new filename.'
            try:
                out.lstat()
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(collision)
            still = capture_final_frame_preview(snapshot, frame, cancel=cancel)
            img = QImage(still.rgb_bytes, still.width, still.height, still.width * 3,
                         QImage.Format.Format_RGB888)
            with tempfile.TemporaryDirectory(prefix='.cutcat-still-', dir=out.parent,
                                             ignore_cleanup_errors=True) as directory:
                staged = Path(directory) / 'complete.png'
                if not img.save(str(staged), 'PNG'):
                    raise OSError('Could not save frame PNG.')
                cancel.begin_publication()
                try:
                    if os.name == 'nt':
                        os.rename(staged, out)
                    else:
                        os.link(staged, out, follow_symlinks=False)
                except FileExistsError as exc:
                    raise FileExistsError(collision) from exc
            return out

        def done(path):
            self.statusBar().showMessage(tr('Saved frame PNG to {path}', path=str(path)), 6000)

        return self.start_job(tr('Export current frame (PNG)'), operation, done, 'export_still')

    def toggle_selected_clip_mute(self):
        c = self.selected_clip()
        if not c:
            return
        self.edit(lambda: self.editor.update_clip(c.id, muted=not self.project.clip_manually_muted(c)))

    def detect_beats_for_selected_clip(self):
        clip = self.selected_clip()
        if not clip:
            return
        media = next((m for m in self.project.media if m.id == clip.media_id), None)
        if media is None or not media.has_audio or not clip.source_audio_enabled:
            self.statusBar().showMessage(tr('Selected clip has no audio stream for beat detection.'), 6000)
            return
        project_snapshot = copy.deepcopy(self.project)
        clip_snapshot = copy.deepcopy(clip)
        expected_editor = self.editor
        expected_rev = self.revision
        owner_id = clip.id

        def operation(cancel, progress):
            from .audio_beat import detect_clip_beats
            progress(.20)
            res = detect_clip_beats(project_snapshot, clip_snapshot, cancel=cancel)
            progress(1.0)
            return res

        def done(result):
            if self.editor is not expected_editor or self.revision != expected_rev:
                return
            if not result.beat_frames:
                self.statusBar().showMessage(tr('No distinct beats detected in the selected clip.'), 6000)
                return
            added = self.edit(lambda: self.editor.add_beat_markers(
                result.beat_frames, result.bpm, clip_start=clip_snapshot.start,
                clip_end=clip_snapshot.end, soundtrack_clip_id=owner_id))
            if not added:
                return
            self.statusBar().showMessage(
                tr('Detected {count} beats (~{bpm} BPM) and added timeline beat markers.',
                   count=len(added), bpm=int(round(result.bpm))), 8000)

        self.start_job(tr('Detecting music beats…'), operation, done, 'beat_detect')

    def clear_beat_markers(self):
        removed = self.edit(lambda: self.editor.clear_beat_markers())
        if removed:
            self.statusBar().showMessage(tr('Cleared {count} beat markers.', count=removed), 5000)

    def open_beat_amv_studio(self):
        from .ui_beat_amv import AMVBeatSyncDialog
        dialog = AMVBeatSyncDialog(self, parent=self)
        dialog.exec()

    def build_language_switch(self):
        self.language_choice = QComboBox()
        self.language_choice.setObjectName('uiLanguage')
        self.language_choice.setProperty('fixedHeaderCombo', True)
        self.language_choice.setProperty('compactTopBar', True)
        self.language_choice.setFixedWidth(90)
        self.language_choice.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self.language_choice.setAccessibleName(tr('Language'))
        self.language_choice.addItem('简体中文', 'zh-CN')
        self.language_choice.addItem('English', 'en')
        self.language_choice.setCurrentIndex(self.language_choice.findData(get_locale()))
        self.language_choice.currentIndexChanged.connect(
            lambda _: self.set_ui_language(self.language_choice.currentData()))
        return self.language_choice

    @property
    def ui_language(self):
        return get_locale()

    def set_ui_language(self, language, *, persist=True):
        set_locale(language)
        if not persist:
            return
        self.workspace_settings.setValue('language', get_locale())
        self.workspace_settings.sync()
        from PySide6.QtCore import QSettings
        if self.workspace_settings.status() != QSettings.Status.NoError:
            self.statusBar().showMessage(tr('Language changed for this session; the preference could not be saved.'), 10000)

    def _retranslate_core(self, *_):
        # Never call refresh(): it replaces list contents and resets staged edits.
        self.retranslate_media_browser()
        self.retranslate_clip_group_notice()
        self.refresh_linked_av_controls()
        self.refresh_track_lock_controls()
        self.language_choice.blockSignals(True)
        self.language_choice.setCurrentIndex(self.language_choice.findData(get_locale()))
        self.language_choice.blockSignals(False)
        _update_brand_label(self.brand_label)
        QApplication.instance().setApplicationDisplayName(display_name())
        if self.source_viewer_dialog is not None:
            self.source_viewer_dialog.check_current()
        if self.audio_analysis_dialog is not None:
            self.audio_analysis_dialog.check_current()
        if self.master_gain_dialog is not None:
            self.master_gain_dialog.check_current()
        if self.ripple_delete_dialog is not None:
            self.ripple_delete_dialog.check_current()
        if self.gap_close_dialog is not None:
            self.gap_close_dialog.check_current()
        title = self.project_path.name if self.project_path else self.project.name
        self.setWindowTitle(f'{"● " if self.dirty else ""}{title} — {display_name()}')
        if hasattr(self, 'movie_engine_choice'):
            for index, (_, label) in enumerate(MOVIE_ENGINES):
                self.movie_engine_choice.setItemText(index, tr(label))
            self.movie_engine_choice.setToolTip(tr('Choose the editing mode for both movie buttons.'))
        if hasattr(self, 'sentence_movie_button'):
            self.sentence_movie_button.setText(tr(ONE_SENTENCE))
        if hasattr(self, 'quick_movie_button'):
            self.quick_movie_button.setText(tr(ONE_CLICK))
            self.quick_movie_button.setToolTip(tr('Use selected videos (or all imported videos) to build an editable movie draft; AI models decide optimal duration automatically.'))
            refresh_rhythm_hint(self)
        self.refresh_workspace_notice()
        self._retranslate_clip_identity_headers()
        self.refresh_timeline_markers()
        if getattr(self, 'range_preview_dialog', None) is not None:
            self.range_preview_dialog.check_current()
        self.timeline.sticker_names = {self.sticker_choice.itemData(i): self.sticker_choice.itemText(i) for i in range(self.sticker_choice.count())}
        self.timeline.update()
        self.scopes.update()
        self.curve_editor.update()

    def _retranslate_clip_identity_headers(self):
        if not hasattr(self, 'clip_name'):
            return
        c = self.selected_clip()
        if len(self.selected_clip_ids) > 1:
            if self.can_reattach_source_audio():
                text = tr('Selected pair · Edit → Reattach source audio…\nPreview explicitly before deleting the selected audio clip.')
            else:
                grouped = any(clip_group(self.project, cid) for cid in self.selected_clip_ids)
                text = tr(
                    'Selected {count} clips · Grouped\nUngroup to edit separately' if grouped
                    else 'Selected {count} clips · Move and delete only',
                    count=len(self.selected_clip_ids),
                )
        elif c is not None:
            m = next((item for item in self.project.media if item.id == c.media_id), None)
            text = (
                tr('{name}\nInput: {space}', name=m.name, space=m.color_space or tr('unknown; assumed Rec.709'))
                if m is not None else tr('Select a clip')
            )
        else:
            text = tr('Select a clip')
        self.clip_name.setText(text)
        for lbl_name in ('audio_clip_name', 'color_clip_name', 'mask_clip_name'):
            lbl = getattr(self, lbl_name, None)
            if lbl is not None:
                lbl_text = ' · '.join(p.strip() for p in text.splitlines() if p.strip()) if lbl_name in ('color_clip_name', 'mask_clip_name') else text
                lbl.setText(lbl_text)

    def _build_inspector(self):
        from PySide6.QtCore import QObject
        class _InspectorTabProxy(QObject):
            """Compatibility proxy routing legacy inspector_tabs (0=Edit, 1=Color, 2=Mask) to flat Studio 2.2 side_tabs."""
            currentChanged = Signal(int)

            def __init__(self, owner, pages):
                super().__init__(owner)
                self._owner = owner
                self._pages = tuple(pages)  # (editing_widget, grade_widget, mask_key_panel)
                self._side_tabs = None
                self._panels = ()
                self._last_index = 1

            def bind_side_tabs(self, side_tabs, panels):
                self._side_tabs = side_tabs
                self._panels = tuple(panels)
                side_tabs.currentChanged.connect(self._on_side_tab_changed)

            def _on_side_tab_changed(self, _idx: int):
                cur = self._side_tabs.currentWidget() if self._side_tabs is not None else None
                if cur in self._panels:
                    idx = self._panels.index(cur)
                    self._last_index = idx
                    self.currentChanged.emit(idx)

            def count(self) -> int:
                return len(self._pages)

            def currentIndex(self) -> int:
                if self._side_tabs is not None and self._panels:
                    cur = self._side_tabs.currentWidget()
                    if cur in self._panels:
                        return self._panels.index(cur)
                return self._last_index

            def setCurrentIndex(self, index: int) -> None:
                if 0 <= index < len(self._pages):
                    self._last_index = index
                    if self._side_tabs is not None and index < len(self._panels):
                        self._side_tabs.setCurrentWidget(self._panels[index])
                    self.currentChanged.emit(index)

            def widget(self, index: int):
                return self._pages[index] if 0 <= index < len(self._pages) else None

            def currentWidget(self):
                return self.widget(self.currentIndex())

            def indexOf(self, widget) -> int:
                if widget in self._pages:
                    return self._pages.index(widget)
                if widget in self._panels:
                    return self._panels.index(widget)
                return -1

            def setTabEnabled(self, index: int, enabled: bool) -> None:
                if self._side_tabs is not None and 0 <= index < len(self._panels):
                    sidx = self._side_tabs.indexOf(self._panels[index])
                    if sidx >= 0:
                        self._side_tabs.setTabEnabled(sidx, enabled)

            def isTabEnabled(self, index: int) -> bool:
                if self._side_tabs is not None and 0 <= index < len(self._panels):
                    sidx = self._side_tabs.indexOf(self._panels[index])
                    if sidx >= 0:
                        return self._side_tabs.isTabEnabled(sidx)
                return True

            def tabText(self, index: int) -> str:
                if self._side_tabs is not None and 0 <= index < len(self._panels):
                    sidx = self._side_tabs.indexOf(self._panels[index])
                    if sidx >= 0:
                        return self._side_tabs.tabText(sidx)
                return ''

            def tabBar(self):
                return self._side_tabs.tabBar() if self._side_tabs is not None else None

        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumWidth(275)
        scroll.setObjectName('pictureEditPanel')
        content = QWidget(); layout = QVBoxLayout(content); layout.setContentsMargins(8, 6, 8, 6); layout.setSpacing(6); scroll.setWidget(content)
        self._hidden_notes_holder = QWidget(content); self._hidden_notes_holder.hide()
        clip_header_row = QHBoxLayout(); clip_header_row.setContentsMargins(0, 0, 0, 0); clip_header_row.setSpacing(6)
        self.clip_name = QLabel(tr('Select a timeline clip')); self.clip_name.setObjectName('clipIdentityCard'); self.clip_name.setWordWrap(True)
        self.clip_name.setMinimumWidth(0)
        self.clip_name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        clip_header_row.addWidget(self.clip_name, 1)
        layout.addLayout(clip_header_row)
        self.inspector_audio_status = plain_label('')
        self.inspector_audio_status.setStyleSheet('color: #eccb86;')
        self.inspector_audio_status.hide()
        layout.addWidget(self.inspector_audio_status)
        self.clip_quick_tools = AssetGallery('clipQuickTools', action=True, min_cell_w=66, max_rows=2, max_cols=4)
        self.clip_quick_tools.setAccessibleName(tr('Clip quick tools'))
        self._populate_clip_quick_tools()
        self.clip_quick_tools.actionTriggered.connect(self._trigger_clip_quick_tool)
        locale_events.changed.connect(self._populate_clip_quick_tools)
        layout.addWidget(self.clip_quick_tools)
        self.track_lock_note = TrackLockNote(); self.track_lock_note.setWordWrap(True)
        self.track_lock_note.setStyleSheet('color: #f0c97d;')
        layout.addWidget(self.track_lock_note)
        self.linked_av_note = plain_label(''); layout.addWidget(self.linked_av_note)
        self.linked_video_button = self._button(tr('Inspect linked video · V'), lambda: self.select_linked_role('video')); layout.addWidget(self.linked_video_button)
        self.linked_audio_button = self._button(tr('Inspect linked audio · A'), lambda: self.select_linked_role('audio')); layout.addWidget(self.linked_audio_button)
        self.linked_slip_button = self._button(tr('Joint source slip…'), lambda: self.open_linked_av_slip()); layout.addWidget(self.linked_slip_button)
        timing = QGroupBox(tr('Timing · project frames')); form = QFormLayout(timing)
        timing_tip = tr('Changing source in or duration chooses a new source endpoint at the current playback speed. Moving only preserves the exact source range.')
        timing.setToolTip(timing_tip)
        self.start_spin = QSpinBox(); self.start_spin.setRange(0, 100_000_000)
        self.in_spin = ExactSourcePositionEdit()
        self.in_spin.setToolTip(tr('Exact source position in project-frame units. Decimals and fractions are accepted.') + '\n' + timing_tip)
        self.duration_spin = QSpinBox(); self.duration_spin.setRange(1, 100_000_000)
        form.addRow(tr('Timeline start'), self.start_spin); form.addRow(tr('Source in'), self.in_spin); form.addRow(tr('Duration'), self.duration_spin)
        self.source_range_note = QLabel(); self.source_range_note.setWordWrap(True); self.source_range_note.setStyleSheet('color: #8c88a8; font-size: 8.5pt;'); form.addRow(self.source_range_note)
        timing_note = QLabel(timing_tip, self._hidden_notes_holder); timing_note.setWordWrap(True); timing_note.hide()
        self.apply_timing_button = self._button(tr('Apply timing'), self.apply_timing); self.apply_timing_button.setToolTip(timing_tip); form.addRow(self.apply_timing_button)

        # Quick Speed controls right inside Timing card
        speed_tip = tr('Exact constant playback speed, from 1/4× to 4×. Apply explicitly; source selection is preserved. Rubber Band preserves audio pitch; at slow speeds, brief sounds may shift or soften. Build preview to check the result.')
        speed_anchor_text = tr('No ripple: other clips are not moved; an overlap is rejected. Existing captions, stickers and other voice clips keep their timeline positions. Playback speed is separate from voice synthesis speed.')
        self.speed_edit = QLineEdit('1'); self.speed_edit.setPlaceholderText(tr('0.25–4 · decimal or fraction'))
        self.speed_edit.setToolTip(speed_tip + '\n' + speed_anchor_text)
        form.addRow(tr('Playback speed · ×'), self.speed_edit)
        speed_preset_row = QHBoxLayout(); speed_preset_row.setSpacing(3); speed_preset_row.setContentsMargins(0, 0, 0, 0)
        self.speed_preset_buttons = {}
        for label, rate_str in (('0.5×', '0.5'), ('1×', '1'), ('1.5×', '1.5'), ('2×', '2')):
            btn = self._button(label, lambda _=False, r=rate_str: self._apply_speed_preset(r))
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setToolTip(speed_tip)
            speed_preset_row.addWidget(btn, 1)
            self.speed_preset_buttons[rate_str] = btn
        form.addRow(speed_preset_row)
        self.speed_duration_note = QLabel(); self.speed_duration_note.setWordWrap(True); self.speed_duration_note.setStyleSheet('color: #8c88a8; font-size: 8.5pt;'); form.addRow(self.speed_duration_note)
        speed_actions = QHBoxLayout(); speed_actions.setSpacing(4); speed_actions.setContentsMargins(0, 0, 0, 0)
        self.apply_speed_button = self._button(tr('Apply speed'), self.apply_speed)
        self.apply_speed_button.setMinimumWidth(0); self.apply_speed_button.setStyleSheet('padding: 4px 6px;')
        self.apply_speed_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.apply_speed_button.setToolTip(speed_anchor_text)
        self.speed_ramp_button = self._button(tr('Speed Ramp Curve…'), self.open_speed_ramp_dialog, True)
        self.speed_ramp_button.setMinimumWidth(0); self.speed_ramp_button.setStyleSheet('padding: 4px 6px;')
        self.speed_ramp_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.speed_ramp_button.setToolTip(tr('Apply a smooth multi-stage speed curve (Hero Moment, Bullet Time, Montage Beat, or custom curve) with synced audio and single Undo.'))
        speed_actions.addWidget(self.apply_speed_button, 1); speed_actions.addWidget(self.speed_ramp_button, 1)
        form.addRow(speed_actions)

        # Inline 1-click Speed Ramp quick-preset strip (2 compact rows so EN/ZH labels never clip at 1366px/HiDPI)
        ramp_quick_grid = QtWidgets.QGridLayout(); ramp_quick_grid.setSpacing(3); ramp_quick_grid.setContentsMargins(0, 0, 0, 0)
        self.speed_ramp_quick_buttons = {}
        for idx, (rkey, rlabel) in enumerate((
            ('hero_moment', 'Hero'),
            ('bullet_time', 'Bullet'),
            ('montage_jump', 'Flash'),
            ('ramp_up', 'Ramp In'),
            ('ramp_down', 'Ramp Out'),
        )):
            rbtn = self._button(tr(rlabel), lambda _=False, k=rkey: self._apply_quick_speed_ramp(k))
            rbtn.setObjectName('soundCatChip')
            rbtn.setMinimumWidth(0)
            rbtn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            rbtn.setToolTip(tr('One-click Speed Ramp preset "{name}" (single Undo)', name=tr(rlabel)))
            if idx < 3:
                ramp_quick_grid.addWidget(rbtn, 0, idx * 2, 1, 2)
            else:
                ramp_quick_grid.addWidget(rbtn, 1, (idx - 3) * 3, 1, 3)
            self.speed_ramp_quick_buttons[rkey] = rbtn
        form.addRow(ramp_quick_grid)

        # Frame interpolation (补帧): Off | Frame Blend | Optical Flow
        interp_tip = tr('Synthesize intermediate frames for smoother slow-motion or high-FPS output via FFmpeg minterpolate.')
        interp_row = QHBoxLayout(); interp_row.setSpacing(3); interp_row.setContentsMargins(0, 0, 0, 0)
        self.interp_buttons = {}
        for mode_key, label_text, tip_text in (
            ('none', 'Off', 'Use standard frame sampling without frame interpolation.'),
            ('blend', 'Frame Blend', 'Fast smooth frame blending between adjacent frames.'),
            ('optical_flow', 'Optical Flow', 'Motion-compensated optical flow frame synthesis for silky slow-motion.'),
        ):
            btn = self._button(tr(label_text), lambda _=False, m=mode_key: self.apply_frame_interpolation(m))
            btn.setObjectName('soundCatChip')
            btn.setCheckable(True)
            btn.setChecked(mode_key == 'none')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setToolTip(tr(tip_text))
            interp_row.addWidget(btn, 1)
            self.interp_buttons[mode_key] = btn
        interp_label = QLabel(tr('Frame interpolation'))
        interp_label.setToolTip(interp_tip)
        form.addRow(interp_label)
        form.addRow(interp_row)

        # Shutter-Angle Motion Blur: Off | 90° | 180° | 360°
        mb_tip = tr('Cinematic shutter-angle temporal motion blur (0° off, 180° cinema standard, 360° heavy motion trail).')
        mb_row = QHBoxLayout(); mb_row.setSpacing(3); mb_row.setContentsMargins(0, 0, 0, 0)
        self.motion_blur_buttons = {}
        for angle_val, lbl_txt in ((0.0, 'Off'), (90.0, '90°'), (180.0, '180°'), (360.0, '360°')):
            mbtn = self._button(tr(lbl_txt) if angle_val == 0.0 else lbl_txt,
                                lambda _=False, a=angle_val: self.apply_motion_blur_shutter(a))
            mbtn.setObjectName('soundCatChip')
            mbtn.setCheckable(True)
            mbtn.setChecked(angle_val == 0.0)
            mbtn.setMinimumWidth(0)
            mbtn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            mbtn.setToolTip(mb_tip)
            mb_row.addWidget(mbtn, 1)
            self.motion_blur_buttons[angle_val] = mbtn
        mb_label = QLabel(tr('Motion blur'))
        mb_label.setToolTip(mb_tip)
        form.addRow(mb_label)
        form.addRow(mb_row)

        self.speed_anchor_note = QLabel(speed_anchor_text, self._hidden_notes_holder); self.speed_anchor_note.setWordWrap(True); self.speed_anchor_note.hide()
        self.speed_edit.textChanged.connect(self.refresh_speed_duration)
        locale_events.changed.connect(self.refresh_speed_duration)

        # Collapsible source slip (hover for full explanation; zero vertical clutter by default)
        slip_tip = tr('Absolute source position in project frames, not an offset. Slip keeps the exact selected source span, including a partial final frame.')
        slip_anchor_text = tr('Slip changes only the selected source content. Timeline start, duration, speed and fades stay unchanged. Captions, stickers and separate audio clips do not follow the source.')
        self.slip_toggle = QCheckBox(tr('Advanced · source slip'))
        self.slip_toggle.setToolTip(slip_tip + '\n' + slip_anchor_text)
        form.addRow(self.slip_toggle)
        self.slip_panel = QWidget(); slip_form = QFormLayout(self.slip_panel); slip_form.setContentsMargins(0, 0, 0, 0)
        self.slip_source_edit = ExactSourcePositionEdit()
        self.slip_source_edit.setToolTip(slip_tip + '\n' + slip_anchor_text)
        slip_form.addRow(tr('Slip source in'), self.slip_source_edit)
        self.slip_range_note = QLabel(); self.slip_range_note.setWordWrap(True); self.slip_range_note.setStyleSheet('color: #8c88a8; font-size: 8.5pt;'); slip_form.addRow(self.slip_range_note)
        self.apply_slip_button = self._button(tr('Apply source slip'), self.apply_slip); self.apply_slip_button.setToolTip(slip_anchor_text); slip_form.addRow(self.apply_slip_button)
        self.slip_anchor_note = QLabel(slip_anchor_text, self._hidden_notes_holder); self.slip_anchor_note.setWordWrap(True); self.slip_anchor_note.hide()
        self.slip_panel.hide()
        self.slip_toggle.toggled.connect(self.slip_panel.setVisible)
        form.addRow(self.slip_panel)
        self.slip_source_edit.textChanged.connect(self.refresh_slip_range)
        locale_events.changed.connect(self.refresh_slip_range)

        editing = QWidget(); edit_layout = QVBoxLayout(editing)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        from .ui_inline_creative_panels import InlineCanvasBackgroundCard, InlineClipAnimationCard
        from .ui_curve_graph_editors import InlineBezierGraphCard, InlineSpeedRampCurveCard
        self.inline_canvas_bg_card = InlineCanvasBackgroundCard(self)
        self.inline_clip_anim_card = InlineClipAnimationCard(self)
        self.inline_speed_ramp_card = InlineSpeedRampCurveCard(self)
        self.inline_bezier_graph_card = InlineBezierGraphCard(self)
        edit_layout.addWidget(self.inline_canvas_bg_card)
        edit_layout.addWidget(self.inline_clip_anim_card)
        edit_layout.addWidget(self.inline_speed_ramp_card)
        edit_layout.addWidget(self.inline_bezier_graph_card)
        edit_layout.addWidget(timing)
        edit_layout.addWidget(self.build_transform_controls())
        edit_layout.addWidget(self.build_stabilization_controls())
        edit_layout.addWidget(self.build_restoration_controls())
        ripple = QGroupBox(tr('Current-track ripple delete')); ripple_layout = QVBoxLayout(ripple)
        ripple_tip = tr('Deletes this clip and shifts later clips on this track left by its duration. Other tracks, captions and stickers stay fixed. Ordinary Delete keeps the gap.')
        ripple.setToolTip(ripple_tip)
        self.ripple_note = QLabel(ripple_tip, self._hidden_notes_holder)
        self.ripple_note.setWordWrap(True); self.ripple_note.hide()
        self.ripple_delete_button = self._button(tr('Ripple delete · this track'), self.ripple_delete_selected)
        self.ripple_delete_button.setToolTip(ripple_tip)
        ripple_layout.addWidget(self.ripple_delete_button)
        self.ripple_participants_button = self._button(tr('Ripple delete · choose participants…'),
                                                      lambda: open_ripple_delete(self))
        self.ripple_participants_button.setToolTip(ripple_tip)
        ripple_layout.addWidget(self.ripple_participants_button); edit_layout.addWidget(ripple)
        roll = QGroupBox(tr('Roll adjacent cut')); self.roll_group = roll; roll_form = QFormLayout(roll)
        roll_tip = tr('Only these two clips change. Their combined span stays fixed; attached source audio follows. Captions, stickers and separate audio do not move. Existing fades are preserved; edits that cannot fit them are rejected.')
        roll.setToolTip(roll_tip)
        self.roll_cut_spin = QSpinBox(); self.roll_cut_spin.setRange(0, 2_147_483_647)
        self.roll_cut_spin.setToolTip(tr('Absolute timeline frame for the selected clip’s outgoing cut, not an offset. Only a touching right clip on the same track can roll.') + '\n' + roll_tip)
        roll_form.addRow(tr('New cut · timeline frame'), self.roll_cut_spin)
        self.roll_range_note = plain_label(''); self.roll_range_note.setStyleSheet('color: #8c88a8; font-size: 8.5pt;'); roll_form.addRow(self.roll_range_note)
        self.apply_roll_button = self._button(tr('Apply roll edit'), self.apply_roll); self.apply_roll_button.setToolTip(roll_tip); roll_form.addRow(self.apply_roll_button)
        self.cancel_roll_button = self._button(tr('Cancel roll draft'), self.cancel_roll_draft)
        self.cancel_roll_button.hide(); roll_form.addRow(self.cancel_roll_button)
        self.roll_anchor_note = QLabel(roll_tip, self._hidden_notes_holder)
        self.roll_anchor_note.setWordWrap(True); self.roll_anchor_note.hide()
        self.roll_cut_spin.valueChanged.connect(self.refresh_roll_range)
        locale_events.changed.connect(self.refresh_roll_range)
        edit_layout.addWidget(roll)
        edit_layout.addStretch()
        layout.addWidget(editing)

        # Studio 2.2 Dedicated Flat Color Tab (Screen A & Screen D Display 1)
        color_scroll = QScrollArea(); color_scroll.setWidgetResizable(True); color_scroll.setMinimumWidth(275)
        color_scroll.setObjectName('colorInspectorPanel')
        grade = QWidget(); colorlayout = QVBoxLayout(grade); colorlayout.setContentsMargins(8, 6, 8, 6); colorlayout.setSpacing(6)
        color_scroll.setWidget(grade)
        self.color_panel = color_scroll

        color_hdr = QHBoxLayout(); color_hdr.setContentsMargins(0, 0, 0, 0); color_hdr.setSpacing(6)
        self.color_clip_name = QLabel(tr('Select a timeline clip'))
        self.color_clip_name.setObjectName('clipIdentityCard')
        self.color_clip_name.setWordWrap(True)
        self.color_clip_name.setMinimumWidth(0)
        self.color_clip_name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        color_hdr.addWidget(self.color_clip_name, 1)
        self.restoration_shortcut = self._button(tr('Quality restoration'), self.show_restoration_controls)
        self.restoration_shortcut.setObjectName('soundCatChip')
        self.restoration_shortcut.hide()
        color_hdr.addWidget(self.restoration_shortcut, 0, Qt.AlignmentFlag.AlignVCenter)
        colorlayout.addLayout(color_hdr)
        self.grade_enabled = ToggleSwitch(tr('Enable selected clip correction'), switch_on_right=True)
        self.grade_enabled.setMinimumWidth(0)
        self.grade_enabled.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.grade_enabled.setChecked(True)
        self.grade_enabled.toggled.connect(self.apply_grade)
        colorlayout.addWidget(self.grade_enabled)

        self.color_preset_choice = QComboBox()
        self.color_preset_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.color_preset_choice.setMinimumContentsLength(10)
        self.color_preset_choice.addItem(tr('Choose 1-click look preset…'), '')
        for key, (_short, full) in COLOR_LOOK_LABELS.items():
            if key != 'neutral':
                self.color_preset_choice.addItem(tr(full), key)
        self.color_preset_choice.addItem(tr(COLOR_LOOK_LABELS['neutral'][1]), 'neutral')
        self.color_preset_choice.currentIndexChanged.connect(self._apply_color_look_preset)
        self.color_preset_choice.hide()
        colorlayout.addWidget(self.color_preset_choice)

        # Screen A: Clean single row of 4-5 Look preset cards (never sprawling 11 cards in wide Dual-Screen)
        self.color_look_gallery = AssetGallery('colorLookGallery', min_cell_w=64, max_rows=1, max_cols=5)
        self.color_look_gallery.setAccessibleName(tr('Color look presets'))
        self._populate_color_look_gallery()
        self.color_look_gallery.itemClicked.connect(self._on_color_look_activated)
        self.color_look_gallery.itemActivated.connect(self._on_color_look_activated)
        self.color_look_gallery.addRequested.connect(self._on_color_look_add)
        locale_events.changed.connect(self._populate_color_look_gallery)
        colorlayout.addWidget(self.color_look_gallery)

        self._color_actions_row = QWidget()
        color_actions = QHBoxLayout(self._color_actions_row)
        color_actions.setSpacing(6)
        color_actions.setContentsMargins(0, 0, 0, 0)
        self.auto_balance_button = self._button(tr('Auto Balance'), self.auto_balance_selected_clip)
        self.auto_balance_button.setMinimumWidth(0); self.auto_balance_button.setStyleSheet('padding: 4px 8px;')
        self.shot_match_button = self._button(tr('Shot Match'), self.shot_match_to_reference)
        self.shot_match_button.setMinimumWidth(0); self.shot_match_button.setStyleSheet('padding: 4px 8px;')
        self.shot_match_button.setToolTip(tr('Match current clip exposure, contrast, saturation & color balance to the captured Reference Still.'))
        for button in (self.auto_balance_button, self.shot_match_button):
            button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            color_actions.addWidget(button, 1)
        colorlayout.addWidget(self._color_actions_row)

        self.color_lut_drawer_toggle = QCheckBox(tr('LUT & Camera Library'))
        self.color_lut_drawer_toggle.setChecked(False)
        self.color_lut_drawer_toggle.hide()
        self.color_lut_drawer = QWidget()
        lut_drawer_v = QVBoxLayout(self.color_lut_drawer)
        lut_drawer_v.setContentsMargins(0, 0, 0, 0)
        lut_drawer_v.setSpacing(4)
        lut_btn_row = QHBoxLayout(); lut_btn_row.setContentsMargins(0, 0, 0, 0); lut_btn_row.setSpacing(4)
        self.export_lut_quick_button = self._button(tr('Export LUT'), self.export_grade_cube_lut)
        self.export_lut_quick_button.setToolTip(tr('Export grade as .cube LUT…'))
        self.export_lut_quick_button.setMinimumWidth(0); self.export_lut_quick_button.setStyleSheet('padding: 4px 6px;')
        self.import_lut_folder_button = self._button(tr('Import LUT folder'), self.import_lut_folder)
        self.import_lut_folder_button.setToolTip(tr('Scan a local folder and validate every .cube LUT before adding it to the color library.'))
        self.import_lut_folder_button.setMinimumWidth(0); self.import_lut_folder_button.setStyleSheet('padding: 4px 6px;')
        for button in (self.export_lut_quick_button, self.import_lut_folder_button):
            button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            lut_btn_row.addWidget(button, 1)
        lut_drawer_v.addLayout(lut_btn_row)
        self.lut_library_choice = QComboBox()
        self.lut_library_choice.setAccessibleName(tr('Imported LUT library'))
        self.lut_library_choice.addItem(tr('Choose an imported LUT…'), '')
        self.lut_library_choice.currentIndexChanged.connect(self._apply_lut_library_item)
        self._populate_bundled_lut_library()
        self.lut_library_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.lut_library_choice.setMinimumContentsLength(12)
        lut_drawer_v.addWidget(self.lut_library_choice)
        self.camera_lut_button = self._button(tr('Camera LUTs · manufacturer downloads…'), self.camera_lut_dialog)
        self.camera_lut_button.setMinimumWidth(0)
        self.camera_lut_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        lut_drawer_v.addWidget(self.camera_lut_button)
        self.color_lut_drawer.hide()
        self.color_lut_drawer_toggle.toggled.connect(self.color_lut_drawer.setVisible)

        # Dual-Screen Wide Grading Console container (hidden in Standard/Portrait; shows Left Wheels + Right Curves side-by-side in Dual-Screen!)
        self._color_wide_active = False
        self.color_wide_host = QWidget()
        self._color_wide_layout = QHBoxLayout(self.color_wide_host)
        self._color_wide_layout.setContentsMargins(0, 0, 0, 0)
        self._color_wide_layout.setSpacing(10)
        self.color_wide_host.hide()
        colorlayout.addWidget(self.color_wide_host)

        from .ui_color_nodes import ColorNodeStrip
        self.color_node_strip = ColorNodeStrip()
        colorlayout.addWidget(self.color_node_strip)

        pro_color_row = QHBoxLayout(); pro_color_row.setContentsMargins(0, 0, 0, 0); pro_color_row.setSpacing(4)
        self.color_node_graph_button = self._button(tr('Node Graph…'), self.open_color_node_graph_dialog)
        self.color_node_graph_button.setObjectName('soundCatChip')
        self.color_node_graph_button.setMinimumWidth(0)
        self.color_node_graph_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.color_node_graph_button.setToolTip(tr('Open Multi-Node Color Graph Editor (Serial, Parallel, Layer & Outside nodes with per-node Power Windows & 3D LUTs).'))
        self.hdr_master_button = self._button(tr('HDR 10-bit…'), self.open_hdr_master_dialog)
        self.hdr_master_button.setObjectName('soundCatChip')
        self.hdr_master_button.setMinimumWidth(0)
        self.hdr_master_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.hdr_master_button.setToolTip(tr('Open HDR10 / HLG 10-bit BT.2020 Master Export & 0–10,000 Nit Waveform Scope.'))
        pro_color_row.addWidget(self.color_node_graph_button, 1)
        pro_color_row.addWidget(self.hdr_master_button, 1)
        colorlayout.addLayout(pro_color_row)

        pro_color_row2 = QHBoxLayout(); pro_color_row2.setContentsMargins(0, 0, 0, 0); pro_color_row2.setSpacing(4)
        self.lut_gallery_button = self._button(tr('LUT Gallery…'), self.open_lut_gallery_dialog)
        self.lut_gallery_button.setObjectName('soundCatChip')
        self.lut_gallery_button.setMinimumWidth(0)
        self.lut_gallery_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.lut_gallery_button.setToolTip(tr('Browse live frame thumbnails rendered through every bundled and imported .cube 3D LUT.'))
        self.cinema_optics_button = self._button(tr('Cinema Optics…'), self.open_cinema_optics_dialog)
        self.cinema_optics_button.setObjectName('soundCatChip')
        self.cinema_optics_button.setMinimumWidth(0)
        self.cinema_optics_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.cinema_optics_button.setToolTip(tr('Non-destructive 35mm Halation bloom, lens defish distortion correction, chromatic aberration, anamorphic flare & temporal deflicker.'))
        pro_color_row2.addWidget(self.lut_gallery_button, 1)
        pro_color_row2.addWidget(self.cinema_optics_button, 1)
        colorlayout.addLayout(pro_color_row2)

        pro_color_row3 = QHBoxLayout(); pro_color_row3.setContentsMargins(0, 0, 0, 0); pro_color_row3.setSpacing(4)
        self.inline_live_fx_button = self._button(tr('Live FX Stack…'), self.open_live_fx_stack_dialog)
        self.inline_live_fx_button.setObjectName('soundCatChip')
        self.inline_live_fx_button.setMinimumWidth(0)
        self.inline_live_fx_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.inline_live_fx_button.setToolTip(tr('Manage non-destructive real-time FX nodes and keyframes directly on the selected timeline clip.'))
        self.inline_cst_button = self._button(tr('Camera CST…'), lambda: self.open_optics_cst_studio_dialog(1))
        self.inline_cst_button.setObjectName('soundCatChip')
        self.inline_cst_button.setMinimumWidth(0)
        self.inline_cst_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.inline_cst_button.setToolTip(tr('Open Offline Color Space Transform (Camera Log to Rec.709 & 3D LUT Bake).'))
        pro_color_row3.addWidget(self.inline_live_fx_button, 1)
        pro_color_row3.addWidget(self.inline_cst_button, 1)
        self.inline_pro_engine_button = self._button(tr('3D / Roto…'), lambda: self.open_pro_studio_hub_dialog(0))
        self.inline_pro_engine_button.setObjectName('soundCatChip')
        self.inline_pro_engine_button.setMinimumWidth(0)
        self.inline_pro_engine_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.inline_pro_engine_button.setToolTip(tr('Open Pro Engine Studio (3D Camera, Smart Roto Matte, Portrait v4, Live Audio DSP & VST3/OpenFX)'))
        pro_color_row3.addWidget(self.inline_pro_engine_button, 1)
        colorlayout.addLayout(pro_color_row3)

        from .ui_inline_live_fx import InlineLiveFxPanel
        self.inline_live_fx_panel = InlineLiveFxPanel(self)
        colorlayout.addWidget(self.inline_live_fx_panel)

        self.color_tabs = QTabWidget()
        self.color_tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Maximum)
        self.color_node_strip.nodeActivated.connect(
            lambda idx: self.color_tabs.setCurrentIndex(min(idx, self.color_tabs.count() - 1))
        )
        self.color_tabs.currentChanged.connect(
            lambda idx: self.color_node_strip.sync_grade(
                (self.selected_parameter_clip().grade if self.selected_parameter_clip() else None), idx
            )
        )
        colorlayout.addWidget(self.color_tabs)
        basic = QWidget(); self._color_basic_page = basic; colorform = QFormLayout(basic); colorform.setVerticalSpacing(3); self.color_tabs.addTab(basic, tr('Basic'))
        self.grade_spins = {}
        self.grade_sliders = {}
        basic_slider_specs = {
            'linear_exposure': (-4.0, 4.0, 0.0, 0.05, None, '#b99eff',
                                'Rec.709 inverse transfer → multiply linear-light RGB by 2^stops. SDR source, not camera RAW.'),
            'contrast': (0.0, 2.5, 1.0, 0.02, None, '#9c7dff',
                         'Adjust luminance contrast around the Contrast pivot. Double-click slider to reset to 1.00.'),
            'contrast_pivot': (0.0, 1.0, 0.5, 0.01, None, '#7fa8ff',
                               'Encoded Rec.709 RGB after legacy code gain: (value − pivot) × contrast + pivot. Default pivot 0.5 preserves legacy contrast. At Contrast 1, pivot has no effect. Not linear-light or Log contrast.'),
            'saturation': (0.0, 2.5, 1.0, 0.02, ('#555566', '#8b7ae0', '#ff64aa'), '#c580ff',
                           'Adjust color saturation from monochrome (0.00) to vivid (>1.00). Double-click slider to reset to 1.00.'),
            'temperature': (-1.0, 1.0, 0.0, 0.02, ('#3f9cff', '#252438', '#ffa447'), '#ffa447',
                            'Artistic color temperature balance: drag left for cooler blue, right for warmer amber. Double-click slider to reset.'),
            'tint': (-1.0, 1.0, 0.0, 0.02, ('#44d98a', '#252438', '#ec62c4'), '#ec62c4',
                     'Artistic green / magenta tint shift. Double-click slider to reset.'),
            'shadows': (-1.0, 1.0, 0.0, 0.02, None, '#7c8cff',
                        'Lift or deepen dark shadow tones. Double-click slider to reset.'),
            'highlights': (-1.0, 1.0, 0.0, 0.02, None, '#ffd480',
                           'Recover or brighten highlight tones. Double-click slider to reset.'),
        }
        specs = [('linear_exposure', tr('Linear exposure · stops'), -10, 10, .1), ('contrast', tr('Contrast'), 0, 4, .05), ('contrast_pivot', tr('Contrast pivot'), 0, 1, .01), ('saturation', tr('Saturation'), 0, 4, .05), ('temperature', tr('Warm / cool'), -1, 1, .05), ('tint', tr('Green / magenta'), -1, 1, .05), ('shadows', tr('Shadows'), -1, 1, .05), ('highlights', tr('Highlights'), -1, 1, .05)]
        for key, label, lo, hi, step in specs:
            spin = QDoubleSpinBox(); spin.setRange(lo, hi); spin.setSingleStep(step); spin.setDecimals(3 if key == 'contrast_pivot' else 2); spin.setKeyboardTracking(False); spin.valueChanged.connect(self.apply_grade)
            self.grade_spins[key] = spin; colorform.addRow(label, spin)
            slo, shi, sneut, sstep, sgrad, sacc, stip = basic_slider_specs[key]
            spin.setToolTip(tr(stip))
            lbl_widget = colorform.labelForField(spin)
            if lbl_widget is not None:
                lbl_widget.setToolTip(tr(stip))
            slider = ResolveSliderBar(slo, shi, sneut, step=sstep, gradient=sgrad, accent=sacc)
            slider.setToolTip(tr(stip))
            slider.previewed.connect(lambda v, sp=spin: (sp.blockSignals(True), sp.setValue(v), sp.blockSignals(False)))
            slider.committed.connect(lambda v, k=key, sp=spin: (sp.blockSignals(True), sp.setValue(v), sp.blockSignals(False), self.apply_color_field(k, v)))
            self.grade_sliders[key] = slider
            colorform.addRow(slider)
            if key == 'contrast_pivot':
                self.contrast_pivot_note = QLabel(tr('Encoded Rec.709 RGB, not linear light. Pivot has no effect at Contrast 1.'), self._hidden_notes_holder)
                self.contrast_pivot_note.setStyleSheet('color: #7c7896; font-size: 8pt;')
                self.contrast_pivot_note.setWordWrap(True); self.contrast_pivot_note.hide()
        wheels = QWidget(); self._color_wheels_page = wheels; wheel_layout = QVBoxLayout(wheels); wheel_layout.setContentsMargins(0, 4, 0, 2); wheel_layout.setSpacing(6); self.color_tabs.addTab(wheels, tr('Wheels'))
        hint = QLabel(tr('Multi-Group Color Wheels · Primaries (Lift / Gamma / Gain / Offset) + Log (Shadows / Midtones / Highlights) + Color Boost.\nHold Shift while dragging any wheel for 0.2× micro-precision fine tuning.')); hint.setWordWrap(True); self.wheel_formula = hint
        wheels.setToolTip(hint.text())

        # Multi-group switcher: Primaries (2×2) | Log Wheels (2×2) | Precision Zoom (Large Single Wheel)
        grp_row = QHBoxLayout(); grp_row.setSpacing(3); grp_row.setContentsMargins(0, 0, 0, 0)
        self.wheel_group_buttons = {}
        self.wheel_group_stack = AdaptiveStackedWidget()
        for grp_idx, (grp_key, grp_lbl, grp_tip) in enumerate((
            ('primaries', 'Primaries', 'Primary Color Wheels: Lift, Gamma, Gain & Global Offset (2×2 large precision deck).'),
            ('log', 'Log Wheels', 'Log Color Wheels: Shadows, Midtones, Highlights & Color Boost / Midtone Detail.'),
            ('precision', 'Zoom Fine', 'Single giant 210px precision color wheel with Shift fine-tuning and RGB numeric controls.'),
        )):
            gbtn = self._button(tr(grp_lbl), lambda _=False, k=grp_key: self._select_wheel_group(k))
            gbtn.setObjectName('soundCatChip')
            gbtn.setCheckable(True)
            gbtn.setChecked(grp_idx == 0)
            gbtn.setMinimumWidth(0)
            gbtn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            gbtn.setToolTip(tr(grp_tip))
            grp_row.addWidget(gbtn, 1)
            self.wheel_group_buttons[grp_key] = gbtn
        wheel_layout.addLayout(grp_row)

        self.wheel_controls = {}
        wheel_specs = [
            ('lift', 'Lift', -1.0, 1.0, 0.0, 'Lift · black offset'),
            ('gamma', 'Gamma', 0.1, 4.0, 1.0, 'Gamma · midtone exponent'),
            ('gain', 'Gain', 0.0, 4.0, 1.0, 'Gain · linear multiplier'),
            ('offset', 'Offset', -1.0, 1.0, 0.0, 'Offset · uniform RGB shift across all tones'),
            ('log_shadows', 'Log Shadows', -1.0, 1.0, 0.0, 'Log Shadows · tight low-luma shadow color balance'),
            ('log_midtones', 'Log Midtones', -1.0, 1.0, 0.0, 'Log Midtones · smooth mid-luma tonal balance'),
            ('log_highlights', 'Log Highlights', -1.0, 1.0, 0.0, 'Log Highlights · upper-highlight rolloff tint'),
        ]
        for idx, (key, title, lo, hi, neut, _tip) in enumerate(wheel_specs):
            control = WheelControl(tr(title), lo, hi, compact=True, neutral=neut)
            control.committed.connect(lambda values, k=key, i=idx: (self.wheel_choice.setCurrentIndex(i), self.apply_color_field(k, values)))
            self.wheel_controls[key] = control

        # Page 0: Primaries 2×2 Large Deck (Lift / Gamma / Gain / Offset)
        prim_page = QWidget()
        prim_grid = QtWidgets.QGridLayout(prim_page)
        prim_grid.setContentsMargins(0, 2, 0, 2); prim_grid.setSpacing(6)
        prim_grid.addWidget(self.wheel_controls['lift'], 0, 0)
        prim_grid.addWidget(self.wheel_controls['gamma'], 0, 1)
        prim_grid.addWidget(self.wheel_controls['gain'], 1, 0)
        prim_grid.addWidget(self.wheel_controls['offset'], 1, 1)
        self.wheel_group_stack.addWidget(prim_page)

        # Page 1: Log Wheels 2×2 Large Deck (Log Shadows / Midtones / Highlights + Color Boost & Midtone Detail)
        log_page = QWidget()
        log_grid = QtWidgets.QGridLayout(log_page)
        log_grid.setContentsMargins(0, 2, 0, 2); log_grid.setSpacing(6)
        log_grid.addWidget(self.wheel_controls['log_shadows'], 0, 0)
        log_grid.addWidget(self.wheel_controls['log_midtones'], 0, 1)
        log_grid.addWidget(self.wheel_controls['log_highlights'], 1, 0)
        boost_card = QGroupBox(tr('Color Enhancer'))
        boost_card.setMinimumWidth(0)
        boost_card.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        boost_card.setToolTip(tr('Color Boost (smart low-saturation vibrance) & Midtone Detail punch.'))
        boost_v = QVBoxLayout(boost_card); boost_v.setContentsMargins(6, 6, 6, 6); boost_v.setSpacing(6)
        self.wheel_extra_sliders = {}
        self.wheel_extra_labels = {}
        for ex_key, ex_lbl, ex_acc, ex_tip in (
            ('color_boost', 'Color Boost', '#ff79c6', 'Smart vibrance lifting low-saturation areas without oversaturating skin tones.'),
            ('midtone_detail', 'Midtone Detail', '#63d8ff', 'Enhance or soften local midtone contrast depth.'),
        ):
            ex_hdr = QHBoxLayout(); ex_hdr.setContentsMargins(0, 0, 0, 0)
            l_name = QLabel(tr(ex_lbl)); l_name.setToolTip(tr(ex_tip))
            l_name.setMinimumWidth(0)
            l_name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
            l_val = QLabel('0.00'); l_val.setObjectName('sectionHint')
            ex_hdr.addWidget(l_name, 1); ex_hdr.addWidget(l_val)
            boost_v.addLayout(ex_hdr)
            ex_sl = ResolveSliderBar(-1.0, 1.0, 0.0, step=0.02, accent=ex_acc)
            ex_sl.setToolTip(tr(ex_tip))
            ex_sl.previewed.connect(lambda v, lv=l_val: lv.setText(f'{v:+.2f}'))
            ex_sl.committed.connect(lambda v, k=ex_key, lv=l_val: (lv.setText(f'{v:+.2f}'), self.apply_color_field(k, v)))
            boost_v.addWidget(ex_sl)
            self.wheel_extra_sliders[ex_key] = ex_sl
            self.wheel_extra_labels[ex_key] = l_val
        reset_log_btn = self._button(tr('Reset Log & Boost'), self.reset_log_wheels)
        reset_log_btn.setObjectName('soundCatChip')
        reset_log_btn.setMinimumWidth(0)
        reset_log_btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        boost_v.addWidget(reset_log_btn)
        boost_v.addStretch()
        log_grid.addWidget(boost_card, 1, 1)
        self.wheel_group_stack.addWidget(log_page)

        # Page 2: Single Giant 210px Precision Zoom Wheel
        zoom_page = QWidget()
        zoom_v = QVBoxLayout(zoom_page); zoom_v.setContentsMargins(0, 2, 0, 2); zoom_v.setSpacing(6)
        self.precision_wheel_title = QLabel(tr('Lift'))
        self.precision_wheel_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.precision_wheel_title.setWordWrap(True)
        self.precision_wheel_title.setMinimumWidth(0)
        self.precision_wheel_title.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.precision_wheel_title.setStyleSheet('color: #e2dafc; font-weight: 600;')
        zoom_v.addWidget(self.precision_wheel_title)
        self.precision_wheel = ColorWheel(-1.0, 1.0, compact=False, neutral=0.0)
        self.precision_wheel.committed.connect(self._on_precision_wheel_committed)
        self.precision_master = ResolveMasterWheel(-1.0, 1.0, 0.0)
        self.precision_master.committed.connect(self._on_precision_master_committed)
        self.precision_master.resetRequested.connect(self._on_precision_reset)
        zoom_v.addWidget(self.precision_wheel, 0, Qt.AlignmentFlag.AlignHCenter)
        zoom_v.addWidget(self.precision_master)
        zoom_v.addStretch()
        self.wheel_group_stack.addWidget(zoom_page)
        wheel_layout.addWidget(self.wheel_group_stack)

        # Active wheel selector pills (Primary + Log) & RGB fine spinboxes
        self.wheel_choice = QComboBox()
        for _k, _t, _lo, _hi, _n, tip in wheel_specs:
            self.wheel_choice.addItem(tr(tip))
        self.wheel_choice.hide(); wheel_layout.addWidget(self.wheel_choice)
        self.wheel_pills = []
        for row_slice in (wheel_specs[:4], wheel_specs[4:]):
            wheel_pill_row = QHBoxLayout(); wheel_pill_row.setSpacing(3); wheel_pill_row.setContentsMargins(0, 0, 0, 0)
            for key, pill_text, _lo, _hi, _n, pill_tip in row_slice:
                idx = [s[0] for s in wheel_specs].index(key)
                pill = self._button(tr(pill_text), lambda _=False, i=idx: self.wheel_choice.setCurrentIndex(i))
                pill.setObjectName('soundCatChip')
                pill.setCheckable(True)
                pill.setMinimumWidth(0)
                pill.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
                pill.setToolTip(tr(pill_tip))
                wheel_pill_row.addWidget(pill, 1)
                self.wheel_pills.append(pill)
            wheel_layout.addLayout(wheel_pill_row)
        for control in self.wheel_controls.values():
            wheel_layout.addWidget(control.fields_widget)
        self.wheel_choice.currentIndexChanged.connect(self.show_wheel); self.show_wheel(0)

        # Multi-function quick grading bar right inside Wheels tab
        wf_bar = QHBoxLayout(); wf_bar.setSpacing(4); wf_bar.setContentsMargins(0, 2, 0, 0)
        for lbl, cb, tip in (
            ('Auto Balance', self.auto_balance_selected_clip, 'Auto-balance white point, exposure & saturation on this clip'),
            ('Reset Wheels', self.reset_all_wheels, 'Reset Primary + Log wheels and Color Boost in one Undo step'),
        ):
            b = self._button(tr(lbl), cb)
            b.setObjectName('soundCatChip')
            b.setMinimumWidth(0)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            b.setToolTip(tr(tip))
            wf_bar.addWidget(b, 1)
        wheel_layout.addLayout(wf_bar)

        legacy = QDoubleSpinBox(); legacy.setRange(-10, 10); legacy.setSingleStep(.1); legacy.setDecimals(2); legacy.setKeyboardTracking(False); legacy.valueChanged.connect(self.apply_grade)
        legacy.setToolTip(tr('Compatibility control: 2^value gain on encoded RGB, after linear controls. Not linear exposure.'))
        self.grade_spins['exposure'] = legacy
        wheel_layout.addStretch()
        curves = QWidget(); self._color_curves_page = curves; curve_layout = QVBoxLayout(curves); curve_layout.setContentsMargins(0, 4, 0, 2); curve_layout.setSpacing(5); self.color_tabs.addTab(curves, tr('Curves'))
        self.curve_choice = QComboBox(); self.curve_choice.addItems([tr('Master'), tr('Red'), tr('Green'), tr('Blue'), tr('Hue vs Hue'), tr('Hue vs Saturation')]); self.curve_choice.currentIndexChanged.connect(self.refresh_curve); self.curve_choice.hide(); curve_layout.addWidget(self.curve_choice)
        curve_pill_row = QHBoxLayout(); curve_pill_row.setSpacing(3); curve_pill_row.setContentsMargins(0, 0, 0, 0)
        self.curve_channel_pills = []
        curve_pill_specs = (
            ('Y', 'Master', '#ebe6ff'),
            ('R', 'Red', '#ff6b78'),
            ('G', 'Green', '#5ce096'),
            ('B', 'Blue', '#66b5ff'),
            ('H×H', 'Hue vs Hue', '#e88cff'),
            ('H×S', 'Hue vs Saturation', '#ffba66'),
        )
        for idx, (short_lbl, full_lbl, accent) in enumerate(curve_pill_specs):
            pill = self._button(short_lbl, lambda _=False, i=idx: self.curve_choice.setCurrentIndex(i))
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            pill.setToolTip(tr(full_lbl))
            pill.setStyleSheet(
                f'QPushButton#soundCatChip {{ color: {accent}; padding: 3px 4px; font-weight: 700; }}'
                f'QPushButton#soundCatChip:checked {{ background: #2e2548; border-color: {accent}; color: #ffffff; }}'
            )
            curve_pill_row.addWidget(pill, 1)
            self.curve_channel_pills.append(pill)
        curve_layout.addLayout(curve_pill_row)
        self.curve_editor = CurveEditor(); self.curve_editor.committed.connect(self.apply_curve); curve_layout.addWidget(self.curve_editor)
        self.curve_preset_row = QWidget()
        cp_layout = QHBoxLayout(self.curve_preset_row); cp_layout.setContentsMargins(0, 0, 0, 0); cp_layout.setSpacing(3)
        self.curve_preset_buttons = {}
        curve_presets = (
            ('linear', 'Linear', [[0.0, 0.0], [1.0, 1.0]]),
            ('soft_s', 'Soft S', [[0.0, 0.0], [0.25, 0.21], [0.75, 0.79], [1.0, 1.0]]),
            ('cinema_s', 'Cinema S', [[0.0, 0.0], [0.22, 0.14], [0.5, 0.5], [0.78, 0.86], [1.0, 1.0]]),
            ('matte', 'Matte', [[0.0, 0.07], [0.25, 0.25], [0.75, 0.76], [1.0, 0.94]]),
            ('bright', 'Bright', [[0.0, 0.0], [0.35, 0.45], [0.7, 0.78], [1.0, 1.0]]),
        )
        for pid, plabel, pts in curve_presets:
            btn = self._button(tr(plabel), lambda _=False, p=pts: self.apply_curve(copy.deepcopy(p)))
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setToolTip(tr('Curve preset: {name}', name=tr(plabel)))
            cp_layout.addWidget(btn, 1)
            self.curve_preset_buttons[pid] = btn
        curve_layout.addWidget(self.curve_preset_row)
        self.selective_curve_control = SelectiveCurveControl(); self.selective_curve_control.committed.connect(self.apply_selective_curve); self.selective_curve_control.pick_requested.connect(self.open_color_picker); curve_layout.addWidget(self.selective_curve_control); self.selective_curve_control.hide()
        hint = QLabel(tr('Drag points · double-click to add\nRight-click / Delete to remove interior points.\nPiecewise linear; endpoints keep x = 0 and 1.'), self._hidden_notes_holder); hint.setWordWrap(True); hint.hide(); self.custom_curve_hint = hint
        self.reset_curve_button = self._button(tr('Reset this curve'), self.reset_current_curve); curve_layout.addWidget(self.reset_curve_button); curve_layout.addStretch()

        # Studio 2.2 Screen A: Dedicated 4th sub-tab 'LUT' + Collapsible Drawer for WB / Transfer / Input / Qualifier
        self.lut_controls = QWidget(); self._color_lut_page = self.lut_controls
        lut_layout = QVBoxLayout(self.lut_controls); lut_layout.setContentsMargins(0, 4, 0, 2); lut_layout.setSpacing(5)
        self.lut_label = QLabel(tr('No LUT')); self.lut_label.setWordWrap(True); self.lut_label.setStyleSheet('color: #9e9aba; font-size: 8.5pt;'); lut_layout.addWidget(self.lut_label)
        lut_layout.addWidget(self._button(tr('Load .cube LUT…'), self.choose_lut))
        self.lut_before_grade = ToggleSwitch(tr('Apply LUT before creative controls'))
        look_note = tr('Both LUT orders follow input conversion. Use a Rec.709 to Rec.709 look only.')
        self.lut_label.setToolTip(look_note)
        self.lut_before_grade.setToolTip(look_note)
        self.lut_before_grade.toggled.connect(lambda value: self.apply_color_field('lut_before_grade',value))
        lut_layout.addWidget(self.lut_before_grade)
        export_lut_btn = self._button(tr('Export grade as .cube LUT…'), self.export_grade_cube_lut)
        export_lut_btn.setMinimumWidth(0)
        export_lut_btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        lut_layout.addWidget(export_lut_btn)
        self.lut_strength = QDoubleSpinBox(); self.lut_strength.setRange(0, 1); self.lut_strength.setDecimals(2); self.lut_strength.setSingleStep(.05); self.lut_strength.setKeyboardTracking(False)
        self.lut_strength.setToolTip(tr('Blend after master, RGB and selective hue curves in encoded Rec.709 RGB: 0 keeps the pre-LUT image, 1 applies the full LUT. LUT input is bounded by its declared domain.'))
        self.lut_strength.valueChanged.connect(lambda value: (self.lut_strength_slider.set_value(value), self.apply_color_field('lut_strength', value)))
        lut_form = QFormLayout(); lut_form.setVerticalSpacing(3); lut_form.addRow(tr('LUT strength'), self.lut_strength)
        self.lut_strength_slider = ResolveSliderBar(0.0, 1.0, 1.0, step=0.05, accent='#b99eff')
        self.lut_strength_slider.setToolTip(self.lut_strength.toolTip())
        self.lut_strength_slider.previewed.connect(lambda v: (self.lut_strength.blockSignals(True), self.lut_strength.setValue(v), self.lut_strength.blockSignals(False)))
        self.lut_strength_slider.committed.connect(lambda v: (self.lut_strength.blockSignals(True), self.lut_strength.setValue(v), self.lut_strength.blockSignals(False), self.apply_color_field('lut_strength', v)))
        lut_form.addRow(self.lut_strength_slider)
        lut_layout.addLayout(lut_form)
        self.remove_lut_button = self._button(tr('Remove LUT'), lambda: self.apply_color_field('lut_path', ''))
        lut_layout.addWidget(self.remove_lut_button)
        lut_layout.addWidget(self.color_lut_drawer_toggle)
        lut_layout.addWidget(self.color_lut_drawer)
        lut_layout.addStretch()
        self.color_tabs.addTab(self.lut_controls, tr('LUT'))
        self.color_tabs.setCurrentIndex(1)

        # Collapsible Drawer keeps first-screen Color Wheels 100% pure like Screen A
        self.color_advanced_drawer = CollapsibleDrawer(tr('Advanced Color (WB · Input · LUT · Transfer)'), expanded=False)
        cadv = self.color_advanced_drawer.body_layout
        cadv.addWidget(self.build_white_balance_controls())
        cadv.addWidget(self.build_grade_transfer_controls())
        self.frame_grade_preview_button = self._button(tr('Current-frame grade preview…'), self.open_frame_grade_preview)
        self.frame_grade_preview_button.setToolTip(tr('Explicit selected-clip still after the full grade and LUT, before effects and compositing. Refresh after adjustments; use Build preview for the full timeline.'))
        cadv.addWidget(self.frame_grade_preview_button)
        cadv.addWidget(self.build_input_color_controls())
        self.stack_label = QLabel(tr('FIXED CORRECTION ORDER\n709 decode → neutral-reference white balance → linear exposure → RGB lift/gain, gamma → 709 encode → legacy gain / contrast around pivot / saturation / balance / tones → master + RGB curves → hue / saturation curves → joint qualifier → LUT (bounded domain) → clip / quantize\nSDR Rec.709 only · no HDR / OCIO management'))
        self.stack_label.setWordWrap(True); self.stack_label.setStyleSheet('color: #9491a8; font-size: 9pt;'); self.color_details = QWidget(); details_layout = QVBoxLayout(self.color_details); details_layout.addWidget(self.stack_label); details_layout.addWidget(self.wheel_formula)
        legacy_form = QFormLayout(); legacy_form.addRow(tr('Legacy code gain · log2'), legacy); details_layout.addLayout(legacy_form)
        self.color_details_toggle = QCheckBox(tr('Advanced · processing details'))
        self.color_details_toggle.toggled.connect(lambda on: (self.color_advanced_drawer.set_expanded(True) if on else None, self.color_details.setVisible(on)))
        cadv.addWidget(self.color_details_toggle); cadv.addWidget(self.color_details); self.color_details.hide()
        self.qualifier_button = self._button(tr("Hue / saturation / luma qualifier…"), self.open_qualifier)
        cadv.addWidget(self.qualifier_button)
        self.window_animation_button = self._button(tr("Window animation…"), self.open_window_animation)
        cadv.addWidget(self.window_animation_button)
        self.reset_color_button = self._button(tr('Reset color'), self.reset_grade); cadv.addWidget(self.reset_color_button)
        colorlayout.addWidget(self.color_advanced_drawer)
        colorlayout.addStretch(1)

        # Studio 2.2 Dedicated Flat Mask Tab
        mask_scroll = QScrollArea(); mask_scroll.setWidgetResizable(True); mask_scroll.setMinimumWidth(275)
        mask_scroll.setObjectName('maskInspectorPanel')
        mask_wrap = QWidget(); mask_v = QVBoxLayout(mask_wrap); mask_v.setContentsMargins(8, 6, 8, 6); mask_v.setSpacing(6)
        self.mask_clip_name = QLabel(tr('Select a timeline clip'))
        self.mask_clip_name.setObjectName('clipIdentityCard')
        self.mask_clip_name.setWordWrap(False)
        self.mask_clip_name.setMinimumWidth(0)
        self.mask_clip_name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        mask_v.addWidget(self.mask_clip_name)
        self.mask_key_panel = self.build_mask_key_panel()
        mask_v.addWidget(self.mask_key_panel)
        mask_v.addStretch()
        mask_scroll.setWidget(mask_wrap)
        self.mask_panel = mask_scroll

        self._edit_page = editing
        self._color_page = grade
        self.inspector_tabs = _InspectorTabProxy(self, (editing, grade, self.mask_key_panel))
        self.inspector_tabs.currentChanged.connect(self._sync_inspector_subtab_chrome)
        self._roll_other_panels = tuple(edit_layout.itemAt(i).widget() for i in range(edit_layout.count())
            if edit_layout.itemAt(i).widget() is not None and edit_layout.itemAt(i).widget() is not roll) + (grade, self.mask_key_panel)
        layout.addStretch(); return scroll

    def set_color_wide_mode(self, wide: bool) -> None:
        """Screen D Display 1: Show Left 2x2 Color Wheels + Right Live RGB Curves simultaneously in Dual-Screen."""
        flag = bool(wide) and getattr(self, 'workspace_mode', 'simple') == 'professional'
        if not hasattr(self, 'color_wide_host') or flag == getattr(self, '_color_wide_active', False):
            return
        self._color_wide_active = flag
        if flag:
            # Extract Wheels & Curves from color_tabs into side-by-side 2-column grading console (Screen D Display 1)
            for page in (self._color_wheels_page, self._color_curves_page):
                idx = self.color_tabs.indexOf(page)
                if idx >= 0:
                    self.color_tabs.removeTab(idx)
            self._color_wide_layout.addWidget(self._color_wheels_page, 11)
            self._color_wide_layout.addWidget(self._color_curves_page, 9)
            self._color_wheels_page.show()
            self._color_curves_page.show()
            self.color_look_gallery.hide()
            self._color_actions_row.hide()
            self.color_wide_host.show()
            self.color_tabs.hide()
        else:
            for page in (self._color_wheels_page, self._color_curves_page):
                self._color_wide_layout.removeWidget(page)
            self.color_wide_host.hide()
            self.color_look_gallery.show()
            self._color_actions_row.show()
            if self.color_tabs.indexOf(self._color_wheels_page) < 0:
                self.color_tabs.insertTab(1, self._color_wheels_page, tr('Wheels'))
            if self.color_tabs.indexOf(self._color_curves_page) < 0:
                self.color_tabs.insertTab(2, self._color_curves_page, tr('Curves'))
            self.color_tabs.show()
            self.color_tabs.tabBar().setVisible(getattr(self, 'workspace_mode', 'simple') == 'professional')
            self.color_tabs.setCurrentIndex(1)

    def _build_audio_panel(self):
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumWidth(275)
        scroll.setObjectName('audioPanel')
        content = QWidget(); layout = QVBoxLayout(content); layout.setContentsMargins(8, 6, 8, 6); layout.setSpacing(6); scroll.setWidget(content)
        self.audio_clip_name = QLabel(tr('Select a timeline clip'))
        self.audio_clip_name.setObjectName('clipIdentityCard')
        self.audio_clip_name.setWordWrap(True)
        layout.addWidget(self.audio_clip_name)
        # Keep the source state above the tools: an unmuted, separated
        # picture has no source sound regardless of its gain or fade settings.
        self.source_audio_status = plain_label('')
        layout.addWidget(self.source_audio_status)
        audio = QWidget(); self.audio_group = audio; aform = QFormLayout(audio); aform.setContentsMargins(0, 0, 0, 0); aform.setVerticalSpacing(5)
        self.gain = QDoubleSpinBox(); self.gain.setRange(-96, 24); self.gain.setSuffix(' dB'); self.gain.setKeyboardTracking(False); self.gain.valueChanged.connect(self.apply_audio)
        self.mute = ToggleSwitch(tr('Mute this clip')); self.mute.toggled.connect(self.apply_audio)
        self.fade_in = QSpinBox(); self.fade_in.setRange(0, 100_000_000); self.fade_in.setKeyboardTracking(False); self.fade_in.valueChanged.connect(self.apply_audio)
        self.fade_out = QSpinBox(); self.fade_out.setRange(0, 100_000_000); self.fade_out.setKeyboardTracking(False); self.fade_out.valueChanged.connect(self.apply_audio)
        self.separate_source_audio_button = self._button(tr('Separate source audio…'), self.open_source_audio_separation)
        self.separate_source_audio_button.hide()
        self.audio_gain_button = self._button(tr('Clip volume keyframes…'), lambda: open_audio_gain(self))
        self.audio_gain_button.hide()
        from .ui_audio_polish import build_audio_polish_controls
        build_audio_polish_controls(self, aform)
        aform.addRow(self.separate_source_audio_button)
        aform.addRow(self.audio_gain_button)
        # Keep clip audio controls expanded so Gain/Mute/Fades are directly reachable on Screen B
        self.audio_fine_drawer = CollapsibleDrawer(tr('Clip audio'), expanded=True)
        fine_form = QFormLayout(); fine_form.setContentsMargins(0, 0, 0, 0); fine_form.setVerticalSpacing(4)
        fine_form.addRow(tr('Gain'), self.gain)
        fine_form.addRow(self.mute)
        fine_form.addRow(tr('Fade in · frames'), self.fade_in)
        fine_form.addRow(tr('Fade out · frames'), self.fade_out)
        self.speech_info_button = self._button(tr('Inspect voice provenance…'), self.inspect_speech)
        fine_form.addRow(self.speech_info_button)
        self.audio_fine_drawer.body_layout.addLayout(fine_form)
        aform.addRow(self.audio_fine_drawer)
        from .ui_inline_creative_panels import InlineVoiceChangerCard
        self.inline_voice_changer_card = InlineVoiceChangerCard(self)
        aform.addRow(self.inline_voice_changer_card)
        _zh_a = str(get_locale() or '').lower().startswith('zh')
        self.realtime_mixer_btn = self._button(
            '🎛️ 实时多轨调音台 · Rust 静音剪除 / 自动闪避…' if _zh_a else tr('Real-Time Multi-Track Mixer & Rust VAD…'),
            self.open_realtime_audio_mixer_dialog,
        )
        aform.addRow(self.realtime_mixer_btn)
        layout.addWidget(audio)
        layout.addStretch()
        return scroll

    def _build_menu(self):
        menu_titles = {
            'File': 'File', 'Edit': 'Edit', 'Playback': 'Play',
            'Timeline': 'Timeline', 'Settings': 'View & Settings',
        }
        menus = {'File': self.menuBar().addMenu(tr(menu_titles['File']))}
        self._edit_menu = menus['Edit'] = _EditMenu(tr(menu_titles['Edit']), self)
        self.menuBar().addMenu(self._edit_menu)
        for name in ('Playback', 'Timeline'):
            menus[name] = self.menuBar().addMenu(tr(menu_titles[name]))
        color_menu = self.menuBar().addMenu(tr('Color'))
        audio_menu = self.menuBar().addMenu(tr('Audio'))
        ai_menu = self.menuBar().addMenu(tr('AI'))
        menus['Settings'] = self.menuBar().addMenu(tr(menu_titles['Settings']))
        callbacks = {
            'file.new': self.new_project, 'file.open': self.open_project,
            'file.save': self.save_project, 'file.save_as': lambda: self.save_project(True),
            'file.save_copy': self.save_project_copy,
            'file.import': self.import_dialog, 'file.export': self.export_dialog,
            'edit.undo': self.undo, 'edit.redo': self.redo,
            'edit.copy_clips': self.copy_selected_clips, 'edit.paste_clips': self.paste_copied_clips,
            'edit.separate_audio': self.open_source_audio_separation,
            'edit.reattach_audio': self.open_source_audio_reattach,
            'edit.link_av': self.link_selected_av, 'edit.unlink_av': self.unlink_selected_av,
            'edit.joint_slip': lambda: self.open_linked_av_slip(),
            'edit.audio_roll': self.open_linked_audio_roll,
            'edit.split': self.split_selected, 'edit.split_all': self.split_all_unlocked_at_playhead,
            'edit.ripple_trim_start': self.ripple_trim_start_selected,
            'edit.ripple_trim_end': self.ripple_trim_end_selected,
            'edit.ripple_delete': self.open_ripple_delete_dialog,
            'edit.three_point_insert': self.three_point_insert_from_source,
            'edit.three_point_overwrite': self.three_point_overwrite_from_source,
            'edit.toggle_clip_enabled': self.toggle_selected_clips_enabled,
            'edit.delete': self.delete_active_selection,
            'edit.group': self.group_selected_clips, 'edit.ungroup': self.ungroup_selected_clips,
            'playback.toggle': self.toggle_play,
            'playback.shuttle_reverse': self.shuttle_reverse,
            'playback.shuttle_stop': self.shuttle_stop,
            'playback.shuttle_forward': self.shuttle_forward,
            'playback.previous_frame': lambda: self.seek_frame(self.timeline.playhead - 1),
            'playback.next_frame': lambda: self.seek_frame(self.timeline.playhead + 1),
            'playback.previous_five_frames': lambda: self.seek_frame(self.timeline.playhead - 5),
            'playback.next_five_frames': lambda: self.seek_frame(self.timeline.playhead + 5),
            'timeline.preview_in': lambda: self.set_preview_mark('in'),
            'timeline.preview_out': lambda: self.set_preview_mark('out'),
            'timeline.preview_mark_clip': self.mark_selected_clip_for_preview,
            'timeline.preview_selection': self.preview_selection,
            'timeline.preview_clear': lambda: self.set_preview_mark('clear'),
            'timeline.markers': self.open_timeline_markers,
            'timeline.add_marker': self.add_timeline_marker_at_playhead,
            'timeline.previous_edit': lambda: self.navigate_clip_edit(-1),
            'timeline.next_edit': lambda: self.navigate_clip_edit(1),
            'timeline.previous_marker': self.previous_timeline_marker,
            'timeline.next_marker': self.next_timeline_marker,
            'timeline.snapping': self.toggle_snapping,
            'timeline.tool_select': lambda: self.set_timeline_tool_mode('select'),
            'timeline.tool_razor': lambda: self.set_timeline_tool_mode('razor'),
            'timeline.tool_roll': lambda: self.set_timeline_tool_mode('roll'),
            'timeline.tool_slip': lambda: self.set_timeline_tool_mode('slip'),
            'timeline.tool_slide': lambda: self.set_timeline_tool_mode('slide'),
            'timeline.ripple_mode': self.toggle_ripple_trim_mode,
            'timeline.master_gain': lambda: open_master_gain(self),
            'timeline.analyze_audio': lambda: open_audio_analysis(self),
            'app.command_palette': self.open_command_palette,
            'app.shortcuts': self.shortcuts.open_dialog,
        }
        command_icons = {
            'file.import': 'icon-plus.svg',
            'file.export': 'icon-export.svg',
            'edit.undo': 'icon-undo.svg',
            'edit.redo': 'icon-redo.svg',
            'edit.split': 'icon-split.svg',
            'edit.split_all': 'icon-split.svg',
            'edit.delete': 'icon-delete.svg',
            'playback.toggle': 'icon-play.svg',
            'playback.previous_frame': 'icon-prev-frame.svg',
            'playback.next_frame': 'icon-next-frame.svg',
            'timeline.snapping': 'icon-snap.svg',
            'timeline.analyze_audio': 'icon-tab-audio.svg',
        }
        linked_av_cmds = (
            'edit.separate_audio', 'edit.reattach_audio', 'edit.link_av',
            'edit.unlink_av', 'edit.joint_slip', 'edit.audio_roll',
        )
        for command_id, command in COMMANDS.items():
            action = QAction(tr(command.label), self)
            if command_id in command_icons:
                action.setIcon(_ui_icon(command_icons[command_id]))
            action.triggered.connect(lambda checked=False, callback=callbacks[command_id]: callback())
            if command_id == 'timeline.snapping':
                action.setCheckable(True)
            self.shortcuts.register_action(command_id, action)
            if command_id not in ('edit.split_all', 'edit.ripple_trim_start', 'edit.ripple_trim_end', *linked_av_cmds):
                target_menu = audio_menu if command_id in ('timeline.master_gain', 'timeline.analyze_audio') else menus[command.category]
                target_menu.addAction(action)
        self.mixer_action = QAction(_ui_icon('icon-tab-audio.svg'), tr('Mixer…'), self)
        self.mixer_action.triggered.connect(lambda: open_mixer(self))
        audio_menu.addAction(self.mixer_action)
        audio_menu.addSeparator()
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Remove silent pauses…'), self.remove_silence_selected_clip)
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Normalize audio (−14 LUFS)…'), self.normalize_selected_clip_loudness)
        audio_menu.addAction(_ui_icon('icon-tab-sound.svg'), tr('Auto-duck music under voice (−8 dB)'), self.auto_duck_selected_music)
        audio_menu.addSeparator()
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Add audio crossfade at cut'), self.add_audio_crossfade_ui)
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Record timeline voiceover…'), self.open_voiceover_ui)
        audio_menu.addSeparator()
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Pro Audio DSP Rack (Parametric FFT EQ / De-Esser / Reverb)…'), self.open_audio_fx_rack_dialog)
        audio_menu.addAction(_ui_icon('icon-tab-sound.svg'), tr('Smart Music Remix & Sidechain Ducking…'), self.open_music_remix_dialog)
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Sync Clips by Audio Waveform'), self.sync_selected_clips_by_waveform)
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Pro Formant Voice Changer, Auto-Tune & DJ Scratch…'), lambda: self.open_pro_upgrade_studio_dialog(3))
        audio_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Live Low-Latency Audio DSP, Submix Bus & VST3 Scanner…'), lambda: self.open_pro_studio_hub_dialog(2))
        self.proxy_media_action = QAction(_ui_icon('icon-folder-plus.svg'), tr('Proxy media manager…'), self)
        self.proxy_media_action.triggered.connect(lambda: open_proxy_media(self))
        self.final_frame_preview_action = QAction(_ui_icon('icon-still.svg'), tr('Final composite still preview…'), self)
        self.final_frame_preview_action.triggered.connect(self.open_final_frame_preview)
        menus['Playback'].addAction(self.final_frame_preview_action)
        self.range_preview_action = QAction(_ui_icon('icon-range.svg'), tr('Preview around playhead'), self)
        self.range_preview_action.triggered.connect(self.open_range_preview)
        menus['Playback'].addAction(self.range_preview_action)
        self.audio_scrub_action = menus['Playback'].addAction(tr('Audio Scrubbing (ruler drag)'))
        self.audio_scrub_action.setCheckable(True)
        self.audio_scrub_action.triggered.connect(self.toggle_audio_scrub)
        from .ui_live_playback import add_quality_menu
        quality_menu = add_quality_menu(self, menus['Playback'])
        if hasattr(self, 'live_quality_button'):
            self.live_quality_button.clicked.disconnect()
            self.live_quality_button.setMenu(quality_menu)
        range_menu = QtWidgets.QMenu(self.range_preview_button)
        range_menu.addAction(self.range_preview_action)
        range_menu.addSeparator()
        for command in ('timeline.preview_in', 'timeline.preview_out',
                        'timeline.preview_mark_clip', 'timeline.preview_selection', 'timeline.preview_clear'):
            range_menu.addAction(self.shortcuts.actions[command])
        # One discoverable entry for both radius and explicitly marked previews.
        self.range_preview_button.clicked.disconnect()
        self.range_preview_button.setMenu(range_menu)
        self.range_preview_button.setText(tr('Range preview'))
        self.gap_close_action = QAction(tr('Close one gap…'), self)
        self.gap_close_action.triggered.connect(lambda: open_gap_close(self))
        menus['Timeline'].addAction(self.gap_close_action)
        self.project_manager_action = QAction(_ui_icon('icon-home.svg'), tr('Project Manager…'), self)
        self.project_manager_action.triggered.connect(lambda: self.open_project_manager(launch_mode=False))
        file_actions = menus['File'].actions()
        if file_actions:
            menus['File'].insertAction(file_actions[0], self.project_manager_action)
            menus['File'].insertSeparator(file_actions[0])
        else:
            menus['File'].addAction(self.project_manager_action)
        self.recovery_action = QAction(tr('Recover unsaved projects'), self)
        self.recovery_action.triggered.connect(self.open_recovery)
        menus['File'].addAction(self.recovery_action)
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Sequences & Version Snapshots…'), lambda: self.open_project_organizer_dialog(0))
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Smart Media Bins & Metadata…'), lambda: self.open_project_organizer_dialog(2))
        menus['File'].addAction(_ui_icon('icon-monitor.svg'), tr('Built-in Screen & Microphone Recorder…'), self.open_screen_recorder_dialog)
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Import Timeline (FCPXML / EDL / OTIO)…'), self.open_import_timeline_ui)
        menus['File'].addSeparator()
        export_menu = menus['File'].addMenu(_ui_icon('icon-export.svg'), tr('Export & Interchange'))
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Project Exchange Package (FCPXML / XML / EDL / OTIO / Handoff)…'), self.open_project_exchange_dialog)
        export_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Export mixed audio (WAV / MP3)…'), self.export_mixed_audio_ui)
        export_menu.addAction(_ui_icon('icon-still.svg'), tr('Export current frame (PNG)…'), self.export_current_frame_png)
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Export Animated GIF / PNG Sequence…'), self.open_extra_export_ui)
        export_menu.addAction(_ui_icon('icon-tab-caption.svg'), tr('Export Video Chapters (Timestamps & MP4)…'), self.open_chapters_ui)
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Export selected portrait (transparent WebM)…'), lambda: self.export_portrait_webm_ui())
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Export HDR cuts (HLG / PQ Main 10)…'), lambda: self.export_hdr_cut_ui())
        export_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('HDR10 / HLG 10-bit Master & Nit Scope…'), self.open_hdr_master_dialog)
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Export timeline (FCPXML / EDL)…'), self.export_timeline_interchange_ui)
        export_menu.addAction(_ui_icon('icon-export.svg'), tr('Export OpenTimelineIO (.otio)…'), self.open_export_otio_ui)
        export_menu.addAction(_ui_icon('icon-still.svg'), tr('Review Export (Timecode & Watermark Burn-In)…'), self.open_burnin_export_dialog)
        export_menu.addAction(_ui_icon('icon-still.svg'), tr('Storyboard Contact Sheet & Shot List…'), self.open_storyboard_dialog)
        export_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Export grade as .cube LUT…'), self.export_grade_cube_lut)
        export_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Export HDR with OCIO exposure and saturation…'),
                              lambda: self.export_hdr_cut_ui(use_grade=True))
        from .ui_web_delivery import register_web_actions
        register_web_actions(self, export_menu)
        from .ui_delivery_queue import register_delivery_actions
        register_delivery_actions(self, export_menu)
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Collect & Archive Project…'), self.open_project_archive_ui)
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Batch Relink Offline Media…'), self.open_batch_relink_ui)
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('Editorial Power Tools (Render-in-Place / Diff / Transcode)…'), self.open_editorial_pro_dialog)
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('Motion & Delivery Studio (Multi-Aspect / Cue Sheet / Visualizer / Slideshow)…'), lambda: self.open_delivery_motion_studio_dialog(2))
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('QC Auditor, Rough-Cut Assembly & WebP/APNG Stickers…'), self.open_qc_assembly_dialog)
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('Smart Delivery & Watch-Folder (Target-MB / Podcast / Vinyl FX)…'), lambda: self.open_audio_fx_delivery_dialog(2))
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('Post-Production Finishing Toolbox (Subtitles / Slate / Loudness / Contact Sheet)…'), self.open_finishing_toolbox_dialog)
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('Pro Audio Envelope, 5.1 Surround, Voice Isolation & HTML Client Review…'), lambda: self.open_audio_review_wave13_dialog(3))
        menus['File'].addAction(_ui_icon('icon-folder-plus.svg'), tr('Project Template Hub (12 Blueprints) & CinemaDNG RAW Lab…'), lambda: self.open_wave14_pro_lab_dialog(4))
        menus['File'].addAction(_ui_icon('icon-export.svg'), tr('One-Click Multi-Platform Publish Kit (MP4 + Covers + SRT + Chapters)…'), self.open_publish_kit_dialog)
        _zh_f = str(get_locale() or '').lower().startswith('zh')
        menus['File'].addAction(_ui_icon('icon-export.svg'), '⚡ 全 GPU + 硬件编码极速导出 MP4…' if _zh_f else tr('Full-GPU Hardware-Accelerated Fast Export MP4…'), self.export_gpu_fast_dialog)
        menus['File'].addAction(_ui_icon('icon-delete.svg'), tr('Remove all unused project media'), self.clean_unused_media_ui)

        menus['Edit'].addSeparator()
        linked_menu = menus['Edit'].addMenu(_ui_icon('icon-tab-audio.svg'), tr('Audio / Video Linking'))
        linked_menu.setToolTipsVisible(True)
        for cmd_id in linked_av_cmds:
            linked_menu.addAction(self.shortcuts.actions[cmd_id])
        trim_menu = menus['Edit'].addMenu(_ui_icon('icon-split.svg'), tr('Pro Trim & Razor'))
        trim_menu.addAction(self.shortcuts.actions['edit.split_all'])
        trim_menu.addAction(self.shortcuts.actions['edit.ripple_trim_start'])
        trim_menu.addAction(self.shortcuts.actions['edit.ripple_trim_end'])
        trim_menu.addAction(tr('Duplicate clip (ripple)'), self.duplicate_selected_clip)
        attr_menu = menus['Edit'].addMenu(_ui_icon('icon-tab-clip.svg'), tr('Clip Attributes'))
        attr_menu.addAction(tr('Copy attributes (color / motion / transform)'), self.copy_selected_clip_attributes)
        attr_menu.addAction(tr('Paste attributes'), self.paste_clip_attributes)
        attr_menu.addAction(tr('Paste attributes…'), self.open_paste_attributes_dialog)
        fx_menu = menus['Edit'].addMenu(_ui_icon('icon-tab-effects.svg'), tr('Creative Effects'))
        fx_menu.addAction(_ui_icon('icon-transform.svg'), tr('Toggle on-canvas transform box'), self.toggle_canvas_gizmo)
        fx_menu.addAction(tr('Speed Ramp Curve…'), self.open_speed_ramp_dialog)
        fx_menu.addAction(tr('PiP & Split-Screen…'), self.open_pip_layout)
        fx_menu.addAction(tr('Smart Auto-Reframe (16:9 ↔ 9:16)…'), self.open_auto_reframe_ui)
        fx_menu.addAction(tr('Picture animation…'), self.open_clip_motion)
        fx_menu.addAction(tr('Freeform Bezier Pen Mask…'), self.open_bezier_mask_dialog)
        fx_menu.addAction(tr('Planar 4-Corner-Pin Tracker…'), self.open_planar_tracker_dialog)
        fx_menu.addAction(tr('Rich Text & Vector Motion Graphics…'), self.open_motion_graphics_dialog)
        fx_menu.addAction(tr('Cinema Optics & Film Finishing…'), self.open_cinema_optics_dialog)
        fx_menu.addAction(tr('Pro VFX Studio (Face Privacy / Bokeh / Trail / Sky)…'), self.open_vfx_studio_dialog)
        fx_menu.addAction(tr('Broadcast Finishing (Deinterlace / Denoise / Grain / Audio Master / Boomerang)…'), self.open_broadcast_finishing_dialog)
        fx_menu.addAction(tr('Creative VFX & Motion Lab (Particles / Anime / Color Splash / Lower-Thirds / Timer)…'), lambda: self.open_creative_motion_lab_dialog(1))
        fx_menu.addAction(tr('VR & VFX Compositor (360° Reframe / 4-Point Screen Replace / Ghost Clones)…'), self.open_vr_compositor_dialog)
        fx_menu.addAction(tr('Motion VFX, Callouts & Watermark Studio (Camera Shake / Glitch / Loupe / Watermark)…'), self.open_vfx_callout_studio_dialog)
        fx_menu.addAction(tr('Live Non-Destructive Clip FX Stack & Portrait Digital Makeup…'), self.open_live_fx_stack_dialog)
        fx_menu.addAction(tr('Interactive Brush Liquefy & Continuous Curve Speed Studio…'), lambda: self.open_pro_upgrade_studio_dialog(1))
        fx_menu.addAction(tr('Creator Motion & Auto-Speaker Multicam (Charts / Travel Maps / Kinetic Text)…'), self.open_creator_motion_wave13_dialog)
        fx_menu.addAction(tr('Wave 14 Pro Lab (Object Remover / Beat VFX / CinemaDNG RAW / Super Slow-Mo)…'), self.open_wave14_pro_lab_dialog)
        fx_menu.addAction(tr('Pro Engine Studio (3D Camera / Smart Roto / Portrait v4 / Particles / Plugins)…'), lambda: self.open_pro_studio_hub_dialog(0))
        from .ui_camera_scene import open_camera_scene
        self.camera_scene_action = fx_menu.addAction(tr('Camera and 3D planes · experimental'), lambda: open_camera_scene(self))
        fx_menu.addSeparator()
        fx_menu.addAction(_ui_icon('icon-still.svg'), tr('Insert 2s freeze frame at playhead…'), self.insert_freeze_frame_at_playhead)
        fx_menu.addAction(tr('Reverse clip (video + audio)…'), self.reverse_selected_clip)

        menus['Timeline'].addSeparator()
        menus['Timeline'].addAction(_ui_icon('icon-transition.svg'), tr('Add video transition…'), self.add_video_transition_dialog)
        menus['Timeline'].addAction(_ui_icon('icon-tab-color.svg'), tr('Add Adjustment Layer (Color & LUT)'), self.add_adjustment_layer_ui)
        menus['Timeline'].addAction(_ui_icon('icon-tab-audio.svg'), tr('Add audio crossfade at cut'), self.add_audio_crossfade_ui)
        menus['Timeline'].addAction(_ui_icon('icon-tab-caption.svg'), tr('Add caption at playhead'), self.quick_add_caption_at_playhead)
        menus['Timeline'].addAction(_ui_icon('icon-tab-caption.svg'), tr('Bilingual Dual-Language Subtitles…'), self.open_bilingual_captions_dialog)
        menus['Timeline'].addAction(_ui_icon('icon-tab-clip.svg'), tr('Multicam Sync Studio…'), self.open_multicam_ui)
        menus['Timeline'].addAction(_ui_icon('icon-tab-caption.svg'), tr('Export Video Chapters (Timestamps & MP4)…'), self.open_chapters_ui)
        menus['Timeline'].addSeparator()
        tracks_menu = menus['Timeline'].addMenu(_ui_icon('icon-add-track.svg'), tr('Tracks (Unlimited)'))
        tracks_menu.addAction(_ui_icon('icon-add-track.svg'), tr('Add video track'), self.add_video_track_ui)
        tracks_menu.addAction(_ui_icon('icon-add-track.svg'), tr('Add audio track'), self.add_audio_track_ui)
        tracks_menu.addAction(_ui_icon('icon-delete.svg'), tr('Remove empty extra tracks'), self.remove_empty_extra_tracks_ui)
        self.magnetic_action = tracks_menu.addAction(tr('Magnetic V1 reorder · follow contained items'))
        self.magnetic_action.setCheckable(True)
        self.magnetic_action.setToolTip(tr('Drag a V1 clip to close gaps and move attached items. Spanning music stays fixed.'))
        self.magnetic_action.toggled.connect(self._toggle_magnetic)
        tracks_menu.addSeparator()
        tracks_menu.addAction(_ui_icon('icon-zoom-in.svg'), tr('Fit timeline to window'), self.fit_timeline_to_window)
        menus['Timeline'].addSeparator()
        self.smart_cache_bar_action = menus['Timeline'].addAction(tr('Smart Background Render Cache Bar (Red / Blue)'))
        self.smart_cache_bar_action.setCheckable(True)
        self.smart_cache_bar_action.setChecked(True)
        self.smart_cache_bar_action.toggled.connect(self.toggle_smart_render_cache)
        menus['Timeline'].addAction(_ui_icon('icon-tab-effects.svg'), tr('Smart Render Cache & Neural GPU Hub…'), lambda: self.open_neural_cache_hub_dialog(0))

        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Auto Balance'), self.auto_balance_selected_clip)
        color_menu.addAction(_ui_icon('icon-still.svg'), tr('Shot Match'), self.shot_match_to_reference)
        color_menu.addSeparator()
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Sync grade to track'), lambda: self.apply_grade_batch('track'))
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Sync grade to all video clips'), lambda: self.apply_grade_batch('all_video'))
        color_menu.addSeparator()
        color_menu.addAction(_ui_icon('icon-folder-plus.svg'), tr('Load .cube LUT…'), self.choose_lut)
        color_menu.addAction(_ui_icon('icon-export.svg'), tr('Export grade as .cube LUT…'), self.export_grade_cube_lut)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Multi-Node Color Graph (Serial / Parallel / Layer / Outside)…'), self.open_color_node_graph_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Visual 3D LUT Thumbnail Gallery…'), self.open_lut_gallery_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Cinema Optics & Film Finishing…'), self.open_cinema_optics_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Color Science Lab (Channel Mixer / Split-Tone / 24-Patch Chart)…'), self.open_color_advanced_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Pro Color Science (Dehaze / Backlight / Clarity / 8-Band HSL)…'), lambda: self.open_pro_upgrade_studio_dialog(0))
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Color Master Lab (CIE 1931 Scope / PowerGrade Album / 3D LUT Lab)…'), self.open_color_master_lab_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Auto Skin-Tone I-Line Aligner & Gray-World Auto WB…'), lambda: self.open_creative_motion_lab_dialog(0))
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Color QA & Movie Credits (Batch Shot Match / Color-Blindness / 4-Up Sheet / Credits)…'), self.open_color_qa_credits_dialog)
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('Optics, CST & Time-Lapse Studio (Lens Undistort / Camera Log CST / Hyperlapse)…'), lambda: self.open_optics_cst_studio_dialog(1))
        color_menu.addAction(_ui_icon('icon-tab-color.svg'), tr('HDR10 / HLG 10-bit Master & Nit Scope…'), self.open_hdr_master_dialog)
        from .ui_ocio_lut import open_ocio
        self.ocio_lut_action = color_menu.addAction(tr('OCIO · source and 3D LUT'), lambda: open_ocio(self))
        color_menu.addAction(tr('Reset color'), self.reset_grade)

        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr(ONE_SENTENCE) + '…', self.open_sentence_movie)
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr(ONE_CLICK) + '…', self.make_one_click_movie)
        _zh_ai = str(get_locale() or '').lower().startswith('zh')
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), '✨ 创作生态中心（模板 / BYOK 生成 / 手机传素材 / MCP 一键接入）…' if _zh_ai else tr('Creator Ecosystem Hub (Templates / BYOK / Mobile Drop / MCP)…'), lambda: self.open_studio_growth_hub(0))
        ai_menu.addAction(_ui_icon('icon-tab-sound.svg'), '📱 手机局域网扫码传素材（零云端）…' if _zh_ai else tr('Mobile Wi-Fi QR Media Drop (Zero-Cloud)…'), lambda: self.open_studio_growth_hub(2))
        ai_menu.addAction(_ui_icon('icon-export.svg'), '🚀 多平台发布预设与双语字幕助手…' if _zh_ai else tr('Platform Publish Presets & Bilingual Subtitles…'), lambda: self.open_studio_growth_hub(3))
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), '🔌 MCP 34 工具一键接入中心…' if _zh_ai else tr('MCP 34-Tool One-Click Integration Hub…'), lambda: self.open_studio_growth_hub(4))
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr('Beauty & Atmosphere Auto-Edit Studio (Previewable Plan)…'), self.open_auto_movie_studio_dialog)
        ai_menu.addSeparator()
        ai_menu.addAction(_ui_icon('icon-tab-sound.svg'), tr('Detect music beats…'), self.detect_beats_for_selected_clip)
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr('Beat-Sync AMV Studio…'), self.open_beat_amv_studio)
        ai_menu.addAction(_ui_icon('icon-split.svg'), tr('Split at timeline markers'), self.split_selected_at_markers)
        ai_menu.addAction(_ui_icon('icon-tab-clip.svg'), tr('Detect scene cuts (auto-split)…'), self.detect_scene_cuts_selected_clip)
        ai_menu.addSeparator()
        ai_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Remove silent pauses…'), self.remove_silence_selected_clip)
        ai_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Normalize audio (−14 LUFS)…'), self.normalize_selected_clip_loudness)
        ai_menu.addAction(_ui_icon('icon-tab-sound.svg'), tr('Auto-duck music under voice (−8 dB)'), self.auto_duck_selected_music)
        ai_menu.addAction(_ui_icon('icon-tab-audio.svg'), tr('Audio QC & Sound Design (Stereo Goniometer / Stems / Ambience)…'), self.open_audio_qc_stems_dialog)
        ai_menu.addSeparator()
        ai_menu.addAction(_ui_icon('icon-tab-caption.svg'), tr('Transcript Text-Based Editing…'), self.open_transcript_edit_ui)
        ai_menu.addAction(_ui_icon('icon-transform.svg'), tr('Smart Auto-Reframe (16:9 ↔ 9:16)…'), self.open_auto_reframe_ui)
        ai_menu.addAction(_ui_icon('icon-tab-caption.svg'), tr('Auto-split long captions'), self.auto_split_long_captions_ui)
        ai_menu.addSeparator()
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr('Offline AI Creative Suite (Object Removal / Super-Res / Speakers / Auto-SFX)…'), self.open_ai_suite_dialog)
        ai_menu.addAction(_ui_icon('icon-tab-ai.svg'), tr('Viral Creator Studio (Highlights / Cover / LRC Lyrics / Collage)…'), self.open_creator_studio_dialog)
        ai_menu.addAction(_ui_icon('icon-tab-caption.svg'), tr('Creator Teleprompter…'), self.open_teleprompter_dialog)

        self.component_setup_action = QAction(tr("Local AI component setup"), self)
        self.component_setup_action.triggered.connect(lambda: open_component_setup(self))
        menus["Settings"].addAction(self.component_setup_action)
        menus['Settings'].addAction(self.proxy_media_action)
        self.auto_proxy_4k_action = QAction(tr('Auto-Generate Proxies for 4K / High-Res Media on Import'), self)
        self.auto_proxy_4k_action.setCheckable(True)
        self.auto_proxy_4k_action.setChecked(
            str(self.workspace_settings.value('proxy/auto_generate_4k', False)).lower() in ('1', 'true', 'yes', 'on')
        )
        self.auto_proxy_4k_action.toggled.connect(self._toggle_auto_proxy_4k)
        menus['Settings'].addAction(self.auto_proxy_4k_action)
        if sys.platform == 'darwin':
            from .ui_rhythm import TITLE as RHYTHM_TITLE, open_rhythm
            self.rhythm_action = menus['Settings'].addAction(
                tr(RHYTHM_TITLE), lambda: open_rhythm(self))
            self.rhythm_action.setObjectName('movieRhythmSettings')
            self.quick_movie_button.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
            self.quick_movie_button.addAction(self.rhythm_action)
            refresh_rhythm_hint(self)
            from .ui_work_cache import TITLE as CACHE_TITLE, open_work_cache
            self.work_cache_action = menus['Settings'].addAction(
                tr(CACHE_TITLE), lambda: open_work_cache(self))
        from .ui_brand_kit import open_brand_kit_dialog
        self.brand_kit_action = menus['Settings'].addAction(tr('Offline Brand Kit & Templates…'), lambda: open_brand_kit_dialog(self))
        from .ui_model_hub import open_model_hub
        self.model_hub_action = menus['Settings'].addAction(tr('Open-Source Model Manager…'), lambda: open_model_hub(self))
        self.neural_cache_hub_action = menus['Settings'].addAction(tr('DirectML / ONNX Neural Acceleration & Smart Cache…'), lambda: self.open_neural_cache_hub_dialog(1))
        hw_menu = menus['Settings'].addMenu(_ui_icon('icon-monitor.svg'), tr('Hardware Decode Acceleration'))
        self.hw_decode_actions = {}
        for hkey, hlabel in (
            ('auto', 'Auto (Recommended)'),
            ('d3d11va', 'Direct3D 11 GPU (D3D11VA)'),
            ('dxva2', 'DirectX Video Acceleration (DXVA2)'),
            ('off', 'Software CPU Decode'),
        ):
            hact = hw_menu.addAction(tr(hlabel), lambda _=False, k=hkey: self.set_hardware_decode_ui(k))
            hact.setCheckable(True)
            hact.setChecked(hkey == 'auto')
            self.hw_decode_actions[hkey] = hact
        from .ui_local_ai_models import TITLE, open_local_ai_models
        self.local_ai_models_action = menus["Settings"].addAction(
            tr(TITLE), lambda: open_local_ai_models(self))
        self.api_settings_action = menus["Settings"].addAction(tr("Custom model API"), self.show_api_settings)
        menus["Settings"].addSeparator()
        layout_menu = menus["Settings"].addMenu(_ui_icon('icon-monitor.svg'), tr("Workspace Layout"))
        for lkey, llabel, _ltip in LAYOUT_MODES:
            layout_menu.addAction(tr(llabel), lambda _=False, k=lkey: self.apply_layout_mode(k, persist=True, auto_canvas=(k == 'portrait')))
        layout_menu.addSeparator()
        self.dual_monitors_action = layout_menu.addAction(tr('Dual Source / Program Monitors'))
        self.dual_monitors_action.setCheckable(True)
        self.dual_monitors_action.triggered.connect(self.toggle_dual_monitors)
        guides_menu = menus["Settings"].addMenu(_ui_icon('icon-monitor.svg'), tr('Monitor Framing Guides'))
        self.framing_guide_actions = {}
        for gkey, glabel in (
            ('off', 'Guides Off'),
            ('safe_margins', 'Broadcast Action / Title Safe (90% / 80%)'),
            ('thirds', 'Rule of Thirds (3×3)'),
            ('golden', 'Golden Ratio Grid'),
            ('cinema_239', '2.39:1 Cinema Letterbox Guide'),
            ('social_916', '9:16 Vertical Platform Safe Zone'),
        ):
            act = guides_menu.addAction(tr(glabel), lambda _=False, k=gkey: self.set_monitor_framing_guide(k))
            act.setCheckable(True)
            act.setChecked(gkey == 'off')
            self.framing_guide_actions[gkey] = act
        assist_menu = menus["Settings"].addMenu(_ui_icon('icon-monitor.svg'), tr('Monitor Exposure Assist'))
        self.exposure_assist_actions = {}
        for akey, alabel in (
            ('off', 'Exposure Assist Off'),
            ('false_color', 'False Color (11-Zone IRE)'),
            ('zebra_70', 'Exposure Zebra (70% Skin IRE)'),
            ('zebra_95', 'Exposure Zebra (95% Clip IRE)'),
        ):
            act = assist_menu.addAction(tr(alabel), lambda _=False, k=akey: self.set_monitor_exposure_assist(k))
            act.setCheckable(True)
            act.setChecked(akey == 'off')
            self.exposure_assist_actions[akey] = act
        menus['Edit'].setToolTipsVisible(True)
        for menu in menus.values():
            menu.aboutToShow.connect(self.shortcuts.update_enabled)
        for view in (self.caption_list, self.overlay_list, self.effect_list):
            view.currentItemChanged.connect(lambda *_: self.shortcuts.update_enabled())
        helpmenu = self.menuBar().addMenu(tr('Help'))
        _zh_h = str(get_locale() or '').lower().startswith('zh')
        self.onboarding_wizard_action = QAction(
            '首次配置与新手引导向导…' if _zh_h else tr('First-Run Setup & Onboarding Guide…'),
            self,
        )
        self.onboarding_wizard_action.triggered.connect(self.open_onboarding_wizard)
        helpmenu.addAction(self.onboarding_wizard_action)
        from .ui_ffmpeg_setup import open_ffmpeg_setup
        self.ffmpeg_setup_action = QAction(tr('FFmpeg Environment & Guided Setup…'), self)
        self.ffmpeg_setup_action.triggered.connect(lambda: open_ffmpeg_setup(self))
        helpmenu.addAction(self.ffmpeg_setup_action)
        helpmenu.addSeparator()
        palette_action = self.shortcuts.actions['app.command_palette']
        self.palette_button.setToolTip(palette_action.toolTip())
        palette_action.changed.connect(lambda: self.palette_button.setToolTip(palette_action.toolTip()))
        self.check_updates_action = QAction(tr('Check for updates…'), self)
        self.check_updates_action.triggered.connect(lambda: self.check_for_updates(manual=True))
        helpmenu.addAction(self.check_updates_action)
        self.desktop_install_action = QAction(tr('Install Desktop Shortcuts & .lumen File Association…'), self)
        self.desktop_install_action.triggered.connect(self.install_desktop_integration_ui)
        helpmenu.addAction(self.desktop_install_action)
        self.stability_hub_action = QAction(tr('Commercial Stability, Native Engine & Diagnostics Hub…'), self)
        self.stability_hub_action.triggered.connect(lambda: self.open_stability_diagnostics_dialog(0))
        helpmenu.addAction(self.stability_hub_action)
        self.snapshot_vault_action = QAction(tr('Project Read-Only Snapshots & Integrity Recovery…'), self)
        self.snapshot_vault_action.triggered.connect(lambda: self.open_stability_diagnostics_dialog(1))
        menus['File'].addAction(self.snapshot_vault_action)
        helpmenu.addSeparator()
        action = QAction(tr('What this build supports'), self)
        action.triggered.connect(self.show_help)
        helpmenu.addAction(action)
        self._init_session_watchdog()

    def _init_session_watchdog(self):
        from .session_watchdog import get_session_watchdog
        wd = get_session_watchdog()
        def _trim_window_caches(aggressive: bool):
            try:
                if hasattr(self, 'preview_paths') and len(self.preview_paths) > (0 if aggressive else 16):
                    self.preview_paths.clear()
                if aggressive and hasattr(self, 'timeline') and hasattr(self.timeline, '_thumb_cache'):
                    self.timeline._thumb_cache.clear()
            except Exception:
                pass
        wd.register_trim_callback(f'main_window_{id(self)}', _trim_window_caches)
        self._watchdog_timer = QTimer(self)
        self._watchdog_timer.setInterval(60_000)
        self._watchdog_timer.timeout.connect(lambda: wd.sample_and_maintain(force_hygiene=False))
        self._watchdog_timer.start()

    def open_stability_diagnostics_dialog(self, initial_tab: int = 0, prior_crash_notice: dict | None = None):
        from .ui_stability_hub import open_stability_diagnostics_dialog
        open_stability_diagnostics_dialog(self, initial_tab=initial_tab, prior_crash_notice=prior_crash_notice)

    def toggle_snapping(self, *_):
        self.timeline.snapping_enabled = not self.timeline.snapping_enabled
        self.snapping_button.setChecked(self.timeline.snapping_enabled)
        self.snapping_button.setToolTip(tr('Snapping on') if self.timeline.snapping_enabled else tr('Snapping off'))
        if hasattr(self, 'shortcuts'):
            self.shortcuts.refresh_labels()

    def show_help(self):
        from .ui_help import HelpDialog
        dialog = HelpDialog(self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    @property
    def selection(self):
        """Compatibility anchor; assigning it selects the clip and its whole group."""
        return getattr(self, '_selection', '')

    @selection.setter
    def selection(self, value):
        self.set_selected_clip_ids((value,) if value else (), anchor=value)

    @property
    def selected_clip_ids(self):
        return getattr(self, '_selected_clip_ids', ())

    def set_selected_clip_ids(self, ids, *, anchor=None, keep_anchor=False):
        ids = reconcile_group_ids(self.project, ids)
        if anchor is None:
            anchor = self.selection if keep_anchor else (ids[0] if ids else '')
        if ids and anchor not in ids:
            anchor = ids[0]
        previous = (self.selected_clip_ids, self.selection)
        self._selected_clip_ids, self._selection = ids, anchor
        if previous != (ids, anchor):
            self.selection_generation = getattr(self, 'selection_generation', 0) + 1
            if hasattr(self, 'invalidate_review_selection') and hasattr(self, 'assistant_job'):
                self.invalidate_review_selection()
        if hasattr(self, 'timeline'):
            self.timeline.selected_clip_ids = ids
            self.timeline.selection = anchor
        if hasattr(self, 'shortcuts'):
            self.shortcuts.update_enabled()

    def clear_clip_selection(self, keep_anchor=False):
        self.set_selected_clip_ids((), keep_anchor=keep_anchor)

    def reconcile_clip_selection(self):
        # Undo replaces the Project too, but keeps this editor session. A new
        # editor/session must not inherit same-ID selections from another file.
        token = (id(self.editor), self.editor.session_id)
        if getattr(self, '_selection_editor_token', token) != token:
            self.active_selection_type = 'clip'
            self.effect_clip_selection = self.timeline.effect_clip_selection = ''
            self.overlay_selection = self.timeline.overlay_selection = ''
            self.effect_selection = ''
            self.transition_selection = self.timeline.transition_selection = ''
            self.clear_clip_selection()
        self._selection_editor_token = token
        existing = {c.id for c in self.project.clips}
        ids = tuple(cid for cid in self.selected_clip_ids if cid in existing)
        self.set_selected_clip_ids(ids, anchor=self.selection if self.selection in existing else None,
                                   keep_anchor=self.active_selection_type == 'effect')

    def selected_clip(self):
        if len(self.selected_clip_ids) != 1:
            return None
        return next((c for c in self.project.clips if c.id == self.selected_clip_ids[0]), None)

    def build_stabilization_controls(self):
        self._stabilization_draft = StabilizationSettings()
        self.stabilization_group = QGroupBox(tr('Picture stabilization'))
        self.log_stabilization_job = None
        stab_tip = tr('Reduces camera shake using translation and rotation. Disabled by default. Apply settings, then build preview to check the result.')
        stab_proc_tip = tr('Local CPU analysis covers the entire source, even after trimming. Limits: 600 seconds and 18,000 frames at the project frame rate. Temporary disk space is needed for a source copy and analysis proxies.')
        stab_border_tip = tr('Crop uses one fixed zoom across the entire source, including all shots. If the required zoom exceeds the cap, rendering stops: reduce strength, raise the cap or choose Black. Black fills exposed edges with black.')
        stab_limits_tip = tr('No optical-flow interpolation, rolling-shutter repair or motion deblur. Source files are never changed.')
        self.stabilization_group.setToolTip(stab_tip + '\n' + stab_limits_tip)
        form = QFormLayout(self.stabilization_group)
        self.stabilization_enabled = QCheckBox(tr('Enable stabilization'))
        form.addRow(self.stabilization_enabled)
        self.log_stabilization_note = QLabel(tr('Apple Log 1 · Apply checks the source. Use Build and play to analyze motion and render an SDR Rec.709 preview.'))
        self.log_stabilization_note.setWordWrap(True)
        self.log_stabilization_note.setMinimumWidth(0)
        self.log_stabilization_note.setToolTip(log_stabilization_tip())
        self.log_stabilization_note.hide()
        form.addRow(self.log_stabilization_note)
        self.stabilization_strength = QDoubleSpinBox()
        self.stabilization_strength.setRange(0, 1)
        self.stabilization_strength.setDecimals(3); self.stabilization_strength.setSingleStep(.05)
        self.stabilization_strength.setKeyboardTracking(False)
        self.stabilization_strength.setToolTip(stab_tip)
        form.addRow(tr('Stabilization strength'), self.stabilization_strength)
        self.stabilization_strength_slider = ResolveSliderBar(0.0, 1.0, 0.0, step=0.05, accent='#66c2ff')
        self.stabilization_strength_slider.setToolTip(stab_tip)
        self.stabilization_strength_slider.previewed.connect(lambda v: (self.stabilization_strength.blockSignals(True), self.stabilization_strength.setValue(v), self.stabilization_strength.blockSignals(False), self.stage_stabilization('strength', v)))
        self.stabilization_strength_slider.committed.connect(lambda v: (self.stabilization_strength.blockSignals(True), self.stabilization_strength.setValue(v), self.stabilization_strength.blockSignals(False), self.stage_stabilization('strength', v)))
        form.addRow(self.stabilization_strength_slider)
        self.stabilization_note = QLabel(stab_tip, self._hidden_notes_holder)
        self.stabilization_note.setWordWrap(True); self.stabilization_note.hide()
        self.stabilization_advanced_toggle = QCheckBox(tr('Advanced · smoothing and borders'))
        self._stabilization_tips = stab_tip, stab_proc_tip, stab_border_tip
        form.addRow(self.stabilization_advanced_toggle)
        self.stabilization_advanced = QWidget()
        advanced = QFormLayout(self.stabilization_advanced)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.stabilization_smoothing = QSpinBox(); self.stabilization_smoothing.setRange(1, 120)
        self.stabilization_smoothing.setKeyboardTracking(False)
        advanced.addRow(tr('Smoothing radius · frames'), self.stabilization_smoothing)
        self.stabilization_max_zoom = QDoubleSpinBox(); self.stabilization_max_zoom.setRange(1, 1.5)
        self.stabilization_max_zoom.setDecimals(3); self.stabilization_max_zoom.setSingleStep(.01)
        self.stabilization_max_zoom.setKeyboardTracking(False)
        self.stabilization_max_zoom.setToolTip(stab_border_tip)
        advanced.addRow(tr('Maximum crop zoom · ×'), self.stabilization_max_zoom)
        self.stabilization_border = QComboBox()
        self.stabilization_border.addItem(tr('Crop · bounded zoom'), 'crop')
        self.stabilization_border.addItem(tr('Black · retain frame'), 'black')
        self.stabilization_border.setToolTip(stab_border_tip + '\n' + stab_limits_tip)
        advanced.addRow(tr('Stabilization borders'), self.stabilization_border)
        self.stabilization_border_note = QLabel(stab_border_tip, self._hidden_notes_holder)
        self.stabilization_border_note.setWordWrap(True); self.stabilization_border_note.hide()
        limits = QLabel(stab_limits_tip, self._hidden_notes_holder)
        limits.setWordWrap(True); limits.hide()
        self.stabilization_processing_note = QLabel(stab_proc_tip, self._hidden_notes_holder)
        self.stabilization_processing_note.setWordWrap(True); self.stabilization_processing_note.hide()
        form.addRow(self.stabilization_advanced); self.stabilization_advanced.hide()
        self.stabilization_advanced_toggle.toggled.connect(self.stabilization_advanced.setVisible)
        self.apply_stabilization_button = self._button(tr('Apply stabilization'), self.apply_stabilization)
        self.reset_stabilization_button = self._button(tr('Reset stabilization'), self.reset_stabilization)
        form.addRow(self.apply_stabilization_button); form.addRow(self.reset_stabilization_button)
        self.stabilization_enabled.toggled.connect(lambda value: self.stage_stabilization('enabled', value))
        self.stabilization_strength.valueChanged.connect(lambda value: (self.stabilization_strength_slider.set_value(value), self.stage_stabilization('strength', value)))
        self.stabilization_smoothing.valueChanged.connect(lambda value: self.stage_stabilization('smoothing', value))
        self.stabilization_max_zoom.valueChanged.connect(lambda value: self.stage_stabilization('max_zoom', value))
        self.stabilization_border.currentIndexChanged.connect(lambda _: self.stage_stabilization('border', self.stabilization_border.currentData()))
        return self.stabilization_group

    def refresh_stabilization_controls(self):
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        available = bool(c and self.project.is_video_track(c.track) and media and media.has_video)
        self.stabilization_group.setEnabled(available)
        is_log = available and 'apple_log_bt2020' in (c.grade.input_encoding, media.input_encoding)
        self.log_stabilization_note.setVisible(is_log)
        basic, processing, borders = self._stabilization_tips
        limits = log_stabilization_tip() if is_log else processing
        self.stabilization_enabled.setToolTip(tr('{a}\n{b}', a=basic, b=limits))
        self.stabilization_advanced_toggle.setToolTip(tr('{a}\n{b}', a=borders, b=limits))
        self.stabilization_smoothing.setToolTip(
            tr('Smoothing radius in source frames. Apple Log 1 requires normal speed.') if is_log else
            tr('Radius in source-grid frames at the project frame rate. The same source-wide motion path is used after trim, split or playback-speed edits.'))
        self._stabilization_draft = copy.deepcopy(c.stabilization) if c else StabilizationSettings()
        settings = self._stabilization_draft
        self.stabilization_enabled.setChecked(settings.enabled)
        self.stabilization_strength.setValue(settings.strength)
        self.stabilization_strength_slider.set_value(settings.strength)
        self.stabilization_smoothing.setValue(settings.smoothing)
        self.stabilization_max_zoom.setValue(settings.max_zoom)
        self.stabilization_border.setCurrentIndex(self.stabilization_border.findData(settings.border))
        self.update_stabilization_controls()

    def update_stabilization_controls(self):
        settings = self._stabilization_draft
        self.stabilization_strength.setEnabled(settings.enabled)
        self.stabilization_strength_slider.setEnabled(settings.enabled)
        self.stabilization_advanced.setEnabled(settings.enabled)
        self.stabilization_max_zoom.setEnabled(settings.enabled and settings.border == 'crop')
        c = self.selected_parameter_clip()
        self.apply_stabilization_button.setEnabled(bool(c and settings != c.stabilization
                                                       and self.log_stabilization_job is None))
        self.reset_stabilization_button.setEnabled(bool(c and (
            c.stabilization != StabilizationSettings() or settings != StabilizationSettings())))

    def stage_stabilization(self, field, value):
        if self.loading_controls or self.selected_parameter_clip() is None:
            return
        setattr(self._stabilization_draft, field, value)
        self.update_stabilization_controls()

    def apply_stabilization(self):
        c = self.selected_parameter_clip()
        if not c or self._stabilization_draft == c.stabilization or self.log_stabilization_job:
            return
        if self._stabilization_draft.enabled and self._stabilization_draft.strength > 0:
            media = next(m for m in self.project.media if m.id == c.media_id)
            if 'apple_log_bt2020' in (c.grade.input_encoding, media.input_encoding):
                self._check_log_stabilization(c, media)
                return
        self.edit(lambda: self.editor.update_clip(c.id, stabilization=self._stabilization_draft))

    def _check_log_stabilization(self, clip, media):
        from .color_picker_source import _source_identity
        from .color_source import validate_input_assignment
        from .log_stabilization import check_space, validate_log_stabilization, verify_log_source
        from .ui_media_bins import local_import_path

        if self.jobs or not self._can_review_project():
            self.statusBar().showMessage(tr('Select a video clip and finish any current task first.'), 5000)
            return
        if self.project.is_track_edit_locked(clip.track):
            self.explain_track_edit_lock()
            return
        # Probe only the proposed edit, before pushing anything to Undo. A
        # saved project can outlive the file originally inspected at import.
        snapshot = copy.deepcopy(self.project)
        candidate = next(c for c in snapshot.clips if c.id == clip.id)
        candidate.stabilization = copy.deepcopy(self._stabilization_draft)
        source = next(m for m in snapshot.media if m.id == media.id)
        context = self._tracking_context(), self.selection_generation, project_fingerprint(self.project)
        try:
            validate_input_assignment(source, candidate.grade.input_encoding)
            validate_log_stabilization(snapshot, candidate, source)
            path = local_import_path(source.path)
            identity = _source_identity(path)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, tr('Picture stabilization'), tr_error(exc))
            return

        def check(cancel, progress):
            try:
                check_space(path, snapshot, candidate)
                verify_log_source(path, snapshot, candidate, source, cancel=cancel)
            except (OSError, RuntimeError, ValueError) as exc:
                return str(exc)
            return None

        def complete(error):
            try:
                current = (self._can_review_project() and self.selected_parameter_clip() is clip
                           and self._stabilization_draft == candidate.stabilization
                           and context == (self._tracking_context(), self.selection_generation,
                                           project_fingerprint(self.project))
                           and _source_identity(path) == identity)
            except (OSError, RuntimeError, ValueError):
                current = False
            if not current:
                self.statusBar().showMessage(tr('Stabilization was not applied. The source, selection or project changed.'), 7000)
                return
            if error is not None:
                QMessageBox.warning(self, tr('Picture stabilization'), tr_error(error))
                return
            self.edit(lambda: self.editor.update_clip(clip.id, stabilization=candidate.stabilization))

        self.start_job(tr('Checking Apple Log 1 for stabilization…'), check, complete, 'log_stabilization',
                       before_start=lambda job: job.finished.connect(self.update_stabilization_controls))
        self.update_stabilization_controls()

    def reset_stabilization(self):
        c = self.selected_parameter_clip()
        if not c:
            return
        if c.stabilization != StabilizationSettings():
            self.edit(lambda: self.editor.update_clip(c.id, stabilization=StabilizationSettings()))
        else:
            self.refresh_inspector()

    def build_restoration_controls(self):
        self._restoration_draft = RestorationSettings()
        self.restoration_group = QGroupBox(tr('Quality restoration'))
        rest_note = tr('Local, conservative processing of each frame: deblock, denoise, then sharpen. Disabled by default; 0 skips a step. Apply, then use Before / After preview.')
        rest_warn = tr('Deblock and denoise can soften real detail. Sharpening can amplify noise and halos. Start with low strengths.')
        rest_limits = tr('No AI, super-resolution or recovery of lost detail. This spatial method does not analyze motion or guarantee flicker-free video. Start low and check moving footage. Source files stay unchanged.')
        self.restoration_group.setToolTip(rest_note + '\n' + rest_warn + '\n' + rest_limits)
        form = QFormLayout(self.restoration_group)
        self.restoration_enabled = QCheckBox(tr('Enable quality restoration'))
        self.restoration_enabled.setToolTip(tr('Turn off to bypass restoration while retaining all three strengths. Apply to update preview and export.') + '\n' + rest_note)
        form.addRow(self.restoration_enabled)
        self.restoration_spins = {}
        self.restoration_sliders = {}
        labels = {'deblock': tr('Deblock'), 'denoise': tr('Denoise'), 'sharpen': tr('Sharpen')}
        hints = {
            'deblock': tr('Soften small compression-block edges. Start low to protect texture.'),
            'denoise': tr('Reduce fine noise within each frame. Higher values can soften texture.'),
            'sharpen': tr('Add gentle edge contrast. Higher values can emphasize noise and halos.'),
        }
        for name, label in labels.items():
            control = QDoubleSpinBox()
            control.setRange(0, 1); control.setDecimals(3); control.setSingleStep(.05)
            control.setKeyboardTracking(False); control.setToolTip(hints[name])
            control.setAccessibleName(label)
            self.restoration_spins[name] = control
            setattr(self, f'restoration_{name}', control)
            form.addRow(label, control)
            slider = ResolveSliderBar(0.0, 1.0, 0.0, step=0.05, accent='#54e0b8')
            slider.setToolTip(hints[name])
            slider.previewed.connect(lambda v, n=name, c=control: (c.blockSignals(True), c.setValue(v), c.blockSignals(False), self.stage_restoration(n, v)))
            slider.committed.connect(lambda v, n=name, c=control: (c.blockSignals(True), c.setValue(v), c.blockSignals(False), self.stage_restoration(n, v)))
            self.restoration_sliders[name] = slider
            form.addRow(slider)
            control.valueChanged.connect(lambda value, name=name, s=slider: (s.set_value(value), self.stage_restoration(name, value)))
        self.restoration_note = QLabel(rest_note, self._hidden_notes_holder)
        self.restoration_note.setWordWrap(True); self.restoration_note.hide()
        self.restoration_warning_note = QLabel(rest_warn, self._hidden_notes_holder)
        self.restoration_warning_note.setWordWrap(True); self.restoration_warning_note.hide()
        self.restoration_limits_note = QLabel(rest_limits, self._hidden_notes_holder)
        self.restoration_limits_note.setWordWrap(True); self.restoration_limits_note.hide()
        self.apply_restoration_button = self._button(tr('Apply restoration'), self.apply_restoration)
        self.reset_restoration_button = self._button(tr('Reset restoration'), self.reset_restoration)
        form.addRow(self.apply_restoration_button); form.addRow(self.reset_restoration_button)
        self.restoration_enabled.toggled.connect(lambda value: self.stage_restoration('enabled', value))
        return self.restoration_group

    def sync_restoration_shortcut(self):
        self.restoration_shortcut.setVisible(
            self.workspace_mode == 'simple' and self.restoration_group.isEnabled())

    def show_restoration_controls(self):
        clip = self.selected_parameter_clip()
        if (self.closing or not self.restoration_shortcut.isVisible()
                or clip is None or not self.restoration_group.isEnabled()):
            return
        editor, clip_id, epoch = self.editor, clip.id, self._preview_tab_epoch
        self.inspector_tabs.setCurrentIndex(0)

        def reveal():
            current = self.selected_parameter_clip()
            if (self.closing or self.editor is not editor or current is None or current.id != clip_id
                    or epoch != self._preview_tab_epoch
                    or self.workspace_mode != 'simple' or self.inspector_tabs.currentIndex() != 0
                    or not self.inspector.isVisible() or not self._preview_tab_is_current()):
                return
            self.inspector.ensureWidgetVisible(self.restoration_enabled, 0, 12)
            self.restoration_enabled.setFocus(Qt.FocusReason.ShortcutFocusReason)

        QTimer.singleShot(0, self, reveal)

    def refresh_restoration_controls(self):
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        available = bool(c and self.project.is_video_track(c.track) and media and media.has_video)
        self.restoration_group.setEnabled(available)
        self.sync_restoration_shortcut()
        self._restoration_draft = copy.deepcopy(c.restoration) if c else RestorationSettings()
        self.restoration_enabled.setChecked(self._restoration_draft.enabled)
        for name, control in self.restoration_spins.items():
            val = getattr(self._restoration_draft, name)
            control.setValue(val)
            if name in getattr(self, 'restoration_sliders', {}):
                self.restoration_sliders[name].set_value(val)
        self.update_restoration_controls()

    def update_restoration_controls(self):
        settings = self._restoration_draft
        for name, control in self.restoration_spins.items():
            control.setEnabled(settings.enabled)
            if name in getattr(self, 'restoration_sliders', {}):
                self.restoration_sliders[name].setEnabled(settings.enabled)
        c = self.selected_parameter_clip()
        self.apply_restoration_button.setEnabled(bool(c and settings != c.restoration))
        self.reset_restoration_button.setEnabled(bool(c and (
            c.restoration != RestorationSettings() or settings != RestorationSettings())))

    def stage_restoration(self, field, value):
        if self.loading_controls:
            return
        setattr(self._restoration_draft, field, value)
        self.update_restoration_controls()

    def apply_restoration(self):
        c = self.selected_parameter_clip()
        if not c or self._restoration_draft == c.restoration:
            return
        self.edit(lambda: self.editor.update_clip(c.id, restoration=self._restoration_draft))

    def reset_restoration(self):
        c = self.selected_parameter_clip()
        if not c:
            return
        if c.restoration != RestorationSettings():
            self.edit(lambda: self.editor.update_clip(c.id, restoration=RestorationSettings()))
        else:
            self.refresh_inspector()

    def build_transform_controls(self):
        self.transform_group = QGroupBox(tr('Picture transform'))
        tr_tip = tr('Static, centered on the fitted canvas. X/Y move in project pixels; positive rotation is clockwise. Outside is black, not transparent by default. Enable compositing below to reveal lower video. Build preview to see changes.')
        comp_tip = tr('Transparency reveals only the transformed canvas exterior, not fit/pad black bars; source alpha is ignored. Opacity affects the whole picture, including at zero; audio stays unchanged.')
        comp_apply_tip = tr('Transform and compositing apply separately. Applying or resetting either refreshes other unapplied values.')
        self.transform_group.setToolTip(tr_tip + '\n' + comp_tip)
        form = QFormLayout(self.transform_group)

        # Quick picture action chips
        quick_tr = QHBoxLayout(); quick_tr.setSpacing(3); quick_tr.setContentsMargins(0, 0, 0, 0)
        for label, cb, tip in (
            (tr('Canvas box'), self.toggle_canvas_gizmo, tr('On-canvas transform box: drag to move, corner-scale, or rotate the selected clip. Double-click to reset; hold Alt to bypass snapping.')),
            (tr('Flip H'), lambda: self.transform_mirror_x.toggle(), tr('Mirror horizontal')),
            (tr('90°'), lambda: self.transform_spins['rotation'].setValue(((self.transform_spins['rotation'].value() + 90 + 180) % 360) - 180), tr('Rotate +90° clockwise')),
            (tr('Reset'), self.reset_transform, tr('Reset transform')),
        ):
            chip = self._button(label, cb)
            chip.setObjectName('soundCatChip')
            chip.setMinimumWidth(0)
            chip.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            chip.setToolTip(tip)
            quick_tr.addWidget(chip, 1)
        form.addRow(quick_tr)

        self.transform_spins = {}
        self.transform_sliders = {}
        slider_specs = {
            'scale': (0.1, 4.0, 1.0, 0.05, '#9c7dff'),
            'rotation': (-180.0, 180.0, 0.0, 1.0, '#66bfff'),
        }
        for key, label, low, high, step, default in (
                ('scale', 'Scale', .1, 4, .05, 1),
                ('rotation', 'Rotation · °', -180, 180, 1, 0),
                ('x', 'Position X · px', -16384, 16384, 1, 0),
                ('y', 'Position Y · px', -16384, 16384, 1, 0)):
            spin = QDoubleSpinBox(); spin.setRange(low, high); spin.setDecimals(2)
            spin.setSingleStep(step); spin.setValue(default); spin.setKeyboardTracking(False)
            spin.setToolTip(tr_tip)
            self.transform_spins[key] = spin; form.addRow(tr(label), spin)
            if key in slider_specs:
                slo, shi, sneut, sstep, sacc = slider_specs[key]
                slider = ResolveSliderBar(slo, shi, sneut, step=sstep, accent=sacc)
                slider.setToolTip(tr('Drag to adjust; double-click to reset to default.'))
                slider.previewed.connect(lambda v, sp=spin: (sp.blockSignals(True), sp.setValue(v), sp.blockSignals(False), self.update_transform_buttons()))
                slider.committed.connect(lambda v, sp=spin: (sp.blockSignals(True), sp.setValue(v), sp.blockSignals(False), self.update_transform_buttons()))
                self.transform_sliders[key] = slider
                form.addRow(slider)
                spin.valueChanged.connect(lambda v, sl=slider: (sl.set_value(v), self.update_transform_buttons()))
            else:
                spin.valueChanged.connect(self.update_transform_buttons)
        self.transform_mirror_x = QCheckBox(tr('Mirror horizontal'))
        self.transform_mirror_y = QCheckBox(tr('Mirror vertical'))
        for control in (self.transform_mirror_x, self.transform_mirror_y):
            control.setToolTip(tr_tip)
            form.addRow(control); control.toggled.connect(self.update_transform_buttons)
        self.transform_note = QLabel(tr_tip, self._hidden_notes_holder)
        self.transform_note.setWordWrap(True); self.transform_note.hide()
        tr_btns = QHBoxLayout(); tr_btns.setSpacing(4); tr_btns.setContentsMargins(0, 0, 0, 0)
        self.apply_transform_button = self._button(tr('Apply transform'), self.apply_transform)
        self.reset_transform_button = self._button(tr('Reset transform'), self.reset_transform)
        for btn in (self.apply_transform_button, self.reset_transform_button):
            btn.setMinimumWidth(0); btn.setStyleSheet('padding: 4px 6px;')
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setToolTip(comp_apply_tip)
        tr_btns.addWidget(self.apply_transform_button, 1); tr_btns.addWidget(self.reset_transform_button, 1)
        form.addRow(tr_btns)

        self.composite_opacity = QDoubleSpinBox()
        self.composite_opacity.setRange(0, 100); self.composite_opacity.setDecimals(1)
        self.composite_opacity.setSuffix(' %')
        self.composite_opacity.setSingleStep(5); self.composite_opacity.setValue(100)
        self.composite_opacity.setKeyboardTracking(False)
        self.composite_opacity.setToolTip(comp_tip)
        form.addRow(tr('Picture opacity'), self.composite_opacity)
        self.composite_opacity_slider = ResolveSliderBar(0.0, 100.0, 100.0, step=1.0, accent='#b99eff')
        self.composite_opacity_slider.setToolTip(comp_tip)
        self.composite_opacity_slider.previewed.connect(lambda v: (self.composite_opacity.blockSignals(True), self.composite_opacity.setValue(v), self.composite_opacity.blockSignals(False), self._composite_opacity_changed()))
        self.composite_opacity_slider.committed.connect(lambda v: (self.composite_opacity.blockSignals(True), self.composite_opacity.setValue(v), self.composite_opacity.blockSignals(False), self._composite_opacity_changed()))
        form.addRow(self.composite_opacity_slider)
        self.composite_transparent_outside_transform = QCheckBox(tr('Transparent outside transform'))
        self.composite_transparent_outside_transform.setToolTip(tr('Reveal lower video outside transformed canvas') + '\n' + comp_tip)
        form.addRow(self.composite_transparent_outside_transform)
        self.composite_note = QLabel(comp_tip, self._hidden_notes_holder)
        self.composite_note.setWordWrap(True); self.composite_note.hide()
        self.composite_apply_note = QLabel(comp_apply_tip, self._hidden_notes_holder)
        self.composite_apply_note.setWordWrap(True); self.composite_apply_note.hide()
        comp_btns = QHBoxLayout(); comp_btns.setSpacing(4); comp_btns.setContentsMargins(0, 0, 0, 0)
        self.apply_composite_button = self._button(tr('Apply compositing'), self.apply_composite)
        self.reset_composite_button = self._button(tr('Reset compositing'), self.reset_composite)
        for btn in (self.apply_composite_button, self.reset_composite_button):
            btn.setMinimumWidth(0); btn.setStyleSheet('padding: 4px 6px;')
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
            btn.setToolTip(comp_apply_tip)
        comp_btns.addWidget(self.apply_composite_button, 1); comp_btns.addWidget(self.reset_composite_button, 1)
        form.addRow(comp_btns)
        self.composite_transparent_outside_transform.toggled.connect(self.update_composite_buttons)
        self.composite_opacity.valueChanged.connect(lambda v: (self.composite_opacity_slider.set_value(v), self._composite_opacity_changed()))
        extra_btns = QHBoxLayout(); extra_btns.setSpacing(4); extra_btns.setContentsMargins(0, 0, 0, 0)
        self.motion_button = self._button(tr('Animate picture…'), self.open_clip_motion)
        self.pip_layout_button = self._button(tr('PiP & Split-Screen…'), self.open_pip_layout)
        for btn in (self.motion_button, self.pip_layout_button):
            btn.setMinimumWidth(0); btn.setStyleSheet('padding: 4px 6px;')
            btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        extra_btns.addWidget(self.motion_button, 1); extra_btns.addWidget(self.pip_layout_button, 1)
        form.addRow(extra_btns)
        return self.transform_group

    def open_pip_layout(self):
        from .ui_pip_layout import PipLayoutDialog
        clip = self._picture_transform_clip()
        if clip is None:
            self.statusBar().showMessage(tr('Select a video clip on the timeline to arrange PiP / Split-Screen.'), 5000)
            return
        dialog = PipLayoutDialog(self, clip, parent=self)
        dialog.exec()

    def open_clip_motion(self):
        from .ui_clip_motion import ClipMotionDialog
        clip = self._picture_transform_clip()
        if not self._picture_controls_current(clip):
            return
        previous = getattr(self, 'motion_dialog', None)
        if previous is not None:
            previous.reject()
        try:
            self.motion_dialog = ClipMotionDialog(self)
        except ValueError as exc:
            QMessageBox.warning(self, tr('Picture animation'), tr(str(exc)))
            return
        self.motion_dialog.show()

    def _picture_transform_clip(self):
        clip = self.selected_parameter_clip()
        if self.active_selection_type != 'clip' or not clip or not self.project.is_video_track(clip.track):
            return None
        return clip if any(m.id == clip.media_id and m.has_video for m in self.project.media) else None

    def _picture_controls_token(self, clip):
        return (id(self.editor), self.editor.session_id, self.editor.revision,
                id(self.project), self.selection_generation, clip.id if clip else None)

    def _picture_controls_current(self, clip):
        return bool(clip and getattr(self, '_picture_display_token', None)
                    == self._picture_controls_token(clip))

    def staged_transform(self):
        c = self.selected_parameter_clip()
        displayed = getattr(self, '_transform_display_values', {})
        same_clip = c is not None and getattr(self, '_transform_display_clip', None) == c.id
        # Preserve loaded values beyond the control's display precision unless
        # that particular field changed. Toggling a mirror must not round scale.
        values = {key: (getattr(c.transform, key) if same_clip and spin.value() == displayed.get(key)
                        else spin.value()) for key, spin in self.transform_spins.items()}
        if c is not None and c.motion_keyframes:
            values.update({key: getattr(c.transform, key) for key in ('x', 'y', 'scale')})
        return ClipTransform(**values, mirror_x=self.transform_mirror_x.isChecked(),
                             mirror_y=self.transform_mirror_y.isChecked())

    def refresh_transform_controls(self):
        c = self.selected_parameter_clip()
        self.transform_group.setEnabled(self._picture_transform_clip() is not None)
        settings = c.transform if c else ClipTransform()
        for key, spin in self.transform_spins.items():
            val = getattr(settings, key)
            spin.setValue(val)
            enabled = not (c and c.motion_keyframes and key in ('x', 'y', 'scale'))
            spin.setEnabled(enabled)
            if key in getattr(self, 'transform_sliders', {}):
                self.transform_sliders[key].set_value(val)
                self.transform_sliders[key].setEnabled(enabled)
        self.transform_mirror_x.setChecked(settings.mirror_x)
        self.transform_mirror_y.setChecked(settings.mirror_y)
        self._transform_display_clip = c.id if c else None
        self._transform_display_values = {key: spin.value() for key, spin in self.transform_spins.items()}
        self._picture_display_token = self._picture_controls_token(self._picture_transform_clip())
        self.motion_button.setToolTip(tr('Animated values are owned by picture keys. Rotation and mirrors remain static.') if c and c.motion_keyframes else '')
        self.refresh_composite_controls()
        self.update_transform_buttons()
        self._sync_canvas_gizmo()

    def toggle_canvas_gizmo(self, *_):
        if hasattr(self, 'canvas_gizmo_button'):
            # If triggered from command palette rather than direct button click, toggle checked state.
            sender = self.sender()
            if sender is not self.canvas_gizmo_button:
                self.canvas_gizmo_button.setChecked(not self.canvas_gizmo_button.isChecked())
        self._sync_canvas_gizmo()

    def _preview_gizmo_transform(self, tr_val: ClipTransform):
        if not hasattr(self, 'transform_spins'):
            return
        for key, spin in self.transform_spins.items():
            val = getattr(tr_val, key)
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
            if key in getattr(self, 'transform_sliders', {}):
                self.transform_sliders[key].set_value(val)

    def _commit_gizmo_transform(self, tr_val: ClipTransform):
        c = self._picture_transform_clip()
        if c is None or not self._picture_controls_current(c):
            self.refresh_transform_controls()
            return
        if self.project.is_track_edit_locked(c.track):
            self.refresh_transform_controls()
            return
        if tr_val != c.transform:
            self.edit(lambda: self.editor.update_clip(c.id, transform=tr_val))

    def _reset_gizmo_transform(self):
        self.reset_transform()

    def _sync_canvas_gizmo(self):
        if not hasattr(self, 'video') or not hasattr(self.video, 'configure_transform_gizmo'):
            return
        enabled = bool(getattr(self, 'canvas_gizmo_button', None) and self.canvas_gizmo_button.isChecked())
        c = self._picture_transform_clip()
        if hasattr(self, 'clip_quick_tools'):
            self.clip_quick_tools.playing_id = 'gizmo' if (enabled and c is not None) else ''
            self.clip_quick_tools.viewport().update()
        if hasattr(self.video, 'configure_fx_canvas_overlay'):
            sel_c = c
            fx_stk = getattr(sel_c, 'live_fx_stack', None) if sel_c is not None else None
            mkeys = getattr(sel_c, 'motion_keyframes', ()) if sel_c is not None else ()
            def _commit_fx_stack(new_stk, _cid=sel_c.id if sel_c is not None else None):
                if _cid is not None:
                    self.edit(lambda: self.editor.update_clip(_cid, live_fx_stack=new_stk))
            self.video.configure_fx_canvas_overlay(
                stack=fx_stk,
                motion_keyframes=mkeys,
                project_size=(self.project.width, self.project.height),
                on_commit=_commit_fx_stack,
            )
        if hasattr(self.video, 'configure_mask_canvas_overlay'):
            sel_m = getattr(c, 'mask', None) if c is not None else None
            def _commit_mask(new_mask, _cid=c.id if c is not None else None):
                if _cid is not None:
                    self.edit(lambda: self.editor.update_clip(_cid, mask=new_mask))
            self.video.configure_mask_canvas_overlay(mask=sel_m, on_commit=_commit_mask)
        if not enabled or c is None:
            self.video.configure_transform_gizmo(enabled=False)
            return
        locked = self.project.is_track_edit_locked(c.track)
        self.video.configure_transform_gizmo(
            enabled=True,
            transform=c.transform,
            project_size=(self.project.width, self.project.height),
            allow_move_scale=not bool(c.motion_keyframes),
            read_only=locked,
            on_preview=self._preview_gizmo_transform,
            on_commit=self._commit_gizmo_transform,
            on_reset=self._reset_gizmo_transform,
        )

    def update_transform_buttons(self, *_):
        if not hasattr(self, 'apply_transform_button'): return
        c = self._picture_transform_clip(); valid = self._picture_controls_current(c)
        staged = self.staged_transform()
        self.apply_transform_button.setEnabled(valid and staged != c.transform)
        reset = ClipTransform(x=c.transform.x, y=c.transform.y, scale=c.transform.scale) if valid and c.motion_keyframes else ClipTransform()
        self.reset_transform_button.setEnabled(valid and (staged != reset or c.transform != reset))

    def apply_transform(self):
        c = self._picture_transform_clip()
        if not self._picture_controls_current(c):
            self.refresh_transform_controls(); return
        settings = self.staged_transform()
        auto_kf = bool(
            hasattr(self, 'inline_clip_anim_card')
            and self.inline_clip_anim_card.auto_kf_toggle.isChecked()
        )
        if auto_kf or c.motion_keyframes:
            local_f = max(0, min(c.duration - 1, int(self.timeline.playhead - c.start)))
            easing = str(self.inline_clip_anim_card.auto_kf_easing.currentData() or 'ease_in_out') if hasattr(self, 'inline_clip_anim_card') else 'ease_in_out'
            self.edit(lambda: self.editor.upsert_motion_keyframe_at(
                c.id, local_f, x=settings.x, y=settings.y, scale=settings.scale, interpolation=easing,
            ))
            if hasattr(self, 'quick_monitor'):
                self.quick_monitor.refresh_live_frame()
            return
        if settings != c.transform:
            self.edit(lambda: self.editor.update_clip(c.id, transform=settings))
            if hasattr(self, 'quick_monitor'):
                self.quick_monitor.refresh_live_frame()

    def reset_transform(self):
        c = self._picture_transform_clip()
        if not self._picture_controls_current(c):
            self.refresh_transform_controls(); return
        reset = ClipTransform(x=c.transform.x, y=c.transform.y, scale=c.transform.scale) if c.motion_keyframes else ClipTransform()
        if c.transform != reset:
            self.edit(lambda: self.editor.update_clip(c.id, transform=reset))
        else:
            self.refresh_transform_controls()

    def staged_composite(self):
        clip = self._picture_transform_clip()
        opacity = self.composite_opacity.value() / 100
        if (self._picture_controls_current(clip)
                and not getattr(self, '_composite_opacity_dirty', False)):
            # A checkbox change must not round an exact saved opacity to the
            # percentage display's single decimal place.
            opacity = clip.composite.opacity
        if clip and clip.motion_keyframes:
            opacity = clip.composite.opacity
        return ClipComposite(self.composite_transparent_outside_transform.isChecked(), opacity,
                             split_side=clip.composite.split_side if clip else None,
                             blend_mode=clip.composite.blend_mode if clip else 'normal')

    def refresh_composite_controls(self):
        clip = self._picture_transform_clip()
        settings = clip.composite if clip else ClipComposite()
        self._refreshing_composite = True
        try:
            self.composite_opacity.setValue(settings.opacity * 100)
            if hasattr(self, 'composite_opacity_slider'):
                self.composite_opacity_slider.set_value(settings.opacity * 100)
            self.composite_transparent_outside_transform.setChecked(settings.transparent_outside_transform)
        finally:
            self._refreshing_composite = False
        self.composite_opacity.setEnabled(not bool(clip and clip.motion_keyframes))
        if hasattr(self, 'composite_opacity_slider'):
            self.composite_opacity_slider.setEnabled(not bool(clip and clip.motion_keyframes))
        self._composite_opacity_dirty = False
        self.update_composite_buttons()

    def _composite_opacity_changed(self, *_):
        if not getattr(self, '_refreshing_composite', False):
            self._composite_opacity_dirty = True
        self.update_composite_buttons()

    def update_composite_buttons(self, *_):
        if not hasattr(self, 'apply_composite_button'): return
        clip = self._picture_transform_clip()
        valid = self._picture_controls_current(clip)
        staged = self.staged_composite()
        self.apply_composite_button.setEnabled(valid and staged != clip.composite)
        reset = ClipComposite(opacity=clip.composite.opacity) if valid and clip.motion_keyframes else ClipComposite()
        self.reset_composite_button.setEnabled(valid and (staged != reset or clip.composite != reset))

    def apply_composite(self):
        clip = self._picture_transform_clip()
        if not self._picture_controls_current(clip):
            self.refresh_transform_controls(); return
        settings = self.staged_composite()
        auto_kf = bool(
            hasattr(self, 'inline_clip_anim_card')
            and self.inline_clip_anim_card.auto_kf_toggle.isChecked()
        )
        if auto_kf:
            local_f = max(0, min(clip.duration - 1, int(self.timeline.playhead - clip.start)))
            easing = str(self.inline_clip_anim_card.auto_kf_easing.currentData() or 'ease_in_out')
            self.edit(lambda: self.editor.upsert_motion_keyframe_at(
                clip.id, local_f, opacity=self.composite_opacity.value() / 100.0, interpolation=easing,
            ))
            if hasattr(self, 'quick_monitor'):
                self.quick_monitor.refresh_live_frame()
            return
        if settings != clip.composite:
            self.edit(lambda: self.editor.update_clip(clip.id, composite=settings))
            if hasattr(self, 'quick_monitor'):
                self.quick_monitor.refresh_live_frame()

    def reset_composite(self):
        clip = self._picture_transform_clip()
        if not self._picture_controls_current(clip):
            self.refresh_transform_controls(); return
        reset = ClipComposite(opacity=clip.composite.opacity) if clip.motion_keyframes else ClipComposite()
        if clip.composite != reset:
            self.edit(lambda: self.editor.update_clip(clip.id, composite=reset))
        else:
            self.refresh_transform_controls()

    def refresh(self):
        self.refresh_track_choice()
        from .ui_preview_selection import refresh_selection
        refresh_selection(self)
        self.refresh_clip_clipboard()
        self.refresh_source_audio_separation()
        self.refresh_source_audio_reattach()
        self.refresh_linked_av()
        self.reconcile_clip_selection()
        transition = self.selected_video_transition()
        self.timeline.transition_selection = transition.id if transition else ""
        self.refresh_media_browser()
        self.timeline.set_project(self.project, self.selection if self.active_selection_type in ("clip", "effect") else "", self.selected_clip_ids)
        self.audio_meter.set_project(self.project, self.timeline.playhead,
                                     self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
        fmt_prefix = (tr('Auto-match first clip') + ' · ') if getattr(self.project, 'auto_match_first_clip', False) and not self.project.clips else ''
        fmt_text = f'{fmt_prefix}{self.project.width} × {self.project.height}  ·  {float(self.project.fps):g} fps  ·  Rec.709 SDR'
        self.format_label.setText(fmt_text)
        self.canvas_preset_choice.setToolTip(
            f'{fmt_text}\n{tr("Switch project canvas aspect ratio and resolution (Undo supported).")}'
        )
        self._sync_canvas_preset_combo()
        self.scrub.blockSignals(True); self.scrub.setRange(0, max(0, self.project.duration_frames - 1)); self.scrub.blockSignals(False)
        self.seek_frame(self.timeline.playhead)
        self.refresh_inspector()
        self.refresh_captions()
        self.refresh_effects()
        self.refresh_fx_track_clip_editor()
        self._refresh_compound_group_toolbar()
        self.refresh_ai()
        self.refresh_workspace_notice()
        if self.source_viewer_dialog is not None:
            self.source_viewer_dialog.check_current()
        if self.audio_analysis_dialog is not None:
            self.audio_analysis_dialog.check_current()
        if self.master_gain_dialog is not None:
            self.master_gain_dialog.check_current()
        if self.ripple_delete_dialog is not None:
            self.ripple_delete_dialog.check_current()
        if self.gap_close_dialog is not None:
            self.gap_close_dialog.check_current()
        self.refresh_timeline_markers()
        title = self.project_path.name if self.project_path else self.project.name
        self.setWindowTitle(f'{"● " if self.dirty else ""}{title} — {display_name()}')
        if getattr(self, 'range_preview_dialog', None) is not None:
            self.range_preview_dialog.check_current()
        if hasattr(self, 'keyframe_dock') and self.keyframe_dock.isVisible():
            self.keyframe_dock.refresh()
        self.update_playback_controls()

    def _toggle_keyframe_dock(self, checked=None):
        if not hasattr(self, 'keyframe_dock'):
            return
        show = self.keyframe_dock.isHidden() if checked is None else bool(checked)
        self.keyframe_dock.setVisible(show)
        if hasattr(self, 'keyframe_dock_button'):
            self.keyframe_dock_button.blockSignals(True)
            self.keyframe_dock_button.setChecked(show)
            self.keyframe_dock_button.blockSignals(False)
        if show:
            self.keyframe_dock.refresh()

    def _toggle_proxy_preview_mode(self, checked=None):
        enabled = self.proxy_mode_pill.isChecked() if checked is None else bool(checked)
        self.workspace_settings.setValue('proxy/enabled', enabled)
        self.proxy_mode_pill.setText(tr('Proxy') if enabled else tr('Original'))
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
            self.quick_monitor.seek(self.timeline.playhead, moved=True)
        self.statusBar().showMessage(
            tr('Preview switched to Proxy media (export always renders from originals).') if enabled
            else tr('Preview switched to Original media.'),
            4000,
        )

    def _ensure_shuttle_timer(self):
        if not hasattr(self, '_shuttle_speed'):
            self._shuttle_speed = 0
        if not hasattr(self, '_shuttle_timer'):
            self._shuttle_timer = QTimer(self)
            self._shuttle_timer.timeout.connect(self._on_shuttle_tick)

    def _apply_shuttle_speed(self, speed: int):
        self._ensure_shuttle_timer()
        self._shuttle_speed = max(-4, min(4, int(speed)))
        if self._shuttle_speed == 0:
            self._shuttle_timer.stop()
            if hasattr(self, 'statusBar'):
                self.statusBar().showMessage(tr('Shuttle paused (K)'), 2000)
            return
        # Pause normal playback while J/K/L shuttle drives frame stepping cleanly
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
        if hasattr(self, 'player'):
            self.player.pause()
        fps = max(1.0, float(self.project.fps))
        interval_ms = max(16, int(round(1000.0 / min(60.0, fps * abs(self._shuttle_speed)))))
        self._shuttle_timer.start(interval_ms)
        arrow = '▶▶' if self._shuttle_speed > 0 else '◀◀'
        if hasattr(self, 'statusBar'):
            self.statusBar().showMessage(f'{arrow} {self._shuttle_speed:+d}×', 3000)

    def _on_shuttle_tick(self):
        spd = getattr(self, '_shuttle_speed', 0)
        if spd == 0 or self.closing:
            self._shuttle_timer.stop()
            return
        step = 1 if abs(spd) == 1 else (2 if abs(spd) == 2 else 4)
        delta = step if spd > 0 else -step
        max_f = max(0, self.project.duration_frames - 1)
        nxt = max(0, min(max_f, int(self.timeline.playhead) + delta))
        if nxt == self.timeline.playhead:
            self._apply_shuttle_speed(0)
            return
        self.seek_frame(nxt)

    def shuttle_reverse(self):
        self._ensure_shuttle_timer()
        ladder = {4: 2, 2: 1, 1: 0, 0: -1, -1: -2, -2: -4, -4: -4}
        self._apply_shuttle_speed(ladder.get(self._shuttle_speed, -1))

    def shuttle_stop(self):
        self._apply_shuttle_speed(0)
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
        if hasattr(self, 'player'):
            self.player.pause()

    def shuttle_forward(self):
        self._ensure_shuttle_timer()
        ladder = {-4: -2, -2: -1, -1: 0, 0: 1, 1: 2, 2: 4, 4: 4}
        self._apply_shuttle_speed(ladder.get(self._shuttle_speed, 1))

    def refresh_inspector(self):
        self.restore_track_lock_inspector_controls()
        self.loading_controls = True
        c = self.selected_parameter_clip()
        roll_only = self.prepare_linked_roll_inspector()
        self.inspector.setEnabled(c is not None or roll_only or bool(getattr(self, 'inline_canvas_bg_card', None)))
        if hasattr(self, 'inline_canvas_bg_card'):
            self.inline_canvas_bg_card.sync_from_project()
        if hasattr(self, 'inline_clip_anim_card'):
            self.inline_clip_anim_card.sync_clip(c)
        if hasattr(self, 'inline_speed_ramp_card'):
            self.inline_speed_ramp_card.sync_clip(c)
        if hasattr(self, 'inline_voice_changer_card'):
            self.inline_voice_changer_card.sync_clip(c)
        if hasattr(self, 'audio_panel'):
            self.audio_panel.setEnabled(c is not None and not roll_only)
        for panel in self._roll_other_panels: panel.setEnabled(True)
        self.refresh_split_control()
        self.delete_clips_button.setEnabled(
            (bool(self.selected_clip_ids) and self.active_selection_type == 'clip')
            or (self.active_selection_type == 'effect_clip' and bool(self.selected_effect_track_clip()))
        )
        if len(self.selected_clip_ids) > 1:
            grouped = any(clip_group(self.project, cid) for cid in self.selected_clip_ids)
            self.clip_name.setText(tr(
                'Selected {count} clips · Grouped\nUngroup to edit separately' if grouped
                else 'Selected {count} clips · Move and delete only', count=len(self.selected_clip_ids)))
            if self.can_reattach_source_audio():
                self.clip_name.setText(tr('Selected pair · Edit → Reattach source audio…\nPreview explicitly before deleting the selected audio clip.'))
        elif c is None:
            self.clip_name.setText(tr('Select a clip'))
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        is_video_tab_ok = c is None or bool(media and media.has_video and self.project.is_video_track(c.track))
        self.inspector_tabs.setTabEnabled(1, is_video_tab_ok)
        if self.inspector_tabs.count() > 2:
            self.inspector_tabs.setTabEnabled(2, is_video_tab_ok)
        if c:
            m = next(m for m in self.project.media if m.id == c.media_id)
            self.clip_name.setText(tr('{name}\nInput: {space}', name=m.name, space=m.color_space or tr('unknown; assumed Rec.709')))
            self.start_spin.setValue(c.start); self.in_spin.setValue(c.source_in); self.duration_spin.setValue(c.duration)
            self.slip_source_edit.setValue(c.source_in)
            self.refresh_slip_range()
            self.roll_cut_spin.setValue(min(c.end, self.roll_cut_spin.maximum()))
            self.speed_edit.setText(exact_speed_text(c.speed))
            self.source_range_note.setText(tr('Selected source: [{source_in}, {source_out}) project frames', source_in=str(c.source_in), source_out=str(c.source_out)))
            self.refresh_speed_duration()
            self.grade_enabled.setChecked(c.grade.enabled)
            if hasattr(self, 'color_node_strip'):
                self.color_node_strip.sync_grade(c.grade, self.color_tabs.currentIndex())
            for key, spin in self.grade_spins.items():
                val = getattr(c.grade, key)
                spin.setValue(val)
                if key in getattr(self, 'grade_sliders', {}):
                    self.grade_sliders[key].set_value(val)
            for key, control in self.wheel_controls.items(): control.set_values(getattr(c.grade, key))
            for ex_key, ex_sl in getattr(self, 'wheel_extra_sliders', {}).items():
                ex_val = float(getattr(c.grade, ex_key, 0.0))
                ex_sl.set_value(ex_val)
                self.wheel_extra_labels[ex_key].setText(f'{ex_val:+.2f}')
            self._sync_precision_wheel()
            self.refresh_curve()
            self.lut_before_grade.setChecked(c.grade.lut_before_grade)
            self.lut_before_grade.setEnabled(bool(c.grade.lut_path))
            self.lut_label.setText(Path(c.grade.lut_path).name if c.grade.lut_path else tr('No LUT'))
            self.lut_strength.setValue(c.grade.lut_strength); self.lut_strength.setEnabled(bool(c.grade.lut_path)); self.remove_lut_button.setEnabled(bool(c.grade.lut_path))
            if hasattr(self, 'lut_strength_slider'):
                self.lut_strength_slider.set_value(c.grade.lut_strength)
                self.lut_strength_slider.setEnabled(bool(c.grade.lut_path))
            self.gain.setValue(c.gain_db); self.mute.setChecked(self.project.clip_manually_muted(c))
            self.fade_in.setMaximum(c.duration); self.fade_out.setMaximum(c.duration); self.fade_in.setValue(c.fade_in); self.fade_out.setValue(c.fade_out)
        if not c: self.refresh_curve()
        self.speech_info_button.setEnabled(bool(c and m.speech_provenance))
        self.refresh_roll_range()
        self.refresh_stabilization_controls()
        self.refresh_restoration_controls()
        self.refresh_transform_controls()
        self.refresh_frame_interpolation_controls()
        self.refresh_beauty_controls()
        self.refresh_mask_key_controls()
        self.ripple_delete_button.setEnabled(c is not None)
        self.ripple_participants_button.setEnabled(c is not None and self.active_selection_type == 'clip')
        self.loading_controls = False
        self.refresh_input_color_controls()
        self.refresh_white_balance_controls()

        self.refresh_grade_transfer_controls()
        self.window_animation_button.setEnabled(bool(c and self.active_selection_type == 'clip'
            and media and media.has_video and self.project.is_video_track(c.track)))
        self.refresh_source_audio_status()
        self.audio_gain_button.setEnabled(can_open_audio_gain(self))
        from .ui_audio_polish import refresh_audio_polish_controls
        refresh_audio_polish_controls(self, c, media)
        if self.audio_gain_dialog is not None: self.audio_gain_dialog.check_current()
        self.refresh_linked_av_controls()
        if roll_only:
            for panel in self._roll_other_panels: panel.setEnabled(False)
            self.inspector_tabs.setCurrentIndex(0)
            self.clip_name.setText(tr('Two linked A/V pairs · shared-cut roll only'))
        for lbl_name in ('audio_clip_name', 'color_clip_name', 'mask_clip_name'):
            lbl = getattr(self, lbl_name, None)
            if lbl is not None:
                text = self.clip_name.text()
                if lbl_name in ('color_clip_name', 'mask_clip_name'):
                    text = ' · '.join(p.strip() for p in text.splitlines() if p.strip())
                lbl.setText(text)
        self.refresh_track_lock_controls()
        self._refresh_clip_quick_tools(roll_only=roll_only)
        self._refresh_compound_group_toolbar()

    def update_playback_controls(self):
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.sync()
        valid = self.preview_revision == self.revision and self.loaded_preview_mode == self.preview_mode and self.project.duration_frames > 0
        if not valid:
            self.video.clear_current()
        self.scope_feed.refresh()
        self.update_reference_controls()
        self.update_preview_play_button()
        can_render = (bool(self.project.clips) and self.preview_job is None and self.export_job is None
                      and self.audio_analysis_job is None and self.log_stabilization_job is None)
        self.preview_button.setEnabled(can_render)
        self.export_button.setEnabled(can_render)
        self.cancel_button.setEnabled(self._cancelable_progress_job() is not None)
        self.asr_button.setEnabled((self.asr_source.currentIndex() == 1 or self.selected_clip() is not None)
            and not any(getattr(self,n,None) for n in ("asr_job","tts_job","assistant_job","semantic_job")))
        if hasattr(self, '_refresh_caption_quick_tools'):
            self._refresh_caption_quick_tools()
        self.caption_locate_button.setEnabled(self.selected_caption() is not None)
        self.tts_button.setEnabled(self.tts_job is None)
        self.tts_insert_button.setEnabled(self.pending_speech is not None and self.tts_job is None)
        if hasattr(self, "sticker_job"):
            self.add_original_sticker_button.setEnabled(self.sticker_job is None and self.sticker_choice.currentData() is not None)
            self.import_sticker_button.setEnabled(self.sticker_job is None)

        if hasattr(self, "source_audio_status"): self.refresh_source_audio_status()
        self.refresh_track_lock_controls()
        self.audio_gain_button.setEnabled(can_open_audio_gain(self))
        if hasattr(self, 'audio_gain_meter'):
            from .ui_audio_polish import refresh_audio_polish_controls
            c_cur = self.selected_parameter_clip()
            m_cur = next((m for m in self.project.media if c_cur and m.id == c_cur.media_id), None)
            refresh_audio_polish_controls(self, c_cur, m_cur)
        self._refresh_clip_quick_tools()
        if self.audio_gain_dialog is not None: self.audio_gain_dialog.check_current()
        if hasattr(self, 'inline_live_fx_panel'):
            self.inline_live_fx_panel.sync_clip(self.selected_parameter_clip(), getattr(self.timeline, 'playhead', 0))
        if hasattr(self, "shortcuts"): self.shortcuts.update_enabled()
        if hasattr(self, "update_tts_controls"): self.update_tts_controls()
        if hasattr(self, "sound_audition"): self.update_sound_controls()
        if hasattr(self, "ai_suggest_button"): self.update_ai_controls()

    def changed(self):
        proposal = getattr(self, "loudness_proposal_dialog", None)
        if proposal is not None:
            proposal.check_current()
        self.dirty = project_fingerprint(self.project) != self.saved_project_fingerprint
        self.revision += 1; self.player.pause()
        self.quick_monitor.stop()
        self.invalidate_preview_frame()
        message = self._unrendered_preview_hint()
        self.preview_label.setText(tr(message))
        self.refresh()
        if hasattr(self, 'smart_cache_controller') and self.smart_cache_controller is not None:
            self.smart_cache_controller.on_project_changed(self.project)
        self._update_timecode_label()
        if not self.quick_monitor.refresh_live_frame() and self.project.clips and self.isVisible():
            self.quick_monitor.seek(self.timeline.playhead, moved=True)

    def edit(self, function):
        try:
            before = (self.editor, self.editor.revision)
            result = function()
            if before != (self.editor, self.editor.revision):
                self.changed()
            return result
        except Exception as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc)); self.refresh_inspector(); self.refresh_effects(); return None

    def select_clip(self, cid):
        if hasattr(self, "invalidate_review_selection"): self.invalidate_review_selection()
        if (cid and hasattr(self, 'docked_source_monitor') and self.docked_source_monitor is not None
                and getattr(self, '_layout_mode', 'standard') != 'dual_screen'
                and not self.docked_source_monitor.isHidden()):
            self.docked_source_monitor.dismiss_preview()
        self.active_selection_type = "clip"
        self.effect_clip_selection = ""
        self.timeline.effect_clip_selection = ""
        self.timeline.transition_selection = ""
        self.caption_list.blockSignals(True); self.caption_list.setCurrentRow(-1); self.caption_list.blockSignals(False)
        self.timeline.caption_selection = ""; self.timeline.overlay_selection = ""
        self.selection = cid; self.timeline.selection = cid; self.timeline.update(); self.refresh_inspector(); self.refresh_clip_effects(); self.refresh_fx_track_clip_editor()
        self.update_playback_controls()

    def toggle_clip_selection(self, cid):
        if not any(c.id == cid for c in self.project.clips):
            return
        ids = list(self.selected_clip_ids) if self.active_selection_type == 'clip' else []
        members = reconcile_group_ids(self.project, (cid,))
        if set(members) <= set(ids):
            ids = [selected for selected in ids if selected not in members]
        else:
            ids.extend(members)
        self.active_selection_type = 'clip'
        self.caption_list.blockSignals(True); self.caption_list.setCurrentRow(-1); self.caption_list.blockSignals(False)
        self.timeline.caption_selection = ''; self.timeline.overlay_selection = ''
        self.set_selected_clip_ids(ids, anchor=self.selection if self.selection in ids else None)
        self.timeline.update(); self.refresh_inspector(); self.refresh_clip_effects()
        self.update_playback_controls()

    def _destructive_focus_blocked(self):
        app = QApplication.instance()
        if app.activeModalWidget() is not None or app.activePopupWidget() is not None:
            return True
        if getattr(getattr(self, 'shortcuts', None), '_composing', None) is not None:
            return True
        focus = QApplication.focusWidget()
        if focus is not None and (focus is self.media_browser or self.media_browser.isAncestorOf(focus)):
            return True
        if focus is not None and focus is not self:
            # A project tab is not a top-level native window. Require focus in
            # this editor's own subtree, not simply in the shared tab host.
            if not self.isAncestorOf(focus) or QtWidgets.QWidget.window(focus) is not QtWidgets.QWidget.window(self):
                return True
        while focus is not None and focus is not self:
            if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit, QAbstractSpinBox, QtWidgets.QComboBox)):
                return True
            focus = focus.parentWidget()
        return False

    def delete_active_selection(self):
        if self._destructive_focus_blocked():
            return
        focus = QApplication.focusWidget()
        if self.workspace_mode == 'simple' and (
            focus is self.overlay_keyframes
            or (focus and self.overlay_keyframes.isAncestorOf(focus))
        ):
            self.statusBar().showMessage(tr('Switch to Professional to inspect or delete the selected effect / keyframe.'), 6000)
            return
        menu = self._edit_menu
        if menu.delivering and not menu.matches(focus or self.timeline):
            return
        if not self.shortcuts.delete_focus_allowed(focus) or not self.shortcuts.enabled('edit.delete'):
            return
        if focus is self.overlay_keyframes:
            self.delete_overlay_keyframe(); return
        if self.active_selection_type == "caption": self.delete_caption()
        elif self.active_selection_type == "overlay": self.delete_overlay()
        elif self.active_selection_type == "effect_clip": self.delete_selected_effect_clip()
        elif self.active_selection_type == "effect": self.delete_clip_effect()
        elif self.active_selection_type == "transition": self.remove_selected_video_transition()
        else: self.delete_selected()

    def add_selected_media(self):
        item = self.bin.currentItem()
        if not item or item.data(Qt.ItemDataRole.UserRole) not in self.selected_media_ids(): return
        tid = self.track_choice.currentData()
        if tid is None:
            tid = self.track_choice.currentIndex()
        mid = item.data(Qt.ItemDataRole.UserRole)
        source = next((m for m in self.project.media if m.id == mid), None)
        if source is not None and tid in self.project.all_tracks and not self.project.is_track_edit_locked(tid):
            # This button appends to the selected track. Guide incompatible
            # selections without silently changing that destination or editing.
            video_target = self.project.is_video_track(tid)
            if not (source.has_video if video_target else source.has_audio):
                candidates = self.project.audio_tracks if video_target else self.project.video_tracks
                first = next((track for track in candidates if not self.project.is_track_edit_locked(track)), None)
                i = self.track_choice.findData(first) if first is not None else -1
                if i >= 0:
                    label = self.track_choice.itemText(i)
                    message = (tr('Choose an audio track in the track menu, such as {track}, then click Add again.', track=label)
                               if video_target else
                               tr('Choose a video track in the track menu, such as {track}, then click Add again.', track=label))
                else:
                    message = (tr('Unlock or add an audio track, then choose it in the track menu.')
                               if video_target else
                               tr('Unlock or add a video track, then choose it in the track menu.'))
                self.track_choice.setFocus()
                self.statusBar().showMessage(message, 8000)
                return
        was_auto = bool(getattr(self.project, 'auto_match_first_clip', False))
        prev_spec = (self.project.width, self.project.height, self.project.fps_num, self.project.fps_den)
        c = self.edit(lambda: self.editor.add_clip(mid, int(tid)))
        self._notify_auto_matched_format(was_auto, prev_spec)
        if c: self.select_clip(c.id)

    def split_selected(self):
        focus = QApplication.focusWidget()
        if self._destructive_focus_blocked(): return
        ancestor = focus
        while ancestor is not None and ancestor is not self:
            if isinstance(ancestor, QAbstractItemView): return
            ancestor = ancestor.parentWidget()
        if self.active_selection_type == 'effect_clip':
            self.split_selected_effect_clip()
            return
        kind, _ = self.split_selection_qualification()
        if kind == 'linked':
            self.open_linked_av_split()
        elif kind == 'independent':
            self.edit(lambda: self.editor.split_clip(self.selection, self.timeline.playhead))

    def delete_selected(self):
        if self.active_selection_type == 'effect_clip':
            self.delete_selected_effect_clip()
            return
        ids = self.selected_clip_ids
        if ids and self.active_selection_type == 'clip':
            if (len(ids) == 1
                    and getattr(self, 'magnetic_button', None) is not None
                    and self.magnetic_button.isChecked()
                    and self.project.video_tracks):
                c = next((item for item in self.project.clips if item.id == ids[0]), None)
                if c is not None and c.track == self.project.video_tracks[0]:
                    moved = self.edit(lambda: self.editor.magnetic_ripple_delete_v1(c.id))
                    self.selection = ''
                    self.selected_clip_ids = ()
                    self.refresh()
                    self.statusBar().showMessage(
                        tr('Magnetically deleted V1 clip and shifted {count} attached items (1 Undo).', count=int(moved or 0)),
                        4500,
                    )
                    return
            self.edit(lambda: self.editor.delete_clips_and_prune(ids))
            self.refresh()

    def ripple_delete_selected(self):
        c = self.selected_clip()
        if c:
            if (getattr(self, 'magnetic_button', None) is not None
                    and self.magnetic_button.isChecked()
                    and self.project.video_tracks
                    and c.track == self.project.video_tracks[0]):
                moved = self.edit(lambda: self.editor.magnetic_ripple_delete_v1(c.id))
                if self.selected_clip() is None:
                    self.selection = ''
                self.refresh()
                self.statusBar().showMessage(
                    tr('Magnetic V1 ripple delete synced {count} attached items (1 Undo).', count=int(moved or 0)),
                    4500,
                )
                return
            self.edit(lambda: self.editor.ripple_delete_clip(c.id))
            if self.selected_clip() is None: self.selection = ''
            self.refresh()

    def _toggle_magnetic(self, enabled):
        flag = bool(enabled)
        self.timeline.cancel_move()
        self.timeline.magnetic_enabled = flag
        if hasattr(self, 'magnetic_button'):
            self.magnetic_button.blockSignals(True)
            self.magnetic_button.setChecked(flag)
            self.magnetic_button.blockSignals(False)
        self.timeline.update()
        if flag:
            self.statusBar().showMessage(self.magnetic_action.toolTip(), 9000)

    def _toggle_magnetic_button(self):
        flag = bool(self.magnetic_button.isChecked())
        if hasattr(self, 'magnetic_action') and self.magnetic_action.isChecked() != flag:
            self.magnetic_action.setChecked(flag)
        else:
            self._toggle_magnetic(flag)

    def move_clip(self, cid, start, track):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is not None and (clip.start, clip.track) != (start, track):
            self.edit(lambda: self.editor.move_clip_smart(cid, start, track))

    def move_clip_to_new_track_ui(self, cid: str, start: int, kind: str):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None:
            return
        moved = self.edit(lambda: self.editor.move_clip_to_new_track(cid, int(start), str(kind)))
        if moved is not None:
            if kind == 'video':
                self.statusBar().showMessage(
                    tr('Auto-created Video Track V{n} (1 Undo).', n=len(self.project.video_tracks)), 4000)
            else:
                self.statusBar().showMessage(
                    tr('Auto-created Audio Track A{n} (1 Undo).', n=len(self.project.audio_tracks)), 4000)

    def on_timeline_caption_drag(self, cid: str, start: int, duration: int, layer: int):
        cap = next((c for c in self.project.captions if c.id == cid), None)
        if cap is None:
            return
        if (cap.start, cap.duration, cap.layer) == (start, duration, layer):
            return
        self.edit(lambda: self.editor.update_caption(cid, start=int(start), duration=int(duration), layer=int(layer)))
        self.select_caption(cid)

    def on_timeline_overlay_drag(self, oid: str, start: int, duration: int, z_order: int):
        ov = next((o for o in self.project.overlays if o.id == oid), None)
        if ov is None:
            return
        if (ov.start, ov.duration, ov.z_order) == (start, duration, z_order):
            return
        self.edit(lambda: self.editor.update_overlay(oid, start=int(start), duration=int(duration), z_order=int(z_order)))
        self.select_overlay(oid)

    def move_selected_clips(self, ids, delta):
        if delta and tuple(ids) == self.selected_clip_ids and self.active_selection_type == 'clip':
            self.edit(lambda: self.editor.move_clips(ids, delta))

    def set_timeline_tool_mode(self, mode: str):
        mode = mode if mode in ('select', 'razor', 'roll', 'slip', 'slide', 'rate_stretch') else 'select'
        self.timeline.set_tool_mode(mode)
        for key, attr in (
            ('select', 'select_tool_button'),
            ('razor', 'razor_tool_button'),
            ('roll', 'roll_tool_button'),
            ('slip', 'slip_tool_button'),
            ('slide', 'slide_tool_button'),
            ('rate_stretch', 'rate_stretch_tool_button'),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(mode == key)
                btn.blockSignals(False)
        messages = {
            'select': tr('Select tool active (V).'),
            'razor': tr('Razor tool active (C) — click any clip to slice.'),
            'roll': tr('Roll edit tool active (N) — drag a clip to roll its outgoing cut against the touching right clip.'),
            'slip': tr('Slip edit tool active (Y) — drag a clip horizontally to shift its source content.'),
            'slide': tr('Slide edit tool active (U) — drag a clip horizontally between touching neighbors.'),
            'rate_stretch': tr('Rate Stretch tool active (X) — drag a clip to adjust speed and duration together.'),
        }
        self.statusBar().showMessage(messages[mode], 3000)

    def _toggle_monitor_proxy_mode(self, checked: bool = False):
        enabled = bool(self.monitor_proxy_button.isChecked())
        self.workspace_settings.setValue('proxy/enabled', enabled)
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
            self.quick_monitor.seek(self.timeline.playhead, moved=True)
        self.statusBar().showMessage(
            tr('Proxy preview enabled (exports still use full-resolution originals).')
            if enabled else tr('Original full-resolution preview active.'),
            4000,
        )

    def _toggle_monitor_gpu_surface(self, checked: bool = False):
        enabled = bool(self.monitor_gpu_button.isChecked())
        ok = self.video.enable_gpu_surface(enabled)
        self.statusBar().showMessage(
            tr('Zero-copy OpenGL 3.3 GPU monitor surface active.')
            if (enabled and ok) else tr('Standard monitor surface active.'),
            4000,
        )

    def _toggle_auto_proxy_4k(self, checked: bool):
        self.workspace_settings.setValue('proxy/auto_generate_4k', bool(checked))
        self.statusBar().showMessage(
            tr('Auto-Proxy enabled for imported 4K / high-res media.')
            if checked else tr('Auto-Proxy disabled (manual proxy generation remains available).'),
            4000,
        )

    def maybe_schedule_auto_proxy(self, added_media) -> int:
        """Automatically generate non-blocking background proxies for newly imported >= 2.5K Rec.709 clips when enabled."""
        if self.closing or not added_media:
            return 0
        enabled = str(self.workspace_settings.value('proxy/auto_generate_4k', False)).lower() in ('1', 'true', 'yes', 'on')
        if not enabled:
            return 0
        from .proxy_media import ProxyMediaStore, proxy_root
        store = ProxyMediaStore(proxy_root(self.workspace_settings))
        targets = [
            m.path for m in added_media
            if getattr(m, 'has_video', False)
            and not getattr(m, 'compound_id', '')
            and getattr(m, 'input_encoding', 'rec709') == 'rec709'
            and max(int(getattr(m, 'width', 0) or 0), int(getattr(m, 'height', 0) or 0)) >= 2560
            and store.resolve(m.path) is None
        ]
        if not targets:
            return 0
        import threading
        self.statusBar().showMessage(tr('Auto-Proxy: generating background proxy for {n} high-res clip(s)…', n=len(targets)), 6000)
        def _worker():
            for src in targets:
                if self.closing:
                    return
                try:
                    store.generate(src)
                except Exception:
                    continue
        threading.Thread(target=_worker, name='cutcat-auto-proxy-4k', daemon=True).start()
        return len(targets)

    def on_timeline_transition_duration_committed(self, tid: str, new_dur: int):
        tr_obj = next((t for t in self.project.video_transitions if t.id == tid), None)
        if tr_obj is None or int(tr_obj.duration_frames) == int(new_dur):
            return
        self.edit(lambda: self.editor.update_video_transition(tid, int(new_dur), kind=tr_obj.kind))
        self.statusBar().showMessage(tr('Resized transition duration to {f} frames (1 Undo).', f=int(new_dur)), 3500)

    def on_timeline_rate_stretch(self, cid: str, new_dur: int):
        try:
            clip = self.edit(lambda: self.editor.rate_stretch_clip(cid, int(new_dur)))
            if clip is not None:
                self.statusBar().showMessage(
                    tr('Rate-stretched clip to {f}f ({spd:.2f}× · 1 Undo).', f=clip.duration, spd=float(clip.speed)),
                    4000,
                )
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def on_timeline_clip_keyframe_moved(self, cid: str, kind: str, old_frame: int, new_frame: int):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None or old_frame == new_frame:
            return
        if kind == 'motion':
            from dataclasses import replace as _dc_replace
            kfs = [
                (_dc_replace(k, frame=int(new_frame)) if int(k.frame) == int(old_frame) else k)
                for k in clip.motion_keyframes
            ]
            kfs.sort(key=lambda k: k.frame)
            self.edit(lambda: self.editor.update_clip(cid, motion_keyframes=kfs))
            self.statusBar().showMessage(tr('Retimed motion keyframe f{a} → f{b} (1 Undo).', a=old_frame, b=new_frame), 3500)
        elif kind.startswith('livefx:'):
            nid = kind.split(':', 1)[1]
            stk = getattr(clip, 'live_fx_stack', None)
            if stk is None:
                return
            node = next((n for n in stk.nodes if n.id == nid), None)
            if node is None:
                return
            new_kfs = [
                (dict(kf, frame=int(new_frame), params=dict(kf['params'])) if int(kf['frame']) == int(old_frame) else dict(kf, params=dict(kf['params'])))
                for kf in node.keyframes
            ]
            new_kfs.sort(key=lambda item: int(item['frame']))
            new_stk = stk.with_updated(nid, keyframes=tuple(new_kfs))
            self.edit(lambda: self.editor.set_clip_live_fx_stack(cid, new_stk))
            self.statusBar().showMessage(tr('Retimed Live FX keyframe f{a} → f{b} (1 Undo).', a=old_frame, b=new_frame), 3500)

    def on_timeline_fade_drag(self, cid: str, edge: str, frames: int):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None:
            return
        cur = clip.fade_in if edge == 'in' else clip.fade_out
        if cur == frames:
            return
        if edge == 'in':
            self.edit(lambda: self.editor.update_clip(cid, fade_in=int(frames)))
        else:
            self.edit(lambda: self.editor.update_clip(cid, fade_out=int(frames)))

    def on_timeline_gain_drag(self, cid: str, gain_db: float):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None or abs(float(clip.gain_db) - float(gain_db)) < 0.05:
            return
        self.edit(lambda: self.editor.update_clip(cid, gain_db=round(float(gain_db), 1)))

    def on_timeline_audio_envelope_committed(self, cid: str, keyframes):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None:
            return
        self.edit(lambda: self.editor.update_clip(cid, audio_gain_keyframes=list(keyframes)))

    def toggle_smart_render_cache(self, enabled: bool):
        if hasattr(self, 'timeline'):
            self.timeline.set_show_smart_render_bar(bool(enabled))
        if hasattr(self, 'smart_cache_controller') and self.smart_cache_controller is not None:
            self.smart_cache_controller.set_enabled(bool(enabled))
            if enabled:
                self.smart_cache_controller.on_project_changed(self.project)

    def open_neural_cache_hub_dialog(self, initial_tab: int = 0):
        from .ui_neural_cache_hub import open_neural_cache_hub_dialog
        open_neural_cache_hub_dialog(self, initial_tab=initial_tab)

    def open_pro_studio_hub_dialog(self, initial_tab: int = 0):
        from .ui_pro_studio_hub import open_pro_studio_hub_dialog
        open_pro_studio_hub_dialog(self, initial_tab=initial_tab)

    def open_publish_kit_dialog(self):
        from .ui_publish_kit import open_publish_kit_dialog
        open_publish_kit_dialog(self)

    def open_pro_upgrade_studio_dialog(self, initial_tab: int = 0):
        from .ui_pro_upgrade_studio import open_pro_upgrade_studio_dialog
        open_pro_upgrade_studio_dialog(self, initial_tab=initial_tab)

    def open_auto_movie_studio_dialog(self):
        from .ui_auto_movie_studio import open_auto_movie_studio_dialog
        open_auto_movie_studio_dialog(self)

    def open_project_exchange_dialog(self):
        from .ui_project_exchange import open_project_exchange_dialog
        open_project_exchange_dialog(self)

    def _apply_quick_speed_ramp(self, preset_key: str):
        clip = self.selected_clip()
        if clip is None:
            self.statusBar().showMessage(tr('Select a clip on the timeline first.'), 4000)
            return
        from .speed_ramp import DEFAULT_RAMP_SEGMENTS, PRESETS_BY_KEY
        preset = PRESETS_BY_KEY.get(preset_key)
        if preset is None:
            return
        try:
            self.edit(lambda: self.editor.apply_speed_ramp(
                clip.id,
                preset.points,
                segments=DEFAULT_RAMP_SEGMENTS,
                ripple=True,
            ))
            self.statusBar().showMessage(tr('Applied Speed Ramp preset "{name}" (1 Undo).', name=tr(preset.name)), 4500)
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def on_timeline_roll_tool(self, cid: str, delta: int):
        from .timeline_edit_tools import roll_adjacent_cut
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None or not delta:
            return
        right = next((c for c in self.project.clips if c.track == clip.track and c.start == clip.end), None)
        left_id, right_id = (clip.id, right.id) if right is not None else (None, None)
        if left_id is None:
            left = next((c for c in self.project.clips if c.track == clip.track and c.end == clip.start), None)
            if left is not None:
                left_id, right_id = left.id, clip.id
        if left_id is None or right_id is None:
            self.statusBar().showMessage(tr('Roll edit requires two directly adjacent clips on the same track.'), 4000)
            return
        try:
            before = self.editor.revision
            roll_adjacent_cut(self.editor, left_id, right_id, int(delta))
            if self.editor.revision != before:
                self.changed()
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def on_timeline_slip_tool(self, cid: str, delta: int):
        from .timeline_edit_tools import slip_clip_source
        try:
            before = self.editor.revision
            slip_clip_source(self.editor, cid, int(delta))
            if self.editor.revision != before:
                self.changed()
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def on_timeline_slide_tool(self, cid: str, delta: int):
        from .timeline_edit_tools import slide_clip_between_neighbors
        try:
            before = self.editor.revision
            slide_clip_between_neighbors(self.editor, cid, int(delta))
            if self.editor.revision != before:
                self.changed()
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def toggle_audio_scrub(self, *_):
        scrubber = getattr(self, 'audio_scrubber', None)
        if scrubber is None:
            return
        enabled = not scrubber.enabled
        scrubber.set_enabled(enabled)
        for widget in (getattr(self, 'audio_scrub_button', None), getattr(self, 'audio_scrub_action', None)):
            if widget is not None:
                widget.blockSignals(True)
                widget.setChecked(enabled)
                widget.blockSignals(False)
        self.statusBar().showMessage(
            tr('Audio scrubbing enabled — drag timeline ruler to audition audio grains.')
            if enabled else tr('Audio scrubbing disabled.'),
            3000,
        )

    def toggle_dual_monitors(self, *_):
        mon = getattr(self, 'docked_source_monitor', None)
        if mon is None:
            return
        show = mon.isHidden()
        if show:
            mon.refresh_media_list()
            mon.show()
            if hasattr(self, 'monitor_split'):
                total = max(600, self.monitor_split.width())
                self.monitor_split.setSizes([total // 2, total - total // 2])
        else:
            mon.stop()
            mon.hide()
        for widget in (getattr(self, 'dual_monitor_button', None), getattr(self, 'dual_monitors_action', None)):
            if widget is not None:
                widget.blockSignals(True)
                widget.setChecked(show)
                widget.blockSignals(False)

    def _active_source_three_point_args(self):
        mon = getattr(self, 'docked_source_monitor', None)
        if mon is not None and mon.isVisible() and mon.current_media_id():
            s_in, s_out = mon.source_range()
            return mon.current_media_id(), s_in, s_out
        item = self.bin.currentItem() if hasattr(self, 'bin') else None
        mid = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not mid and self.project.media:
            mid = self.project.media[0].id
        if not mid:
            return None, 0, 0
        m = next((x for x in self.project.media if x.id == mid), None)
        if m is None:
            return None, 0, 0
        dur = max(1, int(self.project.media_frames(m)))
        return m.id, 0, dur

    def three_point_insert_from_source(self):
        from .timeline_edit_tools import three_point_insert
        mid, s_in, s_out = self._active_source_three_point_args()
        if not mid:
            self.statusBar().showMessage(tr('Import media or load a clip in the Source Monitor first.'), 4000)
            return
        m = next((x for x in self.project.media if x.id == mid), None)
        track = (self.project.audio_tracks[0] if (m is not None and not m.has_video)
                 else (self.project.video_tracks[0] if self.project.video_tracks else 0))
        try:
            before = self.editor.revision
            clip = three_point_insert(
                self.editor, mid, track, self.timeline.playhead, s_in, s_out,
            )
            if self.editor.revision != before:
                self.changed()
            if clip is not None:
                self.select_clip(clip.id)
                self.seek_frame(clip.end)
                self.statusBar().showMessage(tr('3-point Insert (F9) committed.'), 3000)
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def three_point_overwrite_from_source(self):
        from .timeline_edit_tools import three_point_overwrite
        mid, s_in, s_out = self._active_source_three_point_args()
        if not mid:
            self.statusBar().showMessage(tr('Import media or load a clip in the Source Monitor first.'), 4000)
            return
        m = next((x for x in self.project.media if x.id == mid), None)
        track = (self.project.audio_tracks[0] if (m is not None and not m.has_video)
                 else (self.project.video_tracks[0] if self.project.video_tracks else 0))
        try:
            before = self.editor.revision
            clip = three_point_overwrite(
                self.editor, mid, track, self.timeline.playhead, s_in, s_out,
            )
            if self.editor.revision != before:
                self.changed()
            if clip is not None:
                self.select_clip(clip.id)
                self.seek_frame(clip.end)
                self.statusBar().showMessage(tr('3-point Overwrite (F10) committed.'), 3000)
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 5000)

    def open_bezier_mask_dialog(self):
        from .ui_bezier_mask import open_bezier_mask_dialog
        open_bezier_mask_dialog(self)

    def open_planar_tracker_dialog(self):
        from .ui_planar_tracker import open_planar_tracker_dialog
        open_planar_tracker_dialog(self)

    def open_color_node_graph_dialog(self):
        from .ui_color_node_graph import open_color_node_graph_dialog
        open_color_node_graph_dialog(self)

    def open_hdr_master_dialog(self):
        from .ui_hdr_master import open_hdr_master_dialog
        open_hdr_master_dialog(self)

    def open_audio_fx_rack_dialog(self):
        from .ui_audio_fx_rack import open_audio_fx_rack_dialog
        open_audio_fx_rack_dialog(self)

    def open_import_timeline_ui(self):
        from .ui_timeline_import import open_import_timeline_dialog
        open_import_timeline_dialog(self)

    def open_export_otio_ui(self):
        from .ui_timeline_import import open_export_otio_dialog
        open_export_otio_dialog(self)

    def open_motion_graphics_dialog(self):
        from .ui_motion_graphics import open_motion_graphics_dialog
        open_motion_graphics_dialog(self)

    def open_ai_suite_dialog(self):
        from .ui_ai_suite import open_ai_suite_dialog
        open_ai_suite_dialog(self)

    def toggle_selected_clips_enabled(self):
        ids = tuple(self.selected_clip_ids)
        if not ids:
            return
        selected = [c for c in self.project.clips if c.id in ids]
        if not selected:
            return
        new_state = not all(getattr(c, 'enabled', True) for c in selected)
        updates = {c.id: {'enabled': new_state} for c in selected}
        res = self.edit(lambda: self.editor.update_clips_batch(updates))
        if res is not None:
            self.statusBar().showMessage(
                tr('Enabled {count} clip(s).', count=len(selected))
                if new_state else tr('Disabled {count} clip(s) (non-destructive; press D to re-enable).', count=len(selected)),
                4000,
            )

    def set_selected_clips_color_label(self, label: str):
        ids = tuple(self.selected_clip_ids)
        if not ids:
            return
        updates = {cid: {'color_label': str(label)} for cid in ids}
        self.edit(lambda: self.editor.update_clips_batch(updates))

    def sync_selected_clips_by_waveform(self):
        ids = tuple(self.selected_clip_ids)
        if len(ids) != 2:
            self.statusBar().showMessage(tr('Shift-select exactly 2 clips on different tracks to align by audio waveform.'), 5000)
            return
        from .audio_sync import align_clips_by_audio_waveform
        try:
            before = self.editor.revision
            res = align_clips_by_audio_waveform(self.editor, ids[0], ids[1])
            if self.editor.revision != before:
                self.changed()
            self.statusBar().showMessage(
                tr('Audio waveform sync complete: offset {frames:+d}f ({sec:+.3f}s · confidence {conf:.0%}).',
                   frames=res.offset_frames, sec=res.offset_seconds, conf=res.confidence),
                6000,
            )
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 6000)

    def set_monitor_framing_guide(self, mode: str):
        if hasattr(self, 'video') and hasattr(self.video, 'set_framing_guide_mode'):
            self.video.set_framing_guide_mode(mode)
        for k, act in getattr(self, 'framing_guide_actions', {}).items():
            act.blockSignals(True)
            act.setChecked(k == mode)
            act.blockSignals(False)

    def set_monitor_exposure_assist(self, mode: str):
        if hasattr(self, 'video') and hasattr(self.video, 'set_exposure_assist_mode'):
            self.video.set_exposure_assist_mode(mode)
        for k, act in getattr(self, 'exposure_assist_actions', {}).items():
            act.blockSignals(True)
            act.setChecked(k == mode)
            act.blockSignals(False)

    def open_color_advanced_dialog(self, initial_tab: int = 0):
        from .ui_color_advanced import open_color_advanced_dialog
        open_color_advanced_dialog(self, initial_tab=initial_tab)

    def open_vfx_studio_dialog(self, initial_tab: int = 0):
        from .ui_vfx_studio import open_vfx_studio_dialog
        open_vfx_studio_dialog(self, initial_tab=initial_tab)

    def open_editorial_pro_dialog(self, initial_tab: int = 0):
        from .ui_editorial_pro import open_editorial_pro_dialog
        open_editorial_pro_dialog(self, initial_tab=initial_tab)

    def open_creator_studio_dialog(self, initial_tab: int = 0):
        from .ui_creator_studio import open_creator_studio_dialog
        open_creator_studio_dialog(self, initial_tab=initial_tab)

    def open_color_master_lab_dialog(self, initial_tab: int = 0):
        from .ui_color_master_lab import open_color_master_lab_dialog
        open_color_master_lab_dialog(self, initial_tab=initial_tab)

    def open_broadcast_finishing_dialog(self, initial_tab: int = 0):
        from .ui_broadcast_finishing import open_broadcast_finishing_dialog
        open_broadcast_finishing_dialog(self, initial_tab=initial_tab)

    def open_delivery_motion_studio_dialog(self, initial_tab: int = 0):
        from .ui_delivery_motion_studio import open_delivery_motion_studio_dialog
        open_delivery_motion_studio_dialog(self, initial_tab=initial_tab)

    def open_qc_assembly_dialog(self, initial_tab: int = 0):
        from .ui_qc_and_assembly import open_qc_assembly_dialog
        open_qc_assembly_dialog(self, initial_tab=initial_tab)

    def open_audio_qc_stems_dialog(self, initial_tab: int = 0):
        from .ui_audio_qc_stems import open_audio_qc_stems_dialog
        open_audio_qc_stems_dialog(self, initial_tab=initial_tab)

    def open_creative_motion_lab_dialog(self, initial_tab: int = 0):
        from .ui_creative_motion_lab import open_creative_motion_lab_dialog
        open_creative_motion_lab_dialog(self, initial_tab=initial_tab)

    def open_vr_compositor_dialog(self, initial_tab: int = 0):
        from .ui_vr_and_compositor import open_vr_compositor_dialog
        open_vr_compositor_dialog(self, initial_tab=initial_tab)

    def open_color_qa_credits_dialog(self, initial_tab: int = 0):
        from .ui_color_qa_and_credits import open_color_qa_credits_dialog
        open_color_qa_credits_dialog(self, initial_tab=initial_tab)

    def open_audio_fx_delivery_dialog(self, initial_tab: int = 0):
        from .ui_audio_fx_and_delivery import open_audio_fx_delivery_dialog
        open_audio_fx_delivery_dialog(self, initial_tab=initial_tab)

    def open_optics_cst_studio_dialog(self, initial_tab: int = 0):
        from .ui_optics_cst_studio import open_optics_cst_studio_dialog
        open_optics_cst_studio_dialog(self, initial_tab=initial_tab)

    def open_vfx_callout_studio_dialog(self, initial_tab: int = 0):
        from .ui_vfx_callout_studio import open_vfx_callout_studio_dialog
        open_vfx_callout_studio_dialog(self, initial_tab=initial_tab)

    def open_finishing_toolbox_dialog(self, initial_tab: int = 0):
        from .ui_finishing_toolbox import open_finishing_toolbox_dialog
        open_finishing_toolbox_dialog(self, initial_tab=initial_tab)

    def open_live_fx_stack_dialog(self, initial_tab: int = 0):
        from .ui_live_fx_stack import open_live_fx_stack_dialog
        open_live_fx_stack_dialog(self, initial_tab=initial_tab)

    def open_creator_motion_wave13_dialog(self, initial_tab: int = 0):
        from .ui_creator_motion_wave13 import open_creator_motion_wave13_dialog
        open_creator_motion_wave13_dialog(self, initial_tab=initial_tab)

    def open_audio_review_wave13_dialog(self, initial_tab: int = 0):
        from .ui_audio_review_wave13 import open_audio_review_wave13_dialog
        open_audio_review_wave13_dialog(self, initial_tab=initial_tab)

    def open_wave14_pro_lab_dialog(self, initial_tab: int = 0):
        from .ui_wave14_pro_lab import open_wave14_pro_lab_dialog
        open_wave14_pro_lab_dialog(self, initial_tab=initial_tab)

    def open_cinema_optics_dialog(self):
        from .ui_cinema_optics import open_cinema_optics_dialog
        open_cinema_optics_dialog(self)

    def open_lut_gallery_dialog(self):
        from .ui_lut_gallery import open_lut_gallery_dialog
        open_lut_gallery_dialog(self)

    def open_burnin_export_dialog(self):
        from .ui_burnin import open_burnin_export_dialog
        open_burnin_export_dialog(self)

    def open_storyboard_dialog(self):
        from .ui_storyboard import open_storyboard_dialog
        open_storyboard_dialog(self)

    def open_project_organizer_dialog(self, initial_tab: int = 0):
        from .ui_sequences_bins import open_project_organizer_dialog
        open_project_organizer_dialog(self, initial_tab=initial_tab)

    def open_music_remix_dialog(self):
        from .ui_music_remix import open_music_remix_dialog
        open_music_remix_dialog(self)

    def open_screen_recorder_dialog(self):
        from .ui_screen_recorder import open_screen_recorder_dialog
        open_screen_recorder_dialog(self)

    def open_bilingual_captions_dialog(self):
        from .ui_bilingual_captions import open_bilingual_captions_dialog
        open_bilingual_captions_dialog(self)

    def open_teleprompter_dialog(self):
        from .ui_teleprompter import open_teleprompter_dialog
        open_teleprompter_dialog(self)

    def toggle_ripple_trim_mode(self, *_):
        enabled = not bool(getattr(self.timeline, 'ripple_trim_enabled', False))
        self.timeline.set_ripple_trim_enabled(enabled)
        if hasattr(self, 'ripple_trim_button'):
            self.ripple_trim_button.blockSignals(True)
            self.ripple_trim_button.setChecked(enabled)
            self.ripple_trim_button.blockSignals(False)
        self.statusBar().showMessage(
            tr('Ripple edge-trim mode enabled (R).') if enabled else tr('Ripple edge-trim mode disabled.'),
            3000,
        )

    def cycle_timeline_track_height(self):
        stride = self.timeline.cycle_track_height()
        label = (
            tr('Track height: Compact') if stride <= 44
            else tr('Track height: Tall') if stride >= 66
            else tr('Track height: Normal')
        )
        self.statusBar().showMessage(label, 2500)

    def open_ripple_delete_dialog(self):
        from .ui_ripple_delete import open_ripple_delete
        open_ripple_delete(self)

    def razor_split_clip_at(self, cid: str, frame: int):
        clip = next((c for c in self.project.clips if c.id == cid), None)
        if clip is None or not (clip.start < frame < clip.end):
            return
        pair = av_link(self.project, cid)
        if pair is not None:
            from .linked_av_split import plan_linked_av_split, verify_linked_av_split
            def _do_linked():
                plan = plan_linked_av_split(self.editor, cid, frame)
                ver = verify_linked_av_split(plan)
                return self.editor.split_linked_av(plan, ver)
            self.edit(_do_linked)
        else:
            self.edit(lambda: self.editor.split_clip(cid, frame))

    def razor_split_effect_clip_at(self, fx_id: str, frame: int):
        ec = next((item for item in getattr(self.project, 'effect_clips', ()) if item.id == fx_id), None)
        if ec is None or not (ec.start < frame < ec.end):
            return
        self.edit(lambda: self.editor.split_effect_clip(fx_id, frame))

    def trim_clip_edge(self, cid, edge, delta):
        # No-motion clicks must not dirty the project or invalidate playback.
        if delta:
            pair = av_link(self.project, cid)
            if pair is not None:
                if (self.active_selection_type != 'clip' or self.selection != cid
                        or linked_pair(self.project, self.selected_clip_ids) != pair):
                    return
                self.edit(lambda: self.editor.trim_linked_av(cid, edge, delta))
            elif getattr(self.timeline, 'ripple_trim_enabled', False):
                self.edit(lambda: self.editor.ripple_trim_edge(cid, edge, delta))
            else:
                self.edit(lambda: self.editor.trim_edge(cid, edge, delta))

    def apply_timing(self):
        c = self.selected_clip()
        if not c: return
        def apply():
            # Passing an unchanged duration would silently replace a partial
            # source endpoint with O + D*R, even for a move-only operation.
            requested = {'start': self.start_spin.value(), 'source_in': self.in_spin.value(),
                         'duration': self.duration_spin.value()}
            changed = {key: value for key, value in requested.items() if value != getattr(c, key)}
            # Explicit source-in entry is a duration-preserving edit with the displayed
            # output duration. It is checked against EOF, never clamped.
            if 'source_in' in changed:
                changed['duration'] = requested['duration']
            if changed:
                return self.editor.update_clip(c.id, **changed)
            return c
        try:
            unchanged = (self.start_spin.value() == c.start and self.in_spin.value() == c.source_in
                         and self.duration_spin.value() == c.duration)
        except ValueError:
            unchanged = False
        if not unchanged: self.edit(apply)

    def refresh_slip_range(self, *_):
        c = self.selected_parameter_clip()
        if not c:
            self.slip_range_note.setText(''); self.apply_slip_button.setEnabled(False); return
        try:
            origin = self.slip_source_edit.value()
            mapping = ClipTimeMap(origin, origin + c.source_out - c.source_in, c.speed)
            media = next(m for m in self.project.media if m.id == c.media_id)
            if mapping.source_out > self.project.media_frames(media):
                raise ValueError('Source slip exceeds the available media range.')
        except ValueError as exc:
            self.slip_range_note.setText(tr_error(exc)); self.apply_slip_button.setEnabled(False); return
        self.slip_range_note.setText(tr('Slip selects [{source_in}, {source_out}); timeline stays at {start} for {duration} frames.', source_in=str(origin), source_out=str(mapping.source_out), start=c.start, duration=c.duration))
        self.apply_slip_button.setEnabled(origin != c.source_in)

    def apply_slip(self):
        c = self.selected_parameter_clip()
        if not c: return
        try:
            origin = self.slip_source_edit.value()
        except ValueError as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc))
            self.refresh_inspector(); return
        if origin != c.source_in:
            if linked_pair(self.project, self.selected_clip_ids):
                self.open_linked_av_slip(origin)
            else:
                self.edit(lambda: self.editor.slip_clip(c.id, origin))

    def refresh_speed_duration(self, *_):
        c = self.selected_clip()
        if not c:
            self.speed_duration_note.setText(''); self.apply_speed_button.setEnabled(False)
            if hasattr(self, 'speed_ramp_button'):
                self.speed_ramp_button.setEnabled(False)
            return
        if hasattr(self, 'speed_ramp_button'):
            self.speed_ramp_button.setEnabled(True)
        try:
            speed = parse_speed(self.speed_edit.text().strip())
            frames = duration_frames(ClipTimeMap(c.source_in, c.source_out, speed))
        except (ValueError, TypeError, OverflowError) as exc:
            self.speed_duration_note.setText(tr_error(exc)); self.apply_speed_button.setEnabled(False); return
        if speed == c.speed:
            self.speed_duration_note.setText(tr('Current speed: {speed}× · duration {duration} frames. Enter a new speed, then apply.', speed=exact_speed_text(speed), duration=c.duration))
        else:
            self.speed_duration_note.setText(tr('Apply changes duration from {old} to {new} frames. Timeline start stays at {start}; the full selected source range is retained.', old=c.duration, new=frames, start=c.start))
        self.apply_speed_button.setEnabled(speed != c.speed)

    def refresh_roll_range(self, *_):
        if self.refresh_linked_roll_range(): return
        self.roll_range_note.setToolTip(''); self.roll_range_note.setAccessibleDescription('')
        self.apply_roll_button.setText(tr('Apply roll edit'))
        self.roll_anchor_note.setText(tr('Only these two clips change. Their combined span stays fixed; attached source audio follows. Captions, stickers and separate audio do not move. Existing fades are preserved; edits that cannot fit them are rejected.'))
        self.roll_cut_spin.setToolTip(tr('Absolute timeline frame for the selected clip’s outgoing cut, not an offset. Only a touching right clip on the same track can roll.'))
        c = self.selected_clip()
        if not c:
            self.roll_range_note.setText(''); self.apply_roll_button.setEnabled(False); return
        self.roll_cut_spin.setEnabled(c.end <= self.roll_cut_spin.maximum())
        try:
            if not self.roll_cut_spin.isEnabled():
                raise ValueError('This roll control supports timeline cuts up to 2147483647 frames.')
            left, right = self.editor.preview_roll_cut(c.id, self.roll_cut_spin.value())
        except ValueError as exc:
            self.roll_range_note.setText(tr_error(exc)); self.apply_roll_button.setEnabled(False); return
        media = next(m for m in self.project.media if m.id == right.media_id)
        self.roll_range_note.setText(tr('Right clip: {name}\nCut {old} → {new}; durations {left_duration} / {right_duration} frames. Combined span [{start}, {end}) stays fixed.\nSource ranges: [{left_in}, {left_out}) / [{right_in}, {right_out}).',
            name=media.name, old=c.end, new=left.end, left_duration=left.duration,
            right_duration=right.duration, start=left.start, end=right.end,
            left_in=str(left.source_in), left_out=str(left.source_out),
            right_in=str(right.source_in), right_out=str(right.source_out)))
        self.apply_roll_button.setEnabled(left.end != c.end)

    def apply_roll(self):
        if self.apply_linked_roll(): return
        c = self.selected_clip()
        if c and c.end <= self.roll_cut_spin.maximum() and self.roll_cut_spin.value() != c.end:
            self.edit(lambda: self.editor.roll_cut(c.id, self.roll_cut_spin.value()))

    def apply_speed(self):
        c = self.selected_clip()
        if not c: return
        try:
            rate = parse_speed(self.speed_edit.text().strip())
        except ValueError as exc:
            QMessageBox.warning(self, tr('Cannot make this edit'), tr_error(exc))
            self.refresh_inspector(); return
        if rate != c.speed:
            self.edit(lambda: self.editor.set_clip_speed(c.id, rate))

    def _apply_speed_preset(self, rate_text: str):
        c = self.selected_clip()
        if not c:
            return
        self.speed_edit.setText(rate_text)
        self.apply_speed()

    def refresh_frame_interpolation_controls(self):
        if not hasattr(self, 'interp_buttons'):
            return
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        is_video = bool(c and media and media.has_video and self.project.is_video_track(c.track))
        current = getattr(c, 'frame_interpolation', 'none') if is_video else 'none'
        for mode_key, btn in self.interp_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mode_key == current)
            btn.setEnabled(is_video)
            btn.blockSignals(False)
        if hasattr(self, 'motion_blur_buttons'):
            shutter = float(getattr(c, 'motion_blur_shutter', 0.0) or 0.0) if is_video else 0.0
            for angle_val, mbtn in self.motion_blur_buttons.items():
                mbtn.blockSignals(True)
                mbtn.setChecked(abs(shutter - angle_val) < 1.0)
                mbtn.setEnabled(is_video)
                mbtn.blockSignals(False)

    def apply_motion_blur_shutter(self, angle: float):
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        if not (c and media and media.has_video and self.project.is_video_track(c.track)):
            self.refresh_frame_interpolation_controls()
            return
        angle = float(angle)
        if abs(float(getattr(c, 'motion_blur_shutter', 0.0) or 0.0) - angle) < 0.1:
            self.refresh_frame_interpolation_controls()
            return
        res = self.edit(lambda: self.editor.update_clip(c.id, motion_blur_shutter=angle))
        if res is not None:
            self.statusBar().showMessage(
                tr('Motion blur shutter: Off.') if angle < 5.0 else tr('Motion blur shutter: {angle:.0f}°.', angle=angle),
                4000,
            )

    def apply_frame_interpolation(self, mode: str):
        if mode not in ('none', 'blend', 'optical_flow'):
            return
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        if not (c and media and media.has_video and self.project.is_video_track(c.track)):
            self.refresh_frame_interpolation_controls()
            return
        if getattr(c, 'frame_interpolation', 'none') == mode:
            self.refresh_frame_interpolation_controls()
            return
        res = self.edit(lambda: self.editor.update_clip(c.id, frame_interpolation=mode))
        if res is not None:
            names = {'none': tr('Off'), 'blend': tr('Frame Blend'), 'optical_flow': tr('Optical Flow')}
            self.statusBar().showMessage(tr('Frame interpolation: {mode}.', mode=names[mode]), 4000)

    def open_speed_ramp_dialog(self):
        c = self.selected_clip()
        if not c:
            QMessageBox.information(self, tr('Speed Ramp Curve'), tr('Select a timeline clip first.'))
            return
        from .ui_speed_ramp import SpeedRampDialog
        dialog = SpeedRampDialog(self, c)
        dialog.exec()

    def _populate_clip_quick_tools(self, *_):
        if not hasattr(self, 'clip_quick_tools'):
            return
        specs = (
            ('gizmo', tr('Canvas box'), tr('On-canvas transform box: drag to move, corner-scale, or rotate the selected clip. Double-click to reset; hold Alt to bypass snapping.')),
            ('speed_ramp', tr('Speed ramp'), tr('Speed Ramp Curve…')),
            ('pip', tr('PiP layout'), tr('PiP & Split-Screen…')),
            ('motion', tr('Keyframes'), tr('Picture animation…')),
            ('freeze', tr('Freeze'), tr('Insert 2s freeze frame at playhead…')),
            ('reverse', tr('Reverse'), tr('Reverse clip (video + audio)…')),
            ('copy_attr', tr('Copy style'), tr('Copy clip attributes')),
            ('paste_attr', tr('Paste style'), tr('Paste attributes…')),
        )
        self.clip_quick_tools.clear()
        for key, label, tip in specs:
            item = QListWidgetItem(tool_card_icon(key), label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(tip)
            self.clip_quick_tools.addItem(item)
        self.clip_quick_tools.reflow()
        self._refresh_clip_quick_tools()

    def _trigger_clip_quick_tool(self, key: str):
        if key == 'gizmo':
            self.toggle_canvas_gizmo()
        elif key == 'speed_ramp':
            self.open_speed_ramp_dialog()
        elif key == 'pip':
            self.open_pip_layout()
        elif key == 'motion':
            self.open_clip_motion()
        elif key == 'freeze':
            self.insert_freeze_frame_at_playhead()
        elif key == 'reverse':
            self.reverse_selected_clip()
        elif key == 'copy_attr':
            self.copy_selected_clip_attributes()
        elif key == 'paste_attr':
            self.open_paste_attributes_dialog()

    def _refresh_clip_quick_tools(self, *, roll_only: bool = False):
        gallery = getattr(self, 'clip_quick_tools', None)
        if gallery is None:
            return
        c = self.selected_parameter_clip()
        media = next((m for m in self.project.media if c and m.id == c.media_id), None)
        is_video = bool(c is not None and media is not None and media.has_video and self.project.is_video_track(c.track))
        locked = bool(c is not None and self.project.is_track_edit_locked(c.track))
        has_clip = bool(c is not None and not roll_only)
        has_snap = bool(getattr(self, '_attr_snapshot', None))
        states = {
            'gizmo': has_clip and is_video,
            'speed_ramp': has_clip and not locked and self.selected_clip() is not None,
            'pip': has_clip and is_video and not locked,
            'motion': has_clip and is_video and not locked,
            'freeze': has_clip and is_video and not locked,
            'reverse': has_clip and not locked and self.selected_clip() is not None,
            'copy_attr': has_clip and self.selected_clip() is not None,
            'paste_attr': has_clip and not locked and has_snap,
        }
        for i in range(gallery.count()):
            item = gallery.item(i)
            key = str(item.data(Qt.ItemDataRole.UserRole) or '')
            item.setData(ITEM_ENABLED, states.get(key, False))
        gallery.setEnabled(has_clip)
        gallery.viewport().update()

    def _populate_color_look_gallery(self, *_):
        if not hasattr(self, 'color_look_gallery'):
            return
        cur_key = ''
        cur_item = self.color_look_gallery.currentItem()
        if cur_item is not None:
            cur_key = str(cur_item.data(Qt.ItemDataRole.UserRole) or '')
        # Reflect the actual chooser order. Keep reset last so the first
        # tile applies a visible look rather than clearing a custom grade.
        keys = (self.color_preset_choice.itemData(i) for i in range(1, self.color_preset_choice.count()))
        specs = tuple((key, tr(COLOR_LOOK_LABELS[key][0]), tr(COLOR_LOOK_LABELS[key][1]))
                      for key in keys)
        self.color_look_gallery.blockSignals(True)
        self.color_look_gallery.clear()
        for idx, (key, short, full) in enumerate(specs):
            item = QListWidgetItem(color_look_icon(key), short)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(f'{full}\n{tr("Click to apply color look")}')
            self.color_look_gallery.addItem(item)
            if key == cur_key:
                self.color_look_gallery.setCurrentRow(idx)
        self.color_look_gallery.blockSignals(False)
        self.color_look_gallery.reflow()

    def _on_color_look_activated(self, item):
        if item is None:
            return
        key = str(item.data(Qt.ItemDataRole.UserRole) or '')
        idx = self.color_preset_choice.findData(key)
        if idx >= 0:
            self.color_preset_choice.setCurrentIndex(idx)

    def _on_color_look_add(self):
        self._on_color_look_activated(self.color_look_gallery.currentItem())

    def _apply_color_look_preset(self, *_):
        preset = self.color_preset_choice.currentData()
        if not preset or self.loading_controls:
            return
        c = self.selected_parameter_clip()
        if hasattr(self, 'color_look_gallery'):
            self.color_look_gallery.blockSignals(True)
            for i in range(self.color_look_gallery.count()):
                if self.color_look_gallery.item(i).data(Qt.ItemDataRole.UserRole) == preset:
                    self.color_look_gallery.setCurrentRow(i)
                    break
            self.color_look_gallery.blockSignals(False)
        self.color_preset_choice.blockSignals(True)
        self.color_preset_choice.setCurrentIndex(0)
        self.color_preset_choice.blockSignals(False)
        presets = COLOR_LOOK_PRESETS
        if preset not in presets:
            return
        targets = [c for c in self.project.clips if c.id in self.selected_clip_ids and self.project.is_video_track(c.track)]
        if not targets:
            c = self.selected_parameter_clip()
            if c:
                targets = [c]
        if not targets:
            return
        updates = {}
        for c in targets:
            grade = Grade()
            grade.input_encoding = c.grade.input_encoding
            if c.grade.lut_before_grade and c.grade.lut_path:
                grade.lut_before_grade = True
                grade.lut_path = c.grade.lut_path
                grade.lut_strength = c.grade.lut_strength
            grade.enabled = True
            for key, val in presets[preset].items():
                setattr(grade, key, val)
            if grade != c.grade:
                updates[c.id] = {'grade': grade}
        if not updates:
            return
        if len(updates) == 1:
            cid, props = next(iter(updates.items()))
            self.edit(lambda: self.editor.update_clip(cid, **props))
        else:
            self.edit(lambda: self.editor.update_clips_batch(updates))

    def apply_grade(self, *_):
        c = self.selected_parameter_clip()
        if self.loading_controls or not c: return
        grade = copy.deepcopy(c.grade)
        sender = self.sender()
        if sender is self.grade_enabled:
            grade.enabled = self.grade_enabled.isChecked()
        else:
            # A changed control must not rewrite (or round) hidden values.
            fields = [key for key, spin in self.grade_spins.items() if spin is sender]
            if not fields:
                fields = BASIC_GRADE_FIELDS if self.workspace_mode == 'simple' else self.grade_spins
            for key in fields:
                val = self.grade_spins[key].value()
                setattr(grade, key, val)
                if key in getattr(self, 'grade_sliders', {}):
                    self.grade_sliders[key].set_value(val)
        if grade == c.grade: return
        self.edit(lambda: self.editor.update_clip(c.id, grade=grade))

    def show_wheel(self, index):
        for i, control in enumerate(self.wheel_controls.values()):
            control.fields_widget.setVisible(i == index)
        for i, pill in enumerate(getattr(self, 'wheel_pills', ())):
            pill.blockSignals(True)
            pill.setChecked(i == index)
            pill.blockSignals(False)
        self._sync_precision_wheel()

    def _select_wheel_group(self, group_key: str):
        order = ('primaries', 'log', 'precision')
        if group_key not in order or not hasattr(self, 'wheel_group_stack'):
            return
        for k, btn in self.wheel_group_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(k == group_key)
            btn.blockSignals(False)
        self.wheel_group_stack.setCurrentIndex(order.index(group_key))
        if group_key == 'log' and self.wheel_choice.currentIndex() < 4:
            self.wheel_choice.setCurrentIndex(4)
        elif group_key == 'primaries' and self.wheel_choice.currentIndex() >= 4:
            self.wheel_choice.setCurrentIndex(0)
        self._sync_precision_wheel()

    def _active_wheel_key(self) -> str:
        keys = list(self.wheel_controls.keys())
        idx = max(0, min(len(keys) - 1, self.wheel_choice.currentIndex()))
        return keys[idx]

    def _sync_precision_wheel(self):
        if not hasattr(self, 'precision_wheel'):
            return
        key = self._active_wheel_key()
        ctrl = self.wheel_controls[key]
        self.precision_wheel.low, self.precision_wheel.high, self.precision_wheel.neutral = ctrl.low, ctrl.high, ctrl.neutral
        self.precision_wheel.set_values(ctrl.wheel.values)
        self.precision_master.low, self.precision_master.high, self.precision_master.neutral = ctrl.low, ctrl.high, ctrl.neutral
        self.precision_master.set_level(sum(ctrl.wheel.values) / 3.0)
        self.precision_wheel_title.setText(self.wheel_choice.currentText())

    def _on_precision_wheel_committed(self, values):
        key = self._active_wheel_key()
        self.wheel_controls[key].set_values(values)
        self.apply_color_field(key, values)

    def _on_precision_master_committed(self, delta: float):
        key = self._active_wheel_key()
        ctrl = self.wheel_controls[key]
        ctrl._master_commit(delta)
        self._sync_precision_wheel()

    def _on_precision_reset(self):
        key = self._active_wheel_key()
        self.wheel_controls[key].reset_wheel()
        self._sync_precision_wheel()

    def reset_log_wheels(self):
        c = self.selected_parameter_clip()
        if not c:
            return
        grade = copy.deepcopy(c.grade)
        grade.log_shadows = [0.0, 0.0, 0.0]
        grade.log_midtones = [0.0, 0.0, 0.0]
        grade.log_highlights = [0.0, 0.0, 0.0]
        grade.color_boost = 0.0
        grade.midtone_detail = 0.0
        if grade != c.grade:
            self.edit(lambda: self.editor.update_clip(c.id, grade=grade))

    def reset_all_wheels(self):
        c = self.selected_parameter_clip()
        if not c:
            return
        grade = copy.deepcopy(c.grade)
        grade.lift = [0.0, 0.0, 0.0]
        grade.gamma = [1.0, 1.0, 1.0]
        grade.gain = [1.0, 1.0, 1.0]
        grade.offset = [0.0, 0.0, 0.0]
        grade.log_shadows = [0.0, 0.0, 0.0]
        grade.log_midtones = [0.0, 0.0, 0.0]
        grade.log_highlights = [0.0, 0.0, 0.0]
        grade.color_boost = 0.0
        grade.midtone_detail = 0.0
        if grade != c.grade:
            self.edit(lambda: self.editor.update_clip(c.id, grade=grade))

    def apply_color_field(self, key, value):
        c = self.selected_parameter_clip()
        if self.loading_controls or not c: return
        grade = copy.deepcopy(c.grade)
        if getattr(grade, key) == value: return
        setattr(grade, key, copy.deepcopy(value))
        if key == 'lut_path' and not value:
            grade.lut_before_grade = False
        self.edit(lambda: self.editor.update_clip(c.id, grade=grade))

    def curve_key(self): return ('master_curve', 'red_curve', 'green_curve', 'blue_curve', *SELECTIVE_CURVE_KEYS)[self.curve_choice.currentIndex()]

    def refresh_curve(self, *_):
        if not hasattr(self, 'selective_curve_control'): return
        c = self.selected_parameter_clip(); key = self.curve_key(); selective = key in SELECTIVE_CURVE_KEYS
        idx = self.curve_choice.currentIndex()
        for i, pill in enumerate(getattr(self, 'curve_channel_pills', ())):
            pill.blockSignals(True)
            pill.setChecked(i == idx)
            pill.blockSignals(False)
        self.curve_editor.setVisible(not selective)
        if hasattr(self, 'curve_preset_row'):
            self.curve_preset_row.setVisible(not selective)
        self.selective_curve_control.setVisible(selective)
        if selective:
            points = getattr(c.grade if c else Grade(), key)
            self.selective_curve_control.set_curve(c.id if c else None, key, points)
        else:
            self.selective_curve_control.editor.cancel_gesture()
            self.selective_curve_control.context = None
            channel_colors = {
                'master_curve': '#ebe6ff',
                'red_curve': '#ff6b78',
                'green_curve': '#5ce096',
                'blue_curve': '#66b5ff',
            }
            self.curve_editor.set_channel_color(channel_colors.get(key, '#ebe6ff'))
            self.curve_editor.set_points(getattr(c.grade if c else Grade(), key))

    def apply_curve(self, points):
        if self.curve_key() not in SELECTIVE_CURVE_KEYS:
            self.apply_color_field(self.curve_key(), points)

    def open_qualifier(self):
        from .ui_qualifier import open_qualifier
        return open_qualifier(self)

    def open_window_animation(self):
        from .ui_window_animation import open_window_animation
        return open_window_animation(self)

    def open_final_frame_preview(self):
        from .ui_final_frame_preview import open_final_frame_preview
        return open_final_frame_preview(self)

    def set_preview_mark(self, kind):
        from .ui_preview_selection import set_mark
        set_mark(self, kind)

    def mark_selected_clip_for_preview(self):
        from .ui_preview_selection import mark_selected_clip
        return mark_selected_clip(self)

    def preview_selection(self):
        from .ui_preview_selection import preview_selection
        return preview_selection(self)

    def open_range_preview(self):
        from .ui_range_preview import open_range_preview
        return open_range_preview(self)

    def cancel_range_preview(self, *, close=False):
        self.quick_monitor.stop()
        if getattr(self, 'range_preview_dialog', None) is not None:
            from .ui_range_preview import cancel_range_previews
            cancel_range_previews(self, close=close)

    def open_frame_grade_preview(self):
        from .ui_frame_grade_preview import open_frame_grade_preview
        return open_frame_grade_preview(self)

    def open_color_picker(self):
        from .ui_color_picker import open_color_picker
        return open_color_picker(self)

    def apply_selective_curve(self, points):
        c = self.selected_parameter_clip(); key = self.curve_key()
        if c and self.active_selection_type == 'clip' and self.selective_curve_control.context == (c.id, key):
            self.apply_color_field(key, points)

    def reset_current_curve(self):
        self.selective_curve_control.editor.cancel_gesture()
        self.apply_color_field(self.curve_key(), getattr(Grade(), self.curve_key()))
        self.refresh_curve()

    def _check_look_lut(self, path):
        """Recheck session library entries and imports against the bytes now on disk."""
        from .color import load_look_cube
        from .lut_contract import LOOK_REQUIRED, LUTDomainError
        try:
            if str(path) in self._camera_lut_paths:
                raise LUTDomainError(LOOK_REQUIRED)
            return load_look_cube(path)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, tr('Could not load LUT'), tr_error(exc))
            return None

    def _set_clip_look(self, clip, path, *, full_strength=False):
        from .lut_contract import LOOK_NOTICE
        cube = self._check_look_lut(path)
        if cube is None:
            return
        grade = copy.deepcopy(clip.grade)
        grade.lut_path = str(path)
        grade.lut_before_grade = False
        if full_strength:
            grade.lut_strength = 1.0
            grade.enabled = True
        revision = self.editor.revision
        self.edit(lambda: self.editor.update_clip(clip.id, grade=grade))
        if cube.look_domain == 'unknown' and self.editor.revision != revision:
            self.statusBar().showMessage(tr(LOOK_NOTICE), 15000)

    def _has_external_look(self):
        from .render import active_lut_paths, RenderError
        try:
            return bool(active_lut_paths(self.project))
        except (RenderError, ValueError):
            # Let the renderer diagnose a damaged compound. Keep editing possible.
            return True

    def _project_lut_notice(self):
        # Project open/recovery is not permission to read external LUTs. The
        # actual bytes are validated at first use, including after relinking.
        if self._has_external_look():
            self.statusBar().showMessage(tr('Check project LUTs before preview. Replace camera conversions or unverified looks with Rec.709 to Rec.709 versions.'), 15000)

    def choose_lut(self):
        c = self.selected_parameter_clip()
        if not c:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('Choose Rec.709 .cube look LUT'), '', tr('Cube LUT (*.cube)'))
        if path:
            self._set_clip_look(c, path)

    def import_lut_folder(self):
        """Only add compatible or explicitly unverified creative looks."""
        folder = QFileDialog.getExistingDirectory(self, tr('Choose LUT folder'))
        if not folder:
            return
        from .color import load_look_cube
        from .lut_contract import LUTDomainError
        root = Path(folder).expanduser().resolve()
        box = self.lut_library_choice
        added = unknown = conversions = invalid = 0
        for path in sorted(root.rglob('*.[cC][uU][bB][eE]')):
            if path.name.startswith('._'):
                continue
            try:
                if str(path) in self._camera_lut_paths:
                    conversions += 1
                    continue
                cube = load_look_cube(path)
            except LUTDomainError:
                conversions += 1
                continue
            except (OSError, ValueError, RuntimeError):
                invalid += 1
                continue
            if cube.look_domain == 'unknown':
                unknown += 1
            if box.findData(str(path)) < 0:
                box.addItem(path.name, str(path))
                added += 1
        self.statusBar().showMessage(tr('Added {added} LUTs. Skipped {conversions} conversions and {invalid} invalid files. Verify Rec.709 input and output for {unknown} unmarked LUTs.',
                                        added=added, conversions=conversions, invalid=invalid, unknown=unknown), 15000)

    def camera_lut_dialog(self):
        from .camera_luts import CATALOG, VENDORS, directory, install
        if self.jobs:
            return
        labels = [x.name for x in CATALOG]+[tr('Vendor website · {vendor}', vendor=n) for n,u in VENDORS]
        name, approved = QInputDialog.getItem(self, tr('Camera LUTs'), tr('Choose the exact camera and recording profile.'), labels, 0, False)
        if not approved:
            return
        index = labels.index(name)
        if index >= len(CATALOG):
            QDesktopServices.openUrl(QUrl(VENDORS[index-len(CATALOG)][1]))
            return
        item = CATALOG[index]
        from urllib.parse import urlsplit
        if QMessageBox.question(self, tr('Camera LUTs'),
                tr('Download {name} from {host} for reference only? Camera LUTs cannot be applied in the Rec.709 look slot. Check manufacturer terms before use.',
                   name=item.name, host=urlsplit(item.url).hostname)) != QMessageBox.StandardButton.Yes:
            return
        def loaded(path):
            if path:
                self._add_camera_lut(item.name, path)
                self.statusBar().showMessage(tr('Camera LUT downloaded for reference only. Use a Rec.709 creative LUT in this editor.'), 6000)
        self.start_job(tr('Verifying camera LUT…'), lambda cancel, progress: install(item, directory(), cancel, progress),
                       loaded, 'camera_lut')

    def _add_camera_lut(self, name, path):
        if self.lut_library_choice.findData(str(path)) < 0:
            self.lut_library_choice.addItem(name, str(path))
        self._camera_lut_paths.add(str(path))

    def _populate_bundled_lut_library(self):
        from .camera_luts import CATALOG, directory
        self._camera_lut_paths = set()
        # Preserve old project paths, but do not offer the former approximate
        # curves as camera transforms for new edits.
        neutral = Path(__file__).resolve().parent / 'assets' / 'luts' / 'Rec709_Neutral.cube'
        if neutral.is_file():
            self.lut_library_choice.addItem('Rec.709 · Neutral', str(neutral))
        for entry in CATALOG:
            path = directory() / entry.filename
            if path.is_file():
                self._add_camera_lut(entry.name, path)

    def _apply_lut_library_item(self, index: int):
        if self.loading_controls or index <= 0:
            return
        box = self.lut_library_choice
        path = box.itemData(index)
        box.blockSignals(True)
        box.setCurrentIndex(0)
        box.blockSignals(False)
        c = self.selected_parameter_clip()
        if not path or c is None or not self.project.is_video_track(c.track):
            return
        self._set_clip_look(c, path, full_strength=True)

    def _sample_clip_rgb_for_color(self, clip):
        import numpy as np
        from .source_playback import capture_scrub_frame
        target_frame = self.timeline.playhead if clip.start <= self.timeline.playhead < clip.end else clip.start + clip.duration // 2
        # Temporarily bypass grade so auto-balance/shot-match analyzes the ungraded source frame.
        ungraded_proj = copy.deepcopy(self.project)
        for item in ungraded_proj.clips:
            if item.id == clip.id:
                item.grade = Grade(input_encoding=item.grade.input_encoding)
        w, h, pixels = capture_scrub_frame(ungraded_proj, target_frame)
        return np.frombuffer(pixels, dtype=np.uint8).reshape((h, w, 3)).copy()

    def auto_balance_selected_clip(self):
        from .color_pro import compute_auto_balance
        c = self.selected_parameter_clip()
        if not c or not self.project.is_video_track(c.track):
            return
        try:
            rgb = self._sample_clip_rgb_for_color(c)
            new_grade = compute_auto_balance(rgb, Grade(input_encoding=c.grade.input_encoding))
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 6000)
            return
        self.edit(lambda: self.editor.update_clip(c.id, grade=new_grade))
        self.statusBar().showMessage(tr('Applied Auto Balance (exposure, contrast & neutral white balance).'), 6000)

    def shot_match_to_reference(self):
        import numpy as np
        from .color_pro import compute_shot_match
        c = self.selected_parameter_clip()
        if not c or not self.project.is_video_track(c.track):
            return
        ref = getattr(self.video, 'reference', None)
        if ref is None or ref.image.isNull():
            self.statusBar().showMessage(tr('Capture a Reference Still first (top-left of monitor) to run Shot Match.'), 7000)
            return
        try:
            src_rgb = self._sample_clip_rgb_for_color(c)
            qref = ref.image.convertToFormat(QImage.Format.Format_RGB888)
            rw, rh = qref.width(), qref.height()
            stride = qref.bytesPerLine()
            buf = bytes(qref.constBits())
            ref_rgb = np.frombuffer(buf, dtype=np.uint8).reshape((rh, stride))[:, :rw * 3].reshape((rh, rw, 3)).copy()
            new_grade = compute_shot_match(src_rgb, ref_rgb, Grade(input_encoding=c.grade.input_encoding))
        except Exception as exc:
            self.statusBar().showMessage(tr_error(exc), 6000)
            return
        self.edit(lambda: self.editor.update_clip(c.id, grade=new_grade))
        self.statusBar().showMessage(tr('Matched clip color to Reference Still.'), 6000)

    def export_grade_cube_lut(self, output_path: str | None = None):
        from .color_pro import (
            export_grade_to_cube_lut, grade_lut_has_active_qualifier, validate_grade_lut_export,
        )
        if self.closing or not self._preview_tab_is_current():
            return None
        clip = self.selected_parameter_clip()
        if clip is None:
            return None
        editor, project = self.editor, self.project

        def context():
            return editor.revision, self.revision, self._preview_tab_epoch, self.selection_generation

        reviewed = context()

        def still_reviewed():
            if self.closing:
                return False
            if (self.editor is editor and self.project is project
                    and self._preview_tab_is_current() and reviewed == context()
                    and self.selected_parameter_clip() is clip):
                return True
            self.statusBar().showMessage(tr(
                'The project changed while export was open. Review the timeline and start export again.'), 7000)
            return False

        grade = copy.deepcopy(clip.grade)
        try:
            validate_grade_lut_export(grade)
        except ValueError as exc:
            QMessageBox.warning(self, tr('Cannot export LUT'), tr(str(exc)))
            return None
        if not output_path:
            if grade_lut_has_active_qualifier(grade):
                buttons = QMessageBox.StandardButton
                answer = QMessageBox.question(
                    self, tr('Export an approximate LUT?'),
                    tr('A 33-point LUT may soften sharp boundaries in color or brightness selections. '
                       'To keep the timeline look, export the video instead. Continue with LUT export?'),
                    buttons.Yes | buttons.No, buttons.No,
                )
                if answer != buttons.Yes or not still_reviewed():
                    return None
            output_path, _ = QFileDialog.getSaveFileName(
                self, tr('Export grade as .cube LUT'), 'cutcat_look.cube', tr('Cube LUT (*.cube)'),
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
        if not output_path or not still_reviewed():
            return None
        requested = Path(output_path)
        if requested.suffix.lower() != '.cube':
            requested = requested.with_name(requested.name + '.cube')
        try:
            path = export_grade_to_cube_lut(grade, requested, size=33)
        except (ValueError, OSError) as exc:
            from .lut_contract import LUTDomainError
            QMessageBox.warning(self, tr('Cannot export LUT'),
                                tr_error(exc) if isinstance(exc, LUTDomainError) else tr(str(exc)))
            return None
        self.statusBar().showMessage(tr('Exported 33×33×33 3D .cube LUT to {path}', path=str(path)), 7000)
        return path

    def reset_grade(self):
        c = self.selected_parameter_clip()
        if not c: return
        grade = Grade()
        grade.input_encoding = c.grade.input_encoding
        if self.workspace_mode == 'simple':
            grade = copy.deepcopy(c.grade)
            for key in (*BASIC_GRADE_FIELDS, 'white_balance_enabled', 'white_balance_gains'):
                setattr(grade, key, getattr(Grade(), key))
        if grade != c.grade: self.edit(lambda: self.editor.update_clip(c.id, grade=grade))

    def apply_audio(self, *_):
        c = self.selected_parameter_clip()
        if self.loading_controls or not c: return
        self.edit(lambda: self.editor.update_clip(c.id, gain_db=self.gain.value(), muted=self.mute.isChecked(), fade_in=self.fade_in.value(), fade_out=self.fade_out.value()))

    def apply_audio_preset(self):
        from .ui_audio_polish import apply_audio_preset
        return apply_audio_preset(self)

    def _restore_history(self, operation):
        self.refresh_source_audio_separation()
        self.refresh_source_audio_reattach()
        self.refresh_linked_av()
        from .source_overwrite import _signature
        audio_before = _signature(self.project) if self._source_audio_selection_history else None
        before_clip_ids = {c.id for c in self.project.clips}
        before = self.project.to_dict()
        if operation():
            after = self.project.to_dict()
            before.pop('track_edit_locks', None)
            after.pop('track_edit_locks', None)
            before.pop('timeline_markers', None)
            after.pop('timeline_markers', None)
            # Only attached beat metadata can change the written schema here.
            before.pop('version', None)
            after.pop('version', None)
            before.pop('av_links', None)
            after.pop('av_links', None)
            if before == after:
                self.marker_metadata_changed()
            else:
                self.changed()
            self.restore_source_audio_selection(audio_before)
            if not self.selected_clip_ids:
                restored_ids = [c.id for c in self.project.clips if c.id not in before_clip_ids]
                if len(restored_ids) == 1 and not any(restored_ids[0] in g.clip_ids for g in self.project.clip_groups):
                    self.select_clip(restored_ids[0])

    def undo(self):
        self._restore_history(self.editor.undo)

    def redo(self):
        self._restore_history(self.editor.redo)

    def zoom_timeline(self, value):
        self.timeline.cancel_gestures()
        old_scale = float(self.timeline.scale)
        new_scale = _timeline_zoom_scale(value)
        hbar = self.timeline_scroll.horizontalScrollBar() if hasattr(self, 'timeline_scroll') else None
        anchor_frame = self.timeline.playhead
        anchor_offset = None
        if hbar is not None and old_scale > 0:
            old_x = 88 + anchor_frame * old_scale
            view_left = hbar.value()
            view_width = self.timeline_scroll.viewport().width()
            if view_left <= old_x <= view_left + view_width:
                anchor_offset = old_x - view_left
            else:
                anchor_frame = max(0.0, (view_left + view_width * 0.5 - 88) / old_scale)
                anchor_offset = view_width * 0.5
        self.timeline.scale = new_scale
        self.timeline.set_project(self.project, self.selection if self.active_selection_type in ('clip', 'effect') else '', self.selected_clip_ids)
        if hbar is not None and anchor_offset is not None:
            new_x = 88 + anchor_frame * new_scale
            hbar.setValue(max(0, int(round(new_x - anchor_offset))))

    def navigate_clip_edit(self, direction: int):
        # Seek to the next distinct video/audio edge without editing.
        here = self.timeline.playhead
        last = self.project.duration_frames - 1
        target = None
        for clip in self.project.clips:
            # The viewer can show the last frame, not the exclusive project end.
            # Interior ends are valid positions, including either side of a gap.
            for point in (clip.start, min(last, clip.end)):
                if direction > 0:
                    if point > here and (target is None or point < target):
                        target = point
                elif point < here and (target is None or point > target):
                    target = point
        if target is None:
            return
        self.seek_frame(target)
        bar = self.timeline_scroll.horizontalScrollBar()
        left = bar.value()
        width = self.timeline_scroll.viewport().width()
        x = 88 + target * self.timeline.scale
        if not left <= x < left + width:
            bar.setValue(round(x - width * 0.5))

    def seek_frame(self, frame):
        if (hasattr(self, 'docked_source_monitor') and self.docked_source_monitor is not None
                and getattr(self, '_layout_mode', 'standard') != 'dual_screen'
                and not self.docked_source_monitor.isHidden() and self.project.clips):
            self.docked_source_monitor.dismiss_preview()
        frame = max(0, min(max(0, self.project.duration_frames - 1), int(frame)))
        moved = frame != self.timeline.playhead
        self.display_playhead(frame)
        self.quick_monitor.seek(frame, moved=moved)
        if (moved and getattr(self.timeline, 'ruler_drag', False)
                and getattr(self, 'audio_scrubber', None) is not None and self.audio_scrubber.enabled):
            self.audio_scrubber.scrub_project_frame(self.project, frame)
        self.update_preview_play_button()
        if hasattr(self, 'shortcuts'): self.shortcuts.update_enabled()
        if self.preview_revision == self.revision and self.loaded_preview_mode == self.preview_mode:
            # A temporary comparison/scrub proxy must not obscure this
            # explicit seek into a current, fully decoded preview.
            self.video.clear_proxy()
            provenance = self.video.frame_provenance
            already_shown = (provenance is not None and provenance.timeline_frame == frame
                             and provenance.generation == self._preview_generation
                             and self._pending_seek_frame is None and not self._preview_ended)
            if already_shown:
                self.scope_feed.flush()
            else:
                self._pending_seek_frame = frame
                self._seek_target_frame = frame
                self._last_accepted_frame = None
                self._preview_ended = False
                self.video.clear_current()
                self.scopes.clear()
                self.update_reference_controls()
                # Do not round a fractional frame boundary down into the
                # preceding frame (e.g. 33.333 ms at 30 fps). Qt also
                # selects the previous frame on some exact boundaries: seek
                # one millisecond inside this CFR frame, not at its edge.
                self.request_preview_seek(math.ceil(Fraction(frame * 1000, 1) / self.project.fps) + (1 if frame else 0))

    def playback_position(self, milliseconds):
        # Position events are approximate and can precede the decoded target.
        # They must not move a just-requested seek back to the previous frame.
        if self._pending_seek_frame is not None:
            return
        # Qt's coarse millisecond clock can lag *or* lead QVideoSink, even
        # after pause. Once an image is accepted it owns the stepping clock.
        if self.reference_capture_available():
            return
        frame = min(max(0, self.project.duration_frames - 1), round(milliseconds * float(self.project.fps) / 1000))
        self.display_playhead(frame)

    def display_playhead(self, frame):
        """Display a decoder's clock or a user seek without requesting another seek."""
        if frame != self.timeline.playhead:
            self._final_frame_seek_generation = getattr(self, '_final_frame_seek_generation', 0) + 1
        previous = self.timeline.playhead
        self.timeline.playhead = frame
        if self.quick_monitor.live is not None:
            # The playhead is the only moving part of the lane painting.
            # Dirty both its old and current position so it cannot leave a trail.
            for index in (previous,frame):
                x = round(88 + index*self.timeline.scale)
                self.timeline.update(x-9,0,19,self.timeline.height())
        else:
            self.timeline.update()
        self.position_label.setText(timecode(frame, self.project))
        if hasattr(self, 'mask_param_box') and not self.mask_param_box.isHidden():
            self.refresh_mask_position()
        if hasattr(self, 'audio_meter'):
            self.audio_meter.set_project(
                self.project, frame,
                self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState,
            )
        self._update_timecode_label(frame)
        final_still = getattr(self, 'final_frame_preview_dialog', None)
        if final_still is not None:
            final_still.check_current()
        if self.clip_paste_dialog is not None: self.clip_paste_dialog.check_current()
        if self.linked_av_split_dialog is not None: self.linked_av_split_dialog.check_current()
        self.refresh_split_control()
        self.scrub.blockSignals(True); self.scrub.setValue(frame); self.scrub.blockSignals(False)
        if hasattr(self, 'inline_live_fx_panel'):
            self.inline_live_fx_panel.sync_clip(self.selected_parameter_clip(), frame)
        if hasattr(self, 'video') and self.quick_monitor.live is None:
            self.video.update()

    def open_source_viewer(self):
        return open_source_viewer(self)

    def update_preview_play_button(self):
        valid = (self.preview_revision == self.revision and self.loaded_preview_mode == self.preview_mode
                 and self.project.duration_frames > 0)
        monitor = self.quick_monitor
        transport = not valid and self._monitor_play_kind()
        self.play_button.setEnabled(valid or bool(transport))
        tooltip = {'first': 'Quick cut preview from the playhead',
                   'proxy_first': 'Quick cut preview from the playhead',
                   'local': 'Play from the playhead. Supported edits use continuous GPU preview.'}
        self.play_button.setToolTip(tr(tooltip[transport]) if transport and not (monitor.active or monitor.paused) else '')

    def _monitor_play_kind(self):
        monitor = self.quick_monitor
        if not monitor.enabled():
            return None
        if monitor.active or monitor.paused:
            return 'local' if monitor.local else 'first'
        plan = monitor.play_plan(self.timeline.playhead)
        return plan[0] if plan else None

    def _unrendered_preview_hint(self):
        return {'first': 'Play to check cuts quickly · Build and play to see the final timeline.',
                'local': 'Play to preview nearby edits · Build and play for the full timeline.'}.get(
                    self._monitor_play_kind(), 'Preview out of date · Build and play to see all edits and hear the mix.')

    def toggle_play(self):
        self._preview_autoplay = None
        stop_source_audition(self)
        if hasattr(self, 'docked_source_monitor') and self.docked_source_monitor is not None:
            if getattr(self, '_layout_mode', 'standard') != 'dual_screen' and not self.docked_source_monitor.isHidden():
                self.docked_source_monitor.dismiss_preview()
            else:
                self.docked_source_monitor.stop()
        self.sound_audition.stop()
        if self.preview_revision != self.revision or self.loaded_preview_mode != self.preview_mode:
            if self._monitor_play_kind():
                if not self.quick_monitor.active:
                    if getattr(self, 'range_preview_dialog', None) is not None:
                        from .ui_range_preview import cancel_range_previews
                        cancel_range_previews(self, close=True)
                    self.close_tts_preview()
                self.quick_monitor.toggle()
            return
        self.quick_monitor.stop()
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause(); self.play_button.setText(tr('Play'))
            self.scope_feed.flush()
        else:
            if self._preview_ended:
                self.seek_frame(0)
            self.player.play(); self.play_button.setText(tr('Pause'))

    def video_frame(self, frame, generation=None):
        # Obsolete decoder callbacks cannot clear or overwrite a new image.
        if generation is not None and generation != self._preview_generation:
            return
        self.scope_counter += 1
        if not frame.isValid():
            if hasattr(self, 'video'):
                self.video.clear_current()
                self.update_reference_controls()
            else:
                self.scopes.clear()
            return
        valid = self.preview_revision == self.revision and self.loaded_preview_mode == self.preview_mode
        if not valid:
            if hasattr(self, 'video'):
                self.video.clear_current()
                self.update_reference_controls()
            else:
                self.scopes.set_stale(True)
            return
        # Keep the isolated scopes callback useful to non-player clients. Such
        # synthetic images never receive provenance or become capture eligible.
        if not hasattr(self, 'video'):
            self.scopes.set_stale(False)
            if self.scope_counter % 4 == 1:
                self.scopes.set_image(frame.toImage())
            return
        if (not self._preview_path or self.player.source() != QUrl.fromLocalFile(self._preview_path)
                or self._preview_ended or self._preview_failed):
            self.video.clear_current()
            self.update_reference_controls()
            return
        provenance = frame_provenance(frame, self._preview_project, self.preview_revision,
                                      self._preview_path, self.loaded_preview_mode, self._preview_generation)
        if provenance is None:
            self.video.clear_current()
            self.update_reference_controls()
            return
        if self._pending_seek_frame is not None and provenance.timeline_frame != self._pending_seek_frame:
            return
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if (not playing and self._seek_target_frame is not None
                and provenance.timeline_frame != self._seek_target_frame):
            return
        if (self._last_accepted_frame is not None
                and provenance.timeline_frame < self._last_accepted_frame):
            return
        try:
            image = preview_frame_image(frame)
        except (PreviewColorError, MemoryError) as error:
            # Never retain a previously accepted current frame/scopes on a
            # failed color conversion. The session-only reference is separate.
            self.video.clear_current()
            self.video.color_error = str(error)
            self.update_reference_controls()
            self.statusBar().showMessage(tr('Preview color unavailable. Unsupported format or color metadata; no guessed conversion is displayed.'), 12000)
            return
        if image.isNull():
            self.video.clear_current()
            self.update_reference_controls()
            return
        self._pending_seek_frame = None
        self._last_accepted_frame = provenance.timeline_frame
        self.video.set_image(image, provenance)
        # Use the validated image PTS, including the final frame before
        # pause. display_playhead never queues a new decoder seek.
        if self.timeline.playhead != provenance.timeline_frame:
            self.display_playhead(provenance.timeline_frame)
        self.update_reference_controls()

    def _toggle_mascot_workspace_panel(self, checked: bool = False):
        panel = getattr(self, 'mascot_panel', None)
        if panel is None:
            return
        vis = bool(self.mascot_toggle_button.isChecked())
        panel.setVisible(vis)

    def open_realtime_audio_mixer_dialog(self):
        from .ui_audio_mixer import MultiTrackAudioMixerDialog
        dlg = MultiTrackAudioMixerDialog(self, parent=self)
        dlg.exec()

    def open_studio_growth_hub(self, initial_tab: int = 0):
        from .ui_studio_growth_hub import StudioGrowthHubDialog
        dlg = StudioGrowthHubDialog(self, initial_tab=initial_tab, parent=self)
        dlg.exec()

    def open_onboarding_wizard(self):
        from .ui_onboarding_wizard import FirstRunOnboardingWizard
        dlg = FirstRunOnboardingWizard(self, parent=self)
        dlg.exec()

    def export_gpu_fast_dialog(self):
        from PySide6.QtWidgets import QFileDialog
        from .gpu_export_pipeline import export_project_gpu_fast
        if not self.project.clips:
            self.statusBar().showMessage(tr('Add at least one clip to the timeline before exporting.'), 4000)
            return
        out_path, _ = QFileDialog.getSaveFileName(self, '全 GPU 硬件极速导出 MP4', 'CutCat_GPU_Fast.mp4', 'MP4 Video (*.mp4)')
        if not out_path:
            return
        rep = export_project_gpu_fast(self.project, out_path, prefer_hardware_encoder=True)
        self.statusBar().showMessage(
            f'⚡ GPU 极速导出完成：{rep.output_path.name}（{rep.encoder_used} · {rep.fps_achieved:.1f} fps · {rep.elapsed_sec:.2f}s）',
            8000,
        )

    def _maybe_show_first_run_onboarding(self):
        if getattr(self, 'closing', False) or not self.isVisible():
            return
        from .ui_onboarding_wizard import FirstRunOnboardingWizard, should_auto_show_onboarding
        if should_auto_show_onboarding(getattr(self, 'settings', None)):
            dlg = FirstRunOnboardingWizard(self, parent=self)
            dlg.exec()

    @staticmethod
    def _mascot_stage_for_job_kind(kind: str) -> str:
        k = str(kind or '').lower()
        if any(tok in k for tok in ('export', 'archive', 'render')):
            return 'exporting'
        if any(tok in k for tok in ('sound', 'audio', 'music', 'tts', 'voice', 'silence', 'loudness', 'beat')):
            return 'music'
        if any(tok in k for tok in ('beauty', 'color', 'grade', 'lut', 'hdr', 'restor', 'stabiliz')):
            return 'beauty_color'
        if any(tok in k for tok in ('movie', 'cut', 'edit', 'agent', 'draft')):
            return 'rough_cut'
        return 'analyzing'

    def start_job(self, label, operation, success, kind, *, before_start=None, is_current=None):
        self._job_generation += 1
        job = Job(operation, self)
        if kind in ('export', 'export_still', 'export_audio', 'archive'):
            job.cancel = ExportCancellation()
        self.jobs.add(job)
        setattr(self, kind + '_job', job)
        job._progress_generation = self._job_generation
        job._progress_label = label
        job._progress_percent = 0
        job._progress_cancel_requested = False
        job._mascot_task_id = f'job-{self._job_generation}'
        job._mascot_stage = self._mascot_stage_for_job_kind(kind)
        self._progress_job = job
        self.progress_label.setText(label); self.progress_bar.setValue(0)
        self._set_progress_active(True)
        current = is_current or (lambda: True)
        job._is_current = current
        from .mascot.bridge import emit_mascot_event
        emit_mascot_event(
            'task_started',
            stage=job._mascot_stage,
            progress=0.05,
            message=str(label),
            task_id=job._mascot_task_id,
            task_name=str(label),
        )
        job.progress.connect(lambda p: self._update_job_progress(job, p))

        def _on_job_ok(value):
            if not job.cancel.is_set() and not self.closing and current():
                emit_mascot_event('succeeded', stage=job._mascot_stage, progress=1.0, message=str(label), task_id=job._mascot_task_id)
                success(value)

        describe = rhythm_error if kind in ('quick_soundtrack', 'local_vision') else tr_error

        def _on_job_fail(msg):
            if not job.cancel.is_set() and not self.closing and current():
                emit_mascot_event('failed', stage=job._mascot_stage, error=str(msg), message=str(label), task_id=job._mascot_task_id)
                QMessageBox.warning(self, tr('{task} failed', task=label), describe(msg))

        job.result.connect(_on_job_ok)
        job.failed.connect(_on_job_fail)
        job.finished.connect(lambda: self.job_finished(job, kind))
        # Install caller-owned lifecycle state before even an immediate worker
        # result can emit finished. Late connections can miss that signal.
        if before_start is not None: before_start(job)
        job.start(); self.update_playback_controls(); return job

    def _set_progress_active(self, active: bool):
        if hasattr(self, 'progress_bar'):
            self.progress_bar.setVisible(active)
        if hasattr(self, 'cancel_button'):
            self.cancel_button.setVisible(active)

    def _toggle_scopes_panel(self, *_):
        if not hasattr(self, 'scopes') or not hasattr(self, 'scopes_toggle_button'):
            return
        show = bool(self.scopes_toggle_button.isChecked())
        self.scopes.setVisible(show)
        if show:
            self.scope_feed.flush()

    def _sync_inspector_subtab_chrome(self, index: int = 0):
        if hasattr(self, 'clip_quick_tools'):
            self.clip_quick_tools.setVisible(index == 0)

    def _is_left_asset_panel(self, widget) -> bool:
        panels = getattr(self, '_left_asset_panels', None)
        if not panels or widget is None:
            return False
        return any(panel is widget for panel in panels.values())

    def active_asset_panel(self):
        stack = getattr(self, 'left_asset_stack', None)
        return stack.currentWidget() if stack is not None else None

    def open_asset_panel(self, target):
        """Switch the Left Asset Library Hub strictly independently of the Right Property Inspector."""
        panels = getattr(self, '_left_asset_panels', None)
        stack = getattr(self, 'left_asset_stack', None)
        if not panels or stack is None:
            return
        key = None
        if isinstance(target, str):
            if target in panels:
                key = target
        else:
            for k, panel in panels.items():
                if panel is target:
                    key = k
                    break
        if key is None:
            return
        stack.setCurrentWidget(panels[key])
        if hasattr(self, 'studio_rail_buttons'):
            for k, btn in self.studio_rail_buttons.items():
                btn.setChecked(k == key)

    def _retranslate_studio_rail(self, *_):
        if not hasattr(self, 'studio_rail_buttons'):
            return
        for key, label_key, _icon_name in self._studio_rail_specs:
            btn = self.studio_rail_buttons.get(key)
            if btn is not None:
                text = str(tr(label_key))
                btn.setText(text)
                btn.setToolTip(text)

    def _update_job_progress(self, job, progress):
        if (job not in self.jobs or self.closing or job.cancel.is_set()
                or not job._is_current()):
            return
        job._progress_percent = max(0, min(100, round(progress * 100)))
        if self._progress_job is job:
            self.progress_bar.setValue(job._progress_percent)
        tid = getattr(job, '_mascot_task_id', '')
        if tid:
            from .mascot.bridge import emit_mascot_event
            emit_mascot_event(
                'progress',
                stage=getattr(job, '_mascot_stage', 'analyzing'),
                progress=max(0.0, min(1.0, float(progress))),
                message=getattr(job, '_progress_label', ''),
                task_id=tid,
            )

    def _show_completed_progress(self, job):
        # Preview can install a cached result with no job. Neither that nor
        # a tracked completion may claim the progress of unrelated work.
        if job is not None:
            self._update_job_progress(job, 1.0)
        elif not self.jobs and not self.closing:
            self.progress_bar.setValue(100)

    def job_finished(self, job, kind):
        self.jobs.discard(job)
        lease = getattr(job, '_workspace_preview', None)
        if lease is not None and not lease.retained:
            # The worker has stopped and no player or cache entry owns this
            # failed, cancelled or superseded result. Never touch live previews.
            self._workspace_previews.pop(lease.path, None)
            lease.cleanup()
        current = getattr(job, '_is_current', lambda: True)()
        if getattr(self, kind + '_job', None) is job: setattr(self, kind + '_job', None)
        if self._progress_job is job:
            # The shared label and percentage describe one tracked job.
            # Keep the newest eligible job, but retain the progress of others
            # so the remaining work can take over without a false reset.
            next_job = max((pending for pending in self.jobs
                            if hasattr(pending, '_progress_generation')
                            and not pending.cancel.is_set() and pending._is_current()),
                           key=lambda pending: pending._progress_generation, default=None)
            self._progress_job = next_job
            if next_job is not None:
                self.progress_label.setText(next_job._progress_label)
                self.progress_bar.setValue(next_job._progress_percent)
                self._set_progress_active(True)
            elif current:
                self.progress_label.setText(tr('Canceled · sources unchanged') if job.cancel.is_set() else tr('Ready · local files only'))
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
                self._set_progress_active(False)
        job.deleteLater(); self.update_playback_controls()
        if kind == "sound": self.load_sound_catalog()
        if self.closing and not self.jobs: self._job_close_timer.start(0)
        elif kind in ('preview', 'export') and self.preview_pending:
            self.preview_pending = False; QTimer.singleShot(0, self.build_preview)

    def _cancelable_progress_job(self):
        job = self._progress_job
        if (job in self.jobs and not self.closing and not job.cancel.is_set()
                and not job._progress_cancel_requested):
            return job
        return None

    def cancel_progress_job(self):
        """The progress strip cancels only the job whose status it displays."""
        job = self._cancelable_progress_job()
        if job is None:
            return
        job._progress_cancel_requested = True
        job.cancel.set()
        if job.cancel.is_set():
            self.progress_label.setText(tr('Canceling…'))
        else:
            # Export publication won the race. Keep its real success/error
            # outcome and show the correct status if this job regains the strip.
            label = tr('Finishing export…')
            job._progress_label = label
            self.progress_label.setText(label)
        self.cancel_button.setEnabled(False)

    def cancel_jobs(self):
        self.cancel_range_preview()
        if getattr(self, 'final_frame_preview_dialog', None) is not None:
            from .ui_final_frame_preview import cancel_final_frame_previews
            cancel_final_frame_previews(self)
        self.cancel_clip_clipboard_work()
        self.cancel_source_audio_separation_work()
        self.cancel_source_audio_reattach_work()
        self.cancel_linked_av_work()
        invalidate_source_viewer(self)
        if self.closing and hasattr(self, "_media_status_job"):
            self.close_media_status()
        proposal = getattr(self, "loudness_proposal_dialog", None)
        if proposal is not None:
            proposal.cancel_work()
        if self.audio_analysis_dialog is not None:
            self.audio_analysis_dialog.cancel_analysis()
        animation = getattr(self, 'window_animation_dialog', None)
        if animation is not None and animation.isVisible():
            animation.cancel_refresh()
        if getattr(self, 'frame_grade_preview_dialog', None) is not None:
            from .ui_frame_grade_preview import cancel_frame_grade_previews
            cancel_frame_grade_previews(self)
        if hasattr(self, "cancel_controlled_edits"): self.cancel_controlled_edits()
        requested = not self.jobs
        for job in self.jobs:
            job.cancel.set()
            requested = requested or job.cancel.is_set()
        if requested:
            self.progress_label.setText(tr('Canceling…'))
        elif any(getattr(self, kind + '_job', None) is not None
                 for kind in ('export', 'export_still', 'export_audio')):
            self.progress_label.setText(tr('Finishing export…'))

    def import_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr('Import local media'), '',
            tr('Media (*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.ts *.m2ts *.mts *.flv *.wmv *.mxf *.mpg *.mpeg *.3gp *.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus *.aiff);;All files (*)'),
        )
        if paths: self.import_paths(paths)

    def import_apple_log_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr('Import Apple Log 1 / BT.2020 (experimental)'), '', tr('Media (*.mp4 *.mov *.mkv);;All files (*)'))
        if paths:
            self.import_paths(paths, input_encoding='apple_log_bt2020')

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and all(u.isLocalFile() for u in event.mimeData().urls()): event.acceptProposedAction()

    def dropEvent(self, event): self.import_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def change_preview_mode(self, index):
        from .log_stabilization import active_log

        self.preview_mode = 'bypass' if index else 'graded'
        self.invalidate_preview_frame(new_source=True)
        self.preview_request += 1
        self.player.pause()
        if self.preview_job:
            self.preview_job.cancel.set(); self.preview_pending = True
        cached = self.preview_paths.get((self.revision, self.preview_mode))
        if cached:
            try:
                if not cache_matches(self, cached):
                    cached = None
            except WorkCacheError as exc:
                self.preview_pending = False
                self.preview_revision = -1
                self.video.clear_current()
                self.scopes.clear()
                self.preview_label.setText(workspace_error(exc))
                self.statusBar().showMessage(workspace_error(exc), 10000)
                self.update_playback_controls()
                return
        # Revision alone cannot identify a LUT or confirm the camera tags of
        # a replaced file. Revalidate on a worker before showing another mode.
        if cached and (self._has_external_look() or any(active_log(c) for c in self.project.clips)):
            cached = None
        if cached and Path(cached).exists():
            self.preview_pending = False
            self.activate_preview(cached, self.revision, self.preview_mode)
        else:
            self.preview_revision = -1
            self.video.clear_current()
            self.scopes.clear()
            self.preview_label.setText(tr('Before · restoration and grades bypassed') if index else tr('After · all corrections'))
            if self.project.clips and self.isVisible():
                self.quick_monitor.refresh_live_frame()
            if self.export_job: self.preview_pending = True
            elif not self.preview_job: self.build_preview()
        self.update_playback_controls()

    def activate_preview(self, path, revision, mode):
        if revision != self.revision or mode != self.preview_mode:
            return False
        target_frame = self.timeline.playhead
        self.video.clear_current()
        self.scopes.clear()
        self.scope_counter = 0
        self.replace_preview_player()
        self._preview_path = str(Path(path).expanduser().absolute())
        self._preview_project = copy.deepcopy(self.project)
        self._preview_ended = False
        self._preview_failed = False
        self._pending_seek_frame = target_frame
        self._seek_target_frame = target_frame
        self._last_accepted_frame = None
        self.preview_revision = revision; self.loaded_preview_mode = mode
        # Bind all identity fields before starting this decoder. Each source
        # owns a distinct player/sink, so queued old-source events are rejected.
        self.player.setSource(QUrl.fromLocalFile(self._preview_path))
        label = tr('Before · ALL clip grades, LUTs and restoration bypassed') if mode == 'bypass' else tr('After · all clip corrections; 8-bit preview proxy')
        self.preview_label.setText(tr('{mode} · current Rec.709 SDR cache', mode=label))
        self._show_completed_progress(self.preview_job)
        self.seek_frame(target_frame); self.update_playback_controls()
        return True

    def _preview_tab_is_current(self):
        tabs = getattr(self, '_project_tabs', None)
        return tabs is None or tabs.tabs.currentWidget() is self

    def _autoplay_context(self):
        return (self.preview_request, self.revision, self._preview_generation,
                getattr(self, '_final_frame_seek_generation', 0), self._preview_tab_epoch)

    def _preview_decoder_ready(self):
        return self.player.mediaStatus() in (QMediaPlayer.MediaStatus.LoadedMedia,
                                              QMediaPlayer.MediaStatus.BufferedMedia)

    def _maybe_autoplay_preview(self):
        context = self._preview_autoplay
        if context is None or self._preview_autoplay_scheduled == context:
            return
        if (context != self._autoplay_context() or self.closing or self._preview_failed
                or not self._preview_tab_is_current()):
            self._preview_autoplay = None
            return
        if not self._preview_decoder_ready():
            return
        # Some platform decoders don't emit any paused frame at the target.
        # Once the local cache is loaded, queue the seek again before Play;
        # video_frame still rejects non-target frames until the seek arrives.
        frame = self._pending_seek_frame
        if frame is not None and not self.request_preview_seek(
                math.ceil(Fraction(frame * 1000, 1) / self.project.fps) + (1 if frame else 0)):
            self._preview_autoplay = None
            return
        self._preview_autoplay_scheduled = context
        def play_if_current():
            if self._preview_autoplay_scheduled == context:
                self._preview_autoplay_scheduled = None
            if self._preview_autoplay != context:
                return
            self._preview_autoplay = None
            if (not self.closing and not self._preview_failed and context == self._autoplay_context()
                    and self._preview_tab_is_current() and not self._preview_ended
                    and self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState):
                self.toggle_play()
        QTimer.singleShot(0, play_if_current)

    def build_and_play_preview(self):
        self.build_preview(autoplay=True)

    def build_preview(self, *, autoplay=False):
        if self.log_stabilization_job:
            self.statusBar().showMessage(tr('Checking Apple Log 1 for stabilization…'), 5000)
            return
        if self.audio_analysis_job is not None:
            self.statusBar().showMessage(tr('Wait for audio analysis to finish or cancel it before preview or export.'), 5000)
            return
        if not self.project.clips or self.preview_job or self.export_job: return
        snapshot = copy.deepcopy(self.project); revision = self.revision; mode = self.preview_mode
        self.preview_request += 1; request = self.preview_request
        tab_epoch = self._preview_tab_epoch
        autoplay = autoplay and self._preview_tab_is_current()
        seek_generation = getattr(self, '_final_frame_seek_generation', 0)
        self._preview_autoplay = None
        if mode == 'bypass':
            for clip in snapshot.clips:
                clip.grade.enabled = False
                clip.restoration.enabled = False
                clip.beauty.enabled = False
        try:
            workspace = selected_workspace(self)
            target, lease = preview_target(self, workspace, f'{uuid.uuid4().hex}.mp4')
        except WorkCacheError as exc:
            self.preview_label.setText(workspace_error(exc))
            self.statusBar().showMessage(workspace_error(exc), 10000)
            return
        def operation(cancel, progress):
            engine = RenderEngine(workspace=workspace) if workspace is not None else RenderEngine()
            try:
                opts = {'preview_session': lease.session} if lease is not None else {}
                path = engine.render(snapshot, target, progress=progress, cancel=cancel, preview=True, **opts)
                if lease is not None:
                    lease.record(path, engine._preview_files.get(target))
                return path
            finally: engine.close()
        def success(path):
            if revision != self.revision:
                self.preview_label.setText(tr('Edits changed while rendering. Build preview again for the latest version.')); return
            if request != self.preview_request or mode != self.preview_mode: return
            try:
                if not cache_matches(self, path):
                    self.preview_label.setText(tr('Cache location changed. Build the preview again.'))
                    return
            except WorkCacheError as exc:
                self.preview_label.setText(workspace_error(exc))
                self.statusBar().showMessage(workspace_error(exc), 10000)
                return
            if lease is not None:
                lease.retained = True
            self.preview_paths[(revision, mode)] = path
            if (self.activate_preview(path, revision, mode) and autoplay
                    and tab_epoch == self._preview_tab_epoch and self._preview_tab_is_current()
                    and seek_generation == getattr(self, '_final_frame_seek_generation', 0)):
                self._preview_autoplay = self._autoplay_context()
                self._maybe_autoplay_preview()
        self.preview_label.setText(tr('Rendering BEFORE · bypass restoration and grades… Timeline stays editable.') if mode == 'bypass' else tr('Rendering AFTER · all corrections… Timeline stays editable.'))
        options = {}
        if lease is not None:
            options['before_start'] = lambda job: setattr(job, '_workspace_preview', lease)
        self.start_job(tr('Building timeline preview…'), operation, success, 'preview', **options)

    def export_dialog(self):
        if self.log_stabilization_job:
            self.statusBar().showMessage(tr('Checking Apple Log 1 for stabilization…'), 5000)
            return
        if self.audio_analysis_job is not None:
            self.statusBar().showMessage(tr('Wait for audio analysis to finish or cancel it before preview or export.'), 5000)
            return
        if self.export_job or self.preview_job or not self.project.clips: return
        if self.closing or not self._preview_tab_is_current(): return
        editor, project = self.editor, self.project
        reviewed = editor.revision, self.revision, self._preview_tab_epoch

        def review_is_current():
            if self.closing:
                return False
            if (self.editor is editor and self.project is project and self._preview_tab_is_current()
                    and reviewed == (editor.revision, self.revision, self._preview_tab_epoch)):
                return True
            self.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
            return False

        # Both modal dialogs can return after a background edit has committed.
        from .ui_preview_selection import export_selection
        try:
            marked = export_selection(self)
        except ValueError as exc:
            self.statusBar().showMessage(tr_error(exc), 8000)
            return
        settings = choose_export_settings(project, self, marked_range=marked)
        if settings is None or not review_is_current(): return
        profile = settings.profile
        high_bit = profile == 'prores_422_hq_10bit'
        suffix = '.mov' if high_bit else '.mp4'
        title = tr('Export new MOV · existing files are protected') if high_bit else tr('Export new MP4 · existing files are protected')
        file_filter = tr('QuickTime video (*.mov)') if high_bit else tr('MP4 video (*.mp4)')
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path.home() / ('film' + suffix)), file_filter)
        if not path or not review_is_current(): return
        if not path.lower().endswith(suffix): path += suffix
        if Path(path).exists():
            QMessageBox.warning(self, tr('Choose a new filename'), tr('This editor does not overwrite exports or source files. Choose a new filename.')); return
        try:
            workspace = selected_workspace(self)
        except WorkCacheError as exc:
            self.statusBar().showMessage(workspace_error(exc), 10000)
            return
        snapshot = copy.deepcopy(project)
        def operation(cancel, progress):
            engine = RenderEngine(workspace=workspace) if workspace is not None else RenderEngine()
            try: return engine.render(snapshot, path, progress=progress, cancel=cancel,
                                      export_profile=profile, output_size=settings.output_size,
                                      output_rate=settings.output_rate, optical_flow=settings.optical_flow,
                                      video_bitrate_kbps=settings.video_bitrate_kbps,
                                      frame_window=settings.frame_window)
            finally: engine.close()
        def success(result):
            self._show_completed_progress(self.export_job)
            from .export_timing import ExportTiming
            timing = ExportTiming(settings.output_rate)
            frames = timing.frame_count(snapshot, frame_window=settings.frame_window)
            QMessageBox.information(self, tr('Export complete'),
                                    tr('Your edited film is saved:\n{path}\n\n{frames} frames · {fps:g} fps',
                                       path=result, frames=frames, fps=float(timing.rate(snapshot))))
        self.start_job(tr('Exporting project snapshot…'), operation, success, 'export')

    def confirm_discard(self):
        if self._confirming_discard or self.closing:
            return False
        if not self.dirty:
            return True
        if not self._can_review_project():
            return False
        state = self._dialog_state()
        self._confirming_discard = True
        try:
            result = QMessageBox.question(
                self, tr('Save project changes?'), tr('Save your edits before continuing?'),
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
            if result == QMessageBox.StandardButton.Cancel or not self._still_reviewing(state):
                return False
            if result == QMessageBox.StandardButton.Save:
                return self.save_project()
            return result == QMessageBox.StandardButton.Discard
        finally:
            self._confirming_discard = False

    def new_project(self):
        self.cancel_range_preview(close=True)
        self.cancel_clip_clipboard_work(close=True)
        self.cancel_source_audio_separation_work(close=True)
        self.cancel_source_audio_reattach_work(close=True)
        self.cancel_linked_av_work(close=True)
        close_ripple_delete(self)
        close_gap_close(self)
        self.close_timeline_markers()
        invalidate_source_viewer(self)
        close_loudness_proposal(self)
        if self.jobs:
            QMessageBox.information(self, tr('Work in progress'), tr('Cancel or finish the current job before changing projects.')); return
        if not self._can_review_project() or not self.confirm_discard(): return
        state = self._dialog_state()
        from .ui_project_manager import ProjectSpecDialog
        if QInputDialog.getItem is not _ORIGINAL_QINPUT_GET_ITEM:
            # Older UI automation patched the legacy preset picker. Honor that
            # callback without exposing a second dialog to normal users.
            from .ui_project_manager import PROJECT_FORMAT_PRESETS
            labels = [label for label, *_ in PROJECT_FORMAT_PRESETS]
            selected, accepted = QInputDialog.getItem(
                self, tr('New Project'), tr('Project format'), labels, 0, False)
            if not accepted:
                return
            match = next((item for item in PROJECT_FORMAT_PRESETS if item[0] == selected), None)
            if match is None:
                match = next((item for item in PROJECT_FORMAT_PRESETS
                              if all(token in str(selected) for token in (str(item[1]), str(item[2])))),
                             PROJECT_FORMAT_PRESETS[0])
            name, w, h, n, d = 'Untitled Project', match[1], match[2], match[3], match[4]
            is_auto = False
        else:
            dlg = ProjectSpecDialog(
                tr('Untitled Project'),
                preset_index=0,
                auto_match=True,
                show_name=True,
                title_text=tr('New Project'),
                accept_text=tr('Create'),
                parent=self,
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            name, w, h, n, d, is_auto = dlg.values()
        if not self._still_reviewing(state): return
        invalidate_source_viewer(self, close=True)
        close_audio_analysis(self)
        close_master_gain(self)
        close_audio_gain(self)
        close_ripple_delete(self)
        close_gap_close(self)
        self.close_timeline_markers()
        self.finish_recovery_session()
        self.sound_audition.stop()
        self.invalidate_preview_frame(new_source=True, clear_reference=True)
        project = Project(name=name, width=w, height=h, fps_num=n, fps_den=d, auto_match_first_clip=is_auto)
        if sys.platform == 'darwin':
            project.caption_style.font_family = _default_caption_font_family()
        self.player.stop(); self.player.setSource(QUrl()); self.editor = Editor(project); self.project_path = None; self.selection = ''; self.dirty = False; self.revision += 1; self.preview_revision = -1; self.timeline.playhead = 0; self.refresh()
        if not is_auto and h > w and hasattr(self, 'apply_layout_mode'):
            self.apply_layout_mode('portrait', persist=False)
        elif not is_auto and w > h and getattr(self, '_layout_mode', 'standard') == 'portrait':
            self.apply_layout_mode('standard', persist=False)
        self.reset_recovery_session()
        self.preview_paths.clear()
        self.scopes.clear()
        self.preview_label.setText(tr('Import and add a clip to begin.'))

    def open_project(self):
        # Treat opening a project like creating one. Staged editors and pair
        # dialogs are invalidated before the picker, including when the picker
        # is cancelled, so no old operation survives navigation.
        self.cancel_range_preview(close=True)
        self.cancel_clip_clipboard_work(close=True)
        self.cancel_source_audio_separation_work(close=True)
        self.cancel_source_audio_reattach_work(close=True)
        self.cancel_linked_av_work(close=True)
        close_ripple_delete(self)
        close_gap_close(self)
        self.close_timeline_markers()
        invalidate_source_viewer(self)
        # A queued worker may finish while the native picker or the busy
        # notice runs its event loop. Revoke the old proposal before either.
        close_loudness_proposal(self)
        if self.jobs:
            QMessageBox.information(self, tr('Work in progress'), tr('Cancel or finish the current job before changing projects.')); return
        if not self._can_review_project() or not self.confirm_discard(): return
        state = self._dialog_state()
        path, _ = QFileDialog.getOpenFileName(self, tr('Open project'), '', tr('Lumen project (*.lumen);;JSON (*.json)'))
        if not path or not self._still_reviewing(state): return
        self.open_project_path(path, confirm_discard=False)

    def open_project_path(self, path, *, confirm_discard: bool = True) -> bool:
        # Recent-project and tab actions can bypass the file picker.
        if not self._can_review_project():
            return False
        close_loudness_proposal(self)
        if self.jobs:
            QMessageBox.information(self, tr('Work in progress'), tr('Cancel or finish the current job before changing projects.'))
            return False
        # If this project is already open in another tab, switch to it instead of deadlocking save!
        try:
            target_resolved = Path(path).expanduser().resolve()
        except OSError:
            target_resolved = None
        tabs = getattr(self, '_project_tabs', None)
        if tabs is not None and target_resolved is not None:
            for page in tabs.pages():
                if page is not self and page.project_path is not None:
                    try:
                        if self._same_project_file(page.project_path, target_resolved):
                            tabs.tabs.setCurrentWidget(page)
                            return True
                    except OSError:
                        pass
        if confirm_discard and not self.confirm_discard():
            return False
        try:
            project = Project.load(path)
        except Exception as primary_exc:
            try:
                from .project_contract import load_project_with_contract
                project, mig_rep = load_project_with_contract(path)
                if mig_rep.migrated:
                    self.statusBar().showMessage(
                        tr('Migrated legacy project v{src} → v{dst} (original archived read-only).',
                           src=mig_rep.source_version, dst=mig_rep.target_version),
                        8000,
                    )
            except Exception:
                QMessageBox.warning(self, tr('Could not open project'), tr_error(primary_exc))
                return False
        self.cancel_range_preview(close=True)
        self.cancel_clip_clipboard_work(close=True)
        self.cancel_source_audio_separation_work(close=True)
        self.cancel_source_audio_reattach_work(close=True)
        self.cancel_linked_av_work(close=True)
        close_ripple_delete(self)
        close_gap_close(self)
        self.close_timeline_markers()
        invalidate_source_viewer(self, close=True)
        close_audio_analysis(self)
        close_master_gain(self)
        close_audio_gain(self)
        self.finish_recovery_session()
        self.sound_audition.stop()
        self.invalidate_preview_frame(new_source=True, clear_reference=True)
        self.player.stop(); self.player.setSource(QUrl())
        self.editor = Editor(project); self.project_path = Path(path); self.selection = ''; self.dirty = False
        self.revision += 1; self.preview_revision = -1; self.timeline.playhead = 0; self.refresh()
        self.reset_recovery_session()
        self.preview_paths.clear()
        self.scopes.clear()
        self.preview_label.setText(tr(self._unrendered_preview_hint()))
        if hasattr(self, 'smart_cache_controller') and self.smart_cache_controller is not None:
            self.smart_cache_controller.on_project_changed(self.project)
        try:
            self.record_current_project_in_library(mark_opened=True)
        except OSError:
            pass
        if hasattr(self, 'apply_layout_mode'):
            if project.height > project.width:
                self.apply_layout_mode('portrait', persist=False)
            elif getattr(self, '_layout_mode', 'standard') == 'portrait':
                self.apply_layout_mode('standard', persist=False)
        self._project_lut_notice()
        if project.missing_media():
            from .drive_path_repair import repair_relocated_media_paths
            repair_report = repair_relocated_media_paths(project, project_path=path)
            if repair_report.repaired_count > 0:
                self.dirty = True
                self.refresh()
                self.statusBar().showMessage(
                    tr('Auto-repaired {count} relocated media path(s) after drive letter change.',
                       count=repair_report.repaired_count),
                    8000,
                )
        if project.missing_media():
            QMessageBox.warning(self, tr('Media needs relinking'), tr('Some source files have moved. Use Relink missing media before preview or export.'))
        return True

    def save_project(self, save_as=False):
        if not self._can_review_project():
            return False
        path = self.project_path
        require_new = self._recovered_copy
        if path is None or save_as:
            state = self._dialog_state()
            filename, _ = QFileDialog.getSaveFileName(self, tr('Save project'), str(path or Path.home() / 'Untitled.lumen'), tr('Lumen project (*.lumen)'))
            if not filename or self.closing:
                return False
            # A modal picker can still dispatch background jobs or a project switch.
            if not self._still_reviewing(state):
                self.statusBar().showMessage(
                    tr('The project changed while the save dialog was open. Review your edits and save again.'), 7000)
                return False
            path = Path(filename)
            if path.suffix.lower() != '.lumen':
                # The picker never asked about an existing file at this name.
                path = Path(filename + '.lumen')
                require_new = True
            if not os.path.lexists(path):
                require_new = True
        try:
            destination = path.resolve()
            self.guard_recovery_destination(destination)
            if path.is_symlink() and (save_as or self.project_path is None):
                raise FileExistsError(str(path))
            if any(self._same_project_file(p, destination) for p in self._protected_draft_projects):
                raise ValueError(tr("The draft cannot replace its source project. Choose a different filename."))
            tabs = getattr(self, '_project_tabs', None)
            if tabs and any(p is not self and p.project_path is not None
                            and self._same_project_file(p.project_path, destination) for p in tabs.pages()):
                raise ValueError(tr('This project is already open in another tab. Choose a different filename.'))
            # Project saves may replace only project files; never a source or LUT.
            protected = [Path(m.path).resolve() for m in self.project.media if not getattr(m, 'compound_id', '')] + [Path(c.grade.lut_path).resolve() for c in self.project.clips if c.grade.lut_path]
            if destination in protected: raise ValueError(tr('Cannot replace source media or a LUT with a project file.'))
            if require_new:
                self.project.save(path, source_project=self.project_path or self.recovery_original_path,
                                  require_new=True, allow_verified_create=not self._recovered_copy)
            else:
                self.project.save(path, source_project=self.project_path)
            self.project_path = path
            self.dirty = False
            self.recovery_saved()
            try:
                from .project_contract import ProjectSnapshotVault
                ProjectSnapshotVault(path).create_snapshot(path.read_bytes(), reason='save')
            except Exception:
                pass
            try:
                self.record_current_project_in_library(mark_opened=False)
            except OSError:
                pass
            self.refresh()
            self.statusBar().showMessage(tr('Project saved.') if require_new else tr('Project saved atomically.'), 5000)
            return True
        except ProjectCopyUnsupportedError:
            QMessageBox.warning(self, tr('Could not save project'), tr(
                'This drive cannot safely save a new project copy. Choose another drive.'))
        except FileExistsError:
            QMessageBox.warning(self, tr('Could not save project'),
                                tr('The destination already exists or belongs to an open project. Choose a new filename.'))
        except Exception as exc:
            QMessageBox.warning(self, tr('Could not save project'), tr_error(exc))
        return False

    def save_project_copy(self):
        if not self._can_review_project():
            return False
        state = self._dialog_state()
        base = self.project_path or Path.home() / 'Untitled.lumen'
        suggested = base.with_name(tr('{name} - Copy', name=base.stem) + '.lumen')
        filename, _ = QFileDialog.getSaveFileName(
            self, tr('Save project copy'), str(suggested), tr('Lumen project (*.lumen)'),
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not filename or self.closing:
            return False
        if not self._still_reviewing(state):
            self.statusBar().showMessage(
                tr('The project changed. No project copy was saved.'), 7000)
            return False
        path = Path(filename)
        if path.suffix.lower() != '.lumen':
            path = Path(filename + '.lumen')
        try:
            destination = path.resolve()
            self.guard_recovery_destination(destination)
            tabs = getattr(self, '_project_tabs', None)
            owned = tuple(page.project_path for page in tabs.pages()) if tabs else (self.project_path,)
            if (destination in self._protected_draft_projects
                    or any(p is not None and p.resolve() == destination for p in owned)):
                raise FileExistsError(str(path))
            self.project.save(path, overwrite=False, source_project=self.project_path or self.recovery_original_path)
        except ProjectCopyUnsupportedError:
            QMessageBox.warning(self, tr('Could not save project'), tr(
                'This drive cannot safely save a new project copy. Choose another drive.'))
            return False
        except FileExistsError:
            QMessageBox.warning(self, tr('Could not save project'),
                                tr('The destination already exists or belongs to an open project. Choose a new filename.'))
            return False
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr('Could not save project'), tr_error(exc))
            return False
        self.statusBar().showMessage(tr('Project copy saved to {path}', path=str(path)), 7000)
        return True

    def _relink_detected_beats_choice(self, media_name, replacement_name):
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr('Keep detected beats?'))
        box.setTextFormat(Qt.TextFormat.PlainText)
        # Native macOS dialogs can omit the window title entirely.
        box.setText(tr('Keep detected beats?'))
        files = tr('Project source: {project_media}\nSelected file: {replacement}',
                   project_media=media_name, replacement=replacement_name)
        guidance = tr(
            'Only keep detected beats if this is the original file. If you are replacing it with a '
            'different file, clear its detected beats. Existing cuts and other markers will stay where they are.')
        box.setInformativeText(files + '\n\n' + guidance)
        keep = box.addButton(tr('Original file: keep beats'), QMessageBox.ButtonRole.AcceptRole)
        clear = box.addButton(tr('Replace and clear beats'), QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        selected = box.clickedButton()
        return 'keep' if selected is keep else 'clear' if selected is clear else 'cancel'

    def relink_dialog(self):
        invalidate_source_viewer(self)
        missing = self.project.missing_media()
        if not missing:
            QMessageBox.information(self, tr('All media found'), tr('Every source file is available.')); return
        # The file picker can dispatch background project edits. Bind the
        # entire list to its original editor and revision before opening it.
        relink_state = (self.editor, self.editor.revision)

        def session_is_current():
            if self.closing:
                return False
            if (self.editor, self.editor.revision) != relink_state:
                self.statusBar().showMessage(
                    tr('Project changed while relinking. Choose the source again.'), 7000)
                return False
            return True

        last_linked_folder = None
        for media in missing:
            if not session_is_current():
                return
            if Path(media.path).is_file():
                continue  # The original volume/file may have come back.
            original_folder = Path(media.path).parent
            folder = (last_linked_folder if last_linked_folder is not None
                      and last_linked_folder.is_dir() else original_folder)
            path, _ = QFileDialog.getOpenFileName(
                self, tr('Relink {name}', name=media.name),
                str(folder) if folder.is_dir() else '', tr('All media (*)'))
            if not session_is_current():
                return
            if not path or Path(media.path).is_file():
                continue
            try:
                self.guard_source_editable(media.id)
                replacement = (probe(path) if media.input_encoding == "rec709" else
                               probe(path, input_encoding=media.input_encoding))
                if not session_is_current():
                    return
                from .color_source import validate_input_assignment
                for clip in self.project.clips:
                    if clip.media_id == media.id and replacement.has_video:
                        validate_input_assignment(replacement, clip.grade.input_encoding)
                if replacement.has_video != media.has_video or replacement.has_audio != media.has_audio: raise ValueError(tr('Replacement media must have matching video/audio stream types.'))
                if media.sound_provenance is not None:
                    from .sound_library import verify_sound_file
                    provenance = media.sound_provenance
                    verify_sound_file(replacement.path, provenance.output_sha256,
                                      provenance.sample_rate, provenance.sample_count)
                    replacement.duration = media.duration
                if media.speech_provenance is not None and media.speech_provenance.sample_count is not None:
                    from .tts import _hash
                    if _hash(Path(replacement.path), None) != media.speech_provenance.output_sha256.lower():
                        raise ValueError(f'Generated speech source has changed: {media.name}. '
                                         'Restore the original audio or generate speech again.')
                    # Identical PCM retains its exact duration; ffprobe rounds
                    # to six decimal places, which is only display precision.
                    replacement.duration = media.duration
                if not session_is_current():
                    return
                if Path(media.path).is_file():
                    continue
                self.guard_source_editable(media.id)
                source_clips = {c.id for c in self.project.clips if c.media_id == media.id}
                has_detected_beats = any(m.soundtrack_clip_id in source_clips
                                         for m in self.project.timeline_markers)
                from .audio_timing import project_audio_offset
                replacement.audio_offset = project_audio_offset(
                    media, has_video=replacement.has_video, has_audio=replacement.has_audio,
                    measured=replacement.audio_offset)
                if has_detected_beats and abs(replacement.audio_offset - media.audio_offset) > 1e-6:
                    raise ValueError(
                        'The replacement audio starts at a different time. '
                        'Choose the original source to keep its detected beats aligned.')
                verified_original = (media.sound_provenance is not None or
                                     (media.speech_provenance is not None and
                                      media.speech_provenance.sample_count is not None))
                project = copy.deepcopy(self.project)
                target = next(m for m in project.media if m.id == media.id)
                target.path = replacement.path; target.duration = replacement.duration; target.width = replacement.width; target.height = replacement.height; target.audio_offset = replacement.audio_offset; target.color_space = replacement.color_space; target.fps_num = replacement.fps_num; target.fps_den = replacement.fps_den
                target.color_transfer = replacement.color_transfer
                target.color_primaries = replacement.color_primaries
                target.color_range = replacement.color_range
                target.input_encoding = replacement.input_encoding
                target.decoded_video_end_num = replacement.decoded_video_end_num
                target.decoded_video_end_den = replacement.decoded_video_end_den
                project.validate()
                if has_detected_beats and not verified_original:
                    # Equal metadata does not prove equal beat timing. No automatic
                    # matching or removal when the user has not confirmed a choice.
                    from .file_identity import same_file_state
                    replacement_path = Path(replacement.path)
                    reviewed_file = replacement_path.stat()
                    choice = self._relink_detected_beats_choice(media.name, replacement_path.name)
                    if not session_is_current():
                        return
                    if choice == 'cancel' or Path(media.path).is_file():
                        continue
                    self.guard_source_editable(media.id)
                    try:
                        unchanged = same_file_state(reviewed_file, replacement_path.stat())
                    except OSError:
                        unchanged = False
                    if not unchanged:
                        raise ValueError(tr('The replacement file changed while relinking. Choose it again.'))
                    if choice == 'clear':
                        project.timeline_markers = [m for m in project.timeline_markers
                                                    if m.soundtrack_clip_id not in source_clips]
                # A relink is a project boundary: remove stale undo snapshots that refer to old paths.
                self.editor = Editor(project)
                relink_state = (self.editor, self.editor.revision)
                last_linked_folder = Path(replacement.path).parent
                self.changed()
            except Exception as exc:
                if not session_is_current():
                    return
                QMessageBox.warning(self, tr('Cannot relink this source'), tr_error(exc))

    def _resume_project_tab(self):
        full = (self.preview_revision == self.revision
                and self.loaded_preview_mode == self.preview_mode)
        if full:
            # Suspension can remove a queued native seek before dispatch.
            # Replay only a still that is outstanding; don't start playback
            # or discard an already accepted frame of the loaded preview.
            if self._pending_seek_frame is not None and not self._preview_failed:
                self.seek_frame(self._pending_seek_frame)
        else:
            self.quick_monitor.seek(self.timeline.playhead, moved=False)
        if self.secondary_monitor is not None and self._layout_mode == 'dual_screen':
            self.secondary_monitor.show()
        self.scope_feed.flush()

    def _suspend_project_tab(self):
        # Keep the render, but revoke playback intent even if this tab becomes
        # current again before the outstanding render completes.
        self._preview_tab_epoch += 1
        self.timeline.cancel_gestures()
        self._preview_autoplay = None
        self._preview_autoplay_scheduled = None
        self.cancel_preview_seek()
        self.quick_monitor.stop()
        self.player.pause()
        self.cancel_range_preview(close=True)
        stop_source_audition(self)
        self.sound_audition.stop()
        self.close_tts_preview()
        if getattr(self, 'secondary_monitor', None) is not None and self.secondary_monitor.isVisible():
            self.secondary_monitor.hide()
        self.update_playback_controls()
        self.scope_feed.clear()

    def deleteLater(self):
        if hasattr(self, '_media_status_job') and self.defer_media_status_delete():
            return
        super().deleteLater()

    def _sync_top_bar_responsive(self):
        w = self.width()
        if hasattr(self, 'brand_label'):
            self.brand_label.setVisible(w >= 1220)
        if w >= 1340:
            widths = (86, 128, 108, 118)
        elif w >= 1140:
            widths = (80, 118, 98, 112)
        else:
            widths = (70, 98, 86, 106)
        for attr, px in zip(('language_choice', 'canvas_preset_choice', 'layout_mode_choice', 'movie_engine_choice'), widths):
            ctrl = getattr(self, attr, None)
            if ctrl is not None:
                ctrl.setFixedWidth(px)
        if hasattr(self, 'top_bar_left'):
            self.top_bar_left.adjustSize()
        if hasattr(self, 'top_bar_right'):
            self.top_bar_right.adjustSize()
        if hasattr(self, 'menuBar'):
            self.menuBar().updateGeometry()

    def showEvent(self, event):
        self._job_close_timer.stop()
        if hasattr(self, "_media_status_closed"):
            self.reopen_media_status()
        self._sync_top_bar_responsive()
        if hasattr(self, "shortcuts"):
            self.shortcuts.attach()
        super().showEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_top_bar_responsive()

    def closeEvent(self, event):
        tabs = getattr(self, '_project_tabs', None)
        if (getattr(tabs, '_confirming_close', False) and not tabs._closing_group) or self._restoring:
            event.ignore()
            return
        self.timeline.cancel_gestures()
        if not self.closing:
            if self.jobs and any(not getattr(job, '_source_cleanup', False) for job in self.jobs):
                state = self._dialog_state()
                answer = QMessageBox.question(self, tr('Cancel active work?'), tr('Cancel the current job and close after cleanup?'))
                if answer != QMessageBox.StandardButton.Yes or not self._still_reviewing(state): event.ignore(); return
            if not getattr(self, '_project_tabs_close_confirmed', False) and not self.confirm_discard():
                event.ignore(); return
        # Closing is approved, including repeated attempts while owned workers
        # drain. Retire native seeks before cleanup can reenter Qt or defer the
        # close; a declined close must leave the active transport untouched.
        self.cancel_preview_seek()
        self.cancel_caption_find()
        self.quick_monitor.close()
        if hasattr(self, 'audio_scrubber') and self.audio_scrubber is not None:
            self.audio_scrubber.stop()
        if hasattr(self, 'smart_cache_controller') and self.smart_cache_controller is not None:
            self.smart_cache_controller.shutdown()
        if hasattr(self, '_media_hover_scrubber') and self._media_hover_scrubber is not None:
            self._media_hover_scrubber.shutdown()
        if hasattr(self, 'docked_source_monitor') and self.docked_source_monitor is not None:
            self.docked_source_monitor.stop()
        if hasattr(self, '_mcp_invoker') and self._mcp_invoker is not None:
            self._mcp_invoker.close()
        if hasattr(self, 'mcp_http_server') and self.mcp_http_server is not None:
            self.mcp_http_server.stop()
        self.close_secondary_monitor()
        # Disconnect global locale_events bindings once so closed draft/compound tabs never crash on language switch.
        if not getattr(self, '_locale_events_disconnected', False):
            import warnings
            self._locale_events_disconnected = True
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                for slot_name in (
                    '_populate_layout_switch', '_populate_ai_quick_tools',
                    'update_reference_controls', '_retranslate_mask_key_panel',
                    '_retranslate_beauty_panel', '_populate_live_fx_gallery',
                    '_populate_inline_transition_gallery', '_populate_fancy_title_gallery',
                ):
                    slot = getattr(self, slot_name, None)
                    if slot is not None:
                        try:
                            locale_events.changed.disconnect(slot)
                        except (RuntimeError, TypeError):
                            pass
        if self.jobs:
            if not self.closing:
                self.sound_audition.stop()
                self.closing = True; self.centralWidget().setEnabled(False); self.menuBar().setEnabled(False)
                self.cancel_range_preview(close=True)
                invalidate_source_viewer(self, close=True)
                self.cancel_jobs()
                close_audio_analysis(self)
                close_master_gain(self)
                close_audio_gain(self)
                close_ripple_delete(self)
                close_gap_close(self)
                self.close_timeline_markers()
                if getattr(self, 'final_frame_preview_dialog', None) is not None:
                    self.final_frame_preview_dialog.reject()
                if getattr(self, 'frame_grade_preview_dialog', None) is not None:
                    self.frame_grade_preview_dialog.reject()
            event.ignore(); return
        # The user has approved closing. Retain session marks and active source
        # work until that decision, then wait for owned worker-only cleanup.
        invalidate_source_viewer(self, close=True)
        self.cancel_range_preview(close=True)
        if self.jobs:
            self.closing = True
            self.centralWidget().setEnabled(False); self.menuBar().setEnabled(False)
            event.ignore(); return
        if not self.close_media_status():
            self.closing = True
            self.centralWidget().setEnabled(False); self.menuBar().setEnabled(False)
            event.ignore(); return
        self.cancel_clip_clipboard_work(close=True)
        self.cancel_source_audio_separation_work(close=True)
        self.cancel_source_audio_reattach_work(close=True)
        self.cancel_linked_av_work(close=True)
        self._clip_clipboard = None
        self._job_close_timer.stop()
        if getattr(self, 'final_frame_preview_dialog', None) is not None:
            from .ui_final_frame_preview import cancel_final_frame_previews
            cancel_final_frame_previews(self, close=True)
        if getattr(self, 'frame_grade_preview_dialog', None) is not None:
            from .ui_frame_grade_preview import cancel_frame_grade_previews
            cancel_frame_grade_previews(self)
            self.frame_grade_preview_dialog.reject()
        close_audio_analysis(self)
        close_master_gain(self)
        close_audio_gain(self)
        close_ripple_delete(self)
        close_gap_close(self)
        self.close_timeline_markers()
        self.timeline.waveform_refresh.stop()
        self.timeline.waveforms.close()
        recovery_timer = getattr(self, 'recovery_timer', None)
        if recovery_timer is not None:
            recovery_timer.stop()
        self.finish_recovery_session()
        self.recovery_store.close()
        if self.recovery_dialog is not None: self.recovery_dialog.close()
        if hasattr(self, "close_tts_preview"): self.close_tts_preview()
        self.sound_audition.stop()
        self.shortcuts.detach()
        self.invalidate_preview_frame(new_source=True, clear_reference=True)
        self.player.stop(); self.player.setSource(QUrl())
        release_previews(self)
        # The automatic folder also owns voice auditions. Never switch it to
        # a selected root, or recurse into a replacement after a move.
        try:
            if os.path.samestat(self.cache.lstat(), self._automatic_cache_identity):
                shutil.rmtree(self.cache, ignore_errors=True)
        except OSError:
            pass
        tabs = getattr(self, '_project_tabs', None)
        if tabs is not None:
            tabs.page_closed(self)
        event.accept()

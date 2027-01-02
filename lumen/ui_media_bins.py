"""In-memory project media organization and session-bound atomic imports."""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QSize, QMimeData, QRect, QRectF
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from shiboken6 import isValid
from PySide6.QtWidgets import QAbstractItemView, QListView, QSizePolicy, QSplitter, QTreeWidget, QTreeWidgetItem, QInputDialog, QMessageBox, QFileDialog
from .i18n import tr, tr_error
from .i18n_widgets import QWidget, QLineEdit, QComboBox, QListWidget, QListWidgetItem, QLabel
from .ui_thumbnails import ThumbnailController, thumbnail_color_info
from PySide6.QtWidgets import QVBoxLayout, QHBoxLayout

# Model IDs are strings; integer virtual scopes cannot collide with user IDs.
ALL_MEDIA = -1
UNFILED_MEDIA = -2
# Virtual scope. It is deliberately not a persisted MediaBin because the
# audio library must be present in every project and must not affect old files.
AUDIO_MEDIA = -3
ROLE = Qt.ItemDataRole.UserRole
PENDING_ROLE = ROLE + 1
MEDIA_MIME = 'application/x-cutcat-media-id'
MEDIA_BATCH_MIME = 'application/x-cutcat-media-ids'
MAX_MEDIA_DRAG_BYTES = 2 * 1024 * 1024


def media_drag_ids(mime):
    # Prefer the full payload and never fall back to a single clip if it is invalid.
    try:
        if mime.hasFormat(MEDIA_BATCH_MIME):
            data = mime.data(MEDIA_BATCH_MIME)
            if data.size() > MAX_MEDIA_DRAG_BYTES:
                return ()
            ids = json.loads(bytes(data).decode('utf-8'))
            if not isinstance(ids, list):
                return ()
        elif mime.hasFormat(MEDIA_MIME):
            data = mime.data(MEDIA_MIME)
            if data.size() > MAX_MEDIA_DRAG_BYTES:
                return ()
            ids = [bytes(data).decode('utf-8')]
        else:
            return ()
    except (ValueError, RecursionError):
        return ()
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        return ()
    return tuple(ids)



class _DraggableMediaList(QListWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.configure_timeline_drag()

    def configure_timeline_drag(self):
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def startDrag(self, supported_actions):
        # A clip references a source. Even a modifier must not cause Qt to
        # remove the selected rows after a successful timeline drop.
        copy = Qt.DropAction.CopyAction
        if supported_actions & copy:
            super().startDrag(copy)

    def mimeTypes(self):
        return [MEDIA_MIME, MEDIA_BATCH_MIME]

    def mimeData(self, items):
        mime = QMimeData()
        # Qt's selection order depends on clicks; across list and thumbnail views
        # use the row order the editor can see instead.
        ids = [item.data(ROLE) for item in sorted(items, key=self.row)]
        if ids and all(isinstance(i, str) and i for i in ids):
            if len(ids) == 1:
                mime.setData(MEDIA_MIME, ids[0].encode('utf-8'))
            else:
                mime.setData(MEDIA_BATCH_MIME, json.dumps(ids).encode('utf-8'))
        return mime


_OS_JUNK_NAMES = frozenset({'.ds_store', 'thumbs.db', 'desktop.ini'})
_IMPORTABLE_DIR_EXTS = frozenset({
    '.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.ts', '.m2ts', '.mts',
    '.flv', '.wmv', '.mxf', '.mpg', '.mpeg', '.3gp',
    '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.aiff',
})


def _is_os_junk_file(path) -> bool:
    p = Path(path)
    if '__macosx' in (part.lower() for part in p.parts):
        return True
    name = p.name
    return name.startswith('._') or name.lower() in _OS_JUNK_NAMES


def _expand_import_candidates(paths):
    expanded = []
    for raw in paths:
        # Validate local-only path BEFORE touching the filesystem (never walk UNC shares!).
        try:
            p = local_import_path(raw)
        except ValueError:
            # Keep the rejected item for the bounded worker so the normal
            # import report can show a localized error without touching disk.
            expanded.append(raw)
            continue
        if p.is_dir():
            for child in sorted(p.rglob('*')):
                if child.is_file() and not _is_os_junk_file(child) and child.suffix.lower() in _IMPORTABLE_DIR_EXTS:
                    expanded.append(str(child))
        elif not _is_os_junk_file(p):
            expanded.append(raw)
    return tuple(expanded)


def local_import_path(path):
    """Reject URLs and network shares before any filesystem operation."""
    raw = os.fspath(path)
    if not isinstance(raw, str) or raw.startswith(('\\\\', '//')):
        raise ValueError(tr('Import supports local files only, not URLs or network shares.'))
    scheme = re.match(r'^([a-zA-Z][a-zA-Z0-9+.-]*):', raw)
    if scheme and not (len(scheme.group(1)) == 1 and len(raw) > 2 and raw[2] in '/\\'):
        raise ValueError(tr('Import supports local files only, not URLs or network shares.'))
    return Path(raw).expanduser()


def visible_media(project, scope=ALL_MEDIA, query='', kind='all', usage='all'):
    """Pure metadata query: never touch disk, decode, or mutate the project."""
    used = {c.media_id for c in project.clips}
    needle = query.casefold().strip()
    membership = project.media_bin_ids
    return [m for m in project.media
            if (scope == ALL_MEDIA or
                (scope == UNFILED_MEDIA and m.id not in membership) or
                (scope == AUDIO_MEDIA and m.has_audio and not m.has_video) or
                membership.get(m.id) == scope)
            and (not needle or needle in m.name.casefold() or needle in m.path.casefold())
            and (kind == 'all' or (kind == 'video' and m.has_video) or
                 (kind == 'audio' and m.has_audio and not m.has_video))
            and (usage == 'all' or (usage == 'used') == (m.id in used))]


class MediaBinsMixin:
    def build_media_bins(self, layout):
        self.media_browser = QWidget()
        box = QVBoxLayout(self.media_browser); box.setContentsMargins(0, 0, 0, 0)
        self.media_scope = ALL_MEDIA
        self._media_browser_editor = (self.editor, self.editor.session_id)
        self._media_import_generation = 0
        self._media_status_job = None
        self._media_status_pending = None
        self._media_status_cache = {}
        self._media_status_waiting = set()
        self._media_status_uncertain = set()
        self._media_status_closed = False
        self._media_status_close_pending = False
        self._media_status_delete_pending = False
        # Paths staged here appear immediately as non-interactive placeholders.
        # They never enter the timeline until metadata validation commits them.
        self._media_pending: dict[str, str] = {}
        # Keep the media browser widgets stable while timeline-only edits are
        # being applied.  Rebuilding an unchanged QListWidget during a macOS
        # Cocoa AX observation destroys its row delegates and can trip Qt's
        # QAccessible cache in QWidget::~QWidget.  The signature is updated
        # only when the media/bin/filter state actually changes.
        self._media_browser_signature = None
        self._media_status_close_timer = QTimer(self)
        self._media_status_close_timer.setSingleShot(True)
        self._media_status_close_timer.timeout.connect(self._finish_media_status_close)
        self.media_tree = QTreeWidget(); self.media_tree.setHeaderHidden(True)
        self.media_tree.setIndentation(12)
        self.media_tree.setObjectName('mediaBinTree')
        self.media_tree.setAccessibleName(tr('Media bins'))
        self.media_tree.setMinimumHeight(54)
        self.media_tree.setMaximumHeight(112)
        self.media_tree.currentItemChanged.connect(self._media_scope_changed)
        # Tree activation navigates only; it never appends a timeline clip.
        self.media_tree.itemDoubleClicked.connect(lambda item, _: self.media_tree.setCurrentItem(item))

        # Studio 2.2 clean Media header: view toggle stays compact right beside Import
        header_bar = getattr(self, '_media_header_bar', None)
        if header_bar is None:
            header_bar = QHBoxLayout(); header_bar.setSpacing(4)
            box.addLayout(header_bar)
        self._media_grid_mode = False
        self.media_view_toggle = self._icon_button(tr('Grid'), 'icon-tab-clip.svg', self.toggle_media_view_mode, width=26)
        self.media_view_toggle.setObjectName('mediaViewToggle')
        self.media_view_toggle.setCheckable(True)
        header_bar.addWidget(self.media_view_toggle)

        # Studio 2.2 Screen C / Screen D top filter strip: Search + sleek [All | Video | Audio] pills
        box.setSpacing(6)
        self.media_search = QLineEdit(); self.media_search.setPlaceholderText(tr('Search name or path'))
        self.media_search.setClearButtonEnabled(True)
        self.media_search.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.media_search.setAccessibleName(tr('Search name or path'))
        box.addWidget(self.media_search)

        self.media_type_filter = QComboBox(); self.media_usage_filter = QComboBox()
        self.media_type_filter.setProperty('compactMediaControl', True)
        self.media_usage_filter.setProperty('compactMediaControl', True)
        for text, value in [('All types', 'all'), ('Video', 'video'), ('Audio only', 'audio')]:
            self.media_type_filter.addItem(tr(text), value)
        for text, value in [('All usage', 'all'), ('Used', 'used'), ('Unused', 'unused')]:
            self.media_usage_filter.addItem(tr(text), value)
        self.media_type_filter.setAccessibleName(tr('Media type')); self.media_usage_filter.setAccessibleName(tr('Media usage'))
        self.media_type_filter.hide()

        type_pill_row = QHBoxLayout(); type_pill_row.setContentsMargins(0, 0, 0, 0); type_pill_row.setSpacing(4)
        self.media_type_pills = {}
        from .i18n_widgets import QPushButton as _QPB
        for label_key, value in (('All', 'all'), ('Video', 'video'), ('Audio only', 'audio')):
            pill = _QPB(tr(label_key))
            pill.setToolTip(tr(label_key))
            pill.setObjectName('soundCatChip')
            pill.setCheckable(True)
            pill.setChecked(value == 'all')
            pill.setMinimumWidth(0)
            pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _=False, v=value: self._select_media_type_pill(v))
            type_pill_row.addWidget(pill, 1)
            self.media_type_pills[value] = pill
        box.addLayout(type_pill_row)

        # Primary 85%+ canvas: clean, uncluttered large media thumbnail grid
        self.bin = _DraggableMediaList(); self.bin.setMinimumWidth(0)
        self.bin.setMinimumHeight(140)
        self.bin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.bin.setIconSize(QSize(64, 36))
        self.bin.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bin.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.bin.setAccessibleName(tr('Media results'))
        self.bin.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Double-clicking a media card previews it in the Source Monitor
        # (non-destructive; never silently appends to the timeline). Drag to
        # timeline or use the context menu / Add button to place on a track.
        self.bin.itemDoubleClicked.connect(lambda _: QTimer.singleShot(0, self.preview_selected_media))
        self.bin.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.bin.customContextMenuRequested.connect(self._open_media_bin_context_menu)
        self._media_thumbnails = ThumbnailController(self, self._refresh_media_icons)
        # OpenCV's AVFoundation backend and Qt Multimedia can both create
        # native HEVC decoder objects on macOS.  When a Cocoa accessibility
        # observer is inspecting the list, the hover filmstrip's background
        # VideoCapture seek can race with Qt's widget repaint and tear down an
        # autorelease pool.  The crash-safe Cocoa mode already keeps native
        # accessibility off by default, so keep this cosmetic decoder off as
        # well.  Users who explicitly opt into native accessibility retain
        # the hover feature, and Windows/Linux behavior is unchanged.
        if sys.platform == 'darwin' and os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') != '1':
            self._media_hover_scrubber = None
        else:
            from .media_hover_scrub import MediaBinHoverScrubber
            self._media_hover_scrubber = MediaBinHoverScrubber(
                self.bin,
                lambda mid: next((m for m in self.project.media if m.id == mid), None),
            )
        box.addWidget(self.bin, 1)

        # Collapsible Drawer for Folders, Usage filter, Organize actions & Track/Proxy/Log tools
        from .ui_studio_widgets import CollapsibleDrawer
        self.media_organize_drawer = CollapsibleDrawer(tr('Folders & Organize'), expanded=False)
        org_v = self.media_organize_drawer.body_layout
        bin_tools_row = QHBoxLayout(); bin_tools_row.setContentsMargins(0, 0, 0, 0); bin_tools_row.setSpacing(4)
        for label, icon_name, callback in [
            ('New bin', 'icon-folder-plus.svg', self.create_media_bin_dialog),
            ('Rename bin', 'icon-rename.svg', self.rename_media_bin_dialog),
            ('Import audio', 'icon-tab-audio.svg', self.import_audio_dialog),
            ('Import audio from link', 'icon-plus.svg', self.import_audio_url_dialog),
        ]:
            bin_tools_row.addWidget(self._icon_button(tr(label), icon_name, callback, width=26))
        bin_tools_row.addWidget(self.media_usage_filter, 1)
        org_v.addLayout(bin_tools_row)
        org_v.addWidget(self.media_tree)
        # Keep hidden media_split alias for any legacy inspection
        self.media_split = self.media_organize_drawer

        meta_row = QHBoxLayout(); meta_row.setSpacing(6); meta_row.setContentsMargins(0, 0, 0, 0)
        self.media_count = QLabel(''); self.media_count.setStyleSheet('color: #747A91; font-size: 8.5pt;'); meta_row.addWidget(self.media_count)
        self.media_actions = QComboBox(); self.media_actions.setAccessibleName(tr('Organize media'))
        for text in ['Organize media', 'Move selected media…', 'Move bin…', 'Delete empty bin', 'Remove selected unused media']:
            self.media_actions.addItem(tr(text))
        self.media_actions.activated.connect(self._media_action); meta_row.addWidget(self.media_actions, 1)
        self.media_actions.setToolTip(tr('Project organization only. Original files are never moved or deleted.'))
        org_v.addLayout(meta_row)
        box.addWidget(self.media_organize_drawer)
        layout.addWidget(self.media_browser, 1)
        self.toggle_media_view_mode()
        self.media_search.textChanged.connect(self.refresh_media_results)
        self.media_type_filter.currentIndexChanged.connect(self._sync_media_type_pills_and_refresh)
        self.media_usage_filter.currentIndexChanged.connect(self.refresh_media_results)

    def _select_media_type_pill(self, value: str):
        idx = self.media_type_filter.findData(value)
        if idx >= 0:
            self.media_type_filter.setCurrentIndex(idx)

    def _sync_media_type_pills_and_refresh(self, *_):
        cur = self.media_type_filter.currentData()
        for val, pill in getattr(self, 'media_type_pills', {}).items():
            pill.blockSignals(True)
            pill.setChecked(val == cur)
            pill.blockSignals(False)
        self.refresh_media_results()

    def selected_media_ids(self):
        valid = {m.id for m in visible_media(self.project, self.media_scope, self.media_search.text(),
                    self.media_type_filter.currentData(), self.media_usage_filter.currentData())}
        return [self.bin.item(i).data(ROLE) for i in range(self.bin.count())
                if self.bin.item(i).isSelected() and not self.bin.item(i).isHidden()
                and self.bin.item(i).data(ROLE) in valid]

    def refresh_media_browser(self):
        if self._media_browser_editor != (self.editor, self.editor.session_id):
            self._media_browser_editor = (self.editor, self.editor.session_id)
            self.media_scope = ALL_MEDIA
            self._media_pending.clear()
            self.bin.clear()
            self._media_browser_signature = None
        signature = (
            self.editor.session_id,
            self.media_scope,
            self.media_search.text(),
            self.media_type_filter.currentData(),
            self.media_usage_filter.currentData(),
            tuple(self._media_pending.items()),
            tuple((m.id, m.name, m.path, m.duration, m.width, m.height,
                   m.has_video, m.has_audio, getattr(m, 'compound_id', ''))
                  for m in self.project.media),
            tuple((entry.id, entry.name, entry.media_id, entry.in_num, entry.in_den,
                   entry.out_num, entry.out_den, entry.capture_fps_num, entry.capture_fps_den)
                  for entry in self.project.source_ranges),
            tuple((b.id, b.name, b.parent_id) for b in self.project.media_bins),
            tuple(sorted(self.project.media_bin_ids.items())),
        )
        if signature == self._media_browser_signature:
            # Timeline edits do not alter the media browser.  Preserve the
            # existing rows and only continue the non-destructive status scan.
            self.request_media_status_scan()
            return
        selected = self.media_scope
        expanded = set()
        def remember(parent):
            for i in range(parent.childCount()):
                child = parent.child(i)
                if child.isExpanded(): expanded.add(child.data(0, ROLE))
                remember(child)
        remember(self.media_tree.invisibleRootItem())
        self.media_tree.blockSignals(True); self.media_tree.clear()
        nodes = {}
        from .ui import _ui_icon
        folder_icon = _ui_icon('icon-folder.svg')
        for label, value in [('All media', ALL_MEDIA), ('Unfiled media', UNFILED_MEDIA)]:
            item = QTreeWidgetItem([tr(label)]); item.setData(0, ROLE, value); item.setIcon(0, folder_icon)
            self.media_tree.addTopLevelItem(item); nodes[value] = item
        for entry in self.project.media_bins:
            item = QTreeWidgetItem([entry.name]); item.setData(0, ROLE, entry.id); item.setIcon(0, folder_icon); nodes[entry.id] = item
        for entry in self.project.media_bins:
            item = nodes[entry.id]
            if entry.parent_id in nodes: nodes[entry.parent_id].addChild(item)
            else: self.media_tree.addTopLevelItem(item)
            item.setExpanded(entry.id in expanded)
        # Keep this virtual item after user bins so existing projects retain
        # their tree order while every project gets a discoverable audio shelf.
        audio_item = QTreeWidgetItem([tr('Audio library')]); audio_item.setData(0, ROLE, AUDIO_MEDIA); audio_item.setIcon(0, folder_icon)
        self.media_tree.addTopLevelItem(audio_item); nodes[AUDIO_MEDIA] = audio_item
        self.media_scope = selected if selected in nodes else ALL_MEDIA
        self.media_tree.setCurrentItem(nodes[self.media_scope])
        self.media_tree.blockSignals(False)
        self.request_media_status_scan()
        self.refresh_media_results()
        self._media_browser_signature = signature

    def retranslate_media_browser(self):
        # Language changes preserve Qt item identity, focus and staged selection.
        self.media_tree.setAccessibleName(tr('Media bins'))
        for val, label_key in (('all', 'All'), ('video', 'Video'), ('audio', 'Audio only')):
            pill = getattr(self, 'media_type_pills', {}).get(val)
            if pill is not None:
                pill.setText(tr(label_key))
                pill.setToolTip(tr(label_key))
        for index, label in ((0, 'All media'), (1, 'Unfiled media')):
            item = self.media_tree.topLevelItem(index)
            if item is not None: item.setText(0, tr(label))
        for index in range(self.media_tree.topLevelItemCount()):
            item = self.media_tree.topLevelItem(index)
            if item is not None and item.data(0, ROLE) == AUDIO_MEDIA:
                item.setText(0, tr('Audio library'))
                break
        media = {m.id: m for m in self.project.media}
        for index in range(self.bin.count()):
            item = self.bin.item(index)
            source = media.get(item.data(ROLE))
            if source is not None: item.setText(self._media_result_text(source))

    def _media_result_text(self, media):
        details = tr('{duration:.2f}s · {width}×{height}', duration=media.duration, width=media.width, height=media.height) if media.has_video else tr('Audio · {duration:.2f}s', duration=media.duration)
        if getattr(media, 'compound_id', ''):
            return f'⧉ {media.name}\n{details}'
        key = (self.editor, self.editor.session_id, media.id, media.path)
        missing = self._media_status_cache.get(key) is False
        checking = key in self._media_status_waiting
        unknown = key in self._media_status_uncertain or (key in self._media_status_cache and self._media_status_cache[key] is None)
        prefix = (str(tr('MISSING · ')) if missing else '') + (str(tr('Checking… · ')) if checking else str(tr('Unavailable status · ')) if unknown else '')
        saved_count = sum(entry.media_id == media.id for entry in self.project.source_ranges)
        if saved_count:
            details += ' · ' + tr('Saved ranges: {count}', count=saved_count)
        return f'{prefix}{media.name}\n{details}'

    def request_media_status_scan(self, *, force: bool = False):
        """Coalesce actual browser refreshes; filter keystrokes never call this.

        Avoid re-scanning and flashing 'Checking…' on already-verified media items
        when editing the timeline or adding clips to large projects.
        """
        if self._media_status_closed or self.closing: return
        snapshot = (self.editor, self.editor.session_id,
                    tuple((m.id, m.path) for m in self.project.media))
        valid = {(snapshot[0], snapshot[1], mid, path) for mid, path in snapshot[2]}
        if force:
            self._media_status_cache.clear()
            self._media_status_uncertain.clear()
        else:
            self._media_status_cache = {key: value for key, value in self._media_status_cache.items() if key in valid}
            self._media_status_uncertain.intersection_update(valid)
        uncached_pairs = tuple(
            (mid, path) for mid, path in snapshot[2]
            if (snapshot[0], snapshot[1], mid, path) not in self._media_status_cache
        )
        if not uncached_pairs:
            self._media_status_waiting.clear()
            self._media_status_pending = None
            return
        waiting_keys = {(snapshot[0], snapshot[1], mid, path) for mid, path in uncached_pairs}
        active = self._media_status_job
        if active is not None:
            if snapshot == active.media_snapshot and not active.cancel.is_set(): return
            self._media_status_waiting = waiting_keys
            self._media_status_pending = (snapshot[0], snapshot[1], uncached_pairs)
            active.cancel.set()
            return
        self._media_status_waiting = waiting_keys
        self._media_status_pending = None
        self._start_media_status_batch(snapshot, uncached_pairs)

    def _start_media_status_batch(self, snapshot, remaining):
        from .ui import Job
        batch, tail = remaining[:128], remaining[128:]
        def operation(cancel, progress):
            results = []
            for mid, path in batch:
                if cancel.is_set(): break
                if isinstance(path, str) and path.startswith('compound://'):
                    results.append((mid, path, True))
                    continue
                try:
                    # Reject network strings before stat. Errors remain unknown,
                    # not a confident missing-source diagnosis.
                    exists = local_import_path(path).exists()
                except (OSError, RuntimeError, ValueError, TypeError):
                    exists = None
                results.append((mid, path, exists))
            return results
        job = Job(operation, self)
        job.media_snapshot = snapshot
        job.media_status_failed = False
        self._media_status_job = job
        def accept(results):
            if not isValid(self) or not isValid(job): return
            if (self._media_status_job is not job or job.cancel.is_set()
                    or self.closing or self._media_status_closed
                    or self.editor is not snapshot[0] or self.editor.session_id != snapshot[1]): return
            current = {m.id: m.path for m in self.project.media}
            for mid, path, exists in results:
                if current.get(mid) != path: continue
                key = (snapshot[0], snapshot[1], mid, path)
                self._media_status_cache[key] = exists
                self._media_status_waiting.discard(key)
                self._media_status_uncertain.discard(key)
            self.retranslate_media_browser()
        def finish():
            if not isValid(self) or not isValid(job): return
            if self._media_status_job is not job:
                job.deleteLater()
                return
            self._media_status_job = None
            job.deleteLater()
            if self._media_status_delete_pending:
                self._media_status_delete_pending = False
                self._media_status_close_pending = False
                self._media_status_close_timer.stop()
                self._job_close_timer.stop()
                self.close()
                self.deleteLater()
                return
            if self._media_status_close_pending:
                self._media_status_close_timer.start(0)
                return
            if self._media_status_closed or self.closing: return
            pending = self._media_status_pending
            self._media_status_pending = None
            if pending is not None:
                if pending[0] is self.editor and pending[1] == self.editor.session_id and pending[2]:
                    self._start_media_status_batch(pending, pending[2])
            elif (job.cancel.is_set() or job.media_status_failed):
                if self.editor is snapshot[0] and self.editor.session_id == snapshot[1]:
                    stale = {(snapshot[0], snapshot[1], mid, path) for mid, path in remaining}
                    stale.intersection_update(self._media_status_waiting)
                    self._media_status_waiting.difference_update(stale)
                    self._media_status_uncertain.update(stale)
                    self.retranslate_media_browser()
            elif (tail and self.editor is snapshot[0]
                    and self.editor.session_id == snapshot[1]):
                self._start_media_status_batch(snapshot, tail)
        job.result.connect(accept)
        job.failed.connect(lambda _: setattr(job, 'media_status_failed', True))
        job.finished.connect(finish)
        job.start()

    def close_media_status(self):
        """Return False while cleanup is pending; never block Qt's event loop."""
        if hasattr(self, '_media_thumbnails'):
            self._media_thumbnails.close()
        self._media_status_closed = True
        self._media_status_waiting.clear()
        self._media_status_pending = None
        job = self._media_status_job
        if job is None or job.isFinished():
            self._media_status_close_pending = False
            self._media_status_close_timer.stop()
            if job is not None:
                job.cancel.set()
                self._media_status_job = None
            return True
        self._media_status_close_pending = True
        job.cancel.set()
        return False

    def defer_media_status_delete(self):
        """Retain only our background owner during explicit QObject disposal.

        Foreground task ownership remains the caller's existing responsibility;
        this must never turn an active foreground leak into a hidden shutdown.
        """
        if self.jobs: return False
        job = self._media_status_job
        if job is None: return False
        self.closing = True
        if job.isFinished():
            self.close_media_status()
            return False
        self._media_status_delete_pending = True
        self.centralWidget().setEnabled(False); self.menuBar().setEnabled(False)
        self.close_media_status()
        return True

    def _finish_media_status_close(self):
        if not isValid(self): return
        if (self._media_status_close_pending and self._media_status_closed
                and self.closing and self._media_status_job is None):
            self.close()

    def reopen_media_status(self):
        if self._media_status_delete_pending or not self._media_status_closed: return
        self._media_status_close_timer.stop()
        self._media_status_close_pending = False
        self._media_status_closed = False
        self.closing = False
        self.centralWidget().setEnabled(True); self.menuBar().setEnabled(True)
        self.request_media_status_scan()

    def refresh_media_results(self, *_):
        selected = {item.data(ROLE) for item in self.bin.selectedItems()
                    if not item.data(PENDING_ROLE)}
        current = self.bin.currentItem().data(ROLE) if self.bin.currentItem() else None
        self.bin.clear()
        media = visible_media(self.project, self.media_scope, self.media_search.text(),
                              self.media_type_filter.currentData(), self.media_usage_filter.currentData())
        pending_count = 0
        # Show an immediate, non-selectable placeholder for each staged path.
        # This removes the long empty/grey import wait while ffprobe runs.
        if self.media_scope in (ALL_MEDIA, UNFILED_MEDIA):
            needle = self.media_search.text().casefold().strip()
            for path, name in self._media_pending.items():
                if needle and needle not in name.casefold() and needle not in path.casefold():
                    continue
                item = QListWidgetItem(tr('Checking media… · {name}', name=name))
                item.setData(ROLE, path)
                item.setData(PENDING_ROLE, True)
                item.setToolTip(tr('Reading metadata…'))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable & ~Qt.ItemFlag.ItemIsDragEnabled)
                self.bin.addItem(item)
                pending_count += 1
        for m in media:
            item = QListWidgetItem(self._media_result_text(m)); item.setData(ROLE, m.id)
            item.setData(PENDING_ROLE, False)
            item.setToolTip(m.path)
            self._apply_media_icon(item, m)
            self.bin.addItem(item)
            if m.id == current: self.bin.setCurrentItem(item, QtCoreSelection.NoUpdate)
            item.setSelected(m.id in selected)
        self.media_count.setText(tr('{shown} of {total} media', shown=len(media) + pending_count,
                                    total=len(self.project.media) + pending_count))

    def toggle_media_view_mode(self, *_):
        self._media_grid_mode = not getattr(self, '_media_grid_mode', False)
        if hasattr(self, 'media_view_toggle'):
            self.media_view_toggle.setChecked(self._media_grid_mode)
        if self._media_grid_mode:
            self.bin.setViewMode(QListView.ViewMode.IconMode)
            self.bin.setResizeMode(QListView.ResizeMode.Adjust)
            self.bin.setMovement(QListView.Movement.Static)
            self.bin.setWrapping(True)
            self.bin.setWordWrap(True)
            self.bin.setIconSize(QSize(156, 88))
            self.bin.setGridSize(QSize(166, 118))
            self.bin.setSpacing(6)
        else:
            self.bin.setViewMode(QListView.ViewMode.ListMode)
            self.bin.setWrapping(False)
            self.bin.setWordWrap(False)
            self.bin.setIconSize(QSize(88, 50))
            self.bin.setGridSize(QSize())
            self.bin.setSpacing(2)
        # QListView's mode/movement presets can disable outgoing dragging.
        self.bin.configure_timeline_drag()
        self._refresh_media_icons()

    @staticmethod
    def _format_badge_duration(seconds: float) -> str:
        total = max(0, int(round(float(seconds or 0.0))))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f'{h}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'

    def _thumbnail_dpr(self) -> float:
        try:
            dpr = float(self.devicePixelRatioF())
        except Exception:
            dpr = 1.0
        return max(2.0, min(3.0, dpr))

    def _decorate_media_card(self, source_pixmap: QPixmap | None, media, w: int, h: int) -> QIcon:
        dpr = self._thumbnail_dpr()
        pw = max(1, int(round(w * dpr)))
        ph = max(1, int(round(h * dpr)))
        card = QPixmap(pw, ph)
        card.setDevicePixelRatio(dpr)
        card.fill(Qt.GlobalColor.transparent)
        p = QPainter(card)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 7.0, 7.0)
        p.setClipPath(clip_path)
        if media.has_video and source_pixmap is not None and not source_pixmap.isNull():
            # Keep physical high-resolution pixels intact when painting onto the HiDPI card.
            if source_pixmap.width() >= pw and source_pixmap.height() >= ph:
                scaled = source_pixmap.scaled(
                    pw, ph,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
            else:
                scaled = source_pixmap.scaled(
                    pw, ph,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
            sx = max(0, (scaled.width() - pw) // 2)
            sy = max(0, (scaled.height() - ph) // 2)
            p.drawPixmap(QRectF(0.0, 0.0, float(w), float(h)), scaled, QRectF(float(sx), float(sy), float(pw), float(ph)))
            # Keep 70% of the picture completely unobstructed; add only a light bottom gradient behind badges.
            scrim = QLinearGradient(0, h * 0.70, 0, h)
            scrim.setColorAt(0.0, QColor(8, 8, 16, 0))
            scrim.setColorAt(1.0, QColor(8, 8, 16, 88))
            p.fillRect(rect, scrim)
        elif getattr(media, 'compound_id', ''):
            bg = QLinearGradient(0, 0, w, h)
            bg.setColorAt(0.0, QColor('#163b42'))
            bg.setColorAt(1.0, QColor('#0e2329'))
            p.fillRect(rect, bg)
            p.setPen(QColor('#4ee0c4'))
            f = QFont(p.font()); f.setPointSize(max(7, h // 5)); f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, '⧉')
        elif media.has_video:
            bg = QLinearGradient(0, 0, w, h)
            bg.setColorAt(0.0, QColor('#1f1c35'))
            bg.setColorAt(1.0, QColor('#131222'))
            p.fillRect(rect, bg)
            p.setPen(QColor('#987dff'))
            f = QFont(p.font()); f.setPointSize(max(7, h // 5)); f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'VIDEO')
        else:
            bg = QLinearGradient(0, 0, w, h)
            bg.setColorAt(0.0, QColor('#112630'))
            bg.setColorAt(1.0, QColor('#0c1922'))
            p.fillRect(rect, bg)
            bars = (0.26, 0.60, 0.44, 0.92, 0.68, 0.34, 0.84, 0.56, 0.96, 0.64, 0.40, 0.76, 0.48, 0.28)
            mid_y = h * 0.52
            step = (w - 14.0) / max(1, len(bars))
            p.setPen(QPen(QColor('#4fd2e8'), max(1.6, step * 0.48), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for idx, amp in enumerate(bars):
                bx = 7.0 + idx * step + step * 0.5
                half = amp * (h * 0.30)
                p.drawLine(int(bx), int(mid_y - half), int(bx), int(mid_y + half))

        # Studio 2.2 sleek bottom-left duration badge + bottom-right resolution badge (4K / 1080p)
        dur_text = self._format_badge_duration(media.duration)
        bf = QFont(p.font()); bf.setPointSize(max(6, min(8, h // 7))); bf.setWeight(QFont.Weight.DemiBold)
        p.setFont(bf)
        fm = p.fontMetrics()
        bw = fm.horizontalAdvance(dur_text) + 9
        bh = fm.height() + 3
        brect = QRectF(5, h - bh - 4, bw, bh)
        p.setPen(QPen(QColor(255, 255, 255, 42), 0.7))
        p.setBrush(QColor(8, 10, 16, 178))
        p.drawRoundedRect(brect, 4.0, 4.0)
        p.setPen(QColor('#FFFFFF'))
        p.drawText(brect, Qt.AlignmentFlag.AlignCenter, dur_text)
        if media.has_video and getattr(media, 'width', 0) and getattr(media, 'height', 0):
            long_edge = max(int(media.width), int(media.height))
            res_tag = '4K' if long_edge >= 3800 else ('2K' if long_edge >= 2500 else ('1080p' if long_edge >= 1900 else ('720p' if long_edge >= 1200 else '')))
            if res_tag:
                rw = fm.horizontalAdvance(res_tag) + 8
                rrect = QRectF(w - rw - 5, h - bh - 4, rw, bh)
                p.setPen(QPen(QColor(255, 255, 255, 42), 0.7))
                p.setBrush(QColor(8, 10, 16, 178))
                p.drawRoundedRect(rrect, 4.0, 4.0)
                p.setPen(QColor('#E2E8FA'))
                p.drawText(rrect, Qt.AlignmentFlag.AlignCenter, res_tag)

        p.setClipping(False)
        # Reset brush to NoBrush before stroking the outer card frame so the badge fill never tints the thumbnail!
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor('#4ee0c4' if getattr(media, 'compound_id', '') else ('#4A4F6B' if media.has_video else '#3596AD')), 1))
        p.drawRoundedRect(rect, 7.0, 7.0)
        p.end()
        # Bind the crisp HiDPI pixmap to Normal, Selected, and Active modes so Qt
        # never washes selected video thumbnails with a blurry purple highlight overlay.
        icon = QIcon()
        icon.addPixmap(card, QIcon.Mode.Normal)
        icon.addPixmap(card, QIcon.Mode.Selected)
        icon.addPixmap(card, QIcon.Mode.Active)
        return icon

    @staticmethod
    def _representative_thumb_second(duration: float) -> float:
        dur = max(0.0, float(duration or 0.0))
        if dur > 60.0:
            # Skip studio logos / black fade-ins on long movies.
            return min(24.0, dur * 0.05)
        return min(3.0, dur * 0.15)

    def _apply_media_icon(self, item, media):
        w, h = (156, 88) if getattr(self, '_media_grid_mode', False) else (88, 50)
        dpr = self._thumbnail_dpr()
        pw, ph = max(2, (int(round(w * dpr)) // 2) * 2), max(2, (int(round(h * dpr)) // 2) * 2)
        ts = self._representative_thumb_second(media.duration)
        pixmap = (self._media_thumbnails.get(media.path, ts, pw, ph, color_info=thumbnail_color_info(media))
                  if media.has_video and not getattr(media, 'compound_id', '') else None)
        item.setIcon(self._decorate_media_card(pixmap, media, w, h))

    def preview_selected_media(self):
        """Preview the double-clicked media clip in the docked Source Monitor without adding it to the timeline."""
        ids = self.selected_media_ids()
        if not ids:
            cur = self.bin.currentItem()
            if cur is not None and not cur.data(PENDING_ROLE):
                mid = cur.data(ROLE)
                if isinstance(mid, str) and mid:
                    ids = [mid]
        if not ids:
            return False
        media = next((m for m in self.project.media if m.id == ids[0]), None)
        if media is None or getattr(media, 'compound_id', ''):
            return False
        if hasattr(self, 'player'):
            self.player.pause()
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
        monitor = getattr(self, 'docked_source_monitor', None)
        if monitor is not None:
            monitor.preview_media(media.id, autoplay=True)
            self.statusBar().showMessage(
                tr('Previewing source "{name}" · Press I/O to mark range, or drag to timeline.', name=media.name),
                5000,
            )
            return True
        if hasattr(self, 'open_source_viewer'):
            return self.open_source_viewer() is not None
        return False

    def _refresh_media_icons(self):
        if not isValid(self) or self.closing:
            return
        by_id = {m.id: m for m in self.project.media}
        for i in range(self.bin.count()):
            item = self.bin.item(i)
            media = by_id.get(item.data(ROLE))
            if media is not None:
                self._apply_media_icon(item, media)

    def _open_media_bin_context_menu(self, pos):
        from PySide6.QtWidgets import QMenu
        from .ui_proxy_media import open_proxy_media
        menu = QMenu(self)
        sel = [m for m in self.project.media if m.id in set(self.selected_media_ids())]
        has_vid = any(m.has_video and not m.compound_id and m.input_encoding == 'rec709' for m in sel)
        act_prev = menu.addAction(tr('Preview in Source Monitor'), self.preview_selected_media)
        act_prev.setEnabled(bool(sel) and not getattr(sel[0], 'compound_id', ''))
        act_add = menu.addAction(tr('Add to timeline'), self.add_selected_media)
        act_add.setEnabled(bool(sel))
        menu.addSeparator()
        act_gen = menu.addAction(tr('Generate 720p proxy'), lambda: self.quick_generate_proxies_for_selection())
        act_gen.setEnabled(has_vid and not self.jobs)
        act_det = menu.addAction(tr('Detach proxy'), lambda: self.quick_detach_proxies_for_selection())
        act_det.setEnabled(has_vid and not self.jobs)
        menu.addAction(tr('Proxy media manager…'), lambda: open_proxy_media(self))
        menu.exec(self.bin.viewport().mapToGlobal(pos))

    def quick_generate_proxies_for_selection(self):
        from .media import probe
        from .proxy_media import ProxyMediaStore, proxy_root
        sel = [m for m in self.project.media if m.id in set(self.selected_media_ids())
               and m.has_video and not m.compound_id and m.input_encoding == 'rec709']
        if not sel or self.jobs or self.closing:
            return
        store = ProxyMediaStore(proxy_root(self.workspace_settings))
        paths = [m.path for m in sel]
        editor, session = self.editor, self.editor.session_id
        def operation(cancel, progress):
            for i, path in enumerate(paths):
                if cancel.is_set():
                    return
                origin = probe(path)
                w_p, h_p = (720, 1280) if origin.height > origin.width else (1280, 720)
                store.generate(path, width=w_p, height=h_p, cancel=cancel)
                progress((i + 1) / len(paths))
        def done(_):
            if self.editor is editor and editor.session_id == session and not self.closing:
                self.workspace_settings.setValue('proxy/enabled', True)
                if hasattr(self, 'proxy_mode_pill'):
                    self.proxy_mode_pill.setChecked(True)
                    self.proxy_mode_pill.setText(tr('Proxy'))
                if hasattr(self, 'quick_monitor'):
                    self.quick_monitor.stop()
                    self.quick_monitor.seek(self.timeline.playhead, moved=True)
                self.statusBar().showMessage(tr('Generated 720p proxy media for {count} clip(s) (export uses originals).', count=len(paths)), 6000)
        self.start_job(tr('Preparing proxy media…'), operation, done, 'proxy')

    def quick_detach_proxies_for_selection(self):
        from .proxy_media import ProxyMediaStore, proxy_root
        sel = [m for m in self.project.media if m.id in set(self.selected_media_ids()) and m.has_video]
        if not sel:
            return
        store = ProxyMediaStore(proxy_root(self.workspace_settings))
        for m in sel:
            store.forget(m.path)
        if hasattr(self, 'quick_monitor'):
            self.quick_monitor.stop()
            self.quick_monitor.seek(self.timeline.playhead, moved=True)
        self.statusBar().showMessage(tr('Detached proxy media for selected clip(s).'), 4000)

    def _media_scope_changed(self, current, previous=None):
        self.media_scope = current.data(0, ROLE) if current else ALL_MEDIA
        self.refresh_media_results()

    def _real_media_bin(self):
        return self.media_scope if self.media_scope not in (ALL_MEDIA, UNFILED_MEDIA, AUDIO_MEDIA) else None

    def create_media_bin_dialog(self):
        name, ok = QInputDialog.getText(self, tr('New bin'), tr('Bin name'))
        if ok:
            created = self.edit(lambda: self.editor.create_media_bin(name, self._real_media_bin()))
            if created:
                self.media_scope = created.id; self.refresh_media_browser()

    def rename_media_bin_dialog(self):
        entry = next((b for b in self.project.media_bins if b.id == self._real_media_bin()), None)
        if entry is None: return
        name, ok = QInputDialog.getText(self, tr('Rename bin'), tr('Bin name'), text=entry.name)
        if ok: self.edit(lambda: self.editor.rename_media_bin(entry.id, name))

    def _choose_media_destination(self, *, bin_move=False):
        entries = list(self.project.media_bins)
        by_id = {b.id: b for b in entries}
        def label(entry):
            parts = [entry.name]; parent = entry.parent_id
            while parent in by_id:
                parts.insert(0, by_id[parent].name); parent = by_id[parent].parent_id
            return ' / '.join(parts) + ' [' + entry.id + ']'
        labels = [str(tr('Top level') if bin_move else tr('Unfiled media'))] + [label(b) for b in entries]
        chosen, ok = QInputDialog.getItem(self, tr('Choose destination'), tr('Destination'), labels, 0, False)
        if not ok: return False, None
        index = labels.index(chosen)
        return True, entries[index - 1].id if index else None

    def _media_action(self, index):
        self.media_actions.setCurrentIndex(0)
        if index == 1:
            ids = self.selected_media_ids()
            if not ids: return
            ok, target = self._choose_media_destination()
            if ok: self.edit(lambda: self.editor.move_media_to_bin(ids, target))
        elif index == 2:
            source = self._real_media_bin()
            if source is None: return
            ok, target = self._choose_media_destination(bin_move=True)
            if ok: self.edit(lambda: self.editor.reparent_media_bin(source, target))
        elif index == 3:
            source = self._real_media_bin()
            if source is not None: self.edit(lambda: self.editor.delete_media_bin(source))
        elif index == 4:
            ids = self.selected_media_ids()
            if ids: self.edit(lambda: self.editor.remove_unused_media(ids))

    def import_paths(self, paths, input_encoding='rec709'):
        if self.import_job or self.closing: return
        paths = _expand_import_candidates(paths)
        if self.media_scope == AUDIO_MEDIA and input_encoding == 'rec709':
            # A normal import or file drop here extracts audio, but never
            # initiates a network request. Links have their own explicit action.
            return self.import_audio_sources(paths, allow_links=False)
        known = {os.path.normcase(m.path) for m in self.project.media}
        paths = tuple(p for p in paths if os.path.normcase(str(p)) not in known)
        if not paths: return
        # Stage visible placeholders before any filesystem probe. They are
        # intentionally not Media objects and cannot be dragged or appended.
        self._media_pending.update({str(path): Path(path).name for path in paths})
        self.refresh_media_results()
        # Snapshot strings only. Filesystem canonicalization/probing is worker-only.
        existing_paths = tuple(m.path for m in self.project.media)
        from . import ui
        def operation(cancel, progress):
            results, errors = [], []
            seen = set()
            for path in existing_paths:
                if cancel.is_set(): return [], []
                try: identity = str(local_import_path(path).resolve())
                except (OSError, RuntimeError, ValueError): identity = str(path)
                seen.add(os.path.normcase(identity))
            candidates = []
            for path in paths:
                if cancel.is_set():
                    break
                try:
                    canonical = str(local_import_path(path).resolve())
                    identity = os.path.normcase(canonical)
                    if identity not in seen:
                        candidates.append((canonical, Path(path).name))
                        seen.add(identity)
                except Exception as exc:
                    errors.append(tr('{name}: {error}', name=Path(path).name, error=tr_error(exc)))
            if not candidates:
                return results, errors

            # Media probing is dominated by one ffprobe process per source. On
            # macOS, importing a photo/video batch serially made the UI sit on
            # "Inspecting media…" for a long time. Probe a bounded batch in
            # parallel, preserve the user's file order, and keep cancellation
            # owned by the import job. The project is still committed once on
            # the GUI thread after every probe has completed.
            from .media import probe as _real_probe

            def inspect(entry):
                canonical, display_name = entry
                try:
                    if ui.probe is _real_probe:
                        # Fast probing skips the bounded decoded-video EOF check.
                        # That is safe for ordinary imports, where legacy
                        # metadata is enough for a first timeline, but Apple
                        # Log imports must retain an exact frame endpoint. A
                        # short 8-frame source can otherwise round 0.333333s
                        # down to seven frames when converted to 24 fps.
                        media = (ui.probe(canonical, fast=True) if input_encoding == 'rec709'
                                 else ui.probe(canonical, input_encoding=input_encoding))
                    else:
                        media = (ui.probe(canonical) if input_encoding == 'rec709'
                                 else ui.probe(canonical, input_encoding=input_encoding))
                    media.path = canonical
                    return canonical, display_name, media, None
                except Exception as exc:
                    return canonical, display_name, None, exc

            workers = min(8, max(4, os.cpu_count() or 4), len(candidates))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cutcat-media-probe') as pool:
                futures = [pool.submit(inspect, entry) for entry in candidates]
                ordered = {}
                for index, future in enumerate(as_completed(futures), 1):
                    if cancel.is_set():
                        for pending in futures:
                            pending.cancel()
                        break
                    canonical, display_name, media, error = future.result()
                    ordered[candidates.index((canonical, display_name))] = (media, display_name, error)
                    progress(index / len(candidates))
            for index in sorted(ordered):
                media, display_name, error = ordered[index]
                if error is not None:
                    errors.append(tr('{name}: {error}', name=display_name, error=tr_error(error)))
                elif media is not None:
                    results.append(media)
            return results, errors
        self._start_media_import(operation, pending_paths=paths)

    def _start_media_import(self, operation, *, audio=False, share=False, accept_if=None,
                            require_all=False, pending_paths=()):
        """Use the shared import slot for progress, cancellation and one commit."""
        editor = self.editor
        session = editor.session_id
        self._media_import_generation += 1
        generation = self._media_import_generation
        destination = self._real_media_bin()
        label = tr('Analyzing audio sources…') if audio else tr('Inspecting media…')
        if share:
            label = tr('Reading public Douyin music details… This can take up to 45 seconds.')
        warning = tr('Some audio could not be imported') if audio else tr('Some media could not be imported')
        lifecycle = {}
        pending_paths = tuple(str(path) for path in pending_paths)

        def clear_pending(*_):
            if getattr(self, 'closing', False):
                self._media_pending.clear()
                return
            changed = False
            for path in pending_paths:
                changed = self._media_pending.pop(path, None) is not None or changed
            if changed:
                self.refresh_media_results()

        from .audio_links import AudioImportError
        lease = None
        if audio:
            from .audio_cache import ImportBatch
            from .ui_ai import _MainThreadInvoker
            lease = ImportBatch()
            # No server is started. Use the bounded, cancel-safe Qt bridge
            # for this worker alone, independent of any localhost connection.
            bridge = _MainThreadInvoker()

        def prepare(cancel, progress):
            if lease is None:
                return operation(cancel, progress)
            # Keep this job alive until commit or cleanup. Never make the GUI
            # wait for a full digest or rollback, even on stale/cancelled jobs.
            with lease, lease.capture():
                result = operation(cancel, progress)
                if cancel.is_set():
                    return
                try:
                    # Drain queued GUI edits before the last digest pass.
                    if not bridge.invoke(current):
                        return
                    lease.check()
                    if not cancel.is_set():
                        bridge.invoke(lambda: receive(result))
                except AudioImportError as error:
                    return str(error)
                except TimeoutError as exc:
                    raise AudioImportError(
                        'The window did not respond in time. No audio was added. Please try again.') from exc

        def started(job):
            lifecycle['job'] = job
            if hasattr(job, 'finished'):
                job.finished.connect(clear_pending)
            if hasattr(job, 'failed'):
                job.failed.connect(clear_pending)
            if lease is not None and hasattr(job, 'finished'):
                job.finished.connect(bridge.deleteLater)

        def current():
            job = lifecycle.get('job')
            return (job is not None and self.import_job is job and not self.closing
                    and self.editor is editor and editor.session_id == session
                    and generation == self._media_import_generation)
        def success(result):
            clear_pending()
            if lease is None:
                receive(result)
            elif result:
                QMessageBox.warning(self, warning, tr(result))
            self.refresh_media_results()

        def receive(result):
            job = lifecycle.get('job')
            if lifecycle.get('accepted') or not current() or job.cancel.is_set(): return
            lifecycle['accepted'] = True
            media, errors = result
            errors = list(errors)
            if destination is not None and not any(b.id == destination for b in self.project.media_bins):
                self.statusBar().showMessage(tr('Import discarded: destination bin no longer exists.'), 8000)
                if errors: QMessageBox.warning(self, warning, '\n'.join(errors))
                return
            try:
                if accept_if is not None and not accept_if():
                    raise AudioImportError('Audio import discarded because the selection or project changed.')
                if require_all:
                    if errors or not media:
                        if errors:
                            QMessageBox.warning(self, warning, '\n'.join(errors))
                        return
                    present = {os.path.normcase(m.path) for m in editor.project.media}
                    incoming = {os.path.normcase(m.path) for m in media}
                    if len(incoming) != len(media) or present.intersection(incoming):
                        raise AudioImportError('Some of these tracks are already in this project. No tracks were added.')
                if lease is not None:
                    lease.check_identity([Path(m.path) for m in media] if require_all else None)
                if job.cancel.is_set() or not current():
                    return
                added = editor.import_media_batch(media, destination)
                if lease is not None:
                    lease.accept()
            except AudioImportError as exc:
                added = []; errors.append(tr(str(exc)))
            except Exception as exc:
                added = []; errors.append(tr_error(exc))
            if added:
                # Newly probed local media is already verified on disk — pre-seed
                # the status cache so large projects never flash 'Checking…'.
                for item_m in added:
                    skey = (editor, session, item_m.id, item_m.path)
                    self._media_status_cache[skey] = True
                    self._media_status_waiting.discard(skey)
                    self._media_status_uncertain.discard(skey)
                if audio:
                    self.media_scope = AUDIO_MEDIA
                    self.media_search.clear()
                    self.media_type_filter.setCurrentIndex(0)
                    self.media_usage_filter.setCurrentIndex(0)
                    self.statusBar().showMessage(tr('Added {count} audio item(s) to Audio library.', count=len(added)), 6000)
                self.changed()
                if hasattr(self, 'maybe_schedule_auto_proxy'):
                    self.maybe_schedule_auto_proxy(added)
                imported = {m.id for m in added}
                self.bin.clearSelection()
                for i in range(self.bin.count()):
                    item = self.bin.item(i)
                    if item.data(ROLE) in imported:
                        self.bin.setCurrentItem(item, QtCoreSelection.NoUpdate); item.setSelected(True)
            if errors: QMessageBox.warning(self, warning, '\n'.join(errors))
        self.start_job(label, prepare, success, 'import', before_start=started, is_current=current)

    def import_audio_dialog(self):
        """Import audio files or videos into the dedicated Audio library."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr('Import audio or extract from video'), '',
            tr('Audio and video (*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.opus *.aif *.aiff *.mp4 *.mov *.mkv *.webm *.avi *.m4v);;All files (*)'),
        )
        if paths:
            self.import_audio_sources(paths)

    def import_audio_url_dialog(self):
        url, ok = QInputDialog.getText(
            self, tr('Import audio from link'), tr('Paste an audio or video URL, or a public share link'),
            text='',
        )
        if ok and url.strip():
            from .audio_links import AudioImportError, pasted_link
            try:
                link = pasted_link(url)
            except AudioImportError as exc:
                QMessageBox.warning(self, tr('Import audio from link'), tr(str(exc)))
                return
            self.import_audio_sources([link])

    @staticmethod
    def _audio_import_cache_dir():
        # External downloads are copied to a stable application-owned cache so
        # a project never points at a temporary HTTP response body.
        return Path.home() / 'CutCat' / 'audio-cache'

    def import_audio_sources(self, sources, *, allow_links=True):
        if self.import_job or self.closing:
            return
        sources = tuple(str(s).strip() for s in sources if str(s).strip())
        if not sources:
            return
        cache = self._audio_import_cache_dir()
        from . import audio_media_import

        def operation(cancel, progress):
            results, errors, seen = [], [], set()
            for index, source in enumerate(sources):
                if cancel.is_set():
                    break
                linked = allow_links and audio_media_import.is_media_url(source)
                try:
                    item = source if linked else str(local_import_path(source).absolute())
                    key = item if linked else os.path.normcase(item)
                    if key not in seen:
                        seen.add(key)
                        media, _kind = audio_media_import.prepare_audio_media(
                            item, cache, cancel, lambda p, i=index: progress((i + p) / len(sources)))
                        results.append(media)
                except Exception as exc:
                    # URLs can contain temporary credentials. Never echo them.
                    name = tr('Linked media') if audio_media_import.is_media_url(source) else Path(source).name
                    if isinstance(exc, audio_media_import.AudioImportError):
                        detail = tr(str(exc), status=exc.status) if exc.status is not None else tr(str(exc))
                    elif linked:
                        # Never leak network metadata via unanticipated exceptions.
                        detail = tr('Could not import this link. Try a local audio or video file.')
                    else:
                        detail = tr_error(exc)
                    errors.append(tr('{name}: {error}', name=name, error=detail))
                progress((index + 1) / len(sources))
            return results, errors

        share = allow_links and any(s.lower().startswith(('https://v.douyin.com/',
            'https://www.douyin.com/music/','https://www.iesdouyin.com/share/music/')) for s in sources)
        self._start_media_import(operation, audio=True, share=share)


from PySide6.QtCore import QItemSelectionModel
QtCoreSelection = QItemSelectionModel.SelectionFlag

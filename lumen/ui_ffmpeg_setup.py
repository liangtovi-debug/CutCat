"""Review the exact media tools before authorizing either to run."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
import threading
import unicodedata

from PySide6.QtCore import Qt, QTimer
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from . import ffmpeg_setup as setup
from .ffmpeg_setup import _MACOS, install_ffmpeg_via_winget, winget_available
from .i18n import tr
from .i18n_catalog_ffmpeg import CHECK_ERRORS

_CHECKS = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-tool-check')


def _preview_queued(page):
    # These requests can be queued in non-modal inspectors before start_job
    # adds them to MainWindow.jobs. An idle timer alone is not pending work.
    for name in ('range_preview_dialog', 'final_frame_preview_dialog',
                 'frame_grade_preview_dialog', 'window_animation_dialog'):
        panel = getattr(page, name, None)
        if panel is None or getattr(panel, '_closed_flag', False):
            continue
        if any(getattr(panel, key, None) is not None
               for key in ('job', '_pending', '_waiting_job', '_handoff_context')):
            return True
        if getattr(panel, '_auto_due', False):
            return True
    return False


def _idle_context(window):
    """Reject stale approvals, including jobs that finished while checking."""
    if window is None:
        return ()
    if not window._preview_tab_is_current():
        return None
    host = getattr(window, '_project_tabs', None)
    if host and (host._closing_group or host._confirming_close):
        return None
    state = []
    for page in host.pages() if host else (window,):
        quick = getattr(page, 'quick_monitor', None)
        timeline = getattr(page, 'timeline', None)
        waveform = getattr(getattr(timeline, 'waveforms', None), 'worker', None)
        shuttle = getattr(page, '_shuttle_timer', None)
        if (page.closing or page.jobs or getattr(page, '_media_status_job', None)
                or getattr(quick, 'active', False) or getattr(quick, 'work', None)
                or getattr(quick, 'pending', None) or getattr(quick, 'pending_crisp', None)
                or (shuttle and shuttle.isActive()) or getattr(page, 'preview_pending', False)
                or getattr(page, '_preview_autoplay_scheduled', None) is not None
                or getattr(page, '_preview_autoplay', None) is not None
                or _preview_queued(page) or (waveform and waveform.is_alive())):
            return None
        for thumbs in (getattr(page, '_media_thumbnails', None), getattr(timeline, 'thumbnails', None)):
            if thumbs and any(not future.done() for future in thumbs._inflight.values()):
                return None
        players = page.findChildren(QMediaPlayer)
        main_player = getattr(page, 'player', None)
        if main_player is not None and main_player not in players:
            players.append(main_player)
        if any(player.playbackState() == QMediaPlayer.PlaybackState.PlayingState for player in players):
            return None
        editor = getattr(page, 'editor', None)
        state.append((id(page), page._job_generation, getattr(page, '_preview_tab_epoch', 0),
                      getattr(page, 'preview_request', 0), getattr(quick, 'generation', 0),
                      getattr(page, 'revision', 0), getattr(page, '_preview_generation', 0),
                      id(editor), getattr(editor, 'session_id', None), getattr(editor, 'revision', None)))
    return tuple(state)


def _reason(message):
    if message in CHECK_ERRORS or message == 'Select valid ffmpeg and ffprobe executable files.':
        return tr(message)
    return tr('Could not verify both programs. Check the paths and permissions.')


def _identities(request):
    rows = []
    for tool, selected, actual, digest in zip(
            ('ffmpeg', 'ffprobe'), request.original, request.paths, request.digests, strict=True):
        rows.append(f'{tool}   {selected}')
        if selected != actual:
            rows.append(f'{tr("Resolved path")}   {actual}')
        rows.append(f'SHA-256   {digest}')
    return '\n'.join(rows)


class FFmpegSetupDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.setWindowTitle(tr('FFmpeg Environment & Guided Setup'))
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.resize(740, 364)
        root = QVBoxLayout(self)
        self.banner, self.details = QLabel(), QLabel()
        for label in (self.banner, self.details):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            root.addWidget(label)
        self._fields = QWidget()
        form = QFormLayout(self._fields)
        form.setContentsMargins(0, 0, 0, 0)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.ffmpeg_edit, self.ffprobe_edit = QLineEdit(), QLineEdit()
        for name, edit in zip(('ffmpeg', 'ffprobe'), self._edits):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            button = QPushButton(tr('Browse…'))
            button.clicked.connect(lambda checked=False, field=edit, tool=name: self._browse(field, tool))
            row.addWidget(button)
            form.addRow(name, row)
            edit.textEdited.connect(self._edited)
            edit.textChanged.connect(
                lambda path, field=edit: field.setToolTip(f'<qt>{escape(path)}</qt>'))
        root.addWidget(self._fields)
        self.identity = QPlainTextEdit()
        self.identity.setAccessibleName(tr('Program paths and SHA-256'))
        self.identity.setReadOnly(True)
        self.identity.setTabChangesFocus(True)
        self.identity.setMinimumHeight(self.fontMetrics().lineSpacing() * 7 + 18)
        root.addWidget(self.identity, 1)
        root.addStretch(0)

        self.save_btn = QPushButton(tr('Check and save'))
        self.auto_btn = QPushButton(tr('Restore automatic detection'))
        self.recheck_btn = QPushButton(tr('Re-check'))
        self.approve_btn = QPushButton(tr('Trust and run both programs'))
        self.cancel_btn = QPushButton(tr('Cancel'))
        self.winget_btn = QPushButton(tr('Install FFmpeg via Winget…'))
        self.winget_btn.setHidden(_MACOS)
        self.winget_btn.setEnabled(not _MACOS and winget_available())
        root.addWidget(self.winget_btn)
        self.close_btn = QPushButton(tr('Close'))
        row = QHBoxLayout()
        row.addStretch(1)
        for button in (self.recheck_btn, self.auto_btn, self.save_btn, self.approve_btn, self.cancel_btn, self.close_btn):
            row.addWidget(button)
        root.addLayout(row)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.save_btn.clicked.connect(self._save_paths)
        self.winget_btn.clicked.connect(self._run_winget)
        self.recheck_btn.clicked.connect(self.refresh)
        self.auto_btn.clicked.connect(lambda: self._begin('auto'))
        self.approve_btn.clicked.connect(self._authorize)
        self.cancel_btn.clicked.connect(self._cancel)
        self.close_btn.clicked.connect(self.reject)

        self._arm = QTimer(self)
        self._arm.setSingleShot(True)
        self._arm.setTimerType(Qt.TimerType.PreciseTimer)
        self._arm.timeout.connect(lambda: self.approve_btn.setEnabled(self._phase == 'approval'))
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._poll)
        self._future = self._request = self._context = self._cancel_event = None
        self._lifetime = lifetime = {}
        self.destroyed.connect(lambda *_: lifetime['cancel'].set() if lifetime else None)
        self._discover()

    @property
    def _edits(self):
        return self.ffmpeg_edit, self.ffprobe_edit

    def _controls(self, phase='idle'):
        self._phase = phase
        approval = phase == 'approval'
        idle = phase == 'idle'
        self._fields.setVisible(not approval and phase != 'verify')
        self._fields.setEnabled(idle)
        for widget in (self.save_btn, self.auto_btn, self.recheck_btn):
            widget.setVisible(not approval)
            widget.setEnabled(idle)
        self.winget_btn.setVisible(idle and not _MACOS)
        self.identity.setVisible(approval or phase == 'verify')
        self.approve_btn.setVisible(approval)
        self.cancel_btn.setVisible(not idle)
        self.cancel_btn.setEnabled(phase != 'canceling')
        self.close_btn.setVisible(idle)
        self.cancel_btn.setDefault(not idle)
        self._arm.stop()
        self.approve_btn.setEnabled(False)
        if approval:
            # A second click on the previous screen must never count as consent.
            self.cancel_btn.setFocus()
            self._arm.start(QApplication.doubleClickInterval())
        if idle:
            self._timer.stop()
            self._request = self._context = self._cancel_event = None
            self._lifetime.clear()
            self.identity.clear()

    def _show(self, title, detail, tone='info'):
        self.banner.setText(title)
        self.details.setText(detail)
        style = {'ok': 'background: #102B24; color: #5EEAD4;',
                 'warn': 'background: #2C1D12; color: #FBBF24;',
                 'info': 'background: #222336; color: #E7E7FA;'}
        self.banner.setStyleSheet(style[tone] + 'padding: 8px; border-radius: 7px; font-weight: 600;')

    def _paths(self):
        return tuple(edit.text() for edit in self._edits)

    def _populate(self, paths):
        for edit, path in zip(self._edits, paths, strict=True):
            edit.setText(path)
            edit.setCursorPosition(len(path))

    @staticmethod
    def _guidance():
        return ((tr('Select both programs from one installation, or use automatic detection for existing CutCat or Homebrew tools.')
                 if _MACOS else tr('Choose ffmpeg.exe and ffprobe.exe from the same installation.'))
                + '\n' + tr('Re-check tests the current configuration. To use edited paths, choose Check and save.'))

    def _clear_saved_notice(self):
        # A second failed/cancelled attempt must not inherit the previous
        # success in the editor. Leave unrelated status messages intact.
        notice = getattr(self.owner, '_ffmpeg_setup_notice', None)
        if notice:
            if self.owner.statusBar().currentMessage() == notice:
                self.owner.statusBar().clearMessage()
            self.owner._ffmpeg_setup_notice = None

    def _discover(self):
        self._clear_saved_notice()
        self._show(tr('Finding local programs…'), self._guidance())
        self._start('discover', setup.passive_pair)

    def _edited(self):
        self._clear_saved_notice()
        self._show(tr('Programs edited. Settings unchanged.'), self._guidance())

    def _browse(self, edit, name):
        file_filter = tr('All files (*)') if _MACOS else 'Executable (*.exe);;All files (*)'
        path, _ = QFileDialog.getOpenFileName(self, tr('Locate {name}', name=name), '', file_filter,
                                               options=QFileDialog.Option.DontResolveSymlinks)
        if path:
            selected = Path(path)
            other = self.ffprobe_edit if name == 'ffmpeg' else self.ffmpeg_edit
            edit.setText(path)
            sibling = selected.with_name(('ffprobe' if name == 'ffmpeg' else 'ffmpeg') + ('' if _MACOS else '.exe'))
            # The worker checks both files. Don't stat a user-typed path on
            # the GUI thread, including on a sleeping external drive.
            other.setText(str(sibling))
            self._edited()

    def _start(self, phase, fn, *args, **kwargs):
        self._controls(phase)
        self._future = _CHECKS.submit(fn, *args, **kwargs)
        self._timer.start()

    def _cancel(self):
        if self._cancel_event:
            self._cancel_event.set()
        if self._future and not self._future.done():
            self._future.cancel()
            self._controls('canceling')
            self._show(tr('Canceling…'), tr('Settings unchanged.'))
        else:
            self._future = None
            self._controls()
            self._show(tr('Check canceled. Settings unchanged.'), self._guidance())

    def done(self, result):
        self._cancel()
        self._timer.stop()
        super().done(result)

    def refresh(self):
        self._begin('check')

    def _save_paths(self):
        self._begin('custom')

    def _begin(self, mode):
        if self._phase != 'idle':
            return
        self._clear_saved_notice()
        self._context = _idle_context(self.owner)
        if self._context is None:
            self._show(tr('Pause playback and wait for tasks in all tabs to finish.'), tr('Settings unchanged.'), 'warn')
            return
        self._input = self._paths()
        self._cancel_event = self._lifetime['cancel'] = threading.Event()
        self._show(tr('Checking paths and file identities…'), tr('Settings unchanged.'))
        self._start('prepare', setup.prepare_pair, *(self._input if mode == 'custom' else ()),
                    mode=mode, cancel=self._cancel_event)

    def _current(self):
        return (self.isVisible() and self._input == self._paths() and self._context is not None
                and _idle_context(self.owner) == self._context)

    def _stale(self):
        self._controls()
        self._show(tr('The project or active task changed. Settings unchanged.'), self._guidance(), 'warn')

    def _approve_prompt(self, request):
        # Keep the requested and canonical names readable as separate lines.
        # Bidi overrides or disguised newlines could misrepresent either path.
        if any(not path or path != path.strip()
               or any(unicodedata.category(c) in {'Cc', 'Cf', 'Cs', 'Zl', 'Zp'} for c in path)
               for path in (*request.original, *request.paths)):
            self._controls()
            self._show(tr('Select valid ffmpeg and ffprobe executable files.'), tr('Settings unchanged.'), 'warn')
            return
        self._request = request
        self.identity.setPlainText(_identities(request))
        action = {'custom': tr('If the check passes, save these custom paths.'),
                  'auto': tr('If the check passes, replace the custom selection with this automatically detected pair.'),
                  'check': tr('This check will not change your settings.')}[request.mode]
        self._show(tr('Run a local encode and decode test?'),
                   tr('These programs can access your files and the network. Run them only if you trust their source. SHA-256 identifies the files but cannot prove their origin.')
                   + '\n' + action, 'warn')
        self._controls('approval')

    def _authorize(self):
        if self._phase != 'approval' or self._request is None or not self.approve_btn.isEnabled():
            return
        if not self._current():
            self._stale()
            return
        self._show(tr('Running both programs on a short, silent test clip…'), tr('Settings unchanged.'))
        self._start('verify', setup.verify_pair, self._request, authorized=True, cancel=self._cancel_event)

    def _poll(self):
        # No access to Qt widgets from the executor. Only this owner thread can
        # present an approval or commit, after both worker stages have ended.
        future = self._future
        if future is None or not future.done():
            return
        self._timer.stop()
        self._future = None
        if self._phase == 'canceling':
            self._cancel()
            return
        try:
            if self._phase == 'discover':
                self._populate(future.result())
                self._show(tr('No checks have run yet.'), self._guidance())
                self._controls()
            elif not self._current():
                self._stale()
            elif self._phase == 'prepare':
                self._approve_prompt(future.result())
            elif self._phase == 'verify':
                self._apply(future.result())
        except Exception as exc:
            self._controls()
            self._show(_reason(str(exc)), tr('Settings unchanged.') + '\n' + self._guidance(), 'warn')

    def _apply(self, verified):
        st = verified.status
        request = self._request
        if not st.available or not st.has_x264 or st.missing or st.reason:
            detail = tr('Settings unchanged.')
            if st.missing:
                detail += '\n' + tr('Missing required components') + ' · ' + ', '.join(st.missing)
            self._controls()
            self._show(_reason(st.reason), detail, 'warn')
            return
        if (st.ffmpeg_path, st.ffprobe_path) != request.paths:
            self._controls()
            self._show(tr('The tools or settings changed. Check them again.'), tr('Settings unchanged.'), 'warn')
            return
        if request.mode == 'check':
            title = (tr('Current tools passed the H.264 test.') if request.active else
                     tr('The H.264 test passed. Choose Check and save to use these programs.'))
        else:
            setup.commit_verified_pair(verified, cancel=self._cancel_event)
            title = (tr('H.264 test passed. Custom paths saved.') if request.mode == 'custom'
                     else tr('H.264 test passed. Automatic detection restored.'))
            if self.owner is not None:
                self.owner._ffmpeg_setup_notice = title
                self.owner.statusBar().showMessage(title, 5000)
        self._populate(request.original)
        caps = [f'{label}: {"✓" if available else "—"}'
                for label, available in (('HEVC', st.has_x265), ('ProRes 10-bit', st.has_prores),
                                         ('Rubberband', st.has_rubberband), ('VidStab', st.has_vidstab))]
        self._controls()
        self._show(title, st.version_line + '\n' + tr('Optional components reported by FFmpeg')
                   + '\n' + '  ·  '.join(caps), 'warn' if request.mode == 'check' and not request.active else 'ok')

    def _run_winget(self):
        if self._phase != 'idle' or _MACOS or self.owner is None or _idle_context(self.owner) is None:
            return
        if QMessageBox.question(
            self,
            tr('Install FFmpeg via Winget'),
            tr('Run Windows Package Manager (winget install Gyan.FFmpeg) to install FFmpeg and ffprobe?'),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes or _idle_context(self.owner) is None:
            return
        self.owner.start_job(
            tr('Installing FFmpeg via Winget…'),
            lambda cancel, _progress: install_ffmpeg_via_winget(cancel=cancel),
            lambda _res: self._discover() if self.isVisible() and self._phase == 'idle' else None,
            'ffmpeg_setup',
        )


def open_ffmpeg_setup(window):
    for existing in window.findChildren(FFmpegSetupDialog):
        if existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return existing
    dlg = FFmpegSetupDialog(window)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg

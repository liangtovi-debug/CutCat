"""Choose one cut explicitly and check its audio handles off the GUI thread."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from functools import partial

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QMessageBox, QSpinBox, QVBoxLayout)

from . import media_process
from .audio_crossfade import SOURCE_CHANGED, find_adjacent_audio_cut, verify_overlap_sources
from .color_picker_source import _source_identity
from .i18n import tr, tr_error
from .media import probe
from .model import Editor
from .ui_style import apply_ui_layout_tokens


def _verify_pair(candidate, pair, cancel):
    def check():
        if cancel.is_set():
            raise ValueError('Audio crossfade cancelled.')

    from .render import verify_generated_sources
    verify_generated_sources(replace(candidate, clips=list(pair)), cancel)
    checked = {}
    stamps = {}
    for key in {clip.media_id for clip in pair}:
        original = next(m for m in candidate.media if m.id == key)
        check()
        try:
            stamps[key] = _source_identity(original.path)
            fresh = probe(original.path, input_encoding=original.input_encoding,
                          run_process=partial(media_process.run_cancellable, check_cancel=check))
        except (OSError, ValueError, media_process.SubprocessError) as exc:
            check()
            raise ValueError('Cannot verify both local audio sources.') from exc
        if (not fresh.has_audio or fresh.has_video != original.has_video
                or fresh.audio_offset != original.audio_offset):
            raise ValueError(SOURCE_CHANGED)
        checked[key] = fresh
    verify_overlap_sources(candidate, checked, check_cancel=check, clips=pair)
    return stamps


def _publish(win, candidate, message):
    revision, dirty = win.revision, win.dirty
    try:
        win.editor.publish_audio_crossfade(candidate, on_changed=win.changed)
    except Exception as exc:
        if win.revision != revision or win.dirty != dirty:
            win.revision, win.dirty = revision, dirty
            win.invalidate_preview_frame()
            win.refresh()
        QMessageBox.warning(win, tr('Cannot make this edit'), tr_error(exc))
        return
    win.statusBar().showMessage(message, 5000)


def choose_crossfade(win):
    if win.jobs or win.closing:
        return
    selected = win.selected_clip()
    head = win.timeline.playhead
    project = win.project
    pair = find_adjacent_audio_cut(project, head, track=selected.track if selected else None,
                                   tolerance=24, selected=selected.id if selected else None)
    if not pair or len(win.selected_clip_ids) > 1:
        QMessageBox.information(win, tr('Audio Crossfade'),
                                tr('Select one clip and place the playhead near its adjacent audio cut.'))
        return
    left, right = pair
    try:
        win.editor.guard_track_editable(left.track)
    except ValueError as exc:
        QMessageBox.warning(win, tr('Cannot make this edit'), tr_error(exc))
        return
    previous = next((xf for xf in project.audio_crossfades
                     if (xf.left_clip_id, xf.right_clip_id) == (left.id, right.id)), None)
    context = win._tracking_context(), win.selection_generation

    def current():
        return (not win.closing and win._preview_tab_is_current() and win.project is project
                and context == (win._tracking_context(), win.selection_generation)
                and win.timeline.playhead == head)

    dlg = QDialog(win)
    dlg.setWindowTitle(tr('Audio Crossfade'))
    dlg.setMinimumWidth(400)
    layout = QVBoxLayout(dlg)
    notice = QLabel(tr('Cut at frame {cut} on track {track}. Overlap uses extra audio from both sources. '
                       'Keep headroom for the sum. Saving an overlap requires this version or newer.',
                       cut=left.end, track=left.track))
    notice.setWordWrap(True)
    layout.addWidget(notice)
    if previous and previous.mode == 'legacy':
        legacy = QLabel(tr('Legacy fade out and in. Apply to replace it with an overlap. Cancel keeps the original sound.'))
        legacy.setWordWrap(True)
        layout.addWidget(legacy)
    form = QFormLayout()
    layout.addLayout(form)
    frames = QSpinBox()
    frames.setRange(1, min(left.duration, right.duration, 300))
    frames.setValue(previous.duration_frames if previous else min(12, frames.maximum()))
    form.addRow(tr('Duration (frames)'), frames)
    curve = QComboBox()
    for value, label in [('qsin', tr('Equal power')), ('tri', tr('Linear gain')), ('log', tr('Logarithmic'))]:
        curve.addItem(label, value)
    if previous:
        curve.setCurrentIndex(curve.findData(previous.curve))
    form.addRow(tr('Fade curve'), curve)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    remove = None
    if previous:
        remove = buttons.addButton(tr('Remove fade'), QDialogButtonBox.ButtonRole.DestructiveRole)
        remove.clicked.connect(lambda: dlg.done(2))
    layout.addWidget(buttons)
    apply_ui_layout_tokens(dlg)
    try:
        decision = dlg.exec()
        if not decision or not current() or win.jobs:
            return
        trial = Editor(deepcopy(project))
        if decision == 2 and remove is not None:
            trial.remove_audio_crossfade(previous.id)
            _publish(win, trial.project, tr('Removed audio fade.'))
            return
        try:
            xf = trial.add_audio_crossfade(left.id, right.id, frames.value(), curve.currentData())
        except ValueError as exc:
            QMessageBox.warning(win, tr('Cannot make this edit'), tr_error(exc))
            return
    finally:
        dlg.deleteLater()

    candidate = trial.project
    members = tuple(c for c in candidate.clips if c.id in (left.id, right.id))

    def success(stamps):
        try:
            if current() and all(_source_identity(m.path) == stamps[m.id]
                                 for m in candidate.media if m.id in stamps):
                _publish(win, candidate, tr('Overlapping audio applied for {frames} frames.', frames=xf.duration_frames))
                return
        except (ValueError, OSError, RuntimeError):
            pass
        win.statusBar().showMessage(tr('Edit discarded. The cut or source changed.'), 5000)

    win.start_job(tr('Checking audio handles…'),
                  lambda cancel, progress: _verify_pair(candidate, members, cancel), success, 'audio_crossfade')

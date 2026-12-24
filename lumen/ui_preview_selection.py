"""Window-private In/Out selection; never project markers or Undo records.

Out denotes the displayed final frame; renderer windows remain half-open.
Marks survive same-editor edits/Undo at fixed frames, but never another session.
"""
from .i18n import tr


def selection(window):
    owner = (window.editor, window.editor.session_id)
    if getattr(window, '_preview_selection_owner', None) != owner:
        window._preview_selection_owner = owner
        window._preview_marks = (None, None)
    return window._preview_marks


def selection_error(window):
    return _bounds_error(window, *selection(window))


def export_selection(window):
    """Incomplete marks leave export unrestricted. Invalid pairs must stop it."""
    from .export_timing import frame_bounds
    marks = getattr(getattr(window, 'timeline', None), 'preview_selection', None)
    if marks is None or (isinstance(marks, tuple) and len(marks) == 2
                         and (marks[0] is None or marks[1] is None)):
        return None
    # Delivery shares the frame bounds but not the duration caps of preview.
    return frame_bounds(window.project, marks)


def _bounds_error(window, start, end):
    if start is None or end is None:
        return tr('Set both preview In and Out on the timeline first.')
    if not 0 <= start < end <= window.project.duration_frames:
        return tr('Preview In must precede Out within the current timeline. Out includes its frame.')
    if end - start > 600 or end - start > 10 * window.project.fps:
        return tr('Range preview supports at most 10 seconds and 600 frames.')
    return None


def selection_text(window):
    start, end = selection(window)
    return tr('Session preview · In {start} · Out {end} (inclusive)',
              start='—' if start is None else start, end='—' if end is None else end - 1)


def refresh_selection(window):
    window.timeline.preview_selection = selection(window)
    window.timeline.update()


def set_mark(window, kind):
    if window.closing:
        return
    start, end = selection(window)
    if kind == 'clear':
        start = end = None
    elif window.project.duration_frames > 0:
        frame = min(max(0, window.timeline.playhead), window.project.duration_frames - 1)
        if kind == 'in':
            start = frame
        elif kind == 'out':
            end = frame + 1
    _apply_marks(window, start, end)


def mark_selected_clip(window):
    if window.closing or window.active_selection_type != 'clip':
        return
    clip = window.selected_clip()
    if clip is None:
        return
    # Clip.end is exclusive, as is the internal Out mark. The display
    # subtracts one; never include an extra frame at the next cut.
    error = _bounds_error(window, clip.start, clip.end)
    if error:
        window.statusBar().showMessage(error, 8000)
        return
    selection(window)  # Establish ownership even on the first mark in a new tab.
    _apply_marks(window, clip.start, clip.end)


def _apply_marks(window, start, end):
    window._preview_marks = (start, end)
    refresh_selection(window)
    window.statusBar().showMessage(selection_text(window), 8000)
    dialog = getattr(window, 'range_preview_dialog', None)
    if dialog is not None:
        dialog.check_current()


def preview_selection(window):
    from .ui_range_preview import open_range_preview
    dialog = open_range_preview(window, selected=True)
    if dialog is not None:
        dialog.loop_checkbox.setChecked(True)
        dialog.build_range(autoplay=True)
    return dialog

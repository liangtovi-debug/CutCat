"""UI entry points for importing FCPXML / CMX 3600 EDL / OpenTimelineIO (.otio) & exporting .otio."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox

from .i18n import tr
from .model import Editor
from .timeline_import import export_otio, import_timeline_file


def open_import_timeline_dialog(window):
    """Import an external FCPXML / EDL / OTIO timeline into the active CutCat window."""
    if window.jobs:
        QMessageBox.information(window, tr('Work in progress'), tr('Cancel or finish the current job before importing a timeline.'))
        return
    if not window.confirm_discard():
        return
    path, _ = QFileDialog.getOpenFileName(
        window,
        tr('Import Timeline (FCPXML / EDL / OTIO)'),
        str(Path.home()),
        tr('Timeline interchange (*.fcpxml *.edl *.otio *.xml)'),
    )
    if not path:
        return
    try:
        summary = import_timeline_file(path)
    except Exception as exc:
        QMessageBox.warning(window, tr('Timeline import failed'), str(exc))
        return
    window.editor = Editor(summary.project)
    window.project_path = None
    window.selection = ''
    window.dirty = True
    window.revision += 1
    window.preview_revision = -1
    window.timeline.playhead = 0
    window.refresh()
    msg = tr(
        'Imported {fmt} timeline: {clips} clips, {markers} markers.',
        fmt=summary.format_name, clips=summary.clip_count, markers=summary.marker_count,
    )
    if summary.missing_media:
        msg += '\n' + tr('Offline media files ({count}) — use File → Batch Relink Offline Media to reconnect.', count=len(summary.missing_media))
    QMessageBox.information(window, tr('Timeline imported'), msg)


def open_export_otio_dialog(window):
    """Export current CutCat timeline to portable OpenTimelineIO (.otio) format."""
    if not window.project.clips:
        QMessageBox.information(window, tr('Timeline is empty'), tr('Add at least one clip to the timeline before exporting.'))
        return
    path, _ = QFileDialog.getSaveFileName(
        window, tr('Export OpenTimelineIO (.otio)'),
        str(Path.home() / f'{window.project.name or "cutcat_timeline"}.otio'),
        tr('OpenTimelineIO (*.otio)'),
    )
    if not path:
        return
    if not path.lower().endswith('.otio'):
        path += '.otio'
    try:
        out = export_otio(window.project, path)
        QMessageBox.information(window, tr('Export complete'), tr('OpenTimelineIO timeline exported:\n{path}', path=out))
    except Exception as exc:
        QMessageBox.warning(window, tr('Export failed'), str(exc))

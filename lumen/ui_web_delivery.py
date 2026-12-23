"""Timeline web exports use a detached, original-media project."""
from copy import deepcopy
from PySide6.QtWidgets import QFileDialog

from .i18n import tr
from .web_delivery import export_web


def register_web_actions(window, menu):
    menu.addAction(tr('Export timeline as WebM with audio…'), lambda: start_web_export(window, 'webm'))
    menu.addAction(tr('Export offline HTML player with captions…'), lambda: start_web_export(window, 'html'))


def start_web_export(window, kind):
    w = window
    if w.closing or not w._preview_tab_is_current():
        return
    if w.jobs:
        w.statusBar().showMessage(tr('Finish or cancel the current task first.'), 5000)
        return
    state = w.editor, w.editor.revision, w.revision, w._preview_tab_epoch
    project = deepcopy(w.project)
    if project.duration_frames < 1:
        w.statusBar().showMessage(tr('Add a clip to the timeline before exporting.'), 5000)
        return
    html = kind == 'html'
    path, _ = QFileDialog.getSaveFileName(
        w, tr('Offline player includes the video, audio and transcript') if html else tr('Timeline · VP9 + Opus'),
        'CutCat.' + kind, 'HTML (*.html)' if html else 'WebM (*.webm)',
        options=QFileDialog.Option.DontConfirmOverwrite)
    if not path or w.closing:
        return
    if (w.jobs or not w._preview_tab_is_current()
            or state != (w.editor, w.editor.revision, w.revision, w._preview_tab_epoch)):
        w.statusBar().showMessage(tr('The project changed while export was open. Review the timeline and start export again.'), 7000)
        return
    if not path.lower().endswith('.' + kind):
        path += '.' + kind

    def operation(cancel, progress):
        return export_web(project, path, cancel=cancel, progress=progress)

    def done(output):
        w.statusBar().showMessage(tr('Saved {path}', path=str(output)), 8000)

    return w.start_job(tr('Rendering offline player…') if html else tr('Rendering WebM with audio…'),
                       operation, done, 'export')

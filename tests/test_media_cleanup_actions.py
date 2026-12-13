"""Selected and project-wide unused-reference cleanup differ intentionally."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.i18n import tr
from lumen.model import AVLink, Clip, Editor, Media, MediaBin, Project
from lumen.source_ranges import SourceRange, SourceRangeBinding
from lumen.ui_command_palette import CommandPaletteDialog
from lumen.ui_media_bins import ROLE
from test_ui import app, window


def setup_project(tmp_path):
    assets = []
    originals = {}
    for mid, name, video, audio in (
            ('visible-unused', 'Scope target', True, False),
            ('hidden-unused', 'Separate bin unused', True, False),
            ('range-source', 'Saved range source', True, False),
            ('muted-audio', 'Muted music', False, True),
            ('linked-source', 'Linked video and audio', True, True)):
        p = tmp_path/f'{mid}.fixture'
        p.write_bytes(f'unchanged original bytes: {mid}'.encode())
        originals[p] = (p.stat().st_ino, sha256(p.read_bytes()).hexdigest())
        assets.append(Media(mid, str(p), name, 2.0, 64 if video else 0, 48 if video else 0, video, audio))
    saved = next(Path(m.path) for m in assets if m.id == 'range-source')
    binding = SourceRangeBinding(1, saved.stat().st_size, originals[saved][1], '7' * 64)
    project = Project(media=assets,
                      clips=[Clip('linked-video', 'linked-source', 0, 0, 0, 30, source_audio_enabled=False),
                             Clip('linked-audio', 'linked-source', 2, 0, 0, 30),
                             Clip('muted-music', 'muted-audio', 3, 0, 0, 30, muted=True)],
                      media_bins=[MediaBin('parent', 'Parent'), MediaBin('child', 'Child', 'parent')],
                      media_bin_ids={m.id: 'child' if m.id == 'hidden-unused' else 'parent' for m in assets},
                      source_ranges=[SourceRange('saved', 'Keep reusable source', 'range-source',
                                                 0, 1, 1, 2, 30, 1, binding)],
                      av_links=[AVLink('link', 'linked-video', 'linked-audio', 'linked-source')])
    project.validate()
    return project, originals


def _unchanged_files(originals):
    assert {p: (p.stat().st_ino, sha256(p.read_bytes()).hexdigest()) for p in originals} == originals


def test_scoped_api_rejects_used_muted_linked_and_saved_range_atomically(tmp_path):
    project, originals = setup_project(tmp_path)
    e = Editor(project)
    snapshot = deepcopy(e.project)
    for used, error in (('muted-audio', 'used by timeline'),
                        ('linked-source', 'used by timeline'),
                        ('range-source', 'referenced by saved source ranges')):
        rev = e.revision
        with pytest.raises(ValueError, match=error):
            # One protected item must reject the entire batch, including an
            # otherwise removable item and its valid bin membership.
            e.remove_unused_media(['visible-unused', used])
        assert e.project == snapshot and not e._undo and not e._redo and e.revision == rev
    _unchanged_files(originals)


def test_real_selected_dropdown_and_project_file_action_have_distinct_scope(window, app, tmp_path):
    w = window
    project, originals = setup_project(tmp_path)
    original = deepcopy(project)
    w.editor = Editor(project)
    w.refresh()
    w.resize(1440, 960)
    w.show()
    w.activateWindow()
    app.processEvents()

    # Search leaves only one of two unused media visible. The same selection
    # model drives List/Grid; this goes through the real Organize popup.
    w.media_search.setText('Scope target')
    w.bin.setCurrentRow(0)
    assert w.bin.count() == 1 and w.bin.currentItem().data(ROLE) == 'visible-unused'
    assert w.selected_media_ids() == ['visible-unused']
    expected_depth = len(w.editor._undo)
    choice = w.media_actions
    w.media_scroll.ensureWidgetVisible(choice)
    choice.showPopup()
    app.processEvents()
    assert choice.view().isVisible()
    QTest.keyClick(choice.view(), Qt.Key.Key_End)
    QTest.keyClick(choice.view(), Qt.Key.Key_Return)
    app.processEvents()
    assert not w.test_warnings
    assert len(w.editor._undo) == expected_depth + 1
    assert [m.id for m in w.project.media] == ['hidden-unused', 'range-source', 'muted-audio', 'linked-source']
    assert w.project.media_bin_ids == {k: v for k, v in original.media_bin_ids.items() if k != 'visible-unused'}
    selected_result = deepcopy(w.project)
    w.undo()
    assert w.project == original
    w.redo()
    assert w.project == selected_result
    _unchanged_files(originals)

    # The File action explicitly addresses the whole project, regardless of the
    # unchanged filter and now-empty selection. Its saved undo/redo is separate.
    file_menu = next(a.menu() for a in w.menuBar().actions() if a.text() == str(tr('File')))
    cleanup = next(a for a in file_menu.actions() if a.text() == str(tr('Remove all unused project media')))
    assert w.media_search.text() == 'Scope target' and not w.selected_media_ids()
    cleanup.trigger()
    assert not w.test_warnings
    assert [m.id for m in w.project.media] == ['range-source', 'muted-audio', 'linked-source']
    assert w.project.media_bin_ids == {k: 'parent' for k in ('range-source', 'muted-audio', 'linked-source')}
    assert w.project.media_bins == original.media_bins
    assert w.project.clips == original.clips and w.project.av_links == original.av_links
    assert w.project.source_ranges == original.source_ranges
    assert '1' in w.statusBar().currentMessage()
    assert len(w.editor._undo) == expected_depth + 2
    all_result = deepcopy(w.project)
    w.undo(); assert w.project == selected_result
    w.redo(); assert w.project == all_result
    _unchanged_files(originals)

    # The Pro command palette is an additional, explicitly labeled entry to
    # the same global command, not a shortcut to the filtered selection.
    w.undo(); assert w.project == selected_result
    dialog = CommandPaletteDialog(w)
    try:
        dialog.show()
        app.processEvents()
        QTest.keyClicks(dialog.search, 'clean unused media')
        assert dialog.results.count() == 1
        assert dialog.results.currentItem().text() == str(tr('Remove all unused project media'))
        QTest.keyClick(dialog.search, Qt.Key.Key_Return)
        assert w.project == all_result and len(w.editor._undo) == expected_depth + 2
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()

    # No-op whole cleanup is not an edit. It also round-trips after both removals.
    revision = w.editor.revision
    cleanup.trigger()
    assert w.editor.revision == revision and len(w.editor._undo) == expected_depth + 2
    assert w.statusBar().currentMessage() == str(tr('No unused media in this project.'))
    saved = tmp_path/'cleaned.lumen'
    w.project.save(saved)
    assert Project.load(saved) == all_result
    _unchanged_files(originals)

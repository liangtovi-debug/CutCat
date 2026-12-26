"""Cross-input attribute transfer, LUT safety and real editor UI paths."""
from copy import deepcopy
from dataclasses import replace

import pytest

from lumen import grade_transfer
from lumen.model import Clip, ClipTransform, Editor, Grade, Media, Project
from lumen.paste_attributes import build_attribute_updates, capture_clip_attributes

SDR, LOG = 'rec709', 'apple_log_bt2020'
CUBE = 'LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n'


def scene(tmp_path, encodings=(SDR, SDR, LOG)):
    project = Project(width=64, height=48)
    for i, encoding in enumerate(encodings):
        media = Media(str(i), str(tmp_path / f'{i}.mov'), f'clip {i}', 10, 64, 48,
                      input_encoding=LOG if encoding == LOG else SDR,
                      color_primaries='bt2020' if encoding == LOG else 'unknown')
        project.media.append(media)
        clip = Clip(f'c{i}', media.id, 0, 30 * i, 0, 30, grade=Grade(input_encoding=encoding))
        project.clips.append(clip)
    source = project.clips[0]
    source.grade.contrast = 1.23
    source.grade.contrast_pivot = .371239
    source.grade.lift = [.12, -.06, .02]
    source.transform = ClipTransform(x=5)
    project.validate()
    return project


def assign_lut(tmp_path, clip, *, pre, name='look.cube'):
    path = tmp_path / name
    path.write_text(CUBE)
    clip.grade.lut_path = str(path)
    clip.grade.lut_strength = .42
    clip.grade.lut_before_grade = pre
    return path


def grade_only(project, targets, snap):
    return build_attribute_updates(project, targets, snap, include_effects=False,
                                   include_transform=False, include_motion=False)


@pytest.mark.parametrize('origin', [SDR, LOG, 'linear_rec709', 'srgb'])
def test_target_interpretations_are_independent_of_media_and_other_targets(tmp_path, origin):
    project = scene(tmp_path, (origin, SDR, LOG, 'linear_rec709', 'srgb'))
    source, *targets = project.clips
    assign_lut(tmp_path, source, pre=False)
    snap = capture_clip_attributes(project, source)
    before = deepcopy(project)
    expected = deepcopy(before)
    for dest in expected.clips[1:]:
        dest.grade = replace(deepcopy(source.grade), input_encoding=dest.grade.input_encoding)
    edits = grade_only(project, targets, snap)
    assert project == before
    assert len(edits) == 4
    editor = Editor(project)
    editor.update_clips_batch(edits)
    assert editor.project == expected
    edits['c1']['grade'].lift[0] = .5
    assert edits['c2']['grade'].lift[0] == snap.grade.lift[0] == .12
    assert editor.project == expected
    dest = tmp_path / 'batch.lumen'
    editor.project.save(dest)
    assert Project.load(dest) == expected
    assert editor.undo() and editor.project == before and not editor.can_undo
    assert editor.redo() and editor.project == expected and not editor.can_redo


@pytest.mark.parametrize('disabled', [True, False])
def test_mixed_pre_lut_conflict_refuses_whole_batch_even_if_bypassed(tmp_path, disabled):
    project = scene(tmp_path)
    source, ordinary, log = project.clips
    assign_lut(tmp_path, source, pre=True)
    if disabled:
        source.grade.enabled = False
        source.grade.lut_strength = 0
    before = deepcopy(project)
    snap = capture_clip_attributes(project, source)
    assert grade_only(project, [ordinary], snap)[ordinary.id]['grade'] == source.grade
    with pytest.raises(ValueError, match='LUT'):
        build_attribute_updates(project, [ordinary, log], snap)
    assert project == before
    updates = build_attribute_updates(project, [ordinary, log], snap, include_grade=False)
    assert all('grade' not in props and props['transform'] == source.transform for props in updates.values())


@pytest.mark.parametrize('field,value', [('color_transfer', 'smpte2084'), ('color_transfer', 'arib-std-b67'),
                                         ('color_primaries', 'bt2020'), ('color_primaries', 'smpte432')])
def test_pre_lut_checks_input_tags_even_on_rec709_controls(tmp_path, field, value):
    project = scene(tmp_path)
    source, ordinary, _ = project.clips
    assign_lut(tmp_path, source, pre=True)
    setattr(project.media[1], field, value)
    snap = capture_clip_attributes(project, source)
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [ordinary], snap)


def test_technical_lut_stays_protected_if_order_was_toggled(tmp_path):
    from lumen.camera_luts import CATALOG
    project = scene(tmp_path)
    source, _, log = project.clips
    assign_lut(tmp_path, source, pre=False, name=CATALOG[0].filename)
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [log], capture_clip_attributes(project, source))


def test_no_source_lut_retains_target_input_transform_and_single_slot_is_guarded(tmp_path):
    project = scene(tmp_path)
    source, target, _ = project.clips
    assign_lut(tmp_path, target, pre=True, name='local.cube')
    snap = capture_clip_attributes(project, source)
    pasted = grade_only(project, [target], snap)[target.id]['grade']
    assert pasted == replace(source.grade, lut_before_grade=True,
                             lut_strength=.42, lut_path=target.grade.lut_path)
    assign_lut(tmp_path, source, pre=False)
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [target], capture_clip_attributes(project, source))


@pytest.mark.parametrize('failure', ['changed', 'missing', 'retargeted'])
def test_bypassed_post_lut_must_still_match_and_unchecked_grade_never_reads_it(tmp_path, failure):
    project = scene(tmp_path)
    source, *targets = project.clips
    path = assign_lut(tmp_path, source, pre=False)
    source.grade.enabled = False
    if failure == 'retargeted':
        link = tmp_path / 'alias.cube'
        try:
            link.symlink_to(path)
        except OSError as exc:
            pytest.skip(f'Need file symlinks for retargeting: {exc}')
        source.grade.lut_path = str(link)
    snap = capture_clip_attributes(project, source)
    before = deepcopy(project)
    if failure == 'changed':
        path.write_text(CUBE.replace('1 0 0', '0 0 0', 1))
    elif failure == 'missing':
        path.unlink()
    else:
        other = tmp_path / 'other.cube'
        other.write_text(CUBE)
        link.unlink()
        link.symlink_to(other)
    with pytest.raises(ValueError, match='LUT'):
        build_attribute_updates(project, targets, snap)
    assert project == before
    edits = build_attribute_updates(project, targets, snap, include_grade=False)
    assert set(edits) == {'c1', 'c2'} and all('grade' not in props for props in edits.values())


def test_authoritative_target_after_undo_and_snapshot_survives_source_deletion(tmp_path):
    project = scene(tmp_path)
    source, target, _ = project.clips
    snap = capture_clip_attributes(project, source)
    project.clips.remove(source)
    stale = deepcopy(target)
    target.grade.input_encoding = 'linear_rec709'
    result = grade_only(project, [stale], snap)[target.id]['grade']
    assert result.input_encoding == 'linear_rec709'
    assert result.contrast == source.grade.contrast


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    from lumen.i18n import get_locale, set_locale
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    old = get_locale()
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(str(args[2])))
    w = MainWindow(workspace_settings=QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat),
                   ui_language='zh-CN', recovery_root=tmp_path / 'recovery')
    w.editor = Editor(scene(tmp_path))
    w.refresh()
    w.select_clip('c0')
    w.show()
    app.processEvents()
    try:
        yield w, warnings
    finally:
        w.cancel_jobs()
        for job in list(w.jobs):
            assert job.wait(5000)
        w.dirty = False
        w.closing = True
        w.close()
        w.deleteLater()
        app.processEvents()
        set_locale(old)


@pytest.mark.parametrize('quick', [False, True])
def test_real_ui_selected_batch_undo_redo_and_preview_invalidation(window, quick):
    from lumen.ui_paste_attributes import PasteAttributesDialog
    w, warnings = window
    before = deepcopy(w.project)
    w.copy_selected_clip_attributes()
    w.set_selected_clip_ids(('c1', 'c2'), anchor='c1')
    w.preview_revision = w.revision
    w.loaded_preview_mode = w.preview_mode
    revision = w.editor.revision
    if quick:
        w.paste_clip_attributes()
    else:
        dlg = PasteAttributesDialog(w, w._attr_snapshot)
        dlg.show()
        assert dlg.chk_grade.isChecked() and dlg.apply_btn.isEnabled()
        dlg.apply_btn.click()
        assert dlg.result() == dlg.DialogCode.Accepted
    expected = deepcopy(before)
    for target in expected.clips[1:]:
        target.grade = replace(deepcopy(before.clips[0].grade), input_encoding=target.grade.input_encoding)
        target.transform = deepcopy(before.clips[0].transform)
    assert not warnings and w.project == expected
    assert w.editor.revision == revision + 1 and w.preview_revision != w.revision
    w.undo()
    assert w.project == before and not w.editor.can_undo
    w.redo()
    assert w.project == expected and not w.editor.can_redo


def test_ui_pre_lut_conflict_and_grade_opt_out(window, tmp_path):
    from lumen.ui_paste_attributes import PasteAttributesDialog
    w, warnings = window
    assign_lut(tmp_path, w.project.clips[0], pre=True)
    w.copy_selected_clip_attributes()
    before = deepcopy(w.project)
    dlg = PasteAttributesDialog(w, w._attr_snapshot)
    dlg.scope_combo.setCurrentIndex(1)
    dlg.show()
    assert not dlg.apply_btn.isEnabled() and 'LUT' in dlg.summary_label.text()
    assert '取消' in dlg.summary_label.text()
    assert not w.editor.can_undo and w.project == before
    dlg.chk_grade.click()
    assert dlg.apply_btn.isEnabled()
    dlg.apply_btn.click()
    assert not warnings and dlg.result() == dlg.DialogCode.Accepted
    assert [c.grade for c in w.project.clips] == [c.grade for c in before.clips]
    assert all(c.transform.x == 5 for c in w.project.clips)
    w.undo()
    assert w.project == before and not w.editor.can_undo


def test_dialog_checks_lut_once_at_commit_and_never_on_summary(window, tmp_path, monkeypatch):
    from lumen.ui_paste_attributes import PasteAttributesDialog
    w, warnings = window
    path = assign_lut(tmp_path, w.project.clips[0], pre=False)
    reads = []
    original = grade_transfer._read_lut_identity
    monkeypatch.setattr(grade_transfer, '_read_lut_identity', lambda p: (reads.append(p), original(p))[1])
    w.copy_selected_clip_attributes()
    snap = w._attr_snapshot
    before = deepcopy(w.project)
    dlg = PasteAttributesDialog(w, snap)
    dlg.scope_combo.setCurrentIndex(1)
    dlg.show()
    assert reads == [str(path)]
    path.write_text(CUBE.replace('1 0 0', '0 0 0', 1))
    dlg.apply_btn.click()
    assert reads == [str(path)] * 2
    assert 'LUT' in dlg.summary_label.text() and dlg.isVisible()
    assert not w.editor.can_undo and w.project == before and not warnings
    w.set_selected_clip_ids(('c1', 'c2'), anchor='c1')
    w.paste_clip_attributes()
    assert warnings and 'LUT' in warnings[-1]
    assert w.project == before and not w.editor.can_undo
    dlg.chk_grade.click()
    dlg.apply_btn.click()
    assert reads == [str(path)] * 3
    assert w.project.clips[2].transform.x == 5


def test_locked_late_target_rejects_mixed_transaction_without_success(window):
    w, warnings = window
    w.project.clips[-1].track = 1
    w.editor.set_track_edit_lock(1, True)
    w.copy_selected_clip_attributes()
    w.set_selected_clip_ids(('c1', 'c2'), anchor='c1')
    before = deepcopy(w.project)
    revision = w.editor.revision
    w.statusBar().clearMessage()
    w.paste_clip_attributes()
    assert warnings and w.editor.revision == revision and w.project == before
    assert '已将所选属性' not in w.statusBar().currentMessage()


def test_stale_source_cannot_pair_a_new_grade_with_an_old_interpretation(tmp_path):
    project = scene(tmp_path)
    source, target, log = project.clips
    stale = deepcopy(source)
    source.media_id = log.media_id
    source.grade.input_encoding = LOG
    source.transform.x = 17
    assign_lut(tmp_path, source, pre=True)
    snap = capture_clip_attributes(project, stale)
    assert snap.grade == source.grade and snap.transform.x == 17
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [target], snap)
    project.clips.remove(source)
    with pytest.raises(ValueError):
        capture_clip_attributes(project, stale)


def test_target_camera_alias_and_disabled_state_survive_source_without_lut(tmp_path):
    from lumen.camera_luts import CATALOG
    project = scene(tmp_path)
    source, target, _ = project.clips
    path = assign_lut(tmp_path, target, pre=False, name=CATALOG[0].filename)
    link = tmp_path / 'not-a-camera-name.cube'
    try:
        link.symlink_to(path)
    except OSError as exc:
        pytest.skip(f'Need file symlinks for camera alias: {exc}')
    target.grade.lut_path = str(link)
    target.grade.enabled = False
    snap = capture_clip_attributes(project, source)
    result = grade_only(project, [target], snap)[target.id]['grade']
    assert result == replace(source.grade, lut_path=str(link), lut_strength=.42, enabled=False)


def test_snapshot_is_detached_and_noop_creates_no_history(tmp_path):
    project = scene(tmp_path)
    source, target, _ = project.clips
    snap = capture_clip_attributes(project, source)
    target.grade = deepcopy(source.grade)
    snap.grade.lift[0] = -.5
    source.grade.lift[0] = .3
    assert snap.grade.lift[0] == .12
    editor = Editor(project)
    assert grade_only(project, [target], snap) == {}
    assert not editor.can_undo and editor.revision == 0


def test_missing_lut_at_capture_keeps_other_attributes_but_cannot_paste_stale_look(window, tmp_path):
    w, warnings = window
    w.copy_selected_clip_attributes()
    snap = w._attr_snapshot
    path = assign_lut(tmp_path, w.project.clips[0], pre=False)
    w.project.clips[0].transform.x = 23
    path.unlink()
    w.copy_selected_clip_attributes()
    assert not warnings and 'LUT' in w.statusBar().currentMessage()
    assert w._attr_snapshot is not snap and w._attr_snapshot.grade is None
    w.select_clip('c2')
    before = deepcopy(w.project)
    # Recreating the file cannot retroactively establish its identity at copy time.
    path.write_text(CUBE)
    w.paste_clip_attributes()
    assert warnings and 'LUT' in warnings[-1] and w.project == before
    from lumen.ui_paste_attributes import PasteAttributesDialog
    dlg = PasteAttributesDialog(w, w._attr_snapshot)
    assert not dlg.apply_btn.isEnabled() and 'LUT' in dlg.summary_label.text()
    dlg.chk_grade.click()
    dlg.apply_btn.click()
    assert dlg.result() == dlg.DialogCode.Accepted
    assert w.project.clips[2].grade == before.clips[2].grade
    assert w.project.clips[2].transform.x == 23
    w.undo()
    assert w.project == before
    w._attr_snapshot = None
    w._attr_clipboard = {'grade': Grade(input_encoding=SDR)}
    w.select_clip('c2')
    before = deepcopy(w.project)
    w.paste_clip_attributes()
    assert not w.editor.can_undo and w.project == before


@pytest.mark.parametrize('source_id,target_id', [('c0', 'c2'), ('c2', 'c0')])
def test_actual_modal_paste_both_directions_then_cancel(window, source_id, target_id):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from lumen.ui_paste_attributes import PasteAttributesDialog
    w, warnings = window
    w.select_clip(source_id)
    w.copy_selected_clip_attributes()
    w.select_clip(target_id)
    before = deepcopy(w.project)
    expected = deepcopy(before)
    target = next(c for c in expected.clips if c.id == target_id)
    source = next(c for c in expected.clips if c.id == source_id)
    target.grade = replace(deepcopy(source.grade), input_encoding=target.grade.input_encoding)
    observed = []

    def drive(cancel):
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, PasteAttributesDialog):
            dialog.chk_transform.setChecked(False)
            observed.append((dialog.chk_grade.isChecked(), dialog.apply_btn.isEnabled()))
            if not cancel and dialog.apply_btn.isEnabled():
                dialog.apply_btn.click()
        if dialog and dialog.isVisible():
            dialog.reject()

    for cancel in (True, False):
        QTimer.singleShot(0, lambda: drive(cancel))
        w.open_paste_attributes_dialog()
        assert observed[-1] == (True, True)
        assert not warnings
        if cancel:
            assert not w.editor.can_undo and w.project == before
    assert w.project == expected
    w.undo()
    assert w.project == before and not w.editor.can_undo
    w.redo()
    assert w.project == expected and not w.editor.can_redo


def test_renamed_bundled_reference_lut_cannot_bypass_the_input_guard(tmp_path):
    from pathlib import Path
    project = scene(tmp_path)
    source, target, log = project.clips
    cube = Path(grade_transfer.__file__).parent / 'assets/luts/HLG_to_Rec709_Reference.cube'
    path = tmp_path / 'renamed-look.cube'
    path.write_bytes(cube.read_bytes())
    source.grade.lut_path = str(path)
    snap = capture_clip_attributes(project, source)
    # Even an SDR clip has already been normalized at this LUT slot.
    assert snap.copied_grade is None
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [target], snap)
    with pytest.raises(ValueError, match='LUT'):
        grade_only(project, [log], snap)

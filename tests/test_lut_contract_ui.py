"""Exercise real inspector, adjustment and project paths with mathematical LUTs."""
from copy import deepcopy
from pathlib import Path

import pytest
from PySide6.QtWidgets import QFileDialog

from lumen.brand_kit import BrandKit, apply_brand_kit_to_editor
from lumen.grade_transfer import copy_grade, paste_grade, GradeLUTError
from lumen.model import Editor, Project
from lumen.paste_attributes import capture_clip_attributes
from lumen.ui_adjustment_layer import AdjustmentLayerDialog
from test_attribute_grade_transfer import scene, grade_only, LOG
from test_lut_contract import CAMERA, LOOK
from test_lut_workflow import cube
from test_ui import app, populate, window


@pytest.mark.parametrize('encoding', ['rec709', LOG])
def test_manual_and_library_inputs_rechecked_on_apply(window, tmp_path, monkeypatch, encoding):
    w = window
    c = populate(w, tmp_path)
    w.project.media[0].input_encoding = c.grade.input_encoding = encoding
    if encoding == LOG:
        w.project.media[0].color_primaries = 'bt2020'
    w.select_clip(c.id)
    original = deepcopy(w.project)
    revision = w.editor.revision
    bad = cube(tmp_path / 'Neutral.cube', headers=CAMERA)
    good = cube(tmp_path / 'Apple Log to Rec.709.CUBE', headers=LOOK)
    unknown = cube(tmp_path / 'unknown.cube')
    (tmp_path / 'broken.cube').write_text('not a cube')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(bad), ''))
    w.choose_lut()
    assert 'Rec.709' in w.test_warnings[-1]
    assert w.project == original and w.editor.revision == revision
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *a: str(tmp_path))
    box = w.lut_library_choice
    count = box.count()
    for _ in range(2):
        w.import_lut_folder()
        assert box.count() == count + 2
        assert box.findData(str(bad)) < 0
        assert 'Rec.709' in w.statusBar().currentMessage()
    assert w.project == original and w.editor.revision == revision
    box.setCurrentIndex(box.findData(str(unknown)))
    assert w.selected_clip().grade.lut_path == str(unknown)
    assert 'Rec.709' in w.statusBar().currentMessage()
    w.undo()
    assert w.project == original
    box.setCurrentIndex(box.findData(str(good)))
    assert w.selected_clip().grade.lut_path == str(good)
    assert w.selected_clip().grade.input_encoding == encoding
    assert not w.selected_clip().grade.lut_before_grade
    applied = deepcopy(w.project)
    w.undo()
    assert w.project == original
    w.redo()
    assert w.project == applied
    w.undo()
    cube(good, headers=CAMERA)
    revision = w.editor.revision
    box.setCurrentIndex(box.findData(str(good)))
    assert len(w.test_warnings) == 2 and 'Rec.709' in w.test_warnings[-1]
    assert w.project == original and w.editor.revision == revision
    w._add_camera_lut('Catalog entry', bad)
    box.setCurrentIndex(box.findData(str(bad)))
    assert w.project == original and 'Rec.709' in w.test_warnings[-1]


def test_unverified_manual_lut_discloses_assumption_and_honors_lock(window, tmp_path, monkeypatch):
    w = window
    c = populate(w, tmp_path)
    path = cube(tmp_path / 'ambiguous.cube')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    w.editor.set_track_edit_lock(c.track, True)
    before = deepcopy(w.project)
    revision = w.editor.revision
    w.choose_lut()
    assert w.test_warnings and w.project == before and revision == w.editor.revision
    w.editor.set_track_edit_lock(c.track, False)
    w.choose_lut()
    assert w.selected_clip().grade.lut_path == str(path)
    assert 'Rec.709' in w.statusBar().currentMessage()
    assert 'Rec.709' in w.lut_before_grade.toolTip()


def test_old_project_remains_repairable_without_retagging(window, tmp_path):
    w = window
    project = scene(tmp_path)
    for m in project.media:
        Path(m.path).touch()
    c = project.clips[-1]
    path = cube(tmp_path / 'legacy.cube', headers=CAMERA)
    c.grade.lut_path = str(path)
    c.grade.lut_before_grade = True
    file = tmp_path / 'old.lumen'
    project.save(file)
    old = file.read_bytes()
    assert w.open_project_path(file)
    assert 'Rec.709' in w.statusBar().currentMessage()
    assert w.project == project and not w.dirty and not w.editor.can_undo
    w.select_clip(c.id)
    w.remove_lut_button.click()
    assert not w.selected_clip().grade.lut_path
    assert w.selected_clip().grade.input_encoding == LOG
    w.undo()
    assert w.project == project
    w.redo()
    w.project.save(tmp_path / 'repaired.lumen')
    assert w.project == Project.load(tmp_path / 'repaired.lumen')
    assert file.read_bytes() == old


def test_adjustment_and_brand_kit_fail_before_first_mutation(window, tmp_path):
    w = window
    populate(w, tmp_path)
    layer = w.editor.add_adjustment_layer(start=0, duration=2)
    w.refresh()
    bad = str(cube(tmp_path / 'bad.cube', headers=CAMERA))
    before = deepcopy(w.project)
    revision = w.editor.revision
    dialog = AdjustmentLayerDialog(w, layer.id)
    try:
        dialog.preset_choice.setCurrentIndex(dialog.preset_choice.findData('cinematic_teal_orange'))
        assert dialog._spins['contrast'].value() == 1.18
        dialog.enabled_check.setChecked(True)
        dialog.lut_edit.setText(bad)
        dialog._commit()
        assert not dialog.result() and 'Rec.709' in w.test_warnings[-1]
        assert w.project == before and revision == w.editor.revision
        dialog.lut_edit.setText(str(cube(tmp_path / 'ok.cube', headers=LOOK)))
        dialog._commit()
        assert dialog.result() and w.project.effect_clips[0].grade.lut_path.endswith('ok.cube')
        assert w.editor.undo() and w.project == before
        revision = w.editor.revision
    finally:
        dialog.reject()
    with pytest.raises(ValueError, match='Rec.709'):
        apply_brand_kit_to_editor(w.editor, BrandKit('kit', font_size=58, lut_path=bad), apply_canvas=True)
    assert w.project == before and revision == w.editor.revision


@pytest.mark.parametrize('pre', [False, True])
def test_transfer_and_sync_refuse_conversions_and_keep_creative_source_inputs(tmp_path, pre):
    p = scene(tmp_path)
    a, b, log = p.clips
    path = cube(tmp_path / 'look.cube', headers=CAMERA)
    a.grade.lut_path = str(path)
    a.grade.lut_before_grade = pre
    editor = Editor(p)
    before = deepcopy(p)
    with pytest.raises(GradeLUTError, match='Rec.709'):
        copy_grade(p, a.id)
    with pytest.raises(ValueError, match='LUT'):
        grade_only(p, [b, log], capture_clip_attributes(p, a))
    with pytest.raises(GradeLUTError, match='Rec.709'):
        editor.apply_grade_to_clips(a.id)
    assert editor.project == before and not editor.can_undo
    cube(path, headers=LOOK)
    snapshot = copy_grade(p, a.id)
    cube(path, headers=CAMERA)
    with pytest.raises(GradeLUTError, match='Rec.709'):
        paste_grade(editor, log.id, snapshot)
    assert editor.project == before and not editor.can_undo
    cube(path, headers=LOOK)
    batch = grade_only(p, [b, log], capture_clip_attributes(p, a))
    assert batch[log.id]['grade'].input_encoding == LOG
    assert batch[b.id]['grade'].input_encoding == 'rec709'
    assert editor.apply_grade_to_clips(a.id) == 2
    changed = deepcopy(editor.project)
    assert [c.grade.input_encoding for c in changed.clips] == ['rec709', 'rec709', LOG]
    assert all(c.grade.lut_path == str(path) for c in changed.clips)
    assert editor.undo() and editor.project == before
    assert editor.redo() and editor.project == changed


def test_plugin_guard_is_atomic_and_revalidate_before_preview(window, tmp_path, monkeypatch):
    from lumen.ae_plugins import AEPluginEntry

    w = window
    c = populate(w, tmp_path)
    bad = cube(tmp_path / 'plugin.cube', headers=CAMERA)
    entry = AEPluginEntry('plugin', 'Custom', '自定义', 'local', 'ccfx', 'native',
                          effects=({'kind': 'vignette'},), lut_path=str(bad))
    monkeypatch.setattr(w, '_selected_ae_plugin', lambda: entry)
    original = deepcopy(w.project)
    revision = w.editor.revision
    w._apply_selected_ae_plugin()
    assert w.project == original and revision == w.editor.revision
    assert 'Rec.709' in w.test_warnings[-1]
    cube(bad, headers=LOOK)
    w._apply_selected_ae_plugin()
    assert w.selected_clip().grade.lut_path == str(bad) and w.selected_clip().effects
    old = tmp_path / 'obsolete.mp4'
    old.touch()
    w.preview_paths[(w.revision, 'graded')] = old
    cube(bad, headers=CAMERA)
    calls = []
    monkeypatch.setattr(w, 'activate_preview', lambda *a: calls.append('stale'))
    monkeypatch.setattr(w, 'build_preview', lambda: calls.append('rebuild'))
    w.change_preview_mode(0)
    assert calls == ['rebuild']
    w.undo()
    assert w.project == original and w.selected_clip().id == c.id


@pytest.mark.parametrize('preset', ['cinematic_teal_orange', 'fuji_eterna', 'fuji_velvia'])
def test_mixed_selection_preset_preserves_source_and_undo(window, tmp_path, preset):
    from lumen.color_look_presets import COLOR_LOOK_PRESETS

    w = window
    w.editor = Editor(scene(tmp_path))
    w.refresh()
    w.set_selected_clip_ids(('c1', 'c2'), anchor='c1')
    before = deepcopy(w.project)
    index = w.color_preset_choice.findData(preset)
    assert index > 0
    w.color_preset_choice.setCurrentIndex(index)
    after = deepcopy(w.project)
    assert after.media == before.media and after.clips[0] == before.clips[0]
    for clip, original in zip(after.clips[1:], before.clips[1:]):
        assert clip.grade.input_encoding == original.grade.input_encoding
        for field, expected in COLOR_LOOK_PRESETS[preset].items():
            assert getattr(clip.grade, field) == expected
    w.undo()
    assert w.project == before and not w.editor.can_undo
    w.redo()
    assert w.project == after

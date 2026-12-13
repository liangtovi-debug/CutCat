import pytest

from lumen.model import Project
from test_studio_gap_owned import build
from test_studio_playback_integration import app, make_editor


def capture(w, target):
    w.gap_close_action.trigger()
    dialog = w.gap_close_dialog
    index = dialog.target_track.findData(target)
    assert index > 0
    dialog.target_track.setCurrentIndex(index)
    dialog.capture_button.click()
    return dialog


@pytest.mark.parametrize('as_target', [True, False])
def test_added_audio_track_is_selectable_after_removing_a_lower_id(app, make_editor, tmp_path, as_target):
    w = make_editor()
    w.add_audio_track_button.click()
    unused = w.project.audio_tracks[-1]
    w.add_audio_track_button.click()
    added = w.project.audio_tracks[-1]
    assert added > unused >= 4
    original = build(w, tmp_path, owned=True)
    moving = ('left','right') if as_target else ('other',)
    for cid in moving:
        w.editor._clip(cid).track = added
    assert w.editor.remove_empty_extra_tracks() == 1
    w.refresh()
    before = w.project.to_dict()
    target = added if as_target else original
    with pytest.raises(ValueError, match='gap target track'):
        w.editor.plan_gap_close(unused, 30)
    with pytest.raises(ValueError, match='gap participating track'):
        w.editor.plan_gap_close(target, 30, participating_tracks=(target, unused))
    assert w.project.to_dict() == before

    dialog = capture(w, target)
    ids = tuple(dialog.target_track.itemData(i) for i in range(1, dialog.target_track.count()))
    assert ids == (0, 1, 2, 3, added)
    assert dialog.target_track.findData(unused) == -1
    selected = dialog.track_checks[ids.index(target)]
    assert selected.isChecked() and not selected.isEnabled()
    if not as_target:
        follower = dialog.track_checks[ids.index(added)]
        assert follower.isEnabled() and not follower.isChecked()
        follower.click()
    dialog.preview_button.click()
    assert dialog.plan is not None, dialog.impact.text()
    assert dialog.plan.participating_tracks == ((added,) if as_target else (original, added))
    assert w.project.to_dict() == before
    dialog.apply_button.click()
    assert w.editor._clip('right').start == 20
    assert w.editor._clip('other').start == (40 if as_target else 20)
    marks = {m.id:(m.start_frame, m.soundtrack_clip_id) for m in w.project.timeline_markers}
    assert marks == {'manual':(55,None), 'right-beat':(70,'right'),
                     'other-beat':(90 if as_target else 70,'other')}
    after = w.project.to_dict()
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == after
    p = tmp_path / 'closed.lumen'
    w.project.save(p)
    assert Project.load(p).to_dict() == after


def test_added_locked_follower_blocks_preview_and_layout_change_invalidates_dialog(app, make_editor, tmp_path):
    w = make_editor()
    w.add_audio_track_button.click()
    added = w.project.audio_tracks[-1]
    target = build(w, tmp_path, owned=True)
    w.editor._clip('other').track = added
    w.editor.set_track_edit_lock(added, True)
    before = w.project.to_dict()
    dialog = capture(w, target)
    follower = dialog.track_checks[dialog.target_track.findData(added)-1]
    follower.click()
    dialog.preview_button.click()
    assert dialog.plan is None and 'edit-locked' in dialog.impact.text()
    assert w.project.to_dict() == before
    follower.click()
    dialog.preview_button.click()
    assert dialog.plan is not None
    w.add_audio_track_button.click()
    updated = w.project.to_dict()
    dialog.apply_close()
    assert dialog._stale and dialog.plan is None
    assert w.project.to_dict() == updated

from dataclasses import replace

import pytest

from lumen.media import probe
from lumen.model import Clip, Project
from lumen.timeline_markers import TimelineMarker
from test_movie_music import pulse_file
from test_studio_playback_integration import app, make_editor


def build(w, tmp_path, *, owned):
    p = w.project
    music = tmp_path / 'music.wav'
    pulse_file(music)
    sound = probe(music)
    target, fixed = p.audio_tracks[:2]
    p.media.append(sound)
    p.clips.extend([
        Clip('left', sound.id, target, 0, 0, 20),
        Clip('right', sound.id, target, 40, 0, 60),
        Clip('other', sound.id, fixed, 40, 0, 60),
    ])
    p.timeline_markers[:] = [
        TimelineMarker('manual', 'Manual', '', 'cyan', 55, None),
        TimelineMarker('other-beat', 'Other', 'auto-beat', 'cyan', 90, None, 'other'),
    ]
    if owned:
        p.timeline_markers.append(TimelineMarker('right-beat', 'Right', 'auto-beat', 'cyan', 90, None, 'right'))
    p.validate()
    w.refresh()
    w.seek_frame(30)
    return target


@pytest.mark.parametrize('owned', [True, False])
def test_close_gap_via_menu_moves_only_attached_beats(app, make_editor, tmp_path, owned):
    w = make_editor()
    target = build(w, tmp_path, owned=owned)
    before = w.project.to_dict()
    w.gap_close_action.trigger()
    dialog = w.gap_close_dialog
    dialog.target_track.setCurrentIndex(dialog.target_track.findData(target))
    dialog.capture_button.click()
    dialog.preview_button.click()
    assert dialog.plan is not None, dialog.impact.text()
    assert w.project.to_dict() == before
    assert dialog.plan.duration == 20
    with pytest.raises(ValueError, match='plan was changed'):
        w.editor.apply_gap_close(replace(dialog.plan, candidate_signature='0'*64))
    assert w.project.to_dict() == before
    plan = dialog.plan
    dialog.apply_button.click()
    assert w.editor._clip('right').start == 20
    assert w.editor._clip('left').start == 0
    assert w.editor._clip('other').start == 40
    marks = {m.id:(m.start_frame,m.soundtrack_clip_id) for m in w.project.timeline_markers}
    expected = {'manual':(55,None), 'other-beat':(90,'other')}
    if owned:
        expected['right-beat'] = (70,'right')
    assert marks == expected
    after = w.project.to_dict()
    with pytest.raises(ValueError, match='plan is stale'):
        w.editor.apply_gap_close(plan)
    assert w.project.to_dict() == after
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == after
    saved = tmp_path / 'gap.lumen'
    w.project.save(saved)
    assert Project.load(saved).to_dict() == after

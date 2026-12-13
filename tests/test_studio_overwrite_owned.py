from dataclasses import replace

import pytest

from lumen.media import probe
from lumen.model import Clip
from lumen.timeline_markers import TimelineMarker
from test_movie_music import pulse_file
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize('owned', [True, False])
def test_overwrite_keeps_exact_remainders_of_owned_soundtrack(app, make_editor, tmp_path, owned):
    w = make_editor()
    p = w.project
    wav = tmp_path / 'pulses.wav'
    pulse_file(wav)
    media = probe(wav)
    p.media.append(media)
    track = p.audio_tracks[0]
    p.clips.append(Clip('old', media.id, track, 0, 0, 100))
    p.timeline_markers.append(TimelineMarker('manual','Manual','','cyan',60,None))
    if owned:
        p.timeline_markers.extend(TimelineMarker(f'beat-{f}',f'Beat {f}','auto-beat','cyan',f,None,'old')
                                  for f in (25,50,70,90))
    before = p.to_dict()
    plan = w.editor.plan_source_overwrite(media.id, track, 50, 10, 30)
    assert w.project.to_dict() == before
    with pytest.raises(ValueError, match='plan was changed'):
        w.editor.apply_source_overwrite(replace(plan, candidate_signature='0' * 64))
    assert w.project.to_dict() == before
    inserted = w.editor.apply_source_overwrite(plan)
    with pytest.raises(ValueError, match='plan is stale'):
        w.editor.apply_source_overwrite(plan)
    right = next(c for c in w.project.clips if c.start == 70)
    assert inserted.start == 50 and inserted.end == 70
    expected = {'manual':(60,None)}
    if owned:
        expected.update({'beat-25':(25,'old'),'beat-70':(70,right.id),'beat-90':(90,right.id)})
    assert {m.id:(m.start_frame,m.soundtrack_clip_id) for m in w.project.timeline_markers} == expected


def test_source_viewer_overwrite_same_wav_rechecks_media_and_preserves_current_beats(app, make_editor, tmp_path):
    from lumen.model import Project
    from test_studio_paused_trim import pump

    w = make_editor()
    p = w.project
    wav = tmp_path / 'source.wav'
    pulse_file(wav)
    media = probe(wav)
    p.media.append(media)
    track = p.audio_tracks[0]
    p.clips.append(Clip('old', media.id, track, 0, 0, 100))
    p.timeline_markers.extend(
        TimelineMarker(f'b{f}', f'Beat {f}', 'auto-beat', 'cyan', f, None, 'old')
        for f in (25, 50, 70, 90))
    p.timeline_markers.append(TimelineMarker('manual', 'Manual', '', 'red', 60, None))
    w.refresh()
    w.bin.setCurrentRow(0)
    d = w.open_source_viewer()
    assert d is not None, w.statusBar().currentMessage()
    pump(app, lambda: not w.jobs, 'Opening source viewer did not finish')
    d.track_choice.setCurrentIndex(track)
    d.seek(10)
    pump(app, lambda: not w.jobs, 'Seeking source In did not finish')
    d.mark_in()
    d.seek(29)
    pump(app, lambda: not w.jobs, 'Seeking source Out did not finish')
    d.mark_out()
    assert d.session.selection() == (10, 30)
    w.timeline.playhead = 50
    d.capture_button.click()
    before = p.to_dict()
    d.preview_button.click()
    pump(app, lambda: not w.jobs, 'Overwrite preview did not finish')
    assert d.plan is not None and d.apply_button.isEnabled(), d.status.text()
    assert w.project.to_dict() == before
    captured = d.plan
    d.apply_button.click()
    pump(app, lambda: not w.jobs, 'Real overwrite verification did not finish')
    assert w.editor._clip(captured.new_clip_id).source_in == 10, d.status.text()
    right = next(c for c in w.project.clips if c.start == 70)
    marks = {m.id:(m.start_frame,m.soundtrack_clip_id) for m in w.project.timeline_markers}
    assert marks == {'b25':(25,'old'),'b70':(70,right.id),'b90':(90,right.id),'manual':(60,None)}
    after = w.project.to_dict()
    saved = tmp_path / 'overwrite.lumen'
    w.project.save(saved)
    assert Project.load(saved).to_dict() == after
    d.reject()
    pump(app, lambda: not w.jobs, 'Closing source viewer did not finish')
    w.undo()
    assert w.project.to_dict() == before
    w.redo()
    assert w.project.to_dict() == after

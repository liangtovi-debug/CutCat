import pytest

from lumen.media import probe
from lumen.model import Clip, Project
from lumen.timeline_markers import TimelineMarker
from test_movie_music import pulse_file
from test_studio_owned_beat_snap import gesture, point
from test_studio_playback_integration import app, make_editor
from test_studio_paused_trim import pump
from test_studio_tab_history import history


def setup(w, tmp_path):
    p = w.project
    path = tmp_path / 'synthetic-audio.wav'
    pulse_file(path)
    sound = probe(path)
    p.media.append(sound)
    p.clips.extend([Clip('existing', sound.id, p.audio_tracks[0], 0, 0, 120),
                    Clip('selected', sound.id, p.audio_tracks[1], 0, 0, 120)])
    p.timeline_markers.extend([
        TimelineMarker('existing-beat', 'Existing', 'auto-beat', 'cyan', 38, None, 'existing'),
        TimelineMarker('legacy', 'Legacy', 'auto-beat', 'cyan', 38, None),
        TimelineMarker('manual', 'Manual', '', 'cyan', 38, None),
    ])
    p.validate()
    w.refresh()
    w.select_clip('selected')


def frames(p, owner):
    return sorted(m.start_frame for m in p.timeline_markers if m.soundtrack_clip_id == owner)


def test_detecting_and_redetecting_one_clip_preserves_other_markers(app, make_editor, tmp_path):
    w = make_editor()
    setup(w, tmp_path)
    originals = {m.id: m for m in w.project.timeline_markers}
    for _ in range(2):
        w.detect_beats_for_selected_clip()
        pump(app, lambda: not w.jobs, 'Beat detection did not finish')
        actual = frames(w.project, 'selected')
        assert len(actual) == 8
        assert all(abs(f-(7.5+i*15)) <= 2 for i, f in enumerate(actual)), actual
        assert {m.id: m for m in w.project.timeline_markers if m.soundtrack_clip_id != 'selected'} == originals
    before = w.project.to_dict()
    assert before['version'] == 44
    if w.timeline.snapping_enabled:
        w.toggle_snapping()
    assert gesture(w, point(w, 'selected'), 7) == 7
    assert frames(w.project, 'selected') == [f+7 for f in actual]
    assert frames(w.project, 'existing') == [38]
    moved = w.project.to_dict()
    history(w, app, w.shortcuts.profile)
    assert w.project.to_dict() == before
    history(w, app, w.shortcuts.profile, redo=True)
    assert w.project.to_dict() == moved
    file = tmp_path / 'detected.json'
    w.project.save(file)
    assert Project.load(file).to_dict() == moved


def test_legacy_detection_does_not_delete_owned_beats_and_bad_owner_is_atomic(app, make_editor, tmp_path):
    w = make_editor()
    setup(w, tmp_path)
    original = w.project.to_dict()
    for owner, items in [('missing', [40]), ('selected', [40, 120]), ('selected', [True])]:
        with pytest.raises(ValueError, match='Soundtrack beat'):
            w.editor.add_beat_markers(items, 120, soundtrack_clip_id=owner)
        assert w.project.to_dict() == original
    w.editor.add_beat_markers([38], 120, clip_start=0, clip_end=120)
    assert frames(w.project, 'existing') == [38]
    assert frames(w.project, None) == [38, 38]
    assert 'manual' in {m.id for m in w.project.timeline_markers}

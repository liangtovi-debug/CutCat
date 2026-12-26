"""Exercise the editor transaction directly, without UI or Agent routing."""
from copy import deepcopy
from dataclasses import replace

import pytest

from lumen.model import Caption, Overlay
from lumen.movie_model_plan import _fingerprint
from lumen.movie_music import MusicPulse
from lumen.movie_visual_plan import attach_soundtrack
from lumen.quick_movie import build_movie_draft
from lumen.source_ranges import SourceRangeBinding
from test_agent_movie_safety import setup_editor, snapshot
from test_quick_movie import asset


def _music_draft(ed):
    draft = build_movie_draft(ed.project, ['B', 'A'], seconds=3, orientation='portrait')
    sound = next(m for m in ed.project.media if m.id == 'pulse')
    beats = tuple((frame, 1.0) for frame in range(0, 90, 15))
    attach_soundtrack(draft, MusicPulse(120, 1, beats, 180, sound, _fingerprint([sound])[0]))
    return draft


def _with_history(tmp_path):
    ed = setup_editor(tmp_path)
    ed.add_timeline_marker('Original notes', 15, 32, comment='Keep for undo')
    ed.set_master_gain(-4)
    assert ed.undo() and ed.can_undo and ed.can_redo
    return ed


def test_two_replacements_preserve_library_and_map_new_ids_and_history(tmp_path):
    ed = setup_editor(tmp_path)
    p = ed.project
    p.video_tracks, p.audio_tracks = [6, 0, 4], [7, 3]
    p.track_edit_locks = [False] * 8
    p.caption_style.font_size = 57
    p.media[1].input_encoding = 'apple_log_bt2020'
    p.overlays.append(Overlay('old-art', str(tmp_path / 'old.png'), 'a' * 64, 0, 30))
    p.validate()
    folder = ed.create_media_bin('Takes')
    ed.move_media_to_bin(['A', 'C', 'pulse'], folder.id)
    ed.save_source_range('C', 'Unused take', 2, 17, SourceRangeBinding(1, 1, 'a' * 64, 'b' * 64))
    ed.set_master_gain(-3)
    original_sound = ed.add_clip('second', 3, 0)
    ed.group_clips(['original', original_sound.id])
    ed.add_beat_markers([10, 22], 150, soundtrack_clip_id=original_sound.id)
    ed.add_timeline_marker('Previous selection', 5, 30)
    ed.set_master_gain(-9)
    assert ed.undo() and ed.can_redo
    original = deepcopy(ed.project)
    history = deepcopy(ed._undo)
    session, revision = ed.session_id, ed.revision

    first = _music_draft(ed)
    pristine = deepcopy(first)
    observed = []

    def notify():
        observed.append((ed.revision, len(ed._undo), ed.can_redo, deepcopy(ed.project)))

    ed.apply_movie_draft(first, on_changed=notify)
    assert first == pristine
    a, b, soundtrack = ed.project.clips
    assert [a.track, b.track, soundtrack.track] == [6, 6, 7]
    assert [a.media_id, b.media_id, soundtrack.media_id] == ['B', 'A', 'pulse']
    assert a.grade.input_encoding == 'apple_log_bt2020'
    assert not a.source_audio_enabled and not b.source_audio_enabled
    assert soundtrack.start == 0 and soundtrack.end == b.end == 90
    old_ids = {c.id for c in original.clips + first.clips}
    assert old_ids.isdisjoint(c.id for c in ed.project.clips)
    assert len(ed.project.timeline_markers) == len(first.timeline_markers) == 6
    old_markers = {m.id for m in original.timeline_markers + first.timeline_markers}
    assert old_markers.isdisjoint(m.id for m in ed.project.timeline_markers)
    expected = replace(original, width=first.width, height=first.height, captions=[],
                       clip_groups=[], overlays=[],
                       clips=[replace(c, id=new.id, track=track)
                              for c, new, track in zip(pristine.clips, (a, b, soundtrack), (6, 6, 7))],
                       timeline_markers=[replace(m, id=new.id, soundtrack_clip_id=soundtrack.id)
                                         for m, new in zip(first.timeline_markers, ed.project.timeline_markers)])
    assert ed.project == expected and ed._undo == [*history, original] and not ed.can_redo
    assert observed == [(revision + 1, len(history) + 1, False, expected)]
    first.clips[0].grade.exposure = 1
    first.media[0].name = 'Detached'
    first.timeline_markers.clear()
    assert ed.project == expected

    second = build_movie_draft(ed.project, ['C'], seconds=1, orientation='landscape')
    second.captions = [Caption('words', 2, 19, 'Replacement', 'en')]
    ed.apply_movie_draft(second, on_changed=notify)
    clip, = ed.project.clips
    cue, = ed.project.captions
    assert clip.id not in old_ids | {c.id for c in expected.clips + second.clips}
    assert cue.id != 'words'
    final = replace(expected, width=second.width, height=second.height, timeline_markers=[],
                    clips=[replace(second.clips[0], id=clip.id, track=6)],
                    captions=[replace(second.captions[0], id=cue.id)])
    assert ed.project == final and ed._undo == [*history, original, expected]
    assert observed == [(revision + 1, len(history) + 1, False, expected),
                        (revision + 2, len(history) + 2, False, final)]
    assert ed.undo() and ed.project == expected
    assert ed.undo() and ed.project == original and ed._undo == history
    assert ed.redo() and ed.project == expected
    assert ed.redo() and ed.project == final and not ed.can_redo
    assert ed.session_id == session and ed.revision == revision + 6


@pytest.mark.parametrize('action', ['throw', 'undo', 'redo', 'replace', 'edit', 'session', 'mutate'])
def test_notifier_failure_rolls_back_both_stacks_and_releases_transaction(tmp_path, action):
    ed = _with_history(tmp_path)
    draft = _music_draft(ed)
    before = snapshot(ed)
    project, undo, redo = ed.project, ed._undo, ed._redo
    calls = []

    def notify():
        calls.append(ed.revision)
        assert ed.can_undo and not ed.can_redo
        assert ed._undo[-1] == project and ed.project is not project
        assert [c.media_id for c in ed.project.clips] == ['B', 'A', 'pulse']
        if action == 'throw':
            raise OSError('notification failed')
        if action == 'mutate':
            ed.project.media[0].name = 'Unexpected edit'
        elif action == 'session':
            ed.project = deepcopy(project)
        elif action == 'replace':
            ed.apply_movie_draft(draft)
        elif action == 'edit':
            ed.set_master_gain(-7)
        else:
            getattr(ed, action)()

    if action == 'throw':
        error, reason = OSError, 'notification failed'
    else:
        error = ValueError
        reason = 'incompatible' if action == 'mutate' else 'Nested editor transactions'
    with pytest.raises(error, match=reason):
        ed.apply_movie_draft(draft, on_changed=notify)
    assert calls == [before[1] + 1]
    assert ed.project is project and ed._undo is undo and ed._redo is redo
    assert snapshot(ed) == before
    assert ed.redo() and ed.project.master_gain_db == -4
    assert ed.undo() and ed.project == project
    ed.apply_movie_draft(draft)
    assert not ed.can_redo and ed.undo() and ed.project == project


@pytest.mark.parametrize('protection', ['occupied', 'empty-video', 'empty-audio', 'mute', 'solo'])
def test_even_empty_protected_rows_block_replacement(tmp_path, protection):
    ed = setup_editor(tmp_path)
    if protection == 'mute':
        ed.set_track_muted(0, True)
    elif protection == 'solo':
        assert ed.solo_track(0)
    else:
        track = {'occupied': lambda: 0, 'empty-video': ed.add_video_track,
                 'empty-audio': ed.add_audio_track}[protection]()
        ed.set_track_edit_lock(track, True)
    draft = _music_draft(ed)
    before = snapshot(ed)
    with pytest.raises(ValueError, match='Unlock all tracks'):
        ed.apply_movie_draft(draft, on_changed=lambda: pytest.fail('protected timeline published'))
    assert snapshot(ed) == before


@pytest.mark.parametrize('change', [
    'foreign', 'relink', 'stale', 'fps', 'odd-width', 'gap', 'upper-track', 'lut',
    'muted', 'mix', 'truncated-music', 'shifted-music', 'unowned-marker', 'orphan-beat',
    'late-caption', 'caption-style', 'overlay', 'locks', 'empty', 'missing-music',
])
def test_tampered_movie_never_publishes_or_changes_history(tmp_path, change):
    ed = _with_history(tmp_path)
    draft = _music_draft(ed)
    a, b, sound = draft.clips
    if change == 'foreign':
        draft.media.append(asset(tmp_path, 'foreign', 5))
        a.media_id = 'foreign'
    elif change == 'relink':
        draft.media[0].path = draft.media[1].path
    elif change == 'stale':
        draft.media[0].audio_offset = .125
    elif change == 'fps':
        draft.fps_num = 25
    elif change == 'odd-width':
        draft.width += 1
    elif change == 'gap':
        b.start += 1
    elif change == 'upper-track':
        a.track = 1
    elif change == 'lut':
        a.grade.lut_path = str(tmp_path / 'unreviewed.cube')
    elif change == 'muted':
        sound.muted = True
    elif change == 'mix':
        a.source_audio_enabled = True
    elif change == 'truncated-music':
        sound.duration -= 1
    elif change == 'shifted-music':
        sound.source_in += 1
    elif change == 'unowned-marker':
        draft.timeline_markers[0] = replace(draft.timeline_markers[0], soundtrack_clip_id=None)
    elif change == 'orphan-beat':
        draft.timeline_markers[0] = replace(draft.timeline_markers[0], soundtrack_clip_id='absent')
    elif change == 'late-caption':
        draft.captions = [Caption('extra', 89, 2, 'Runs past picture')]
    elif change == 'caption-style':
        draft.caption_style.font_size += 1
    elif change == 'overlay':
        draft.overlays.append(Overlay('x', str(tmp_path / 'inject.png'), 'a' * 64, 0, 10))
    elif change == 'locks':
        draft.track_edit_locks[1] = True
    elif change == 'empty':
        draft.clips.clear()
        draft.timeline_markers.clear()
    elif change == 'missing-music':
        draft.clips.pop()
        draft.timeline_markers.clear()
    # Ordinary project validation alone cannot authorize these edits.
    draft.validate()
    before, supplied = snapshot(ed), deepcopy(draft)
    with pytest.raises(ValueError):
        ed.apply_movie_draft(draft, on_changed=lambda: pytest.fail('invalid draft published'))
    assert snapshot(ed) == before and draft == supplied


def test_audio_tail_does_not_authorize_an_extra_picture_frame(tmp_path):
    ed = setup_editor(tmp_path)
    video = ed.project.media[0]
    video.decoded_video_end_num, video.decoded_video_end_den = 3, 2
    draft = build_movie_draft(ed.project, ['A'])
    assert draft.duration_frames == 45 and ed.project.media_frames(video) == 120
    draft.clips[0].duration += 1
    draft.validate()
    before = snapshot(ed)
    with pytest.raises(ValueError):
        ed.apply_movie_draft(draft, on_changed=lambda: pytest.fail('padded video published'))
    assert snapshot(ed) == before

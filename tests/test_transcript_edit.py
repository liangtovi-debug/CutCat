"""Sentence-based editing keeps source timing and draft ownership separate."""
from copy import deepcopy
from fractions import Fraction


def test_caption_layers_cannot_duplicate_overlapping_source_ranges(window, app):
    project = source()
    project.captions.append(Caption('logo', 2, 50, '角标', layer=1,
                                     tracking_keyframes=[dict(frame=0, x=.25, y=.75, interpolation='linear')]))
    window.editor = Editor(project)
    window.refresh()
    form = TranscriptEditDialog(window)
    assert form.layer.currentData() == 0 and len(form.cues) == 3
    form.preview_changes()
    form.layer.setCurrentIndex(1)
    assert form.preview is None and len(form.cues) == 1
    form.preview_changes()
    cue, = form.preview.draft.captions
    assert cue.start == 0 and cue.layer == 1 and cue.tracking_keyframes[0]['x'] == .25
    form.reject()
    with pytest.raises(ValueError):
        transcript_preview(project, ['first', 'logo'])

import pytest
from PySide6.QtCore import Qt

from lumen.audio_gain import AudioGainKeyframe
from lumen.clip_motion import ClipMotionKeyframe
from lumen.model import Caption, Clip, Editor, Media, Project
from lumen.timing import ClipTimeMap, sample_boundary
from lumen.transcript_edit import transcript_preview
from lumen.ui_transcript_edit import TranscriptEditDialog
from test_ui import window, app
from test_audio_bus import project


def source():
    media = Media('m', 'local.mov', 'local.mov', 8., 640, 360, True, True)
    shot = Clip('main', media.id, 0, 0, 3, 90, time_map=ClipTimeMap(3, 138, Fraction(3, 2)),
                motion_keyframes=[ClipMotionKeyframe(20, scale=1.2)],
                audio_gain_keyframes=[AudioGainKeyframe(50000, -2)], fade_in=3, fade_out=8)
    return Project(fps_num=30000, fps_den=1001, media=[media],
                   clips=[shot, Clip('next', media.id, 0, 90, 0, 30), Clip('music', media.id, 2, 10, 0, 80)],
                   captions=[Caption('third', 85, 12, '末句'), Caption('first', 5, 18, '开头'),
                             Caption('skip', 36, 12, '省略')])


def test_multitrack_retime_and_clip_keys_keep_exact_position():
    p = source()
    before = deepcopy(p)
    plan = transcript_preview(p, ['third', 'first'])
    draft = plan.draft
    assert p == before and plan.removed_frames == 90 and plan.excluded_cues == 1
    assert [c.start for c in draft.captions] == [0, 18]
    assert [(c.start, c.duration) for c in draft.clips if c.track == 0] == [(0,18), (18,5), (23,7)]
    assert [(c.start, c.duration) for c in draft.clips if c.track == 2] == [(5,13), (18,5)]
    clip = draft.clips[0]
    assert clip.speed == Fraction(3, 2) and clip.source_in == Fraction(21, 2)
    assert clip.source_out == Fraction(75, 2) and not clip.fade_in
    assert clip.motion_keyframes[0].frame == 15
    assert clip.audio_gain_keyframes[0].sample == 50000 - sample_boundary(5, p.fps)
    assert Project.from_dict(draft.to_dict()) == draft
    Editor(draft).update_caption(draft.captions[0].id, text='新开头')
    assert p == before


@pytest.mark.parametrize('selection', [[], ['missing'], ['gap']])
def test_reject_no_cue_stale_or_no_source(selection):
    p = source()
    p.captions.append(Caption('gap', 180, 10, 'empty'))
    with pytest.raises(ValueError):
        transcript_preview(p, selection)


def test_partial_retime_tail_is_not_extended():
    p = source()
    p.clips[0].time_map = ClipTimeMap(3, 137, Fraction(3, 2))
    draft = transcript_preview(p, ['third']).draft
    assert draft.clips[0].source_out == 137 and draft.clips[0].duration == 5


def test_review_then_edit_requires_fresh_review_and_rejects_stale_project(window, app, monkeypatch):
    window.editor = Editor(source())
    window.refresh()
    before = deepcopy(window.project)
    opened = []
    monkeypatch.setattr(window, '_open_movie_draft', lambda draft, **kw: opened.append(draft))
    dialog = TranscriptEditDialog(window)
    dialog.show()
    app.processEvents()
    assert dialog.review.width() > 40 and not dialog.create.isEnabled()
    dialog.review.click()
    assert dialog.create.isEnabled() and dialog.rows[1].text(2)
    dialog.search.setText('省略')
    dialog._check_visible(Qt.CheckState.Unchecked)
    assert not dialog.create.isEnabled() and not dialog.rows[0].text(2)
    dialog.review.click()
    assert dialog.preview.draft.duration_frames == 30
    dialog.create.click()
    assert len(opened) == 1 and window.project == before and not window.editor.can_undo
    other = TranscriptEditDialog(window)
    other.preview_changes()
    window.editor.update_caption('first', text='Changed')
    other.publish()
    assert len(opened) == 1 and not other.create.isEnabled()
    other.reject()


def test_strip_routing_survives_dialog_and_remains_independent(window,app,monkeypatch):
    from lumen.audio_bus import AudioStrip
    p=source()
    p.audio_strips={
        'track:2':AudioStrip(output='music',gain_db=-4.,mid_db=3.,pan=-.3),
        'track:0':AudioStrip(output='dialogue',ratio=2.),
        'track:3':AudioStrip(output='effects',treble_db=1.),
        'music':AudioStrip(gain_db=-5.,threshold_db=-26.,ratio=3.),
        'master':AudioStrip(limiter=True,ceiling_db=-1.)}
    p.master_gain_db=2.
    window.editor=Editor(p)
    window.refresh()
    original=deepcopy(window.project)
    opened=[]
    monkeypatch.setattr(window,'_open_movie_draft',lambda draft,**kwargs:opened.append(draft))
    dialog=TranscriptEditDialog(window)
    dialog.show()
    dialog.preview_changes()
    dialog.publish()
    draft,=opened
    assert draft.audio_strips==original.audio_strips and draft.master_gain_db==2.
    assert Project.from_dict(draft.to_dict())==draft
    draft.audio_strips.clear()
    assert window.project==original and not window.editor.can_undo


def test_adjacent_dialogue_keeps_fades_and_sample_automation_through_mix(project):
    import numpy as np
    from lumen.audio_bus import AudioStrip
    from test_audio_bus import pcm
    p=project
    clip=p.clips[0]
    clip.audio_gain_keyframes=[AudioGainKeyframe(0,-1),AudioGainKeyframe(20000,-7),
                               AudioGainKeyframe(60000,-3),AudioGainKeyframe(95999,0)]
    clip.fade_in=14
    clip.fade_out=11
    p.audio_strips={'track:2':AudioStrip(output='dialogue',pan=-1.,mid_db=3.),
                    'dialogue':AudioStrip(gain_db=-5.,threshold_db=-24.,ratio=4.),
                    'master':AudioStrip(limiter=True,ceiling_db=-6.)}
    p.captions=[Caption('a',0,8,'A'),Caption('b',8,44,'B'),Caption('c',52,8,'C')]
    before=deepcopy(p)
    expected=pcm(p)
    d=transcript_preview(p,['c','a','b']).draft
    assert len(d.clips)==1 and len(d.captions)==3
    assert d.clips[0].audio_gain_keyframes==clip.audio_gain_keyframes
    assert (d.clips[0].fade_in,d.clips[0].fade_out)==(14,11)
    actual=pcm(d)
    np.testing.assert_array_equal(expected,actual)
    assert np.max(np.abs(actual[:,0]))>.02 and not np.any(actual[:,1])
    assert p==before


def test_edited_gain_and_mask_keys_preserve_positions_after_gaps():
    from lumen.audio_gain import evaluate_audio_gain_offset
    from lumen.clip_mask import ClipMask,MaskCenterKey
    from lumen.clip_motion import evaluate_clip_motion
    p=source()
    clip=p.clips[0]
    clip.audio_gain_keyframes=[AudioGainKeyframe(-100,-2.),AudioGainKeyframe(14000,-8.),
        AudioGainKeyframe(90000,-3.,'hold'),AudioGainKeyframe(136000,-1.)]
    clip.motion_keyframes=[ClipMotionKeyframe(0,scale=1.),ClipMotionKeyframe(87,scale=1.8)]
    clip.mask=ClipMask(shape='ellipse',center_keys=[MaskCenterKey(0,.2,.3),MaskCenterKey(89,.8,.7)])
    p.validate()
    d=transcript_preview(p,['third','first']).draft
    first,last,tail=[c for c in d.clips if c.track==0]
    assert not tail.motion_keyframes
    for part,first_frame in ((first,5),(last,85)):
        origin=sample_boundary(first_frame,p.fps)
        for frame in range(part.duration):
            assert part.mask.center_at(frame)==pytest.approx(clip.mask.center_at(frame+first_frame))
            assert evaluate_clip_motion(part.motion_keyframes,frame)==pytest.approx(
                evaluate_clip_motion(clip.motion_keyframes,frame+first_frame))
        for sample in (0,1,123,sample_boundary(part.duration,p.fps)-1):
            assert evaluate_audio_gain_offset(part.audio_gain_keyframes,sample)==pytest.approx(
                evaluate_audio_gain_offset(clip.audio_gain_keyframes,origin+sample))


def test_chopped_mutes_restore_manual_state_including_an_empty_solo_lane():
    p=source()
    p.clips[1].muted=True
    ed=Editor(p)
    ed.set_track_muted(2,True)
    ed.solo_track(3)
    before=deepcopy(ed.project)
    draft=transcript_preview(ed.project,['first','third']).draft
    assert draft.muted_tracks==[2] and draft.solo_track_id==3
    assert all(c.muted for c in draft.clips)
    assert set(draft.solo_original_mutes)=={c.id for c in draft.clips}
    assert set(draft.track_clip_mutes)=={c.id for c in draft.clips if c.track==2}
    assert set(draft.solo_original_mutes).isdisjoint(c.id for c in p.clips)
    restored=Editor(Project.from_dict(draft.to_dict()))
    restored.solo_track(3)
    assert all(c.muted for c in restored.project.clips if c.track==2)
    restored.set_track_muted(2,False)
    assert [c.start for c in restored.project.clips if c.muted]==[23]
    restored.undo()
    restored.undo()
    assert restored.project==draft and ed.project==before


def test_adjacent_empty_line_rejected_even_when_previous_line_has_media():
    p=source()
    p.captions=[Caption('ok',110,10,'tail'),Caption('empty',120,12,'silence')]
    with pytest.raises(ValueError,match='no underlying media'):
        transcript_preview(p,['ok','empty'])
    p.captions=[Caption('partial',115,20,'partial tail')]
    d=transcript_preview(p,['partial']).draft
    assert d.duration_frames==20 and d.clips[0].duration==5
    assert d.captions[0].start==0 and d.captions[0].duration==20

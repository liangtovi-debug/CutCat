import subprocess
import wave

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.audio_export import export_project_audio
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from lumen.timeline_markers import TimelineMarker
from test_studio_owned_beat_snap import gesture, point, populate, state
from test_studio_playback_integration import app, make_editor
from test_studio_tab_history import history


def marks(project):
    return {m.name:(m.soundtrack_clip_id,m.start_frame) for m in project.timeline_markers}


def setup(w,tmp_path,real=False):
    populate(w,tmp_path)
    p=w.project
    if real:
        path=tmp_path/'synthetic.wav'
        rate=48000
        pcm=np.zeros(4*rate,dtype='<i2')
        for f in (16,40,63):
            start=f*1600
            x=np.arange(1400)/rate
            pcm[start:start+len(x)]=(14000*np.sin(2*np.pi*100*x)*np.exp(-30*x)).astype('<i2')
        with wave.open(str(path),'wb') as f:
            f.setparams((1,2,rate,0,'NONE','not compressed'))
            f.writeframes(pcm.tobytes())
        audio=probe(path)
        audio.id='music'
        p.media[:]=[audio]
    p.timeline_markers.extend([
        TimelineMarker('edge','Boundary','auto-beat','cyan',55,None,'sound'),
        TimelineMarker('late','Later beat','auto-beat','cyan',78,None,'sound'),
    ])
    w.editor.add_timeline_marker('Manual',85,comment='auto-beat')
    w.refresh()
    w.select_clip('sound')
    w.seek_frame(55)


def test_split_toolbar_and_move_right_keep_beats_on_real_pcm(app,make_editor,tmp_path):
    w=make_editor()
    setup(w,tmp_path,real=True)
    initial=state(w)
    w.split_clip_button.click()
    left,right=sorted(w.project.clips,key=lambda c:c.start)
    assert [(c.start,c.end) for c in (left,right)]==[(20,55),(55,110)]
    expected={'Auto beat':(left.id,31),'Boundary':(right.id,55),
              'Later beat':(right.id,78),'Manual':(None,85)}
    assert marks(w.project)==expected
    w.toggle_snapping()
    split=state(w)
    assert gesture(w,point(w,right.id),7)==7
    moved={**expected,'Boundary':(right.id,62),'Later beat':(right.id,85)}
    assert marks(w.project)==moved
    history(w, app, w.shortcuts.profile)
    assert state(w)==split and marks(w.project)==expected
    history(w, app, w.shortcuts.profile)
    assert state(w)==initial
    history(w, app, w.shortcuts.profile, redo=True)
    history(w, app, w.shortcuts.profile, redo=True)
    assert marks(w.project)==moved
    file=tmp_path/'project.json'
    w.project.save(file)
    p=Project.load(file)
    assert marks(p)==moved
    out=tmp_path/'moved.wav'
    export_project_audio(p,out)
    pcm=np.frombuffer(subprocess.check_output([ffmpeg_binary(),'-v','error','-i',str(out),
        '-map','0:a:0','-ac','1','-ar','48000','-f','s16le','pipe:1'],timeout=25),'<i2').astype(float)
    for frame in (31,62,85):
        sample=frame*1600
        assert np.max(np.abs(pcm[sample:sample+1000]))>4000
        assert np.max(np.abs(pcm[sample-1200:sample-400]))<100
    for old in (55,78):
        assert np.max(np.abs(pcm[old*1600:old*1600+1000]))<100


@pytest.mark.parametrize('mode',['all','markers'])
def test_explicit_multi_split_uses_half_open_ownership(app,make_editor,tmp_path,mode):
    w=make_editor()
    setup(w,tmp_path)
    prev=state(w)
    if mode=='all':
        w.split_all_unlocked_at_playhead()
    else:
        w.split_selected_at_markers()
    ordered=sorted(w.project.clips,key=lambda c:c.start)
    target={55:ordered[1].id if mode=='all' else ordered[2].id,
            78:ordered[1].id if mode=='all' else ordered[3].id}
    assert marks(w.project)=={
        'Auto beat':(ordered[0 if mode=='all' else 1].id,31),
        'Boundary':(target[55],55), 'Later beat':(target[78],78),
        'Manual':(None,85)}
    history(w, app, w.shortcuts.profile)
    assert state(w)==prev


def test_split_does_not_reattach_beats_to_same_media_on_other_track(app,make_editor,tmp_path):
    w=make_editor()
    setup(w,tmp_path)
    w.project.clips.append(Clip('duplicate','music',w.project.audio_tracks[1],20,5,90))
    w.project.timeline_markers.append(TimelineMarker('alt','Other','auto-beat','cyan',78,None,'duplicate'))
    w.refresh()
    w.select_clip('sound')
    w.split_clip_button.click()
    right=next(c for c in w.project.clips if c.start==55)
    assert marks(w.project)['Later beat']==(right.id,78)
    assert marks(w.project)['Other']==('duplicate',78)

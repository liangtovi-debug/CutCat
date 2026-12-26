"""Independent clock, validity and cancellation checks for opt-in measured cuts."""
from fractions import Fraction
from threading import Event, Timer
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from lumen import movie_rhythm as mr
from lumen.asr import ASRCancelled
from lumen.movie_music import fit_music, MusicFitError, MusicPulse, NoReliableBeatError


def report():
    pcm = np.zeros(12000, dtype='<f4')
    events = []
    for p in (.12, .36, .62, .85):
        pcm[round(p*12000)] = .3
        events.append(dict(grid=p-.04, impact=p, band='mid', band_at=p,
                           confidence=.8, bpm=120., strength=.95))
    data = pcm.tobytes()
    return data, dict(version=1, samples=12000, pcm_sha256=hashlib.sha256(data).hexdigest(),
                      confidence=.95, source='auto', warnings=1, bpm=120., events=events,
                      sections=[dict(start=0., end=1., role='high', energy=.7, confidence=.9,bpm=120.)])


def measure(data, response, limit=25):
    return mr._measure(response,data,Fraction(25),limit,48000)


def test_cut_time_comes_from_impact_and_only_when_evidenced():
    data,obj=report()
    rows=obj['events']
    rows[1].update(impact=None, band=None, band_at=None)
    assert [e[0] for e in measure(data,obj)[2]['events']]==[3,16,21]
    rows[2]['confidence']=.59
    with pytest.raises(NoReliableBeatError):
        measure(data,obj)


@pytest.mark.parametrize('case',[
    'fallback','manual','wrong_pcm','size','bool','too_many','unscored','late','before','grid',
    'band','mismatched','duplicate','warning','missing_tempo','nonfinite','quiet','eof','section',
    'overlap','key','nan_section','unknown','silent_track','late_tempo'])
def test_unsafe_grid_or_invalid_data_is_not_accepted(case):
    data,obj=report()
    e=obj['events'][2]
    s=obj['sections'][0]
    limit=25
    if case=='fallback':
        obj.update(source='fallback',confidence=0.)
    elif case=='manual':
        obj['source']='manual'
    elif case=='wrong_pcm':
        obj['pcm_sha256']='f'*64
    elif case=='size':
        obj['samples']+=1
    elif case=='bool':
        e['impact']=True
    elif case=='too_many':
        obj['events']*=513
    elif case=='unscored':
        obj['confidence']=.64
    elif case=='late':
        e.update(impact=1.,band_at=1.)
    elif case=='before':
        e['grid']=-.1
    elif case=='grid':
        e['grid']=.42
    elif case=='band':
        e['band']='full'
    elif case=='mismatched':
        e['band_at']+=.001
    elif case=='duplicate':
        obj['events'][2]=obj['events'][1].copy()
    elif case=='warning':
        obj['warnings']=False
    elif case=='missing_tempo':
        obj['bpm']=0
    elif case=='nonfinite':
        e['strength']=float('nan')
    elif case=='quiet':
        for row in obj['events']:row['strength']=0
    elif case=='eof':
        limit=16
    elif case=='section':
        s['role']='unsupported'
    elif case=='overlap':
        obj['sections'].append(s.copy())
    elif case=='key':
        obj['notes']='discarded'
    elif case=='nan_section':
        s['energy']=float('inf')
    elif case=='unknown':
        e['unexpected']=1.
    elif case=='silent_track':
        data=bytes(len(data))
        obj['pcm_sha256']=hashlib.sha256(data).hexdigest()
    elif case=='late_tempo':
        e['bpm']=301
    with pytest.raises(ValueError):
        measure(data,obj,limit)


def test_measured_edit_cannot_shorten_exact_target():
    pulse=MusicPulse(120,.95,((57,1.),),120,None,(),{'events':()})
    with pytest.raises(MusicFitError):
        fit_music([pulse],[60,60],120,30)
    assert fit_music([pulse],[60,60],120,30,allow_short_soundtrack=True)[1]==(57,60)


@pytest.mark.skipif(sys.platform!='darwin',reason='Mac worker')
@pytest.mark.parametrize('case',['overflow','cancel','timeout','stderr','exit'])
def test_worker_does_not_hang_on_error_or_output_overflow(case,monkeypatch):
    process=mr.subprocess.Popen
    children=[]
    def start(*args,**kwargs):
        child=process(*args,**kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(mr.subprocess,'Popen',start)
    code={'overflow':'print("x"*70000)', 'stderr':'import sys;sys.stderr.write("sensitive")',
          'exit':'raise SystemExit(1)'}.get(case,'import time;time.sleep(10)')
    event=Event()
    timer=Timer(.1,event.set) if case=='cancel' else None
    started=time.monotonic()
    if timer:timer.start()
    try:
        with pytest.raises(ASRCancelled if timer else ValueError) as err:
            mr._pipe([sys.executable,'-ISB','-c',code],None,1000,event,seconds=.3 if case=='timeout' else 3)
        assert 'sensitive' not in str(err.value)
    finally:
        if timer:timer.join()
    assert len(children)==1 and children[0].poll() is not None
    assert time.monotonic()-started<4


@pytest.mark.skipif(sys.platform!='darwin',reason='Mac-specific path checks')
@pytest.mark.parametrize('case',['replace','edit','link','directory_link','oversize','cancel','initial_changed'])
def test_input_identity_and_cancellation(tmp_path,case):
    from types import SimpleNamespace
    tmp_path=tmp_path.resolve()
    path=tmp_path/'synthetic'
    path.write_bytes(b'initial')
    old=path.stat()
    media=SimpleNamespace(path=str(path),id='standalone')
    before=mr.snapshot([media])
    canceled=Event()
    if case=='link':
        q=tmp_path/'alias'
        q.symlink_to(path)
        media.path=str(q)
    elif case=='directory_link':
        q=tmp_path/'indirect'
        q.symlink_to(tmp_path,target_is_directory=True)
        media.path=str(q/path.name)
    elif case=='cancel':
        canceled.set()
    elif case=='oversize':
        # Change the limit predicate without consuming half a GiB of disk.
        from unittest.mock import patch
        with patch.object(mr,'_state',return_value=SimpleNamespace(st_size=512*1024**2+1)):
            with pytest.raises(ValueError,match='512 MiB'):
                with mr._selected(media,None):
                    pytest.fail('accepted oversized input')
        return
    with pytest.raises(ASRCancelled if case=='cancel' else ValueError):
        if case=='initial_changed':
            path.write_bytes(b'changed')
            mr.check_sources(before)
            pytest.fail('unnoticed change')
        with mr._selected(media,canceled):
            assert case in ('edit','replace')
            if case=='replace':
                new=tmp_path/'other'
                new.write_bytes(b'changed')
                new.replace(path)
            else:
                path.write_bytes(b'changed')
            os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))


@pytest.mark.parametrize('quality, boundary, expected',[(.9,61,61),(.4,61,59),(.9,65,59)])
def test_energy_transition_only_breaks_tie_between_supported_attacks(quality,boundary,expected):
    sections=((0,boundary,'steady',.5,.8),(boundary,120,'high',.8,quality))
    profile=MusicPulse(120,.95,((59,1.),(61,1.)),120,None,(),dict(sections=sections))
    assert fit_music([profile],[90,90],120,30)[1]==(expected,120-expected)


def test_dense_fit_respects_cancellation_and_state_budget():
    hits=tuple((f,1.) for f in range(1,2049))
    pulse=MusicPulse(120,.9,hits,2100,None,(),dict(sections=()))
    cancel=Event()
    cancel.set()
    with pytest.raises(ASRCancelled):
        fit_music([pulse],[2100,2100,2100],2100,30,cancel=cancel)
    with pytest.raises(MusicFitError):
        fit_music([pulse],[2100,2100,2100],2100,30)


@pytest.mark.parametrize('has_video,has_audio,measured,changed,expected',[
    (False,True,0.,{},.375),
    (False,True,-.25,{},-.25),
    (True,True,0.,{'has_video':True},0.),
    (True,True,-.125,{'has_video':True},-.125),
    (False,True,0.,{'has_video':True},0.),
    (False,False,0.,{},0.),
    (False,True,0.,{'compound_id':'child'},0.),
    (False,True,0.,{'sound_provenance':object()},0.),
    (False,True,0.,{'speech_provenance':object()},0.),
])
def test_only_standalone_audio_retains_project_offset(has_video,has_audio,measured,changed,expected):
    from types import SimpleNamespace
    from lumen.audio_timing import project_audio_offset
    item=SimpleNamespace(has_video=False,has_audio=True,audio_offset=.375,compound_id=None,
                         sound_provenance=None,speech_provenance=None)
    vars(item).update(changed)
    assert project_audio_offset(item,has_video=has_video,has_audio=has_audio,measured=measured)==expected

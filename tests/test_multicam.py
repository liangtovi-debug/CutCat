"""Multi-angle audio matching, shared timeline bounds and draft handoff."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from threading import Event
import subprocess
import wave

import numpy as np
import pytest
from PySide6.QtCore import Qt
from lumen.model import Editor, Media, Project
from lumen.media import ffmpeg_binary, probe
from lumen.multicam import RATE, build_multicam_draft, cameras, correlate, shared_interval
from lumen.ui_multicam import MulticamDialog
from test_ui import app, window, pump_until


def project(base):
    return Project(media=[Media(str(i),str(base / f'{i}.mp4'), f'{i}.mp4',5.,640,360,True,i!=2) for i in range(3)])


def test_shift_sign_fractional_fps_embedded_audio_offsets_and_gain():
    a = np.random.default_rng(9).normal(size=RATE*4)
    b = a[RATE//2:] * .4
    match = correlate(a,b,Fraction(30000,1001))
    assert match.offset == -15 and match.correlation > .99
    assert correlate(b,a,30).offset == 15
    assert correlate(a,b,30,reference_offset=.1,target_offset=.3).offset == -9


def test_silent_short_weak_and_ambiguous_samples_give_no_suggestion():
    silent = np.zeros(RATE*3)
    tone = np.sin(2*np.pi*440*np.arange(RATE*3)/RATE)
    assert correlate(tone, tone, 25).reason == 'ambiguous'
    assert correlate(silent, tone, 30).offset is None
    assert correlate(silent[:150], tone, 30).offset is None
    rng = np.random.default_rng(9)
    assert correlate(rng.normal(size=RATE*4), rng.normal(size=RATE*4), 24).offset is None


def test_common_span_unbroken_master_track_and_muted_switches(tmp_path):
    p = project(tmp_path)
    before = deepcopy(p)
    ids = ['0','1','2']
    offsets = [0, -10, 8]
    assert shared_interval(p, cameras(p, ids), offsets) == (10,142)
    d = build_multicam_draft(p,ids,offsets,[(0,1),(40,0),(80,2)],1)
    assert p == before
    assert [(c.media_id,c.start,c.source_in,c.duration) for c in d.clips] == [
        ('1',0,0,40), ('0',40,50,40), ('2',80,98,52), ('1',0,0,132)]
    assert all(c.muted for c in d.clips[:-1]) and not d.clips[-1].muted
    assert d.is_audio_track(d.clips[-1].track)
    assert Project.from_dict(d.to_dict()) == d


@pytest.mark.parametrize('offsets,cuts,master', [
    ([0,0],[(0,0)],0),
    ([0,0,0],[(0,0)],2),
    ([0,-150,0],[(0,0)],1),
    ([0,0,0],[(1,0)],0),
    ([0,-4,0],[(0,0),(146,1)],0),
    ([0,1,0],[(0,0),(0,1)],0),
])
def test_invalid_camera_plan_never_published(tmp_path, offsets, cuts, master):
    p = project(tmp_path)
    with pytest.raises(ValueError):
        build_multicam_draft(p,['0','1','2'], offsets,cuts,master)


def test_unmatched_requires_manual_acknowledgment(window, app, tmp_path, monkeypatch):
    window.editor = Editor(project(tmp_path))
    window.refresh()
    dialog = MulticamDialog(window, ['0','2'])
    dialog.show()
    dialog.sync()
    pump_until(app, lambda: not window.jobs, 15)
    assert dialog.manual.isVisible() and not dialog.create.isEnabled()
    dialog.manual.setChecked(True)
    assert dialog.create.isEnabled()
    dialog.offset_boxes[1].setValue(151)
    assert not dialog.create.isEnabled()
    dialog.reject()


def test_real_dual_camera_sync_preview_switch_and_draft(window, app, tmp_path, monkeypatch):
    sound = np.random.default_rng(31).normal(0, 6000, RATE*4).astype('<i2')
    media = []
    for i, color in enumerate(('red','green')):
        wav = tmp_path / f'angle{i}.wav'
        with wave.open(str(wav), 'wb') as stream:
            stream.setparams((1,2,RATE,0,'NONE','not compressed'))
            stream.writeframes(sound[i*RATE//2:].tobytes())
        path = wav.with_suffix('.mov')
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-n','-f','lavfi','-i',
                        f'color=c={color}:s=96x64:r=30:d=3','-i',str(wav),'-t','3',
                        '-c:v','libx264','-c:a','pcm_s16le',str(path)], check=True, timeout=25)
        media.append(probe(path))
    src = Project(media=media)
    window.editor = Editor(src)
    window.refresh()
    window.bin.selectAll()
    drafts = []
    monkeypatch.setattr(window,'_open_movie_draft',lambda draft, **opts: drafts.append(draft))
    window.multicam_button.click()
    dialog = window.findChild(MulticamDialog)
    assert dialog is not None
    pump_until(app, lambda: not window.jobs, 15)
    assert not window.test_warnings
    assert dialog._offsets() == (0,-15)
    dialog.frame.setValue(30)
    dialog.camera.setCurrentIndex(1)
    dialog.switch()
    dialog.inspect_frame()
    pump_until(app, lambda: not window.jobs, 15)
    assert all(not dialog.angles.item(i,4).icon().isNull() for i in range(2))
    dialog.master.setCurrentIndex(1)
    dialog.create.click()
    assert not window.project.clips and len(drafts) == 1
    a,b,music = drafts[0].clips
    assert a.source_in == 15 and b.source_in == 30 and music.duration == 75
    assert music.media_id == media[1].id


def test_clock_fit_requires_multiple_consistent_observations_across_span():
    from lumen.multicam import _fit_clock
    times = [5, 20, 35, 50, 65, 80, 95]
    points = [(t,t*1.001+.2) for t in times]
    fps = Fraction(30000,1001)
    report = _fit_clock(points,6,fps,3000)
    assert report.reason=='drift' and report.matches==7
    assert report.speed == Fraction(1001,1000)
    assert report.offset==6 and report.drift_frames==pytest.approx(3)
    fixed=_fit_clock([(t,t+.2) for t in times],0,fps,3000)
    assert fixed.reason=='offset' and fixed.offset==6 and fixed.speed==1
    assert _fit_clock([(t,t+.2) for t in times],6,fps,3000).reason=='stable'
    assert _fit_clock([(t,t*1.0001+.2) for t in times],6,fps,3000).reason=='stable'
    assert _fit_clock([(t,t*.9985-.1) for t in times],-3,fps,3000).speed==Fraction(1997,2000)
    for invalid in ([None]*6+[points[-1]], [None]+points[1:], points[:-1]+[None],
                    [points[0],None,None,None,*points[4:]],
                    [(t,t+.2+(.09 if t>=50 else 0)) for t in times],
                    [(t,t+.2+(.05 if t==80 else 0)) for t in times],
                    [(t,t*1.004) for t in times], [(t,t*1.001+6) for t in times]):
        rejected = _fit_clock(invalid,6,fps,3000)
        assert rejected.reason=='uncertain' and rejected.offset is None and rejected.speed==1


def test_clock_match_rejects_missing_repetitive_and_unrelated_signals():
    from lumen.multicam import _match_clock, CLOCK_HZ, _CORE
    rng=np.random.default_rng(157)
    noisy=rng.normal(size=2*_CORE)
    tone=np.sin(2*np.pi*440*np.arange(2*_CORE)/CLOCK_HZ)
    silent=np.zeros_like(tone)
    for a,b in ((noisy,rng.normal(size=noisy.shape)), (tone,tone), (silent,noisy), (noisy,silent)):
        assert _match_clock((0,a[:_CORE]),(0,b)) is None
    a=noisy[100:100+_CORE]
    x,y=_match_clock((Fraction(1,3),a),(Fraction(1,4),-noisy))
    assert y-x==pytest.approx(.25-1/3+100/CLOCK_HZ,abs=.001)


def test_clock_measurement_is_optional_bounded_and_cancellable(tmp_path,monkeypatch):
    from lumen import multicam
    p = project(tmp_path)
    cancel = Event()
    commands=[]
    def fake(cmd, token, *, timeout):
        commands.append(cmd)
        return b'partial'
    monkeypatch.setattr(multicam,'_run',fake)
    result=multicam.measure_clocks(p,p.media,[0,0,0],cancel,lambda _:None)
    assert all(x.reason=='short' for x in result) and not commands
    for m in p.media:
        m.duration=600.
    result=multicam.measure_clocks(p,p.media,[0,0,0],cancel,lambda _:None)
    assert all(x.reason=='missing' for x in result) and len(commands)==2
    assert all('asplit=7' in cmd[cmd.index('-filter_complex')+1] for cmd in commands)
    cancel.set()
    with pytest.raises(InterruptedError):
        multicam.measure_clocks(p,p.media,[0,0,0],cancel,lambda _:None)


def test_adjusted_intervals_use_canonical_rationals_including_master(tmp_path):
    from lumen.multicam import shared_interval
    p=project(tmp_path)
    for m in p.media:
        m.duration=90.
    source=deepcopy(p)
    rates=(Fraction(1),Fraction(1001,1000),Fraction(999,1000))
    offsets=(0,-7,4)
    lo,hi=shared_interval(p,p.media,offsets,speeds=rates)
    assert lo==7 and hi==(2700-4)*1000//999
    draft=build_multicam_draft(p,['0','1','2'],offsets,[(0,0),(401,1),(1300,2),(2201,1)],
                               1,speeds=rates)
    assert p==source and draft.duration_frames==hi-lo
    assert Project.from_dict(draft.to_dict())==draft
    master=draft.clips[-1]
    assert master.speed==rates[1] and master.start==0 and master.duration==hi-lo
    for c in draft.clips:
        camera=int(c.media_id)
        assert c.source_in==(lo+c.start)*rates[camera]+offsets[camera]
        assert c.source_out==(lo+c.end)*rates[camera]+offsets[camera]
        assert 0<=c.source_in<c.source_out<=p.media_frames(p.media[camera])
        if c.media_id=='1':
            assert master.source_in+c.start*master.speed==c.source_in
    for invalid in (rates[:2], (1,1,1), (Fraction(1),Fraction(.99),Fraction(1)),
                    (Fraction(1001,1000),*rates[1:])):
        with pytest.raises(ValueError):
            shared_interval(p,p.media,offsets,speeds=invalid)


def _clock_sources(tmp_path):
    """Two real MOVs, 60 s each. Camera 2 starts 0.2 s early and runs at +1000 ppm."""
    noise=np.random.default_rng(119).normal(0,4300,RATE*61)
    samples=np.arange(len(noise))
    cameras=[]
    for i in range(2):
        clock=1+i*.001
        sound=np.round(np.interp((samples-i*.2*RATE)/clock,samples,noise,left=0,right=0)).astype('<i2')
        audio=tmp_path/f'angle{i}.wav'
        with wave.open(str(audio),'wb') as wav:
            wav.setparams((1,2,RATE,0,'NONE','not compressed'))
            wav.writeframes(sound.tobytes())
        video=tmp_path/f'angle{i}.mov'
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-n','-f','lavfi','-i',
            f'color=c={("red","blue")[i]}:size=160x90:r=30:d=60','-i',str(audio),'-t','60',
            '-threads','1','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',
            '-c:a','pcm_s16le',str(video)],check=True,timeout=25)
        cameras.append(probe(video))
    return Project(width=160,height=90,fps_num=30,fps_den=1,media=cameras)


def test_corrected_clock_ui_to_timeline_and_media_export(window,app,tmp_path,monkeypatch):
    from lumen.render import RenderEngine
    p = _clock_sources(tmp_path)
    original=deepcopy(p)
    window.editor=Editor(p)
    window.refresh()
    drafts=[]
    monkeypatch.setattr(window,'_open_movie_draft',lambda d,**kw:drafts.append(d))
    dialog=MulticamDialog(window,[m.id for m in p.media])
    dialog.show()
    dialog.sync()
    pump_until(app,lambda:not window.jobs,20)
    assert dialog.manual.isVisible() and not dialog.create.isEnabled()
    assert dialog.measure.isEnabled()
    dialog.measure.click()
    pump_until(app,lambda:not window.jobs,30)
    assert not window.test_warnings
    report=dialog.checks[1]
    assert report.reason=='drift' and report.matches==7
    assert report.offset==6 and float(report.speed)==pytest.approx(1.001,abs=1.e-5)
    assert not dialog.clock_boxes[1].isChecked() and not dialog.create.isEnabled()
    dialog.clock_boxes[1].click()
    assert dialog.create.isEnabled() and not dialog.manual.isVisible()
    assert dialog._offsets()==(0,6) and not dialog.offset_boxes[1].isEnabled()
    dialog.clock_boxes[1].click()
    assert dialog._offsets()==(0,0) and not dialog.create.isEnabled()
    dialog.clock_boxes[1].click()
    dialog.frame.setValue(1650)
    assert dialog.angles.item(1,3).text()=='1657'
    dialog.inspect_frame()
    pump_until(app,lambda:not window.jobs,20)
    assert all(not dialog.angles.item(i,4).icon().isNull() for i in range(2))
    dialog.camera.setCurrentIndex(1)
    dialog.switch()
    dialog.create.click()
    pump_until(app,lambda:not window.jobs,10)
    assert len(drafts)==1 and window.project==original
    d=drafts[0]
    assert d.clips[1].source_in==1650*report.speed+6 and d.clips[1].muted
    assert d.clips[2].duration==d.duration_frames and d.clips[2].media_id==p.media[0].id
    assert Project.from_dict(d.to_dict())==d
    engine=RenderEngine(timeout=120)
    try:
        exported=engine.render(d,tmp_path/'draft.mp4')
    finally:
        engine.close()
    assert probe(exported).has_audio
    raw=subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-threads','1','-i',str(exported),
        '-map','0:V:0','-vf','scale=1:1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
        check=True,capture_output=True,timeout=30).stdout
    frames=np.frombuffer(raw,np.uint8).reshape(-1,3)
    assert len(frames)==d.duration_frames
    assert (frames[:1650,0]>180).all() and (frames[1650:,2]>180).all()


def test_clock_corrections_are_invalidated_by_manual_edits_and_file_replacement(
        window,app,tmp_path,monkeypatch):
    from lumen.multicam import ClockCheck
    p=project(tmp_path)
    for m in p.media:
        m.duration=70.
        Path(m.path).write_bytes(b'original')
    window.editor=Editor(p)
    window.refresh()
    drafts=[]
    monkeypatch.setattr(window,'_open_movie_draft',lambda d,**kw:drafts.append(d))
    dialog=MulticamDialog(window,[m.id for m in p.media])
    result=(ClockCheck('reference'),ClockCheck('drift',7,7,Fraction(1001,1000),2.1),
            ClockCheck('missing'))
    monkeypatch.setattr('lumen.ui_multicam.measure_clocks',lambda *args:result)
    dialog.show()
    try:
        dialog.offset_boxes[1].setValue(3)
        dialog.measure.click()
        pump_until(app,lambda:not window.jobs)
        assert dialog.clock_boxes[1].isEnabled() and not dialog.clock_boxes[2].isEnabled()
        dialog.clock_boxes[1].click()
        assert dialog._offsets()==(0,7,0)
        dialog.offset_boxes[2].setValue(2)
        assert dialog._offsets()==(0,3,2) and not dialog.checks
        assert all(r==1 for r in dialog._speeds())
        dialog.measure.click()
        pump_until(app,lambda:not window.jobs)
        dialog.clock_boxes[1].click()
        Path(p.media[1].path).write_bytes(b'replaced')
        dialog.create.click()
        pump_until(app,lambda:not window.jobs)
        assert window.test_warnings and not drafts and not p.clips
        assert dialog.isVisible()
    finally:
        dialog.reject()


def test_reject_delayed_voice_alias_in_clock_match():
    from lumen.multicam import _match_clock, CLOCK_HZ, _CORE
    noise=np.random.default_rng(74).normal(size=_CORE)
    echoes=np.zeros(2*_CORE)
    offset=CLOCK_HZ//2
    echoes[offset:offset+_CORE]=noise
    echoes[offset+18:offset+18+_CORE]+=noise
    assert _match_clock((0,noise),(0,echoes)) is None


@pytest.mark.parametrize('target', [Fraction(60000,1001),Fraction(25),Fraction(24000,1001)])
def test_camera_preview_follows_project_rate_on_fractional_and_doubled_clocks(tmp_path,target):
    from lumen.multicam import PREVIEW_SIZE, preview_frames
    path=tmp_path/'source.mov'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-n','-f','lavfi','-i',
        'color=black:size=192x108:r=30000/1001:d=1','-vf',
        "geq=lum='32+5*N':cb=128:cr=128",'-threads','1','-c:v','libx264',
        '-crf','0','-preset','ultrafast','-pix_fmt','yuv420p',str(path)],
        timeout=30,check=True)
    media=probe(path)
    p=Project(width=192,height=108,fps_num=target.numerator,fps_den=target.denominator,media=[media])
    normalized=subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-threads','1',
        '-i',str(path),'-map','0:V:0','-vf',f'setpts=PTS-STARTPTS,fps={target}:start_time=0',
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'],check=True,capture_output=True,timeout=30).stdout
    stride=PREVIEW_SIZE[0]*PREVIEW_SIZE[1]*3
    frames=np.frombuffer(normalized,np.uint8).reshape(-1,stride)
    for f in (1,7,19):
        picture,=preview_frames(p,[media],[0],f,Event(),lambda _:None)
        np.testing.assert_array_equal(np.frombuffer(picture,np.uint8),frames[f])

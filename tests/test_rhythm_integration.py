"""Offline cross-checks with five independently pinned non-musical calibration WAVs."""
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Event
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt

from lumen import movie_rhythm as mr
from lumen.asr import ASRCancelled
from lumen.media import probe, ffmpeg_binary, ffprobe_binary
from lumen.model import Project, Editor, Clip
from lumen.movie_assembly import quick_soundtrack
from lumen.movie_music import prepare_music, NoReliableBeatError
from lumen.movie_visual_plan import prepare_visual_movie, build_visual_movie_with_timing
from lumen.movie_tools import movie_tool_spec
from lumen.movie_local_vision import generate_local_visual_plan, validated_local_vision
from lumen.render import RenderEngine
from lumen.timing import sample_boundary
from lumen.ui_rhythm import set_rhythm
from test_quick_movie_ui import install_media
from test_agent_movie_media import _decode
from test_movie_local_vision_transport import vision_server
from test_movie_local_vision_media import _movie, _select, PROMPT, ORDER, YUV
from test_rhythm_worker import _PULSES
from test_studio_playback_integration import app, make_editor

CHANGE = 'tempo_change_120_to_90'
COUNTS = dict(steady_120=47, tempo_change_120_to_90=41, silent_intro_120=38,
              sparse_irregular=0, silence=0)


@pytest.fixture
def root():
    if sys.platform != 'darwin' or not os.environ.get('CUTCAT_PULSE_FIXTURE_ROOT'):
        pytest.skip('Requires separately licensed Mac calibration fixture')
    return os.environ['CUTCAT_PULSE_FIXTURE_ROOT']


def track(root, case=CHANGE):
    f = Path(root)/(case+'.wav')
    assert f.is_file() and not f.is_symlink() and sha256(f.read_bytes()).hexdigest()==_PULSES[case]
    return probe(f)


def card(tmp, level, frames=360):
    f = tmp/f'{level}.mkv'
    frame = bytes([level])*3072 + bytes([128])*1536
    subprocess.run([ffmpeg_binary(), '-v','error','-nostdin','-f','rawvideo','-s','64x48',
                    '-pix_fmt','yuv420p','-framerate','24','-i','pipe:0','-c:v','ffv1',
                    '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
                    '-color_range','tv','-threads','1',str(f)],input=frame*frames, check=True, timeout=12)
    return probe(f)


def expected(case):
    if case==CHANGE:
        return [.65+i*.5 for i in range(23)] + [11.65+i*2/3 for i in range(1,19)]
    return [.65+i*.5 for i in range(9 if case=='silent_intro_120' else 0,47)]


def check_order(draft, ids, sound, total):
    shots = [c for c in draft.clips if draft.is_video_track(c.track)]
    bed, = [c for c in draft.clips if draft.is_audio_track(c.track)]
    assert [c.media_id for c in shots]==ids
    assert len(shots)>1 and shots[0].start==0 and shots[-1].end==draft.duration_frames==total
    assert all(c.duration>0 and not c.source_audio_enabled for c in shots)
    assert all(a.end==b.start for a,b in zip(shots,shots[1:]))
    assert bed.start==bed.source_in==0 and bed.end==bed.source_out==total
    assert bed.media_id==sound.id and not bed.muted and bed.source_audio_enabled
    assert all(m.soundtrack_clip_id==bed.id for m in draft.timeline_markers)
    points = [m.start_frame for m in draft.timeline_markers]
    assert points==sorted(set(points)) and all(0<=i<total for i in points)
    assert all(c.start in points for c in shots[1:])
    return shots, points


def roundtrip(editor, draft, tmp):
    before = editor.project.to_dict()
    original = draft.to_dict()
    f = tmp/'draft.lumen'
    draft.save(f)
    assert '_measured_sources' not in f.read_text()
    reopen = Project.load(f)
    assert reopen.to_dict()==original and editor.project.to_dict()==before
    editor.apply_movie_draft(reopen)
    after = editor.project.to_dict()
    assert len(editor._undo)==1 and not editor.can_redo
    assert editor.undo() and editor.project.to_dict()==before and not editor.can_undo
    assert editor.redo() and editor.project.to_dict()==after and not editor.can_redo
    editor.project.save(tmp/'applied.lumen')
    assert Project.load(tmp/'applied.lumen').to_dict()==after
    return reopen


def decode(tmp, draft, shots, lumas, sound, case=CHANGE):
    with closing(RenderEngine(timeout=45)) as engine:
        path = engine.render(draft,tmp/'measured.mp4')
    meta=json.loads(subprocess.check_output([
        ffprobe_binary(),'-v','error','-protocol_whitelist','file','-show_streams','-show_frames',
        '-of','json',str(path)],timeout=30))
    v,a=meta['streams']
    assert (v['codec_name'],a['codec_name'],a['sample_rate'],a['channels'])==('h264','aac','48000',2)
    total=draft.duration_frames
    clock=sample_boundary(total,draft.fps,48000)
    assert v['start_pts']==a['start_pts']==0
    assert a['duration_ts']*Fraction(a['time_base'])*48000==clock
    assert [f['pts']*Fraction(v['time_base']) for f in meta['frames'] if f['media_type']=='video']==[
        i/draft.fps for i in range(total)]
    y=np.frombuffer(_decode(path,'-map','0:v:0','-pix_fmt','yuv420p','-fps_mode','passthrough',
                            '-f','rawvideo'),np.uint8).reshape(total,4608)[:,:3072]
    for c,level in zip(shots,lumas,strict=True):
        assert np.abs(y[c.start:c.end].astype(int)-level).max()<=4
    pcm=np.frombuffer(_decode(path,'-map','0:a:0','-f','f32le'),'<f4').reshape(-1,2)
    ref=np.frombuffer(_decode(sound.path,'-map','0:a:0','-ar','48000','-ac','1','-f','f32le'),'<f4')[:clock]
    assert len(ref)==clock<=len(pcm)<clock+1024
    # AAC can alter waveform and expose codec padding. Independently compare envelopes,
    # every calibration pulse, the gaps and the final cut on the presentation clock.
    def envelope(channel):
        stride=240
        return np.sqrt(np.mean(channel[:clock//stride*stride].reshape(-1,stride)**2,axis=1))
    correlations=[]
    for channel in pcm[:clock].T:
        corr=float(np.corrcoef(envelope(ref),envelope(channel))[0,1])
        assert corr>.98
        correlations.append(corr)
        for second in expected(case):
            n=round(second*48000)
            if n+1680<=clock:
                assert np.max(np.abs(channel[n:n+1680]))>.02
                assert np.max(np.abs(channel[n-5000:n-3000]))<.002
    return dict(video_frames=total,pts_exact=True,pcm_presented=clock,pcm_decoded=len(pcm),
                envelope_correlation=correlations,sha256=sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize('case',COUNTS)
def test_pinned_source_to_detached_movie(tmp_path,root,case,record_property):
    a,b,c=[card(tmp_path,level) for level in (40,110,178)]
    sound=track(root,case)
    unused=track(root,'steady_120' if case!= 'steady_120' else 'silence')
    p=Project(fps_num=24,fps_den=1,width=64,height=48,media=[c,b,unused,a,sound],
              clips=[Clip('original',c.id,0,0,0,48)])
    editor=Editor(p)
    before=p.to_dict()
    def assemble():return quick_soundtrack(p,(a.id,b.id),sound.id,24,'keep',None,lambda v:None,rhythm=root)
    if not COUNTS[case]:
        with pytest.raises(NoReliableBeatError,match='reliable measured'):
            assemble()
        assert before==p.to_dict() and not editor.can_undo
        return
    draft=assemble()
    mr.check_draft_sources(draft)
    assert before==p.to_dict() and not editor.can_undo
    assert {m.id for m in draft.media}=={a.id,b.id,sound.id}
    shots,points=check_order(draft,[a.id,b.id],sound,576)
    assert len(points)==COUNTS[case]
    np.testing.assert_allclose(np.array(points)/24,expected(case),rtol=0,atol=.0051+.5/24)
    reopen=roundtrip(editor,draft,tmp_path)
    proof=dict(points=points,cut=shots[1].start,undo_redo=True,source=_PULSES[case])
    if case==CHANGE:
        assert '120.0 BPM' in draft.timeline_markers[0].comment and '90.0 BPM' in draft.timeline_markers[-1].comment
        proof.update(decode(tmp_path,reopen,shots,[40,110],sound))
    assert sha256(Path(sound.path).read_bytes()).hexdigest()==_PULSES[case]
    record_property('measured',json.dumps(proof))


@pytest.mark.parametrize('offset',[0,.137,-.113])
def test_fractional_selected_stream_clock(root,tmp_path,offset,record_property):
    # A second default stream contains a different pulse train. The selected
    # standalone file's first stream is the one the renderer actually uses.
    sound=track(root)
    extra=track(root,'steady_120')
    f=tmp_path/'dual.mka'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-i',sound.path,'-i',extra.path,
                    '-map','0:a:0','-map','1:a:0','-c','copy','-disposition:a:0','0',
                    '-disposition:a:1','default',str(f)],check=True,timeout=12)
    sound=probe(f)
    sound.audio_offset=offset
    project=Project(fps_num=30000,fps_den=1001,media=[sound])
    pulse,=prepare_music(project,(),(sound,),cancel=Event(),progress=lambda v:None,rhythm=root)
    info=pulse.evidence
    pts=[at for at,_ in pulse.beats]
    assert all(n<pulse.available for n in pts)
    assert info['sha256']==sha256(f.read_bytes()).hexdigest()
    assert sample_boundary(pulse.available,project.fps,48000)<=info['samples']
    assert pulse.available==project.media_frames(sound) or sample_boundary(pulse.available+1,project.fps,48000)>info['samples']
    np.testing.assert_allclose(np.array(pts)/float(project.fps),np.array(expected(CHANGE))+offset,
                               rtol=0,atol=.009+.5/float(project.fps))
    record_property('dual_stream',json.dumps(info))


def test_local_vision_plan_actual_samples_and_reviewed_events(tmp_path,root,record_property):
    a,b,c=[_movie(tmp_path/f'{i}.mkv',colors) for i,colors in enumerate(
        [('red','yellow'),('blue','cyan'),('magenta','green')])]
    sound=track(root)
    ed=Editor(Project(width=64,height=48,fps_num=30,fps_den=1,media=[c,a,b,sound]))
    original=ed.project.to_dict()
    visual=prepare_visual_movie(ed.project,(a.id,b.id),PROMPT,cancel=Event(),progress=lambda v:None,
                                music_ids=(sound.id,),rhythm=root)
    assert 'rhythm_evidence' not in json.loads(movie_tool_spec(visual.plan.prompt,'visual').context)
    tool=movie_tool_spec(visual.plan.prompt,'visual',local_rhythm=True)
    packet=json.loads(tool.context)['rhythm_evidence']
    assert packet['onset_count']==41 and packet['section_count']>=2
    assert root not in tool.context and sound.path not in tool.context and _PULSES[CHANGE] not in tool.context
    with vision_server(_select) as server:
        reply=generate_local_visual_plan(validated_local_vision(server.url,server.model),PROMPT,
                                        cancel=Event(),images=visual.images,tool=tool)
    assert len(server.requests)==2 and server.requests[1]['messages'][0]['content']==tool.context
    draft,goal=build_visual_movie_with_timing(visual,reply)
    mr.check_draft_sources(draft)
    assert ed.project.to_dict()==original and goal==180 and not draft.captions
    shots,pts=check_order(draft,[b.id,b.id,a.id,a.id],sound,goal)
    assert pts==[f for f,_ in visual.music[0].beats if f<goal]
    reopened=roundtrip(ed,draft,tmp_path)
    result=decode(tmp_path,reopened,shots,[YUV[color][0] for color in ORDER],sound)
    record_property('local_vision',json.dumps(dict(**result,details=packet,loopback=True)))


@pytest.mark.parametrize('locale',['en','zh-CN'])
def test_real_quick_movie_button(make_editor,app,root,tmp_path,locale,record_property):
    w=make_editor(shortcut_platform='macos')
    w.set_ui_language(locale,persist=False)
    a,b,c=[card(tmp_path,n) for n in (40,110,172)]
    sound=track(root)
    install_media(w,[a,b,c,sound])
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('quick'))
    for i in range(w.bin.count()):
        item=w.bin.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) in (a.id,b.id,sound.id))
    assert w._movie_media_ids()==(a.id,b.id)
    set_rhythm(w,root)
    before=w.project.to_dict()
    try:
        w.quick_movie_button.click()
        stop=time.monotonic()+25
        while (w.jobs or len(w._project_tabs.pages())<2) and time.monotonic()<stop:
            app.processEvents()
            time.sleep(.01)
        original,target=w._project_tabs.pages()
        draft=target.project
        assert original is w and w.project.to_dict()==before and w._project_tabs.tabs.currentWidget() is target
        shots,pts=check_order(draft,[a.id,b.id],sound,int(24*draft.fps))
        assert len(pts)==41
        assert all(m.id!=c.id for m in draft.media)
        record_property('live_window',json.dumps(dict(platform=app.platformName(),locale=locale,
                        cut=shots[1].start,duration=draft.duration_frames,markers=pts)))
    finally:
        for page in w._project_tabs.pages():
            page.dirty=False


@pytest.mark.parametrize('action',['draft','replace','decline','stale'])
def test_native_visual_rhythm_consent(make_editor,app,root,tmp_path,action,monkeypatch,record_property):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QCheckBox, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton
    from lumen.i18n_widgets import QDialog
    w=make_editor(shortcut_platform='macos')
    w.set_ui_language('zh-CN' if action in ('replace','decline') else 'en',persist=False)
    a,b,c=[_movie(tmp_path/f'{i}.mkv',colors) for i,colors in enumerate(
        [('red','yellow'),('blue','cyan'),('magenta','green')])]
    sound=track(root)
    install_media(w,[a,b,c,sound])
    w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('local_vision'))
    for i in range(w.bin.count()):
        item=w.bin.item(i)
        item.setSelected(item.data(Qt.ItemDataRole.UserRole) in (a.id,b.id,sound.id))
    assert w._movie_media_ids()==(a.id,b.id) and w.project.fps==30
    set_rhythm(w,root)
    before,rev=w.project.to_dict(),w.editor.revision
    host=w._project_tabs
    errors,review,seen=[],[],[]
    for method in ('warning','information'):
        monkeypatch.setattr(QMessageBox,method,lambda *args:errors.append(str(args[2])))

    def interact(d):
        try:
            seen.append(d.objectName())
            if d.objectName()=='sentenceMovieDialog':
                d.findChild(QPlainTextEdit,'sentenceMovieRequest').setPlainText(PROMPT)
                d.findChild(QLineEdit,'localVisionUrl').setText(server.url)
                d.findChild(QLineEdit,'localVisionModel').setText(server.model)
                if action=='replace':
                    d.findChild(QCheckBox,'localVisionReplace').click()
                d.findChild(QPushButton,'submitSentenceMovie').click()
                return
            assert d.objectName()=='visualMovieConsent' and not server.requests
            review.append(d.findChild(QPlainTextEdit,'movieCandidateData').toPlainText())
            packet=json.loads(review[0])['rhythm_evidence']
            assert packet['onset_count']==41 and packet['section_count']>=2
            assert root not in review[0] and str(tmp_path) not in review[0]
            confirm=d.findChild(QPushButton,'confirmVisualMovieSend')
            trust=d.findChild(QCheckBox,'localVisionTrust')
            assert trust.isVisible() and not trust.isChecked() and not confirm.isEnabled()
            if action=='decline':
                d.reject()
                return
            trust.click()
            if action=='stale':
                w.bin.clearSelection()
            assert confirm.isEnabled()
            confirm.click()
        except BaseException as exc:
            errors.append(repr(exc))
            d.reject()

    execute=QDialog.exec
    def run(d):
        QTimer.singleShot(0,d,lambda:interact(d))
        QTimer.singleShot(6500,d,d.reject)
        return execute(d)
    monkeypatch.setattr(QDialog,'exec',run)
    try:
        with vision_server(_select) as server:
            w.sentence_movie_button.click()
            stop=time.monotonic()+28
            while w.jobs and time.monotonic()<stop:
                app.processEvents()
                time.sleep(.005)
            assert not w.jobs and not errors,errors
            assert seen==['sentenceMovieDialog','visualMovieConsent'] and len(review)==1
            record_property('review',json.dumps(dict(platform=app.platformName(),action=action,
                requests=len(server.requests),evidence=json.loads(review[0])['rhythm_evidence'])))
            if action in ('decline','stale'):
                assert not server.requests and host.pages()==(w,)
                assert w.editor.revision==rev and w.project.to_dict()==before
                return
            assert len(server.requests)==2 and server.requests[1]['messages'][0]['content']==review[0]
            assert sound.path not in str(server.requests)
            draft=host.tabs.currentWidget().project
            check_order(draft,[b.id,b.id,a.id,a.id],sound,180)
            assert not draft.captions and all(clip.media_id!=c.id for clip in draft.clips)
            if action=='replace':
                assert host.pages()==(w,) and w.editor.revision==rev+1
                result=draft.to_dict()
                assert w.editor.undo() and w.project.to_dict()==before
                assert w.editor.redo() and w.project.to_dict()==result
            else:
                assert len(host.pages())==2 and w.project.to_dict()==before and w.editor.revision==rev
    finally:
        for page in host.pages():
            page.dirty=False


@pytest.mark.parametrize('offset,swap',[(0.,False),(.375,False),(-.113,True),(.375,"extract_second")])
def test_dual_real(tmp_path,root,offset,swap,record_property):
    sound=track(root)
    extra=track(root,'silent_intro_120')
    if swap:sound,extra=extra,sound
    f=tmp_path/'dual.mka'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-i',sound.path,'-i',extra.path,
                    '-map','0:a:0','-map','1:a:0','-c','copy','-disposition:a:0','0',
                    '-disposition:a:1','default',str(f)],check=True,timeout=12)
    raw=sha256(f.read_bytes()).hexdigest()
    selected=f
    if swap=="extract_second":
        # The entry point accepts the first audio stream. Verify explicit
        # extraction of track 2 into a separate, lossless soundtrack as well.
        selected=tmp_path/'chosen.wav'
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-i',str(f),
                        '-map','0:a:1','-c:a','copy',str(selected)],check=True,timeout=12)
        sound,extra=extra,sound
        original_pcm=_decode(sound.path,'-map','0:a:0','-f','f32le')
        assert original_pcm==_decode(f,'-map','0:a:1','-f','f32le')
        assert original_pcm==_decode(selected,'-map','0:a:0','-f','f32le')
    selected_digest=sha256(selected.read_bytes()).hexdigest()
    dual=probe(selected)
    assert dual.audio_offset==0
    dual.audio_offset=offset
    a,b=[card(tmp_path,n) for n in (40,110)]
    p=Project(fps_num=24000,fps_den=1001,width=64,height=48,media=[a,b,dual])
    original=p.to_dict()
    d=quick_soundtrack(p,(a.id,b.id),dual.id,23,'keep',None,lambda v:None,rhythm=root)
    assert p.to_dict()==original and sha256(f.read_bytes()).hexdigest()==raw
    reopened=roundtrip(Editor(p),d,tmp_path)
    total=int(23*p.fps)
    shots,markers=check_order(reopened,[a.id,b.id],dual,total)
    with closing(RenderEngine(timeout=40)) as eng:
        path=eng.render(reopened,tmp_path/'clock.mp4')
    meta=json.loads(subprocess.check_output([ffprobe_binary(),'-v','error','-show_streams','-of','json',str(path)],timeout=15))
    v,au=meta['streams']
    n=sample_boundary(total,p.fps,48000)
    assert int(v['nb_frames'])==total and au['start_pts']==0
    assert au['duration_ts']*Fraction(au['time_base'])*48000==n
    pcm=np.frombuffer(_decode(path,'-map','0:a:0','-ac','1','-ar','48000','-f','f32le'),'<f4')[:n]
    def envelope(x):
        return np.sqrt(np.mean(x[:n//240*240].reshape(-1,240)**2,axis=1))
    def ref(m,t):
        x=np.frombuffer(_decode(m.path,'-map','0:a:0','-ac','1','-ar','48000','-f','f32le'),'<f4')
        k=round(t*48000)
        return np.pad(x[max(0,-k):],(max(0,k),0))[:n]
    def score(m,t):
        return float(np.corrcoef(envelope(ref(m,t)),envelope(pcm))[0,1])
    report={'template':offset,'swap':swap,'markers':markers,'count':n,'target':score(sound,offset),'other':score(extra,offset),'unshifted':score(sound,0.)}
    assert sha256(f.read_bytes()).hexdigest()==raw
    record_property('dual_decoded',json.dumps(report))
    from lumen.audio_export import export_project_audio
    from lumen.audio_analysis import analyze_audio
    wav=export_project_audio(reopened,tmp_path/'clock.wav')
    actual=np.frombuffer(_decode(wav,'-map','0:a:0','-ac','1','-ar','48000','-f','f32le'),'<f4')
    assert len(actual)==n
    np.testing.assert_allclose(envelope(actual),envelope(ref(sound,offset)),rtol=.002,atol=.00006)
    assert analyze_audio(reopened).sample_count==n
    assert sha256(f.read_bytes()).hexdigest()==raw
    assert sha256(selected.read_bytes()).hexdigest()==selected_digest
    assert report['target']>.98 and report['other']<.88,report
    for frame in markers:
        i=round(frame*48000/p.fps)
        assert np.max(np.abs(pcm[max(0,i-1720):i+1720]))>.02

@pytest.mark.parametrize('phase',[1,2])
def test_section_ab(phase,record_property):
    from lumen.movie_music import MusicPulse, fit_music
    hits=tuple((i,1.) for i in range(15,720,15))
    sections=[(0,240,'steady',.25,.95),(240,480,'steady',.25,.95),(480,720,'steady',.25,.95)]
    sections[phase]=(phase*240,(phase+1)*240,'high',.9,.95)
    p=MusicPulse(120,.95,hits,720,None,(),dict(sections=tuple(sections)))
    lengths=fit_music((p,),[220]*12,720,30)[1]
    points=np.cumsum(lengths).tolist()[:-1]
    counts=[sum(i*240<=pt<(i+1)*240 for pt in points) for i in range(3)]
    record_property('section',json.dumps(dict(phase=phase,points=points,counts=counts)))
    assert all(counts[phase]>n for i,n in enumerate(counts) if phase!=i)
    assert all(pt in {k for k,_ in hits} for pt in points)
    assert sum(lengths)==720 and all(9<=v<=220 for v in lengths)
    low=MusicPulse(120,.95,hits,720,None,(),dict(sections=[(*s[:4],.4) for s in sections]))
    assert fit_music((low,),[220]*12,720,30)[1]==(60,)*12


def test_same_visual_request_moves_cuts_with_section_only(tmp_path,root,record_property):
    """Replace only the section annotation on a single measured, reviewed plan."""
    from dataclasses import replace
    levels=[40,70,100,130,160,190]
    cards=[card(tmp_path,y,frames=240) for y in levels]
    sound=track(root,'steady_120')
    editor=Editor(Project(width=64,height=48,fps_num=30,fps_den=1,media=[*cards,sound]))
    before=editor.project.to_dict()
    request='  按顺序做24秒情绪漫剪，按选中的配乐卡点，关闭视频原声。  '
    prepared=prepare_visual_movie(editor.project,tuple(m.id for m in cards),request,cancel=Event(),
        progress=lambda v:None,music_ids=(sound.id,),rhythm=root)
    assert len(prepared.plan.candidates)==12
    reply=json.dumps(dict(segments=list(range(1,13)),seconds=24,orientation='keep',captions=False))
    pulse,=prepared.music
    assert len(pulse.beats)==47
    reports=[]
    for phase in [1,2]:
        sections=tuple((i*240,(i+1)*240,'high' if i==phase else 'steady',
                        .9 if i==phase else .25,.95) for i in range(3))
        variant=replace(pulse,evidence=dict(pulse.evidence,sections=sections))
        current=replace(prepared,music=(variant,))
        assert variant.beats==pulse.beats and current.plan is prepared.plan
        draft,goal=build_visual_movie_with_timing(current,reply)
        mr.check_draft_sources(draft)
        assert goal==720 and editor.project.to_dict()==before
        folder=tmp_path/str(phase)
        folder.mkdir()
        reopened=roundtrip(Editor(editor.project),draft,folder)
        shots,markers=check_order(reopened,[m.id for m in cards for _ in range(2)],sound,720)
        assert markers==[at for at,_ in pulse.beats]
        cuts=[c.start for c in shots[1:]]
        density=[sum(i*240<=v<(i+1)*240 for v in cuts) for i in range(3)]
        result=decode(folder,reopened,shots,[y for y in levels for _ in range(2)],sound,'steady_120')
        reports.append(dict(phase=phase,cuts=cuts,density=density,decode=result))
    record_property('section_plan_ab',json.dumps(reports))
    for i,row in enumerate(reports):
        counts=row['density']
        assert counts[i+1]>max(counts[0],counts[2-i]),reports
        assert counts[i+1]>reports[1-i]['density'][i+1]
    assert editor.project.to_dict()==before


def test_shifted_audio_replaced_by_same_length_av_refuses_export(tmp_path,root):
    from lumen.audio_export import export_project_audio
    from lumen.render import RenderError
    screen=card(tmp_path,80,frames=576)
    path=tmp_path/'selected.mkv'
    args=[ffmpeg_binary(),'-v','error','-nostdin','-i',track(root).path]
    subprocess.run([*args,'-map','0:a:0','-c','copy',str(path)],check=True,timeout=10)
    item=probe(path)
    assert item.has_audio and not item.has_video
    item.audio_offset=.375
    p=Project(width=64,height=48,fps_num=24,fps_den=1,media=[screen,item])
    p.clips=[Clip('v',screen.id,p.video_tracks[0],0,0,144),
             Clip('a',item.id,p.audio_tracks[0],0,0,144)]
    p.validate()
    original=p.to_dict()
    new=tmp_path/'replacement.mkv'
    subprocess.run([*args,'-i',screen.path,'-map','1:v:0','-map','0:a:0','-c','copy',str(new)],
                   check=True,timeout=10)
    new.replace(path)
    fresh=probe(path)
    assert fresh.has_audio and fresh.has_video and fresh.duration==item.duration
    with pytest.raises(ValueError,match='selected track changed'):
        mr.measured_profile(p,(item,),root,Event(),lambda v:None)
    with pytest.raises(ValueError,match='recorded stream types'):
        export_project_audio(p,tmp_path/'rejected.wav')
    with closing(RenderEngine(timeout=30)) as engine:
        with pytest.raises(RenderError,match='recorded stream types'):
            engine.render(p,tmp_path/'rejected.mp4')
    assert not (tmp_path/'rejected.mp4').exists() and not (tmp_path/'rejected.wav').exists()
    assert p.to_dict()==original


@pytest.mark.parametrize('choice',['cancel','keep'])
def test_shifted_relink_retains_user_offset_and_explicit_review(tmp_path,root,app,make_editor,monkeypatch,choice):
    from PySide6.QtWidgets import QFileDialog,QMessageBox
    original=tmp_path/'selected.wav'
    original.write_bytes(Path(track(root,'steady_120').path).read_bytes())
    replacement=tmp_path/'moved.wav'
    item=probe(original)
    item.audio_offset=.375
    w=make_editor()
    w.project.media.append(item)
    clip=Clip('bed',item.id,w.project.audio_tracks[0],0,0,144)
    w.project.clips.append(clip)
    w.editor.add_beat_markers([31,46,61],120,soundtrack_clip_id=clip.id)
    w.refresh()
    before=w.project.to_dict()
    warnings=[]
    seen=[]
    original.rename(replacement)
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(replacement),''))
    monkeypatch.setattr(QMessageBox,'warning',lambda *a:warnings.append(a[-1]))
    monkeypatch.setattr(w,'_relink_detected_beats_choice',lambda *a:seen.append(a) or choice)
    w.relink_dialog()
    assert not warnings and len(seen)==1
    if choice=='keep':
        before['media'][0]['path']=str(replacement)
    assert w.project.to_dict()==before
    assert w.project.media[0].audio_offset==.375
    w.dirty=False

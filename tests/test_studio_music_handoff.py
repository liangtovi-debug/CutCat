"""Native playback and encoded boundary checks for 10-second music-backed edits."""
from array import array
from copy import deepcopy
from pathlib import Path
import os
import subprocess
from threading import Event
import time
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen import range_preview as rendered, source_playback as backend, ui_quick_monitor
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, Editor, Project
from lumen.ui import MainWindow


def make_project(directory):
    source, song = (directory / x for x in ('video.mp4', 'music.wav'))
    base = [ffmpeg_binary(), '-v', 'error', '-nostdin']
    for args in (
      ['-f','lavfi','-i','testsrc2=size=160x96:rate=30', '-frames:v','300','-c:v','libx264',
       '-threads','1','-pix_fmt','yuv420p','-vf',
       'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-color_range','tv','-colorspace','bt709',
       '-color_trc','bt709','-color_primaries','bt709',str(source)],
      ['-f','lavfi','-i','sine=frequency=430:sample_rate=48000:duration=10',str(song)]):
        subprocess.run([*base,*args],check=True,timeout=20)
    v,a = probe(source), probe(song)
    p=Project(width=160,height=96,media=[v,a],
        clips=[Clip('v',v.id,0,0,0,300),Clip('a',a.id,2,0,0,300)])
    p.validate()
    return p

def assert_encoded(snapshot, count):
    video = subprocess.check_output([ffmpeg_binary(),'-v','error','-i',str(snapshot.path),'-an',
                                    '-pix_fmt','yuv420p','-f','rawvideo','pipe:1'],timeout=20)
    assert len(video)==count*160*96*3//2
    sample_count = count*1600
    pcm = array('h')
    pcm.frombytes(subprocess.check_output([ffmpeg_binary(),'-v','error','-i',str(snapshot.path),
        '-vn','-af',f'atrim=end_sample={sample_count}','-ac','1','-f','s16le','pipe:1'],timeout=20))
    assert len(pcm)==sample_count
    steady=pcm[9600:33600]
    assert max(steady)>1000
    assert abs(sum(a<=0<b for a,b in zip(steady,steady[1:]))-215)<=2


def test_handoff_uses_known_music_and_preserves_both_outputs(tmp_path):
    p=make_project(tmp_path)
    first=backend.capture_music_proxy_playback(p,0,240)
    assert backend.verify_source_playback(first,p)
    assert backend.quick_bounds(p,240)==(0,0)
    q=[]
    ended,decode=ui_quick_monitor.QuickMonitor._ended,ui_quick_monitor._decode
    monitor=SimpleNamespace(current=first,detached=p,local=False,_settle_frame=None,
        ahead=None,next_bounds=None,_retire_current=lambda **kw:q.append(kw),
        _queue=lambda kind,arg:q.append((kind,arg)),
        window=SimpleNamespace(preview_label=SimpleNamespace(setText=lambda text:q.append(text))))
    ended(monitor)
    assert q==[{'keep_picture':True},'Preparing next quick preview segment…',
               ('music_next',(first,(240,300)))]
    second=decode(p,*q[-1],Event())
    assert backend.verify_source_playback(second,p)
    for snap,count in ((first,240),(second,60)):
        assert_encoded(snap,count)
    assert backend.music_proxy_handoff_bounds(p,second)==(0,0)


@pytest.mark.parametrize('change',['caption','music-gain','master-gain','new-source','gap'])
def test_conservative_handoff_refuses_unsupported_next_window(tmp_path,change):
    p=make_project(tmp_path)
    first=backend.capture_music_proxy_playback(p,0,240)
    if change=='caption':
        p.captions.append(Caption('later',240,20,'Edited'))
    elif change=='music-gain':
        p.clips[1].gain_db=-3
    elif change=='master-gain':
        p.master_gain_db=-2
    elif change=='new-source':
        m=deepcopy(p.media[0]); m.id='replacement';m.path=str(tmp_path/'later.mp4')
        Path(m.path).write_bytes(Path(p.media[0].path).read_bytes())
        p.media.append(m)
        p.clips[0]=Clip('c1',p.media[0].id,0,0,0,240)
        p.clips.append(Clip('c2',m.id,0,240,15,60))
    else:
        p.clips[0].duration=240
    assert backend.music_proxy_handoff_bounds(p,first)==(0,0)


def test_replaced_cache_output_does_not_get_new_identity(tmp_path):
    p=make_project(tmp_path)
    first=backend.capture_music_proxy_playback(p,0,240)
    decode=ui_quick_monitor._decode
    first.path.write_bytes(b'changed')
    assert not backend.verify_source_playback(first,p)
    with pytest.raises(rendered.RangePreviewError,match='source changed'):
        decode(p,'music_next',(first,(240,300)),Event())
    with pytest.raises(rendered.RangePreviewError, match='source changed'):
        backend.capture_music_proxy_playback(p, 0, 240)
    rebuilt=backend.capture_music_proxy_playback(p,0,240)
    assert rebuilt.path!=first.path
    assert backend.verify_source_playback(rebuilt,p)


def test_changed_music_file_is_rejected_before_next_segment(tmp_path):
    p=make_project(tmp_path)
    first=backend.capture_music_proxy_playback(p,0,240)
    decode=ui_quick_monitor._decode
    with Path(p.media[1].path).open('ab') as f: f.write(b'changed')
    assert not backend.verify_source_playback(first,p)
    with pytest.raises(rendered.RangePreviewError,match='source changed'):
        decode(p,'music_next',(first,(240,300)),Event())



def test_native_one_play_across_music_boundary(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = MainWindow(workspace_settings=QSettings(str(tmp_path/'workspace.ini'),QSettings.Format.IniFormat),
                   shortcut_settings=QSettings(str(tmp_path/'shortcuts.ini'),QSettings.Format.IniFormat),
                   ui_language='en', sound_library_root=tmp_path/'sounds', recovery_root=tmp_path/'recovery')
    w.audio.setMuted(True)
    w.show()
    project=make_project(tmp_path)
    sources={Path(m.path):Path(m.path).read_bytes() for m in project.media}
    w.editor=Editor(project)
    w.refresh()
    w.select_clip('v')
    seen, plays=[], []
    monitor=w.quick_monitor
    actual_play,actual_frame=monitor._play,w.video.set_proxy
    def play(snapshot):
        plays.append((snapshot,w.video.proxy_frame))
        return actual_play(snapshot)
    def frame(image,at,**kw):
        if monitor.current is not None: seen.append(at)
        return actual_frame(image,at,**kw)
    monkeypatch.setattr(monitor,'_play',play)
    monkeypatch.setattr(w.video,'set_proxy',frame)
    try:
        assert monitor.play_plan(0)==('proxy_first',(0,240))
        w.play_button.click()
        limit=time.monotonic()+25
        while time.monotonic()<limit:
            app.processEvents()
            if not monitor.active and monitor.pending is None and monitor.work is None:
                break
            time.sleep(.007)
        assert len(plays)==2, w.preview_label.text()
        assert plays[1][1] == 239 and 239 in seen and 240 in seen
        assert seen == sorted(set(seen))
        assert monitor.last_frame==w.timeline.playhead==299
        assert not monitor.active and w.project==project and not w.editor.can_undo
        assert all(backend.verify_source_playback(p, project) for p,_ in plays)
        assert all(path.read_bytes()==data for path,data in sources.items())
    finally:
        monitor.stop()
        w.dirty=False
        w.close()
        w.deleteLater()
        app.processEvents()



def test_missing_or_stale_tags_are_not_declared_rec709(tmp_path):
    p = make_project(tmp_path)
    path = Path(p.media[0].path)
    p.media[0].color_primaries = 'unknown'
    assert backend.music_proxy_bounds(p, 0) == (0, 0)
    p.media[0].color_primaries = 'bt709'
    replacement = tmp_path / 'unknown.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                    'testsrc2=size=160x96:rate=30', '-frames:v', '300', '-c:v', 'libx264',
                    '-threads', '1', '-pix_fmt', 'yuv420p', str(replacement)], check=True, timeout=20)
    replacement.replace(path)
    assert backend.music_proxy_bounds(p, 0) == (0, 240)
    with pytest.raises(backend.MusicProxyColorUnavailable, match='explicitly tagged'):
        backend.capture_music_proxy_playback(p, 0, 240)

def _planning_monitor(project):
    # Exercise the real play_plan -> _local_bounds dispatch without opening
    # a UI or allocating a playback worker.
    monitor = ui_quick_monitor.QuickMonitor.__new__(ui_quick_monitor.QuickMonitor)
    monitor.enabled = lambda: True
    monitor.next_cue = None
    monitor.window = SimpleNamespace(project=project, preview_mode='graded')
    return monitor


@pytest.mark.parametrize(
    "case, expected",
    [
        ("off", ("proxy_first", (0, 240))),
        ("zero", ("proxy_first", (0, 240))),
        ("active", ("local", (0, 120))),
        ("outside", ("proxy_first", (0, 240))),
    ],
)
def test_music_first_preview_does_not_bypass_restoration(tmp_path, case, expected):
    from lumen.restoration_settings import RestorationSettings

    project = make_project(tmp_path)
    settings = RestorationSettings(enabled=case != "off", sharpen=0 if case == "zero" else 1)
    first = project.clips[0]
    if case == "outside":
        first.duration = 240
        project.clips.append(Clip("later", first.media_id, first.track, 240, 240, 60,
                                  restoration=settings))
    else:
        first.restoration = settings
    project.validate()
    assert _planning_monitor(project).play_plan(0) == expected
    if case == "active":
        with pytest.raises(rendered.RangePreviewError, match="restoration"):
            backend.capture_music_proxy_playback(project, 0, 240)


def test_rendered_music_picture_retains_restoration_and_audio(tmp_path):
    from lumen.restoration_settings import RestorationSettings

    project = make_project(tmp_path)
    clean = rendered.capture_range_preview(project, 0, 30)
    try:
        project.clips[0].restoration = RestorationSettings(enabled=True, sharpen=1)
        restored = rendered.capture_range_preview(project, 0, 30)
        try:
            assert restored.work.composite_frames == 30 and restored.work.mixed_samples == 48000
            assert_encoded(restored, 30)

            def video_bytes(snap):
                return subprocess.check_output(
                    [ffmpeg_binary(), "-v", "error", "-i", str(snap.path), "-an",
                     "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"], timeout=20)

            assert video_bytes(restored) != video_bytes(clean)
        finally:
            restored.close()
    finally:
        clean.close()


@pytest.mark.parametrize("edit", ["grade", "caption", "layer", "music_gain", "master_gain", "music_preset"])
def test_music_first_preview_routes_processed_windows_to_compositor(tmp_path, edit):
    from dataclasses import replace
    p = make_project(tmp_path)
    if edit == "grade":
        p.clips[0].grade = replace(p.clips[0].grade, exposure=-1.0)
    elif edit == "caption":
        p.captions.append(Caption("title", 20, 40, "Caption"))
    elif edit == "layer":
        p.clips.append(Clip("upper", p.media[0].id, 1, 20, 0, 40))
    elif edit == "music_gain":
        p.clips[1].gain_db = -6.0
    elif edit == "music_preset":
        p.clips[1].audio_preset = 'robot'
    else:
        p.master_gain_db = -6.0
    p.validate()
    assert _planning_monitor(p).play_plan(0) == ("local", (0, 120))
    with pytest.raises(rendered.RangePreviewError, match="processed"):
        backend.capture_music_proxy_playback(p, 0, 240)


def test_grade_and_music_survive_actual_viewer_playback(tmp_path, monkeypatch):
    from dataclasses import replace
    app = QApplication.instance() or QApplication([])
    p = make_project(tmp_path)
    for c in p.clips:
        c.duration = 60
    p.validate()
    p.clips[0].grade = replace(p.clips[0].grade, exposure=-1.0)
    p.validate()
    w = MainWindow(workspace_settings=QSettings(str(tmp_path / "workspace.ini"), QSettings.Format.IniFormat),
                   shortcut_settings=QSettings(str(tmp_path / "shortcuts.ini"), QSettings.Format.IniFormat),
                   ui_language="en", sound_library_root=tmp_path / "sounds",
                   recovery_root=tmp_path / "recovery", initial_project=p)
    w.audio.setMuted(True)
    w.show()
    w.select_clip("v")
    monitor = w.quick_monitor
    seen = []
    original_play = monitor._play

    def luma(path):
        raw = subprocess.check_output([ffmpeg_binary(), "-v", "error", "-i", str(path),
                                       "-frames:v", "1", "-an", "-pix_fmt", "yuv420p",
                                       "-f", "rawvideo", "pipe:1"], timeout=20)
        assert len(raw) == 160 * 96 * 3 // 2
        return sum(raw[:160 * 96]) / (160 * 96)

    def observe(snapshot):
        assert monitor.local
        assert (snapshot.identity.start_frame, snapshot.identity.end_frame) == (0, 60)
        assert_encoded(snapshot, 60)
        assert luma(snapshot.path) < 0.8 * luma(p.media[0].path)
        seen.append(snapshot.identity)
        return original_play(snapshot)

    monkeypatch.setattr(monitor, "_play", observe)
    original = p.to_dict()
    try:
        assert monitor.play_plan(0) == ("local", (0, 60))
        w.play_button.click()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            app.processEvents()
            if not monitor.active and monitor.work is None and monitor.pending is None:
                break
            time.sleep(.005)
        assert len(seen) == 1, w.preview_label.text()
        assert monitor.last_frame == w.timeline.playhead == 59, w.preview_label.text()
        assert w.project.to_dict() == original and not w.editor.can_undo
    finally:
        monitor.stop()
        w.dirty = False
        w.close()
        w.deleteLater()
        app.processEvents()


def test_proxy_admission_keeps_disabled_grade_and_edits_at_exclusive_end(tmp_path):
    from dataclasses import replace
    p = make_project(tmp_path)
    p.clips[0].grade = replace(p.clips[0].grade, enabled=False, exposure=-1.0)
    p.captions.append(Caption("later", 240, 20, "Starts after this window"))
    p.validate()
    assert backend.music_proxy_bounds(p, 0) == (0, 240)
    first = backend.capture_music_proxy_playback(p, 0, 240)
    assert backend.verify_source_playback(first, p)
    assert backend.music_proxy_bounds(p, 240) == (0, 0)

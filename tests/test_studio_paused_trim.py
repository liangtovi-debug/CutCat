"""Windows-native Qt/FFmpeg paused monitor regressions at a snapped edit."""
import subprocess
from threading import Event
from time import monotonic, sleep

import pytest
from PySide6.QtMultimedia import QMediaPlayer

from lumen import ui_quick_monitor as quick
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Grade
from test_studio_playback_integration import app, make_editor
from test_studio_tab_history import history, switch
from test_studio_trim_marker_snap import drag_edge


def pump(app, predicate, description, timeout=7.0):
    end = monotonic() + timeout
    while monotonic() < end:
        app.processEvents()
        if predicate():
            return
        sleep(.01)
    pytest.fail(description)


def pixel(image):
    c = image.pixelColor(image.width()//2,image.height()//2)
    values = c.getRgb()[:3]
    order = sorted(range(3),key=lambda i: values[i],reverse=True)
    return 'RGB'[order[0]] if values[order[0]]-values[order[1]]>65 else values


def expect(app, page, frame, color):
    def shown():
        image = page.video.proxy_image
        return page.video.proxy_frame == frame and not image.isNull() and pixel(image)==color
    pump(app,shown,f'Failed to show paused {color} at {frame}')
    assert page.timeline.playhead==frame
    assert not page.quick_monitor.active and page.quick_monitor.player is None
    assert page.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState


def populate(page, directory, colors):
    directory.mkdir()
    p=page.project
    p.width,p.height,p.fps_num,p.fps_den=96,64,30,1
    for clr in colors:
        path=directory/(clr+'.mp4')
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-f','lavfi','-i',
                        f'color={clr}:s=96x64:r=30:d=5','-c:v','libx264','-threads:v','1',
                        '-pix_fmt','yuv420p',str(path)],check=True,timeout=15)
        p.media.append(probe(path))
    p.clips.append(Clip('base',p.media[0].id,p.video_tracks[0],0,0,120))
    if len(colors)==2:
        p.clips.append(Clip('v',p.media[1].id,p.video_tracks[1],20,0,80,grade=Grade(exposure=-.12)))
        page.editor.add_timeline_marker('Beat',97)
    p.validate()
    page.refresh()


def test_marker_trim_refreshes_paused_pixels_without_manual_seek(app,make_editor,tmp_path):
    page=make_editor()
    populate(page,tmp_path/'main',['blue','red'])
    page.seek_frame(98)
    expect(app,page,98,'R')
    assert drag_edge(page,'right',-4)==-3
    assert next(c for c in page.project.clips if c.id=='v').end==97
    expect(app,page,98,'B')
    history(page,app,page.shortcuts.profile)
    expect(app,page,98,'R')
    history(page,app,page.shortcuts.profile,redo=True)
    expect(app,page,98,'B')


@pytest.mark.parametrize('switch_tabs',[False,True])
def test_obsolete_real_decode_cannot_flash_after_trim_history(app,make_editor,tmp_path,
                                                         monkeypatch,request,switch_tabs):
    page=make_editor()
    host=page._project_tabs
    populate(page,tmp_path/'main',['blue','red'])
    played=[]
    monkeypatch.setattr(QMediaPlayer,'play',lambda p: played.append(p))
    started, release = Event(), Event()
    request.addfinalizer(release.set)
    old_decode = quick._decode
    red_id = page.project.media[1].id

    def decode(project,kind,argument,cancel):
        data=old_decode(project,kind,argument,cancel)
        # Composite previews carry (frame, bypass) and may skip the scrub
        # stage entirely on a small project. Hold the first real old picture.
        frame = argument[0] if isinstance(argument, tuple) else argument
        if (kind in ('scrub','still','crisp_still') and frame==98 and not started.is_set()
                and any(c.media_id==red_id and c.end==100 for c in project.clips)):
            started.set()
            release.wait(12)
        return data

    monkeypatch.setattr(quick,'_decode',decode)
    page.seek_frame(98)
    pump(app,started.is_set,'No old frame decoded before edit')
    outdated=page.quick_monitor.work
    assert outdated is not None and not outdated.future.done()
    prior_generation=page.quick_monitor.generation
    shown=[]
    real_set_proxy=page.video.set_proxy

    def observe(img,frame,**kwargs):
        if frame == 98:
            shown.append(pixel(img))
        return real_set_proxy(img,frame,**kwargs)

    monkeypatch.setattr(page.video,'set_proxy',observe)
    assert drag_edge(page,'right',-4)==-3
    history(page,app,page.shortcuts.profile)
    history(page,app,page.shortcuts.profile,redo=True)
    assert next(c for c in page.project.clips if c.id=='v').end==97
    assert outdated.cancel.is_set() and page.quick_monitor.generation>prior_generation
    # A synchronous cache hit during Undo is valid. Only monitor deliveries
    # after the final Redo, and after the deliberately delayed worker returns.
    shown.clear()

    if switch_tabs:
        other=type(page)(ui_language='en',workspace_settings=page.workspace_settings,
            shortcut_settings=page.workspace_settings,shortcut_platform='windows',
            recovery_root=tmp_path/'other-recovery')
        request.addfinalizer(lambda: setattr(other,'dirty',False))
        populate(other,tmp_path/'other',['lime'])
        before = other.project.to_dict()
        host.add_draft(other)
        other.seek_frame(31)
        expect(app,other,31,'G')
        release.set()
        pump(app,lambda: outdated.future.done() and page.quick_monitor.work is not outdated,
             'Obsolete decode was not drained')
        expect(app,other,31,'G')
        assert other.project.to_dict()==before
        assert not shown
        switch(page,app)
    else:
        release.set()

    expect(app,page,98,'B')
    assert shown and set(shown)=={'B'}
    assert not played

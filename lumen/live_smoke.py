"""Opt-in hardware check using the package's own synthetic media only."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, sleep

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from .beauty import BeautySettings
from .clip_composite import ClipComposite
from .clip_mask import ClipMask
from .model import Caption, CaptionStyle, Clip, ClipEffect, Editor, Grade, Project
from .timing import sample_boundary


def verify_live(folder, media, *, require_dml=False):
    """Exercise one real audio output, the worker and the monitor for >4 s."""
    import os
    from .ui import MainWindow
    require_reader=os.environ.get('CUTCAT_REQUIRE_ORIGINAL_READER','')
    if require_reader not in ('','pyav','ffmpeg','qtav'):
        raise ValueError('Unknown original reader')
    app = QApplication.instance()
    if not app or app.platformName()!='windows':
        raise RuntimeError('Windows native playback validation requires the Windows Qt platform.')
    settings = QSettings(str(Path(folder)/'monitor.ini'),QSettings.Format.IniFormat)
    settings.setValue('updates/check_on_start',False)
    if require_reader:
        settings.setValue('monitor/liveQuality','native')
    window = MainWindow(ui_language='en',workspace_settings=settings,shortcut_settings=settings,
                        recovery_root=Path(folder)/'recovery')
    window.audio.setMuted(True)
    monitor = window.quick_monitor
    try:
        p = Project(width=320,height=180,fps_num=24,media=[media],
                    caption_style=CaptionStyle(font_family='Arial',font_size=16,margin_bottom=20))
        for index in range(6):
            p.clips += [
                Clip('bg'+str(index),media.id,0,20*index,0,20,
                     grade=Grade(contrast=1.08,saturation=1.13)),
                Clip('fg'+str(index),media.id,1,20*index,1,20,muted=True,
                     beauty=BeautySettings(enabled=True,whiten=.2),
                     effects=[ClipEffect('cut'+str(index),'portrait_cutout',.65)],
                     mask=ClipMask(shape='ellipse',feather=.12),
                     composite=ClipComposite(True,.8))]
        p.captions = [Caption('subtitle',8,100,'CutCat Studio')]
        editor = Editor(p)
        editor.add_effect_clip([ClipEffect('film','sepia_tone',.5)],start=16,duration=88)
        window.editor = editor
        window.refresh()
        monitor.stop()
        before = p.to_dict()
        original = window.video.set_proxy
        history = []
        sinks = set()
        def observe(image,frame,**kwargs):
            if monitor.live is not None and kwargs.get('live'):
                sinks.add(id(monitor.live.sink))
                history.append((frame,perf_counter()))
            return original(image,frame,**kwargs)
        window.video.set_proxy = observe
        monitor.toggle()
        until=perf_counter()+60
        while monitor.active and perf_counter()<until:
            app.processEvents()
            if monitor.live_stats and monitor.live_stats.error:
                break
            sleep(.002)
        stats = monitor.live_stats
        if (not stats or monitor.active or stats.error or not history or len(sinks)!=1
                or stats.samples!=sample_boundary(120,p.fps) or p.to_dict()!=before
                or history[0][0]!=0 or history[-1][0]!=119
                or any(a[0]>=b[0] for a,b in zip(history,history[1:]))
                or not monitor.scrub_gpu.renderer or stats.frames+stats.skipped!=120):
            raise RuntimeError(f'Continuous hardware playback failed: {stats!r}')
        if require_reader and (stats.reader!=require_reader or not stats.decoder
                               or stats.canvas!=(320,180) or stats.proxy_count):
            raise RuntimeError(f'Original decoder not exercised: {stats!r}')
        if require_dml and stats.matte_provider!='DmlExecutionProvider':
            raise RuntimeError('DirectML was requested but not selected.')
        return dict(**asdict(stats),renderer=monitor.scrub_gpu.renderer,
                    device_count=len(sinks),source_mutated=False,muted=True)
    finally:
        monitor.stop()
        window.dirty=False
        window.close()
        monitor.pool.shutdown(wait=True)
        app.processEvents()

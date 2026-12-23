"""Exercise a two-track UHD timeline on a Windows workstation using local media.

Pass a project containing 29.97 fps UHD originals. Only aggregate timings and
frame indices are saved. Uses a hidden real Qt monitor and muted QAudioSink.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from time import perf_counter, sleep
import traceback
from unittest.mock import patch

from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtWidgets import QApplication

from lumen.clip_composite import ClipComposite
from lumen.clip_mask import ClipMask
from lumen.clip_motion import ClipMotionKeyframe as Key
from lumen.gpu_layers import _GL
from lumen.gpu_picture import NativePicture
from lumen.live_stream import Stream
from lumen.uhd_reader import UHDReader
from lumen.ui_live_playback import LiveOutput
from lumen.model import Clip, Project, Editor
from lumen.timing import sample_boundary
from lumen.ui import MainWindow
from scripts.qt_test_cleanup import cleanup_test_windows


def project_for(source, double, limit, grade, sixty=False):
    media = [m for m in source.media if sorted((m.width,m.height)) == [2160,3840]
             and (m.fps_num,m.fps_den) == (30000,1001)]
    assert len(media) >= 2
    source_rate = Project(fps_num=30000, fps_den=1001)
    project = Project(width=2160, height=3840, fps_num=60 if sixty else (60000 if double else 30000),
                      fps_den=1 if sixty else 1001, media=media)
    half = len(media) // 2
    for track, items in enumerate((media, media[half:]+media[:half])):
        cursor = 0
        for i, m in enumerate(items):
            duration = project.media_frames(m) if sixty else source_rate.media_frames(m) * (2 if double else 1)
            if limit:
                duration = min(duration, limit-cursor)
            if duration <= 0:
                break
            clip = Clip(f'v{track}_{i}',m.id,track,cursor,0,duration)
            if track:
                clip.muted = True
                clip.composite = ClipComposite(True,.84)
                clip.mask = ClipMask(shape='rectangle',width=.94,height=.95,feather=.05)
                clip.motion_keyframes = [Key(0,-460,-660,.48,.83)]
                if duration > 1:
                    clip.motion_keyframes.append(Key(duration-1,460,580,.56,.88))
            elif grade:
                from copy import deepcopy
                from lumen.color_look_presets import COLOR_LOOK_PRESETS
                from lumen.model import Grade
                clip.grade = Grade(**deepcopy(COLOR_LOOK_PRESETS['warm_sunset']))
            project.clips.append(clip)
            cursor += duration
    project.validate()
    return project


class PaintAudit(QObject):
    def __init__(self):
        super().__init__()
        self.receipts = {}

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Paint and obj.proxy_is_live:
            self.receipts.setdefault(obj.proxy_frame,perf_counter())
        return False


def measure(app,w,p,args):
    audit = PaintAudit()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
    w.resize(1366,768)
    w.set_workspace_mode('professional',persist=False)
    w.show()
    w.audio.setMuted(True)
    w.editor = Editor(p)
    w.refresh()
    for _ in range(8):
        app.processEvents()
    w.video.installEventFilter(audit)
    assert w.video.isVisible() and w.scopes.isVisible()
    q = w.quick_monitor
    q.stop()
    if args.start:
        if not 0<=args.start<p.duration_frames:
            raise ValueError('Invalid start frame')
        w.display_playhead(args.start)
        app.processEvents()
    if args.full:
        w.video.set_view_zoom(2.)
        assert w.video.is_zoomed()
    w.workspace_settings.setValue('monitor/liveQuality','native')
    w.workspace_settings.setValue('monitor/originalDecoder',args.decoder)
    w.workspace_settings.setValue('monitor/portraitMaskSize',str(args.matte_edge))
    duration = p.duration_frames
    fps = float(p.fps)
    print('run',len(p.media),len(p.clips),duration,p.fps,q.play_plan(args.start),flush=True)
    original, draw = Stream._produce, _GL.render
    spans = {}
    def time_call(fn, name):
        costs = spans.setdefault(name,[])
        def measured(*a,**kw):
            t = perf_counter()
            try:
                return fn(*a,**kw)
            finally:
                costs.append(perf_counter()-t)
        return measured
    for owner, method in ((w.video,'repaint'),(w,'display_playhead'),(q,'_push_scope_image')):
        setattr(owner, method, time_call(getattr(owner,method),method))
    streams, draws, submissions = [], [], []
    formats, sizes, hashes = set(), set(), set()
    transfer_mode = set()
    base_reuses = []
    async_transfers = []
    send=Stream._send
    def before_delivery(stream,packet):
        if stream.produced%30==0 or packet.frame==stream.end-1:
            hashes.add(hash(packet.pixels[::32,::32].tobytes()))
        return send(stream,packet)
    def traced(stream):
        streams.append(stream)
        try:
            return original(stream)
        except Exception:
            traceback.print_exc()
            raise
    def measured(device,batch,**kwargs):
        t = perf_counter()
        img = draw(device,batch,**kwargs)
        if kwargs.get('canvas') == (2160,3840) and not kwargs.get('analysis'):
            if args.effects:
                assert len(batch[0])==9 and batch[0][8]
            if args.portrait:
                assert len(batch[-1])==8 and batch[-1][-1].shape[2]==4
            assert len(batch) == 2 and all(isinstance(x[0],NativePicture) for x in batch)
            transfer_mode.add(device.native_transfers)
            base_reuses.append(device.base_reuses)
            for x in batch:
                pic = x[0]
                assert pic.width*pic.height == 3840*2160
                formats.add((pic.width,pic.height,pic.format,pic.transfer))
            sizes.add((device.fbo.width(),device.fbo.height(),img.shape[1],img.shape[0]))
            draws.append(perf_counter()-t)
            async_transfers.append(device.pack.count if device.pack else 0)
        return img
    present = w.video.set_proxy
    def submitted(img,frame,**kwargs):
        if frame is not None and q.live is not None:
            submissions.append((frame,perf_counter()-start,q.live.clock))
        return present(img,frame,**kwargs)
    w.video.set_proxy = submitted
    from lumen import live_portrait
    stage = live_portrait.PortraitStage
    with (patch.object(Stream,'_produce',traced), patch.object(_GL,'render',measured),
          patch.object(stage,'_infer',time_call(stage._infer,'matte')),
          patch.object(stage,'_motion',time_call(stage._motion,'motion')),
          patch.object(stage,'apply',time_call(stage.apply,'portrait_total')),
          patch.object(live_portrait,'_beautify',time_call(live_portrait._beautify,'beauty')),
          patch.object(Stream,'_send',before_delivery),
          patch.object(UHDReader,'read',time_call(UHDReader.read,'read')),
          patch.object(LiveOutput,'tick',time_call(LiveOutput.tick,'tick'))):
        start = perf_counter()
        q.toggle()
        checkpoint = start
        while q.active and perf_counter()-start < 60+duration/fps*2:
            app.processEvents()
            if q.live_stats and q.live_stats.error:
                break
            if perf_counter()-checkpoint > 15 and q.live_stats:
                checkpoint = perf_counter()
                print(round(checkpoint-start),len(audit.receipts),asdict(q.live_stats),flush=True)
            sleep(.001)
        end = perf_counter()
        assert streams and q.live_stats, 'Did not enter live playback'
        stream = streams[0]
        stats = asdict(q.live_stats)
        print('end',stats,flush=True)
    frames = [(i,t-start) for i,t in audit.receipts.items()]
    cuts = sorted({c.start for c in p.clips if c.start>args.start})
    gaps = [(j,t-s) for (i,s),(j,t) in zip(frames,frames[1:])]
    edges = [t-s for (i,s),(j,t) in zip(frames,frames[1:]) if any(i<c<=j for c in cuts)]
    def distribution(values):
        values = sorted(values)
        return [round(values[int((len(values)-1)*pct)]*1000,3) for pct in (.5,.95,.99,1)] if values else []
    report = dict(elapsed=end-start, fps=str(p.fps), duration=duration, clips=len(p.clips),
                  sources=len({c.media_id for c in p.clips}), expected_samples=sample_boundary(duration,p.fps)-sample_boundary(args.start,p.fps),
                  renderer=q.scrub_gpu.renderer, stats=stats, finished=not q.active,
                  native_transfers=sorted(transfer_mode),base_reuses=max(base_reuses,default=0),
                  full_requested=args.full, grade=args.grade, titles=args.titles, portrait=args.portrait, effects=args.effects, inputs=sorted(formats), geometry=sorted(sizes),
                  decoded=stream.decoded_frames,reused=stream.reused_frames,draws=len(draws),
                  prefetch_peak=stream.prefetch_peak,asynchronous=max(async_transfers,default=0),
                  distinct_samples=len(hashes),submitted=len(submissions),distinct_paints=len(frames),
                  precision=args.precision,opencv_threads=args.opencv_threads,matte_edge=stream.matte_edge,
                  call_counts={key:len(v) for key,v in spans.items()},
                  costs_ms={key:distribution(v) for key,v in spans.items()},
                  first=frames[:1],last=frames[-1:],cuts=len(cuts),measured_cuts=len(edges),
                  paint_fps=(len(frames)-1)/(frames[-1][1]-frames[0][1]) if len(frames)>1 else 0,
                  gl_ms=distribution(draws),gap_ms=distribution([t for i,t in gaps]),
                  cut_gap_ms=distribution(edges),worst=sorted(gaps,key=lambda x:-x[1])[:5],
                  gaps_100ms=sum(t>=.1 for _,t in gaps))
    args.output.with_suffix('.trace').write_text(json.dumps(dict(frames=frames,submits=submissions,gl=draws,cuts=cuts,timings=spans)))
    args.output.write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    assert not stats['error'] and report['finished'] and stats['samples']==report['expected_samples']
    assert len(streams)==1 and len(sizes)==1 and stats['proxy_count']==0
    assert all(geom[:2]==(2160,3840) and (not args.full or geom[:2]==geom[2:]) for geom in sizes)
    assert len(draws) and len(frames) and frames[-1][0]==duration-1
    assert stats['start']==args.start and stats['frames']+stats['skipped']==duration-args.start
    assert all(a[0]<b[0] for a,b in zip(submissions,submissions[1:]))
    if len(draws)>60:
        assert len(hashes)>1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('output',type=Path)
    rates=parser.add_mutually_exclusive_group()
    rates.add_argument('--double',action='store_true')
    rates.add_argument('--sixty',action='store_true',help='Use exact 60/1 fps project samples')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--decoder',choices=('auto','software','hardware'),default='auto')
    parser.add_argument('--grade',action='store_true')
    parser.add_argument('--titles',action='store_true')
    parser.add_argument('--portrait',action='store_true')
    parser.add_argument('--matte-edge',type=int,choices=(256,384,512),default=512)
    parser.add_argument('--precision',action='store_true',
                        help='Also apply local skin and under-eye corrections to the cutout')
    parser.add_argument('--opencv-threads',type=int,choices=range(1,65),metavar='N',
                        help='Override OpenCV worker count before any playback, for profiling only')
    parser.add_argument('--effects',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--start',type=int,default=0)
    args = parser.parse_args()
    if args.precision and not args.portrait:
        parser.error('--precision requires --portrait')
    if args.opencv_threads is not None:
        import cv2
        cv2.setNumThreads(args.opencv_threads)
    else:
        from lumen.main import configure_vision_workers
        configure_vision_workers()
    if args.output.suffix.lower()!='.json' or args.output.resolve()==args.project.resolve():
        parser.error('Choose a separate .json report path')
    if args.limit<0:
        parser.error('Limit must be nonnegative')
    if args.output.exists() or args.output.with_suffix('.trace').exists():
        parser.error('Choose a new report path')
    p = project_for(Project.load(args.project),args.double,args.limit,args.grade,args.sixty)
    if args.titles:
        from lumen.model import Caption, CaptionStyle
        p.caption_style=CaptionStyle(font_family='Microsoft YaHei',font_size=90,animation='slide_up',margin_bottom=200)
        for c in p.clips:
            if c.track==0:
                p.captions.append(Caption('cap'+c.id,c.start,c.duration,'剪辑猫 · 4K 双轨实测'))
        p.validate()
    if args.effects:
        from lumen.model import ClipEffect
        for c in p.clips:
            if not c.track:
                c.effects=[ClipEffect('sepia'+c.id,'sepia_tone',.30),
                           ClipEffect('saturate'+c.id,'saturation_boost',.14)]
        p.validate()
    if args.portrait:
        from lumen.beauty import BeautySettings
        from lumen.model import ClipEffect
        for c in p.clips:
            if c.track:
                c.beauty=BeautySettings(enabled=True,whiten=.2,even_tone=.15)
                if args.precision:
                    c.beauty.oil_control=.42
                    c.beauty.blemish_repair=.38
                    c.beauty.pore_refine=.25
                    c.beauty.tear_trough=.35
                c.effects=[ClipEffect('cut'+c.id,'portrait_cutout',.90)]
        p.validate()
    app = QApplication([])
    with tempfile.TemporaryDirectory(prefix='uhd-monitor-') as td:
        folder = Path(td)
        prefs = QSettings(str(folder/'ws.ini'),QSettings.Format.IniFormat)
        prefs.setValue('updates/check_on_start',False)
        w = MainWindow(workspace_settings=prefs,shortcut_settings=prefs,
                       recovery_root=folder/'recovery',ui_language='en')
        try:
            measure(app,w,p,args)
        finally:
            w.quick_monitor.stop()
            w.dirty = False
            w.close()
            w.quick_monitor.pool.shutdown(wait=True)
            app.processEvents()
            cleanup_test_windows(app)


if __name__=='__main__':
    main()

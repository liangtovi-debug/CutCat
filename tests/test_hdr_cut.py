"""Decode native HEVC after real hard cuts. Compare every YUV code and PCM sample."""
from copy import deepcopy
from fractions import Fraction
import json
import subprocess

import numpy as np
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog

from lumen.hdr_cut import export_hdr_cut, _reject_auxiliary, _timeline
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, Clip, ClipEffect, Editor, Project
from lumen.render import ExportCancellation, RenderCancelled, RenderError
from lumen.timing import ClipTimeMap, sample_boundary
from test_ui import app, window, pump_until


def _source(tmp_path, transfer, audio=True, bits=10):
    path = tmp_path / f'{transfer}-{audio}-{bits}.mov'
    # One-code precision ramp with bright/dark guard bands, and changing chroma.
    pixels = np.empty((12,128*64*3//2), dtype='<u2')
    for n in range(12):
        pixels[n] = 64 + (np.arange(pixels.shape[1]) + 149*n) % 876
        pixels[n,:4] = [20, 1010, 511, 512]
    if bits == 8:
        pixels = (pixels // 4).astype(np.uint8)
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
               '-pix_fmt', 'yuv420p10le' if bits==10 else 'yuv420p', '-s', '128x64',
               '-r', '30000/1001', '-color_range', 'tv', '-colorspace','bt2020nc',
               '-color_primaries','bt2020', '-color_trc',transfer, '-i', 'pipe:0']
    if audio:
        command += ['-f', 'lavfi', '-i', 'sine=f=383:r=48000:d=0.41', '-c:a', 'pcm_s16le', '-ac', '2']
    command += ['-color_range', 'tv', '-color_primaries', 'bt2020',
                '-colorspace','bt2020nc', '-color_trc',transfer, '-c:v','libx265', '-preset','ultrafast',
                '-x265-params', f'lossless=1:bframes=0:pools=1:frame-threads=1:log-level=error:colorprim=9:transfer={18 if transfer=="arib-std-b67" else 16}:colormatrix=9',
                '-movflags', '+write_colr', str(path)]
    subprocess.run(command, input=pixels.tobytes(), timeout=30, check=True)
    media = probe(path)
    project = Project(width=128, height=64, fps_num=30000, fps_den=1001, media=[media],
                      clips=[Clip('a', media.id, 0, 0, 6, 3), Clip('b', media.id, 0, 3, 1, 3)])
    return project, pixels[[6, 7, 8, 1, 2, 3]].astype('<u2') * (4 if bits == 8 else 1)


def _raw(path, *flags):
    return subprocess.check_output([ffmpeg_binary(), '-nostdin', '-v', 'error',
                                    '-i', str(path), *flags, 'pipe:1'], timeout=30)


def _check(path, project, transfer, expected):
    streams = json.loads(subprocess.check_output([ffprobe_binary(), '-v', 'error', '-show_streams',
                                                   '-of','json',str(path)],timeout=30))['streams']
    video = streams[0]
    assert (video['codec_name'],video['profile'],video['pix_fmt']) == ('hevc', 'Main 10', 'yuv420p10le')
    assert (video['color_range'],video['color_space'],video['color_primaries'],video['color_transfer']) == (
        'tv','bt2020nc','bt2020',transfer)
    assert Fraction(video['avg_frame_rate']) == project.fps
    assert Fraction(video['time_base'])*int(video['duration_ts']) == 6/project.fps
    raw = _raw(path, '-an', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo')
    assert raw == expected.tobytes()
    if project.media[0].has_audio:
        source = _raw(project.media[0].path, '-vn', '-c:a', 'pcm_s16le', '-f', 's16le')
        result = _raw(path, '-vn', '-c:a', 'pcm_s16le', '-f', 's16le')
        def offset(frame):
            return sample_boundary(frame, project.fps) * 4
        assert result == (source[offset(6):offset(6)+offset(3)] +
                          source[offset(1):offset(1)+offset(6)-offset(3)])
    else:
        assert len(streams)==1


@pytest.mark.parametrize('transfer,audio,bits', [
    ('arib-std-b67',True,10), ('smpte2084',False,10), ('arib-std-b67',True,8)])
def test_untouched_yuv_and_sample_clock(tmp_path,transfer,audio,bits):
    p, expected = _source(tmp_path, transfer, audio, bits)
    before = deepcopy(p)
    out = export_hdr_cut(p, tmp_path/'master.mov')
    _check(out, p, transfer, expected)
    assert p == before


def test_qt_menu_exports_pq(window,app,tmp_path,monkeypatch):
    p, expected = _source(tmp_path,'smpte2084')
    window.editor = Editor(p)
    window.refresh()
    out = tmp_path/'output.mov'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a,**k:(str(out),''))
    action = next(a for a in window.findChildren(QAction) if 'HLG / PQ' in a.text())
    action.trigger()
    assert window.export_job
    pump_until(app,lambda:not window.jobs, timeout=40)
    assert not window.test_warnings
    _check(out, p, 'smpte2084', expected)
    assert not window.editor.can_undo


def test_no_silent_bypass_of_edits(tmp_path):
    project, _ = _source(tmp_path, 'arib-std-b67')
    for mode in ('grade','effect','caption','track','gap','speed','audio','mask','opacity'):
        p = deepcopy(project)
        c = p.clips[0]
        if mode == 'grade': c.grade.saturation=.7
        if mode == 'effect': c.effects=[ClipEffect('n','negative',1)]
        if mode == 'caption': p.captions=[Caption('c',0,1,'text')]
        if mode == 'track': p.clips[1].track=1
        if mode == 'gap': p.clips[1].start+=1
        if mode == 'speed': c.time_map=ClipTimeMap(6,12,2)
        if mode == 'audio': c.muted=True
        if mode == 'mask': c.mask.shape='ellipse'
        if mode == 'opacity': c.composite.opacity=.4
        with pytest.raises(RenderError,match='single continuous'):
            _timeline(p)
    with pytest.raises(RenderError,match='metadata'):
        _reject_auxiliary({'side_data_list':[{'side_data_type':'Mastering display metadata'}]})


def test_mixed_transfer_rejected(tmp_path):
    p,_ = _source(tmp_path,'arib-std-b67')
    q,_ = _source(tmp_path,'smpte2084')
    p.media.extend(q.media)
    p.clips[1].media_id=q.media[0].id
    with pytest.raises(RenderError,match='matching'):
        export_hdr_cut(p,tmp_path/'mixed.mov')
    assert not (tmp_path/'mixed.mov').exists()


@pytest.mark.parametrize('mode',['early','cancel','race','exists'])
def test_no_overwrite_or_partials(tmp_path, mode):
    p,_ = _source(tmp_path,'arib-std-b67')
    out=tmp_path/'out.mov'
    token=ExportCancellation()
    if mode=='early': token.set()
    if mode=='exists': out.write_bytes(b'preserve')
    def progress(value):
        if value==.98:
            if mode=='cancel':token.set()
            if mode=='race':out.write_bytes(b'preserve')
    cancelled=mode in ('early','cancel')
    with pytest.raises(RenderCancelled if cancelled else RenderError,
                       match='cancelled' if cancelled else 'already exists'):
        export_hdr_cut(p,out,cancel=token,progress=progress)
    if cancelled: assert not out.exists()
    else: assert out.read_bytes()==b'preserve'
    assert not list(tmp_path.glob('.cutcat-hdr-*'))

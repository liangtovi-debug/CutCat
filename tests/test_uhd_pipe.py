"""Native FFmpeg transport. Tiny local sources only, no GPU or PyAV required."""
from dataclasses import replace
from fractions import Fraction
import os
import shutil
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from lumen import uhd_pipe as pipe
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project


def test_decoder_pipe_drops_parent_writer_and_does_not_lose_bytes(monkeypatch):
    launch = pipe.media_process.Popen
    descriptors = []
    def inspect(command, **options):
        if os.name == 'nt':
            writer = options['stdout']
            assert writer >= 0 and not os.get_inheritable(writer)
            descriptors.append(writer)
        else:
            assert options['stdout']==pipe.media_process.PIPE
        return launch(command, **options)
    monkeypatch.setattr(pipe.media_process,'Popen',inspect)
    amount = 2*1024*1024+17
    cmd = [sys.executable,'-I','-c',f'import sys; sys.stdout.buffer.write(b"Z"*{amount})']
    with pipe.media_process.EncoderJob() as job:
        proc, data = pipe._open_decoder(job,cmd)
        with data, proc.stderr:
            for fd in descriptors:
                with pytest.raises(OSError):
                    os.fstat(fd)
            buf = np.empty(amount,np.uint8)
            assert data.readinto(buf)==amount and np.all(buf==ord('Z'))
            assert proc.wait(timeout=5)==0 and data.read(1)==b''


def test_launch_failure_closes_the_native_handles(monkeypatch):
    readers, writers = [], []
    fdopen = os.fdopen
    def opened(*args,**kwargs):
        stream = fdopen(*args,**kwargs)
        readers.append(stream)
        return stream
    def failed(command,**opts):
        if os.name=='nt':
            writers.append(opts['stdout'])
        raise OSError('Synthetic launch failure')
    with monkeypatch.context() as m:
        m.setattr(pipe.os,'fdopen',opened)
        m.setattr(pipe.media_process,'Popen',failed)
        with pipe.media_process.EncoderJob() as job, pytest.raises(OSError, match='Synthetic launch'):
            pipe._open_decoder(job, ['unavailable'])
    if os.name=='nt':
        assert len(readers)==len(writers)==1 and readers[0].closed
        with pytest.raises(OSError):
            os.fstat(writers[0])


@pytest.mark.parametrize('length,code',[(191,0),(192,1),(193,0)])
def test_partial_extra_or_failed_process_never_passes_native_validation(monkeypatch,length,code):
    video=pipe._Video(16,8,1,Fraction(1,30),Fraction(30),'yuv420p',0,
                      ('tv','bt709','bt709','bt709'),'bt709','bt709',False)
    lines=''.join('[Parsed_showinfo_0 @ 0xaa] '+s+'\n' for s in (
        'config in time_base: 1/30, frame_rate: 30/1',
        'n: 0 pts: 0 pts_time:0 fmt:yuv420p sar:1/1 s:16x8 i:P',
        'color_range:tv color_space:bt709 color_primaries:bt709 color_trc:bt709'))
    command = [sys.executable,'-I','-c',
               f'import sys; sys.stderr.write({lines!r}); sys.stdout.buffer.write(bytes({length})); sys.exit({code})']
    monkeypatch.setattr(pipe,'_command',lambda *_: command)
    lane=SimpleNamespace(hardware=False, identity=('source.mov',),check=lambda:None,is_set=lambda:False)
    stream=pipe._Pipe(video,0,lane)
    try:
        with pytest.raises(ValueError):
            stream.frame()
    finally:
        stream.close()
    assert stream.process.poll() is not None and stream.output.closed and stream.process.stderr.closed
    assert not stream.watch.is_alive() and not stream.audit.is_alive()


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'source.mov'
    args = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_threads', '1', '-f', 'lavfi',
            '-i', 'testsrc2=s=128x72:r=30000/1001', '-frames:v','16','-c:v','libx264',
            '-threads:v','1','-pix_fmt','yuv420p',
            '-vf','setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
            '-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
            str(path)]
    subprocess.run(args,check=True,timeout=20)
    item = probe(path)
    p = Project(width=128, height=72, fps_num=60000, fps_den=1001,
                media=[item],clips=[Clip('c',item.id,0,0,0,32)])
    p.validate()
    return p


def _reference(item):
    raw = subprocess.check_output([ffmpeg_binary(), '-v','error','-nostdin','-threads','1',
        '-noautorotate','-i',item.path,'-map','0:V:0','-an','-c:v','rawvideo','-threads:v','1',
        '-pix_fmt','yuv420p','-f','rawvideo','pipe:1'],timeout=20)
    return np.frombuffer(raw,np.uint8).reshape(16,108,128)


def test_real_source_seek_and_hold_without_av_or_proxy_selection(source, monkeypatch):
    monkeypatch.setitem(sys.modules, 'av', None)
    source._monitor_proxy_root = 'never-admitted'
    assert pipe.supports(source)
    expected = _reference(source.media[0])
    reader = pipe.UHDReader(source, Event(), 'software')
    clip, = source.clips
    layers = [clip, replace(clip,id='copy', track=1)]
    try:
        reader.prepare(4,layers)
        prior = None
        for t in range(4,32):
            a,b = reader.read(t,layers)
            assert a is b and a.format=='yuv420p' and not a.pixels.flags.writeable
            np.testing.assert_array_equal(a.pixels,expected[t//2])
            if t%2:
                assert prior is a
            prior = a
        assert (reader.opens,reader.decoded_frames,reader.reused_frames) == (1,14,42)
        assert reader.backend=='ffmpeg-software'
        np.testing.assert_array_equal(reader.read(0,[clip])[0].pixels,expected[0])
    finally:
        reader.close()
        reader.close()


def test_independent_originals_and_prewarmed_second_clock(source,tmp_path):
    path = tmp_path/'second.mov'
    shutil.copyfile(source.media[0].path,path)
    other = probe(path)
    source.media.append(other)
    source.fps_num = 30000
    a = replace(source.clips[0],duration=12)
    b = Clip('second',other.id,1,3,5,6)
    source.clips = [a,b]
    expected = _reference(other)
    reader = pipe.UHDReader(source, Event(), 'software')
    try:
        reader.prepare(0,[a])
        assert reader.read(0,[a])[0].display_size == (128,72)
        reader.prepare(3,[a,b])
        for t in range(1,9):
            frames = reader.read(t,[a,b] if t>=3 else [a])
            np.testing.assert_array_equal(frames[0].pixels, expected[t])
            if t>=3:
                np.testing.assert_array_equal(frames[1].pixels,expected[t+2])
        assert reader.opens==2
    finally:
        reader.close()


def test_midstream_decoder_failure_switches_to_full_resolution_software(source,monkeypatch):
    from lumen import uhd_reader
    monkeypatch.setattr(uhd_reader,'sys', SimpleNamespace(platform='win32'))
    command = pipe._command
    calls = []
    def fail_hw(path, spec, start, hardware):
        calls.append(hardware)
        if hardware:
            return [sys.executable,'-I','-c','raise SystemExit(7)']
        return command(path,spec,start,hardware)
    monkeypatch.setattr(pipe,'_command',fail_hw)
    reader = pipe.UHDReader(source,Event())
    try:
        picture, = reader.read(6,source.clips)
        assert calls==[True,False] and reader.fallbacks and reader.backend=='ffmpeg-software'
        np.testing.assert_array_equal(picture.pixels,_reference(source.media[0])[3])
    finally:
        reader.close()
    forced = pipe.UHDReader(source,Event(),'d3d11va')
    try:
        with pytest.raises(ValueError):
            forced.read(6,source.clips)
    finally:
        forced.close()


def test_cancel_unblocks_native_read_and_reaps_the_process(source, monkeypatch):
    token, opened = Event(), Event()
    child = []
    launch = pipe.media_process.Popen
    def watch(command, **kwargs):
        process = launch(command,**kwargs)
        if command[0] == sys.executable:
            child.append(process)
            opened.set()
        return process
    monkeypatch.setattr(pipe.media_process,'Popen',watch)
    monkeypatch.setattr(pipe,'_command',lambda *args: [sys.executable,'-I','-c','import time;time.sleep(30)'])
    reader = pipe.UHDReader(source,token,'software')
    try:
        reader.prepare(0,source.clips)
        assert opened.wait(10)
        token.set()
        with pytest.raises(InterruptedError):
            reader.read(0,source.clips)
    finally:
        reader.close()
    assert child[0].poll() is not None


def test_frame_count_and_identity_are_checked(source,monkeypatch):
    original = pipe._probe
    def short(*args):
        return replace(original(*args),count=2)
    with monkeypatch.context() as m:
        m.setattr(pipe,'_probe',short)
        reader = pipe.UHDReader(source,Event(),'software')
        try:
            with pytest.raises(ValueError):
                for i in range(4):
                    reader.read(i,source.clips)
        finally:
            reader.close()
    reader = pipe.UHDReader(source,Event(),'software')
    try:
        reader.read(30,source.clips)
        with open(source.media[0].path,'ab') as mutated:
            mutated.write(b'new')
        with pytest.raises(pipe.OriginalChanged, match='media changed'):
            reader.read(31,source.clips)
    finally:
        reader.close()


def test_pipe_source_lost_during_probe_is_not_a_hardware_fallback(source,monkeypatch):
    from pathlib import Path
    from lumen.uhd_reader import OriginalChanged
    def lost(path,*_):
        Path(path).unlink()
        raise ValueError('Probe failed')
    monkeypatch.setattr(pipe,'_probe',lost)
    reader=pipe.UHDReader(source,Event())
    try:
        with pytest.raises(OriginalChanged):
            reader.read(0,source.clips)
        assert not reader.fallbacks
    finally:
        reader.close()


@pytest.fixture
def metadata():
    return dict(codec_name='h264',width=3840,height=2160,pix_fmt='yuv420p',
                avg_frame_rate='30000/1001',r_frame_rate='30000/1001',start_pts=0,
                time_base='1/30000',nb_frames='60',duration_ts=60060,color_range='tv',
                color_space='bt2020nc',color_primaries='bt2020',color_transfer='arib-std-b67',
                side_data_list=[dict(rotation=90, side_data_type='Display Matrix')])


def _item():
    return SimpleNamespace(width=2160, height=3840, fps_num=30000, fps_den=1001,
                           color_range='unknown',color_space='unknown',
                           color_primaries='unknown',color_transfer='unknown')


def test_exact_yuv_and_forced_hardware_formats_and_command(metadata):
    spec = pipe._inspect(metadata,_item())
    assert (spec.rotation, spec.matrix,spec.transfer,spec.full)==(90,'bt2020nc','arib-std-b67',False)
    full = pipe._inspect(dict(metadata,pix_fmt='yuvj420p', color_range='pc',color_space='unknown',
                              color_transfer='unknown',color_primaries='unknown'),_item())
    assert full.full and full.transfer=='bt709' and full.matrix=='bt709'
    assert full.pixel_format(False)=='yuvj420p'
    assert full.pixel_format(True)=='nv12'
    cmd = pipe._command('source.mov',spec,2,True)
    assert cmd[cmd.index('-hwaccel')+1]=='d3d11va'
    assert cmd[cmd.index('-vf')+1]=='hwdownload,format=nv12,showinfo=checksum=0'
    assert '-copyts' in cmd and '-noautorotate' in cmd and '+nv12' in cmd
    higher = replace(spec,fmt='yuv420p10le')
    assert higher.pixel_format(True)=='p010le' and higher.pixel_format(False)=='yuv420p10le'


@pytest.mark.parametrize('invalid', [dict(width=1920), dict(start_pts=1), dict(r_frame_rate='30'),
                                    dict(duration_ts=62000), dict(color_transfer='bt709'),
                                    dict(color_space='smpte170m'),dict(field_order='tt'),
                                    dict(side_data_list=[dict(rotation=270,displaymatrix='not a matrix')])])
def test_invalid_or_ambiguous_clock_geometry_and_colors_fail_closed(metadata, invalid):
    with pytest.raises(ValueError):
        pipe._inspect(dict(metadata,**invalid),_item())


def _proof_lines():
    return [
        b'config in time_base: 1/30000, frame_rate: 30000/1001',
        b'n:    0 pts:  4004 pts_time:0.133467 duration: 1001 fmt:nv12 cl:left sar:1/1 s:3840x2160 i:P iskey:0',
        b'side data - 3x3 displaymatrix: rotation of 90.00 degrees',
        b'color_range:tv color_space:bt2020nc color_primaries:bt2020 color_trc:arib-std-b67',
    ]


def test_active_frame_proof_counts_only_after_the_final_color_record(metadata):
    proof = pipe._Proof(pipe._inspect(metadata,_item()), 4, 'nv12')
    for line in _proof_lines():
        assert proof.count==0
        proof.feed(b'[Parsed_showinfo_2 @ 0xAA] '+line)
    assert proof.count==1 and not proof.pending


@pytest.mark.parametrize('old,new', [(b'1/30000,',b'1/29999,'),(b'4004',b'4005'),(b'n:    0',b'n:    1'),
                                     (b'i:P',b'i:T'),(b'nv12',b'yuv420p'),(b'3840x2160',b'1920x1080'),
                                     (b'90.00',b'270.00'),(b'color_range:tv',b'color_range:pc'),
                                     (b'arib-std-b67',b'smpte2084')])
def test_every_frame_must_match_expected_pts_geometry_and_color(metadata,old,new):
    proof = pipe._Proof(pipe._inspect(metadata,_item()), 4, 'nv12')
    with pytest.raises(ValueError):
        for line in _proof_lines():
            proof.feed(b'[Parsed_showinfo_2 @ 0xAA] '+line.replace(old,new))

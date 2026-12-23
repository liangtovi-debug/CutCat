"""Lossless HDR10/HLG cuts. Check container boxes and independently decoded SEI."""
from copy import deepcopy
from dataclasses import replace
import json
import struct
import subprocess
from threading import Event

import numpy as np
import pytest

from lumen import hdr_cut, hdr_static
from lumen.hdr_grade import HDRGrade
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, Clip, Project
from lumen.render import RenderCancelled, RenderError
from lumen.timing import sample_boundary

MASTER = {'side_data_type': 'Mastering display metadata', 'red_x': '34000/50000', 'red_y': '16000/50000',
          'green_x': '13250/50000', 'green_y': '34500/50000', 'blue_x': '7500/50000', 'blue_y': '3000/50000',
          'white_point_x': '15635/50000', 'white_point_y': '16450/50000',
          'min_luminance': '1/10000', 'max_luminance': '10000000/10000'}
LIGHT = {'side_data_type': 'Content light level metadata', 'max_content': 1000, 'max_average': 400}
MASTER_OPTION = 'G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)'


def metadata(*blocks):
    return {'side_data_list': list(blocks)}


def create_source(tmp_path, name, transfer, *, cll=1000, audio=False, seed=0):
    path = tmp_path / (name+'.mov')
    values = np.random.default_rng(seed).integers(64, 941, size=(6, 128*64*3//2), dtype='<u2')
    args = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-filter_threads', '1', '-threads', '1',
            '-f', 'rawvideo', '-s', '128x64', '-pix_fmt', 'yuv420p10le', '-r', '30000/1001',
            '-color_range', 'tv', '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc',
            '-color_trc', transfer, '-i', 'pipe:0']
    if audio:
        args += ['-f', 'lavfi', '-i', f'sine=f={470+seed}:r=48000:d=0.21', '-ac', '2', '-c:a', 'pcm_s16le']
    options = ('lossless=1:log-level=error:pools=none:frame-threads=1:bframes=0:colorprim=9:colormatrix=9:'
               f'transfer={16 if transfer=="smpte2084" else 18}')
    if cll is not None:
        options += f':master-display={MASTER_OPTION}:max-cll={cll},400'
    args += ['-map_metadata', '-1', '-c:v', 'libx265', '-preset', 'ultrafast', '-tag:v', 'hvc1',
             '-x265-params', options, '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc',
             '-color_range', 'tv', '-color_trc', transfer, '-movflags', '+write_colr', str(path)]
    subprocess.run(args, input=values.tobytes(), check=True, timeout=25)
    return probe(path), values


def cut(a, b):
    return Project(width=128, height=64, fps_num=30000, fps_den=1001, media=[a, b],
                   clips=[Clip('a', a.id, 0, 0, 2, 2), Clip('b', b.id, 0, 2, 1, 3)])


def audio_samples(path):
    return subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1', '-i',
                                   str(path), '-vn', '-f', 's16le', 'pipe:1'], timeout=20)


@pytest.mark.parametrize('transfer', ['smpte2084', 'arib-std-b67'])
@pytest.mark.parametrize('audio', [False, True])
def test_matching_sources_keep_every_static_value_and_decoded_code(tmp_path, transfer, audio):
    a, f1 = create_source(tmp_path, 'first', transfer, audio=audio)
    b, f2 = create_source(tmp_path, 'second', transfer, audio=audio, seed=7)
    project = cut(a, b)
    original = deepcopy(project)
    result = hdr_cut.export_hdr_cut(project, tmp_path/'out.mov')
    assert project == original
    info = json.loads(subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-threads', '1', '-select_streams', 'V:0',
         '-show_entries', 'stream=profile,color_transfer:stream_side_data:frame=pts:frame_side_data',
         '-of', 'json', str(result)], timeout=20))
    stream, = info['streams']
    assert stream['profile'] == 'Main 10' and stream['color_transfer'] == transfer
    assert len(info['frames']) == 5
    for item in [stream, *info['frames']]:
        found = [s for s in item['side_data_list'] if s['side_data_type'] in
                 (MASTER['side_data_type'], LIGHT['side_data_type'])]
        assert len(found) == 2 and MASTER in found and LIGHT in found
    binary = result.read_bytes()
    assert struct.pack('>I4s8H2I', 32, b'mdcv', 13250, 34500, 7500, 3000, 34000, 16000,
                       15635, 16450, 10000000, 1) in binary
    assert struct.pack('>I4s2H', 12, b'clli', 1000, 400) in binary
    samples = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                                       '-i', str(result), '-an', '-pix_fmt', 'yuv420p10le',
                                       '-f', 'rawvideo', 'pipe:1'], timeout=20)
    assert samples == f1[2:4].tobytes() + f2[1:4].tobytes()
    if audio:
        def pos(frame):
            return sample_boundary(frame, project.fps)*4
        assert audio_samples(result) == (audio_samples(a.path)[pos(2):pos(2)+pos(2)] +
                                         audio_samples(b.path)[pos(1):pos(1)+pos(5)-pos(2)])
    # A contradictory expected value cannot be confirmed from the elementary stream.
    wrong = replace(hdr_static.read_metadata(metadata(MASTER, LIGHT)), max_cll=999)
    with pytest.raises(RenderError, match='verify static HDR'):
        hdr_static.verify_elementary(result, wrong, 5, project, transfer, lambda: None)


@pytest.mark.parametrize('changed', [None, 800])
def test_mixed_or_missing_source_metadata_is_rejected(tmp_path, changed):
    a, _ = create_source(tmp_path, 'a', 'smpte2084')
    b, _ = create_source(tmp_path, 'b', 'smpte2084', cll=changed)
    dest = tmp_path/'out.mov'
    with pytest.raises(RenderError, match='identical'):
        hdr_cut.export_hdr_cut(cut(a, b), dest)
    assert not dest.exists() and not list(tmp_path.glob('.cutcat-hdr-*'))


def test_static_source_refuses_grade_captions_and_late_frame_conflict(tmp_path, monkeypatch):
    a, _ = create_source(tmp_path, 'a', 'arib-std-b67')
    p = Project(width=128, height=64, fps_num=30000, fps_den=1001, media=[a],
                clips=[Clip('a', a.id, 0, 0, 0, 2)])
    dest = tmp_path/'out.mov'
    for grade in (HDRGrade(), HDRGrade(-.4, .9)):
        with pytest.raises(RenderError, match='without subtitles'):
            hdr_cut.export_hdr_cut(p, dest, grade=grade)
    p.captions = [Caption('cue', 0, 1, 'A')]
    with pytest.raises(RenderError, match='without subtitles'):
        hdr_cut.export_hdr_cut(p, dest, grade=HDRGrade(caption_white_nits=203))
    p.captions.clear()
    original = hdr_cut._probe
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        # Even a frame outside the selected trim must not hide a change of source mastering.
        for block in result['frames'][-1]['side_data_list']:
            if block['side_data_type'] == LIGHT['side_data_type']:
                block['max_content'] = 850
        return result
    monkeypatch.setattr(hdr_cut, '_probe', changed)
    with pytest.raises(RenderError, match='identical'):
        hdr_cut.export_hdr_cut(p, dest)
    assert not dest.exists()


@pytest.mark.parametrize('defect', ['wrong-box', 'unverified-stream', 'cancel-during-proof'])
def test_output_metadata_proof_is_required_before_publication(tmp_path, monkeypatch, defect):
    a, _ = create_source(tmp_path, 'a', 'smpte2084')
    p = Project(width=128, height=64, fps_num=30000, fps_den=1001, media=[a],
                clips=[Clip('a', a.id, 0, 0, 0, 3)])
    token = Event()
    encode = hdr_cut._encode
    def damaged(*args, **kwargs):
        expected = encode(*args, **kwargs)
        output = args[5]
        if defect == 'wrong-box':
            data = output.read_bytes()
            valid = struct.pack('>I4s2H', 12, b'clli', 1000, 400)
            assert data.count(valid) == 1
            output.write_bytes(data.replace(valid, struct.pack('>I4s2H', 12, b'clli', 850, 400)))
        return expected
    monkeypatch.setattr(hdr_cut, '_encode', damaged)
    verify = hdr_static.verify_elementary
    def proof(path, expected, count, project, transfer, check):
        if path.name == 'master.mov':
            if defect == 'unverified-stream':
                expected = replace(expected, max_fall=300)
            if defect == 'cancel-during-proof':
                token.set()
        verify(path, expected, count, project, transfer, check)
    monkeypatch.setattr(hdr_static, 'verify_elementary', proof)
    with pytest.raises(RenderCancelled if defect == 'cancel-during-proof' else RenderError,
                       match='cancelled' if defect == 'cancel-during-proof' else 'verify static HDR'):
        hdr_cut.export_hdr_cut(p, tmp_path/'out.mov', cancel=token)
    assert not (tmp_path/'out.mov').exists() and not list(tmp_path.glob('.cutcat-hdr-*'))


@pytest.mark.parametrize('bad', [
    metadata(MASTER), metadata(LIGHT), metadata(MASTER, MASTER, LIGHT),
    metadata(MASTER, LIGHT, LIGHT), metadata(dict(MASTER, blue_y='1/0'), LIGHT),
    metadata(dict(MASTER, red_x='1/3'), LIGHT), metadata(dict(MASTER, min_luminance='1000/1'), LIGHT),
    metadata(dict(MASTER, red_x='99999/50000'), LIGHT),
    metadata(dict(MASTER, red_y='100/50000:max-cll=1'), LIGHT),
    metadata(MASTER, dict(LIGHT, max_average=1001)), metadata(MASTER, dict(LIGHT, max_average=0)),
    metadata(MASTER, dict(LIGHT, max_content=True)), metadata(MASTER, dict(LIGHT, max_content=0)),
    {'side_data_list': None}, metadata(None), metadata({}),
])
def test_inexact_duplicate_or_incomplete_static_data_is_rejected(bad):
    with pytest.raises(RenderError, match='metadata'):
        hdr_cut._reject_auxiliary(bad, original_cut=True)


@pytest.mark.parametrize('label', ['Dolby Vision RPU Data', 'DOVI configuration record', 'HDR10+',
                                    'HDR Dynamic Metadata SMPTE2094-40', 'HDR Vivid', 'Unknown metadata'])
def test_dynamic_and_ambiguous_blocks_cannot_hide_behind_static_fields(label):
    with pytest.raises(RenderError, match='metadata'):
        hdr_cut._reject_auxiliary(metadata(MASTER, LIGHT, {'side_data_type': label}), original_cut=True)
    with pytest.raises(RenderError, match='Dolby Vision'):
        hdr_cut._reject_auxiliary({'codec_tag_string':'dvh1'}, original_cut=True)

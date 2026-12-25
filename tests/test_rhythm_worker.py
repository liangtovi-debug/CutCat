"""Offline protocol tests. The optional external suite needs local permission.

No licensed analyzer sources or recordings are distributed with these tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from lumen import rhythm_worker as worker


@pytest.mark.parametrize('root', [None, '', '/', '.', 'relative', '../parent',
                                  '/contains/../traversal', '/nul\x00byte'])
def test_root_requires_real_absolute_local_directory(root):
    with pytest.raises(ValueError, match='analyzer missing or unverified') as exc:
        worker.verify_root(root)
    assert exc.value.__context__ is None


@pytest.mark.skipif(os.name != 'posix', reason='POSIX directory descriptor checks')
@pytest.mark.parametrize('kind', ['missing', 'tamper', 'hardlink', 'directory_link',
                                  'file_link', 'pipe', 'extra_byte'])
def test_fail_closed_before_compile(tmp_path, kind, monkeypatch):
    root = tmp_path.resolve()
    scripts = root / 'controllers' / 'rhythm' / 'scripts'
    scripts.mkdir(parents=True)
    target = scripts / 'musicmap.py'
    size = worker._SCRIPTS['musicmap'][0]
    data = b'#' * size
    if kind == 'pipe':
        os.mkfifo(target)
    elif kind != 'missing':
        target.write_bytes(data + (b'x' if kind == 'extra_byte' else b''))
        if kind == 'hardlink':
            os.link(target, root / 'other')
        elif kind == 'file_link':
            target.rename(root / 'other')
            target.symlink_to(root / 'other')
        elif kind == 'directory_link':
            scripts.rename(root / 'other')
            scripts.symlink_to(root / 'other', target_is_directory=True)
    monkeypatch.setattr(worker, '_run', lambda *_: pytest.fail("unauthenticated module"))
    with pytest.raises(ValueError, match='analyzer missing or unverified'):
        worker.analyze(root, bytes(12000 * 4))


@pytest.mark.parametrize('sample', [b'', b'x', b'12345', struct.pack('<f', float('nan')),
                                    struct.pack('<f', float('inf')), bytearray(4)])
def test_pcm_rejection(sample, monkeypatch):
    monkeypatch.setattr(worker, '_verified', lambda root: {})
    monkeypatch.setattr(worker, '_run', lambda *_: pytest.fail("bad PCM reached analyzer"))
    with pytest.raises(ValueError):
        worker.analyze(None, sample)


@pytest.mark.parametrize('audit_event', ['socket.connect', 'socket.getaddrinfo',
                                         'os.system', 'os.fork', 'os.posix_spawn',
                                         'subprocess.Popen', 'os.exec'])
def test_worker_blocks_network_and_commands(audit_event):
    with pytest.raises(PermissionError):
        worker._restrict(audit_event, ())


def test_decoder_bridge_cannot_open_paths_or_execute_twice():
    bridge = worker._SingleRead(b'test', 1.)
    output = dict(stdout=bridge.PIPE, stderr=bridge.PIPE)
    for incorrect in ('/path', 'http://invalid.invalid/', '0:a:1', '!!'):
        with pytest.raises(ValueError):
            bridge.run([incorrect if value == 'selected' else value for value in bridge.expected],
                       **output)
    assert bridge.run(bridge.expected, **output).stdout == b'test'
    with pytest.raises(ValueError):
        bridge.run(bridge.expected, **output)


def test_nonfinite_data_and_oversize_response_rejected():
    with pytest.raises(ValueError):
        worker._encode({'payload': 'x' * (512 * 1024)})
    with pytest.raises(ValueError):
        worker._encode({'unexpected': math.nan})


@pytest.mark.parametrize('change', ['bad_source', 'low_fallback', 'bad_tempo', 'wrong_end',
                                    'bad_role', 'bad_band', 'nan', 'mismatch', 'bad_grid',
                                    'duplicate', 'short_pcm', 'infinite_energy', 'bad_type'])
def test_normalization_rejects_invalid_detections(change):
    event = dict(impact_at=.51, impact_band='mid', mid_at=.51, confidence=.91, strength=.94, bpm=120)
    section = dict(start=0., end=1., role='平稳', energy=.5, confidence=.8, bpm=120)
    data = dict(source='auto', duration=1., bpm=120., confidence=.8, beats=[.5],
                events=[event], sections=[section])
    pcm = bytes(48000)
    assert worker._response(data, pcm, 0)['events'][0]['impact'] == .51
    if change == 'bad_source':
        data['source'] = 'manual'
    elif change == 'low_fallback':
        data.update(source='fallback', confidence=0.)
    elif change == 'bad_tempo':
        event['bpm'] = -1
    elif change == 'wrong_end':
        section['end'] = .99
    elif change == 'bad_role':
        section['role'] = 'unknown'
    elif change == 'bad_band':
        event['impact_band'] = 'unrelated'
    elif change == 'nan':
        data['bpm'] = math.nan
    elif change == 'mismatch':
        event['mid_at'] = .55
    elif change == 'bad_grid':
        data['beats'] = [.9]
    elif change == 'duplicate':
        data['events'].append(dict(event))
        data['beats'].append(.51)
    elif change == 'short_pcm':
        data['duration'] = .5
    elif change == 'infinite_energy':
        section['energy'] = math.inf
    elif change == 'bad_type':
        event['confidence'] = True
    with pytest.raises((ValueError, KeyError)):
        worker._response(data, pcm, 0)


def _child(root, pcm, windowed=False):
    script = str(Path(worker.__file__).resolve())
    args = [sys.executable, '-IB']
    if windowed:
        args += ['-c', 'import runpy,sys;sys.stdin=sys.stdout=sys.stderr=None;'
                 'raise SystemExit(runpy.run_path(sys.argv[1])["isolated_main"](sys.argv[2:]))']
    return subprocess.run([*args, script, str(root)], input=pcm,
                          capture_output=True, timeout=10, check=False)


def test_child_rejects_overflow_and_does_not_disclose_paths(tmp_path):
    for pcm in (bytes(120 * 12000 * 4 + 4), bytes(4)):
        proc = _child(tmp_path.resolve() / 'private', pcm)
        assert (proc.returncode, proc.stdout, proc.stderr) == (2, b'', b'')


# Only the original five nonmusical calibration WAVs, supplied out of tree.
_PULSES = {
    'steady_120': 'c0efd686df6fed454de5ec6acb53022228a0301fdd907a7884d24f7f094e9067',
    'tempo_change_120_to_90': '3acf73d5ba975e95eaec49816113a674fd1f5e13414fb96d2a060c7b4abaffd5',
    'silent_intro_120': '3e978f8febcaf739466bc5cd483a02caea0060c3ed377c13325fec358c18adec',
    'sparse_irregular': 'c2f93dad7293643ef4f149207f81a5cd6d0eae21ff2fb150b0ebd508f54714f8',
    'silence': '71d9aeaf8e698aa8598b22423dd3c0551343456629a1cf00bbbc2c39b68bf606',
}


def _decode(root, case):
    fixture = root / (case + '.wav')
    assert fixture.is_file() and not fixture.is_symlink() and fixture.stat().st_size == 768044
    wav = fixture.read_bytes()
    assert hashlib.sha256(wav).hexdigest() == _PULSES[case]
    tool = Path(os.environ['LUMEN_FFMPEG'])
    assert tool.is_absolute() and not tool.is_symlink()
    with tool.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == (
            '4bdeb4d8a8fd77821d1e86a99a20a5fac3dc167e8ab55b00bdb858e066b22d00')
    args = [str(tool), '-nostdin', '-v', 'error', '-protocol_whitelist', 'pipe',
            '-f', 'wav', '-i', 'pipe:0', '-map', '0:a:0', '-ac', '1', '-ar', '12000',
            '-f', 'f32le', 'pipe:1']
    proc = subprocess.run(args, input=wav, capture_output=True, timeout=8, check=True)
    assert not proc.stderr and len(proc.stdout) == 24 * 12000 * 4
    return proc.stdout


@pytest.mark.parametrize('case', _PULSES)
def test_permitted_calibration_corpus(case, record_property):
    if not os.environ.get('CUTCAT_PULSE_FIXTURE_ROOT'):
        pytest.skip('requires separately licensed rhythm modules and calibration corpus')
    root = Path(os.environ['CUTCAT_PULSE_FIXTURE_ROOT'])
    worker.verify_root(root)
    pcm = _decode(root, case)
    proc = _child(root, pcm, windowed=case == 'silent_intro_120')
    assert proc.returncode == 0 and not proc.stderr and 0 < len(proc.stdout) <= 512 * 1024
    obj = json.loads(proc.stdout)
    assert obj['version'] == 1 and obj['samples'] == 288000
    assert obj['pcm_sha256'] == hashlib.sha256(pcm).hexdigest()
    assert type(obj['warnings']) is int and obj['warnings'] >= 0
    rows = obj['events']
    hits = [item['impact'] for item in rows if item['impact'] is not None]
    record_property('pcm_sha256', obj['pcm_sha256'])
    record_property('warnings', obj['warnings'])
    record_property('source', obj['source'])
    record_property('impact_count', len(hits))
    record_property('grid_count', len(rows))
    record_property('sections', json.dumps(obj['sections'], allow_nan=False))
    if case in ('silence', 'sparse_irregular'):
        assert obj['source'] == 'fallback' and obj['confidence'] == 0.
        assert len(rows) == 48 and not hits
        return
    assert obj['source'] == 'auto' and .99 <= obj['confidence'] <= 1.
    assert all(item['confidence'] >= .7 and item['strength'] >= .65 and
               item['impact'] == item['band_at'] and item['band'] in ('low', 'mid', 'high')
               for item in rows)
    if case == 'tempo_change_120_to_90':
        expected = [.65 + i * .5 for i in range(23)] + [11.65 + j * 2 / 3 for j in range(1, 19)]
        active = [item for item in obj['sections'] if item['role'] != 'silent']
        assert [item['bpm'] for item in active] == pytest.approx([120., 90.], abs=.1)
        assert active[0]['end'] == active[1]['start'] == 11.75
        assert rows[0]['bpm'] == pytest.approx(120., abs=.1)
        assert rows[-1]['bpm'] == pytest.approx(90., abs=.1)
    else:
        expected = [.65 + i * .5 for i in range(9 if case == 'silent_intro_120' else 0, 47)]
    assert len(rows) == len(hits) == len(expected)
    assert hits == pytest.approx(expected, abs=.008)
    assert [item['grid'] for item in rows] == pytest.approx(expected, abs=.008)


@pytest.mark.parametrize('flags,device,expected', [
    (0x1000, b'/dev/disk7s1', True), (0, b'/dev/disk7s1', False),
    (0x1000, b'//host/share', False), (0, b'//host/share', False)])
def test_darwin_volume_needs_local_flag_and_disk(flags, device, expected):
    record = bytearray(worker._FS_SIZE)
    struct.pack_into('=I', record, 64, flags)
    record[1112:1112 + len(device)] = device
    assert worker._local_record(record) is expected


def test_nonlocal_mount_rejected_before_open(monkeypatch):
    monkeypatch.setattr(worker.sys, 'platform', 'darwin')
    monkeypatch.setattr(worker, '_mounts', lambda: [('/', True), ('/Volumes/café', False),
                                                    ('/Volumes/Other/controllers', False)])
    worker._check_local_path('/Volumes/café-2/sample')
    with pytest.raises(ValueError):
        worker._check_local_path('/System/Volumes/Data/Volumes/Cafe\u0301/recording')
    with monkeypatch.context() as m:
        m.setattr(os, 'open', lambda *a, **kw: pytest.fail('unexpected mount access'))
        for path in ('/Volumes/CAFÉ/Project', '/Volumes/other'):
            with pytest.raises(ValueError):
                worker.verify_root(path)


@pytest.mark.skipif(sys.platform != 'darwin', reason='Darwin descriptor guard')
def test_descriptor_guard_precedes_each_file_read(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    scripts = root / 'controllers' / 'rhythm' / 'scripts'
    scripts.mkdir(parents=True)
    first = scripts / 'musicmap.py'
    first.write_bytes(bytes(worker._SCRIPTS['musicmap'][0]))
    checked = []
    real = worker._require_local

    def observe(fd):
        real(fd)
        checked.append(os.fstat(fd).st_ino)
        if checked[-1] == first.stat().st_ino:
            raise ValueError('volume changed')

    monkeypatch.setattr(worker, '_require_local', observe)
    with pytest.raises(ValueError):
        worker.verify_root(root)
    assert checked[-2:] == [scripts.stat().st_ino, first.stat().st_ino]
    assert len(checked) == len(first.parts)

"""Bounded offline tool-pair behavior. Do not launch arbitrary fixture files."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from lumen import ffmpeg_check as checker


@pytest.fixture
def tools(tmp_path, monkeypatch):
    # No files or commands behind these names. Intercept the process runner.
    ff, fp = map(str, (tmp_path / 'ffmpeg', tmp_path / 'ffprobe'))
    calls = []
    info = dict(codec_type='video', codec_name='h264', width=48, height=32, pix_fmt='yuv420p',
                color_range='tv', color_space='bt709', color_transfer='bt709', color_primaries='bt709',
                time_base='1/24000', avg_frame_rate='24/1', nb_read_frames='3')
    report = dict(streams=[info], frames=[dict(pts=pts) for pts in (0, 1000, 2000)])
    raw = b''.join(bytes([y])*1536 + bytes([cb])*384 + bytes([cr])*384
                   for y, cb, cr in ((32, 128, 128), (199, 111, 140), (95, 205, 141)))
    build = (b' Copyright (c) test\nconfiguration: --prefix=/private/data --enable-libx265\n'
             b'libavutil     59. 39.100 / 59. 39.100\nlibavcodec 61.19.101 / 61.19.101\n'
             b'libavformat   61.  7.103 / 61.  7.103\nlibavfilter 10.5.100 / 10.5.100\n')
    fixture = dict(ff=b'ffmpeg version 7.1.5'+build, fp=b'ffprobe version 7.1.5'+build,
                   filters=b' ... zscale V->V test\n ..C scale V->V test\n ... fps V->V test\n'
                           b' T.C drawtext V->V test\n ... format V->V test\n ..C rubberband A->A test\n',
                   codecs=b' V....D libx264 encoder\n V.S..D ffv1 encoder\n VF...D rawvideo encoder\n'
                          b' A....D aac audio encoder\n A..... pcm_f32le audio encoder\n',
                   film=b'\x00\x00\x00\x1cftypiso5'+b'0'*1024, report=report, pixels=raw)
    monkeypatch.setenv('FFREPORT', 'file=private-log.txt')
    monkeypatch.setenv('PRIVATE_FIXTURE_CREDENTIAL', 'do not pass')
    monkeypatch.setenv('DYLD_INSERT_LIBRARIES', 'private-library')

    def run(args, budget, out_max, err_max, *, input_data=None, env=None):
        assert out_max <= 1024*1024 and err_max <= 65536
        assert env is not None and not {'PRIVATE_FIXTURE_CREDENTIAL', 'FFREPORT', 'DYLD_INSERT_LIBRARIES'} & env.keys()
        assert args[0] in (ff, fp)
        calls.append(args)
        budget.check()
        if args[-1] == '-version':
            data = fixture['ff' if args[0] == ff else 'fp']
        elif args[-1] in ('-encoders', '-filters'):
            data = fixture['filters' if args[-1] == '-filters' else 'codecs']
        else:
            assert args[args.index('-protocol_whitelist')+1] == 'pipe'
            assert 'pipe:0' in args
            if args[0] == fp:
                assert input_data == fixture['film'] and '-count_frames' in args
                data = json.dumps(fixture['report']).encode()
            elif 'libx264' in args:
                assert input_data == raw and '-an' in args
                data = fixture['film']
            else:
                assert input_data == fixture['film'] and 'rawvideo' in args
                data = fixture['pixels']
        return data, b'/private/data' if fixture.get('stderr_at') == len(calls) else b''

    monkeypatch.setattr(checker.aa, '_run', run)
    return (ff, fp), fixture, calls


def test_uses_inventory_rows_and_roundtrip_not_build_flags(tools):
    pair, _, calls = tools
    checks = []
    result = checker.check_pair(*pair, check=lambda: checks.append(len(calls)))
    assert len(calls) == 7 and set(checks) == set(range(8))
    assert result.available and not result.missing and not result.reason
    assert result.has_x264 and not result.has_x265 and result.has_rubberband
    assert not result.has_prores and not result.has_vidstab
    assert result.version_line == 'ffmpeg version 7.1.5'
    assert '/private/data' not in repr(result)


@pytest.mark.parametrize('bad', [b'5.1.6', b'10.0.1', b'7.1.5-git-881122', b'N-123-gabcd',
                                b'n7.1.5-rc2', b'7.1.5-nightly', b'7.1.5-18-gabcdee', b'7.bad'])
def test_unreleased_or_unsupported_version_rejected(tools, bad):
    pair, fixture, calls = tools
    for role in ('ff', 'fp'):
        fixture[role] = fixture[role].replace(b'7.1.5', bad)
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.reason == checker.RELEASE and len(calls) <= 2


@pytest.mark.parametrize('bad', ['roles', 'suffix', 'patch', 'library', 'configuration', 'bare'])
def test_tools_must_match_before_encoding(tools, bad):
    pair, fixture, calls = tools
    if bad == 'roles':
        fixture['fp'], fixture['ff'] = fixture['ff'], fixture['fp']
    elif bad == 'bare':
        for role in ('ff', 'fp'):
            fixture[role] = fixture[role].splitlines()[0]
    else:
        old, new = {'suffix': (b'7.1.5', b'7.1.5-essentials_build-www.gyan.dev'),
                    'patch': (b'7.1.5', b'7.1.6'), 'library': (b'61.19.101', b'61.24.101'),
                    'configuration': (b'--prefix=', b'--unexpected=')}[bad]
        fixture['fp'] = fixture['fp'].replace(old, new)
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.reason == checker.RELEASE and len(calls) <= 2


@pytest.mark.parametrize('component', ['drawtext', 'libx264', 'zscale', 'scale', 'fps', 'format',
                                        'ffv1', 'aac', 'rawvideo', 'pcm_f32le'])
def test_missing_component_never_replaced_by_substring(tools, component):
    pair, fixture, calls = tools
    for source in ('filters','codecs'):
        name = b' ' + component.encode() + b' '
        fixture[source] = fixture[source].replace(name, name[:-1] + b'_other ')
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.missing == (component,) and len(calls) == 4


@pytest.mark.parametrize('broken', ['bytes', 'pixels', 'length', 'pts', 'clock', 'ignored_audio',
                                    'count', 'format', 'colour', 'codec', 'malformed'])
def test_probe_and_pixel_checks_are_independent(tools, broken):
    pair, fixture, calls = tools
    report = fixture['report']
    if broken == 'bytes':
        fixture['film'] = b'not an MP4'
    elif broken == 'pixels':
        fixture['pixels'] = b'\xff'*len(fixture['pixels'])
    elif broken == 'length':
        fixture['pixels'] = fixture['pixels'][:-1]
    elif broken == 'pts':
        report['frames'][1]['pts'] += 1
    elif broken == 'ignored_audio':
        report['streams'].append(dict(codec_type='audio'))
    elif broken == 'malformed':
        fixture['report'] = [None]
    else:
        key = {'clock':'time_base', 'count':'nb_read_frames', 'format':'pix_fmt',
               'colour':'color_transfer', 'codec':'codec_name'}[broken]
        report['streams'][0][key] = 'invalid'
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.reason == checker.ROUNDTRIP
    assert len(calls) in (5,6,7)


@pytest.mark.parametrize('at', range(1, 8))
def test_stderr_rejects_silently_with_no_raw_text(tools, at):
    pair, fixture, calls = tools
    fixture['stderr_at'] = at
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.reason and len(calls) == at
    assert '/private/data' not in repr(result)


@pytest.mark.parametrize('stage', range(8))
@pytest.mark.parametrize('error', [ValueError, InterruptedError])
def test_guard_cancels_or_rejects_changed_identity(tools, stage, error):
    pair, _, calls = tools

    def check():
        if len(calls) >= stage:
            raise error('tool changed')
    with pytest.raises(error, match='tool changed'):
        checker.check_pair(*pair, check=check)
    assert len(calls) == stage


def test_supported_release_and_packaging_forms(tools):
    pair, fixture, _ = tools
    for version in (b'6.1.1', b'7.1.5-0+deb13u1', b'8.0.1-full_build-www.gyan.dev',
                    b'9.0.2-essentials_build-www.gyan.dev'):
        values = dict(fixture)
        for role in ('ff', 'fp'):
            value = values[role].replace(b'7.1.5', version)
            # Match the advertised library ABI without rewriting already changed rows.
            delta = int(version[:1]) - 7
            for old in (61, 59, 10):
                value = value.replace(f'{old}.'.encode(), f'{old+delta}.'.encode())
            fixture[role] = value
        if version.startswith(b'9'):
            fixture['filters'] = fixture['filters'].replace(b' ... ', b' .. ')
        result = checker.check_pair(*pair, check=lambda: None)
        assert result.available and result.major_version == int(version[:1])
        fixture.update(values)



@pytest.mark.parametrize('mode', ['stdout', 'stderr', 'timeout', 'cancel', 'swap', 'exit'])
def test_bounded_pipes_and_process_cleanup(tmp_path, monkeypatch, mode):
    import io
    from types import SimpleNamespace

    class Child:
        stdin = None
        stdout = io.BytesIO(b'x'*65537 if mode == 'stdout' else b'')
        stderr = io.BytesIO(b'x'*65537 if mode == 'stderr' else b'/private/path')
        returncode = 42 if mode == 'exit' else None

        def poll(self):
            return self.returncode

    child = Child()
    started, stopped = [], []

    def open_tool(command, **options):
        assert not started and not stopped
        started.append(command)
        return child

    def terminate(process):
        assert process is child
        stopped.append(process)

    def check():
        if started and not stopped:
            if mode == 'timeout':
                monkeypatch.setattr(checker, 'time', SimpleNamespace(monotonic=lambda: 1e20))
            elif mode == 'cancel':
                raise InterruptedError
            elif mode == 'swap':
                raise ValueError('file changed')

    monkeypatch.setattr(checker.aa.subprocess, 'Popen', open_tool)
    monkeypatch.setattr(checker.aa, '_terminate', terminate)
    pair = (str(tmp_path / 'ffmpeg'), str(tmp_path / 'ffprobe'))
    if mode in ('cancel', 'swap'):
        with pytest.raises(InterruptedError if mode == 'cancel' else ValueError):
            checker.check_pair(*pair, check=check)
    else:
        result = checker.check_pair(*pair, check=check)
        assert not result.available and '/private/path' not in repr(result)
        assert result.reason == (checker.TIMEOUT if mode == 'timeout' else checker.INVENTORY)
    assert len(started) == len(stopped) == 1 and child.stdout.closed and child.stderr.closed


def test_relative_name_never_invokes_path_search(monkeypatch):
    monkeypatch.setattr(checker.aa, '_run', lambda *a, **kw: pytest.fail('unexpected launch'))
    assert not checker.check_pair('ffmpeg', 'ffprobe', check=lambda: None).available


def test_offline_roundtrip_with_verified_apple_silicon_pair(monkeypatch):
    # Only use the independently pinned local tools in this native test. Never
    # run whatever executable happens to be in the developer's PATH.
    hashes = ('4bdeb4d8a8fd77821d1e86a99a20a5fac3dc167e8ab55b00bdb858e066b22d00',
              '6a9985f4c295ff64e4d81455a5a624d004f861d11f5335d1ccde269da8e6c9e5')
    tools = [Path(os.getenv('LUMEN_' + k, '')) for k in ('FFMPEG', 'FFPROBE')]
    import sys
    if sys.platform != 'darwin' or os.uname().machine != 'arm64':
        pytest.skip('Requires the pinned Apple Silicon pair')
    import pwd
    private = Path(pwd.getpwuid(os.getuid()).pw_dir) / 'Library/Application Support/CutCat/Tools/ffmpeg-7/bin'
    if tools != [private / 'ffmpeg', private / 'ffprobe']:
        pytest.skip('Requires the pinned Apple Silicon pair')
    if not all(p.resolve() == p and p.is_file() and not p.is_symlink() for p in tools):
        pytest.skip('Requires the pinned Apple Silicon pair')
    states = tuple(p.stat() for p in tools)
    if not all(0 < s.st_size <= 32*1024**2 for s in states):
        pytest.skip('Requires the pinned Apple Silicon pair')
    for p, expected in zip(tools, hashes, strict=True):
        with p.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                pytest.skip('Requires the pinned Apple Silicon pair')

    calls = []
    run = checker.aa._run

    def guard():
        for p, initial in zip(tools, states, strict=True):
            current = p.lstat()
            assert os.path.samestat(initial, current)
            assert initial.st_ctime_ns == current.st_ctime_ns and initial.st_size == current.st_size

    def observe(args, *pos, **kwargs):
        assert Path(args[0]) in tools
        out, err = run(args, *pos, **kwargs)
        assert not err.strip()
        calls.append((kwargs.get('input_data'), out))
        return out, err

    monkeypatch.setattr(checker.aa, '_run', observe)
    status = checker.check_pair(*map(str, tools), check=guard)
    assert status.available and status.version_line == 'ffmpeg version 7.1.5' and status.has_x264
    assert len(calls) == 7
    (original, mp4), (probed, json_bytes), (decoded, raw) = calls[4:]
    assert mp4 == probed == decoded and len(original) == len(raw) == 6912
    report = json.loads(json_bytes)
    assert len(report['streams']) == 1 and report['streams'][0]['codec_name'] == 'h264'
    assert [f['pts'] for f in report['frames']] == [0, 1000, 2000]
    assert original == raw  # exact on this known binary pair
    print(json.dumps(dict(sha256=[*hashes], mp4_bytes=len(mp4), raw_bytes=len(raw),
                          raw_sha256=hashlib.sha256(raw).hexdigest(), pts=[0, 1000, 2000],
                          time_base=report['streams'][0]['time_base'], max_error=0)))


@pytest.mark.parametrize('mismatch', ['runtime', 'build', 'row', 'duplicate', 'major'])
def test_reject_malformed_library_and_wrong_major_versions(tools, mismatch):
    pair, fixture, calls = tools
    for key in ('ff', 'fp'):
        if mismatch == 'duplicate':
            fixture[key] += b'libavcodec 61.19.101 / 61.19.101\n'
        else:
            before, after = {'runtime': (b'/ 61.19.101', b'/ 60.19.101'),
                             'build': (b'61.19.101 /', b'64.19.101 /'),
                             'row': (b'libavfilter', b'LIBAVFILTER'),
                             'major': (b'7.1.5', b'8.1.1')}[mismatch]
            fixture[key] = fixture[key].replace(before, after)
    assert checker.check_pair(*pair, check=lambda: None).reason == checker.RELEASE
    assert len(calls) < 3


@pytest.mark.parametrize('component', ['drawtext', 'libx264', 'aac', 'pcm_f32le'])
def test_codestream_and_filter_types_must_match(tools, component):
    pair, fixture, calls = tools
    if component == 'drawtext':
        fixture['filters'] = fixture['filters'].replace(b'drawtext V->V', b'drawtext A->A')
    else:
        fixture['codecs'] = b'\n'.join((b' S' + line[2:]) if component.encode() in line else line
                                       for line in fixture['codecs'].splitlines())
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.missing == (component,) and len(calls) == 4


@pytest.mark.parametrize('mode', ['error', 'width_float', 'duplicate_key', 'duplicate_frame'])
def test_report_exact_schema(mode, tools, monkeypatch):
    pair, fixture, _ = tools
    if mode == 'duplicate_key':
        real_run = checker.aa._run

        def run(args, *pos, **kwargs):
            output, err = real_run(args, *pos, **kwargs)
            if '-show_entries' in args:
                output = b'{"streams": [],' + output[1:]
            return output, err

        monkeypatch.setattr(checker.aa, '_run', run)
    elif mode == 'error':
        fixture['report']['error'] = {'message':'private data'}
    elif mode == 'width_float':
        fixture['report']['streams'][0]['width'] = 48.0
    else:
        fixture['report']['frames'].append(dict(pts=2000))
    result = checker.check_pair(*pair, check=lambda: None)
    assert not result.available and result.reason == checker.ROUNDTRIP
    assert 'private data' not in repr(result)

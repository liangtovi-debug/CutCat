"""Apple Silicon export regression. Keep FFV1 decoder and AV1 encoder flags separate."""
from fractions import Fraction
from pathlib import Path
import platform
import sys

import pytest

from lumen import media_process
from test_range_delivery_media import decode, engine, markers


@pytest.mark.parametrize('profile,codec', [('av1_8bit', 'av1'), ('h264_8bit', 'h264'),
                                            ('hevc_8bit', 'hevc')])
def test_graded_input_decoder_options_and_real_cut(engine, tmp_path, monkeypatch,
                                                    record_property, profile, codec):
    project, levels, pcm = markers(tmp_path)
    before = project.to_dict()
    original = media_process.Popen
    launches = []
    bounded = (codec == 'av1' and sys.platform == 'darwin'
               and platform.machine().lower() in ('arm64', 'aarch64'))

    def observe(cmd, *args, **kwargs):
        if '-progress' in cmd:
            launches.append(cmd)
            indices = [i for i, token in enumerate(cmd) if token == '-i']
            assert len(indices) == 3 and Path(cmd[indices[-1] + 1]).suffix == '.mkv'
            assert '-threads:v' not in cmd[:indices[1] + 2]
            options = cmd[indices[1] + 2:indices[2]]
            assert options == ['-protocol_whitelist', 'file,pipe'] + (['-threads:v', '1'] if bounded else [])
            if codec == 'av1':
                encode = cmd[indices[-1] + 2:]
                for flag, value in [('-threads:v', '4'), ('-row-mt', '1'), ('-c:v', 'libaom-av1'),
                                    ('-crf', '28'), ('-b:v', '0'), ('-lag-in-frames', '8')]:
                    assert encode.count(flag) == 1 and encode[encode.index(flag) + 1] == value
                assert '-usage' not in encode
            record_property('decoder_input', ' '.join(options))
        return original(cmd, *args, **kwargs)

    monkeypatch.setattr(media_process, 'Popen', observe)
    target = engine.render(project, tmp_path/'movie.mp4', export_profile=profile,
                           frame_window=(24, 48))
    assert len(launches) == 1 and before == project.to_dict()
    assert decode(target, project, (24, 48), Fraction(24), levels, pcm, record_property) == codec


@pytest.mark.parametrize('platform_name,machine,enabled', [
    ('darwin', 'arm64', True), ('darwin', 'aarch64', True), ('darwin', 'x86_64', False),
    ('win32', 'arm64', False), ('linux', 'aarch64', False)])
def test_single_decoder_platform_scope(platform_name, machine, enabled, monkeypatch):
    from lumen import render_command as rc
    monkeypatch.setattr(rc.sys, 'platform', platform_name)
    monkeypatch.setattr(rc.platform, 'machine', lambda: machine)
    assert rc.needs_serial_ffv1('av1_8bit') is enabled
    for key in ('h264_8bit', 'hevc_8bit', 'hevc_main10_vt', 'hevc_main10_sw', 'prores_422_hq_10bit'):
        assert not rc.needs_serial_ffv1(key)


@pytest.mark.parametrize('mode', ['inline', 'script', 'remap', 'movie'])
def test_constrain_only_owned_segments_across_input_rewrites(tmp_path, mode):
    from threading import Lock
    from lumen.render_command import render_command, _fits
    audio = str(tmp_path / 'source.mkv')
    n = 36 if mode in ('remap', 'movie') else 3
    generated = [str(tmp_path / ('test %d.mkv' % (i if mode == 'movie' else i % 2))) for i in range(n)]
    paths = [audio, *generated]
    inputs = ['-cpuflags', '0']
    for path in paths:
        inputs.extend(['-protocol_whitelist', 'file,pipe', '-i', path])
    graph = '[0:a:0]anull[out];' + ''.join(f'[{i+1}:V:0]nullsink;' for i in range(n))
    suffix = ['-threads:v', '4', 'result.mp4']
    command = render_command(['ffmpeg'], inputs, graph, suffix, tmp_path, Lock(),
                             force_file=mode=='script', serial_segments=set(generated))
    assert _fits(command) and command[-3:] == suffix and command[1:3] == ['-cpuflags', '0']
    assert ('-filter_complex' in command) == (mode == 'inline')
    if mode == 'movie':
        assert '-i' not in command and command.count('-threads:v') == 1
        stored = Path(command[command.index('-/filter_complex') + 1]).read_text()
        assert stored.count('dec_threads=1:format_opts=protocol_whitelist=') == len(paths)
        return
    indices = [i for i, token in enumerate(command) if token == '-i']
    assert [command[i + 1] for i in indices] == (list(dict.fromkeys(paths)) if mode == 'remap' else paths)
    assert indices[0] == 5 and command[3:5] == ['-protocol_whitelist', 'file,pipe']
    for i in indices[1:]:
        assert command[i-4:i] == ['-protocol_whitelist', 'file,pipe', '-threads:v', '1']
    assert command.count('-threads:v') == len(indices)


def test_thread_flags_are_included_in_command_budget(tmp_path, monkeypatch):
    from threading import Lock
    from lumen import render_command as rc
    inputs = ['-protocol_whitelist', 'file,pipe', '-i', 'graded.mkv']
    prefix = ['ffmpeg']
    graph = '[0:V:0]null[out]' + ' ' * 512
    suffix = ['-threads:v', '4', 'result.mp4']
    baseline = rc.render_command(prefix, inputs, graph, suffix, tmp_path, Lock())
    monkeypatch.setattr(rc, '_COMMAND_BUDGET', len(rc.list2cmdline(baseline)) + 1)
    assert rc._fits(baseline)
    cmd = rc.render_command(prefix, inputs, graph, suffix, tmp_path, Lock(), serial_segments={'graded.mkv'})
    assert rc._fits(cmd) and '-/filter_complex' in cmd and cmd[3:5] == ['-threads:v','1']

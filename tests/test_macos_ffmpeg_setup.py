"""Finder-like launch, media tool selection, and native setup guidance."""
import json
import os
from pathlib import Path
import shutil
import sys
import wave

import pytest

from lumen import ffmpeg_setup as setup, media, ffmpeg_check, sound_library


@pytest.fixture
def finder(tmp_path, monkeypatch):
    """Keep simulated prefixes, preferences and the shell path independent."""
    monkeypatch.setattr(setup, '_MACOS', True)
    monkeypatch.setattr(setup, 'FFMPEG_CONFIG_PATH', tmp_path / 'paths.json')
    monkeypatch.delenv('LUMEN_FFMPEG', raising=False)
    monkeypatch.delenv('LUMEN_FFPROBE', raising=False)
    monkeypatch.setenv('PATH', str(tmp_path / 'shell'))
    brew = tmp_path / 'Homebrew tools'
    monkeypatch.setattr(setup, '_BREW_PREFIXES', (brew,))
    monkeypatch.setattr(setup, '_PRIVATE_BIN', tmp_path / 'Application Support/CutCat/Tools/ffmpeg-7/bin')
    return brew


def _make_pair(directory):
    directory.mkdir(parents=True, exist_ok=True)
    pair = directory / 'ffmpeg', directory / 'ffprobe'
    for file in pair:
        file.write_bytes(b'fixture')
        file.chmod(0o755)
    return tuple(map(str, pair))


def _located():
    # Discovery must preserve the priority rules without authorizing a dummy.
    assert not media.ffmpeg_available()
    return tuple(shutil.which(path) if path else None for path in setup.passive_pair())


@pytest.mark.skipif(os.name == 'nt', reason='POSIX tool names and executable mode')
def test_finder_discovers_one_complete_pair_without_mutating_path(finder, monkeypatch):
    original = os.environ['PATH']
    default = _make_pair(finder / 'bin')
    pinned = _make_pair(finder / 'opt/ffmpeg@7/bin')
    assert _located() == pinned
    Path(pinned[1]).chmod(0o644)
    assert _located() == default
    Path(default[0]).unlink()
    assert _located() == (None, None)
    assert not media.ffmpeg_available()
    assert os.environ['PATH'] == original
    monkeypatch.setattr(setup, '_MACOS', False)
    Path(pinned[1]).chmod(0o755)
    assert _located() == (None, None)


def _private_tools():
    private = _make_pair(setup._PRIVATE_BIN)
    for directory in (setup._PRIVATE_BIN, *setup._PRIVATE_BIN.parents[:3]):
        directory.chmod(0o700)
    return private


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable mode and ownership')
@pytest.mark.parametrize('fault', ['symlink', 'writable', 'incomplete', 'foreign_owner', 'linked_dir'])
def test_user_private_pair_precedes_brew_only_when_safe_and_complete(finder, monkeypatch, fault):
    brew = _make_pair(finder / 'bin')
    private = _private_tools()
    assert _located() == private
    probe = Path(private[1])
    if fault == 'symlink':
        probe.unlink()
        probe.symlink_to(brew[1])
    elif fault == 'writable':
        probe.parent.chmod(0o777)
    elif fault == 'incomplete':
        probe.unlink()
    elif fault == 'linked_dir':
        alternate = probe.parent.rename(probe.parent.with_name('bin2'))
        probe.parent.symlink_to(alternate)
    else:
        # Simulate only a foreign-owned tool. Changing the process UID
        # would also make the test's preferences directory untrusted.
        original = Path.lstat
        def stat_as_foreign(p):
            info = original(p)
            if p == probe:
                return os.stat_result((*info[:4], info.st_uid + 1, *info[5:]))
            return info
        monkeypatch.setattr(Path, 'lstat', stat_as_foreign)
    assert _located() == brew


@pytest.mark.skipif(os.name == 'nt', reason='POSIX tool names and executable mode')
def test_environment_then_saved_then_shell_precede_finder_discovery(finder, tmp_path, monkeypatch):
    brew = _make_pair(finder / 'opt/ffmpeg@7/bin')
    _private_tools()
    shell = _make_pair(tmp_path / 'shell')
    assert _located() == shell
    saved = _make_pair(tmp_path / 'saved')
    setup.FFMPEG_CONFIG_PATH.write_text(json.dumps(dict(zip(('ffmpeg', 'ffprobe'), saved))))
    assert _located() == saved
    monkeypatch.setenv('LUMEN_FFMPEG', str(tmp_path / 'missing'))
    monkeypatch.setenv('LUMEN_FFPROBE', brew[1])
    assert _located() == (None, brew[1])
    assert not media.ffmpeg_available()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX tool names and executable mode')
def test_finder_does_not_mix_an_incomplete_shell_installation(finder, tmp_path):
    _make_pair(finder / 'opt/ffmpeg@7/bin')
    _private_tools()
    shell = _make_pair(tmp_path / 'shell')
    Path(shell[1]).unlink()
    assert _located() == (shell[0], None)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable mode')
def test_mac_rejects_non_executable_custom_tool_before_saving(finder, tmp_path):
    pair = _make_pair(tmp_path / 'chosen')
    Path(pair[0]).chmod(0o644)
    with pytest.raises(ValueError, match='executable'):
        setup.save_custom_ffmpeg_paths(*pair)
    assert not setup.FFMPEG_CONFIG_PATH.exists()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX Homebrew symlinks')
def test_real_finder_discovery_used_for_inspection_and_sound_import(tmp_path, monkeypatch):
    binaries = [shutil.which(tool()) for tool in (media.ffmpeg_binary, media.ffprobe_binary)]
    if not all(binaries):
        pytest.skip('External FFmpeg required')
    brew = tmp_path / 'Homebrew tools' / 'opt/ffmpeg@7/bin'
    brew.mkdir(parents=True)
    for name, binary in zip(('ffmpeg', 'ffprobe'), binaries):
        (brew / name).symlink_to(Path(binary).resolve(strict=True))
    monkeypatch.setattr(setup, '_MACOS', True)
    monkeypatch.setattr(setup, '_BREW_PREFIXES', (tmp_path / 'Homebrew tools',))
    private = setup._PRIVATE_BIN
    monkeypatch.setattr(setup, '_PRIVATE_BIN', tmp_path / 'missing')
    monkeypatch.setattr(setup, 'FFMPEG_CONFIG_PATH', tmp_path / 'paths.json')
    monkeypatch.delenv('LUMEN_FFMPEG', raising=False)
    monkeypatch.delenv('LUMEN_FFPROBE', raising=False)
    monkeypatch.setenv('PATH', str(tmp_path / 'empty'))
    assert setup.passive_pair() == (str(brew / 'ffmpeg'), str(brew / 'ffprobe'))
    assert not setup.inspect_ffmpeg_environment().available  # redirects outside the keg
    assert not media.ffmpeg_available()
    monkeypatch.setattr(setup, '_MACOS', sys.platform == 'darwin')
    monkeypatch.setattr(setup, '_PRIVATE_BIN', private)
    if sys.platform != 'darwin' or Path(binaries[0]).parent != private:
        # This host uses provisioned external tools instead of the private build.
        for key, value in zip(('LUMEN_FFMPEG', 'LUMEN_FFPROBE'), binaries):
            monkeypatch.setenv(key, value)
        if not any(os.getenv('LUMEN_' + n + '_SHA256') for n in ('FFMPEG', 'FFPROBE')):
            monkeypatch.setenv('PATH', str(Path(binaries[0]).parent))
            monkeypatch.delenv('LUMEN_FFMPEG')
            monkeypatch.delenv('LUMEN_FFPROBE')
    status = setup.inspect_ffmpeg_environment()
    assert status.available and status.major_version > 0, status
    assert (status.ffmpeg_path, status.ffprobe_path) == tuple(binaries)
    clip = tmp_path.resolve() / 'source.wav'
    with wave.open(str(clip), 'wb') as out:
        out.setparams((2, 2, 48000, 0, 'NONE', ''))
        out.writeframes(b'\0' * 4800 * 4)
    assert media.probe(clip).has_audio
    assert sound_library.import_sound(clip, clip.parent / 'library').sample_count == 4800


def test_setup_checks_actual_lists_and_rejects_an_invalid_probe(monkeypatch, tmp_path):
    # Include every required encoder and filter. Optional ones must only be
    # inferred from genuine capability rows, not configuration flags.
    ff, fp = str(tmp_path / 'encoder'), str(tmp_path / 'probe')
    build = (b' Copyright (c) test\nconfiguration: --enable-libx265 --enable-libvidstab\n'
             b'libavutil 59.39.100 / 59.39.100\nlibavcodec 61.19.101 / 61.19.101\n'
             b'libavformat 61.7.103 / 61.7.103\nlibavfilter 10.5.100 / 10.5.100\n')
    inventory = {
        (ff, '-version'): b'ffmpeg version 7.1' + build,
        (fp, '-version'): b'ffprobe version 7.1' + build,
        (ff, '-filters'): (b' ... rubberband A->A Time stretch\n ... vidstabdetect V->V Analyze\n'
                           + b''.join(f' ... {n} V->V Filter\n'.encode() for n in ffmpeg_check._FILTERS)),
        (ff, '-encoders'): (b' V....D libx264 H.264\n V..... prores Other ProRes\n V..... ffv1 FFV1\n'
                            b' V..... rawvideo Raw\n A..... aac AAC\n A..... pcm_f32le PCM'),
    }
    def run(command, *_, **kwargs):
        return inventory[command[0], command[-1]], b''
    monkeypatch.setattr(ffmpeg_check.aa, '_run', run)
    monkeypatch.setattr(ffmpeg_check, '_roundtrip', lambda *_: True)
    status = ffmpeg_check.check_pair(ff, fp, check=lambda: None)
    assert status.available and status.has_x264 and status.has_rubberband
    assert not status.has_prores and not status.has_x265 and not status.has_vidstab
    inventory[fp, '-version'] = b'unrecognized tool'
    assert not ffmpeg_check.check_pair(ff, fp, check=lambda: None).available


@pytest.mark.parametrize('locale', ['zh-CN', 'en'])
def test_mac_setup_guides_to_unextended_executables_and_lists_only_reported_encoders(
        finder, locale, monkeypatch):
    from types import SimpleNamespace
    from time import monotonic
    from PySide6.QtWidgets import QApplication
    from lumen import ui_ffmpeg_setup as dialog
    from lumen.i18n import set_locale, tr

    app = QApplication.instance() or QApplication([])
    set_locale(locale)
    monkeypatch.setattr(dialog, '_MACOS', True)
    def wait_for(condition):
        deadline = monotonic() + 3
        while not condition():
            app.processEvents()
            assert monotonic() < deadline

    monkeypatch.setattr(setup, 'passive_pair', lambda: ('', ''))
    widget = dialog.FFmpegSetupDialog(None)
    try:
        widget.show()
        app.processEvents()
        wait_for(widget.save_btn.isEnabled)
        assert widget.winget_btn.isHidden()
        assert 'Homebrew' in widget.details.text() and '.exe' not in widget.details.text()
        assert tr('Re-check') in widget.details.text()
        pair = _make_pair(finder / 'bin')
        def browse(_owner, _caption, _initial, file_filter, **kwargs):
            assert '*.exe' not in file_filter
            return pair[0], ''
        monkeypatch.setattr(dialog.QFileDialog, 'getOpenFileName', browse)
        widget._browse(widget.ffmpeg_edit, 'ffmpeg')
        assert (widget.ffmpeg_edit.text(), widget.ffprobe_edit.text()) == pair
        ready = setup.FFmpegStatus(True, *pair, 'ffmpeg version 7.1', 7, True, True, False, True, True)
        request = SimpleNamespace(mode='check', paths=pair, original=pair, digests=('a'*64, 'b'*64),
                                  active=True)
        monkeypatch.setattr(setup, 'prepare_pair', lambda **_kwargs: request)
        monkeypatch.setattr(setup, 'verify_pair', lambda req, **kwargs: SimpleNamespace(status=ready))
        widget.refresh()
        wait_for(widget.approve_btn.isEnabled)
        widget.approve_btn.click()
        wait_for(widget.save_btn.isEnabled)
        assert 'ProRes 10-bit: —' in widget.details.text()
    finally:
        widget.close()

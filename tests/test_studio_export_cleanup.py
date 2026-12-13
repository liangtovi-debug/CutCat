"""Export reports the file outcome even when a temporary file is locked."""
import json
from fractions import Fraction
from pathlib import Path

import pytest

from lumen import render
from test_studio_export_cancel import open_export
from test_studio_export_fps import source
from test_studio_export_resolution import app
from test_studio_paused_trim import pump
from test_studio_playback_integration import make_editor


@pytest.mark.parametrize('case', ['published', 'encoder_error', 'collision'])
def test_cleanup_preserves_real_export_outcome(app, make_editor, monkeypatch,
                                               tmp_path, caplog, case):
    page = make_editor()
    source(page, tmp_path, Fraction(25), 4)
    output = tmp_path / 'cleanup.mp4'
    seen = {}
    unlink = Path.unlink
    launch = render.subprocess.Popen
    publish = render.os.rename if render.os.name == 'nt' else render.os.link

    def start(args, *a, **kw):
        if '-progress' in args:
            seen['progress'] = Path(args[args.index('-progress') + 1])
            seen['staged'] = Path(args[-1])
            if case == 'encoder_error':
                args = [*args[:-1], '-cutcat_invalid_test_option', args[-1]]
        proc = launch(args, *a, **kw)
        if '-progress' in args:
            seen['process'] = proc
        return proc

    def publish_or_collide(src, dst, *a, **kw):
        if Path(dst) == output:
            output.write_bytes(b'keep another writer')
        return publish(src, dst, *a, **kw)

    def locked(path, *a, **kw):
        if path == seen.get('progress'):
            assert seen['process'].poll() is not None
            seen['cleanup_attempted'] = True
            if case == 'published':
                assert output.is_file()
            raise PermissionError('simulated progress deletion denied')
        return unlink(path, *a, **kw)

    monkeypatch.setattr(render.subprocess, 'Popen', start)
    monkeypatch.setattr(Path, 'unlink', locked)
    if case == 'collision':
        monkeypatch.setattr(render.os, 'rename' if render.os.name == 'nt' else 'link',
                            publish_or_collide)
    errors, notices = open_export(page, monkeypatch, output, lambda dialog: None)
    pump(app, lambda: not page.jobs, 'Export did not settle', timeout=12)
    assert seen['cleanup_attempted'] and not seen['staged'].exists()
    assert seen['progress'].exists()
    unlink(seen['progress'])
    if case == 'published':
        assert len(notices) == 1 and not errors
        result = render.subprocess.run([
            render.ffprobe_binary(), '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(output),
        ], capture_output=True, check=True, timeout=10)
        assert json.loads(result.stdout)['streams'][0]['nb_read_frames'] == '4'
    else:
        assert len(errors) == 1 and not notices
        if case == 'encoder_error':
            assert 'cutcat_invalid_test_option' in str(errors[0]) and not output.exists()
        else:
            assert 'overwriting is disabled' in str(errors[0])
            assert output.read_bytes() == b'keep another writer'
    assert caplog.messages.count('Could not remove export progress file (PermissionError).') == 1

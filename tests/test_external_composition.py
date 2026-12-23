"""Exercise the bridge contract with a synthetic, offline renderer double."""
from threading import Event
from pathlib import Path
from types import SimpleNamespace
import pytest

from lumen import ae_plugins
from lumen.media import ffmpeg_binary, probe


def test_external_composition_staging_and_cancel(tmp_path,monkeypatch):
    exe = tmp_path/'aerender.exe'
    exe.write_bytes(b'never executed')
    project = tmp_path/'sample.aep'
    project.write_bytes(b'stub')
    target = tmp_path/'composition.mov'
    calls = []
    def simulate(cmd,*,check_cancel,**kw):
        check_cancel()
        assert cmd[1:6]==['-project',str(project),'-comp','Demo','-output']
        assert Path(cmd[-1]).parent.parent==tmp_path and not target.exists()
        calls.append(cmd)
        ae_plugins.subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-f','lavfi','-i',
                           'color=blue:s=128x72:r=4:d=0.5','-c:v','libx264',cmd[-1]],check=True,timeout=20)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ae_plugins.subprocess,'run_cancellable',simulate)
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        ae_plugins.render_aep_via_aerender(exe,project,'Demo',target,cancel=stop)
    assert not calls
    assert ae_plugins.render_aep_via_aerender(exe,project,'Demo',target)==target
    assert probe(target).has_video
    with pytest.raises(FileExistsError):
        ae_plugins.render_aep_via_aerender(exe,project,'Demo',target)
    assert len(calls)==1 and project.read_bytes()==b'stub'
    assert not list(tmp_path.glob('.cutcat-ae-*'))

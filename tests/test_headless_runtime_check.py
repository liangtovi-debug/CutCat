"""The diagnostics path runs before Qt, including on a machine that cannot load Qt."""
import builtins
import json

import pytest

from lumen.main import main
from lumen import render_runtime as runtime


@pytest.mark.parametrize('status',['available','missing','error','bad_usage'])
def test_headless_main_reports_one_record_without_importing_qt(monkeypatch,capsys,status):
    original=builtins.__import__
    def imported(name,*a,**kw):
        assert not name.startswith('PySide6'), 'headless runtime check imported Qt'
        return original(name,*a,**kw)
    monkeypatch.setattr(builtins,'__import__',imported)
    def checker():
        if status=='error':
            raise ValueError('Inventory failed')
        if status=='bad_usage':
            pytest.fail('bad usage must not probe binaries')
        missing=('zscale',) if status=='missing' else ()
        return runtime.RenderRuntime('ffmpeg version fake',(),missing,('prores_ks',),(),
                                   '/local/程序 ffmpeg','/local/ffprobe')
    monkeypatch.setattr(runtime,'check_render_runtime',checker)
    args=['CutCat','--lumen-runtime-check']
    if status=='bad_usage': args.append('?')
    exit_code=main(args)
    stdout=capsys.readouterr().out
    assert len(stdout.splitlines())==1 and stdout.isascii()
    result=json.loads(stdout)
    assert exit_code==(0 if status=='available' else 2)
    if status in ('available','missing'):
        assert result['h264_components_listed'] is (status=='available')
        assert result['ffmpeg_path']=='/local/程序 ffmpeg'
    else:
        assert 'error' in result



def test_fresh_interpreter_neither_imports_qt_nor_loads_branding():
    from pathlib import Path
    import subprocess
    import sys
    code = """
import importlib.abc, sys
class NoQt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.startswith(('PySide6','lumen.branding','lumen.i18n')):
            raise RuntimeError('Unexpected UI import: '+fullname)
sys.meta_path.insert(0,NoQt())
from lumen.main import main
raise SystemExit(main(['CutCat','--lumen-runtime-check']))
"""
    run=subprocess.run([sys.executable,'-B','-c',code],cwd=Path(__file__).resolve().parents[1],
                       capture_output=True,text=True,timeout=30)
    assert run.returncode in (0,2) and not run.stderr
    result=json.loads(run.stdout)
    assert 'h264_components_listed' in result

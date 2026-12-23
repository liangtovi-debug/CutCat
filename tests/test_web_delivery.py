import base64
from copy import deepcopy
import hashlib
import re
import subprocess

from PySide6.QtWidgets import QFileDialog
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, CaptionStyle, Project
from lumen.render import ExportCancellation, RenderCancelled, RenderError
from lumen.web_delivery import export_web
from lumen.ui_web_delivery import start_web_export
from test_ui import window, app, pump_until


def _project():
    return Project(name='PRIVATE FILE', width=320, height=180, fps_num=24,
                   captions=[Caption('a', 0, 6, 'Start'), Caption('b', 6, 6, '<script>')],
                   caption_style=CaptionStyle(font_family='Arial',font_size=20,margin_bottom=24))


@pytest.mark.parametrize('kind', ['webm','html'])
def test_full_timeline_delivery(tmp_path, kind):
    project = _project()
    before = deepcopy(project)
    progress = []
    dest = tmp_path / ('剪辑.' + kind)
    output = export_web(project, dest, cancel=ExportCancellation(), progress=progress.append)
    assert dest == output and project == before and progress[-1] == 1
    with pytest.raises(RenderError):
        export_web(project, dest)
    if kind == 'html':
        page = dest.read_text('utf8')
        assert 'PRIVATE FILE' not in page and '&lt;script&gt;' in page and page.count('<script>') == 1
        assert page.count('<button data-time=') == 2 and 'data-time="0.250000000"' in page
        script = re.search(r'<script>(.*?)</script>', page, re.S).group(1)
        assert 'sha256-'+base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() in page
        output = tmp_path/'local.mp4'
        output.write_bytes(base64.b64decode(page.split('base64,', 1)[1].split('"', 1)[0],validate=True))
    info = probe(output)
    assert info.has_audio and info.has_video and info.width == 320 and info.height == 180
    if kind == 'webm':
        pcm = subprocess.check_output([ffmpeg_binary(),'-v','error','-i',str(output),'-vn',
                                       '-ar','48000','-ac','2','-f','s16le','-'])
        assert len(pcm) == 24000*4
    raw = subprocess.check_output([ffmpeg_binary(),'-v','error','-i',str(output),'-an',
                                   '-pix_fmt','gray','-f','rawvideo','-'])
    assert len(raw) == 12*320*180 and max(raw) > 150


def test_cancel_intermediate_before_publication(tmp_path):
    token = ExportCancellation()
    def cancel_after_render(progress):
        if progress >= .72:
            token.set()
    with pytest.raises(RenderCancelled):
        export_web(_project(), tmp_path/'never.webm', cancel=token, progress=cancel_after_render)
    assert not list(tmp_path.iterdir())


def test_html_window_uses_timeline_snapshot(tmp_path, window, app, monkeypatch):
    window.editor.project = _project()
    window.refresh()
    path = tmp_path / 'report.html'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *args, **kwargs:(str(path.with_suffix('')), ''))
    job = start_web_export(window,'html')
    assert job is not None
    pump_until(app, lambda: not window.jobs, timeout=40)
    assert path.exists() and 'data:video/mp4' in path.read_text('utf8')

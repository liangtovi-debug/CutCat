"""Video export validates the Mac destination before preparing any frames."""
import errno
from types import SimpleNamespace

import pytest

from lumen import render
from lumen.i18n import get_locale, set_locale, tr_error
from lumen.model import Project


UNSUPPORTED = 'This drive does not support safe video export. Choose an APFS drive or another location.'


@pytest.fixture
def engine():
    result = render.RenderEngine()
    try:
        yield result
    finally:
        result.close()


def fail(message):
    def unexpected(*args, **kwargs):
        pytest.fail(message)
    return unexpected


def test_unsupported_mac_volume_stops_before_encoder_check(engine, monkeypatch, tmp_path):
    out = tmp_path / 'movie.mp4'
    seen = []

    def reject(staged, published):
        assert staged.is_file() and staged.read_bytes() == b''
        assert published.parent == staged.parent and not published.exists()
        assert staged.parent.parent == tmp_path and published != out
        seen.append((staged, published))
        raise OSError(errno.ENOTSUP, 'fixture unsupported')

    monkeypatch.setattr(render, 'sys', SimpleNamespace(platform='darwin'), raising=False)
    monkeypatch.setattr(render, 'os', SimpleNamespace(link=reject))
    monkeypatch.setattr(render, 'ffmpeg_available', fail('destination must be verified before checking FFmpeg'))
    monkeypatch.setattr(engine, '_compile', fail('destination must be verified before compiling'))
    with pytest.raises(render.RenderError, match='Choose an APFS drive') as error:
        engine.render(Project(width=64, height=48), out, progress=fail('no render progress'))
    assert str(error.value) == UNSUPPORTED
    assert len(seen) == 1 and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(('platform', 'preview'), [('win32', False), ('linux', False), ('darwin', True)])
def test_preflight_does_not_run_for_other_platforms_or_internal_preview(engine, monkeypatch, tmp_path, platform, preview):
    monkeypatch.setattr(render, 'sys', SimpleNamespace(platform=platform), raising=False)
    monkeypatch.setattr(render, 'os', SimpleNamespace(link=fail('no destination probe')))
    monkeypatch.setattr(render, 'ffmpeg_available', lambda: False)
    with pytest.raises(render.RenderError) as error:
        engine.render(Project(width=64, height=48), tmp_path / 'movie.mp4', preview=preview)
    assert str(error.value) == 'Check FFmpeg and ffprobe in Help → FFmpeg Environment & Guided Setup.'
    assert list(tmp_path.iterdir()) == []


def test_cancel_during_mac_probe_stops_before_encoder_check(engine, monkeypatch, tmp_path):
    cancel = render.ExportCancellation()

    def link(staged, published):
        published.write_bytes(staged.read_bytes())
        cancel.set()

    monkeypatch.setattr(render, 'sys', SimpleNamespace(platform='darwin'), raising=False)
    monkeypatch.setattr(render, 'os', SimpleNamespace(link=link))
    monkeypatch.setattr(render, 'ffmpeg_available', fail('cancel must win before checking FFmpeg'))
    with pytest.raises(render.RenderCancelled):
        engine.render(Project(width=64, height=48), tmp_path / 'movie.mp4', cancel=cancel)
    assert list(tmp_path.iterdir()) == []


def test_existing_mac_destination_preserved_without_probe(engine, monkeypatch, tmp_path):
    out = tmp_path / 'movie.mp4'
    out.write_bytes(b'existing movie')
    monkeypatch.setattr(render, 'sys', SimpleNamespace(platform='darwin'), raising=False)
    monkeypatch.setattr(render, 'os', SimpleNamespace(link=fail('already rejected by collision check')))
    monkeypatch.setattr(render, 'ffmpeg_available', fail('collision must win before checking FFmpeg'))
    with pytest.raises(render.RenderError, match='Output already exists'):
        engine.render(Project(width=64, height=48), out)
    assert list(tmp_path.iterdir()) == [out] and out.read_bytes() == b'existing movie'


def test_mac_destination_error_explains_alternative_in_simplified_chinese():
    old = get_locale()
    try:
        set_locale('zh-CN')
        assert tr_error(UNSUPPORTED) == '\u6b64\u78c1\u76d8\u4e0d\u652f\u6301\u5b89\u5168\u5bfc\u51fa\u89c6\u9891\u3002\u8bf7\u9009\u62e9 APFS \u683c\u5f0f\u7684\u78c1\u76d8\u6216\u5176\u4ed6\u4f4d\u7f6e\u3002'
    finally:
        set_locale(old)

"""AV1 profile on the real Windows export path, with exact delivery geometry."""
import pytest

from test_studio_export_resolution import app, project, export, assert_picture
from test_studio_playback_integration import make_editor


@pytest.mark.parametrize('size', [(3840, 2160), (2160, 3840)])
def test_live_av1_export(app, project, monkeypatch, tmp_path, size):
    out = tmp_path / 'film.mp4'
    before = project.project.to_dict()
    revision = project.revision

    def select(dialog):
        index = dialog.profile_choice.findData('av1_8bit')
        assert index >= 0
        dialog.profile_choice.setCurrentIndex(index)
        assert 'AV1' in dialog.profile_detail.text()
        dialog.output_size_choice.setCurrentIndex(
            dialog.output_size_choice.findData(f'{size[0]}x{size[1]}'))

    video, audio, _ = export(app, project, monkeypatch, out, select)
    assert (video['codec_name'], video['codec_tag_string'], video['pix_fmt'],
            video['profile']) == ('av1', 'av01', 'yuv420p', 'Main')
    assert (video['width'], video['height']) == size
    assert video['nb_read_frames'] == '4' and video['avg_frame_rate'] == '25/1'
    assert video['sample_aspect_ratio'] == '1:1' and video['color_range'] == 'tv'
    assert video['color_primaries'] == video['color_transfer'] == video['color_space'] == 'bt709'
    assert audio['codec_name'] == 'aac' and audio['sample_rate'] == '48000'
    assert_picture(out, size[0] < size[1])
    assert project.project.to_dict() == before and project.revision == revision



def test_missing_libaom_never_starts_render_or_partially_writes(project, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from lumen import render

    engine = render.RenderEngine()
    real_run = render.subprocess.run
    calls = []

    def list_without_libaom(cmd, *args, **kwargs):
        if cmd[-1] == '-encoders':
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout=' V..... libaom-av1_extra\n V..... av1_nvenc\n')
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(render.subprocess, 'run', list_without_libaom)
    monkeypatch.setattr(engine, '_compile', lambda *_a, **_kw: pytest.fail('Project should not be rendered'))
    out = tmp_path / 'missing.mp4'
    try:
        with pytest.raises(render.RenderError, match='needs FFmpeg with libaom-av1'):
            engine.render(project.project, out, export_profile='av1_8bit')
    finally:
        engine.close()
    assert len(calls) == 1
    assert not out.exists() and not list(tmp_path.glob('.lumen-render-*'))


def test_invalid_av1_metadata_is_never_published(project, monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from lumen import render

    engine = render.RenderEngine()
    real_run = render.subprocess.run
    checks = []

    def produce_wrong_tag(cmd, *args, **kwargs):
        response = real_run(cmd, *args, **kwargs)
        if '-show_entries' in cmd and str(cmd[-1]).endswith('.mp4') and '.lumen-render-' in str(cmd[-1]):
            data = json.loads(response.stdout)
            assert data['streams'][0]['codec_tag_string'] == 'av01'
            data['streams'][0]['codec_tag_string'] = 'mp4v'
            checks.append(True)
            return SimpleNamespace(returncode=0, stdout=json.dumps(data))
        return response

    monkeypatch.setattr(render.subprocess, 'run', produce_wrong_tag)
    out = tmp_path / 'bad-tag.mp4'
    try:
        with pytest.raises(render.RenderError, match='No export was published'):
            engine.render(project.project, out, export_profile='av1_8bit')
    finally:
        engine.close()
    assert checks == [True]
    assert not out.exists() and not list(tmp_path.glob('.lumen-render-*'))


def test_av1_size_check_uses_selected_delivery_not_project(app, project):
    from lumen.i18n import set_locale
    from lumen.ui_color_export import ExportProfileDialog

    p = project.project
    p.width, p.height = 7680, 4320
    try:
        set_locale('zh-CN')
        dialog = ExportProfileDialog(p, include_resolution=True)
        dialog.show()
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData('av1_8bit'))
        assert '8 位' in dialog.profile_choice.currentText()
        dialog.continue_button.click()
        assert dialog.selected_settings is None
        assert '最高支持 4K UHD' in dialog.validation_notice.text()
        dialog.output_size_choice.setCurrentIndex(dialog.output_size_choice.findData('3840x2160'))
        assert dialog.validation_notice.isHidden()
        dialog.continue_button.click()
        assert dialog.selected_settings.output_size == (3840, 2160)
        assert (p.width, p.height) == (7680, 4320)
    finally:
        set_locale('en')


@pytest.mark.parametrize('extension, preview, message', [
    ('mov', False, 'must end in'),
    ('mp4', True, 'for export only'),
])
def test_av1_does_not_change_other_containers_or_preview(project, tmp_path, extension, preview, message):
    from lumen.render import RenderEngine, RenderError
    engine = RenderEngine()
    out = tmp_path / ('invalid.' + extension)
    try:
        with pytest.raises(RenderError, match=message):
            engine.render(project.project, out, export_profile='av1_8bit', preview=preview)
    finally:
        engine.close()
    assert not out.exists()

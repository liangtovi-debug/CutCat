"""Explicit Apple Log import remains asynchronous and relinking fails closed."""
import copy
from pathlib import Path
import pytest
from test_ui import app, window, pump_until
from lumen.model import Media
from lumen.i18n import set_locale
from PySide6.QtWidgets import QFileDialog


def source(path, **kwargs):
    return Media('log', str(path), 'Synthetic Apple Log', 1, 64, 64,
                 color_space='gbr', color_range='pc', color_primaries='bt2020',
                 input_encoding='apple_log_bt2020', **kwargs)


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_explicit_import_and_inspector_do_not_autodetect(window, app, tmp_path, monkeypatch, locale):
    import lumen.ui as ui
    set_locale(locale)
    path = tmp_path / 'synthetic.mkv'; path.write_bytes(b'synthetic')
    calls = []
    def inspect(path, **kwargs):
        calls.append(kwargs)
        return source(path)
    monkeypatch.setattr(ui, 'probe', inspect)
    window.import_paths([str(path)], input_encoding='apple_log_bt2020')
    pump_until(app, lambda: not window.jobs)
    assert calls == [{'input_encoding': 'apple_log_bt2020'}]
    window.bin.setCurrentRow(0); window.add_selected_media()
    assert window.selected_clip().grade.input_encoding == 'apple_log_bt2020'
    assert 'Apple Log' in window.input_color_status.text()
    assert 'BT.2020' in window.input_color_status.text()
    before = copy.deepcopy(window.project)
    window.input_encoding_choice.setCurrentIndex(window.input_encoding_choice.findData('rec709'))
    assert window.project == before and window.test_warnings
    assert window.input_encoding_choice.currentData() == 'apple_log_bt2020'
    window.refresh_input_color_controls()
    assert window.project == before


def test_default_media_cannot_be_reinterpreted_as_apple_by_dropdown(window, tmp_path):
    path=tmp_path/'sdr';path.write_bytes(b'sdr')
    window.editor.add_media(Media('sdr',str(path),'SDR',1,64,64))
    window.refresh();window.bin.setCurrentRow(0);window.add_selected_media()
    before=copy.deepcopy(window.project)
    window.input_encoding_choice.setCurrentIndex(window.input_encoding_choice.findData('apple_log_bt2020'))
    assert window.project==before and window.test_warnings
    assert window.input_encoding_choice.currentData()=='rec709'


def test_relink_preserves_explicit_profile_and_rejects_conflicting_tags(window,tmp_path,monkeypatch):
    import lumen.ui as ui
    original=tmp_path/'missing.mkv'
    window.editor.add_media(source(original));window.refresh();window.bin.setCurrentRow(0);window.add_selected_media()
    replacement=tmp_path/'replacement.mkv';replacement.write_bytes(b'fixture')
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a:(str(replacement),''))
    calls=[]
    def inspect(path, **kwargs):
        calls.append(kwargs)
        return source(path,color_transfer='bt709')
    monkeypatch.setattr(ui,'probe',inspect)
    before=copy.deepcopy(window.project)
    window.relink_dialog()
    assert window.project==before and window.test_warnings
    assert calls==[{'input_encoding':'apple_log_bt2020'}]
    monkeypatch.setattr(ui,'probe',lambda path,**kwargs:source(path))
    window.relink_dialog()
    assert window.project.media[0].path==str(replacement)
    assert window.project.media[0].input_encoding=='apple_log_bt2020'
    assert window.project.media[0].color_transfer=='unknown'
    assert window.project.clips[0].grade.input_encoding=='apple_log_bt2020'
    assert not window.editor.can_undo


def test_apple_log_errors_are_localized_without_raw_diagnostics():
    from lumen.i18n import tr_error
    set_locale('zh-CN')
    text = tr_error('Experimental Apple Log input does not support active stabilization.')
    assert '防抖' in text and 'Technical' not in text
    text = tr_error('Cannot inspect media: Experimental Apple Log RGB requires full-range RGB16 and RGB matrix metadata.')
    assert '全范围' in text and 'requires' not in text
    assert '素材区点击「Apple Log 1」按钮导入' in tr_error(
        'Apple Log 1 metadata detected. Use Import Apple Log 1 (experimental) in the media bin.')
    assert '先将视频转换为 SDR Rec.709' in tr_error(
        'Apple Log 2 metadata detected. Convert the video to SDR Rec.709 before importing.')
    conflict = 'Experimental Apple Log 1 cannot read a source tagged as Apple Log 2.'
    for prefix in ('Cannot inspect media: ', 'Cannot interpret source color metadata: '):
        text = tr_error(prefix + conflict)
        assert '素材标记为 Apple Log 2' in text
        assert 'cannot read' not in text and 'Technical' not in text


def test_import_action_keeps_experimental_badge_and_tooltips_on_language_switch(window):
    for locale in ('en', 'zh-CN', 'en'):
        set_locale(locale)
        assert '\n' not in window.import_apple_log_button.text()
        assert 'Apple Log 1' in window.import_apple_log_button.text()
        assert 'BT.2020' in window.apple_log_import_badge.text()
        assert window.apple_log_import_badge.wordWrap()
        warning = window.apple_log_import_badge.toolTip()
        assert warning and window.import_apple_log_button.toolTip().endswith(warning)
        assert window.import_apple_log_button.toolTip().startswith('Apple Log 1')
        expected = 'experimental' if locale == 'en' else '实验性'
        assert expected in window.apple_log_import_badge.text()


def test_tagged_prores_ordinary_import_points_to_real_apple_log_button(window, app, tmp_path, monkeypatch):
    import subprocess
    from lumen.i18n import get_locale
    from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, ffmpeg_available, ffmpeg_binary
    if not ffmpeg_available():
        pytest.skip("FFmpeg/ffprobe required")
    encoder = ffmpeg_binary()
    encoders = subprocess.check_output([encoder, "-hide_banner", "-encoders"], timeout=15)
    if not any(row.split()[1:2] == [b"prores_ks"] for row in encoders.splitlines()):
        pytest.skip("FFmpeg lacks prores_ks")
    path = tmp_path / "合成测试.mov"
    subprocess.run([encoder, "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30",
                    "-vf", "format=yuv422p10le,setparams=range=limited:color_primaries=bt2020:colorspace=bt2020nc:color_trc=unknown",
                    "-frames:v", "3", "-c:v", "prores_ks", "-threads", "1", "-pix_fmt", "yuv422p10le",
                    "-color_primaries", "bt2020", "-colorspace", "bt2020nc", "-color_range", "tv",
                    "-metadata", f"{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}",
                    "-movflags", "+use_metadata_tags+write_colr", str(path)], check=True, timeout=15)
    previous = get_locale()
    try:
        set_locale("zh-CN")
        window.import_paths([str(path)])
        pump_until(app, lambda: window.import_job is None)
        assert not window.project.media
        assert "素材区点击「Apple Log 1」按钮导入" in window.test_warnings[-1]
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: ([str(path)], ""))
        window.test_warnings.clear()
        window.import_apple_log_button.click()
        pump_until(app, lambda: window.import_job is None)
        assert not window.test_warnings
        [media] = window.project.media
        assert (media.input_encoding, media.color_range) == ("apple_log_bt2020", "tv")
        window.bin.setCurrentRow(0)
        window.add_selected_media()
        assert window.selected_clip().grade.input_encoding == "apple_log_bt2020"
    finally:
        set_locale(previous)

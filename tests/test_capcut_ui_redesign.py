"""End-to-end UI tests for the CapCut-style Clip, Audio, Captions, Effects, Transitions & Menu redesign."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.media import ffmpeg_binary, probe
from lumen.ui_asset_gallery import ITEM_ENABLED
from lumen.ui_video_transition import VideoTransitionDialog
from test_ui import app, window, populate


def _make_audio_wav(path: Path) -> Path:
    res = subprocess.run([
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=2.0',
        '-c:a', 'pcm_s16le', str(path),
    ], capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def _click_gallery_row(view, row: int, app):
    item = view.item(row)
    assert item is not None
    view.scrollToItem(item)
    app.processEvents()
    pos = view.visualItemRect(item).center()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    app.processEvents()


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= ch <= '\u9fff' for ch in text)


def test_clip_quick_tools_and_color_look_gallery(window, app, tmp_path):
    w = window
    w.resize(1440, 930)
    w.show()
    populate(w, tmp_path)
    app.processEvents()

    # Clip quick tools: 8 cards, gizmo toggles on/off and highlights playing_id, copy enables paste
    tools = w.clip_quick_tools
    assert tools.count() == 8
    keys = [tools.item(i).data(Qt.ItemDataRole.UserRole) for i in range(tools.count())]
    assert keys == ['gizmo', 'speed_ramp', 'pip', 'motion', 'freeze', 'reverse', 'copy_attr', 'paste_attr']
    assert tools.item(7).data(ITEM_ENABLED) is False  # paste_attr disabled until copy

    # Drag-out cancel on action tile must not trigger gizmo
    r0 = tools.visualItemRect(tools.item(0)).center()
    r1 = tools.visualItemRect(tools.item(1)).center()
    QTest.mousePress(tools.viewport(), Qt.MouseButton.LeftButton, pos=r0)
    QTest.mouseRelease(tools.viewport(), Qt.MouseButton.LeftButton, pos=r1)
    assert not w.canvas_gizmo_button.isChecked()

    # Normal click on gizmo tile toggles canvas gizmo and sets active border
    _click_gallery_row(tools, 0, app)
    assert w.canvas_gizmo_button.isChecked()
    assert tools.playing_id == 'gizmo'
    _click_gallery_row(tools, 0, app)
    assert not w.canvas_gizmo_button.isChecked()
    assert tools.playing_id == ''

    # Click Copy style -> enables Paste style immediately
    _click_gallery_row(tools, 6, app)
    assert tools.item(7).data(ITEM_ENABLED) is True

    # Check every installed color look, then apply Anime Vibrant with one click.
    w.inspector_tabs.setCurrentIndex(1)
    app.processEvents()
    assert w.color_preset_choice.isHidden()
    looks = w.color_look_gallery
    from lumen.color_look_presets import COLOR_LOOK_LABELS
    assert looks.count() == len(COLOR_LOOK_LABELS) == 22
    ids = [looks.item(i).data(Qt.ItemDataRole.UserRole) for i in range(looks.count())]
    assert set(ids) == set(COLOR_LOOK_LABELS)
    assert ids == [w.color_preset_choice.itemData(i) for i in range(1,w.color_preset_choice.count())]
    assert ids[0] == 'anime_vibrant' and ids[-1] == 'neutral'
    before = w.revision
    _click_gallery_row(looks, 0, app)
    assert w.revision == before + 1
    assert w.selected_clip().grade.saturation == pytest.approx(1.32)
    assert looks.currentRow() == 0

    # Switch to Chinese -> every card title localized
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()
    assert all(_has_cjk(tools.item(i).text()) for i in range(tools.count()))
    assert all(_has_cjk(looks.item(i).text()) for i in range(looks.count()))


def test_audio_tools_gallery_and_quick_level_pills(window, app, tmp_path):
    w = window
    w.resize(1440, 930)
    w.show()
    wav = _make_audio_wav(tmp_path / 'music.wav')
    media = probe(str(wav)); media.id = 'm_bgm'
    w.editor.add_media(media)
    clip = w.editor.add_clip(media.id, 2, start=0)
    w.changed()
    w.select_clip(clip.id)
    w.side_tabs.setCurrentWidget(w.audio_panel)
    app.processEvents()

    assert w.audio_gain_preset.isHidden()
    assert not w.audio_normalize_btn.isVisible()
    gallery = w.audio_tools_gallery
    assert gallery.count() == 8
    keys = [gallery.item(i).data(Qt.ItemDataRole.UserRole) for i in range(gallery.count())]
    assert keys == ['normalize', 'duck', 'beat', 'silence', 'gain_curve', 'separate', 'loudness', 'sound_lib']
    assert gallery.item(0).data(ITEM_ENABLED) is True
    assert gallery.item(1).data(ITEM_ENABLED) is True  # Auto-duck enabled on audio track

    # Quick level pills update clip gain and highlight active pill
    w.audio_gain_pills[-6.0].click()
    app.processEvents()
    assert w.selected_clip().gain_db == pytest.approx(-6.0)
    assert w.audio_gain_pills[-6.0].isChecked()
    assert not w.audio_gain_pills[0.0].isChecked()

    # Clicking SFX lib jumps directly to Sounds tab
    _click_gallery_row(gallery, 7, app)
    assert w.side_tabs.currentWidget() is w.sounds_panel

    # Chinese localization
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()
    assert all(_has_cjk(gallery.item(i).text()) for i in range(gallery.count()))


def test_captions_quick_tools_style_and_animation_galleries(window, app):
    w = window
    w.resize(1440, 930)
    w.show()
    w.side_tabs.setCurrentIndex(1)
    app.processEvents()

    assert w.caption_style_preset.isHidden()
    assert w.caption_animation.isHidden()
    assert w.caption_quick_tools.count() == 4
    assert w.caption_style_gallery.count() == 16
    assert w.caption_anim_gallery.count() == 10

    # Clicking New text creates a caption immediately at playhead
    assert len(w.project.captions) == 0
    _click_gallery_row(w.caption_quick_tools, 0, app)
    assert len(w.project.captions) == 1

    # Clicking Viral Yellow style card updates caption style in 1 undo step, second click is no-op
    before = w.revision
    _click_gallery_row(w.caption_style_gallery, 0, app)
    assert w.revision == before + 1
    assert w.project.caption_style.color.upper() == '#FFE600'
    assert w.project.caption_style.animation == 'pop_in'
    assert w.caption_anim_gallery.currentRow() == 4  # synced to pop_in
    _click_gallery_row(w.caption_style_gallery, 0, app)
    assert w.revision == before + 1

    # Selecting Typewriter animation card syncs hidden combo and enables frame spinbox
    _click_gallery_row(w.caption_anim_gallery, 5, app)
    assert w.caption_animation.currentData() == 'typewriter'
    assert w.caption_animation_frames.isEnabled()

    # Chinese localization
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()
    assert all(_has_cjk(w.caption_quick_tools.item(i).text()) for i in range(w.caption_quick_tools.count()))
    assert all(_has_cjk(w.caption_style_gallery.item(i).text()) for i in range(w.caption_style_gallery.count()))
    assert all(_has_cjk(w.caption_anim_gallery.item(i).text()) for i in range(w.caption_anim_gallery.count()))


def test_effects_category_filtering_and_transition_gallery(window, app, tmp_path):
    w = window
    w.resize(1440, 930)
    w.show()
    populate(w, tmp_path)
    w.side_tabs.setCurrentWidget(w.clip_effects_panel)
    app.processEvents()

    def visible_effects():
        return [w.effect_gallery.item(i).data(Qt.ItemDataRole.UserRole) for i in range(w.effect_gallery.count())]

    all_effects = [w.effect_kind.itemData(i) for i in range(w.effect_kind.count())]
    assert len(set(all_effects)) == len(all_effects) == 23
    assert visible_effects() == all_effects
    w.effect_cat_buttons['portrait_fx'].click()
    app.processEvents()
    portrait = set(visible_effects())
    assert w.effect_gallery.count() == 6
    assert portrait == {
        'chroma_key_green', 'chroma_key_blue', 'chroma_key:#00b140',
        'portrait_glow', 'portrait_silhouette', 'portrait_cutout',
    }

    # Clicking card #3 in filtered Portrait FX selects portrait_glow and adds the exact kind
    _click_gallery_row(w.effect_gallery, 3, app)
    assert w.effect_kind.currentData() == 'portrait_glow'
    w.add_clip_effect()
    assert [e.kind for e in w.project.clips[0].effects] == ['portrait_glow']

    w.effect_cat_buttons['video_fx'].click()
    app.processEvents()
    assert w.effect_gallery.count() == 17
    assert set(visible_effects()) == set(all_effects) - portrait
    assert {'sepia_tone','monochrome','sharpen','saturation_boost','negative'} <= set(visible_effects())

    w.effect_cat_buttons['all'].click()
    app.processEvents()
    assert visible_effects() == all_effects

    # Add an adjacent video clip to test VideoTransitionDialog visual gallery & category pills
    c0 = w.project.clips[0]
    c1 = w.editor.add_clip(c0.media_id, c0.track, start=c0.end)
    w.changed()
    w.select_clip(c0.id)
    w.toggle_clip_selection(c1.id)
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()

    dlg = VideoTransitionDialog(w)
    try:
        dlg.show()
        app.processEvents()
        assert dlg.kind_choice.isHidden()
        assert dlg.transition_gallery.count() == 19
        assert all(_has_cjk(dlg.transition_gallery.item(i).text()) for i in range(dlg.transition_gallery.count()))
        dlg.transition_cat_buttons['zoom'].click()
        app.processEvents()
        assert dlg.transition_gallery.count() == 3
        _click_gallery_row(dlg.transition_gallery, 0, app)
        assert dlg.kind_choice.currentData() in {'flash_zoom', 'zoom_in', 'zoom_out'}
        dlg.transition_cat_buttons['all'].click()
        app.processEvents()
        assert dlg.transition_gallery.count() == 19
    finally:
        dlg.close()


def test_menus_and_narrow_320px_zero_horizontal_scroll(window, app, tmp_path):
    w = window
    w.resize(1440, 930)
    w.show()
    populate(w, tmp_path)
    w.set_ui_language('zh-CN', persist=False)
    app.processEvents()

    menu_titles = [a.text() for a in w.menuBar().actions()]
    assert menu_titles[:5] == ['文件', '编辑', '播放', '时间线', '颜色']

    # Narrow 320px right inspector must have 0 horizontal scroll across all redesigned panels
    w.main_split.setSizes([260, 840, 320])
    app.processEvents()
    for tab_idx in range(w.side_tabs.count()):
        w.side_tabs.setCurrentIndex(tab_idx)
        page = w.side_tabs.widget(tab_idx)
        if tab_idx == 0:
            for sub_idx in range(w.inspector_tabs.count()):
                w.inspector_tabs.setCurrentIndex(sub_idx)
                for _ in range(4):
                    app.processEvents()
                assert page.horizontalScrollBar().maximum() == 0, f'Clip subtab {sub_idx} overflowed at 320px'
        else:
            for _ in range(4):
                app.processEvents()
            if hasattr(page, 'horizontalScrollBar'):
                assert page.horizontalScrollBar().maximum() == 0, f'Side tab {tab_idx} overflowed at 320px'

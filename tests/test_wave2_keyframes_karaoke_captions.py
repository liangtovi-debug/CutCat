"""Wave 2 tests: Unified Timeline Keyframe & Bezier Curve Dock + Multi-Layer Karaoke / Bubble / Shadow Captions."""
from __future__ import annotations

import subprocess
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.caption_render import caption_filters
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, CaptionStyle, Clip, Project
from lumen.render import RenderEngine
from lumen.ui import MainWindow


def test_caption_style_karaoke_bubble_shadow_roundtrip_and_render(tmp_path):
    # Legacy defaults stay omitted from to_dict()
    p_default = Project()
    d0 = p_default.to_dict()['caption_style']
    assert 'box_enabled' not in d0 and 'shadow_enabled' not in d0 and 'karaoke_highlight_color' not in d0

    src = tmp_path / 'bg.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'color=c=#182030:s=320x180:r=24:d=0.5',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(src),
    ], check=True)
    m = probe(src)
    style = CaptionStyle(
        font_family='Arial', font_size=24, color='#FFFFFF', outline_color='#000000',
        animation='karaoke', box_enabled=True, shadow_enabled=True, karaoke_highlight_color='#FFD84D',
    )
    project = Project(
        width=320, height=180, fps_num=24, fps_den=1, media=[m],
        clips=[Clip(id='v1', media_id=m.id, track=0, start=0, duration=12, source_in=0)],
        captions=[
            Caption(id='cap1', start=0, duration=12, text='Hello World', layer=0),
            Caption(id='cap2', start=2, duration=8, text='Top Title', layer=1, pos_y=0.18),
        ],
        caption_style=style,
    )
    # Round-trip serialization preserves all new fields
    reloaded = Project.from_dict(project.to_dict())
    assert reloaded.caption_style.animation == 'karaoke'
    assert reloaded.caption_style.box_enabled is True
    assert reloaded.caption_style.shadow_enabled is True
    assert reloaded.caption_style.karaoke_highlight_color == '#FFD84D'

    # Filter compilation emits box=1, shadowcolor, and multiple karaoke highlight drawtext stages
    fcache = tmp_path / 'fcache'
    fcache.mkdir()
    filters = caption_filters(project, fcache)
    joined = '\n'.join(filters)
    assert 'box=1' in joined and 'shadowcolor=' in joined and '#FFD84D' in joined

    # Real FFmpeg render succeeds cleanly
    out = tmp_path / 'karaoke.mp4'
    engine = RenderEngine()
    try:
        engine.render(project, out)
    finally:
        engine.close()
    assert probe(out).has_video


def test_unified_keyframe_dock_and_bezier_presets(tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    app = QApplication.instance() or QApplication([])

    src = tmp_path / 'clip.mp4'
    subprocess.run([
        ffmpeg_binary(), '-y', '-v', 'error',
        '-f', 'lavfi', '-i', 'color=c=#223344:s=320x180:r=24:d=1.0',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(src),
    ], check=True)
    w = MainWindow()
    try:
        m = probe(src)
        w.edit(lambda: w.editor.import_media_batch([m]))
        w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        app.processEvents()
        clip = w.project.clips[0]
        w.select_clip(clip.id)
        app.processEvents()

        # Open Keyframe & Curve Dock
        w.show()
        w.keyframe_dock_button.click()
        app.processEvents()
        assert not w.keyframe_dock.isHidden() and w.keyframe_dock.isVisible()

        # Add motion keyframe at frame 0 & frame 10 -> apply Expo Whip bezier preset
        w.seek_frame(0)
        w.keyframe_dock.add_key_at_playhead()
        w.seek_frame(10)
        w.keyframe_dock.add_key_at_playhead()
        app.processEvents()
        assert len(w.selected_clip().motion_keyframes) == 2

        w.keyframe_dock.bezier_preset_buttons['expo_whip'].click()
        app.processEvents()
        assert w.selected_clip().motion_keyframes[-1].interpolation.startswith('bezier(')

        # Switch to Volume property & add audio gain keyframe
        w.keyframe_dock.select_property('gain')
        w.keyframe_dock.add_key_at_playhead()
        app.processEvents()
        assert len(w.selected_clip().audio_gain_keyframes) == 1

        # Remove keyframe cleanly
        w.keyframe_dock.remove_key_at_playhead()
        app.processEvents()
        assert len(w.selected_clip().audio_gain_keyframes) == 0

        # Toggle caption karaoke + box + shadow controls in Captions panel
        w.caption_box_enabled.setChecked(True)
        w.caption_shadow_enabled.setChecked(True)
        idx = w.caption_animation.findData('karaoke')
        assert idx >= 0
        w.caption_animation.setCurrentIndex(idx)
        w.apply_caption_style()
        app.processEvents()
        assert w.project.caption_style.animation == 'karaoke'
        assert w.project.caption_style.box_enabled is True
        assert w.project.caption_style.shadow_enabled is True
    finally:
        w.dirty = False
        w.close()

"""Tests for Selective Copy & Paste Clip Attributes engine and dialog."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.clip_motion import ClipMotionKeyframe, format_bezier_interpolation
from lumen.i18n import set_locale
from lumen.model import Clip, ClipComposite, ClipEffect, ClipTransform, Grade, Media, Project
from lumen.paste_attributes import (
    build_attribute_updates,
    capture_clip_attributes,
    fit_motion_keyframes_to_duration,
)
from lumen.ui import MainWindow
from lumen.ui_command_palette import collect_palette_actions
from lumen.ui_paste_attributes import PasteAttributesDialog


def test_fit_motion_keyframes_proportionally_scales_and_clamps():
    whip = format_bezier_interpolation(0.16, 1.0, 0.30, 1.0)
    keys = [
        ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.15, opacity=1.0, interpolation=whip),
        ClipMotionKeyframe(frame=50, x=10.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
        ClipMotionKeyframe(frame=99, x=0.0, y=0.0, scale=1.02, opacity=1.0, interpolation='linear'),
    ]
    scaled = fit_motion_keyframes_to_duration(keys, source_duration=100, target_duration=21)
    assert [k.frame for k in scaled] == [0, 10, 20]
    assert scaled[0].interpolation == whip
    assert scaled[1].x == 10.0

    tiny = fit_motion_keyframes_to_duration(keys, source_duration=100, target_duration=1)
    assert [k.frame for k in tiny] == [0]


def test_video_without_audio_cannot_overwrite_target_gain_and_fades(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec')
    try:
        video = Media(id='silent', path='silent.mp4', name='Video only', duration=2,
                      width=160, height=120, has_video=True, has_audio=False)
        audio = Media(id='sound', path='sound.wav', name='Audio only', duration=2,
                      has_video=False, has_audio=True)
        w.editor.add_media(video)
        w.editor.add_media(audio)
        source = Clip('source', video.id, 0, 0, 0, 8)
        target = Clip('target', audio.id, 2, 0, 0, 8, gain_db=-12.0, fade_in=2, fade_out=3)
        w.project.clips = [source, target]
        w.changed()
        w.select_clip(source.id)
        w.copy_selected_clip_attributes()
        w.select_clip(target.id)

        updates = build_attribute_updates(
            w.project, [target], w._attr_snapshot, include_audio=True,
        )
        assert updates == {}
        dialog = PasteAttributesDialog(w, w._attr_snapshot)
        assert not dialog.chk_audio.isEnabled()
        assert not dialog.chk_audio.isChecked()
        assert not dialog.apply_btn.isEnabled()
        revision = w.revision
        dialog._apply()
        assert w.revision == revision
        clip = w.selected_clip()
        assert (clip.gain_db, clip.fade_in, clip.fade_out) == (-12.0, 2, 3)
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_selective_batch_paste_dialog_same_track_and_single_undo(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        actions = collect_palette_actions(w)
        assert any('粘贴' in kw and '属性' in kw for _, kw, _ in actions)

        m = Media(id='m1', path='anime.mp4', name='云之彼端 1080P.mp4', duration=12.0,
                  width=1280, height=720, fps_num=30, fps_den=1, has_video=True, has_audio=True)
        w.editor.add_media(m)
        c1 = Clip(
            'c1', 'm1', 0, 0, 0, 100,
            grade=Grade(enabled=True, linear_exposure=0.35),
            effects=[
                ClipEffect('e1', 'portrait_soften', 0.45, True, 1.1, 1.0),
                ClipEffect('e2', 'film_grain', 0.30, True, 1.0, 1.0),
            ],
            transform=ClipTransform(x=320.0, y=180.0, scale=0.36),
            composite=ClipComposite(transparent_outside_transform=True, opacity=0.9),
            motion_keyframes=[
                ClipMotionKeyframe(frame=0, x=0.0, y=0.0, scale=1.12, opacity=1.0,
                                   interpolation=format_bezier_interpolation(0.16, 1.0, 0.30, 1.0)),
                ClipMotionKeyframe(frame=99, x=0.0, y=0.0, scale=1.0, opacity=1.0, interpolation='linear'),
            ],
            gain_db=-6.0, fade_in=15, fade_out=15,
        )
        c2 = Clip('c2', 'm1', 0, 100, 100, 30, grade=Grade(enabled=True, linear_exposure=-0.2))
        c3 = Clip('c3', 'm1', 0, 130, 130, 20, grade=Grade(enabled=True, linear_exposure=0.1))
        w.project.clips = [c1, c2, c3]
        w.changed()
        w.select_clip('c1')

        # Copy attributes from c1
        w.copy_selected_clip_attributes()
        snap = w._attr_snapshot
        assert snap is not None and len(snap.effects) == 2

        # Open dialog: paste ONLY Effects + Transform/PiP + Motion to "All other clips on the same track"
        dlg = PasteAttributesDialog(w, snap)
        dlg.scope_combo.setCurrentIndex(1)  # same_track -> c2, c3
        dlg.chk_grade.setChecked(False)
        dlg.chk_effects.setChecked(True)
        dlg.chk_transform.setChecked(True)
        dlg.chk_motion.setChecked(True)
        assert dlg.chk_audio.isEnabled()
        dlg.chk_audio.setChecked(True)
        assert dlg.apply_btn.isEnabled()
        dlg._apply()

        p_c2 = next(c for c in w.project.clips if c.id == 'c2')
        p_c3 = next(c for c in w.project.clips if c.id == 'c3')

        # Grades stayed untouched because chk_grade was unchecked!
        assert p_c2.grade.linear_exposure == pytest.approx(-0.2)
        assert p_c3.grade.linear_exposure == pytest.approx(0.1)

        # Effects copied with unique IDs per clip
        assert [e.kind for e in p_c2.effects] == ['portrait_soften', 'film_grain']
        assert [e.kind for e in p_c3.effects] == ['portrait_soften', 'film_grain']
        all_fx_ids = {e.id for c in w.project.clips for e in c.effects}
        assert len(all_fx_ids) == 6

        # Transform/PiP + duration-fitted motion + clamped audio fades applied
        assert p_c2.composite.transparent_outside_transform is True
        assert p_c2.motion_keyframes[-1].frame == 29
        assert p_c3.motion_keyframes[-1].frame == 19
        assert p_c3.gain_db == pytest.approx(-6.0)
        assert p_c3.fade_in == 15 and p_c3.fade_out == 5  # clamped to duration=20!

        # Single atomic Undo reverts BOTH c2 and c3 together
        w.undo()
        p_c2 = next(c for c in w.project.clips if c.id == 'c2')
        p_c3 = next(c for c in w.project.clips if c.id == 'c3')
        assert not p_c2.effects and not p_c3.effects
        assert not p_c2.motion_keyframes and not p_c3.motion_keyframes
        assert p_c3.gain_db == pytest.approx(0.0)
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()

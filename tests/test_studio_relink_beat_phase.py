
from dataclasses import replace
from pathlib import Path
import shutil
import time
import wave

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.media import probe
from lumen.model import Clip, Project
from test_studio_beat_offset import rendered_onsets
from test_studio_embedded_beat_move import detect
from test_studio_playback_integration import app, make_editor


def pulse_pcm(path, shift):
    sr = 48000
    samples = np.zeros(12 * sr, dtype="<i2")
    pulse = (18000 * np.sin(2 * np.pi * 100 * np.arange(2400) / sr)).astype("<i2")
    for index in range(22):
        at = round((.25 + index * .5 + shift) * sr)
        samples[at:at + len(pulse)] = pulse
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())


@pytest.mark.parametrize("shift,choice", [
    (0., "keep"), (.13, "clear"), (.13, "cancel"), (.13, "stale"), (.13, "remount"), (.13, "replacement-moved"),
])
def test_equal_offset_relink_requires_explicit_beat_choice(
        app, make_editor, monkeypatch, tmp_path, shift, choice):
    original = tmp_path / "original.wav"
    replacement = tmp_path / "replacement.wav"
    other_file = tmp_path / "other.wav"
    pulse_pcm(original, 0)
    if shift:
        pulse_pcm(replacement, shift)
    else:
        shutil.copyfile(original, replacement)
    shutil.copyfile(original, other_file)
    assert original.stat().st_size == replacement.stat().st_size
    assert (original.read_bytes() == replacement.read_bytes()) is (shift == 0)
    source, candidate = probe(original), probe(replacement)
    assert (source.duration, source.audio_offset, source.has_video, source.has_audio) == (
        candidate.duration, candidate.audio_offset, candidate.has_video, candidate.has_audio) == (12., 0., False, True)
    w = make_editor()
    other = replace(source, id="other-source", path=str(other_file))
    w.project.media.extend([source, other])
    clip = Clip("main-audio", source.id, w.project.audio_tracks[0], 17, 0, 340)
    other_clip = Clip("other-audio", other.id, w.project.audio_tracks[1], 17, 0, 340, muted=True)
    w.project.clips.extend([clip, other_clip])
    manual = w.editor.add_timeline_marker("Manual", 61)
    unrelated, = w.editor.add_beat_markers([66], 122, soundtrack_clip_id=other_clip.id)
    w.refresh()
    w.select_clip(clip.id)
    beats = [m for m in detect(w, app) if m.soundtrack_clip_id == clip.id]
    assert len(beats) >= 12
    frames = [m.start_frame for m in beats]
    captured_before = rendered_onsets(w.project, tmp_path / "before.wav")
    before_distance = [min(abs(f - a) for a in captured_before) for f in frames]
    assert max(before_distance) <= 2
    offline = tmp_path / "offline.wav"
    deadline = time.monotonic() + 3
    while True:
        try:
            original.rename(offline)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 32 or time.monotonic() >= deadline:
                raise
            app.processEvents()
            time.sleep(.05)
    assert len(w.project.missing_media()) == 1
    warnings = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(replacement), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[-1]))
    seen = []
    original_exec = QMessageBox.exec
    def exec_choice(box):
        def choose():
            cancel = box.button(QMessageBox.StandardButton.Cancel)
            seen.append((box.text(), box.informativeText(), box.textFormat(),
                         box.defaultButton() is cancel, box.escapeButton() is cancel))
            if choice == "stale":
                w.edit(lambda: w.editor.set_track_edit_lock(1, True))
            elif choice == "remount":
                shutil.copyfile(offline, original)
            elif choice == "replacement-moved":
                replacement.rename(tmp_path / "no-longer-there.wav")
            role = (QMessageBox.ButtonRole.AcceptRole if choice == "keep"
                    else QMessageBox.ButtonRole.DestructiveRole)
            if choice == "cancel":
                QTest.keyClick(box, Qt.Key.Key_Escape)
            else:
                next(b for b in box.buttons() if box.buttonRole(b) == role).click()
        QTimer.singleShot(0, choose)
        return original_exec(box)
    monkeypatch.setattr(QMessageBox, "exec", exec_choice)
    if choice == "clear":
        w.set_ui_language("zh-CN")
    saved_clips = w.project.to_dict()["clips"]
    w.relink_dialog()
    assert len(seen) == 1, warnings
    heading, detail, text_format, default_cancel, escape_cancel = seen[0]
    if choice == "clear":
        assert heading == "保留已检测的节拍？"
        assert f"项目素材：{source.name}\n所选文件：{replacement.name}" in detail
        assert "现有剪辑和其他标记的位置不会改变" in detail
    else:
        assert heading == "Keep detected beats?"
        assert f"Project source: {source.name}\nSelected file: {replacement.name}" in detail
        assert "Existing cuts and other markers will stay where they are" in detail
    assert text_format == Qt.TextFormat.PlainText
    assert default_cancel and escape_cancel
    assert warnings == (["The replacement file changed while relinking. Choose it again."]
                        if choice == "replacement-moved" else [])
    if choice in ("cancel", "stale", "remount", "replacement-moved"):
        assert w.project.media[0].path == str(original)
        assert w.project.timeline_markers == [manual, unrelated, *beats]
        assert w.project.to_dict()["clips"] == saved_clips
        assert len(w.project.missing_media()) == (0 if choice == "remount" else 1)
        if choice == "stale":
            assert w.project.is_track_edit_locked(1)
            assert "Project changed while relinking" in w.statusBar().currentMessage()
        return
    assert not w.project.missing_media()
    assert w.project.to_dict()["clips"] == saved_clips
    project_file = tmp_path / "reopen.lumen"
    w.project.save(project_file)
    reopened = Project.load(project_file)
    assert reopened.media[0].path == str(replacement)
    assert reopened.timeline_markers == ([manual, unrelated, *beats] if choice == "keep"
                                          else [manual, unrelated])
    after = rendered_onsets(reopened, tmp_path / "after.wav")
    assert len(captured_before) == len(after)
    assert all(abs((y-x) - 30*shift) <= .001 for x,y in zip(captured_before, after))
    after_distance = [min(abs(f - a) for a in after) for f in frames]
    if shift:
        assert min(after_distance) > 2
    else:
        assert after_distance == before_distance

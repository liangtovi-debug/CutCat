"""Studio Auto-Reframe with real Qt actions, worker, synthetic video, and history."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QLabel, QMessageBox

from lumen.clip_composite import ClipComposite
from lumen.clip_motion import ClipMotionKeyframe
from lumen.clip_transform import ClipTransform
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, Editor, Project
from lumen.timeline_markers import TimelineMarker
from lumen.ui_auto_reframe import AutoReframeDialog
from test_movie_music import pulse_file
from test_studio_export_resolution import export
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


@pytest.fixture
def studio(app, make_editor, monkeypatch, tmp_path, request):
    size = getattr(request, "param", "320x180")
    source = tmp_path / "moving.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    f"color=gray:s={size}:r=30:d=1[bg];color=yellow:s=36x48:r=30:d=1[fg];"
                    "[bg][fg]overlay=x='75+90*t':y=66", "-c:v", "libx264", "-threads:v", "1",
                    "-pix_fmt", "yuv420p", str(source)], check=True, timeout=15)
    w = make_editor(shortcut_platform="macos")
    messages, alerts = [], []
    w.statusBar().messageChanged.connect(messages.append)
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda _, title, body, *a: alerts.append((title, body)))
    p = w.project
    p.width, p.height, p.fps_num, p.fps_den = 320, 180, 30, 1
    p.media.append(probe(source))
    p.clips.append(Clip("subject", p.media[0].id, p.video_tracks[0], 0, 0, 30))
    p.validate()
    w.refresh()
    w.select_clip("subject")
    return w, messages, alerts


def _click(dlg, accept=True):
    buttons = dlg.findChild(QDialogButtonBox)
    role = buttons.ButtonRole.AcceptRole if accept else buttons.ButtonRole.RejectRole
    next(b for b in buttons.buttons() if buttons.buttonRole(b) == role).click()


def _finish(app, w):
    pump(app, lambda: not w.jobs, "Auto-Reframe did not finish", timeout=15)
    assert not w.cancel_button.isVisible() and not w.progress_bar.isVisible()


def _state(w):
    return (deepcopy(w.project), w.editor.revision, w.editor.can_undo, w.editor.can_redo,
            w.revision, w.dirty, w._layout_mode)


def _successes(messages):
    return [s for s in messages if "Auto-Reframe applied" in s]


def _menu(w, *path):
    menu = w.menuBar()
    for name in path:
        menu = next(a.menu() for a in menu.actions() if a.text() == name)
    action, = [a for a in menu.actions() if "Smart Auto-Reframe" in a.text()]
    assert action.isVisible() and action.isEnabled()
    return action


@pytest.mark.parametrize("mode,path", [
    ("simple", ("AI",)), ("professional", ("Edit", "Creative Effects")),
])
def test_portrait_dialog_one_step(app, studio, mode, path, tmp_path):
    w, messages, alerts = studio
    w.set_workspace_mode(mode, persist=False)
    pulses = tmp_path / "calibration.wav"
    pulse_file(pulses)
    p = w.project
    p.media.append(probe(pulses))
    p.clips.append(Clip("sound", p.media[1].id, p.audio_tracks[0], 0, 0, 60, gain_db=-4))
    p.clips.append(Clip("other", p.media[0].id, p.video_tracks[0], 30, 0, 30,
                        transform=ClipTransform(rotation=12, mirror_x=True)))
    p.captions.append(Caption("caption", 4, 16, "Test"))
    p.timeline_markers.append(TimelineMarker("mark", "Cut", "Keep", "blue", 30))
    p.name = "Studio fixture"
    p.validate()
    w.refresh()
    w.select_clip("subject")
    before, revision, layout = deepcopy(p), w.editor.revision, w._layout_mode
    opened = []

    def submit():
        dlg = app.activeModalWidget()
        try:
            if isinstance(dlg, AutoReframeDialog):
                opened.append((dlg.isVisible(), dlg.resize_canvas_check.isChecked()))
                _click(dlg)
        finally:
            if dlg and dlg.isVisible():
                dlg.reject()

    action = _menu(w, *path)
    QTimer.singleShot(0, submit)
    action.trigger()
    _finish(app, w)
    assert opened == [(True, True)]
    assert not alerts, (app.platformName(), alerts, messages, w._layout_mode, w.editor.revision)
    assert w.workspace_mode == mode and w._layout_mode == layout
    assert w.editor.revision == revision + 1 and w.dirty
    after = deepcopy(w.project)
    expected = deepcopy(before)
    expected.width, expected.height = 1080, 1920
    keys = after.clips[0].motion_keyframes
    assert keys and keys[0].frame == 0 and keys[-1].frame == 29
    assert keys[0].x > keys[-1].x
    expected.clips[0].motion_keyframes = keys
    assert after == expected
    assert len(_successes(messages)) == 1
    w.shortcuts.actions["edit.undo"].trigger()
    assert w.project == before and not w.editor.can_undo
    w.shortcuts.actions["edit.redo"].trigger()
    assert w.project == after and not w.editor.can_redo
    saved = tmp_path / "reframed.lumen"
    w.project.save(saved)
    assert Project.load(saved) == after


@pytest.mark.parametrize("aspect,resize,dimensions", [
    ("9:16", False, (180, 320)), ("2.39:1", True, (1912, 800)),
])
def test_target_pixels(app, studio, aspect, resize, dimensions):
    w, messages, alerts = studio
    if not resize:
        w.editor.set_canvas_size(*dimensions)
        w.refresh()
    before = deepcopy(w.project)
    dlg = AutoReframeDialog(w)
    dlg.show()
    box = dlg.aspect_choice
    box.setCurrentIndex(next(i for i in range(box.count()) if box.itemData(i)[0] == aspect))
    dlg.resize_canvas_check.setChecked(resize)
    _click(dlg)
    _finish(app, w)
    assert not alerts and len(_successes(messages)) == 1
    assert (w.project.width, w.project.height) == dimensions
    keys = w.project.clips[0].motion_keyframes
    assert keys and all(1 <= k.scale <= 4 for k in keys)
    if not resize:
        # The target is 1/6 of 1080x1920. Moves in preset pixels would lose the subject.
        assert 35 < keys[0].x < 140 and all(abs(k.x) < 200 for k in keys)
    w.undo()
    assert w.project == before


@pytest.mark.parametrize("reason", [
    "cancel", "locked", "motion", "pip", "split", "mismatch", "missing", "corrupt", "multi",
])
def test_dialog_refusal_is_non_destructive(app, studio, reason):
    w, messages, alerts = studio
    c = w.selected_clip()
    if reason == "locked":
        w.editor.set_track_edit_lock(c.track, True)
    elif reason == "motion":
        c.motion_keyframes = [
            ClipMotionKeyframe(-2, scale=1.4, opacity=.4, interpolation="bezier(0.1,0,0.55,1)"),
            ClipMotionKeyframe(23, x=-40, scale=1.1, opacity=.9),
        ]
    elif reason == "pip":
        c.transform = ClipTransform(x=-50, scale=.4)
        c.composite = ClipComposite(True, .62)
    elif reason == "split":
        c.composite = ClipComposite(split_side="left")
    elif reason == "multi":
        w.project.clips.append(Clip("other", c.media_id, c.track, 30, 0, 30))
        w.set_selected_clip_ids(("subject", "other"))
    elif reason == "missing":
        Path(w.project.media[0].path).unlink()
    elif reason == "corrupt":
        Path(w.project.media[0].path).write_bytes(b"damaged test video")
    protect_existing = reason in ("motion", "pip", "split")
    if protect_existing:
        w.project.width, w.project.height = 180, 320
    w.project.validate()
    before = _state(w)
    dlg = AutoReframeDialog(w)
    dlg.show()
    dlg.resize_canvas_check.setChecked(not protect_existing and reason != "mismatch")
    _click(dlg, accept=reason != "cancel")
    _finish(app, w)
    dlg.reject()
    assert w.project.clips[0].motion_keyframes == before[0].clips[0].motion_keyframes
    assert not _successes(messages), (alerts, messages)
    assert _state(w) == before
    assert bool(alerts) == (reason != "cancel")


@pytest.mark.parametrize("change", [
    "cancel", "selection", "editor", "session", "edit-undo", "lock", "source", "tab-return",
])
def test_late_result_must_not_commit(app, studio, tmp_path, change):
    w, messages, alerts = studio
    if change == "tab-return":
        draft = type(w)(ui_language="en", workspace_settings=w.workspace_settings,
                        shortcut_settings=w.workspace_settings, shortcut_platform="macos",
                        recovery_root=tmp_path / "draft-recovery")
    w.project.width, w.project.height = 180, 320
    dlg = AutoReframeDialog(w)
    dlg.show()
    dlg.resize_canvas_check.setChecked(False)
    _click(dlg)
    # Let the real analysis finish but leave its result queued on the GUI thread.
    job = w._progress_job
    assert job and job.wait(15000) and job in w.jobs, alerts
    original = w.editor
    if change == "cancel":
        w.cancel_button.click()
        assert job.cancel.is_set()
    elif change == "selection":
        w.clear_clip_selection()
        w.select_clip("subject")
    elif change == "editor":
        w.editor = Editor(deepcopy(w.project))
    elif change == "session":
        w.editor.project = deepcopy(w.project)
    elif change == "edit-undo":
        w.editor.update_clip("subject", muted=True)
        assert w.editor.undo()
    elif change == "lock":
        w.editor.set_track_edit_lock(w.selected_clip().track, True)
    elif change == "source":
        src = Path(w.project.media[0].path)
        replacement = tmp_path / "replacement.mp4"
        shutil.copy2(src, replacement)
        replacement.replace(src)
    elif change == "tab-return":
        w._project_tabs.add_draft(draft)
        w._project_tabs.tabs.setCurrentWidget(w)
    before, original_before = _state(w), deepcopy(original.project)
    _finish(app, w)
    assert w.editor is original or change == "editor"
    assert original.project == original_before and _state(w) == before
    assert not alerts and not _successes(messages), (alerts, messages)
    if change == "cancel":
        assert "Canceled" in w.progress_label.text()
    else:
        assert any("Auto-Reframe discarded" in m for m in messages), messages


@pytest.mark.parametrize("phase", ["validation", "refresh"])
def test_reframe_rolls_back_canvas_motion_and_history(app, studio, monkeypatch, phase):
    w, messages, alerts = studio
    w.editor.update_clip("subject", muted=True)
    redo = deepcopy(w.project)
    assert w.editor.undo()
    w.refresh()
    current, before = w.project, _state(w)
    guard, changed = w.editor._guard_track_edit_locks, w.changed
    staged = []

    def fail(project):
        staged.append((project.width, project.height, bool(project.clips[0].motion_keyframes)))
        raise ValueError("Test failure during commit")

    def fail_validation(old, new):
        guard(old, new)
        fail(new)

    def fail_refresh():
        changed()
        fail(w.project)

    if phase == "validation":
        monkeypatch.setattr(w.editor, "_guard_track_edit_locks", fail_validation)
    else:
        monkeypatch.setattr(w, "changed", fail_refresh)
    dlg = AutoReframeDialog(w)
    dlg.show()
    _click(dlg)
    _finish(app, w)
    assert staged == [(1080, 1920, True)]
    assert alerts and "Test failure" in alerts[-1][1]
    assert w.project is current and _state(w) == before
    assert not _successes(messages)
    assert w.editor.redo() and w.project == redo


@pytest.mark.parametrize("rotation", [31, 180])
def test_rotation_mirror_and_opacity_preserved(app, studio, rotation):
    w, messages, alerts = studio
    c = w.selected_clip()
    c.transform = ClipTransform(rotation=rotation, mirror_x=True)
    c.composite = ClipComposite(opacity=.67)
    w.project.validate()
    before = deepcopy(w.project)
    dlg = AutoReframeDialog(w)
    dlg.show()
    _click(dlg)
    _finish(app, w)
    assert not alerts and len(_successes(messages)) == 1
    after = w.selected_clip()
    assert after.transform == before.clips[0].transform
    assert after.composite == before.clips[0].composite
    keys = after.motion_keyframes
    assert keys and all(k.opacity == .67 for k in keys)
    assert all(1 <= k.scale <= 4 for k in keys)
    w.undo()
    assert w.project == before


def test_native_preview_and_export(app, studio, tmp_path, monkeypatch, record_property):
    w, messages, alerts = studio
    w.editor.set_canvas_size(180, 320)
    w.refresh()
    dlg = AutoReframeDialog(w)
    dlg.show()
    dlg.resize_canvas_check.setChecked(False)
    _click(dlg)
    _finish(app, w)
    assert not alerts and len(_successes(messages)) == 1
    tracked = w.project
    saved = tmp_path / "portrait.lumen"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(saved), ""))
    w.shortcuts.actions["file.save"].trigger()
    assert saved.is_file() and not w.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(saved), ""))
    w.shortcuts.actions["file.open"].trigger()
    assert w.project is not tracked and w.project == tracked
    after = _state(w)
    w.build_preview()
    _finish(app, w)
    assert not alerts and w.preview_revision == w.revision, alerts
    preview = w.preview_paths[(w.revision, w.preview_mode)]
    output = tmp_path / "delivery.mp4"
    video, _, info = export(app, w, monkeypatch, output, lambda _: None)
    assert (video["width"], video["height"], video["nb_read_frames"]) == (180, 320, "30")
    assert info and _state(w) == after
    decoded = {}
    for kind, path in (("preview", preview), ("export", output)):
        raw = subprocess.check_output([
            ffmpeg_binary(), "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
            "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt",
            "rgb24", "-threads:v", "1", "-f", "rawvideo", "pipe:1",
        ], timeout=30)
        frames = np.frombuffer(raw, np.uint8).reshape(30, 320, 180, 3)
        r, g, b = frames.transpose(3, 0, 1, 2)
        mask = (r > 190) & (g > 190) & (b < 80)
        counts = mask.sum(axis=(1, 2))
        edges = np.minimum(frames[:, [0, -1]].min(), frames[:, :, [0, -1]].min())
        xs = (mask.sum(axis=1) @ np.arange(180)) / counts.clip(min=1)
        decoded[kind] = (int(edges), counts, xs)
        record_property(kind, json.dumps({
            "backend": app.platformName(), "size": [180, 320], "frames": len(frames),
            "min_edge_channel": int(edges), "visible_pixels": counts.tolist(),
            "subject_x": [round(float(x), 2) if n else None for x, n in zip(xs, counts)],
        }))
    for kind, (edges, counts, xs) in decoded.items():
        assert edges > 70 and counts.min() > 3000, (kind, edges, counts)
        assert np.max(np.abs(xs - 90)) < 45, (kind, xs)
    np.testing.assert_allclose(decoded["preview"][2], decoded["export"][2], atol=2, rtol=0)


@pytest.mark.parametrize("studio", ["478x200"], indirect=True)
def test_scope_source_to_portrait_rejected_above_model_cap(app, studio):
    w, messages, alerts = studio
    before = _state(w)
    dlg = AutoReframeDialog(w)
    dlg.show()
    _click(dlg)
    _finish(app, w)
    dlg.reject()
    assert alerts and "4" in alerts[-1][1], alerts
    assert not _successes(messages) and _state(w) == before


def test_chinese_dialog_retries_canvas_mismatch(app, studio):
    w, messages, alerts = studio
    set_locale("zh-CN")
    before = _state(w)
    dlg = AutoReframeDialog(w)
    dlg.show()
    explanation = " ".join(label.text() for label in dlg.findChildren(QLabel))
    assert "整个工程" in explanation and "画中画" in explanation and "零黑边" not in explanation
    dlg.resize_canvas_check.click()
    _click(dlg)
    assert dlg.isVisible() and not w.jobs and _state(w) == before
    assert len(alerts) == 1 and "画布" in alerts[0][1]
    dlg.resize_canvas_check.click()
    _click(dlg)
    _finish(app, w)
    assert len(alerts) == 1 and any("单步撤销" in m for m in messages)
    assert (w.project.width, w.project.height) == (1080, 1920)
    w.undo()
    assert w.project == before[0]

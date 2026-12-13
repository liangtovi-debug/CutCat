"""Local source relink must not preserve beats under a changed audio clock."""
from dataclasses import replace
from pathlib import Path
import shutil
import time

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.model import Clip
from test_studio_beat_offset import rendered_onsets, staggered_source
from test_studio_embedded_beat_move import detect
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize('replacement_kind, locale', [
    ('identical', 'en'), ('changed_with_beats', 'en'), ('changed_with_beats', 'zh-CN'),
    ('changed_without_beats', 'en'),
])
def test_relink_distinguishes_moved_file_from_changed_audio_clock(
        app, make_editor, monkeypatch, tmp_path, replacement_kind, locale):
    original_dir = tmp_path / 'original'
    original_dir.mkdir()
    source = staggered_source(original_dir, .5)
    second_dir = tmp_path / 'replacement'
    second_dir.mkdir()
    if replacement_kind == 'identical':
        replacement = second_dir / 'same.mkv'
        shutil.copyfile(source.path, replacement)
    else:
        replacement = Path(staggered_source(second_dir, 1.0).path)
    w = make_editor()
    w.project.media.append(source)
    clip = Clip('edited-video', source.id, w.project.video_tracks[0], 17, 0, 110)
    w.project.clips.append(clip)
    unrelated_path = original_dir / 'unrelated.mkv'
    shutil.copyfile(source.path, unrelated_path)
    other = replace(source, id='unrelated-source', path=str(unrelated_path))
    w.project.media.append(other)
    other_clip = Clip('other-audio', other.id, w.project.audio_tracks[0], 17, 0, 110, muted=True)
    w.project.clips.append(other_clip)
    manual = w.editor.add_timeline_marker('Manually marked', 61)
    (untouched,) = w.editor.add_beat_markers([66], 122, soundtrack_clip_id=other_clip.id)
    w.refresh()
    w.select_clip(clip.id)
    first = ([m for m in detect(w, app) if m.soundtrack_clip_id == clip.id]
             if replacement_kind != 'changed_without_beats' else [])
    assert len(first) >= 5 or replacement_kind == 'changed_without_beats'
    original_onsets = rendered_onsets(w.project, tmp_path/'before.wav')
    assert all(any(abs(m.start_frame-at) <= 2 for at in original_onsets) for m in first)
    offline = original_dir / 'now-offline.mkv'
    # The background thumbnail decoder can briefly hold a Windows handle.
    # The fixture still physically moves the file; wait for that handle only.
    deadline = time.monotonic() + 3
    while True:
        try:
            Path(source.path).rename(offline)
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) != 32 or time.monotonic() >= deadline:
                raise
            app.processEvents()
            time.sleep(.05)
        else:
            break
    warnings = []
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(replacement), ''))
    monkeypatch.setattr(QMessageBox, 'warning', lambda _p, title, detail: warnings.append((title, detail)))
    monkeypatch.setattr(w, '_relink_detected_beats_choice', lambda _name, _replacement: 'keep')
    prior_editor, prior_revision = w.editor, w.editor.revision
    w.set_ui_language(locale)
    w.relink_dialog()
    after = next(m for m in w.project.media if m.id == source.id)
    if replacement_kind == 'changed_with_beats':
        if after.path == str(replacement):
            changed_onsets = rendered_onsets(w.project, tmp_path/'wrong-clock.wav')
            pytest.fail(f'Relink accepted {after.audio_offset}s; stale markers={[m.start_frame for m in first]}, audible onsets={changed_onsets}')
        assert len(warnings) == 1
        assert ('拍点' in warnings[0][1] if locale == 'zh-CN' else 'beat' in warnings[0][1].lower())
        assert w.editor is prior_editor and w.editor.revision == prior_revision
        assert (after.path, after.audio_offset) == (source.path, .5)
        assert w.project.timeline_markers == [manual, untouched, *first]
    else:
        assert not warnings and after.path == str(replacement)
        observed = rendered_onsets(w.project, tmp_path/'after.wav')
        if replacement_kind == 'identical':
            assert observed == original_onsets
            assert w.project.timeline_markers == [manual, untouched, *first]
        else:
            assert abs(observed[0] - original_onsets[0] - .5 * float(w.project.fps)) <= .1
            assert w.project.timeline_markers == [manual, untouched]

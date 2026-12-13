"""The actual Detect music beats command commits the aligned markers once."""
from PySide6.QtGui import QAction

from lumen.model import Clip
from test_studio_audio_normalize import wait_jobs
from test_studio_beat_offset import rendered_onsets, staggered_source
from test_studio_playback_integration import app, make_editor


def test_delayed_audio_command_adds_owned_markers_and_undo(app, make_editor, tmp_path):
    w = make_editor()
    source = staggered_source(tmp_path, .5)
    w.project.media.append(source)
    clip = Clip('audio', source.id, w.project.audio_tracks[0], 17, 0, 110)
    w.project.clips.append(clip)
    w.refresh()
    w.select_clip(clip.id)
    revision = w.editor.revision
    expected = rendered_onsets(w.project, tmp_path / 'mix.wav')
    action = next(action for action in w.findChildren(QAction)
                  if action.text() == 'Detect music beats…')
    action.trigger()
    wait_jobs(w, app)
    markers = w.project.timeline_markers
    assert len(markers) >= 5 and w.editor.revision == revision + 1
    assert all(marker.soundtrack_clip_id == clip.id for marker in markers)
    assert all(any(abs(marker.start_frame - at) <= 2 for at in expected) for marker in markers)
    assert markers[0].start_frame >= clip.start + round(.5 * w.project.fps)
    w.undo()
    assert not w.project.timeline_markers
    w.redo()
    assert w.project.timeline_markers == markers

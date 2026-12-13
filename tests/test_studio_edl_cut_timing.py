from fractions import Fraction

import pytest
from PySide6.QtWidgets import QMessageBox

from lumen.model import Clip, Media, Project
from lumen.timing import ClipTimeMap
from lumen.timeline_interchange import export_timeline_interchange
from lumen.video_transition import VideoTransition
from test_studio_playback_integration import app, make_editor


def scene(tmp_path, kind):
    source = Media("m", str(tmp_path / "synthetic.mov"), "Picture", 10, 640, 360, True, True)
    first = Clip("first", source.id, 0, 150, 60, 30)
    p = Project(media=[source], clips=[first])
    if kind == "speed":
        first.time_map = ClipTimeMap(Fraction(60), Fraction(120), Fraction(2))
    elif kind == "subframe":
        first.time_map = ClipTimeMap(Fraction(121, 2), Fraction(181, 2), Fraction(1))
    elif kind == "transition":
        p.clips.append(Clip("next", source.id, 0, 180, 90, 30))
        p.video_transitions = [VideoTransition("transition", first.id, "next", 10)]
    elif kind == "audio-speed":
        p.clips[:] = [Clip("sound", source.id, 2, 150, 60, 30)]
        p.clips[0].time_map = ClipTimeMap(Fraction(60), Fraction(120), Fraction(2))
    return p


@pytest.mark.parametrize(("kind", "reason"), [
    ("speed", "normal speed"),
    ("audio-speed", "normal speed"),
    ("subframe", "whole-frame"),
    ("transition", "transitions"),
])
def test_edl_refuses_loss_of_edit_timing(tmp_path, kind, reason):
    p = scene(tmp_path, kind)
    with pytest.raises(ValueError, match=reason):
        export_timeline_interchange(p, tmp_path / "broken.edl")
    assert not list(tmp_path.iterdir())


def test_edl_ordinary_cut_still_preserves_exact_old_record(tmp_path):
    p = scene(tmp_path, "normal")
    content = export_timeline_interchange(p, tmp_path / "edit.edl").read_text(encoding="utf-8")
    record, = [line.split() for line in content.splitlines() if line[:3].isdigit()]
    assert record == ["001", "AX001", "V", "C", "00:00:02:00", "00:00:03:00",
                      "00:00:05:00", "00:00:06:00"]


def test_edl_ui_warning_does_not_suggest_lossy_fallback(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    p = scene(tmp_path, "speed")
    w.project.media[:] = p.media
    w.project.clips[:] = p.clips
    warning = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warning.append(args[2]))
    output = tmp_path / "edit.edl"
    assert w.export_timeline_interchange_ui(str(output)) is None
    assert not output.exists()
    assert len(warning) == 1 and "normal speed" in warning[0] and "FCPXML" not in warning[0]

import pytest
from PySide6.QtWidgets import QMessageBox

from lumen.model import Clip, Media, Project
from lumen.timeline_interchange import export_timeline_interchange
from test_studio_playback_integration import app, make_editor


def scene(tmp_path, tracks):
    media = Media("source", str(tmp_path / "source.mov"), "Synthetic", 10, 640, 360, True, True)
    return Project(media=[media], video_tracks=[0, 1], audio_tracks=[2, 3], clips=[
        Clip(f"clip{i}", media.id, track, start, 10, 30)
        for i, (track, start) in enumerate(tracks)
    ])


@pytest.mark.parametrize("tracks", [
    [(0, 0), (1, 5)],
    [(0, 0), (1, 30)],
    [(2, 0), (3, 5)],
    [(2, 0), (3, 30)],
])
def test_edl_declines_uncoded_multiple_tracks(tmp_path, tracks):
    p = scene(tmp_path, tracks)
    with pytest.raises(ValueError, match="one video track and one audio track"):
        export_timeline_interchange(p, tmp_path / "edit.edl")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("track", [0, 2])
def test_edl_refuses_overlapping_cuts_in_one_lane(tmp_path, track):
    p = scene(tmp_path, [(track, 0), (track, 5)])
    with pytest.raises(ValueError, match="overlapping"):
        export_timeline_interchange(p, tmp_path / "edit.edl")
    assert not list(tmp_path.iterdir())


def test_edl_preserves_picture_and_sound_coordinates(tmp_path):
    p = scene(tmp_path, [(0, 5), (2, 10), (0, 35)])
    result = export_timeline_interchange(p, tmp_path / "edit.edl")
    events = [line.split() for line in result.read_text(encoding="utf-8").splitlines()
              if line[:3].isdigit()]
    assert [e[2] for e in events] == ["V", "V", "AA"]
    assert [e[-2:] for e in events] == [
        ["00:00:00:05", "00:00:01:05"], ["00:00:01:05", "00:00:02:05"],
        ["00:00:00:10", "00:00:01:10"],
    ]
    assert all(e[-4:-2] == ["00:00:00:10", "00:00:01:10"] for e in events)


def test_edl_gui_warns_and_fcpxml_stays_available(make_editor, tmp_path, monkeypatch):
    p = scene(tmp_path, [(0, 0), (1, 5)])
    w = make_editor()
    w.project.media[:] = p.media
    w.project.clips[:] = p.clips
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    edl = tmp_path / "edit.edl"
    assert w.export_timeline_interchange_ui(str(edl)) is None
    assert not edl.exists()
    assert len(warnings) == 1 and "FCPXML" in warnings[0]
    xml = tmp_path / "edit.fcpxml"
    assert w.export_timeline_interchange_ui(str(xml)) == xml
    assert xml.exists()

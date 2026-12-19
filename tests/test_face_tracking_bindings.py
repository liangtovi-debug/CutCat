from lumen.face_detect import DetectedFace
from lumen.face_tracking import FaceTrack, FaceTrackPoint
from lumen.face_tracking_bindings import (
    caption_position_from_face_track, overlay_keyframes_from_face_track,
    qualifier_window_keyframes_from_face_track,
)
from lumen.model import Caption


def track():
    return FaceTrack(4, (
        FaceTrackPoint(10, DetectedFace(0, 100, 80, 80, 100, (120, 100), (160, 100), (140, 125), (122, 150), (158, 150), .9), .9),
        FaceTrackPoint(20, DetectedFace(0, 120, 90, 80, 100, (140, 110), (180, 110), (160, 135), (142, 160), (178, 160), .9), .9),
    ), 10, 20)


def test_face_track_binds_to_overlay_and_qualifier():
    keys = overlay_keyframes_from_face_track(track(), start=10, duration=20, asset_width=40, asset_height=40)
    assert [key.frame for key in keys] == [0, 10]
    assert round(keys[0].x, 2) == 120.0
    windows = qualifier_window_keyframes_from_face_track(track(), clip_start=10, clip_duration=20, canvas_width=400, canvas_height=300)
    assert len(windows) == 2 and windows[0].center_x == .35


def test_caption_binding_uses_midpoint_without_claiming_animation():
    x, y = caption_position_from_face_track(track(), caption=Caption('c', 10, 10, 'Hello'), canvas_width=400, canvas_height=300)
    assert round(x, 3) == .35 and .4 < y < .8


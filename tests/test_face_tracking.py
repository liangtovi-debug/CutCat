import numpy as np

from lumen.face_detect import DetectedFace
from lumen.face_tracking import associate_faces, track_faces


def face(x, score=.9):
    return DetectedFace(0, x, 20, 60, 60, (x + 18, 40), (x + 42, 40),
                        (x + 30, 50), (x + 20, 64), (x + 40, 64), score)


def test_association_is_deterministic_and_rejects_large_jumps():
    matches, old, new = associate_faces([face(10)], [face(12), face(300)])
    assert matches[0][0:2] == (0, 0)
    assert old == () and new == (1,)
    assert associate_faces([face(10)], [face(300)])[0] == ()


def test_tracks_keep_identity_through_short_detection_gap():
    frames = [np.zeros((80, 120, 3), np.uint8) for _ in range(4)]
    detections = iter(((face(10),), (), (face(14),), (face(16),)))
    tracks = track_faces(frames, detector=lambda *_args, **_kwargs: next(detections), max_gap=2)
    assert len(tracks) == 1
    assert [point.frame for point in tracks[0].points] == [0, 2, 3]


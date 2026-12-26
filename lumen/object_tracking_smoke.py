"""Opt-in offline frozen-app exercise using an authored FFV1 texture."""
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .color_pipeline_smoke import _ff
from .media import probe
from .model import Clip, Project
from .object_tracking import bind_track_to_mask, track_clip_object, tracking_reference
from .render import RenderEngine


def object_tracking_checks(folder):
    sizes = (40, 44, 48, 54, 60, 66, 72, 80)
    tile = np.random.default_rng(923).integers(70, 232, (40, 40), np.uint8)
    images = np.full((len(sizes), 180, 320, 3), 108, np.uint8)
    for i, size in enumerate(sizes):
        left, top = 110 + 3*i - size//2, 92 - size//2
        images[i, top:top+size, left:left+size] = cv2.resize(tile, (size, size))[..., None]
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'target.mkv'
        _ff('-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '320x180', '-r', '24',
            '-i', 'pipe:0', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-color_range', 'pc',
            '-colorspace', 'rgb', '-color_trc', 'bt709', '-color_primaries', 'bt709',
            source, data=images.tobytes())
        media = probe(source)
        clip = Clip('target', media.id, 0, 0, 0, len(sizes), muted=True)
        project = Project(width=320, height=180, fps_num=24, fps_den=1, media=[media], clips=[clip])
        first, token = tracking_reference(project, clip.id, 0)
        if not np.array_equal(first, images[0]):
            raise RuntimeError('Tracking reference mismatch')
        result = track_clip_object(project, clip.id, 0, (110/320, 92/180, 40/320, 40/180),
                                   expected_source=token)
        observed = [[p.cx*320, p.cy*180, p.w*320, p.h*180] for p in result.points]
        truth = [[110+3*i, 92, s, s] for i, s in enumerate(sizes)]
        if result.lost_frames or not np.allclose(observed, truth, rtol=0, atol=1):
            raise RuntimeError('Tracking geometry mismatch')
        clip.mask = bind_track_to_mask(clip, result)
        project.validate()
        engine = RenderEngine()
        try:
            out = engine.render(project, Path(folder) / 'object-mask.mp4')
            raw = _ff('-i', out, '-map', '0:v:0', '-an', '-pix_fmt', 'rgb24',
                      '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1')
        finally:
            engine.close()
        decoded = np.frombuffer(raw, np.uint8).reshape(len(sizes), 180, 320, 3)
        bounds = []
        for i, frame in enumerate(decoded):
            y, x = np.nonzero(frame.mean(axis=-1) > 40)
            box = [(x.max()+x.min()+1)/2, (y.max()+y.min()+1)/2, x.max()-x.min()+1, y.max()-y.min()+1]
            if not np.allclose(box, [110+3*i, 92, 80, 80], rtol=0, atol=2):
                raise RuntimeError('Rendered tracking mask mismatch')
            bounds.append(list(map(float, box)))
    return dict(passed=True, lost=result.lost_frames, measured=observed, h264_mask=bounds)

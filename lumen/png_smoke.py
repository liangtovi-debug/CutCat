"""Opt-in frozen application checks with two small, locally authored patterns."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from .color_pipeline_smoke import _ff, _rgb16_source
from .export_extra import export_png_sequence
from .media import probe
from .model import Clip, Project


def png_checks(folder):
    files = []
    y, x = np.indices((64, 96))
    v = 96 * y + x
    with tempfile.TemporaryDirectory() as tmp:
        for bits in (8, 16):
            path = Path(tmp) / f'{bits}.mkv'
            if bits == 8:
                rgb = np.array([[235, 16, 16], [16, 16, 235]], np.uint8)[(x+y) % 2]
                _ff('-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '96x64', '-r', '24',
                    '-i', 'pipe:0', '-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-color_range', 'pc',
                    '-colorspace', 'rgb', '-color_trc', 'bt709', '-color_primaries', 'bt709',
                    path, data=rgb.tobytes() * 3)
            else:
                rgb = np.stack((v, 65535-v, v+30000), axis=-1).astype(np.uint16)
                _rgb16_source(path, np.stack([65535-rgb, rgb, 65535-rgb]))
            m = probe(path)
            timeline = Project(width=96, height=64, fps_num=24, fps_den=1, media=[m],
                               clips=[Clip('picture', m.id, 0, 0, 0, 3, muted=True)])
            before = timeline.to_dict()
            dest, count = export_png_sequence(timeline, folder / f'rgb{bits}', bit_depth=bits,
                                              frame_window=(1, 2))
            frame = dest / 'frame_000001.png'
            actual = cv2.imdecode(np.frombuffer(frame.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if (count != 1 or before != timeline.to_dict() or actual is None
                    or actual.dtype != rgb.dtype or not np.array_equal(actual[..., ::-1], rgb)):
                raise RuntimeError('Native RGB PNG sequence does not match its source')
            files.append(frame.relative_to(folder).as_posix())
    return dict(passed=True, pixel_errors=0, files=files)

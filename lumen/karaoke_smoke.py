"""Opt-in checks for the real caption controls and live preview in a local test build."""
from dataclasses import replace
from threading import Event

import numpy as np
from PIL import Image

from .live_captions import CaptionStage
from .model import CAPTION_ANIMATIONS, Caption, Project


def gallery_snapshot(window, locale):
    """Read the existing language switch without selecting or applying a style."""
    from PySide6.QtCore import Qt

    gallery, combo = window.caption_anim_gallery, window.caption_animation
    ids = [gallery.item(i).data(Qt.ItemDataRole.UserRole) for i in range(gallery.count())]
    keys = [combo.itemData(i) for i in range(combo.count())]
    if (tuple(ids) != CAPTION_ANIMATIONS or ids != keys or len(set(ids)) != len(ids)
            or 'karaoke' not in ids):
        raise RuntimeError('Caption animations disagree with the model')
    label = gallery.item(ids.index('karaoke')).text()
    if label != {'zh-CN': '逐字高亮', 'en': 'Karaoke'}[locale]:
        raise RuntimeError('Karaoke card language mismatch')
    return {'ids': ids, 'label': label}


def karaoke_checks(folder, style):
    """Exercise timed repeats on opaque black, including off-cue frames and reverse seeks."""
    style = replace(style, animation='karaoke', color='#00FF00', karaoke_highlight_color='#FF0000',
                    font_size=30, outline_width=0, margin_bottom=16)
    cues = [Caption('cjk', 37, 8, '剪辑剪辑', 'zh'), Caption('en', 45, 8, 'Test Test', 'en')]
    project = Project(width=320, height=120, fps_num=30000, fps_den=1001,
                      captions=cues, caption_style=style)
    cancel = Event()
    source = np.zeros((120, 320, 4), np.uint8)
    source[:, :, 3] = 255
    source.setflags(write=False)
    stage = CaptionStage(project, 320, 120, cancel)
    try:
        frames = [stage.apply(n, source, cancel) for n in range(36, 54)]
        for n in (52, 45, 44, 37, 53, 36, 39):
            if not np.array_equal(stage.apply(n, source, cancel), frames[n - 36]):
                raise RuntimeError(f'Karaoke frame changed after seeking to {n}')
    finally:
        stage.close()
    for i, frame in enumerate(frames):
        if not np.all(frame[:, :, 3] == 255):
            raise RuntimeError('Caption changed opaque background alpha')
        if i in (0, 17):
            if frame[:, :, :3].any():
                raise RuntimeError('Karaoke visible outside caption')
            continue
        # Repeated words are separated by the center of the frame. The four
        # full-width characters use the same center, with a 30-pixel advance.
        local = (i - 1) % 8
        bands = (130, 160, 190) if i <= 8 else (160,)
        lit = 1 + local // (2 if i <= 8 else 4)
        for index, band in enumerate(np.split(frame, bands, axis=1)):
            channel = 0 if index < lit else 1
            if not np.any((band[:, :, channel] > 240) & (band[:, :, 1 - channel] < 16)):
                raise RuntimeError(f'Missing karaoke color at frame {i + 36}, group {index + 1}')
    with (folder / 'karaoke-live.png').open('xb') as handle:
        Image.fromarray(np.vstack(frames)).save(handle, format='PNG')
    return {'passed': True, 'frames': len(frames), 'first': 36, 'fps': '30000/1001',
            'timing': 'uniform', 'cues': [c.text for c in cues]}

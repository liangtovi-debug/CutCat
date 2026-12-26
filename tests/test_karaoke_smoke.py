"""Use the packaged checks on a real offscreen or Cocoa caption inspector."""
import os

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt

from lumen.karaoke_smoke import gallery_snapshot, karaoke_checks
from lumen.model import CAPTION_ANIMATIONS
from lumen.self_test import _self_test_caption_style
from test_ui import app, window


def test_frozen_caption_animation_ids_and_locales(window, app):
    original = window.project.to_dict()
    for locale, label in (('zh-CN', '逐字高亮'), ('en', 'Karaoke')):
        window.set_ui_language(locale, persist=False)
        app.processEvents()
        assert gallery_snapshot(window, locale) == {'ids': list(CAPTION_ANIMATIONS), 'label': label}
    assert window.project.to_dict() == original
    gallery = window.caption_anim_gallery
    gallery.item(gallery.count() - 1).setData(Qt.ItemDataRole.UserRole, 'none')
    with pytest.raises(RuntimeError, match='disagree'):
        gallery_snapshot(window, 'en')


def test_frozen_live_karaoke_samples(tmp_path):
    font = os.environ.get('LUMEN_TEST_CJK_FONT_DIR')
    if not font:
        pytest.skip('Packaged bilingual smoke needs the provisioned CJK face')
    report = karaoke_checks(tmp_path, _self_test_caption_style(font))
    assert report['passed'] and report['timing'] == 'uniform'
    with Image.open(tmp_path / 'karaoke-live.png') as image:
        assert image.size == (320, 2160) and image.mode == 'RGBA'
        rgba = np.asarray(image).reshape(18, 120, 320, 4)
    assert np.all(rgba[:, :, :, 3] == 255)
    assert not rgba[[0, 17], :, :, :3].any()
    for cue, changes in ((rgba[1:9], [2, 4, 6]), (rgba[9:17], [4])):
        assert [i for i in range(1, 8) if not np.array_equal(cue[i], cue[i - 1])] == changes
        assert cue[0, :, :160, 0].max() == 255 and cue[0, :, 160:, 1].max() == 255
        assert not cue[0, :, 160:, 0].any()
        assert not cue[-1, :, :, 1].any()
        assert cue[-1, :, 160:, 0].max() == 255

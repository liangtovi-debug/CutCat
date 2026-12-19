"""Regression coverage for the optional local sound and sticker packs."""

from pathlib import Path

from lumen.sound_library import extended_builtin_sounds
from lumen.sticker_assets import extended_stickers, load_sticker


def test_extended_sound_pack_is_verified_and_bilingual():
    entries = extended_builtin_sounds()
    assert len(entries) == 16
    assert len({entry.id for entry in entries}) == len(entries)
    assert {entry.category for entry in entries} == {
        'ui', 'transitions', 'impacts', 'notifications', 'foley', 'atmosphere'
    }
    for entry in entries:
        assert entry.path.is_absolute() and entry.path.exists()
        assert entry.origin == 'procedural'
        assert entry.license == 'CutCat original / CC0-1.0'
        assert entry.name_en and entry.name_zh and entry.name_en != entry.name_zh


def test_extended_sticker_pack_is_local_transparent_png():
    entries = extended_stickers()
    assert len(entries) == 7
    assert len({name for name, _ in entries}) == len(entries)
    for name, path in entries:
        assert name and path.is_absolute() and path.exists()
        asset = load_sticker(path)
        assert asset.width == asset.height == 256
        assert len(asset.frames) == 1
        assert path.parent.name == 'stickers_extended'

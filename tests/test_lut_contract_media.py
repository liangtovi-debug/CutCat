"""Creative LUT input contracts on real Apple Log 1 and baked SDR media."""
from pathlib import Path
import zipfile

import numpy as np
import pytest

from lumen.color import apply_grade
from lumen.media import ffmpeg_available
from lumen.model import Clip, Grade, Project
from lumen.project_archive import collect_and_archive_project
from lumen.render import RenderEngine, RenderError
from test_paste_attributes_media import (
    FRAMES, HEIGHT, LOG, SDR, WIDTH, _check_picture, _synthetic_inputs,
)


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')


def _fixture(directory, before, *, technical=False):
    media, levels = _synthetic_inputs(directory)
    # Deliberately misleading filenames, identical mathematical table, different contracts.
    cube = directory / ('creative.cube' if technical else 'Apple Log to Rec709.cube')
    declared = 'Apple Log' if technical else 'Rec.709'
    cube.write_text(f'# Input: {declared}. Output: Rec.709.\nLUT_3D_SIZE 2\n' + ''.join(
        f'{r} {g} {b}\n' for b in (.22, .77) for g in (.22, .77) for r in (.22, .77)),
        encoding='ascii')
    clips = [Clip(encoding, media[encoding].id, 0, index * FRAMES, 0, FRAMES,
                  grade=Grade(input_encoding=encoding, exposure=1, lut_before_grade=before,
                              lut_path=str(cube), lut_strength=1))
             for index, encoding in enumerate((LOG, SDR))]
    project = Project(width=WIDTH, height=HEIGHT, media=list(media.values()), clips=clips)
    return project, cube, levels


def _decode(project, output, expected):
    engine = RenderEngine(timeout=30)
    try:
        preview = _check_picture(engine.preview(project), *expected)
        exported = _check_picture(engine.render(project, output), *expected)
        return preview, exported
    finally:
        engine.close()


@pytest.mark.parametrize('before', [False, True])
def test_rec709_lut_runs_after_input_conversion_even_after_archive_move(tmp_path, before):
    root = tmp_path.resolve()
    original = root / 'original'
    original.mkdir()
    project, cube, levels = _fixture(original, before)
    table = cube.read_bytes()
    # Independent oracle: normalize first, creative y=.22+.55x, one stop gain.
    expected = [2 * (.22 + .55 * x) if before else .22 + .55 * (2 * x)
                for x in (levels[LOG], levels[SDR])]
    project.save(original / 'test.lumen')
    reopened = Project.load(original / 'test.lumen')
    assert reopened == project
    initial = _decode(reopened, root / 'before.mp4', expected)
    archive = collect_and_archive_project(reopened, root / 'collection', as_zip=before)
    assert not archive.missing_sources and archive.copied_files == 3
    moved = root / 'moved'
    if before:
        with zipfile.ZipFile(archive.output_path) as package:
            package.extractall(moved)
    else:
        archive.output_path.rename(moved)
    original.rename(root / 'offline')
    path, = moved.rglob('*.lumen')
    relocated = Project.load(path)
    assert [clip.grade.input_encoding for clip in relocated.clips] == [LOG, SDR]
    assert [clip.grade.lut_before_grade for clip in relocated.clips] == [before, before]
    for source in relocated.media:
        assert Path(source.path).resolve().is_relative_to(moved)
    for clip in relocated.clips:
        lut = Path(clip.grade.lut_path).resolve()
        assert lut.is_relative_to(moved) and lut.read_bytes() == table
    final = _decode(relocated, root / 'after.mp4', expected)
    for a, b in zip(initial, final):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('before', [False, True])
@pytest.mark.parametrize('encoding', [LOG, SDR])
@pytest.mark.parametrize('operation', ['preview', 'export'])
def test_reopened_camera_lut_fails_closed(tmp_path, before, encoding, operation):
    root = tmp_path.resolve()
    project, _, _ = _fixture(root, before, technical=True)
    for clip in project.clips:
        if clip.grade.input_encoding != encoding:
            clip.grade.lut_path = ''
    saved = root / 'legacy.lumen'
    project.save(saved)
    reopened = Project.load(saved)
    assert reopened == project
    engine = RenderEngine(timeout=30)
    output = root / 'unexpected.mp4'
    try:
        with pytest.raises(RenderError, match=r'Rec\.709'):
            if operation == 'preview':
                engine.preview(reopened)
            else:
                engine.render(reopened, output)
        assert not output.exists()
        assert not list(Path(engine._cache_dir.name).glob('*.partial.mkv'))
    finally:
        engine.close()


@pytest.mark.parametrize('before', [False, True])
def test_inactive_camera_lut_keeps_input_conversion_and_grade_semantics(tmp_path, before):
    root = tmp_path.resolve()
    project, _, levels = _fixture(root, before, technical=True)
    for clip in project.clips:
        encoding = clip.grade.input_encoding
        value = 22000 / 65535 if encoding == LOG else levels[encoding]
        rgb = np.full((1, 1, 3), value, dtype=np.float32)
        np.testing.assert_allclose(apply_grade(rgb, clip.grade, bypass=True), levels[encoding],
                                   atol=1e-6, rtol=0)
    project.clips[0].grade.enabled = False
    project.clips[1].grade.lut_strength = 0
    _decode(project, root / 'inactive.mp4', [levels[LOG], 2 * levels[SDR]])


@pytest.mark.parametrize('key', ['cinematic_teal_orange', 'fuji_eterna', 'fuji_velvia'])
def test_builtin_looks_keep_log_normalization_and_baked_sdr(tmp_path, key):
    from lumen.color_look_presets import COLOR_LOOK_PRESETS

    # Check real codec output against the same creative controls operating
    # on independently computed Rec.709 levels, not a second Log conversion.
    project, _, levels = _fixture(tmp_path, before=False)
    expected = []
    for clip in project.clips:
        encoding = clip.grade.input_encoding
        clip.grade = Grade(input_encoding=encoding, **COLOR_LOOK_PRESETS[key])
        pixels = np.full((1, 3), levels[encoding], np.float32)
        color = apply_grade(pixels, Grade(**COLOR_LOOK_PRESETS[key]))[0]
        expected.append(np.clip(color, 0, 1))
    engine = RenderEngine(timeout=30)
    try:
        for result in (engine.preview(project), engine.render(project, tmp_path / 'look.mp4')):
            _check_picture(result, *[np.broadcast_to(rgb, (FRAMES, HEIGHT, WIDTH, 3))
                                      for rgb in expected])
    finally:
        engine.close()

"""An active creative LUT is a dependency of every cache that contains its pixels."""
import os

import pytest

from lumen.media import ffmpeg_available
from lumen.model import Clip, Editor, Grade, Media, Project
from lumen.render import RenderEngine, RenderError, _lut_fingerprint, active_lut_paths
from test_paste_attributes_media import FRAMES, HEIGHT, SDR, WIDTH, _check_picture, _synthetic_inputs


def _replace(cube, *, camera=False, level='.25'):
    # Only change the header or table, preserving path, size and mtime.
    old = cube.stat() if cube.exists() else None
    label = 'Apple Log' if camera else 'Rec.709'
    header = f'# Input: {label}. Output: Rec.709.'.ljust(48)
    cube.write_text(header + '\nLUT_3D_SIZE 2\n' + f'{level} {level} {level}\n' * 8, encoding='ascii')
    if old:
        os.utime(cube, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert cube.stat().st_size == old.st_size and cube.stat().st_mtime_ns == old.st_mtime_ns


def test_lut_fingerprint_checks_the_actual_bytes_before_cache_lookup(tmp_path):
    cube = tmp_path / 'warm.cube'
    _replace(cube)
    _lut_fingerprint(cube)
    _replace(cube, camera=True)
    with pytest.raises(RenderError, match=r'Rec\.?709'):
        _lut_fingerprint(cube)


@pytest.fixture
def engine():
    e = RenderEngine(timeout=30)
    try:
        yield e
    finally:
        e.close()


def test_baked_layer_cache_verifies_lut_contract_and_table(engine, tmp_path):
    cube = tmp_path / 'warm.cube'
    _replace(cube)
    grade = Grade(lut_path=str(cube))
    first = engine._bake_adjustment_grade_cube(grade, size=3)
    assert engine._bake_adjustment_grade_cube(grade, size=3) == first
    _replace(cube, camera=True)
    with pytest.raises(RenderError, match=r'Rec\.?709'):
        engine._bake_adjustment_grade_cube(grade, size=3)
    _replace(cube, level='.75')
    updated = engine._bake_adjustment_grade_cube(grade, size=3)
    assert updated != first
    assert '0.750000 0.750000 0.750000' in updated.read_text()


def _timeline(root, cube, layer, nested, *, inactive=None):
    media, levels = _synthetic_inputs(root)
    m = media[SDR]
    project = Project(width=WIDTH, height=HEIGHT, media=[m],
                      clips=[Clip(str(i), m.id, 0, i * FRAMES, 0, FRAMES) for i in range(2)])
    editor = Editor(project)
    grade = Grade(lut_path=str(cube), enabled=inactive != 'bypass',
                  lut_strength=0 if inactive == 'zero' else 1)
    if layer:
        adjustment = editor.add_adjustment_layer(start=0, duration=2 * FRAMES, grade=grade)
        adjustment.enabled = inactive != 'disabled-layer'
    else:
        for clip in project.clips:
            clip.grade = grade
    if nested:
        for _ in range(2):
            outer = editor.create_compound_clip([c.id for c in project.clips])
            # Only the outermost compound is a root dependency.
            project.media = [item for item in project.media if item.id == outer.media_id]
            project.compounds = [c for c in project.compounds if c.id == project.media[0].compound_id]
    project.validate()
    return project, levels[SDR]


requires_media = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')


@requires_media
@pytest.mark.parametrize('layer', [False, True], ids=['clip', 'layer'])
@pytest.mark.parametrize('nested', [False, True], ids=['direct', 'two-compounds'])
def test_warm_preview_and_export_recheck_every_active_lut(engine, tmp_path, layer, nested):
    root = tmp_path.resolve()
    cube = root / 'warm.cube'
    _replace(cube)
    project, _ = _timeline(root, cube, layer, nested)
    first = engine.preview(project)
    _check_picture(first, .25, .25)
    assert engine.preview(project) == first
    _replace(cube, camera=True)
    output = root / 'blocked.mp4'
    with pytest.raises(RenderError, match=r'Rec\.?709'):
        engine.preview(project)
    with pytest.raises(RenderError, match=r'Rec\.?709'):
        engine.render(project, output)
    assert not output.exists()
    _replace(cube, level='.75')
    updated = engine.preview(project)
    assert updated != first
    _check_picture(updated, .75, .75)
    _check_picture(engine.render(project, root / 'updated.mp4'), .75, .75)


@requires_media
@pytest.mark.parametrize('layer,inactive', [(False, 'bypass'), (False, 'zero'), (True, 'bypass'),
                                            (True, 'zero'), (True, 'disabled-layer')])
def test_inactive_lut_not_required_inside_nested_compounds(engine, tmp_path, layer, inactive):
    root = tmp_path.resolve()
    cube = root / 'absent.cube'
    project, level = _timeline(root, cube, layer, True, inactive=inactive)
    first = engine.preview(project)
    _check_picture(first, level, level)
    _replace(cube, camera=True)
    assert engine.preview(project) == first
    _check_picture(engine.render(project, root / 'inactive.mp4'), level, level)


def test_active_lut_window_excludes_dormant_paths_but_compounds_render_in_full():
    project = Project(width=WIDTH, height=HEIGHT, media=[Media('m', 'a.mp4', 'a', 5, WIDTH, HEIGHT)],
                      clips=[Clip(str(i), 'm', 0, i * 5, 0, 5, grade=Grade(lut_path=f'{i}.cube'))
                             for i in range(3)])
    editor = Editor(project)
    editor.add_adjustment_layer(start=0, duration=5, grade=Grade(lut_path='0.cube'))
    editor.add_adjustment_layer(start=5, duration=5, grade=Grade(lut_path='layer.cube'))
    assert active_lut_paths(project, frame_window=(0, 5)) == ('0.cube',)
    assert active_lut_paths(project, frame_window=(5, 10)) == ('1.cube', 'layer.cube')
    assert active_lut_paths(project, frame_window=(10, 15)) == ('2.cube',)
    outer = editor.create_compound_clip(['0', '1'])
    assert active_lut_paths(project, frame_window=(0, 1)) == ('0.cube', '1.cube', 'layer.cube')
    assert active_lut_paths(project, frame_window=(10, 15)) == ('2.cube',)
    project.clips.remove(outer)
    project.validate()
    assert project.compounds and active_lut_paths(project) == ('2.cube',)


def test_layer_bake_fails_without_output_on_missing_lut(engine, tmp_path):
    grade = Grade(lut_path=str(tmp_path / 'missing.cube'))
    with pytest.raises(RenderError, match='Cannot read creative LUT'):
        engine._bake_adjustment_grade_cube(grade, size=3)


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='POSIX FIFO only')
def test_lut_fingerprint_refuses_special_files(tmp_path):
    cube = tmp_path / 'pipe.cube'
    os.mkfifo(cube)
    with pytest.raises(RenderError, match='regular file'):
        _lut_fingerprint(cube)


@pytest.mark.skipif(os.name == 'nt', reason='Requires local symlink creation')
def test_lut_symlink_loop_is_a_render_error(tmp_path):
    cube = tmp_path / 'loop.cube'
    cube.symlink_to(cube.name)
    with pytest.raises(RenderError, match='Cannot read creative LUT'):
        _lut_fingerprint(cube)


@requires_media
@pytest.mark.parametrize('high_bit', [False, True])
def test_warm_transition_rejects_changed_input_contract(engine, tmp_path, high_bit):
    from lumen.video_transition import VideoTransition
    from lumen.video_transition_render import prepare_video_transitions
    from test_video_transition_render import fixture, decode_rgb
    import numpy as np

    project, _ = fixture(tmp_path)
    project.video_transitions = [VideoTransition('dissolve', 'left', 'right', 4)]
    cube = tmp_path / 'warm.cube'
    _replace(cube)
    project.clips[0].grade.lut_path = str(cube)
    prepared, _ = prepare_video_transitions(engine, project, high_bit)
    frames = decode_rgb(prepared[0].path, project.width, project.height)
    assert len(frames) == 4
    np.testing.assert_allclose(frames[0], .25 * 65535, atol=1, rtol=0)
    _replace(cube, camera=True)
    with pytest.raises(RenderError, match=r'Rec\.?709'):
        prepare_video_transitions(engine, project, high_bit)

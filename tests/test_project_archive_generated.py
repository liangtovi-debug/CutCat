"""Recover a generated clip from a previous save and move nested graded video."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor, Grade, Project
from lumen.project_archive import collect_and_archive_project
from lumen.render import RenderEngine
from lumen.reverse_clip import generate_reversed_clip_asset


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
WIDTH, HEIGHT = 160, 90
Y_CODES = (55,) * 4 + (164,) * 4 + (104,) * 4


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decode_frames(path):
    info = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=codec_name,width,height,nb_read_frames,avg_frame_rate',
        '-of', 'json', str(path)], timeout=30))
    stream, = info['streams']
    assert (stream['codec_name'], stream['width'], stream['height'], stream['avg_frame_rate'],
            int(stream['nb_read_frames'])) == ('h264', WIDTH, HEIGHT, '30/1', len(Y_CODES))
    # Inspect native YUV420 samples first. Going through FFmpeg's RGB24
    # converter here would add an extra matrix conversion and rounding.
    raw = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:v:0', '-an',
        '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-threads:v', '1', '-f', 'rawvideo',
        'pipe:1'], timeout=30)
    count = WIDTH * HEIGHT
    frames = np.frombuffer(raw, np.uint8).reshape(len(Y_CODES), count * 3 // 2)
    y, cb, cr = np.split(frames.astype(np.float64), [count, count + count // 4], axis=1)
    # Independently reconstruct BT.709 RGB from the limited-range source.
    # Each neutral plane is constant, so no chroma-siting choice is needed.
    def chroma(plane):
        values = (plane.reshape(-1, HEIGHT // 2, WIDTH // 2) - 128) / 224
        return values.repeat(2, axis=1).repeat(2, axis=2)

    y = (y.reshape(-1, HEIGHT, WIDTH) - 16) / 219
    red = y + 2 * (1 - .2126) * chroma(cr)
    blue = y + 2 * (1 - .0722) * chroma(cb)
    green = (y - .2126 * red - .0722 * blue) / .7152
    return raw, np.stack((red, green, blue), axis=-1)


def _check_frames(path, expected):
    raw, rgb = _decode_frames(path)
    np.testing.assert_allclose(rgb, expected, rtol=0, atol=.025)
    return raw


def _asset(root):
    path = root / 'input.mp4'
    count = WIDTH * HEIGHT
    frames = b''.join(bytes([code]) * count + bytes([128]) * (count // 2) for code in Y_CODES)
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
                    '-s', f'{WIDTH}x{HEIGHT}', '-r', '30', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                    '-crf', '0', '-threads:v', '1', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                    '-color_trc', 'bt709', '-color_range', 'tv', str(path)],
                   input=frames, timeout=30, check=True)
    media = probe(path)
    clip = Clip('source', media.id, 0, 0, 0, len(Y_CODES))
    source = Project(width=WIDTH, height=HEIGHT, media=[media], clips=[clip])
    generated = generate_reversed_clip_asset(source, clip, output_dir=root / 'cache', timeout=30)
    path.unlink()
    return generated


def _render(project, output, expected):
    engine = RenderEngine(timeout=60)
    try:
        return (_check_frames(engine.preview(project), expected),
                _check_frames(engine.render(project, output), expected))
    finally:
        engine.close()


def _child(project):
    clip, = project.clips
    item = next(m for m in project.media if m.id == clip.media_id)
    assert item.compound_id and item.path == 'compound://' + item.compound_id
    return Project.from_dict(project.compound_by_id(item.compound_id).sub_project)


@pytest.mark.parametrize('as_zip', [False, True], ids=['folder', 'zip'])
def test_archived_generated_clip_recovers_saved_bytes_inside_two_compounds(tmp_path, as_zip):
    root = tmp_path.resolve()
    original = root / 'synthetic'
    original.mkdir()
    generated = _asset(original)
    cache = Path(generated.path)
    assert cache.parent == original / 'cache'
    digest = _digest(cache)
    assert cache.name == f'cutcat-derived-{digest}.mp4'
    # The authored source changes intensity twice. Check reversal independently
    # before grading, so a stationary or unmodified substitute cannot pass.
    generated_pixels, reversed_rgb = _decode_frames(cache)
    for frame, code in zip(reversed_rgb, reversed(Y_CODES), strict=True):
        np.testing.assert_allclose(frame, (code - 16) / 219, rtol=0, atol=.025)
    cube = original / '反相.cube'
    cube.write_text('LUT_3D_SIZE 2\n' + ''.join(
        f'{1-r} {1-g} {1-b}\n' for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    cube_digest = _digest(cube)
    clip = Clip('generated', generated.id, 0, 0, 0, len(Y_CODES), grade=Grade(lut_path=str(cube)))
    editor = Editor(Project(name='Nested', width=WIDTH, height=HEIGHT, media=[generated], clips=[clip]))
    inner = editor.create_compound_clip([clip.id], name='Inner')
    outer = editor.create_compound_clip([inner.id], name='Outer')
    project = editor.project
    assert _child(_child(project)).clips[0].id == clip.id
    # Reverse encodes lossy H.264. Apply the authored LUT to its actual decoded samples.
    expected = 1 - reversed_rgb
    before = _render(project, root / 'original.mp4', expected)
    saved = original / 'edit.lumen'
    project.save(saved)
    backup = original / 'edit.assets' / 'derived' / cache.name
    assert _digest(backup) == digest
    cache.unlink()
    assert not cache.exists()
    restored_project = Project.load(saved)
    restored_source = Path(_child(_child(restored_project)).media[0].path)
    assert restored_source == backup and _digest(restored_source) == digest
    # Use the still-open project's stale cache reference, not a pre-relinked
    # Project.load result. The archiver must discover the previous save itself.
    assert Path(_child(_child(project)).media[0].path) == cache
    untouched = deepcopy(project)
    external = os.environ.get('CUTCAT_TEST_ARCHIVE_VOLUME')
    volume = Path(tempfile.mkdtemp(dir=external)) if external else root
    destination = volume / ('transfer.zip' if as_zip else 'transfer')
    result = collect_and_archive_project(project, destination, as_zip=as_zip, include_unused=False)
    assert not result.missing_sources and project == untouched
    assert not cache.exists() and _digest(backup) == digest
    moved = volume / '迁移 新位置'
    if as_zip:
        with zipfile.ZipFile(destination) as bundle:
            assert bundle.testzip() is None
            assert all((moved / name).resolve().is_relative_to(moved) for name in bundle.namelist())
            bundle.extractall(moved)
        destination.unlink()
    else:
        destination.rename(moved)
    shutil.rmtree(original)
    assert not destination.exists() and not original.exists()
    manifest = json.loads((moved / 'manifest.json').read_text(encoding='utf-8'))
    assert not manifest['missing_sources']
    assert {digest, cube_digest} <= {row['sha256'] for row in manifest['files']}
    project_path = moved / manifest['project_file']
    assert project_path.resolve(strict=True).is_relative_to(moved)
    assert str(root) not in project_path.read_text(encoding='utf-8')
    reopened = Project.load(project_path)
    assert not reopened.missing_media() and reopened.clips[0].id == outer.id
    middle = _child(reopened)
    assert middle.clips[0].id == inner.id
    leaf = _child(middle)
    assert leaf.clips[0].id == clip.id and not leaf.missing_media()
    media, = leaf.media
    restored = Path(media.path)
    restored_cube = Path(leaf.clips[0].grade.lut_path)
    assert restored.resolve(strict=True).is_relative_to(moved)
    assert restored_cube.resolve(strict=True).is_relative_to(moved)
    assert leaf.derived_media_digest(media.path) == digest == _digest(restored)
    assert _digest(restored_cube) == cube_digest
    assert _decode_frames(restored)[0] == generated_pixels
    assert _render(reopened, root / 'after.mp4', expected) == before

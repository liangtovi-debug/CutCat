import numpy as np
import subprocess
import pytest

from lumen.foreground_matting import model_path, matting_available, portrait_matte_rgb_u8, remove_background_rgba_u8
from lumen.media import ffmpeg_available, ffmpeg_binary
from lumen.model import ClipEffect, Media, Project, Clip
from lumen.render import RenderEngine


def test_modnet_model_is_bundled_and_returns_soft_matte():
    assert model_path() is not None and matting_available()
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    image[12:54, 24:72] = (180, 130, 90)
    matte = portrait_matte_rgb_u8(image)
    assert matte.shape == (64, 96)
    assert matte.dtype == np.float32
    assert float(matte.min()) >= 0.0 and float(matte.max()) <= 1.0
    rgba = remove_background_rgba_u8(image)
    assert rgba.shape == (64, 96, 4) and rgba.dtype == np.uint8
    assert int(rgba[:, :, 3].max()) > 0


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_portrait_cutout_effect_reaches_preview_graph(tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=0x9a6f48:s=96x64:r=6:d=0.5', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', str(source)], check=True,
                   capture_output=True)
    media = Media('source', str(source), 'source', 0.5, 96, 64, True, False)
    clip = Clip('clip', 'source', 0, 0, 0, 3,
                effects=[ClipEffect('cutout', 'portrait_cutout', 1.0)])
    project = Project(width=96, height=64, fps_num=6, fps_den=1,
                      media=[media], clips=[clip])
    engine = RenderEngine(timeout=60)
    try:
        output = engine.render(project, tmp_path / 'cutout.mp4')
        assert output.is_file() and output.stat().st_size > 0
    finally:
        engine.close()


@pytest.mark.parametrize('placement', ['clip', 'track', 'clip+fx'])
def test_straight_matte_reveals_background_and_respects_time_and_amount(tmp_path, monkeypatch, placement):
    from lumen.model import Editor
    from lumen.media import probe
    from lumen import foreground_matting
    monkeypatch.setattr(foreground_matting, 'portrait_matte_rgb_u8',
                        lambda rgb, **kw: np.zeros(rgb.shape[:2], dtype=np.float32))
    e = Editor(Project(width=96, height=64, fps_num=6))
    for idx, col in enumerate(('red', 'blue')):
        src = tmp_path / (col + '.mp4')
        subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
                        f'color=c={col}:s=96x64:r=6:d=1', '-c:v', 'libx264', str(src)], check=True)
        m = e.add_media(probe(src))
        top = e.add_clip(m.id, idx)
    fx = ClipEffect('matte', 'portrait_cutout', .5 if placement == 'clip+fx' else 1.)
    if placement == 'track':
        e.add_effect_clip([fx], start=2, duration=2)
    else:
        e.add_effect(top.id, fx)
        if placement == 'clip+fx':
            e.add_effect(top.id, ClipEffect('blur', 'blur', 2))
    engine = RenderEngine(timeout=45)
    try:
        movie = engine.render(e.project, tmp_path / 'out.mp4')
        raw = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', str(movie),
                                       '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
        rgb = np.frombuffer(raw, np.uint8).reshape(6, 64, 96, 3).mean((1, 2))
        if placement == 'clip+fx':
            assert np.all((rgb[:, [0, 2]] > 85) & (rgb[:, [0, 2]] < 170))
        else:
            assert min(rgb[2:4, 0]) > 220 and max(rgb[2:4, 2]) < 25
        if placement == 'track':
            assert min(rgb[[0, 1, 4, 5], 2]) > 220
    finally:
        engine.close()


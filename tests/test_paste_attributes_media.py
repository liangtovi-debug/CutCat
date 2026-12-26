"""Grade-only attribute paste across real SDR and explicit Apple Log 1 inputs."""
from copy import deepcopy
import json
import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor, Grade, Project
from lumen.paste_attributes import build_attribute_updates, capture_clip_attributes
from lumen.render import RenderEngine


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
WIDTH, HEIGHT, FRAMES = 64, 48, 3
SDR, LOG = 'rec709', 'apple_log_bt2020'
EXPOSURE = 0.75


def _synthetic_inputs(directory):
    """Author constant neutral planes so the expected RGB needs no product transforms."""
    pixels = WIDTH * HEIGHT
    sdr = directory / 'sdr.mp4'
    log = directory / 'apple-log.mkv'
    y, code = 96, 22000
    sdr_frame = bytes([y]) * pixels + bytes([128]) * (pixels // 2)
    log_frame = code.to_bytes(2, 'little') * (3 * pixels)
    for path, frame, fmt, tags, encoder in (
        (sdr, sdr_frame, 'yuv420p',
         ['-colorspace', 'bt709', '-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc', 'bt709'],
         ['-c:v', 'libx264', '-crf', '0']),
        (log, log_frame, 'gbrp16le',
         ['-colorspace', 'rgb', '-color_range', 'pc', '-color_primaries', 'bt2020'],
         ['-c:v', 'ffv1', '-level', '3']),
    ):
        subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', fmt,
                        '-s', f'{WIDTH}x{HEIGHT}', '-r', '30', *tags, '-i', 'pipe:0',
                        '-frames:v', str(FRAMES), *encoder, '-threads', '1', '-pix_fmt', fmt,
                        *tags, str(path)], input=frame * FRAMES, check=True, timeout=30)

    media = {SDR: probe(sdr), LOG: probe(log, input_encoding=LOG)}
    assert media[SDR].input_encoding == SDR
    assert media[LOG].input_encoding == LOG and media[LOG].color_primaries == 'bt2020'
    # Neutral BT.2020 maps to neutral BT.709. This Apple Log 1 code is on
    # the log branch, above the Rec.709 toe and below the SDR shoulder.
    linear = 2 ** ((code / 65535 - 0.69336945) / 0.08550479) - 0.00964052
    assert 0.018 < linear < 0.18
    levels = {SDR: (y - 16) / 219, LOG: 1.099 * linear ** 0.45 - 0.099}
    assert abs(levels[LOG] - code / 65535) > 0.1
    return media, levels


def _check_picture(path, source_level, target_level):
    metadata = subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0', '-count_frames',
         '-show_entries', 'stream=codec_name,width,height,nb_read_frames,color_primaries,'
         'color_transfer,color_space,color_range', '-of', 'json', str(path)], timeout=30)
    stream, = json.loads(metadata)['streams']
    assert (stream['codec_name'], stream['width'], stream['height'], int(stream['nb_read_frames'])) == (
        'h264', WIDTH, HEIGHT, 2 * FRAMES)
    assert stream['color_range'] == 'tv'
    assert stream['color_primaries'] == stream['color_transfer'] == stream['color_space'] == 'bt709'
    raw = subprocess.check_output(
        [ffmpeg_binary(), '-v', 'error', '-i', str(path), '-map', '0:v:0', '-an',
         '-fps_mode', 'passthrough', '-pix_fmt', 'rgb48le', '-f', 'rawvideo', 'pipe:1'], timeout=30)
    frames = np.frombuffer(raw, '<u2').reshape(2 * FRAMES, HEIGHT, WIDTH, 3)
    # Allow the same lossy H.264 conversion budget as test_apple_log_media,
    # checking every decoded channel on both sides of the cut.
    np.testing.assert_allclose(frames[:FRAMES] / 65535, source_level, rtol=0, atol=.025)
    np.testing.assert_allclose(frames[FRAMES:] / 65535, target_level, rtol=0, atol=.025)
    return frames


@pytest.mark.parametrize('post_lut', [False, True], ids=['plain', 'creative-lut'])
@pytest.mark.parametrize('source_input,target_input', [(SDR, LOG), (LOG, SDR)])
def test_grade_paste_preserves_target_input_in_preview_export_history_and_reopen(
        tmp_path, source_input, target_input, post_lut):
    media, levels = _synthetic_inputs(tmp_path.resolve())
    source = Clip('source', media[source_input].id, 0, 0, 0, FRAMES,
                  grade=Grade(input_encoding=source_input, exposure=EXPOSURE))
    target = Clip('target', media[target_input].id, 0, FRAMES, 0, FRAMES,
                  grade=Grade(input_encoding=target_input))
    if post_lut:
        # Each channel maps x -> .2 + .8x after exposure. A missing LUT or
        # incorrect placement differs by more than the H.264 error budget.
        cube = tmp_path / 'creative.cube'
        cube.write_text('LUT_3D_SIZE 2\n' + ''.join(
            f'{r} {g} {b}\n' for b in (.2, 1.) for g in (.2, 1.) for r in (.2, 1.)))
        source.grade.lut_path = str(cube.resolve())
    assert not target.grade.lut_path and not source.grade.lut_before_grade
    editor = Editor(Project(width=WIDTH, height=HEIGHT, media=list(media.values()), clips=[source, target]))
    before = deepcopy(editor.project)
    expected = deepcopy(before)
    expected.clips[1].grade.exposure = EXPOSURE
    expected.clips[1].grade.lut_path = source.grade.lut_path
    # Legacy exposure is a gain on normalized Rec.709 code values.
    source_level = levels[source_input] * 2 ** EXPOSURE
    original_level = levels[target_input]
    pasted_level = original_level * 2 ** EXPOSURE
    if post_lut:
        source_level = .2 + .8 * source_level
        pasted_level = .2 + .8 * pasted_level
    assert 0.1 < pasted_level - original_level and max(source_level, pasted_level) < 1

    engine = RenderEngine(timeout=30)
    try:
        baseline = _check_picture(engine.preview(editor.project), source_level, original_level)
        snapshot = capture_clip_attributes(editor.project, source)
        updates = build_attribute_updates(
            editor.project, [target], snapshot, include_grade=True, include_effects=False,
            include_transform=False, include_motion=False, include_audio=False)
        assert editor.project == before
        assert updates == {target.id: {'grade': expected.clips[1].grade}}
        assert snapshot.grade == before.clips[0].grade
        editor.update_clips_batch(updates)
        assert editor.project == expected
        assert editor.project.clips[1].grade.input_encoding == target_input
        pasted = _check_picture(engine.preview(editor.project), source_level, pasted_level)
        exported = _check_picture(engine.render(editor.project, tmp_path / 'pasted.mp4'),
                                  source_level, pasted_level)
        assert editor.undo() and editor.project == before and not editor.undo()
        np.testing.assert_array_equal(
            _check_picture(engine.preview(editor.project), source_level, original_level), baseline)
        assert editor.redo() and editor.project == expected and not editor.redo()
        np.testing.assert_array_equal(
            _check_picture(engine.preview(editor.project), source_level, pasted_level), pasted)
        path = tmp_path / 'pasted.lumen'
        editor.project.save(path)
    finally:
        engine.close()

    reopened = Project.load(path)
    assert reopened == expected
    # A fresh engine cannot reuse the pre-save preview or grade segment cache.
    engine = RenderEngine(timeout=30)
    try:
        np.testing.assert_array_equal(
            _check_picture(engine.preview(reopened), source_level, pasted_level), pasted)
        np.testing.assert_array_equal(
            _check_picture(engine.render(reopened, tmp_path / 'reopened.mp4'),
                           source_level, pasted_level), exported)
    finally:
        engine.close()

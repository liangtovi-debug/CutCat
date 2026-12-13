import json
import subprocess
from array import array
from copy import deepcopy

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, Clip, Project
from lumen.range_preview import RangePreviewError, validate_range
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


@pytest.mark.parametrize("width,height", [(1080, 1920), (1920, 1080)])
def test_build_hd_range_around_playhead(app, make_editor, tmp_path, width, height):
    page = make_editor()
    sw, sh = (90, 160) if width < height else (160, 90)
    green = bytes([0, 230, 0]) * (sw * sh)
    red = bytes([235, 0, 0]) * (sw * sh)
    blue = bytes([0, 0, 235]) * (sw * sh)
    source = tmp_path / "测试-source.mkv"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{sw}x{sh}", "-r", "8", "-i", "pipe:0",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.75",
                    "-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p",
                    "-c:a", "pcm_s16le", str(source)],
                   input=green * 3 + red * 4 + blue * 4 + green * 3, timeout=20, check=True)
    page.project.fps_num, page.project.fps_den = 8, 1
    item = probe(source)
    page.project.media.append(item)
    page.project.clips.append(Clip("range", item.id, page.project.video_tracks[0], 0, 0, 14))
    page.refresh()
    at = page.canvas_preset_choice.findData(f"{width}x{height}")
    assert at >= 0
    page.canvas_preset_choice.setCurrentIndex(at)
    assert (page.project.width, page.project.height) == (width, height)
    page.seek_frame(7)
    original = deepcopy(page.project)
    before_revision = page.editor.revision
    page.range_preview_action.trigger()
    dialog = page.range_preview_dialog
    dialog.radius.setValue(.5)
    assert dialog.snapshot is None
    assert dialog._bounds() == (3, 11)
    cache = None
    try:
        QTest.mouseClick(dialog.build_button, Qt.MouseButton.LeftButton)
        pump(app, lambda: dialog.state in ("ready", "unsupported") and not page.jobs,
             "HD range build did not finish", timeout=65)
        assert dialog.state == "ready", dialog.status.text()
        snapshot = dialog.snapshot
        cache = snapshot.path
        assert (snapshot.identity.start_frame, snapshot.identity.end_frame) == (3, 11)
        assert snapshot.work.composite_frames == 8
        assert snapshot.work.mixed_samples == 48000
        assert page.project == original and page.editor.revision == before_revision
        assert dialog.player is None  # Explicit Build must not start playback.
        info = json.loads(subprocess.check_output(
            [ffprobe_binary(), "-v", "error", "-count_frames", "-show_streams",
             "-of", "json", str(cache)], timeout=20))
        video, audio = info["streams"]
        assert (video["width"], video["height"], video["nb_read_frames"]) == (width, height, "8")
        assert (audio["codec_name"], audio["sample_rate"], audio["channels"]) == ("aac", "48000", 2)
        rgb = subprocess.check_output(
            [ffmpeg_binary(), "-v", "error", "-i", str(cache), "-an", "-vf", "scale=2:2",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], timeout=20)
        assert len(rgb) == 96
        for frame in range(8):
            red, green, blue = rgb[frame * 12:frame * 12 + 3]
            assert green < 50
            assert (red > 170 and blue < 50) if frame < 4 else (blue > 170 and red < 50)
        pcm = array("h")
        pcm.frombytes(subprocess.check_output(
            [ffmpeg_binary(), "-v", "error", "-i", str(cache), "-vn", "-ac", "1",
             "-t", "1.000", "-f", "s16le", "pipe:1"], timeout=20))
        assert len(pcm) == 48000
        interior = pcm[12000:36000]
        assert max(interior) > 1000
        crossings = sum(a <= 0 < b for a, b in zip(interior, interior[1:]))
        assert abs(crossings - 220) <= 2
    finally:
        dialog.reject()
        pump(app, lambda: not page.jobs and (cache is None or not cache.exists()),
             "Range cache cleanup timed out", timeout=15)


@pytest.mark.parametrize("width,height", [(1080, 1922), (1082, 1918), (2160, 3840), (1079, 1920)])
def test_range_preview_keeps_existing_hd_resource_limits(width, height):
    project = Project(width=width, height=height, captions=[Caption("guard", 0, 1, "x")])
    with pytest.raises(RangePreviewError, match="even SDR canvas"):
        validate_range(project, 0, 1)

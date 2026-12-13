import subprocess

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.final_frame_preview import FinalFramePreviewError, capture_final_frame_preview
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor
from test_studio_still_png import invoke


@pytest.mark.parametrize("width,height", [(1080, 1920), (1920, 1080)])
def test_final_png_from_hd_canvas_preset(app, make_editor, tmp_path, monkeypatch, width, height):
    page = make_editor()
    sw, sh = (90, 160) if height > width else (160, 90)
    green = bytes([0, 230, 0]) * (sw * sh)
    red = bytes([255, 0, 0]) * (sw * sh // 2)
    blue = bytes([0, 0, 255]) * (sw * sh // 2)
    source = tmp_path / "frames.mp4"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{sw}x{sh}", "-r", "25", "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p",
                    str(source)], input=green + red + blue + green, timeout=20, check=True)
    p = page.project
    p.fps_num, p.fps_den = 25, 1
    p.media.append(probe(source))
    p.clips.append(Clip("clip", p.media[-1].id, p.video_tracks[0], 0, 0, 3))
    page.refresh()
    at = page.canvas_preset_choice.findData(f"{width}x{height}")
    assert at >= 0
    page.canvas_preset_choice.setCurrentIndex(at)
    assert (page.project.width, page.project.height) == (width, height)
    page.seek_frame(1)
    out = tmp_path / "frame.png"
    warnings = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(str(a[2])))
    invoke(page)
    pump(app, lambda: not page.jobs, "HD still export timed out", timeout=60)
    assert not warnings, warnings
    result = QImage(str(out))
    assert (result.width(), result.height()) == (width, height)
    top, bottom = result.pixelColor(width // 2, height // 4), result.pixelColor(width // 2, 3 * height // 4)
    assert top.red() > 160 and max(top.green(), top.blue()) < 60
    assert bottom.blue() > 160 and max(bottom.red(), bottom.green()) < 60


@pytest.mark.parametrize("width,height", [(1080, 1922), (1082, 1918), (2160, 3840), (1079, 1920)])
def test_final_still_keeps_pixel_and_edge_limits(width, height):
    with pytest.raises(FinalFramePreviewError, match="even SDR canvas"):
        capture_final_frame_preview(Project(width=width, height=height), 0)

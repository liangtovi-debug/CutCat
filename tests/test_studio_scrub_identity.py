import subprocess
from fractions import Fraction
from time import monotonic

import pytest
from PySide6.QtTest import QTest

from lumen.media import ffmpeg_binary
from lumen.model import Clip, Grade, Media, Project
from lumen.source_playback import capture_scrub_frame, scrub_frame_cached
from test_studio_playback_integration import app, make_editor


@pytest.fixture
def media(tmp_path):
    path = tmp_path / 'two-colors.mp4'
    subprocess.run([
        ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-f', 'lavfi', '-i', 'color=c=red:s=96x64:r=60:d=0.916667',
        '-f', 'lavfi', '-i', 'color=c=blue:s=96x64:r=60:d=1.083333',
        '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0',
        '-c:v', 'libx264', '-threads:v', '1', '-g', '60',
        '-pix_fmt', 'yuv420p', str(path),
    ], check=True, capture_output=True, timeout=15)
    return Media('test-source', str(path), 'Synthetic colors', 2, 96, 64, fps_num=60)


def project(media, fps, source_in=0):
    return Project(width=320, height=180, fps_num=fps, media=[media],
                   clips=[Clip('clip', media.id, 0, 0, source_in, 30,
                               grade=Grade(exposure=-0.12))])


def color(r, g, b):
    if r > b + 100:
        return 'red'
    if b > r + 100:
        return 'blue'
    return (r, g, b)


def read_scrub(p, frame):
    width, height, pixels = capture_scrub_frame(p, frame)
    i = 3 * ((height // 2) * width + width // 2)
    return color(*pixels[i:i + 3])


@pytest.mark.parametrize('order', [(24, 30), (30, 24)])
def test_timeline_scrubs_in_same_window_use_each_projects_rate(app, make_editor, tmp_path, media, order):
    original = make_editor()
    host = original._project_tabs
    draft = type(original)(
        ui_language='en', workspace_settings=original.workspace_settings,
        shortcut_settings=original.workspace_settings, recovery_root=tmp_path / 'draft',
    )
    for page, fps in zip((original, draft), order):
        p = project(media, fps)
        page.project.fps_num = p.fps_num
        page.project.width, page.project.height = p.width, p.height
        page.project.media.extend(p.media)
        page.project.clips.extend(p.clips)
    host.add_draft(draft)

    for page in (original, draft, original):
        host.tabs.setCurrentWidget(page)
        page.seek_frame(24)
        end = monotonic() + 6
        while page.video.proxy_frame != 24 and monotonic() < end:
            QTest.qWait(15)
        assert page.video.proxy_frame == 24
        image = page.video.proxy_image
        pixel = image.pixelColor(image.width() // 2, image.height() // 2)
        assert color(pixel.red(), pixel.green(), pixel.blue()) == {24: 'blue', 30: 'red'}[page.project.fps_num]


def test_distinct_fractional_trims_do_not_share_cached_frames(media):
    earlier = project(media, 30, Fraction(133, 5))  # 0.8867 s; rounds to frame 27
    later = project(media, 30, Fraction(137, 5))    # 0.9133 s; also rounds to frame 27
    assert read_scrub(earlier, 0) == 'red'
    assert not scrub_frame_cached(later, 0)
    assert read_scrub(later, 0) == 'blue'


def test_equal_seek_times_on_same_sampling_grid_stay_warm_across_grade_changes(media):
    earlier = project(media, 30)
    assert read_scrub(earlier, 24) == 'red'
    assert scrub_frame_cached(earlier, 25)  # Far enough from the hard cut.
    equivalent = project(media, 30, 24)
    equivalent.clips[0].grade = Grade(exposure=-0.24)
    assert scrub_frame_cached(equivalent, 0)
    assert read_scrub(equivalent, 0) == 'red'
    assert capture_scrub_frame(equivalent, 0)[2] != capture_scrub_frame(earlier, 24)[2]

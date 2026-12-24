"""Translated video-mask centers on the original project-frame clock."""
import subprocess
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from lumen.clip_mask import ClipMask, MaskCenterKey
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.mask_tracking import track_mask, _follow
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.render import RenderEngine
from test_ui import app, window, pump_until


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(32)
    frames = np.full((12, 80, 128, 3), 100, np.uint8)
    patch = rng.integers(120, 255, (16, 16, 3), np.uint8)
    for i, frame in enumerate(frames):
        frame[32:48, 16+i*6:32+i*6] = patch
    src = tmp_path/'moving.mkv'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
                    '-pix_fmt', 'rgb24', '-s', '128x80', '-r', '12', '-i', 'pipe:0',
                    '-c:v', 'ffv1', '-pix_fmt', 'gbrp', str(src)],
                   input=frames.tobytes(), check=True, timeout=20)
    m = probe(src)
    mask = ClipMask(shape='rectangle', width=16/128, height=16/80, center_x=24/128, feather=0)
    return Project(width=128,height=80,fps_num=12,media=[m],clips=[Clip('c',m.id,0,0,0,12,mask=mask)])


def test_target_translation_saved_rendered_and_rebased(project, tmp_path):
    old = project.to_dict()
    assert 'center_keys' not in old['clips'][0]['mask']
    static = replace(project.clips[0], mask=ClipMask())
    assert 'mask' not in replace(project, clips=[static]).to_dict()['clips'][0]
    mask = track_mask(project, 'c', 0, Event(), lambda _:None)
    assert project.to_dict() == old
    assert len(mask.center_keys) == 2
    for i in range(12):
        assert mask.center_at(i) == pytest.approx(((24+6*i)/128,.5))
    ed = Editor(project)
    ed.update_clip('c', mask=mask)
    assert Project.from_dict(ed.project.to_dict()) == ed.project
    ed.undo()
    assert ed.project.to_dict() == old
    ed.redo()
    engine = RenderEngine()
    try:
        path = engine.render(ed.project, tmp_path/'tracked.mp4')
        raw = subprocess.check_output([ffmpeg_binary(), '-v','error','-i',str(path),
                                       '-f','rawvideo','-pix_fmt','gray','pipe:1'],timeout=20)
        frames = np.frombuffer(raw, np.uint8).reshape(12,80,128)
        for i, image in enumerate(frames):
            assert image[40,24+6*i] > 90
            assert image[40,110] < 10
        snapshot = capture_final_frame_preview(ed.project, 9)
        image = np.frombuffer(snapshot.rgb_bytes, np.uint8).reshape(80,128,3)
        assert image[40,78].mean()>90 and image[40,24].max()<10
    finally:
        engine.close()
    ed.split_clip('c', 5)
    right = next(c for c in ed.project.clips if c.start==5)
    assert right.mask.center_at(0) == mask.center_at(5)
    ed.trim_edge(right.id, 'left', 2)
    assert right.mask.center_at(0) == mask.center_at(7)
    ed.undo()
    ed.undo()
    assert ed.project.clips[0].mask == mask


def test_key_controls_use_worker_and_preserve_undo(window, app, project):
    window.editor = Editor(project)
    window.refresh()
    window.select_clip('c')
    window.mask_track_button.click()
    pump_until(app, lambda: not window.jobs, timeout=25)
    assert not window.test_warnings
    assert len(window.selected_clip().mask.center_keys)==2
    window.mask_next.click()
    assert window.timeline.playhead == 11
    window.mask_previous.click()
    assert window.timeline.playhead == 0
    window.seek_frame(5)
    window._commit_mask_field('center_y', .6)
    path = deepcopy(window.selected_clip().mask)
    assert len(path.center_keys)==3
    assert path.center_at(5)[1] == .6
    window.mask_delete_key.click()
    assert len(window.selected_clip().mask.center_keys)==2
    window.undo()
    assert window.selected_clip().mask == path
    window.mask_clear_keys.click()
    assert not window.selected_clip().mask.center_keys
    assert window.selected_clip().mask.center_y == .6


def test_tracking_refuses_ambiguous_and_cancelled_input(project):
    flat = np.full((100, 100, 3), 8, dtype=np.uint8)
    with pytest.raises(ValueError, match='textured target'):
        list(_follow([flat], (.5,.5), (.3,.3), Event()))
    target = np.random.default_rng(317).integers(0,256,flat.shape,np.uint8)
    with pytest.raises(ValueError, match='lost'):
        list(_follow([target,flat], (.5,.5), (.3,.3), Event()))
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        track_mask(project, 'c', 0, stop, lambda _:None)


@pytest.mark.parametrize('keys', [
    [MaskCenterKey(0, float('nan'), .5)], [MaskCenterKey(0, 0, 1.1)],
    [MaskCenterKey(0, True, .5)], [MaskCenterKey(.5, .5, .5)],
    [MaskCenterKey(1,.5,.5), MaskCenterKey(1,.5,.6)],
    [MaskCenterKey(i,.5,.5) for i in range(129)],
])
def test_invalid_keys_rejected(keys):
    with pytest.raises(ValueError, match='mask center'):
        ClipMask(center_keys=keys)


@pytest.mark.parametrize('change', ['file', 'playhead', 'cancel', 'refresh'])
def test_position_button_ignores_stale_files_and_rolls_back(window, app, project, monkeypatch, change):
    from pathlib import Path
    window.editor = Editor(project)
    window.refresh()
    window.select_clip('c')
    window.mask_track_button.click()
    job = window.mask_tracking_job
    assert job in window.jobs and job.wait(15000)
    if change == 'file':
        path = Path(project.media[0].path)
        copy = path.with_suffix('.new')
        copy.write_bytes(path.read_bytes())
        copy.replace(path)
    elif change == 'playhead':
        window.timeline.playhead = 1
    elif change == 'cancel':
        job.cancel.set()
    else:
        def fail():
            window.dirty = True
            window.revision += 1
            raise ValueError('tracking-refresh-failed')
        monkeypatch.setattr(window, 'changed', fail)

    def state():
        editor = window.editor
        return deepcopy((editor.project, editor.revision, editor._undo, editor._redo,
                         window.dirty, window.revision, window.timeline.playhead))
    before = state()
    pump_until(app, lambda: not window.jobs, timeout=25)
    assert not window.test_warnings
    assert state() == before
    assert not window.editor.can_undo and not window.selected_clip().mask.center_keys
    if change == 'refresh':
        assert 'tracking-refresh-failed' in window.statusBar().currentMessage()


@pytest.mark.parametrize('shape', ['linear', 'mirror', 'heart', 'star'])
def test_position_tracking_requires_bounded_box_geometry(project, shape):
    project.clips[0].mask.shape = shape
    with pytest.raises(ValueError, match='rectangle or ellipse'):
        track_mask(project, 'c', 0, Event(), lambda _: None)

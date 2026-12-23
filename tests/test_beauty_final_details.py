"""Exercise new clip-local settings through the agent, scrubbing, rendering and export."""
from copy import deepcopy

import numpy as np
import pytest

from lumen.beauty import BeautySettings, ADVANCED_FIELDS, SIDE_FIELDS
from lumen.face_detect import DetectedFace
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.mcp_server import CutCatMCPHandler, MCP_TOOLS
from lumen.media import probe
from lumen.model import Clip, Editor, Project
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from lumen.source_playback import capture_scrub_frame, clear_realtime_caches
from test_beauty_live_and_render import _synthetic_portrait_frame, _write_portrait_mp4, _decode_first_frame
from test_portrait_precision import mark, fixture


def test_agent_preserves_each_subject_and_validates_signed_fields():
    schema = next(t for t in MCP_TOOLS if t['name'] == 'apply_beauty')['inputSchema']['properties']
    for key in ADVANCED_FIELDS:
        assert schema[key]['minimum'] == (-1 if key in SIDE_FIELDS else 0)
        assert schema[key]['maximum'] == 1
    p = fixture()
    p.clips[1].beauty = BeautySettings(enabled=True, retouch_strokes=[mark()], right_eye_size=.6,
                                      target_face_index=0)
    editor = Editor(p)
    handler = CutCatMCPHandler(lambda: editor)
    baseline = deepcopy(editor.project)
    params = dict(preset='natural_clear', left_eye_size=-.53, tear_trough=.4)
    with pytest.raises(ValueError):
        handler.call_tool('apply_beauty', dict(params, tear_trough=-.1))
    assert editor.project == baseline
    handler.call_tool('apply_beauty', params)
    a, b = [clip.beauty for clip in editor.project.clips]
    assert a.left_eye_size == b.left_eye_size == -.53
    assert a.tear_trough == b.tear_trough == .4
    assert not a.retouch_strokes and not a.right_eye_size
    assert b.retouch_strokes == [mark()] and b.right_eye_size == .6
    assert b.target_face_index==0 and a.target_face_index==-1
    handler.call_tool('apply_beauty', dict(preset='off',clip_id='b'))
    assert editor.project.clips[1].beauty.is_default()
    editor.undo()
    editor.undo()
    assert editor.project == baseline


def test_advanced_only_survives_reload_preview_and_export(tmp_path, monkeypatch):
    clear_realtime_caches()
    frame, masks = _synthetic_portrait_frame()
    media = probe(_write_portrait_mp4(tmp_path/'portrait.mp4', frame, frames=6))
    face = DetectedFace(0, 110, 25, 100, 113, (142,72), (178,72), (160,86), (149,103), (171,103), .99)
    monkeypatch.setattr('lumen.beauty.detect_faces_rgb_u8', lambda *a,**kw: (face,))
    plain = Project(width=320,height=180,fps_num=24,media=[media],
                    clips=[Clip('c',media.id,0,0,0,6)])
    project = deepcopy(plain)
    project.clips[0].beauty = BeautySettings(enabled=True,left_eye_size=.82,cheek_fill=.96,
                                             eye_bags=1.,pore_refine=.9,smile_lines=.9)
    project = Project.from_dict(project.to_dict())

    def rgb(data):
        return np.frombuffer(data,dtype=np.uint8).reshape(180,320,3).astype(np.float32)

    def change(a,b):
        return np.abs(a-b)[masks['face']].mean()

    scrubs = [rgb(capture_scrub_frame(p,0)[2]) for p in (plain,project)]
    assert change(*scrubs) > 1.
    stills = [rgb(capture_final_frame_preview(p,0).rgb_bytes) for p in (plain,project)]
    assert change(*stills) > 1.
    preview = capture_range_preview(project,0,5)
    try:
        shown = _decode_first_frame(preview.path,320,180).astype(np.float32)
        assert np.abs(shown-stills[1]).mean() < 5.
    finally:
        preview.close()
    engine = RenderEngine(timeout=45)
    try:
        saved = [_decode_first_frame(engine.render(p,tmp_path/f'out{i}.mp4'),320,180).astype(np.float32)
                 for i,p in enumerate((plain,project))]
        assert change(*saved) > 1.
        assert np.abs(saved[1]-stills[1]).mean() < 5.
    finally:
        engine.close()
        clear_realtime_caches()

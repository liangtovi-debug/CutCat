"""Offline scene-cut, interchange, title-card and timeline tests."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog
import pytest

from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, Editor, Media, Project
from lumen.motion_plan import (BrandKit, Shot, Storyboard, board_draft, detect_board, encode_brand,
                               encode_motion, preview_html, read_document)
from lumen.ui_motion_plan import MotionPlanDialog
from test_ui import window, app, pump_until


def sample():
    media = Media('m', 'local.mov', 'local.mov', 8., 640, 360, True, True)
    return Project(media=[media], clips=[Clip('c', 'm', 0, 12, 7, 60)])


def board():
    return Storyboard(30, 1, BrandKit('Brand & co.'), (Shot(20, 35, '开头'), Shot(0, 15, 'Title', 'linear')))


def test_reordered_shots_keep_source_offsets_and_round_trip():
    p = sample()
    before = deepcopy(p)
    d = board_draft(p, p.clips[0], board())
    assert p == before and [(c.start, c.source_in, c.duration) for c in d.clips] == [(0,27,15), (15,7,15)]
    assert [c.slide_easing for c in d.captions] == ['ease-out', 'linear']
    assert [c.start for c in d.captions] == [0, 15] and d.caption_style.animation == 'slide_up'
    assert Project.from_dict(d.to_dict()) == d


def test_brand_and_motion_roundtrip_and_html_text_escaping(tmp_path):
    payload = '<script>alert("x")</script>'
    b = replace(board(), brand=BrandKit('</style>'), shots=(Shot(0, 30, payload), Shot(40, 50, 'skip', keep=False)))
    motion = tmp_path / 'Motion.md'
    motion.write_text(encode_motion(b), encoding='utf-8')
    assert read_document(motion) == b
    brand = tmp_path / 'brand.json'
    brand.write_text(encode_brand(b.brand), encoding='utf-8')
    assert read_document(brand, brand=True) == b.brand
    result = preview_html(b, 1080, 1920)
    assert '&lt;script&gt;' in result and '<script>' not in result and 'skip' not in result
    assert result.count('</style>') == 1 and 'default-src \'none\'' in result
    assert 'http:' not in result and 'https:' not in result and 'aspect-ratio:1080/1920' in result
    assert 'prefers-reduced-motion' in result and '--duration:1.00000000s' in result


@pytest.mark.parametrize('change', [
    ('"first": 20', '"first": -20'), ('"end": 35', '"end": 20'),
    ('"first": 20', '"first": true'), ('"#FFFFFF"', '"url(bad)"'),
    ('"ease-out"', '"linear; color:red"'), ('"fps_num": 30', '"fps_num": 30, "fps_num": 25'),
    ('"schema":', '"path":"ignored","schema":'), ('"keep": true', '"keep": false')
])
def test_untrusted_documents_rejected(tmp_path, change):
    path = tmp_path / 'Motion.md'
    path.write_text(encode_motion(board()).replace(*change), encoding='utf-8')
    with pytest.raises(ValueError):
        read_document(path)


def test_invalid_rate_and_out_of_clip_are_rejected():
    p = sample()
    for b in [replace(board(), fps_num=24), replace(board(), shots=(Shot(50, 61, 'overflow'),))]:
        with pytest.raises(ValueError):
            board_draft(p, p.clips[0], b)


def test_storyboard_ui_edit_save_restore_and_create(window, app, monkeypatch, tmp_path):
    window.editor = Editor(sample())
    window.refresh()
    before = deepcopy(window.project)
    drafts = []
    monkeypatch.setattr(window, '_open_movie_draft', lambda project, **kw: drafts.append(project))
    form = MotionPlanDialog(window, window.project.clips[0], board())
    form.show()
    app.processEvents()
    form.table.setCurrentCell(0, 3)
    form.move(1)
    form.split()
    assert len(form._read().shots) == 3
    form.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    form.table.item(0, 3).setText('Repeatable')
    form.fields['name'].setText('Demo')
    original = form._read()
    for kind, name in [('brand', 'brand.json'), ('motion', 'Motion.md'), ('html', 'demo.html')]:
        filename = str(tmp_path / name)
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (filename, ''))
        form.save(kind)
        assert Path(filename).is_file()
        if kind == 'html':
            assert 'Repeatable' in Path(filename).read_text(encoding='utf8')
            continue
        form.fields['name'].setText('Other')
        if kind == 'motion':
            form.table.item(0, 3).setText('Changed')
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (filename, ''))
        form.load(kind == 'brand')
        assert form._read() == original
    form.publish()
    assert len(drafts) == 1 and len(drafts[0].clips) == 2 and window.project == before


def test_ui_detects_real_scene_boundary_in_background(window, app, tmp_path):
    path = tmp_path / 'two.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-n',
        '-f','lavfi','-i','color=c=black:s=96x64:r=25:d=1',
        '-f','lavfi','-i','color=c=white:s=96x64:r=25:d=1',
        '-filter_complex','[0:v][1:v]concat=n=2:v=1:a=0', '-pix_fmt','yuv420p', '-c:v','libx264', str(path)],
        timeout=30, check=True)
    media = probe(path)
    p = Project(fps_num=25, media=[media], clips=[Clip('a', media.id, 0, 8, 0, 50)],
                captions=[Caption('a1', 8, 19, 'First')])
    window.editor = Editor(p)
    window.refresh()
    window.select_clip('a')
    window.storyboard_button.click()
    pump_until(app, lambda: not window.jobs and window.findChild(MotionPlanDialog) is not None, 15)
    form = window.findChild(MotionPlanDialog)
    try:
        assert [(s.first, s.end) for s in form._read().shots] == [(0,25), (25,50)]
        assert form._read().shots[0].title == 'First'
        window.editor.update_caption('a1', text='Stale')
        form.publish()
        assert form.isVisible()
    finally:
        form.reject()


@pytest.mark.parametrize('manual,solo', [(False,False),(True,False),(False,True),(True,True)])
def test_storyboard_v2_mute_restores_original_manual_clip_setting(manual,solo):
    p=sample()
    p.clips[0].track=1
    p.clips[0].muted=manual
    editor=Editor(p)
    if solo:
        editor.solo_track(2)
    else:
        editor.set_track_muted(1,True)
    before=deepcopy(editor.project)
    draft=board_draft(editor.project,editor.project.clips[0],board())
    assert all(c.muted for c in draft.clips) and draft.muted_tracks==[0]
    assert draft.track_clip_mutes=={c.id:manual for c in draft.clips}
    replay=Editor(Project.from_dict(draft.to_dict()))
    replay.set_track_muted(0,False)
    assert all(c.muted is manual for c in replay.project.clips)
    assert editor.project==before


def test_storyboard_keeps_selected_track_bus_and_master_with_true_pcm(tmp_path):
    import numpy as np
    from lumen.audio_bus import AudioStrip
    from test_audio_bus import pcm
    path=tmp_path/'angle.mov'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-n','-f','lavfi',
        '-i','color=red:size=160x90:r=30:d=2','-f','lavfi','-i',
        'sine=f=1000:sample_rate=48000:duration=2','-threads','1',
        '-c:v','libx264','-pix_fmt','yuv420p','-c:a','pcm_s16le',str(path)],
        timeout=30,check=True)
    m=probe(path)
    p=Project(media=[m],clips=[Clip('selected',m.id,1,0,0,60)],master_gain_db=-1.,
              audio_strips={'track:0':AudioStrip(gain_db=-50.),'track:1':AudioStrip(output='music',pan=1.),
                            'music':AudioStrip(gain_db=-4.,mid_db=2.),'effects':AudioStrip(pan=-1.),
                            'master':AudioStrip(limiter=True,ceiling_db=-4.)})
    before=deepcopy(p)
    single=replace(board(),shots=(Shot(0,60,'Title'),))
    d=board_draft(p,p.clips[0],single)
    assert d.clips[0].track==0
    assert d.audio_strips=={'track:0':p.audio_strips['track:1'],'music':p.audio_strips['music'],
                            'master':p.audio_strips['master']}
    assert Project.from_dict(d.to_dict())==d
    actual=pcm(d)
    np.testing.assert_array_equal(actual,pcm(p))
    assert np.max(np.abs(actual[:,1]))>.01 and not np.any(actual[:,0])
    assert p==before

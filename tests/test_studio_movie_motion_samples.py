"""Motion evidence and exact attachment order, without a live provider."""
import base64
from fractions import Fraction
from io import BytesIO
import json
import subprocess

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit, QPushButton

from lumen import movie_plan_api, movie_visual_plan as visual
from lumen.api_settings import ApiSettingsSession
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Media, Project
from lumen.movie_tools import movie_tool_spec, normalize_tool_result
from test_studio_movie_routing_ui import choose_mode, launch, wait_until
from test_studio_playback_integration import app, make_editor


def source(path, direction):
    frames = []
    for i in range(90):
        a = np.zeros((72, 96, 3), dtype=np.uint8)
        if direction:
            x = int(43 + (i - 45) * direction / 2)
            a[26:42, x:x + 10] = 255
        else:
            a[:] = 20 if i < 45 else 230
        frames.append(a.tobytes())
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'rawvideo',
                    '-pixel_format', 'rgb24', '-video_size', '96x72', '-r', '30',
                    '-i', 'pipe:0', '-an', '-pix_fmt', 'yuv420p', '-c:v', 'ffv1',
                    '-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc',
                    'bt709', '-colorspace', 'bt709', str(path)],
                   input=b''.join(frames), check=True, timeout=20)
    return probe(path)


def center(jpeg):
    with Image.open(BytesIO(jpeg)) as im:
        return np.nonzero(np.array(im.convert('L')) > 200)[1].mean()


@pytest.mark.parametrize('approve', [False, True])
def test_review_and_request_agree_on_motion_samples(
        app, make_editor, monkeypatch, tmp_path, request, approve):
    if not ffmpeg_available():
        pytest.skip('FFmpeg required')
    w = make_editor()
    for name, direction in [('cuts', 0), ('arrival', 1), ('departure', -1)]:
        w.editor.add_media(source(tmp_path / f'{name}.mkv', direction))
    w.refresh()
    choose_mode(w, 'api')
    w.api_settings_session = ApiSettingsSession('Fake', 'https://provider.invalid/v1',
                                               'fixture', protocol='openai')
    original = '  按动作走向选择镜头。\n保留一秒，不加字幕。  '
    review, sent = [], []
    host = w._project_tabs

    def fake_api(config, prompt, *, cancel, tool, images=()):
        if tool.stage == 'route':
            assert (prompt, images) == (original, ())
            return normalize_tool_result(tool, [('plan_visual_edit', {})])
        packet = movie_plan_api._prepare(config, prompt, images=images, tool=tool)
        sent.append(json.loads(packet.body))
        args = {'segments': [3], 'seconds': 1, 'orientation': 'keep', 'captions': False,
                'anchor_frames': [67]}
        reply = {'choices': [{'finish_reason': 'tool_calls', 'message': {'tool_calls': [
            {'type': 'function', 'function': {'name': 'create_edit_draft',
                                              'arguments': json.dumps(args)}}
        ]}}]}
        return movie_plan_api._extract(json.dumps(reply), packet)

    monkeypatch.setattr(movie_plan_api, 'generate_movie_plan', fake_api)
    timer = QTimer(w)
    def handle_review():
        dialog = QApplication.activeModalWidget()
        if dialog is None or dialog.objectName() != 'visualMovieConsent':
            return
        timer.stop()
        payload = dialog.findChild(QPlainTextEdit, 'visualMoviePayload')
        context = dialog.findChild(QPlainTextEdit, 'movieCandidateData')
        labels = [label.text() for label in dialog.findChildren(QLabel)
                  if label.text().startswith('Shot ')]
        review.append((payload.toPlainText(), json.loads(context.toPlainText()), labels, bool(sent)))
        if approve:
            dialog.findChild(QPushButton, 'confirmVisualMovieSend').click()
        else:
            dialog.reject()
    timer.timeout.connect(handle_review)
    timer.start(10)
    request.addfinalizer(timer.stop)
    def cleanup():
        for page in host.pages()[1:]:
            page.dirty = False
    request.addfinalizer(cleanup)
    assert launch(w, 'quick_movie_button', original)[-1] == ('review', original)
    wait_until(app, lambda: bool(review) and not w.jobs and (not approve or len(host.pages()) == 2))
    requested, context, labels, early_send = review[0]
    frames = [11, 33, 56, 78, 22, 67, 22, 67]
    assert requested == original and not early_send
    assert context['images_per_candidate'] == 2 and context['sample_frames'] == frames
    assert context['candidates'] == [[1,1,0,45], [2,1,45,90], [3,2,0,90], [4,3,0,90]]
    assert labels == [f'Shot {i//2+1} · {f/30:.2f}s' for i, f in enumerate(frames)]
    if not approve:
        assert not sent and host.pages() == (w,)
        return
    wire, = sent
    system, user = wire['messages']
    assert json.loads(system['content']) == context
    assert user['content'][0] == {'type':'text','text':original}
    images = [base64.b64decode(x['image_url']['url'].split(',', 1)[1])
              for x in user['content'][1:]]
    assert len(images) == len(frames)
    assert center(images[4]) + 45 < center(images[5])
    assert center(images[6]) > center(images[7]) + 45
    assert abs(center(images[4]) - center(images[7])) < 5
    draft = host.tabs.currentWidget().project
    assert not w.project.clips and draft.duration_frames == 30
    clip, = draft.clips
    assert (clip.source_in, clip.start, clip.duration) == (52, 0, 30)
    tools = {item['function']['name']: item['function']['parameters'] for item in wire['tools']}
    for name in ('create_edit_draft', 'create_paced_edit_draft'):
        assert tools[name]['properties']['anchor_frames']['maxItems'] == 40
        assert 'anchor_frames' not in tools[name]['required']
    assert 'anchor_frames' not in tools['unsupported_edit']['properties']


@pytest.mark.parametrize('candidates,n_bytes', [(45, 37000), (10, 90000)])
def test_dense_and_byte_limited_samples_keep_breadth(monkeypatch, tmp_path, candidates, n_bytes):
    path = tmp_path / 'probe.mp4'
    path.write_bytes(b'placeholder for fingerprint')
    m = Media('source', str(path), 'Synthetic', 30, 96, 72, True, False)
    p = Project(width=96, height=72, media=[m])
    # Fixed local candidates isolate frame count, bytes, and retry behavior.
    shots = tuple((0, i*12, i*12+12) for i in range(candidates))
    monkeypatch.setattr(visual, '_shot_windows', lambda *a: shots)
    jpeg = b'\xff\xd8' + bytes(n_bytes-4) + b'\xff\xd9'
    captures = []
    def capture(_m, t, _cancel):
        captures.append(t)
        return jpeg
    monkeypatch.setattr(visual, '_capture', capture)
    progress = []
    result = visual.prepare_visual_movie(p, ['source'], '按动作挑镜头', cancel=None,
                                         progress=progress.append)
    expected = min(candidates, 40)
    assert len(result.plan.candidates) == len(result.images) == expected
    assert result.images_per_candidate == 1
    assert result.sample_frames == tuple(c.start + 6 for c in result.plan.candidates)
    assert result.plan.candidates[0].start == 0 and result.plan.candidates[-1].start == shots[-1][1]
    assert captures[-expected:] == [Fraction(f, 30) for f in result.sample_frames]
    assert len(captures) == expected if candidates > 20 else len(captures) > expected
    assert progress == sorted(progress) and progress[-1] == 1.0
    tool = movie_tool_spec(result.plan.prompt, 'visual')
    context = json.loads(tool.context)
    assert context['sample_frames'] == list(result.sample_frames)
    packet = movie_plan_api._prepare(ApiSettingsSession('Fake', 'https://provider.invalid/v1',
                                  'fixture', protocol='openai'), '按动作挑镜头', result.images, tool)
    assert len(packet.body) < 2304 * 1024

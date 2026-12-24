"""Exercise an actual trimmed timeline through range video, MP4 and SRT outputs."""
from fractions import Fraction
import hashlib
import sys
import subprocess
import wave

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog

from lumen.caption_render import CaptionRenderError, font_identity
from lumen.media import ffmpeg_available, ffmpeg_binary
from lumen.model import CaptionStyle
from lumen.subtitles import read_srt
from lumen.ui_preview_selection import set_mark
from lumen.ui_range_preview import open_range_preview
from test_studio_export_resolution import export
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


def ff(*args, **kwargs):
    return subprocess.run([ffmpeg_binary(), '-nostdin', '-v', 'error', *args],
                          check=True, capture_output=True, timeout=40, **kwargs).stdout


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe are required')
def test_trimmed_import_range_delivery_and_srt_keep_their_clocks(
    app, make_editor, monkeypatch, tmp_path,
):
    w, h, n, samples = 320, 180, 40, 1920  # 25 fps, 48 kHz
    # A different luminance per source frame detects a one-frame offset.
    pictures = np.broadcast_to((45 + 4*np.arange(n, dtype=np.uint8))[:, None, None, None],
                               (n, h, w, 3)).copy()
    signal = np.arange(n*samples)
    hz = np.where(signal < 12*samples, 400, 1600)
    pcm = (16000*np.sin(2*np.pi*hz*signal/48000)).astype('<i2')
    audio_source, source = tmp_path/'tone.wav', tmp_path/'source.mkv'
    with wave.open(str(audio_source), 'wb') as audio:
        audio.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        audio.writeframes(pcm.tobytes())
    ff('-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '25', '-i', 'pipe:0',
       '-i', str(audio_source), '-c:v', 'ffv1', '-threads:v', '1', '-pix_fmt', 'yuv420p',
       '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
       '-color_range', 'tv', '-c:a', 'pcm_s16le', str(source), input=pictures.tobytes())
    original = hashlib.sha256(source.read_bytes()).digest()

    page = make_editor()
    page.project.width, page.project.height = w, h
    page.project.fps_num, page.project.fps_den = 25, 1
    style = CaptionStyle(font_family='Arial' if sys.platform in ('win32', 'darwin') else 'DejaVu Sans',
                         font_size=22, margin_bottom=14)
    try:
        font_identity(style)
    except CaptionRenderError as exc:
        pytest.skip(str(exc))
    page.project.caption_style = style
    monkeypatch.setattr(QFileDialog, 'getOpenFileNames', lambda *_: ([str(source)], ''))
    page.import_dialog()
    pump(app, lambda: bool(page.project.media) and not page.jobs, 'Media import did not finish')
    page.bin.setCurrentRow(0)
    page.add_selected_media()
    clip_id = page.selected_clip().id
    assert page.selected_clip().end == n
    page.trim_clip_edge(clip_id, 'left', 5)
    page.trim_clip_edge(clip_id, 'right', -10)
    c = page.selected_clip()
    assert (c.start, c.end, c.source_in, c.source_out) == (5, 30, 5, 30)
    page.editor.add_caption(4, 8, 'CROSSING CUE')
    page.editor.add_caption(19, 6, 'OUTSIDE CUE')
    page.refresh()
    before, revision = page.project.to_dict(), page.revision

    page.seek_frame(7)
    set_mark(page, 'in')
    page.seek_frame(16)
    set_mark(page, 'out')
    dialog = open_range_preview(page, selected=True)
    try:
        dialog.build_range()
        pump(app, lambda: dialog.current() and not page.jobs,
             'Selected range did not finish', timeout=45)
        shot = dialog.snapshot
        assert (shot.identity.start_frame, shot.identity.end_frame) == (7, 17)
        assert (shot.work.composite_frames, shot.work.mixed_samples) == (10, 10*samples)

        def decode_video(path):
            raw = ff('-i', str(path), '-map', '0:v:0', '-pix_fmt', 'gray',
                     '-threads:v', '1', '-f', 'rawvideo', 'pipe:1')
            return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.int16)

        def decode_audio(path):
            raw = ff('-i', str(path), '-map', '0:a:0', '-ac', '1', '-f', 's16le', 'pipe:1')
            return np.frombuffer(raw, '<i2').astype(np.float64)

        rv, ra = decode_video(shot.path), decode_audio(shot.path)
    finally:
        dialog.reject()
    pump(app, lambda: not page.jobs, 'Range cleanup did not finish', timeout=15)
    def choose(dialog, *, whole=False):
        dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData('h264_8bit'))
        assert dialog.range_only_choice.isChecked()
        if whole:
            dialog.range_only_choice.setChecked(False)

    selected = tmp_path/'marked.mp4'
    marked_video, marked_audio, _ = export(app, page, monkeypatch, selected, choose)
    assert int(marked_video['nb_read_frames']) == 10
    assert int(marked_audio['duration_ts'])*Fraction(marked_audio['time_base']) == Fraction(10, 25)
    marked, ma = decode_video(selected), decode_audio(selected)
    target = tmp_path/'delivery.mp4'
    video, audio, _ = export(app, page, monkeypatch, target, lambda dialog: choose(dialog, whole=True))
    assert int(video['nb_read_frames']) == 30 and int(audio['sample_rate']) == 48000
    assert int(audio['duration_ts'])*Fraction(audio['time_base']) == Fraction(30, 25)
    full, fa = decode_video(target), decode_audio(target)
    assert len(rv) == 10 and len(full) == 30
    # Confirm both outputs correspond to the source and to one another.
    for stack, expected in [(rv, 45+4*np.arange(7, 17)), (full[5:], 45+4*np.arange(5, 30))]:
        assert np.max(np.abs(stack[:, 10:25, 10:30].mean(axis=(1, 2)) - expected)) < 3
    # White caption glyphs override the neutral background by at least 40 luma.
    def caption_frames(stack):
        marks = (stack[:, h//2:, :] - stack[:, 15:25, 10:30].mean(axis=(1,2))[:,None,None]) > 40
        return np.flatnonzero(marks.sum(axis=(1,2)) > 50).tolist()
    assert len(marked) == 10 and len(ma) >= 10*samples
    assert caption_frames(marked) == list(range(5))
    assert np.max(np.abs(marked[:, 10:25, 10:30].mean(axis=(1, 2)) - (45+4*np.arange(7, 17)))) < 3
    assert caption_frames(rv) == list(range(5))
    assert caption_frames(full) == list(range(4, 12)) + list(range(19, 25))
    assert len(ra) >= 10*samples and len(fa) >= 30*samples
    inner_start, inner_end = 480, 10*samples - 1024
    full_start = 7*samples
    assert np.corrcoef(ra[inner_start:inner_end],
                       fa[full_start+inner_start:full_start+inner_end])[0,1] > .97
    assert np.corrcoef(ma[inner_start:inner_end],
                       fa[full_start+inner_start:full_start+inner_end])[0,1] > .97
    assert abs(ra[480:6*samples].max()) > 6000

    srt = tmp_path/'project.srt'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_, **kwargs: (str(srt), ''))
    page.export_srt()
    assert [(cue.start, cue.end, cue.text) for cue in read_srt(srt, page.project.fps)] == [
        (4, 12, 'CROSSING CUE'), (19, 25, 'OUTSIDE CUE')]
    assert hashlib.sha256(source.read_bytes()).digest() == original
    assert page.project.to_dict() == before and page.revision == revision

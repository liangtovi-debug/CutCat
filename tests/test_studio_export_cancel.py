"""Native Studio export cancellation at encoding and at publication."""
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
import re
from threading import Event

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from lumen import audio_beat, render, ui
from lumen.media import ffprobe_binary, probe
from lumen.model import Clip
from lumen.i18n import tr
from lumen.ui_color_export import ExportProfileDialog
from test_movie_music import pulse_file
from test_studio_export_fps import source
from test_studio_export_resolution import app, export
from test_studio_paused_trim import pump
from test_studio_playback_integration import make_editor


def open_export(page, monkeypatch, path, select):
    messages, notices, problems = [], [], []

    def choose():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, ExportProfileDialog)
            select(dialog)
            dialog.continue_button.click()
            assert not dialog.isVisible()
        except Exception as exc:
            problems.append(repr(exc))
            if dialog:
                dialog.reject()

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: notices.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: messages.append(a[2]))
    QTimer.singleShot(0, choose)
    page.export_button.click()
    assert not problems, problems
    assert page.export_job is not None
    return messages, notices


def choose_8k(dialog):
    profile = dialog.profile_choice
    profile.setCurrentIndex(profile.findData('hevc_8bit'))
    size = dialog.output_size_choice
    size.setCurrentIndex(size.findData('7680x4320'))


@pytest.mark.parametrize('uhd8', [False, True])
def test_cancel_while_real_encoder_is_live_and_retry(app,make_editor,monkeypatch,tmp_path,uhd8):
    page = make_editor()
    source(page,tmp_path,Fraction(25),4)
    path = tmp_path/'cancel-and-retry.mp4'
    keep = tmp_path/'unrelated.mp4'
    keep.write_bytes(b'keep existing file')
    before, revision = page.project.to_dict(), page.revision
    process_started = Event()
    commands = []
    original = render.subprocess.Popen

    def hold_input_open(args, *a, **kw):
        if '-progress' not in args or process_started.is_set():
            return original(args,*a,**kw)
        # Open one extra, unmapped FFmpeg input after the real project inputs,
        # preserving their stream numbers. With stdin still open, the real
        # encoder process waits for its first bytes regardless of GUI latency.
        # The normal retry below uses the untouched command and real inputs.
        at = len(args) - 1 - args[::-1].index('-i') + 2
        gate = ['-f', 'rawvideo', '-pixel_format', 'gray', '-video_size', '2x2',
                '-i', 'pipe:0']
        proc = original([*args[:at], *gate, *args[at:]], *a, stdin=render.subprocess.PIPE, **kw)
        commands.append((proc,Path(args[args.index('-progress')+1]),Path(args[-1])))
        process_started.set()
        return proc

    monkeypatch.setattr(render.subprocess,'Popen',hold_input_open)
    selection = choose_8k if uhd8 else lambda d:None
    messages, notices = open_export(page,monkeypatch,path,selection)
    try:
        pump(app,process_started.is_set,'Encoder not started',timeout=12)
        process, progress, staged = commands[0]
        assert process.poll() is None and staged.exists() and progress.exists()
        assert page.cancel_button.isEnabled()
        page.cancel_button.click()
        pump(app,lambda:not page.jobs,'Canceled worker did not exit',timeout=10)
    finally:
        if commands:
            commands[0][0].stdin.close()
        if page.jobs and page.cancel_button.isEnabled():
            page.cancel_button.click()
        pump(app,lambda:not page.jobs,'Encoder did not settle during cleanup',timeout=15)
    assert process.poll() is not None
    assert not path.exists() and not staged.exists() and not progress.exists()
    assert not messages and not notices
    assert page.progress_label.text()==tr('Canceled · sources unchanged')
    assert page.progress_bar.value()==0 and not page.cancel_button.isEnabled()
    assert keep.read_bytes()==b'keep existing file'
    assert page.project.to_dict()==before and page.revision==revision
    # Keep the same destination. Decode a short ordinary retry to avoid
    # relying on a restart of Qt or cleaning the directory manually.
    video,_,done = export(app,page,monkeypatch,path,lambda dlg:None)
    assert video['nb_read_frames']=='4' and done


def paced_native_export(monkeypatch, frame_count, rate='0.25'):
    encoders = []
    original = render.subprocess.Popen

    def pace_first_encode(args, *a, **kw):
        if '-progress' not in args or encoders:
            return original(args, *a, **kw)
        # Native FFmpeg, not a sleeping stub. Pace every input of the first
        # encode (including any substituted graded-frame cache), and disable x264 lookahead so genuine output starts
        # long before EOF. The same-path retry uses default production flags.
        encode = args.index('-preset')
        assert args[args.index('-c:v') + 1] == 'libx264'
        cmd = [args[0], '-stats_period', '0.05']
        for arg in args[1:encode]:
            if arg == '-i':
                cmd.extend(['-readrate', rate])
            cmd.append(arg)
        cmd += ['-tune', 'zerolatency', *args[encode:-1], '-flush_packets', '1', args[-1]]
        process = original(cmd, *a, **kw)
        encoders.append((process, Path(args[args.index('-progress') + 1]), Path(args[-1])))
        return process

    def positive_progress(page):
        if not encoders:
            return False
        process, report, staged = encoders[0]
        assert process.poll() is None, 'Encoder completed before cancellation could be tested'
        # Require a complete FFmpeg progress record with positive video frames,
        # not just a PID, an open input, staged MP4 header, or audio timestamp.
        stats = report.read_text(encoding='ascii')
        continuing = stats.split('progress=continue\n')[:-1]
        if not continuing or 'progress=end' in stats:
            return False
        match = re.search(r'^frame=\s*(\d+)[ \t]*$', continuing[-1], re.M)
        if not match:
            return False
        frames = int(match.group(1))
        progress = page.progress_bar.value()
        if not (0 < frames < frame_count and staged.stat().st_size > 0 and 60 < progress < 100):
            return False
        print(f'Cancel at {frames}/{frame_count} encoded frames, Studio progress {progress}%')
        return True

    monkeypatch.setattr(render.subprocess, 'Popen', pace_first_encode)
    return encoders, positive_progress


def test_cancel_after_real_frames_are_encoded(app, make_editor, monkeypatch, tmp_path):
    page = make_editor()
    frame_count = 120
    source(page, tmp_path, Fraction(25), frame_count)
    target = tmp_path / 'mid-encode.mp4'
    before, revision = page.project.to_dict(), page.revision
    encoders, positive_progress = paced_native_export(monkeypatch, frame_count)
    errors, notices = open_export(page, monkeypatch, target, lambda _: None)
    try:
        pump(app, lambda: positive_progress(page), 'FFmpeg did not report in-progress video frames', timeout=15)
        process, report, staged = encoders[0]
        assert page.cancel_button.isEnabled() and not target.exists()
        page.cancel_button.click()
        pump(app, lambda: not page.jobs, 'Mid-encode cancellation did not settle', timeout=12)
    finally:
        if page.jobs and page.cancel_button.isEnabled():
            page.cancel_button.click()
        pump(app, lambda: not page.jobs, 'Mid-encode cleanup did not settle', timeout=15)
    assert process.poll() is not None
    assert not target.exists() and not report.exists() and not staged.exists()
    assert not errors and not notices
    assert page.progress_label.text() == tr('Canceled · sources unchanged')
    assert page.progress_bar.value() == 0 and not page.cancel_button.isEnabled()
    assert page.project.to_dict() == before and page.revision == revision
    video, audio, done = export(app, page, monkeypatch, target, lambda _: None)
    assert video['nb_read_frames'] == str(frame_count) and audio['codec_name'] == 'aac' and done


@pytest.mark.parametrize('collision', [False, True])
def test_cancel_after_publication_has_started_keeps_true_outcome(app,make_editor,monkeypatch,tmp_path,collision):
    page = make_editor()
    source(page,tmp_path,Fraction(25),4)
    target=tmp_path/'publish.mp4'
    publishing, release = Event(),Event()
    operation = 'rename' if os.name == 'nt' else 'link'
    publish = getattr(os, operation)

    def wait_after_commit(src,dst,*args,**kwargs):
        if Path(dst)==target:
            if collision:
                target.write_bytes(b'another process owns this path')
            else:
                publish(src,dst,*args,**kwargs)
            publishing.set()
            assert release.wait(12)
            if not collision:
                return
        return publish(src,dst,*args,**kwargs)

    monkeypatch.setattr(render.os,operation,wait_after_commit)
    errors,success = open_export(page,monkeypatch,target,lambda d:None)
    try:
        pump(app,publishing.is_set,'Atomic publication did not start',timeout=12)
        page.cancel_button.click()
        assert page.progress_label.text() == tr('Finishing export…')
        assert not page.cancel_button.isEnabled() and not page.export_job.cancel.is_set()
    finally:
        release.set()
        pump(app,lambda:not page.jobs,'Export did not settle',timeout=12)
    assert target.is_file() and not list(tmp_path.glob('.lumen-render-*'))
    assert page.progress_label.text()==tr('Ready · local files only')
    if collision:
        assert target.read_bytes()==b'another process owns this path' and errors and not success
    else:
        assert success and not errors




def held_progress_job(page, release):
    def operation(_cancel, progress):
        progress(.37)
        assert release.wait(12)
    return page.start_job('Other background task', operation, lambda _: None, 'overlapping')


def test_activating_cached_preview_keeps_other_jobs_progress(app, make_editor, tmp_path):
    page = make_editor()
    source(page, tmp_path, Fraction(25), 4)
    path = tmp_path / 'source.mp4'
    page.preview_paths[(page.revision, 'bypass')] = path
    release = Event()
    job = held_progress_job(page, release)
    try:
        pump(app, lambda: page.progress_bar.value() == 37, 'Other task did not report progress')
        page.preview_mode_choice.setCurrentIndex(1)
        assert page.preview_revision == page.revision and page.loaded_preview_mode == 'bypass'
        assert Path(page.player.source().toLocalFile()) == path
        assert job in page.jobs
        assert page.progress_label.text() == 'Other background task'
        assert page.progress_bar.value() == 37
    finally:
        release.set()
        pump(app, lambda: not page.jobs, 'Overlapping task did not finish')


def test_video_export_completion_keeps_newer_jobs_progress(app, make_editor, monkeypatch, tmp_path):
    page = make_editor()
    source(page, tmp_path, Fraction(25), 4)
    path = tmp_path / 'real-output.mp4'
    published, finish_export, finish_other = Event(), Event(), Event()
    real_render = render.RenderEngine.render

    def hold_after_publication(engine, *args, **kwargs):
        result = real_render(engine, *args, **kwargs)
        if Path(result) == path:
            published.set()
            assert finish_export.wait(12)
        return result

    monkeypatch.setattr(render.RenderEngine, 'render', hold_after_publication)
    errors, success = open_export(page, monkeypatch, path, lambda _: None)
    try:
        pump(app, published.is_set, 'Export file was not published', timeout=15)
        assert path.stat().st_size > 0
        other = held_progress_job(page, finish_other)
        pump(app, lambda: page.progress_bar.value() == 37, 'Other task did not report progress')
        finish_export.set()
        pump(app, lambda: page.export_job is None, 'Export completion did not arrive')
        assert len(success) == 1 and not errors
        assert other in page.jobs and page.progress_label.text() == 'Other background task'
        assert page.progress_bar.value() == 37
    finally:
        finish_export.set()
        finish_other.set()
        pump(app, lambda: not page.jobs, 'Overlapping tasks did not finish')


@pytest.mark.parametrize('last', ['beat', 'export'])
def test_cancel_only_visible_job_while_beats_and_export_overlap(app, make_editor, monkeypatch, tmp_path, last):
    page = make_editor()
    frames = 120
    source(page, tmp_path, Fraction(25), frames)
    pulse = tmp_path / 'soundtrack.wav'
    pulse_file(pulse)
    music = probe(pulse)
    audio_track = page.project.audio_tracks[0]
    page.project.media.append(music)
    page.project.clips = [c for c in page.project.clips if c.track != audio_track]
    clip = Clip('soundtrack', music.id, audio_track, 0, 0, frames)
    page.project.clips.append(clip)
    page.project.validate()
    page.refresh()
    page.select_clip(clip.id)
    action = next(a for a in page.findChildren(QAction) if a.text() == tr('Detect music beats…'))
    assert action.isEnabled() and page.export_button.isEnabled()
    beat_started, beat_release = Event(), Event()
    real_detect = audio_beat.detect_clip_beats

    def held_detect(*args, **kwargs):
        beat_started.set()
        assert beat_release.wait(20)
        return real_detect(*args, **kwargs)

    monkeypatch.setattr(audio_beat, 'detect_clip_beats', held_detect)
    encoders, positive_progress = paced_native_export(monkeypatch, frames, rate='0.6')
    path = tmp_path / 'overlap.mp4'
    try:
        if last == 'export':
            action.trigger()
            pump(app, beat_started.is_set, 'Beat detector did not start')
        errors, notices = open_export(page, monkeypatch, path, lambda _: None)
        pump(app, lambda: positive_progress(page), 'Encoder did not emit frames', timeout=10)
        if last == 'beat':
            action.trigger()
            pump(app, beat_started.is_set, 'Beat detector did not start')
        export_job, beat_job = page.export_job, page.beat_detect_job
        current, other = (beat_job, export_job) if last == 'beat' else (export_job, beat_job)
        label = {'beat': tr('Detecting music beats…'), 'export': tr('Exporting project snapshot…')}
        assert page.progress_label.text() == label[last] and page.cancel_button.isEnabled()
        if last == 'beat':
            pump(app, lambda: page.progress_bar.value() == 20, 'Beat progress must be 20%, not 100%')
        with monkeypatch.context() as click_scope:
            mutations = []
            click_scope.setattr(ui, 'invalidate_source_viewer', lambda *a, **k: mutations.append(True))
            page.cancel_button.click()
            assert not mutations, 'Cancel invalidated an independent source viewer'
        assert current.cancel.is_set() and not other.cancel.is_set(), 'Cancel also stopped the undisplayed job'
        assert not page.cancel_button.isEnabled()
        # A second click while the canceled worker still owns the strip is
        # not permission to cancel an unrelated worker.
        page.cancel_button.click()
        assert not other.cancel.is_set()
        if last == 'beat':
            beat_release.set()
        else:
            assert not path.exists()
        pump(app, lambda: current not in page.jobs, 'Selected cancellation did not finish', timeout=7)
        assert other in page.jobs and page.progress_label.text() == label['export' if last == 'beat' else 'beat']
        if last == 'export':
            beat_release.set()
        pump(app, lambda: not page.jobs, 'Undisplayed job did not finish', timeout=20)
        assert not errors and not list(tmp_path.glob('.lumen-render-*'))
        if last == 'beat':
            assert not page.project.timeline_markers
            assert notices and path.is_file()
            streams = json.loads(subprocess.check_output([
                ffprobe_binary(), '-v', 'error', '-count_frames',
                '-show_entries', 'stream=codec_name,nb_read_frames', '-of', 'json', str(path),
            ], timeout=12))['streams']
            assert streams[0]['nb_read_frames'] == str(frames) and streams[1]['codec_name'] == 'aac'
        else:
            assert not notices and not path.exists()
            markers = page.project.timeline_markers
            assert len(markers) >= 5 and all(m.soundtrack_clip_id == clip.id for m in markers)
        assert encoders[0][0].poll() is not None
    finally:
        beat_release.set()
        if page.jobs:
            page.cancel_jobs()
            pump(app, lambda: not page.jobs, 'Overlap cleanup did not settle', timeout=16)


def test_approved_window_close_still_cancels_all_workers(app, make_editor, monkeypatch):
    page = make_editor()
    release = Event()
    started = [Event(), Event()]

    def operation(index, cancel, _progress):
        started[index].set()
        assert release.wait(10)

    jobs = [page.start_job(f'Overlap {index}', lambda c, p, i=index: operation(i, c, p),
                           lambda _: None, f'test_close_{index}') for index in range(2)]
    pump(app, lambda: all(event.is_set() for event in started), 'Workers never started')
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.Yes)
    try:
        page.close()
        assert page.closing and all(job.cancel.is_set() for job in jobs)
    finally:
        release.set()
        pump(app, lambda: not page.jobs, 'Window-close workers did not settle', timeout=12)

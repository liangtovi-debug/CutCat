"""Immutable per-batch project and per-file cancellation/publication."""
from fractions import Fraction
from pathlib import Path
import subprocess
import threading

import pytest
from PySide6.QtWidgets import QFileDialog
from lumen import delivery_queue as queue, ui_delivery_queue as ui
from lumen.color_output import ExportSettings
from lumen.delivery_queue import Delivery, DeliveryBatch, QueueCancellation
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project, Clip, Media
from test_ui import app, window, pump_until


def sample():
    media = Media('m', 'source.mp4', 'source', 3., 640, 360, True, True)
    return Project(media=[media], clips=[Clip('main', media.id, 0, 0, 0, 15)])


def batch(tmp_path):
    return [Delivery(tmp_path / 'a.mp4', ExportSettings('h264_8bit')),
            Delivery(tmp_path / 'b.mp4', ExportSettings('h264_8bit', (128, 72), Fraction(25)))]


def test_duplicate_and_existing_targets_abort_before_any_render(tmp_path, monkeypatch):
    outputs = batch(tmp_path)
    token = QueueCancellation()
    monkeypatch.setattr(queue, 'RenderEngine', lambda: pytest.fail('rendered before preflight'))
    with pytest.raises(ValueError):
        DeliveryBatch.capture(sample(), [outputs[0], outputs[0]]).run(token, None, None)
    outputs[-1].output.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        DeliveryBatch.capture(sample(), outputs).run(token, None, None)
    assert not outputs[0].output.exists() and outputs[-1].output.read_bytes() == b'keep'


def test_failure_does_not_bleed_mutations_or_stop_independent_output(tmp_path, monkeypatch):
    source = sample()
    frozen = DeliveryBatch.capture(source, batch(tmp_path))
    source.clips[0].gain_db = -3
    log = []
    def render(self, project, output, **options):
        assert project.clips[0].gain_db == 0
        if output.name == 'a.mp4':
            project.clips[0].gain_db = 12
            raise RuntimeError('codec unavailable')
        output.write_bytes(b'ok')
    monkeypatch.setattr(queue.RenderEngine, 'render', render)
    frozen.run(QueueCancellation(), lambda *_: None, lambda *args: log.append(args))
    assert log[1] == (0,'failed','codec unavailable') and log[-1][:2] == (1,'done')
    assert source.clips[0].gain_db == -3


def test_cancel_after_publication_preserves_first_and_stops_next(tmp_path, monkeypatch):
    outputs = batch(tmp_path)
    token = QueueCancellation()
    def render(self, project, destination, *, cancel, **kw):
        cancel.begin_publication()
        token.set()
        assert not cancel.is_set()
        destination.write_bytes(b'done')
    monkeypatch.setattr(queue.RenderEngine, 'render', render)
    DeliveryBatch.capture(sample(), outputs).run(token, lambda *_: None, lambda *_: None)
    assert outputs[0].output.read_bytes() == b'done' and not outputs[1].output.exists()


def test_offscreen_queue_action_routes_cancel_into_current_render(window, app, tmp_path, monkeypatch):
    window.editor = Editor(sample())
    window.refresh()
    window.delivery_queue_action.trigger()
    dialog = window.delivery_queue_dialog
    entered = threading.Event()
    def render(self, project, target, *, cancel, **opts):
        entered.set()
        assert cancel.wait(4)
        raise queue.RenderCancelled('stopped')
    monkeypatch.setattr(queue.RenderEngine, 'render', render)
    for item in batch(tmp_path):
        monkeypatch.setattr(ui, 'choose_export_settings', lambda *args: item.settings)
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(item.output), ''))
        dialog.add.click()
    assert dialog.table.rowCount() == 2
    dialog.start.click()
    assert entered.wait(2) and window.export_job and dialog.stop.isEnabled()
    dialog.stop.click()
    pump_until(app, lambda: not window.jobs)
    assert dialog.states == ['canceled', 'skipped'] and not window.test_warnings
    dialog.close()


def test_two_real_delivery_specs_from_one_snapshot(tmp_path):
    path = tmp_path / 'source.mp4'
    subprocess.run([ffmpeg_binary(), '-v','error','-nostdin','-n',
                    '-f','lavfi','-i','color=c=red:s=64x48:r=30:d=1',
                    '-f','lavfi','-i','sine=frequency=660:duration=1',
                    '-c:v','libx264','-c:a','aac',str(path)], timeout=30, check=True)
    media = probe(path)
    project = Project(width=64, height=48, media=[media], clips=[Clip('c', media.id, 0, 0, 0, 15)])
    items = batch(tmp_path)
    work = DeliveryBatch.capture(project, items)
    project.clips.clear()
    log = []
    work.run(QueueCancellation(), lambda *_: None, lambda *a: log.append(a))
    assert [s[1] for s in log] == ['running', 'done', 'running', 'done'], log
    a, b = (probe(i.output) for i in items)
    assert (a.width, a.height, a.fps_num) == (64,48,30)
    assert (b.width, b.height, b.fps_num) == (128,72,25)
    assert a.has_audio and b.has_audio

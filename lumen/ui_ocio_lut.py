"""Optional OCIO color-space browser, source frame inspection and LUT baking."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout
import numpy as np

from .i18n import tr, tr_error
from .i18n_widgets import QComboBox, QDialog, QLabel
from .ocio_lut import (ColorConfig, Transform, OcioError, MISSING, SDR_DISPLAY, SDR_VIEW,
                       PREVIEW_SIZE, export_cube, sample_source, transform_rgb)
from .render import ExportCancellation
from .timing import source_position
from .ui_interval_preview import plain_label
from .ui_media_bins import local_import_path
from .ui_transcript_edit import _action


def _source(window):
    clip = window.selected_parameter_clip()
    if clip is not None and window.project.is_video_track(clip.track):
        frame = window.timeline.playhead
        local = frame - clip.start if clip.start <= frame < clip.end else 0
        seconds = source_position(clip.timing, local) / window.project.fps
        mid = clip.media_id
    else:
        ids = window.selected_media_ids()
        if len(ids) != 1:
            return None, 0
        mid, seconds = ids[0], 0
    media = next((m for m in window.project.media if m.id == mid and m.has_video and not m.compound_id), None)
    return media, seconds


class OcioDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self.media, self.seconds = _source(window)
        self.config = self.job = self.rgb = None
        self.closed = False
        self.setWindowTitle(tr('OCIO · source and 3D LUT'))
        self.resize(920, 550)
        box = QVBoxLayout(self)
        self.status = plain_label('')
        box.addWidget(self.status)
        row = QHBoxLayout()
        self.studio = _action('ACES Studio 2.1', lambda: self.load_config(), row)
        self.browse = _action('Open .ocio…', self.choose, row)
        row.addStretch()
        row.addWidget(plain_label(tr('Cube size')))
        self.size_choice = QComboBox()
        for size in (17,33,65):
            self.size_choice.addItem(f'{size}³', size)
        self.size_choice.setCurrentIndex(1)
        row.addWidget(self.size_choice)
        box.addLayout(row)
        spaces = QHBoxLayout()
        self.source_space, self.target = QComboBox(), QComboBox()
        for label, widget in [(tr('Input encoding'),self.source_space), (tr('Output or display view'),self.target)]:
            spaces.addWidget(plain_label(label))
            widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            widget.setMinimumContentsLength(12)
            widget.setAccessibleName(label)
            spaces.addWidget(widget, 1)
            widget.currentIndexChanged.connect(self._refresh)
        box.addLayout(spaces)
        row = QHBoxLayout()
        self.before, self.after = QLabel(), QLabel()
        for label, widget in ((tr('Source codes'), self.before), (tr('Transformed codes'), self.after)):
            widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
            widget.setMinimumHeight(120)
            widget.setText(label)
            widget.setAccessibleName(label)
            widget.setStyleSheet('background: #11131c; border-radius: 6px;')
            row.addWidget(widget, 1)
        box.addLayout(row, 1)
        self.metadata = plain_label('')
        box.addWidget(self.metadata)
        if self.media:
            self.metadata.setText(tr('Source · {name} · {transfer} / {primaries} · {seconds:.3f}s',
                                     name=self.media.name, transfer=self.media.color_transfer,
                                     primaries=self.media.color_primaries, seconds=float(self.seconds)))
        else:
            self.metadata.setText(tr('Select a local video clip or one video in the media bin for a frame preview.'))
        box.addWidget(plain_label(tr('Source samples bypass the timeline grade and SDR tone map. Previews show clipped RGB codes on this UI, without HDR display calibration. The cube samples 0–1 only. Do not apply a camera conversion again to normalized footage.')))
        row = QHBoxLayout()
        self.sample = _action('Inspect source', self.inspect, row)
        row.addStretch()
        self.close_button = _action('Close', self.reject, row)
        self.cancel_task = _action('Cancel task', self.cancel, row)
        self.export = _action('Export .cube…', self.save, row)
        self.export.setObjectName('primary')
        box.addLayout(row)
        self.finished.connect(self._closed)
        self.load_config()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, tr('Open .ocio…'), '', 'OpenColorIO (*.ocio)')
        if path:
            self.load_config(path)

    def load_config(self, path=None):
        try:
            config = ColorConfig(local_import_path(path) if path else None)
        except (ValueError, OSError) as error:
            self._refresh()
            self.status.setText(tr(str(error)) if isinstance(error, OcioError) else tr_error(error))
            if str(error) == MISSING:
                self.studio.setEnabled(False)
                self.browse.setEnabled(False)
            return
        self.config = config
        source = 'Camera Rec.709'
        if self.media is not None:
            source = {'smpte2084': 'Rec.2100-PQ - Display', 'arib-std-b67': 'Rec.2100-HLG - Display',
                      'iec61966-2-1': 'sRGB Encoded Rec.709 (sRGB)', 'linear': 'Linear Rec.709 (sRGB)'}.get(
                          self.media.color_transfer, source)
            if self.media.input_encoding == 'apple_log_bt2020':
                source = 'Apple Log'
        for widget in (self.source_space, self.target):
            widget.blockSignals(True)
            widget.clear()
        for name in config.spaces:
            self.source_space.addItem(name, name)
            self.target.addItem(name, (name, ''))
        for display, view in config.views:
            self.target.addItem(f'{display} · {view}', (display, view))
        self.source_space.setCurrentIndex(max(0, self.source_space.findText(source)))
        preferred = self.target.findText(f'{SDR_DISPLAY} · {SDR_VIEW}')
        self.target.setCurrentIndex(preferred if preferred >= 0 else min(1, self.target.count()-1))
        for widget in (self.source_space, self.target):
            widget.blockSignals(False)
        self._refresh()

    def spec(self):
        return Transform(self.source_space.currentText(), *self.target.currentData())

    def _refresh(self, *_):
        idle = self.job is None
        for control in (self.studio, self.browse, self.size_choice, self.source_space, self.target):
            control.setEnabled(idle)
        self.sample.setEnabled(idle and self.media is not None and self.config is not None)
        self.export.setEnabled(False)
        self.cancel_task.setEnabled(not idle)
        if not idle or self.config is None:
            return
        self.after.setText(tr('Transformed codes'))
        try:
            spec = self.spec()
            self.target.setToolTip(self.target.currentText())
            self.source_space.setToolTip(spec.source)
            processor = self.config.processor(spec)
            if self.rgb is not None:
                for label, rgb in [(self.before, self.rgb), (self.after, transform_rgb(processor, self.rgb))]:
                    pixels = np.rint(np.clip(rgb, 0., 1.)*255).astype(np.uint8)
                    w, h = PREVIEW_SIZE
                    image = QImage(pixels.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
                    label.setPixmap(QPixmap.fromImage(image))
            self.status.setText(tr('OCIO 2.6 · {count} color spaces · {input_name} → {target}',
                                   count=len(self.config.spaces), input_name=spec.source, target=self.target.currentText()))
            self.export.setEnabled(True)
        except OcioError as exc:
            self.status.setText(tr(str(exc)))

    def cancel(self):
        if self.job is not None:
            self.job.cancel.set()

    def _closed(self, *_):
        self.closed = True
        self.cancel()
        if self.job is None:
            self.deleteLater()

    def _work(self, label, operation, *, writing=False):
        if self.owner.jobs or self.job is not None:
            self.status.setText(tr('Finish or cancel the current task first.'))
            return
        def started(job):
            self.job = job
            if writing:
                job.cancel = ExportCancellation()
            self._refresh()
            self.status.setText(label)
            job.finished.connect(self._finished)
        def success(value):
            if writing:
                self.saved = str(value)
            else:
                self.rgb = value
        self.saved = None
        self.owner.start_job(label, operation, success, 'ocio_lut', before_start=started,
                             is_current=lambda: not self.closed)

    def _finished(self):
        self.job = None
        if self.closed:
            self.deleteLater()
            return
        self._refresh()
        if self.saved:
            self.status.setText(tr('Saved {path}', path=self.saved))

    def inspect(self):
        path, seconds = self.media.path, self.seconds
        self._work(tr('Reading source codes…'), lambda cancel, progress: sample_source(path, seconds, cancel))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Export .cube…'), 'transform.cube', 'Cube LUT (*.cube)')
        if path:
            try:
                target = local_import_path(path)
                if target.suffix.lower() != '.cube':
                    target = target.with_name(target.name + '.cube')
            except ValueError as exc:
                self.status.setText(tr_error(exc))
                return
            config, spec, size = self.config, self.spec(), self.size_choice.currentData()
            self._work(tr('Baking OCIO transform…'),
                       lambda cancel, progress: export_cube(config, spec, target, size, cancel), writing=True)


def open_ocio(window):
    dialog = OcioDialog(window)
    dialog.open()

"""Serial exports of one frozen project. Publish is per file and never overwrites."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading

from .color_output import ExportSettings, validate_export_profile, validate_8k_timing, validate_video_bitrate
from .export_timing import ExportTiming
from .model import Project
from .render import ExportCancellation, RenderEngine, RenderCancelled


class QueueCancellation(threading.Event):
    """Cancel remaining work even when publication of one item already won."""
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._active = None

    def begin_item(self):
        with self._lock:
            self._active = ExportCancellation()
            if self.is_set():
                self._active.set()
            return self._active

    def set(self):
        with self._lock:
            super().set()
            if self._active is not None:
                self._active.set()


@dataclass(frozen=True)
class Delivery:
    output: Path
    settings: ExportSettings


@dataclass(frozen=True)
class DeliveryBatch:
    snapshot: str
    items: tuple[Delivery, ...]

    @classmethod
    def capture(cls, source, items):
        if not source.clips or not items:
            raise ValueError('Add timeline clips and at least one output.')
        # Project serialization normally canonicalizes a few scalar fields.
        # Keep every mutation, including normalization, off the live project.
        data = deepcopy(source).to_dict()
        return cls(json.dumps(data, ensure_ascii=False, allow_nan=False), tuple(items))

    def _preflight(self):
        snapshot = Project.from_dict(json.loads(self.snapshot))
        outputs = set()
        for item in self.items:
            settings = item.settings
            profile = validate_export_profile(snapshot, settings.profile, output_size=settings.output_size)
            timing = ExportTiming(settings.output_rate, settings.optical_flow)
            timing.validate_optical_flow(snapshot, settings.profile, settings.output_size)
            validate_video_bitrate(settings.profile, settings.video_bitrate_kbps)
            validate_8k_timing(snapshot, settings.output_size, timing, settings.video_bitrate_kbps)
            path = item.output.expanduser().absolute()
            if path.suffix.lower() not in profile.suffixes:
                raise ValueError('Output extension does not match the selected format.')
            if not path.parent.is_dir():
                raise ValueError('Output folder does not exist.')
            key = os.path.normcase(str(path.resolve()))
            if key in outputs:
                raise ValueError('Choose a different filename for each output.')
            if path.exists() or path.is_symlink():
                raise FileExistsError('Output already exists. Choose a new filename; overwriting is disabled.')
            outputs.add(key)

    def run(self, cancel: QueueCancellation, progress, notify):
        if cancel.is_set():
            return
        self._preflight()
        engine = RenderEngine()
        try:
            for index, item in enumerate(self.items):
                child = cancel.begin_item()
                if child.is_set():
                    break
                notify(index, 'running', '')
                settings = item.settings
                try:
                    # New project for every delivery, shared verified frame cache.
                    project = Project.from_dict(json.loads(self.snapshot))
                    engine.render(project, item.output, export_profile=settings.profile,
                                  output_size=settings.output_size, output_rate=settings.output_rate,
                                  optical_flow=settings.optical_flow, video_bitrate_kbps=settings.video_bitrate_kbps,
                                  cancel=child, progress=lambda p, i=index: progress((i+p) / len(self.items)))
                except RenderCancelled:
                    notify(index, 'canceled', '')
                    break
                except Exception as error:
                    # Preserve completed files and allow independent profiles to proceed.
                    notify(index, 'failed', str(error))
                else:
                    notify(index, 'done', '')
                progress((index+1) / len(self.items))
        finally:
            engine.close()

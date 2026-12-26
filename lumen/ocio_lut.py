"""Optional OCIO 2.6 transform inspection and bounded 3D LUT export.

The source viewer samples camera code values before CutCat's SDR conversions.
A baked table samples [0,1]^3. It cannot describe unbounded scene-linear data,
metadata, alpha, or an HDR display pipeline. It is never attached automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from . import media_process as subprocess
from .color import _load_cube, apply_lut
from .color_media import read_source_color
from .media import ffmpeg_binary


STUDIO = 'studio-config-v5.0.0_aces-v2.1_ocio-v2.6'
SDR_DISPLAY = 'Rec.1886 Rec.709 - Display'
SDR_VIEW = 'ACES 2.0 - SDR 100 nits (Rec.709)'
MISSING = 'This build needs the optional OpenColorIO 2.6.0 runtime. Use an OCIO-enabled build or import an existing .cube LUT.'
CONFIG_ERROR = 'Use a self-contained local .ocio config without external files or environment variables.'
INVALID = 'The selected OCIO transform is unavailable, dynamic or invalid.'
SOURCE_ERROR = 'Cannot sample the local source frame. Check the selected video and FFmpeg.'
EXISTS = 'Output already exists. Choose a new filename; overwriting is disabled.'
MAX_CONFIG = 4 * 1024 * 1024
PREVIEW_SIZE = (432, 244)


class OcioError(ValueError):
    pass


def runtime():
    # Import only the optional installed package at the explicit UI entry.
    # Never add user-provided config, DLL, search or plugin paths.
    if os.environ.get('OCIO_PYTHON_LOAD_DLLS_FROM_PATH') == '1':
        raise OcioError(MISSING)
    try:
        import PyOpenColorIO as ocio
    except (ImportError, OSError):
        raise OcioError(MISSING) from None
    if getattr(ocio, '__version__', None) != '2.6.0':
        raise OcioError(MISSING)
    return ocio


def _plain_name(name):
    return isinstance(name, str) and 0 < len(name) <= 256 and name.isprintable()


@dataclass(frozen=True)
class Transform:
    source: str
    target: str
    view: str = ''


class ColorConfig:
    """Own the config snapshot. Never resolve user-specified dependencies."""
    def __init__(self, path=None):
        ocio = runtime()
        self._proxy = None
        try:
            if path is None:
                config = ocio.Config.CreateFromBuiltinConfig(STUDIO)
            else:
                path = Path(path)
                if (path.suffix.lower() != '.ocio' or str(path).startswith(('//', chr(92)*2))
                        or not path.is_file() or path.is_symlink()):
                    raise OcioError(CONFIG_ERROR)
                with path.open('rb') as f:
                    raw = f.read(MAX_CONFIG + 1)
                if len(raw) > MAX_CONFIG or b'\x00' in raw or b'FileTransform' in raw:
                    raise OcioError(CONFIG_ERROR)
                snapshot = raw.decode('utf-8-sig')

                class LocalConfig(ocio.PyConfigIOProxy):
                    def getConfigData(self):
                        return snapshot

                    def getLutData(self, name):
                        raise OcioError(CONFIG_ERROR)

                    def getFastLutFileHash(self, name):
                        raise OcioError(CONFIG_ERROR)

                self._proxy = LocalConfig()
                config = ocio.Config.CreateFromConfigIOProxy(self._proxy)
                if 'FileTransform' in config.serialize() or list(config.getEnvironmentVarNames()):
                    raise OcioError(CONFIG_ERROR)
                config.clearSearchPaths()
            config.validate()
            self.config = config
            self.spaces = tuple(name for name in config.getColorSpaceNames()
                                if _plain_name(name) and not config.getColorSpace(name).isData())
            self.views = tuple((display, view) for display in config.getDisplays()
                               for view in config.getViews(display) if _plain_name(display) and _plain_name(view))
            if not self.spaces or max(len(self.views), len(self.spaces)) > 1024:
                raise OcioError(CONFIG_ERROR)
            self.digest = hashlib.sha256(config.serialize().encode('utf-8')).hexdigest()
        except Exception:
            raise OcioError(CONFIG_ERROR) from None

    def processor(self, spec: Transform):
        ocio = runtime()
        try:
            context = ocio.Context()
            if spec.source not in self.spaces:
                raise OcioError(INVALID)
            if spec.view and (spec.target, spec.view) in self.views:
                p = self.config.getProcessor(context, spec.source, spec.target, spec.view, ocio.TRANSFORM_DIR_FORWARD)
            elif not spec.view and spec.target in self.spaces:
                p = self.config.getProcessor(context, spec.source, spec.target)
            else:
                raise OcioError(INVALID)
            if p.isDynamic():
                raise OcioError(INVALID)
            return p.getDefaultCPUProcessor()
        except Exception:
            raise OcioError(INVALID) from None


def transform_rgb(processor, rgb):
    pixels = np.array(rgb, dtype=np.float32, order='C', copy=True)
    if pixels.ndim < 1 or pixels.shape[-1] != 3 or not np.isfinite(pixels).all():
        raise OcioError(INVALID)
    try:
        processor.applyRGB(pixels)
    except Exception:
        raise OcioError(INVALID) from None
    if not np.isfinite(pixels).all():
        raise OcioError(INVALID)
    return pixels


def bake_cube(config, spec, size=33, cancel=None):
    if type(size) is not int or size not in (17, 33, 65):
        raise OcioError(INVALID)
    processor = config.processor(spec)
    axis = np.linspace(0., 1., size, dtype=np.float32)
    green, red = np.meshgrid(axis, axis, indexing='ij')
    plane = np.stack((red, green, red.copy()), axis=-1)
    rows = [f'# CutCat OCIO 2.6.0 / config SHA256 {config.digest}',
            f'# Input: {spec.source}', f'# Output: {spec.target}', f'# View: {spec.view}',
            f'LUT_3D_SIZE {size}', 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1']
    for blue in axis:
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        plane[..., 2] = blue
        pixels = transform_rgb(processor, plane)
        rows.extend('%.9g %.9g %.9g' % tuple(pixel) for pixel in pixels.reshape(-1, 3))
    data = ('\n'.join(rows) + '\n').encode('utf-8')
    # Verify the red-fastest order and text round-trip before publishing.
    table = _load_cube(data)
    probes = np.array([[0,0,0], [1,1,1], [.25,.5,.75], [.75,.5,.25]], dtype=np.float32)
    if not np.allclose(apply_lut(probes, table), transform_rgb(processor, probes), atol=1e-5, rtol=1e-5):
        raise OcioError(INVALID)
    return data


def export_cube(config, spec, path, size=33, cancel=None):
    from .render import ExportCancellation
    path = Path(path).absolute()
    if path.suffix.lower() != '.cube':
        raise OcioError(INVALID)
    if path.exists() or path.is_symlink():
        raise OcioError(EXISTS)
    data = bake_cube(config, spec, size, cancel)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.ocio-') as folder:
        stage = Path(folder) / 'result.cube'
        stage.write_bytes(data)
        if isinstance(cancel, ExportCancellation):
            cancel.begin_publication()
        elif cancel is not None and cancel.is_set():
            raise InterruptedError
        if os.name == 'nt':
            stage.rename(path)
        else:
            os.link(stage, path)
    return path


def sample_source(path, seconds, cancel):
    """Decode native RGB codes using only matrix/range, without a transfer conversion."""
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError
    if str(path).startswith(('//', chr(92)*2)) or not Path(path).is_absolute():
        raise OcioError(SOURCE_ERROR)
    run = partial(subprocess.run_cancellable, check_cancel=check)
    try:
        info = read_source_color(path, 15, ValueError, run_process=run)
        width, height = PREVIEW_SIZE
        vf = (f'zscale=matrixin={info.matrix}:rangein={info.range}:matrix=gbr:range=full,'
              f'format=gbrp16le,scale={width}:{height}:force_original_aspect_ratio=decrease,'
              f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=rgb48le')
        result = run([ffmpeg_binary(), '-v','error','-nostdin','-threads','1',
                      '-protocol_whitelist','file,pipe','-ss',f'{float(seconds):.9f}', '-i',str(path),
                      '-map','0:V:0','-frames:v','1','-an','-vf',vf,'-pix_fmt','rgb48le',
                      '-threads','1','-f','rawvideo','pipe:1'], timeout=20, capture_output=True)
        if result.returncode or len(result.stdout) != width * height * 6:
            raise OcioError(SOURCE_ERROR)
        return np.frombuffer(result.stdout, '<u2').reshape(height, width, 3).astype(np.float32) / 65535.
    except (ValueError, OSError, subprocess.SubprocessError):
        raise OcioError(SOURCE_ERROR) from None


def runtime_smoke():
    config = ColorConfig()
    spec = Transform('Linear Rec.709 (sRGB)', 'Camera Rec.709')
    cube = _load_cube(bake_cube(config, spec, 17))
    sample = np.array([[.25,.5,.75]], dtype=np.float32)
    rendered = apply_lut(sample, cube)
    expected = 1.099 * sample ** .45 - .099
    delta = float(np.max(np.abs(rendered - expected)))
    if delta > .001:
        raise OcioError(INVALID)
    return dict(version=runtime().__version__, config=STUDIO, spaces=len(config.spaces),
                linear_to_rec709_max_error=delta, hdr_delivery=False)

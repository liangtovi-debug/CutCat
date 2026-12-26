"""Linear-light Rec.2100 captions on a lossless 10-bit hard-cut timeline.

The only 8-bit image is a glyph coverage mask. The picture stays in its native
10-bit 4:2:0 range, apart from covered samples, which are decoded to float32
linear Rec.2020. Scan in even-height strips to bound color-conversion memory.
"""
from __future__ import annotations

from bisect import bisect_right
from contextlib import suppress
from dataclasses import replace
import hashlib
import threading
import time

import numpy as np

from . import media_process
from .caption_render import CaptionRenderError
from .live_captions import CaptionStage, supports
from .ocio_lut import ColorConfig, OcioError, Transform, transform_rgb
from .render import RenderError


_INVALID = 'HDR subtitles require visible text within the video, a supported layout and a canvas up to 4096 × 2160 pixels.'
_DECOR = 'For HDR karaoke, turn off the caption box and shadow or export in SDR.'
_FONT = 'Could not render every HDR subtitle. Check the selected font, glyph coverage and safe margins.'
_ENCODE = 'HDR subtitle processing failed. Check the source, available space and 10-bit HEVC encoder.'
_OCIO = 'HDR subtitles need the verified OpenColorIO 2.6.0 runtime and Rec.2100 display transforms.'
_ENCODINGS = {'arib-std-b67': 'Rec.2100-HLG - Display', 'smpte2084': 'Rec.2100-PQ - Display'}
_KR, _KG, _KB = .2627, .678, .0593


def _coverage_style(style):
    # Three independent coverage channels. A fourth color could be mistaken
    # for a mixture of the others. Reject unsupported decorations up front.
    if style.animation == 'karaoke' and (style.box_enabled or style.shadow_enabled):
        raise RenderError(_DECOR)
    return replace(style, color='#FF0000', outline_color='#00FF00',
                   karaoke_highlight_color='#0000FF')


def check_captions(project, end):
    if (not supports(project) or max(project.width, project.height) > 4096
            or min(project.width, project.height) > 2160
            or any(not cue.text.strip() or cue.end > end for cue in project.captions)):
        raise RenderError(_INVALID)
    _coverage_style(project.caption_style)


class _Coverage(CaptionStage):
    """Use the playback shaper, position, animation and per-layer clock."""

    def _tile(self, *args):
        tile = super()._tile(*args)
        if not tile.image.getbbox():
            raise CaptionRenderError(_FONT)
        return tile


class HDRCompositor:
    def __init__(self, project, transfer, white, cancel):
        self.width, self.height = project.width, project.height
        self.cancel = cancel
        style = project.caption_style
        mask_style = _coverage_style(style)
        config = ColorConfig()
        encoding = _ENCODINGS[transfer]
        linear = 'Linear Rec.2020'
        self.decode = config.processor(Transform(encoding, linear))
        self.encode = config.processor(Transform(linear, encoding))
        text = config.processor(Transform('sRGB - Display', linear))
        colors = [list(bytes.fromhex(c[1:])) for c in (style.color, style.outline_color,
                                                       style.karaoke_highlight_color)]
        # The pinned OCIO Studio display encodings use 1.0 linear = 100 nits.
        # HLG is interpreted on a nominal 1000-nit display.
        self.fill, self.stroke, self.highlight = (
            transform_rgb(text, np.float32(colors)/255) * np.float32(white/100))
        self.starts = sorted(c.start for c in project.captions)
        self.stops = sorted(c.end for c in project.captions)
        self.dynamic = style.animation != 'none' or any(c.tracking_keyframes for c in project.captions)
        self.mask = None
        self.span = None
        self.blank = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.stage = _Coverage(replace(project, caption_style=mask_style), self.width, self.height, cancel)

    def close(self):
        self.stage.close()

    def apply(self, frame, data, check):
        """Modify one mutable, planar yuv420p10le frame in place."""
        check()
        starts, stops = bisect_right(self.starts, frame), bisect_right(self.stops, frame)
        if starts == stops:
            return
        if self.dynamic or self.span != (starts, stops):
            self.mask = self.stage.apply(frame, self.blank, self.cancel)
            if not self.mask[..., 3].any():
                raise RenderError(_FONT)
            self.span = (starts, stops)
        w, h = self.width, self.height
        y, cb, cr = np.split(np.frombuffer(data, '<u2'), [w*h, w*h*5//4])
        y = y.reshape(h, w)
        for top in range(0, h, 64):
            check()
            mask = self.mask[top:top+64]
            iy, ix = np.nonzero(mask[..., 3])
            if not len(ix):
                continue
            coverage = mask[iy, ix].astype(np.float32)
            iy += top
            block = (iy//2) * (w//2) + ix//2
            # Rec.2100 non-constant-luminance Y'CbCr, 10-bit limited range.
            luma = (y[iy, ix].astype(np.float32) - 64) / 876
            u, v = [(plane[block].astype(np.float32) - 512) / 896 for plane in (cb, cr)]
            r = luma + 2*(1-_KR)*v
            b = luma + 2*(1-_KB)*u
            g = (luma - _KR*r - _KB*b) / _KG
            linear = transform_rgb(self.decode, np.clip(np.stack((r, g, b), axis=1), 0, 1))
            alpha = coverage[:, 3:4] / 255
            total = coverage[:, 0:1] + coverage[:, 1:2] + coverage[:, 2:3]
            if np.any(total == 0):
                raise RenderError(_FONT)
            ink = (coverage[:, 0:1]*self.fill + coverage[:, 1:2]*self.stroke
                   + coverage[:, 2:3]*self.highlight) / total
            composed = linear * (1-alpha) + ink * alpha
            encoded = np.clip(transform_rgb(self.encode, composed), 0, 1)
            y2 = encoded[:, 0]*_KR + encoded[:, 1]*_KG + encoded[:, 2]*_KB
            y[iy, ix] = np.rint(64 + 876*y2).astype('<u2')
            # Each chroma sample covers four luma pixels. Add only the
            # covered pixels' deltas. Untouched blocks retain every code.
            ids, inverse = np.unique(block, return_inverse=True)
            for plane, channel, k, before in ((cb, 2, _KB, u), (cr, 0, _KR, v)):
                after = (encoded[:, channel] - y2) / (2*(1-k))
                diff = np.bincount(inverse, weights=after-before)
                mixed = plane[ids].astype(np.float64) + (896/4)*diff
                plane[ids] = np.rint(np.clip(mixed, 0, 1023)).astype('<u2')


def _pipe(project, stage, decode, encode, cancel, check, progress):
    """Pipe frames once, with bounded wait and a kill path for blocked I/O."""
    size = project.width * project.height * 3
    count = project.duration_frames
    digest = hashlib.sha256()
    done = threading.Event()
    deadline = time.monotonic() + 3600
    reader = writer = None
    try:
        with media_process.EncoderJob() as decoder, media_process.EncoderJob() as encoder:
            reader = decoder.watch(media_process.Popen(
                decode, stdin=media_process.DEVNULL, stdout=media_process.PIPE, stderr=media_process.DEVNULL))
            writer = encoder.watch(media_process.Popen(
                encode, stdin=media_process.PIPE, stdout=media_process.PIPE, stderr=media_process.DEVNULL))

            def watchdog():
                while not done.wait(.1):
                    if time.monotonic() > deadline or (cancel is not None and cancel.is_set()):
                        media_process.terminate_process_tree(reader)
                        media_process.terminate_process_tree(writer)
                        return

            guard = threading.Thread(target=watchdog, daemon=True, name='cutcat-hdr-caption-guard')
            guard.start()
            try:
                buf = bytearray(size)
                for frame in range(count):
                    check()
                    if reader.stdout.readinto(buf) != size:
                        check()
                        raise RenderError(_ENCODE)
                    stage.apply(frame, buf, check)
                    digest.update(buf)
                    if writer.stdin.write(buf) != size:
                        raise RenderError(_ENCODE)
                    if progress and frame % 12 == 0:
                        progress(.30 + .46*(frame + 1)/count)
                writer.stdin.close()
                if reader.stdout.read(1) or reader.wait() or writer.wait():
                    check()
                    raise RenderError(_ENCODE)
                actual = writer.stdout.read(128)
                check()
                if actual.strip() != b'SHA256=' + digest.hexdigest().encode('ascii'):
                    raise RenderError('HDR output verification failed. No file was saved.')
                return actual
            finally:
                done.set()
                guard.join()
    except OSError as exc:
        check()
        raise RenderError(_ENCODE) from exc
    finally:
        for pipe in (reader.stdout if reader else None, writer.stdin if writer else None,
                     writer.stdout if writer else None):
            if pipe is not None:
                with suppress(OSError):
                    pipe.close()


def encode_with_captions(project, transfer, white, decode, encode, cancel, check, progress):
    check()
    try:
        stage = HDRCompositor(project, transfer, white, cancel)
        try:
            return _pipe(project, stage, decode, encode, cancel, check, progress)
        finally:
            stage.close()
    except OcioError as exc:
        raise RenderError(_OCIO) from exc
    except CaptionRenderError as exc:
        raise RenderError(_FONT) from exc

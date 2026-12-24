"""macOS Main 10 SDR. Probe real 10-bit samples and verify before publication."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import media_process as proc
from .media import ffprobe_binary


_REC709 = dict(color_range='tv', color_space='bt709', color_primaries='bt709', color_transfer='bt709')
_TAGS = 'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709'


def output_filters(software):
    # Only subsample chroma after the 4:2:2 composite and any delivery resize.
    # VT consumes interleaved P010; both bitstreams must decode to planar 10-bit.
    pack = '' if software else ',format=p010le'
    return 'format=yuv420p10le' + pack + ',' + _TAGS


def codec_args(software, size, rate):
    width, height = size
    bitrate = max(16_000_000, int(width * height * rate * .35))
    # Avoid invalid DTS reordering on very short libx265 MP4s (including
    # two-frame UHD cuts). Keep the video and audio on their exact clocks.
    args = (['-c:v', 'libx265', '-preset', 'fast', '-threads:v', '2', '-bf', '0',
             '-x265-params', 'frame-threads=1:pools=2:log-level=error', '-pix_fmt', 'yuv420p10le']
            if software else ['-c:v', 'hevc_videotoolbox', '-allow_sw', '0', '-pix_fmt', 'p010le'])
    return [*args, '-profile:v', 'main10', '-b:v', str(bitrate), '-tag:v', 'hvc1']


def _matches(record, expected):
    return isinstance(record, dict) and all(record.get(k) == v for k, v in expected.items())


def valid_result(data, size, count, *, audio):
    if not isinstance(data, dict):
        return False
    streams, frames = data.get('streams'), data.get('frames')
    if not isinstance(streams, list) or len(streams) != 1 + audio or not isinstance(frames, list):
        return False
    pixels = dict(pix_fmt='yuv420p10le', width=size[0], height=size[1], **_REC709)
    expected = dict(codec_type='video', codec_name='hevc', profile='Main 10',
                    codec_tag_string='hvc1', nb_frames=str(count), **pixels)
    if not _matches(streams[0], expected):
        return False
    if audio and not _matches(streams[1], dict(codec_type='audio', codec_name='aac', sample_rate='48000')):
        return False
    allowed = ('video', 'audio') if audio else ('video',)
    if any(not isinstance(f, dict) or f.get('media_type') not in allowed for f in frames):
        return False
    video = [f for f in frames if f['media_type'] == 'video']
    return 0 < len(video) <= count and all(_matches(f, pixels) for f in video)


def verified(path, size, count, *, audio, check_cancel, timeout):
    # Bound the decode. The complete presentation clock is checked separately.
    result = proc.run_cancellable([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-read_intervals', '%+#16', '-show_entries',
        'stream=codec_type,codec_name,profile,codec_tag_string,width,height,pix_fmt,nb_frames,'
        'color_range,color_space,color_transfer,color_primaries,sample_rate:'
        'frame=media_type,pix_fmt,width,height,color_range,color_space,color_transfer,color_primaries',
        '-of', 'json', str(path)], check_cancel=check_cancel, capture_output=True, check=True, timeout=timeout)
    return not result.stderr and valid_result(json.loads(result.stdout), size, count, audio=audio)


def probe_encoder(ffmpeg_bin, *, software, check_cancel=None):
    """Require an actual MP4 encode/decode, including two sub-8-bit grey steps."""
    check_cancel = check_cancel or (lambda: None)
    size = (256, 128)
    codec = codec_args(software, size, 24)
    try:
        with TemporaryDirectory(prefix='cutcat-hevc-') as root:
            path = str(Path(root) / 'probe.mp4')
            proc.run_cancellable(
                [ffmpeg_bin, '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                 "nullsrc=s=256x128:r=24,format=yuv420p10le,geq=lum='if(lt(X,W/2),328,330)':cb=512:cr=512",
                 '-frames:v', '3', '-an', '-vf', output_filters(software), *codec,
                 '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                 '-color_range', 'tv', '-movflags', '+faststart+write_colr', path],
                check=True, check_cancel=check_cancel, timeout=8, stdout=proc.DEVNULL, stderr=proc.DEVNULL)
            if not verified(path, size, 3, audio=False, check_cancel=check_cancel, timeout=6):
                return None
            output = proc.run_cancellable(
                [ffmpeg_bin, '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
                 '-i', path, '-frames:v', '1', '-pix_fmt', '+yuv420p10le', '-f', 'rawvideo', 'pipe:1'],
                capture_output=True, check_cancel=check_cancel, check=True, timeout=6)
            if output.stderr or len(output.stdout) != 256 * 128 * 3:
                return None
            row = output.stdout[64 * 512:65 * 512]
            for x, code in ((64, 328), (192, 330)):
                if row[2 * x:2 * x + 16] != code.to_bytes(2, 'little') * 8:
                    return None
            return codec[1]
    except (OSError, ValueError, proc.SubprocessError):
        return None

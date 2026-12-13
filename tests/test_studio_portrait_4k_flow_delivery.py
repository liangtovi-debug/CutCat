"""Verify caption/sticker order and cadence in a true portrait HEVC delivery."""

from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

from lumen.caption_render import font_identity
from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, CaptionStyle, Clip, Overlay, OverlayKeyframe
from lumen.sticker_assets import load_sticker
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor


def ff(*args, **kwargs):
    return subprocess.run([ffmpeg_binary(), "-nostdin", "-v", "error", *args],
                          check=True, capture_output=True, timeout=60, **kwargs).stdout


@pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg and ffprobe required")
def test_portrait_4k_hevc_flow_keeps_chinese_caption_above_alpha_sticker(
        app, make_editor, tmp_path, monkeypatch):
    fonts = os.environ.get("LUMEN_TEST_CJK_FONT_DIR")
    if not fonts or not Path(fonts).is_dir():
        pytest.skip("Requires an isolated Noto Sans CJK SC font directory")
    style = CaptionStyle(font_family="Noto Sans CJK SC", font_directory=fonts,
                         font_size=20, margin_bottom=18, outline_width=1)
    assert Path(font_identity(style)[0]).parent == Path(fonts)
    width, height, count, block = 180, 320, 10, 1920
    pixels = np.full((count, height, width, 3), 40, dtype=np.uint8)
    for frame, picture in enumerate(pixels):
        x = 21 + frame * 6
        yy, xx = np.indices((40, 32))
        picture[38:78, x:x+32] = np.where((xx//4+yy//5) % 2, 220, 125)[..., None]
    times = np.arange(count * block)
    tone = np.where((3*block <= times) & (times < 7*block),
                    15000*np.sin(2*np.pi*500*times/48000), 0).astype("<i2")
    wav, source = tmp_path/"tone.wav", tmp_path/"motion.mkv"
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(tone.tobytes())
    ff("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "25",
       "-i", "pipe:0", "-i", str(wav), "-c:v", "ffv1", "-threads:v", "1", "-pix_fmt", "yuv420p",
       "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
       "-color_range", "tv", "-c:a", "pcm_s16le", str(source), input=pixels.tobytes())
    sticker_path = tmp_path/"alpha.png"
    Image.new("RGBA", (140, 53), (190, 190, 190, 166)).save(sticker_path)
    original = [sha256(path.read_bytes()).digest() for path in (source, sticker_path)]

    page = make_editor()
    p = page.project
    p.width, p.height, p.fps_num, p.fps_den = width, height, 25, 1
    media = probe(source)
    p.media = [media]
    p.clips = [Clip("moving", media.id, p.video_tracks[0], 0, 0, count)]
    p.captions = [Caption("chinese", 4, 5, "\u5b57\u5e55\u6d4b\u8bd5")]
    p.caption_style = style
    p.overlays = [Overlay("alpha", str(sticker_path), load_sticker(sticker_path).digest, 6, 4,
                          keyframes=[OverlayKeyframe(x=20, y=254)])]
    p.validate()
    page.refresh()
    baseline = p.to_dict(), page.editor.revision, page.revision

    def settings(dialog, flow):
        for field, value in ((dialog.profile_choice, "hevc_8bit"),
                             (dialog.output_rate_choice, "60"),
                             (dialog.output_size_choice, "2160x3840")):
            index = field.findData(value)
            assert index >= 0, value
            field.setCurrentIndex(index)
        assert dialog.optical_flow_choice.isEnabled()
        dialog.optical_flow_choice.setChecked(flow)

    result, repeat = tmp_path/"flow.mp4", tmp_path/"repeat.mp4"
    v, a, _ = export(app, page, monkeypatch, result, lambda dialog: settings(dialog, True))
    export(app, page, monkeypatch, repeat, lambda dialog: settings(dialog, False))
    assert (v["width"], v["height"], v["codec_name"], v["pix_fmt"]) == (
        2160, 3840, "hevc", "yuv420p")
    assert v["nb_read_frames"] == "24" and v["avg_frame_rate"] == "60/1"
    assert v["sample_aspect_ratio"] == "1:1"
    assert (v["color_space"], v["color_primaries"], v["color_transfer"]) == ("bt709",)*3
    frames = json.loads(subprocess.check_output([
        ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pts", "-of", "json", str(result)], timeout=45))["frames"]
    assert [int(f["pts"])*Fraction(v["time_base"]) for f in frames] == [
        Fraction(i, 60) for i in range(24)]

    def decode(path):
        raw = ff("-i", str(path), "-map", "0:v:0", "-vf", f"scale={width}:{height}",
                 "-pix_fmt", "gray", "-threads:v", "1", "-fps_mode", "passthrough",
                 "-f", "rawvideo", "pipe:1")
        return np.frombuffer(raw, np.uint8).reshape(24, height, width).astype(np.int16)

    flow, cfr = decode(result), decode(repeat)
    for frames in (flow, cfr):
        alpha = frames[:, 258:266, 26:42].mean(axis=(1, 2))
        background = frames[:, 258:266, 3:15].mean(axis=(1, 2))
        assert np.flatnonzero(alpha > 100).tolist() == list(range(15, 24)), alpha
        assert np.ptp(background) < 3  # Same decoded gray range in every frame.
        assert np.max(alpha[15:]) < 170  # Not an opaque sticker.
        surface = frames[:, 272:305, 45:135]
        glyph = surface > 200
        present = glyph.sum(axis=(1, 2)) > 35
        assert np.flatnonzero(present).tolist() == list(range(10, 22))
        # Stable glyph position across the sticker arriving under the text.
        baseline_mask = glyph[11]
        assert (glyph[18] & baseline_mask).sum() > .9 * baseline_mask.sum()
    assert np.max(np.abs(flow[1:8, 32:82] - cfr[1:8, 32:82])) > 30

    def pcm(path):
        return np.frombuffer(ff("-i", str(path), "-map", "0:a:0", "-ac", "1",
                                "-f", "s16le", "pipe:1"), "<i2").astype(np.float64)

    audio = pcm(result)
    assert np.array_equal(audio, pcm(repeat))
    assert a["codec_name"] == "aac" and a["sample_rate"] == "48000"
    assert int(a["duration_ts"])*Fraction(a["time_base"]) == Fraction(2, 5)
    assert np.max(np.abs(audio[1024:2*block])) < 50
    assert np.corrcoef(audio[4*block:6*block], tone[4*block:6*block])[0, 1] > .98
    assert np.max(np.abs(audio[8*block:9*block])) < 50
    assert (p.to_dict(), page.editor.revision, page.revision) == baseline
    assert [sha256(path.read_bytes()).digest() for path in (source, sticker_path)] == original

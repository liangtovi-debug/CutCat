import struct
import subprocess
import wave

import pytest

from lumen.audio_gain import AudioGainKeyframe
from lumen.audio_export import export_project_audio
from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Media, Project
from lumen.timing import ClipTimeMap


@pytest.mark.parametrize("fps,expected_start,expected_end", [
    ((30000, 1001), 1602, 96096),
    ((24000, 1001), 2002, 120120),
    ((30000, 1001), None, 96096),
])
def test_audio_only_pcm_matches_shared_mix_through_picture_end(
        tmp_path, fps, expected_start, expected_end):
    signal = tmp_path / "pulse.wav"
    with wave.open(str(signal), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<hh", 10000, -10000) * 160 + bytes(4 * 11900))
    audio = probe(signal)
    # Silent picture defines the sequence end. The audio-only graph must not
    # try to open it; this fixture intentionally has no picture payload.
    picture = Media("picture", str(tmp_path / "picture.mov"), "Picture", 4, 64, 48, True, False)
    p = Project(width=64, height=48, fps_num=fps[0], fps_den=fps[1], media=[picture, audio])
    clip = Clip("a", audio.id, p.audio_tracks[0], 1, 0, 3)
    if expected_start is None:
        clip.time_map = ClipTimeMap(0, 6, 2)
        clip.audio_gain_keyframes = [AudioGainKeyframe(0, -6, "hold")]
        p.master_gain_db = -3
    p.clips.extend((Clip("v", picture.id, p.video_tracks[0], 0, 0, 60), clip))
    p.validate()
    mix = compile_audio_mix(p, {m.id: m for m in p.media})
    assert mix.end_sample == expected_end and mix.source_ids == (audio.id,)
    oracle = subprocess.check_output(
        [ffmpeg_binary(), "-v", "error", "-nostdin", *mix.inputs,
         "-filter_complex", mix.graph, "-map", "[aout]", "-c:a", "pcm_s16le",
         "-f", "s16le", "pipe:1"], timeout=20)
    assert len(oracle) == expected_end * 4
    out = export_project_audio(p, tmp_path / "only.wav")
    with wave.open(str(out), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 2, 2)
        pcm = wav.readframes(wav.getnframes())
    onset = next(i for i, sample in enumerate(struct.iter_unpack("<hh", pcm)) if any(sample))
    assert len(pcm) // 4 == expected_end
    if expected_start is not None:
        assert onset == expected_start
    assert pcm == oracle

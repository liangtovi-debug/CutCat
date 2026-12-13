import json
import subprocess

import numpy as np
import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Project
from lumen.movie_visual_plan import build_visual_movie, prepare_visual_movie
from lumen.render import RenderEngine
from test_movie_music import pulse_file

REQUEST = "使用素材库里的音乐踩点，剪成四秒情绪漫剪"


@pytest.fixture
def input_media(tmp_path):
    if not ffmpeg_available():
        pytest.skip("FFmpeg required")
    audio = tmp_path / "soundtrack.wav"
    pulse_file(audio)
    music = probe(audio)
    second = tmp_path / "alternative.wav"
    pulse_file(second)
    videos = []
    for color in ("black", "white"):
        p = tmp_path / f"{color}.mp4"
        subprocess.run([
            ffmpeg_binary(), "-v", "error", "-nostdin",
            "-f", "lavfi", "-i", f"color={color}:s=64x48:r=30:d=4",
            "-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p", str(p),
        ], check=True, timeout=20)
        videos.append(probe(p))
    return videos, music, probe(second)


def prepare(source, videos, selection):
    return prepare_visual_movie(source, [m.id for m in videos], REQUEST,
                                cancel=None, progress=lambda n: None, music_ids=selection)


def test_unique_imported_soundtrack_drives_editable_draft_and_export(input_media, tmp_path):
    videos, sound, _ = input_media
    source = Project(width=64, height=48, media=[*videos, sound])
    original = source.to_dict()
    prepared = prepare(source, videos, tuple(m.id for m in videos))
    assert [pulse.media.id for pulse in prepared.music] == [sound.id]
    request_metadata = json.loads(prepared.plan.prompt.splitlines()[-1])
    assert request_metadata["request"] == REQUEST
    assert sound.path not in prepared.plan.prompt and sound.name not in prepared.plan.prompt
    draft = build_visual_movie(prepared, '{"segments":[1,2],"seconds":4,"orientation":"keep","captions":false}')
    path = tmp_path / "draft.lumen.json"
    draft.save(path)
    draft = Project.load(path)
    audio, = [c for c in draft.clips if c.track in draft.audio_tracks]
    pictures = [c for c in draft.clips if c.track in draft.video_tracks]
    assert [c.media_id for c in pictures] == [m.id for m in videos]
    assert all(not c.source_audio_enabled for c in pictures)
    assert (audio.media_id, audio.start, audio.source_in, audio.end) == (sound.id, 0, 0, 120)
    cut = pictures[1].start
    assert cut in {m.start_frame for m in draft.timeline_markers}
    assert min(abs(cut / 30 - t) for t in np.arange(.25, 4, .5)) <= 1 / 30
    assert source.to_dict() == original

    output = tmp_path / "draft.mp4"
    engine = RenderEngine()
    try:
        engine.render(draft, output)
    finally:
        engine.close()
    def decode(*args):
        return subprocess.check_output([ffmpeg_binary(), "-v", "error", "-i", str(output),
                                        *args, "pipe:1"], timeout=25)
    video = np.frombuffer(decode("-map", "0:v:0", "-pix_fmt", "yuv420p",
                                 "-fps_mode", "passthrough", "-f", "rawvideo"), np.uint8)
    luma = video.reshape(120, -1)[:, :64*48].mean(axis=1)
    assert max(luma[:cut]) < 60 and min(luma[cut:]) > 180
    pcm = np.frombuffer(decode("-map", "0:a:0", "-ac", "1", "-ar", "48000",
                               "-c:a", "pcm_s16le", "-f", "s16le"), "<i2")
    assert 192000 <= len(pcm) < 193024
    for beat in np.arange(.25, 4, .5):
        onset = round(beat*48000)
        assert np.max(np.abs(pcm[onset:onset+1440])) > 3000
        assert np.max(np.abs(pcm[onset-7200:onset-3600])) < 300


def test_multiple_imported_tracks_require_a_choice_but_explicit_track_wins(input_media):
    videos, first, second = input_media
    source = Project(width=64, height=48, media=[*videos, first, second])
    with pytest.raises(ValueError, match="Select one imported audio file"):
        prepare(source, videos, tuple(m.id for m in videos))
    explicit = prepare(source, videos, (videos[0].id, second.id))
    assert [pulse.media.id for pulse in explicit.music] == [second.id]




def test_usable_embedded_music_keeps_precedence_over_unselected_import(input_media, tmp_path):
    videos, music, other = input_media
    path = tmp_path / "embedded.mkv"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-nostdin", "-i", videos[0].path,
                    "-i", music.path, "-map", "0:v:0", "-map", "1:a:0",
                    "-shortest", "-c", "copy", str(path)], check=True, timeout=15)
    embedded = probe(path)
    assert embedded.has_audio and embedded.audio_offset == 0
    candidates = [embedded, videos[1]]
    source = Project(width=64, height=48, media=[*candidates, music, other])
    prepared = prepare(source, candidates, (embedded.id,))
    assert [pulse.media.id for pulse in prepared.music] == [embedded.id]


def test_explicit_silent_track_is_not_silently_replaced(input_media, tmp_path):
    videos, music, _ = input_media
    path = tmp_path / "silence.wav"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-nostdin", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-t", "6", str(path)],
                   check=True, timeout=15)
    silent = probe(path)
    source = Project(width=64, height=48, media=[*videos, music, silent])
    with pytest.raises(ValueError, match="No reliable musical beat"):
        prepare(source, videos, (videos[0].id, silent.id))


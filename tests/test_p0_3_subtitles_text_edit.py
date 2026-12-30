"""P0-3 Local Offline Subtitles, CJK/EN Safe-Area Reflow, SRT/VTT/ASS & Synced Text Rough-Cut Tests."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from lumen.media import ffmpeg_binary, probe
from lumen import media_process as subprocess
from lumen.model import Caption, Editor, Project
from lumen.transcript_edit import (
    apply_text_rough_cut_to_editor,
    assign_speaker_label,
    batch_replace_caption_text,
    discover_local_whisper_models,
    export_captions_file,
    import_captions_file,
    reflow_captions_safe_area,
    split_text_safe_clauses,
)


def _make_av(path: Path, dur: float = 3.0) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size=320x180:rate=24:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=260:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def test_p0_3_offline_whisper_model_discovery_and_safe_area_reflow(tmp_path: Path):
    model_dir = tmp_path / 'whisper_models'
    model_dir.mkdir()
    (model_dir / 'ggml-base.bin').write_bytes(b'GGML-MOCK-MODEL-DATA' * 256)
    (model_dir / 'whisper-small-q5.gguf').write_bytes(b'GGUF-MOCK-MODEL-DATA' * 256)
    (model_dir / 'unrelated.txt').write_text('ignore', encoding='utf-8')

    models = discover_local_whisper_models(model_dir)
    assert len(models) == 2
    assert {m.name for m in models} == {'ggml-base.bin', 'whisper-small-q5.gguf'}
    assert all(len(m.sha256_prefix) == 16 for m in models)

    clauses = split_text_safe_clauses('今天我们来测试中英混合字幕安全区自动断句！Hello CutCat Studio offline editing.', max_cjk_units=14.0)
    assert len(clauses) >= 3
    assert any('Hello' in c for c in clauses)


def test_p0_3_synced_in_place_text_rough_cut_replace_speaker_and_srt_vtt_ass_roundtrip(tmp_path: Path):
    src = _make_av(tmp_path / 'speech.mp4', dur=3.0)
    proj = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(proj)
    m = probe(src)
    ed.import_media_batch([m])
    v_clip = ed.add_clip(m.id, track=0, start=0)
    a_clip = ed.add_clip(m.id, track=proj.audio_tracks[0], start=0)

    c1 = ed.add_caption(0, 24, '第一句保留，今天天气真好，我们去海边拍一组氛围感人像大片！')
    c2 = ed.add_caption(24, 24, '第二句口误删除，这段不要。')
    c3 = ed.add_caption(48, 24, '第三句保留，Hello world 结尾镜头。')

    # 1. Batch search & replace (1 Undo)
    hits = batch_replace_caption_text(ed, '氛围感', '电影感')
    assert hits == 1
    assert '电影感' in ed.project.captions[0].text
    ed.undo()
    assert '氛围感' in ed.project.captions[0].text
    ed.redo()

    # 2. Speaker tagging (1 Undo)
    assert assign_speaker_label(ed, [c1.id, c3.id], '主播A') == 2
    assert ed.project.captions[0].text.startswith('[主播A]')

    # 3. Export & re-import SRT, WebVTT, and ASS cleanly
    for ext in ('srt', 'vtt', 'ass'):
        out_f = export_captions_file(ed.project, tmp_path / f'sub.{ext}')
        assert out_f.is_file() and out_f.stat().st_size > 20
        imported = import_captions_file(out_f, ed.project.fps)
        assert len(imported) == 3
        assert imported[0].start == 0 and imported[2].start == 48
        assert '电影感' in imported[0].text

    # 4. Synced in-place rough-cut deleting middle sentence c2 -> video & audio stay 100% locked!
    before_cut = deepcopy(ed.project)
    preview = apply_text_rough_cut_to_editor(ed, [c1.id, c3.id])
    assert preview.removed_frames == 24
    assert len(ed.project.captions) == 2
    v_clips = sorted((c for c in ed.project.clips if ed.project.is_video_track(c.track)), key=lambda c: c.start)
    a_clips = sorted((c for c in ed.project.clips if ed.project.is_audio_track(c.track)), key=lambda c: c.start)
    assert len(v_clips) == 2 and len(a_clips) == 2
    # Exact frame-locked A/V sync across both kept segments!
    for vc, ac in zip(v_clips, a_clips):
        assert (vc.start, vc.duration, vc.source_in) == (ac.start, ac.duration, ac.source_in)
    assert ed.project.duration_frames == 48

    # Save/reload round-trip + 1 Undo back to full uncut project
    saved = tmp_path / 'roughcut.lumen'
    ed.project.save(saved)
    assert Project.load(saved) == ed.project
    ed.undo()
    assert ed.project == before_cut

    # 5. Safe-area reflow splits long first sentence proportionally in 1 Undo
    changed = reflow_captions_safe_area(ed, max_cjk_units=12.0)
    assert changed >= 1
    assert len(ed.project.captions) > 3
    ed.undo()
    assert len(ed.project.captions) == 3

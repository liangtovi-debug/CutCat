"""Portable projects must survive transfer with no original or staging tree."""
import hashlib
import json
from pathlib import Path
import shutil
import os
import threading
import zipfile

import pytest
from PIL import Image

from lumen import project_archive as archive
from lumen.model import Editor, Grade, Media, Overlay, Project
from lumen.source_ranges import SourceRangeBinding
from lumen.sticker_assets import load_sticker, verify_sticker


def _cleanup_error(_fn, _path, error):
    if not isinstance(error, FileNotFoundError):
        raise error


def _fixture(root):
    root.mkdir()
    source = root / '试片.mov'
    source.write_bytes(b'original media')
    editor = Editor(Project(name='转场', width=320, height=180))
    editor.add_media(Media('video', str(source), source.name, 1., 320, 180))
    editor.add_clip('video', 0, 0)
    return editor, source


def _move(tmp_path, output, zipped):
    moved = tmp_path / '迁移后'
    if zipped:
        with zipfile.ZipFile(output) as z:
            assert z.testzip() is None
            z.extractall(moved)
            assert not any(part.startswith('._') for name in z.namelist() for part in Path(name).parts)
            assert set(z.namelist()) == {
                p.relative_to(moved).as_posix() for p in moved.rglob('*')
                if p.is_file() and not p.name.startswith('._')}
        output.unlink()
    else:
        output.rename(moved)
    return moved


def _archive(project, tmp_path, zipped):
    destination = tmp_path / ('save.zip' if zipped else 'save')
    if not zipped:
        destination.mkdir()  # the native folder picker selects an existing empty directory
    before = project.to_dict()
    result = archive.collect_and_archive_project(project, destination, as_zip=zipped)
    assert not result.missing_sources
    assert before == project.to_dict()
    assert result.project_file == (None if zipped else destination / '转场.lumen')
    root = _move(tmp_path, destination, zipped)
    shutil.rmtree(tmp_path / 'synthetic', onexc=_cleanup_error)
    manifest = json.loads((root / 'manifest.json').read_text('utf8'))
    assert result.copied_files == len(manifest['files']) == manifest['copied_files']
    assert result.total_bytes == sum(f['bytes'] for f in manifest['files'])
    assert str(tmp_path) not in json.dumps(manifest, ensure_ascii=False)
    for f in manifest['files']:
        local = root / f['relative_path']
        assert local.resolve().is_relative_to(root.resolve())
        assert local.stat().st_size == f['bytes']
        assert hashlib.sha256(local.read_bytes()).hexdigest() == f['sha256']
    return root / manifest['project_file']


@pytest.mark.parametrize('zipped', [False, True])
def test_move_without_originals(tmp_path, zipped):
    editor, source = _fixture(tmp_path / 'synthetic')
    contents = source.read_bytes()
    file = _archive(editor.project, tmp_path, zipped)
    project = Project.load(file)
    assert not project.missing_media()
    assert Path(project.media[0].path).read_bytes() == contents
    assert not Path(json.loads(file.read_text('utf8'))['media'][0]['path']).is_absolute()


def _cube(folder, invert=False):
    folder.mkdir()
    path = folder / 'look.cube'
    triplets = [f'{i & 1} {i >> 1 & 1} {i >> 2}' for i in range(8)]
    path.write_text('LUT_3D_SIZE 2\n' + '\n'.join(triplets[::-1] if invert else triplets) + '\n')
    return path


@pytest.mark.parametrize('zipped', [False, True])
def test_nested_compound_luts_sticker_frames_and_resave(tmp_path, zipped):
    root = tmp_path / 'synthetic'
    ed, source = _fixture(root)
    clip_lut, fx_lut = _cube(root / 'clip'), _cube(root / 'fx', True)
    a, b = clip_lut.read_bytes(), fx_lut.read_bytes()
    first = ed.project.clips[0]
    first.grade.lut_path = str(clip_lut)
    ed.add_adjustment_layer(start=0, duration=1, grade=Grade(lut_path=str(fx_lut)))
    inner = ed.create_compound_clip([first.id])
    outer = ed.create_compound_clip([inner.id])
    ed.add_adjustment_layer(start=0, duration=1, grade=Grade(lut_path=str(fx_lut)))
    frames = root / 'frames'
    frames.mkdir()
    Image.new('RGBA', (8, 8), 'red').save(frames / 'one.png')
    pack = root / 'overlay.json'
    pack.write_text(json.dumps(dict(version=1, frames=['frames/one.png'] * 2,
                                    frame_duration=1, loop=True)))
    digest = load_sticker(pack).digest
    overlay = Overlay('sticker', str(pack), digest, 0, 1)
    ed.project.overlays.append(overlay)
    ed.project.compounds[0].sub_project['overlays'] = [ed.project.to_dict()['overlays'][0]]
    saved = _archive(ed.project, tmp_path, zipped)
    assert str(tmp_path) not in saved.read_text('utf8')
    for side in saved.parent.rglob('._*'):
        assert side.with_name(side.name[2:]).exists()
        assert side.read_bytes().startswith(bytes.fromhex('0005160700020000'))
    for i in range(2):
        p = Project.load(saved)
        assert p.clips[0].id == outer.id
        assert Path(p.effect_clips[-1].grade.lut_path).read_bytes() == b
        assert len(verify_sticker(p.overlays[0].asset_path, digest).frames) == 2
        nested = Project.from_dict(p.compounds[-1].sub_project)
        deepest = Project.from_dict(nested.compounds[0].sub_project)
        assert Path(deepest.clips[0].grade.lut_path).read_bytes() == a
        assert Path(deepest.effect_clips[0].grade.lut_path).read_bytes() == b
        assert Path(deepest.media[0].path).read_bytes() == b'original media'
        sub = Project.from_dict(p.compounds[0].sub_project)
        verify_sticker(sub.overlays[0].asset_path, digest)
        assert all(m.path == 'compound://' + m.compound_id for m in p.media if m.compound_id)
        if not i:
            p.save(saved)
            assert str(tmp_path) not in saved.read_text('utf8')
            saved = saved.parent.rename(tmp_path / '再移动') / saved.name


@pytest.mark.parametrize('zipped', [False, True])
def test_generated_asset_after_cache_eviction_and_bin_cleanup(tmp_path, zipped):
    root = tmp_path / 'synthetic'
    ed, source = _fixture(root)
    content = source.read_bytes()
    managed = source.rename(root / ('cutcat-derived-' + hashlib.sha256(content).hexdigest() + '.mp4'))
    ed.project.media[0].path = str(managed)
    for key in ('range', 'unused'):
        path = root / (key + '.mov')
        path.write_bytes(key.encode())
        ed.add_media(Media(key, str(path), key, 1., 320, 180))
    ed.move_media_to_bin(['video', 'range', 'unused'], ed.create_media_bin('Bin').id)
    ed.save_source_range('range', 'take', 0, 2, SourceRangeBinding(1, 5, 'a'*64, 'b'*64))
    ed.project.save(root / 'work.lumen')
    managed.unlink()
    saved = _archive(ed.project, tmp_path, zipped)
    p = Project.load(saved)
    assert set(p.media_bin_ids) == {m.id for m in p.media} == {'video', 'range'}
    assert p.source_ranges == ed.project.source_ranges
    assert Path(p.media[0].path).read_bytes() == content
    assert Path(p.media[1].path).read_bytes() == b'range'
    assert p.derived_media_digest(p.media[0].path) == hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize('zipped', [True, False])
@pytest.mark.parametrize('kind', ['media', 'lut', 'generated', 'cancel', 'space'])
def test_failed_archive_never_published(tmp_path, zipped, kind, monkeypatch):
    ed, source = _fixture(tmp_path / 'synthetic')
    dest = tmp_path / ('copy.zip' if zipped else 'copy')
    original = tmp_path / '.cutcat-archive-copy'
    original.mkdir()
    (original / 'owner').write_text('untouched')
    if not zipped:
        dest.mkdir()
    cancel = threading.Event()
    if kind == 'media':
        source.unlink()
    if kind == 'lut':
        ed.project.clips[0].grade.lut_path = str(tmp_path / 'missing.cube')
    if kind == 'generated':
        stale = source.rename(source.with_name('cutcat-derived-' + '0'*64 + '.mp4'))
        ed.project.media[0].path = str(stale)
    if kind == 'space':
        usage = shutil.disk_usage(tmp_path)
        monkeypatch.setattr(shutil, 'disk_usage', lambda _: usage._replace(free=0))
    def progress(value):
        if kind == 'cancel' and value > 0:
            cancel.set()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        archive.collect_and_archive_project(ed.project, dest, as_zip=zipped, cancel=cancel, progress=progress)
    assert (original / 'owner').read_text() == 'untouched'
    assert not dest.exists() if zipped else (dest.is_dir() and not list(dest.iterdir()))
    assert list(tmp_path.glob('.cutcat-archive-*')) == [original]


@pytest.mark.parametrize('zipped', [True, False])
@pytest.mark.parametrize('change', ['replace-source', 'replace-stage', 'extra', 'cancel-commit'])
def test_revalidate_after_last_progress_and_rollback(tmp_path, change, zipped):
    ed, source = _fixture(tmp_path / 'synthetic')
    output = tmp_path / ('safe.zip' if zipped else 'safe')
    stop = threading.Event()
    def progress(value):
        if value != .95:
            return
        scratch, = tmp_path.glob('.cutcat-archive-*')
        if change == 'replace-source':
            new = tmp_path / 'replacement'
            new.write_bytes(source.read_bytes())
            new.replace(source)
        elif change == 'replace-stage':
            next((scratch / 'project').rglob('*.mov')).write_bytes(b'not the source')
        elif change == 'extra':
            (scratch / 'project' / 'not-in-manifest').write_bytes(b'private')
        else:
            stop.set()
    with pytest.raises((OSError, ValueError, RuntimeError)):
        archive.collect_and_archive_project(ed.project, output, as_zip=zipped, progress=progress, cancel=stop)
    assert not output.exists()
    assert not list(tmp_path.glob('.cutcat-archive-*'))


def test_virtual_uri_requires_real_compound(tmp_path):
    ed, source = _fixture(tmp_path / 'synthetic')
    ed.project.media[0].path = 'compound://forged'
    with pytest.raises(ValueError):
        archive.collect_and_archive_project(ed.project, tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_save_protects_nested_frame_and_font(tmp_path):
    ed, source = _fixture(tmp_path / 'synthetic')
    frame = source.with_name('one.png')
    Image.new('RGBA', (4, 4), 'green').save(frame)
    pack = source.with_name('pack.json')
    pack.write_text(json.dumps(dict(version=1, frames=[frame.name], frame_duration=1, loop=True)))
    ed.create_compound_clip([ed.project.clips[0].id])
    sub = Project.from_dict(ed.project.compounds[0].sub_project)
    sub.overlays.append(Overlay('one', str(pack), load_sticker(pack).digest, 0, 1))
    font = tmp_path / 'fonts' / 'selected.ttf'
    font.parent.mkdir()
    font.write_bytes(b'preserve')
    sub.caption_style.font_directory = str(font.parent)
    ed.project.compounds[0].sub_project = sub.to_dict()
    for item in (frame, font):
        before = item.read_bytes()
        with pytest.raises(ValueError, match='overwrite'):
            ed.project.save(item)
        assert item.read_bytes() == before


def test_archive_missing_unused_only_if_selected(tmp_path):
    ed, _ = _fixture(tmp_path / 'synthetic')
    ed.add_media(Media('other', str(tmp_path / 'missing.mov'), 'other', 1., 320, 180))
    with pytest.raises(ValueError):
        archive.collect_and_archive_project(ed.project, tmp_path / 'all', include_unused=True)
    assert not (tmp_path / 'all').exists()
    assert archive.collect_and_archive_project(ed.project, tmp_path / 'used').copied_files == 1


@pytest.mark.parametrize('zipped', [True, False])
def test_existing_outputs_kept_and_unrelated_work_folder_not_removed(tmp_path, zipped):
    ed, _ = _fixture(tmp_path / 'synthetic')
    unrelated = tmp_path / '.cutcat-archive-output'
    unrelated.mkdir()
    (unrelated / 'file').write_text('private')
    output = tmp_path / ('output.zip' if zipped else 'output')
    archive.collect_and_archive_project(ed.project, output, as_zip=zipped)
    old = output if zipped else output / 'manifest.json'
    before = old.read_bytes()
    with pytest.raises(ValueError):
        archive.collect_and_archive_project(ed.project, output, as_zip=zipped)
    assert (unrelated / 'file').read_text() == 'private'
    assert old.read_bytes() == before


def test_independent_timelines_do_not_collect_relinked_parent(tmp_path):
    ed, source = _fixture(tmp_path / 'synthetic')
    ed.create_compound_clip([ed.project.clips[0].id])
    unused = source.with_name('unselected.mov')
    unused.write_bytes(b'never include this')
    ed.project.media[0].path = str(unused)
    assert archive.find_unused_media(ed.project) == [ed.project.media[0]]
    result = archive.collect_and_archive_project(ed.project, tmp_path / 'copy')
    assert result.copied_files == 1
    root = Project.load(result.project_file)
    assert all(m.compound_id for m in root.media)
    sub = Project.from_dict(root.compounds[0].sub_project)
    assert Path(sub.media[0].path).read_bytes() == source.read_bytes()
    complete = archive.collect_and_archive_project(ed.project, tmp_path / 'all', include_unused=True)
    assert complete.copied_files == 2


@pytest.mark.parametrize('failure', ['move-stage', 'new-dest', 'replace-dest'])
def test_never_adopt_replaced_work_or_output_folder(tmp_path, failure):
    ed, _ = _fixture(tmp_path / 'synthetic')
    output = tmp_path / 'selected'
    if failure == 'replace-dest':
        output.mkdir()
    replacements = []

    def swap(value):
        if value != .95:
            return
        if failure == 'move-stage':
            scratch, = tmp_path.glob('.cutcat-archive-*')
            scratch.rename(tmp_path / 'moved-stage')
            scratch.mkdir()
            (scratch / 'other').write_bytes(b'unrelated')
            replacements.append(scratch)
        else:
            if output.exists():
                output.rename(tmp_path / 'moved-output')
            output.mkdir()
    with pytest.raises((ValueError, OSError)):
        archive.collect_and_archive_project(ed.project, output, progress=swap)
    if failure == 'move-stage':
        assert (replacements[0] / 'other').read_bytes() == b'unrelated'
        assert not output.exists()
    else:
        assert output.is_dir() and not list(output.iterdir())


@pytest.mark.parametrize('kind', ['sound', 'speech'])
def test_wav_content_identity_required_even_for_nested_clips(tmp_path, kind):
    from test_project_asset_integrity import pcm, sound_project
    from lumen.model import SpeechProvenance
    from lumen.render import verify_generated_sources
    root = tmp_path / 'synthetic'
    root.mkdir()
    wav = root / 'tone.wav'
    pcm(wav, value=1000)
    data = wav.read_bytes()
    p = sound_project(wav)
    if kind == 'speech':
        p.media[0].sound_provenance = None
        p.media[0].speech_provenance = SpeechProvenance(
            'text', 'test', '1', 'a'*64, 'b'*64, 'c'*64, 'voice', 1., 48000,
            '2026-01-01T00:00:00Z', 'caption', 0, 30, hashlib.sha256(data).hexdigest(),
            sample_count=48000)
    ed = Editor(p)
    ed.create_compound_clip([p.clips[0].id])
    pcm(wav, value=999)
    with pytest.raises(ValueError):
        archive.collect_and_archive_project(ed.project, tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
    wav.write_bytes(data)
    if kind == 'sound':
        ed.project.save(root / 'saved.lumen')
        wav.unlink()
    file = _archive(ed.project, tmp_path, True)
    nested = Project.from_dict(Project.load(file).compounds[0].sub_project)
    verify_generated_sources(nested)
    assert Path(nested.media[0].path).read_bytes() == data


def test_selected_font_only_and_no_implicit_system_copy(tmp_path):
    from lumen.caption_render import font_identity
    from lumen.model import CaptionStyle
    source = os.environ.get('LUMEN_TEST_CJK_FONT_DIR')
    if not source:
        pytest.skip('requires explicit test CJK font fixture')
    root = tmp_path / 'synthetic'
    ed, _ = _fixture(root)
    fonts = root / 'font files'
    fonts.mkdir()
    font = Path(source) / 'NotoSansCJKsc-Regular.otf'
    shutil.copyfile(font, fonts / font.name)
    (fonts / 'unrelated.txt').write_text('private')
    ed.project.caption_style = CaptionStyle(font_family='Noto Sans CJK SC', font_directory=str(fonts))
    saved = _archive(ed.project, tmp_path, True)
    actual = Path(font_identity(Project.load(saved).caption_style, check=lambda: None)[0])
    assert actual.is_relative_to(saved.parent) and actual.read_bytes() == font.read_bytes()
    assert not list(saved.parent.rglob('unrelated.txt'))


def test_nested_recovery_roundtrip_and_no_relative_path_escape(tmp_path):
    from uuid import uuid4
    from lumen.project_recovery import RecoveryStore, RecoveryError
    ed, _ = _fixture(tmp_path / 'synthetic')
    ed.project.clips[0].grade.lut_path = str(_cube(tmp_path / 'lut'))
    first = ed.create_compound_clip([ed.project.clips[0].id])
    ed.create_compound_clip([first.id])
    root = tmp_path / 'recovery'
    with RecoveryStore(root) as store:
        entry = store.write(ed.project, uuid4())
    with RecoveryStore(root) as store:
        found, errors = store.list_entries()
        assert not errors and found == [entry]
        assert store.load(entry) == ed.project
    data = json.loads(entry.path.read_text())
    sub = data['project']['compounds'][-1]['sub_project']['compounds'][0]['sub_project']
    sub['clips'][0]['grade']['lut_path'] = '../outside.cube'
    entry.path.write_text(json.dumps(data))
    with RecoveryStore(root) as store:
        assert store.list_entries()[0] == []
        with pytest.raises(RecoveryError, match='relative'):
            store.load(entry)

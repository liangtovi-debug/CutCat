"""Verify actual preview, bounded range and output destinations."""
from pathlib import Path
from fractions import Fraction
import json
import os
import tempfile
import sys
import pytest

from test_range_delivery_ui import marked_page, _verify_output, IN, OUT, RATE
from test_studio_export_resolution import app, export, make_editor, pump
from lumen import render


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac workspace setting")
def test_studio_workspace_media(app, marked_page, tmp_path, monkeypatch, record_property):
    page = marked_page
    root = Path(os.environ.get('CUTCAT_WORK_TEST_ROOT', tmp_path)).resolve()
    events = []
    with tempfile.TemporaryDirectory(dir=root) as cache:
        work = Path(cache)
        from lumen.work_cache import WorkspaceRoot
        selection = WorkspaceRoot.capture(work).dump()
        page.workspace_settings.setValue('mac/preview_render_workspace_v1', selection)
        before = page.project.to_dict()
        compile_project = render.RenderEngine._compile

        def trace(engine, *args, **kw):
            directory = Path(engine._cache_dir.name)
            result = compile_project(engine, *args, **kw)
            events.append(dict(stage='compile', selected=directory.parent == work,
                               bytes=sum(f.stat().st_size for f in directory.iterdir() if f.is_file())))
            return result

        monkeypatch.setattr(render.RenderEngine, '_compile', trace)
        page.build_preview()
        pump(app, lambda: not page.jobs, 'Full preview', timeout=50)
        path = Path(page.preview_paths[(page.revision, page.preview_mode)])
        events.append(dict(stage='full', selected=path.parent.parent == work,
                           bytes=path.stat().st_size))
        dialog = page.open_range_preview()
        dialog.build_range()
        pump(app, lambda: dialog.state in ("ready","unsupported","error","cleanup_failed") and not page.jobs, 'Range', timeout=50)
        assert dialog.snapshot is not None, dialog.status.text()
        output = Path(dialog.snapshot.path)
        events.append(dict(stage='range', selected=output.parent.parent == work,
                           bytes=output.stat().st_size))
        dialog.reject()
        pump(app, lambda: not output.exists() and not page.jobs, 'Cleanup', timeout=30)
        assert not output.exists()
        target = tmp_path / 'delivered.mp4'
        video, audio, _ = export(app, page, monkeypatch, target, lambda dialog: None)
        _verify_output(target, video, audio, IN, OUT+1, Fraction(RATE))
        assert page.project.to_dict() == before
        record_property('destinations', json.dumps(events))
        from lumen.ui_project_tabs import project_tab_host
        page.dirty = False
        project_tab_host(page).close()
        pump(app, lambda: not path.exists(), 'Preview release', timeout=20)
        assert not list(work.iterdir())
        assert len(events) >= 5 and all(r['selected'] for r in events), events

from lumen import render_work
from lumen.work_cache import WorkspaceRoot, WorkCacheError
from test_range_delivery_media import markers, decode
from lumen.range_preview import capture_range_preview, verify_range_preview
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.render import RenderEngine, RenderError, RenderCancelled


@pytest.fixture(params=('local', 'second'))
def root(request, tmp_path):
    if sys.platform not in ('darwin', 'linux'):
        pytest.skip('Descriptor-bound private workspaces require POSIX')
    location = tmp_path
    if request.param == 'second':
        location = Path(os.environ.get('CUTCAT_WORK_TEST_ROOT', tmp_path)).resolve()
    with tempfile.TemporaryDirectory(dir=location) as folder:
        yield WorkspaceRoot.capture(Path(folder).resolve())


def test_actual_private_preview_and_delivery(root, tmp_path, record_property):
    p, levels, pcm = markers(tmp_path)
    before = p.to_dict()
    engine = RenderEngine(workspace=root)
    try:
        path = engine.preview(p)
        assert path.parent.parent == root.path
        stamp = render_work.identity(path.lstat())
        assert path == engine.preview(p)
        assert render_work.identity(path.lstat()) == stamp
        assert decode(path, p, None, p.fps, levels, pcm, record_property) == 'h264'
        partial = engine.render(p, tmp_path/'cut.mp4', frame_window=(24, 48))
        assert decode(partial, p, (24, 48), p.fps, levels, pcm, record_property) == 'h264'
        old = partial.read_bytes()
        with pytest.raises(RenderError, match='already exists'):
            engine.render(p, partial)
        assert partial.read_bytes() == old
        assert p.to_dict() == before
    finally:
        engine.close()
    assert not list(root.path.iterdir())



def test_frame_range_and_cache_replacement(root, tmp_path):
    p, *_ = markers(tmp_path)
    expected = capture_final_frame_preview(p, 24)
    selected = render_work.in_workspace(root, capture_final_frame_preview, p, 24)
    assert expected.rgb_bytes == selected.rgb_bytes and expected.yuv420p == selected.yuv420p
    assert render_work.current() is None and not list(root.path.iterdir())
    snapshot = render_work.in_workspace(root, capture_range_preview, p, 24, 48)
    assert snapshot.path.parent.parent == root.path
    assert verify_range_preview(snapshot, p)
    assert snapshot.work.mixed_samples == 48000 and snapshot.work.composite_frames == 24
    snapshot.path.rename(root.path / 'keep.mp4')
    snapshot.path.write_bytes(b'not the preview')
    assert not verify_range_preview(snapshot, p)
    with pytest.raises(WorkCacheError):
        snapshot.close()
    snapshot.close()
    assert snapshot.path.read_bytes() == b'not the preview'


def test_private_output_conflict_and_swap(root):
    from lumen.render_work import PrivateVideo
    d = root.temporary(allowed=lambda name: name == 'range.mp4')
    path = Path(d.name)/'range.mp4'
    path.write_bytes(b'foreign')
    with pytest.raises(WorkCacheError):
        with PrivateVideo(d, path):
            pytest.fail('Existing output must never be adopted')
    d.cleanup()
    assert path.read_bytes() == b'foreign'
    d = root.temporary(allowed=lambda name: name == 'range.mp4')
    path = Path(d.name)/'range.mp4'
    with pytest.raises(WorkCacheError):
        with PrivateVideo(d, path) as writer:
            os.write(writer.fd, b'owned')
            path.rename(root.path / 'moved')
            path.write_bytes(b'unrelated')
            writer.finish()
    d.cleanup()
    assert path.read_bytes() == b'unrelated'
    assert (root.path / 'moved').read_bytes() == b'owned'


@pytest.mark.parametrize('stop', ['cancel', 'capacity'])
def test_interrupt_owned_work_after_encoder_started(root, tmp_path, monkeypatch, stop):
    from lumen import work_cache
    p, *_ = markers(tmp_path)
    engine = RenderEngine(workspace=root)
    cancel = render.ExportCancellation()
    launched = []
    spawn = render.subprocess.Popen

    def observe(cmd, *args, **kwargs):
        process = spawn(cmd, *args, **kwargs)
        if '-progress' in cmd:
            launched.append(process)
            if stop == 'cancel':
                cancel.set()
            else:
                original = work_cache._bytes_free

                def out_of_space(fd, needed):
                    if needed:
                        raise WorkCacheError('space')
                    return original(fd, needed)
                monkeypatch.setattr(work_cache, '_bytes_free', out_of_space)
        return process

    with monkeypatch.context() as patch:
        patch.setattr(render.subprocess, 'Popen', observe)
        try:
            with pytest.raises(RenderCancelled if stop == 'cancel' else WorkCacheError) as caught:
                engine.preview(p, cancel=cancel)
            if stop == 'capacity':
                assert caught.value.code == 'space'
            assert launched and all(process.poll() is not None for process in launched)
            assert not list(Path(engine._cache_dir.name).glob('*.mp4'))
        finally:
            engine.close()
    assert not list(root.path.iterdir())


def test_private_motion_cache_and_png(root, tmp_path, monkeypatch):
    from test_stabilization_av_cache import _source, _project
    from test_png_sequence_media import test_default_checkerboard_keeps_every_single_pixel_chroma_sample
    import hashlib
    paths = []
    new = tempfile.mkdtemp

    def trace(*args, **kwargs):
        path = Path(new(*args, **kwargs))
        if path.name.startswith(('lumen-motion-', 'lumen-preview-')):
            paths.append(path)
        return str(path)

    make_private = WorkspaceRoot.temporary

    def trace_private(root, *args, **kwargs):
        result = make_private(root, *args, **kwargs)
        paths.append(Path(result.name))
        return result

    monkeypatch.setattr(WorkspaceRoot, 'temporary', trace_private)
    monkeypatch.setattr(tempfile, 'mkdtemp', trace)
    source = _source(tmp_path)
    content = hashlib.sha256(source.read_bytes()).digest()
    p = _project(source)
    engine = RenderEngine(workspace=root)
    try:
        result = engine.preview(p)
        assert result.stat().st_size > 1000
        copies = sorted((Path(engine._cache_dir.name) / 'stabilization-analysis').glob('*.source.media'))
        copies = [file for file in copies if not file.name.startswith('._')]
        assert len(copies) == 1 and hashlib.sha256(copies[0].read_bytes()).digest() == content
    finally:
        engine.close()
    assert hashlib.sha256(source.read_bytes()).digest() == content
    render_work.in_workspace(root, test_default_checkerboard_keeps_every_single_pixel_chroma_sample, tmp_path)
    assert len([p for p in paths if p.name.startswith('lumen-preview-')]) >= 2
    assert any(p.name.startswith('lumen-motion-') for p in paths)
    assert all(root.path in p.parents for p in paths if not p.name.startswith('lumen-motion-gate-'))
    assert not list(root.path.iterdir())


def test_private_no_name_takeover(root):
    engine = RenderEngine(workspace=root)
    path = Path(engine._cache_dir.name)/('b'*64 + '.mp4')
    path.write_bytes(b'unrelated')
    with pytest.raises(WorkCacheError):
        engine.close()
    assert path.read_bytes() == b'unrelated'


def test_real_external_video_publication_guard(root, tmp_path, record_property):
    from lumen.render import _preflight_mac_export
    try:
        _preflight_mac_export(root.path)
    except RenderError as exc:
        assert 'safe video export' in str(exc)
        p, *_ = markers(tmp_path)
        engine = RenderEngine(workspace=root)
        try:
            with pytest.raises(RenderError, match='safe video export'):
                engine.render(p, root.path / 'must-not-appear.mp4')
        finally:
            engine.close()
        record_property('publication', 'unsupported, refused')
    else:
        record_property('publication', 'supports exclusive links')
    assert not list(root.path.iterdir())


def test_sticker_and_selected_audio_proxy_in_private_session(root, tmp_path):
    from lumen.source_playback import capture_music_proxy_playback, verify_source_playback
    from test_png_sequence_media import test_center_crop_left_half_and_animated_sticker_are_composited_in_order
    from test_studio_music_handoff import make_project, assert_encoded
    render_work.in_workspace(root, test_center_crop_left_half_and_animated_sticker_are_composited_in_order,
                             tmp_path, 16)
    assert not list(root.path.iterdir())
    p = make_project(tmp_path)  # Static calibration sine, no music.
    sample = render_work.in_workspace(root, capture_music_proxy_playback, p, 0, 240)
    try:
        assert sample.path.parent.parent == root.path
        assert verify_source_playback(sample, p)
        assert_encoded(sample, 240)
    finally:
        sample.close()
    assert not list(root.path.iterdir())


def test_simultaneous_private_workspaces_have_no_shared_fallback(root, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    p, *_ = markers(tmp_path)
    sync = Barrier(2, timeout=20)

    def session():
        engine = RenderEngine()
        try:
            sync.wait()
            path = engine.preview(p)
            sync.wait()
            assert path.is_file() and path.parent.parent == root.path
            return path
        finally:
            engine.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(render_work.in_workspace, root, session) for _ in range(2)]
        first, second = (f.result(60) for f in tasks)
        assert first.name == second.name and first.parent != second.parent
        assert pool.submit(render_work.current).result(20) is None
    assert not list(root.path.iterdir())


def test_foreign_intermediate_preserved(root, tmp_path):
    p, *_ = markers(tmp_path)
    engine = RenderEngine(workspace=root)
    engine.preview(p)
    target, = [f for f in Path(engine._cache_dir.name).glob('*.mkv') if not f.name.startswith('._')]
    target.rename(root.path/'old')
    target.write_bytes(b'unknown bytes')
    with pytest.raises(WorkCacheError):
        engine.close()
    assert target.read_bytes() == b'unknown bytes'

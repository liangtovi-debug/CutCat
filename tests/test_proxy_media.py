from pathlib import Path
from lumen.proxy_media import ProxyMediaStore
from lumen.media import ffmpeg_available, ffmpeg_binary
import subprocess
import pytest


def test_proxy_registry_binds_to_source_identity(tmp_path):
    source = tmp_path / 'source.mp4'; proxy = tmp_path / 'source.proxy.mp4'
    source.write_bytes(b'original'); proxy.write_bytes(b'proxy')
    store = ProxyMediaStore(tmp_path / 'proxies')
    record = store.register(source, proxy, width=640, height=360)
    assert record.codec == 'h264'
    assert store.resolve(source) == proxy
    source.write_bytes(b'changed')
    assert store.resolve(source) is None


def test_proxy_registry_survives_reload_and_forget(tmp_path):
    source = tmp_path / 'source.mp4'; proxy = tmp_path / 'source.proxy.mp4'
    source.write_bytes(b'original'); proxy.write_bytes(b'proxy')
    root = tmp_path / 'proxies'
    ProxyMediaStore(root).register(source, proxy, width=320, height=180, codec='h264')
    reloaded = ProxyMediaStore(root)
    assert len(reloaded.records()) == 1 and reloaded.resolve(source) == proxy
    reloaded.forget(source)
    assert reloaded.resolve(source) is None


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_proxy_generation_registers_and_resolves(tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=blue:s=64x48:r=4:d=0.5', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', str(source)], check=True,
                   capture_output=True)
    store = ProxyMediaStore(tmp_path / 'proxies')
    record = store.generate(source, width=32, height=24)
    assert Path(record.proxy).is_file()
    assert store.resolve(source) == Path(record.proxy)


def test_proxy_names_do_not_collide_or_outlive_their_files(tmp_path):
    from threading import Event
    store = ProxyMediaStore(tmp_path / 'proxies')
    sources = []
    for color in ('red', 'blue'):
        path = tmp_path / color / 'C0001.mp4'
        path.parent.mkdir()
        subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
                        f'color=c={color}:s=48x64:r=4:d=0.5', '-c:v', 'libx264', str(path)],
                       capture_output=True, check=True)
        sources.append(path)
        rec = store.generate(path, width=128, height=72)
        assert rec.width < rec.height
    a, b = (store.resolve(s) for s in sources)
    assert a != b and a.read_bytes() != b.read_bytes()
    b.write_bytes(b'corrupt')
    assert store.resolve(sources[1]) is None
    assert store.resolve(sources[0]) == a
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        store.generate(sources[1], cancel=cancel)
    assert not list(store.root.glob('*.partial.mp4'))


def test_preview_switch_reloads_registry_and_retains_original(tmp_path):
    from types import SimpleNamespace
    from PySide6.QtCore import QSettings
    from lumen.model import Media, Project
    from lumen.proxy_media import proxy_root
    from lumen.ui_quick_monitor import QuickMonitor
    settings = QSettings(str(tmp_path / 'project.ini'), QSettings.Format.IniFormat)
    assert proxy_root(settings) == Path.home() / 'CutCat' / 'proxies'
    settings.setValue('proxy/root', str(tmp_path / 'test'))
    a, b = tmp_path / 'src.mp4', tmp_path / 'proxy.mp4'
    a.write_bytes(b'source')
    b.write_bytes(b'proxy')
    ProxyMediaStore(proxy_root(settings)).register(a, b, width=32, height=24)
    p = Project(media=[Media('m', str(a), 'src', 1, 64, 48, True, False)])
    host = SimpleNamespace(window=SimpleNamespace(project=p, workspace_settings=settings))
    assert QuickMonitor._proxy_project(host).media[0].path == str(b.resolve())
    assert p.media[0].path == str(a)
    settings.setValue('proxy/enabled', False)
    assert QuickMonitor._proxy_project(host).media[0].path == str(a)


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_proxy_generation_preserves_display_aspect_with_square_pixels(tmp_path):
    from lumen.media import ffprobe_binary, probe
    source = tmp_path / 'anamorphic.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=green:s=48x36:r=4:d=0.5,setsar=4/3', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', str(source)], check=True, capture_output=True)
    store = ProxyMediaStore(tmp_path / 'proxies')
    record = store.generate(source, width=64, height=36)
    info = probe(record.proxy)
    assert info.width == 64 and info.height == 36
    sar = subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=sample_aspect_ratio', '-of', 'csv=p=0', str(record.proxy)],
        text=True,
    ).strip()
    assert sar in ('1:1', 'N/A', '')



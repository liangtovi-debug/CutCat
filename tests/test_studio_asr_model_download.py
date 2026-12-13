"""Qt setup, bounded vendor transfer, and offline generation from the resulting pack."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from threading import Event
from urllib.error import URLError
from zipfile import ZipFile

import pytest
from PySide6.QtWidgets import QMessageBox

from lumen import asr_builtin as builtin, asr_model_download as download
from lumen.asr import ASRCancelled, ASRError
from lumen.media import probe
from lumen.model import Clip
from lumen.ui_local_ai_models import TITLE
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


BASE = 'ggml-base-q5_1.bin'


def test_recommendation_and_vendor_hosts_are_bounded():
    gib = 1024**3
    assert builtin.ranked_models(ram=16*gib, cores=16)[0] != BASE
    assert builtin.ranked_models(ram=8*gib, cores=16)[0] == BASE
    assert builtin.ranked_models(ram=32*gib, cores=4)[0] == BASE
    assert builtin.ranked_models(ram=0, cores=16)[0] == BASE
    for url in ('https://github.com/releases', 'https://release-assets.githubusercontent.com/assets',
                'https://huggingface.co/model', 'https://cas-bridge.xethub.hf.co/blob',
                'https://us.aws.cdn.hf.co/blob', 'https://us.gcp.cdn.hf.co/blob'):
        assert download._https_host(url)
    for url in ('http://github.com/releases', 'https://github.com.other.test/releases',
                'https://no.hf.co/blob', 'https://github.com:8443/', 'https://user@github.com/'):
        assert not download._https_host(url)


def test_cancellation_orders_against_verified_install_publication():
    early = download.InstallCancellation()
    early.set()
    with pytest.raises(ASRCancelled):
        early.begin_install()
    late = download.InstallCancellation()
    late.begin_install()
    late.set()
    assert not late.is_set()


@pytest.fixture
def tiny_transfer(tmp_path, monkeypatch):
    root = (tmp_path / 'speech').absolute()
    monkeypatch.setenv('LUMEN_ASR_HOME', str(root))
    monkeypatch.setattr(builtin, 'configured_root', lambda: root)
    monkeypatch.setattr(download, 'configured_root', lambda: root)
    binary, model = b'known binary', b'known model'
    runtime = {'whisper-cli.exe': sha256(binary).hexdigest()}
    hashes = {BASE: sha256(model).hexdigest()}
    for module in (builtin, download):
        monkeypatch.setattr(module, '_RUNTIME', runtime)
        monkeypatch.setattr(module, '_MODELS', hashes)
    pack = download.Pack(BASE, 'test-pin', len(model), 'Lightweight')
    monkeypatch.setattr(download, 'PACKS', {BASE: pack})
    monkeypatch.setattr(download, 'supported', lambda: True)
    out = BytesIO()
    with ZipFile(out, 'w') as zip_file:
        zip_file.writestr('Release/whisper-cli.exe', binary)
        zip_file.writestr('../../not-extracted', b'bad')
        zip_file.writestr('Release/not-allowlisted.dll', b'bad')
    archive = out.getvalue()
    monkeypatch.setattr(download, 'RUNTIME_SIZE', len(archive))
    monkeypatch.setattr(download, 'RUNTIME_HASH', sha256(archive).hexdigest())
    return root, pack, archive, model


@pytest.mark.parametrize('case', ['success', 'bad_model', 'offline', 'cancelled', 'preserve_corrupt'])
def test_install_is_transactional_and_does_not_repeat_fetch(tiny_transfer, monkeypatch, case):
    root, pack, archive, model = tiny_transfer
    cancel, requests = Event(), []
    target = root / pack.target
    if case == 'preserve_corrupt':
        target.mkdir(parents=True)
        (target / pack.name).write_bytes(b'leave this existing file alone')

    class Transfer:
        def open(self, request, timeout):
            assert request.get_method() == 'GET' and timeout == 15
            url = request.full_url
            requests.append(url)
            assert url in (download.RUNTIME_URL, pack.url)
            if case == 'offline':
                raise URLError('offline')
            if url == download.RUNTIME_URL:
                return BytesIO(archive)
            if case == 'cancelled':
                cancel.set()
            return BytesIO(b'!'*len(model) if case == 'bad_model' else model)

    monkeypatch.setattr(download, 'build_opener', lambda *_: Transfer())
    if case == 'success':
        assert download.install_recommended(pack, cancel, lambda _: None)
        assert set(p.name for p in target.iterdir()) == {pack.name, 'whisper-cli.exe'}
        assert builtin.packaged_asr_config().model_path == target / pack.name
        assert not download.install_recommended(pack, cancel, lambda _: None)
        assert requests == [download.RUNTIME_URL, pack.url]
    else:
        expected = {'offline': URLError, 'cancelled': ASRCancelled}.get(case, ASRError)
        with pytest.raises(expected):
            download.install_recommended(pack, cancel, lambda _: None)
        if case == 'preserve_corrupt':
            assert not requests
            assert (target / pack.name).read_bytes() == b'leave this existing file alone'
        else:
            assert not target.exists()
    assert not list(root.glob('.download-*'))
    assert not (root.parent / 'not-extracted').exists()


def test_verified_alternate_prevents_redundant_transfer(tiny_transfer, monkeypatch):
    root, pack, _, model = tiny_transfer
    small_name = 'ggml-small-q5_1.bin'
    small = download.Pack(small_name, 'test-preferred', len(model), 'Balanced')
    monkeypatch.setitem(download.PACKS, small_name, small)
    monkeypatch.setitem(builtin._MODELS, small_name, sha256(model).hexdigest())
    monkeypatch.setattr(builtin, 'ranked_models', lambda: (small_name, BASE))
    root.mkdir()
    (root / 'whisper-cli.exe').write_bytes(b'known binary')
    (root / BASE).write_bytes(model)
    broken = root / small_name
    broken.write_bytes(b'bad')
    monkeypatch.setattr(download, 'build_opener', lambda *_: pytest.fail('unexpected transfer'))
    assert not download.install_recommended(small, Event(), lambda _: None)
    assert broken.read_bytes() == b'bad'
    assert builtin.packaged_asr_config().model_path == root / BASE


def test_settings_reports_connection_failure_without_starting_on_open(
        app, make_editor, monkeypatch, tmp_path):
    from lumen import ui_local_ai_models as ui
    page = make_editor()
    root = tmp_path / 'fresh'
    monkeypatch.setattr(download, 'configured_root', lambda: root)
    monkeypatch.setattr(builtin, 'configured_root', lambda: root)
    monkeypatch.setattr(ui, 'supported', lambda: True)
    monkeypatch.setattr(download, 'supported', lambda: True)
    requests = []

    def fail(*args, **kwargs):
        requests.append(args[0])
        raise URLError('offline')

    monkeypatch.setattr(download, 'fetch', fail)
    assert page.local_ai_models_action.text() == TITLE
    page.local_ai_models_action.trigger()
    app.processEvents()
    dialog = page._local_ai_models_dialog
    assert dialog.isVisible() and not requests and not root.exists()
    dialog.download_button.click()
    pump(app, lambda: not page.jobs and dialog.download_button.isEnabled(), 'Download did not finish', timeout=12)
    assert requests == [download.RUNTIME_URL]
    assert 'Could not reach the download server' in dialog.status.text()
    assert not list(root.iterdir())
    dialog.close()


@pytest.mark.skipif(not os.environ.get('CUTCAT_TEST_VENDOR_ARCHIVE'),
                    reason='Requires pinned runtime archive, Base model and public Mandarin fixture')
def test_settings_installs_from_pinned_bytes_and_generates_mandarin_offline(
        app, make_editor, monkeypatch, tmp_path):
    page = make_editor()
    root = tmp_path / 'installed'
    monkeypatch.setenv('LUMEN_ASR_HOME', str(root))
    monkeypatch.setattr(builtin, 'ranked_models', lambda: (BASE,))
    monkeypatch.setattr(download, 'ranked_models', lambda: (BASE,))
    pack = download.PACKS[BASE]
    warnings, requests = [], []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(str(a[2])))
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    local = {download.RUNTIME_URL: Path(os.environ['CUTCAT_TEST_VENDOR_ARCHIVE']),
             pack.url: Path(os.environ['CUTCAT_TEST_VENDOR_MODEL'])}

    class FixtureTransport:
        def open(self, request, timeout):
            requests.append(request.full_url)
            return local[request.full_url].open('rb')

    if os.environ.get('CUTCAT_TEST_ASR_LIVE') != '1':
        monkeypatch.setattr(download, 'build_opener', lambda *_: FixtureTransport())
    page.local_ai_models_action.trigger()
    app.processEvents()
    dialog = page._local_ai_models_dialog
    assert dialog.pack == pack
    assert not requests and not root.exists()
    dialog.download_button.click()
    pump(app, lambda: not page.jobs and dialog.download_button.isEnabled(),
         'Install did not finish', timeout=160)
    assert dialog.progress.value() == 100, dialog.status.text()
    assert builtin.packaged_asr_config().model_path == root / pack.target / pack.name
    if os.environ.get('CUTCAT_TEST_ASR_LIVE') != '1':
        assert requests == [download.RUNTIME_URL, pack.url]

    def no_network(*args, **kwargs):
        pytest.fail('Verified reuse and generation must not use vendor networking')

    monkeypatch.setattr(download, 'build_opener', no_network)
    dialog.download_button.click()
    pump(app, lambda: not page.jobs and dialog.download_button.isEnabled(),
         'Verified reuse did not finish', timeout=15)
    assert dialog.progress.value() == 100
    dialog.close()
    media = probe(Path(os.environ['CUTCAT_TEST_MANDARIN']))
    page.project.media.append(media)
    frames = page.project.media_frames(media)
    page.project.clips.append(Clip('zh', media.id, page.project.audio_tracks[0], 15, 0, frames))
    page.project.validate()
    page.refresh()
    page.select_clip('zh')
    before = page.project.to_dict()
    page.asr_button.click()
    pump(app, lambda: not page.jobs, 'Recognition did not finish', timeout=60)
    assert not warnings, warnings
    cues = page.project.captions
    assert cues and all(15 <= cue.start < cue.end <= 15 + frames for cue in cues)
    assert any(any('\u4e00' <= char <= '\u9fff' for char in cue.text) for cue in cues)
    page.undo()
    assert page.project.to_dict() == before

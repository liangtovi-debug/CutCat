"""Model discovery through the actual Qt wizard and a disposable loopback service."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.i18n import get_locale, set_locale
from lumen.ui_api_settings import ApiSettingsDialog


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def gateway(app):
    paths, steps = [], []
    released = threading.Event()
    pending = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            paths.append(self.path)
            if any(name in self.headers for name in
                   ('Authorization', 'Cookie', 'x-api-key', 'x-goog-api-key')):
                return self.send_error(403)
            if not steps:
                return self.send_error(500)
            status, body = steps.pop(0)
            if status == 'wait':
                pending.set()
                if not released.wait(5):
                    return
                status = 200
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            try:
                self.send_response(status)
                if status == 302:
                    self.send_header('Location', '/forbidden')
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass  # cancelled by the wizard

    class Loopback(ThreadingHTTPServer):
        def server_bind(self):
            from socketserver import TCPServer
            TCPServer.server_bind(self)  # no reverse lookup

    with Loopback(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_address[1]}', steps, paths, pending, released
        finally:
            released.set()
            server.shutdown()
            thread.join(timeout=2)


@contextmanager
def wizard(base, locale='en', protocol='gemini'):
    previous = get_locale()
    set_locale(locale)
    dialog = ApiSettingsDialog()
    try:
        dialog.fields['base_url'].setText(base)
        dialog.protocol.setCurrentIndex(dialog.protocol.findData(protocol))
        dialog.resize(440, 480)
        dialog.show()
        dialog.next_button.click()
        QTest.qWait(30)
        yield dialog
    finally:
        dialog.reject()
        dialog.deleteLater()
        set_locale(previous)


def wait_until(ok):
    end = time.monotonic() + 5
    while not ok() and time.monotonic() < end:
        QTest.qWait(10)
    assert ok()


def fetch(dialog):
    assert dialog.fetch_button.isEnabled()
    QTest.mouseClick(dialog.fetch_button, Qt.MouseButton.LeftButton)
    wait_until(lambda: dialog._fetch is None)
    QTest.qWait(25)


def page(*ids, cursor=''):
    return {'models': [{'name': 'models/' + model} for model in ids], 'nextPageToken': cursor}


def choices(dialog):
    return [dialog.model_picker.itemText(i) for i in range(dialog.model_picker.count())]


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
@pytest.mark.parametrize('stop', ['first', 'later', 'limit'])
def test_partial_picker(gateway, locale, stop, record_property):
    base, steps, paths, _, _ = gateway
    if stop == 'first':
        pages = [page('a', cursor='A')] * 2
        expected = ['a']
    elif stop == 'later':
        pages = [page('b', cursor='A'), page(cursor='B'), page('a', 'b', cursor='A')]
        expected = ['a', 'b']
    else:
        pages = [page('id-' + str(i), cursor=str(i+1)) for i in range(8)]
        expected = ['id-' + str(i) for i in range(8)]
    steps.extend((200, body) for body in pages)
    with wizard(base, locale) as dialog:
        accepted = []
        dialog.applied.connect(accepted.append)
        fetch(dialog)
        assert paths == ['/v1beta/models'] + [
            '/v1beta/models?pageToken=' + p['nextPageToken'] for p in pages[:-1]]
        record_property('observation', json.dumps(dict(platform=QApplication.platformName(),
                        pages=len(paths), ids=choices(dialog), status=dialog.status.text())))
        assert choices(dialog) == expected
        assert not dialog.fields['model'].text() and not accepted
        check_notice(dialog, locale, stop)
        dialog.model_picker.setFocus()
        QTest.keyClick(dialog.model_picker, Qt.Key.Key_Down)
        assert dialog.fields['model'].text() == expected[0]
        dialog.check_button.click()
        check_notice(dialog, locale, stop)
        assert not accepted and not dialog.session.model
        dialog.apply_button.click()
        assert len(accepted) == 1 and accepted[0].model == expected[0]
        assert len(paths) == len(pages)


def check_notice(dialog, locale, stop):
    notice = dialog.catalog_notice
    assert dialog.model_picker.isVisible() and notice.isVisible()
    assert dialog.model_picker.accessibleDescription() == notice.text()
    if locale == 'zh-CN':
        expected = ('列表不完整', '页数上限' if stop == 'limit' else '分页循环', '未验证')
    else:
        expected = ('incomplete', 'page limit' if stop == 'limit' else 'pagination loop', 'unverified')
    assert all(term in notice.text().lower() for term in expected)


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
@pytest.mark.parametrize('size', [(440, 480), (650, 740)])
def test_partial_notice_is_readable_with_picker(gateway, locale, size):
    from lumen.ui_style import STYLE
    base, steps, *_ = gateway
    with wizard(base, locale) as d:
        d.setStyleSheet(STYLE)
        d.resize(*size)
        steps.extend([(200, page('Apply', cursor='A'))] * 2)
        QTest.qWait(50)
        fetch(d)
        check_notice(d, locale, 'first')
        assert d.scroll.horizontalScrollBar().maximum() == 0
        for widget in (d.fetch_button, d.model_picker, d.catalog_notice):
            assert widget.visibleRegion().boundingRect() == widget.rect()
        assert d.catalog_notice.height() >= d.catalog_notice.heightForWidth(d.catalog_notice.width())
        assert d.model_picker.accessibleName() and d.model_picker.focusPolicy() != Qt.FocusPolicy.NoFocus
        QTest.keyClick(d.model_picker, Qt.Key.Key_Down)
        QTest.qWait(30)
        assert d.fields['model'].text() == 'Apply'
        assert d.fields['model'].visibleRegion().boundingRect() == d.fields['model'].rect()
        switched = 'zh-CN' if locale == 'en' else 'en'
        set_locale(switched)
        QTest.qWait(30)
        check_notice(d, switched, 'first')
        assert choices(d) == ['Apply'] and d.fields['model'].text() == 'Apply'


@pytest.mark.parametrize('change', ['protocol', 'base_url', 'provider_name', 'api_key', 'cancel'])
def test_late_second_page_cannot_repopulate_changed_provider(gateway, change):
    base, steps, paths, pending, released = gateway
    steps.extend([(200, page('old', cursor='A')), ('wait', page('late', cursor='A'))])
    with wizard(base) as d:
        applied = []
        d.applied.connect(applied.append)
        d.fields['model'].setText('manual')
        d.fetch_button.click()
        wait_until(pending.is_set)
        worker, revision = d._fetch, d._provider_revision
        assert worker is not None and not choices(d)
        if change == 'cancel':
            d.cancel_button.click()
        elif change == 'protocol':
            d.protocol.setCurrentIndex(d.protocol.findData('openai'))
            d.protocol.setCurrentIndex(d.protocol.findData('gemini'))
        else:
            field = d.fields[change]
            old = field.text()
            field.setText({'base_url': base + '/other', 'provider_name': 'Other',
                           'api_key': 'synthetic-key'}[change])
            field.setText(old)
        assert d._fetch is None and not choices(d) and not d.catalog_notice.isVisible()
        if change != 'cancel':
            assert d.fields['model'].text() == 'manual'
            steps.append((200, page('new')))
            fetch(d)
            assert choices(d) == ['new']
            d.model_picker.activated.emit(0)
            assert d.fields['model'].text() == 'new'
        # A completion already placed on the event queue and the actual
        # delayed response must both leave the new state alone.
        d._fetch_finished(worker, revision, ['late'], 'loop')
        released.set()
        QTest.qWait(50)
        assert not applied and not d.session.model
        if change == 'cancel':
            assert len(paths) == 2 and not choices(d) and d.isHidden()
        else:
            assert len(paths) == 3 and choices(d) == ['new']
            assert d.fields['model'].text() == 'new' and 'incomplete' not in d.catalog_notice.text()


@pytest.mark.parametrize('status,payload', [
    (401, {}), (403, {}), (302, {}), (206, page('hidden')), (500, {}),
    (200, b'{"models":['), (200, page('hidden', cursor='bad token')),
    (200, {'models': [{'slug': 'manifest', 'base_instructions': 'ignored'}]}),
    (200, b' ' * (2 * 1024 * 1024 + 1)),
], ids=['unauthorized', 'forbidden', 'redirect', 'partial-http', 'server', 'bad-json',
        'bad-token', 'manifest', 'oversize'])
def test_later_error_discards_partial_results_and_preserves_manual_entry(gateway, status, payload):
    base, steps, paths, *_ = gateway
    with wizard(base) as d:
        steps.extend([(200, page('initial', cursor='A'))] * 2)
        fetch(d)
        assert choices(d) == ['initial']
        d.fields['model'].setText('my-manual-model')
        steps.extend([(200, page('sensitive', cursor='B')), (status, payload)])
        fetch(d)
        assert len(paths) == 4 and not choices(d) and d.model_picker.isHidden()
        assert d.catalog_notice.isHidden() and not d.model_picker.accessibleDescription()
        assert 'sensitive' not in d.status.text() and 'hidden' not in d.status.text()
        assert d.apply_button.isEnabled() and not d.session.model
        d.apply_button.click()
        assert d.session.model == 'my-manual-model' and len(paths) == 4


@pytest.mark.parametrize('change', ['protocol', 'base_url', 'provider_name', 'api_key'])
@pytest.mark.parametrize('manual', [False, True])
def test_changed_route_invalidates_partial_picker(gateway, change, manual):
    base, steps, paths, *_ = gateway
    with wizard(base) as d:
        steps.extend([(200, page('chosen', cursor='A'))] * 2)
        fetch(d)
        d.model_picker.activated.emit(0)
        assert d.fields['model'].text() == 'chosen'
        if manual:
            d.fields['model'].setText('manual')
        if change == 'protocol':
            d.protocol.setCurrentIndex(d.protocol.findData('anthropic'))
        else:
            d.fields[change].setText({'base_url': base + '/other', 'provider_name': 'Other',
                                      'api_key': 'synthetic-key'}[change])
        assert not choices(d) and d.model_picker.isHidden() and d.catalog_notice.isHidden()
        d.model_picker.activated.emit(0)
        if manual:
            assert d.fields['model'].text() == 'manual'
        elif change == 'api_key':
            assert d.fields['model'].text() == 'chosen' and 'unverified' in d.status.text()
            assert not d.apply_button.isEnabled()  # HTTP cannot carry a key.
        else:
            assert not d.fields['model'].text() and not d.apply_button.isEnabled()
        assert not d.session.model and len(paths) == 2


@pytest.mark.parametrize('code', [404, 405])
def test_supported_prefix_fallback_preserves_explicit_gateway(gateway, code):
    base, steps, paths, *_ = gateway
    steps.extend([(code, {}), (200, page('candidate'))])
    with wizard(base + '/route') as d:
        fetch(d)
        assert paths == ['/route/models', '/route/v1beta/models']
        assert choices(d) == ['candidate']
        assert 'unverified' in d.catalog_notice.text().lower()
        assert not d.fields['model'].text()
        d.model_picker.activated.emit(0)
        d.apply_button.click()
        assert d.session.base_url == base + '/route' and d.session.protocol == 'gemini'
        assert d.session.model == 'candidate' and len(paths) == 2


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_visible_ai_card_applies_partial_pick_then_settings_menu_reopens(gateway, tmp_path, locale):
    from PySide6.QtCore import QSettings, QTimer
    from lumen.ui import MainWindow
    from lumen.ai_config_store import load_api_session

    base, steps, paths, *_ = gateway
    previous = get_locale()
    settings = QSettings(str(tmp_path / 'workspace.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    window = MainWindow(workspace_settings=settings, ui_language=locale,
                        recovery_root=tmp_path / 'recovery', sound_library_root=tmp_path / 'sounds')
    try:
        window.show()
        QTest.qWait(60)
        assert window._ai_config_path.parent == tmp_path
        assert not window.api_settings_session.model and not paths
        before = window.project.to_dict()
        rail = window.studio_rail_buttons['ai']
        assert rail.isVisible()
        QTest.mouseClick(rail, Qt.MouseButton.LeftButton)
        QTest.qWait(50)
        gallery = window.ai_quick_tools
        assert gallery.isVisible()
        card, = (gallery.item(i) for i in range(gallery.count())
                 if gallery.item(i).data(Qt.ItemDataRole.UserRole) == 'ai_api')
        gallery.scrollToItem(card)
        point = gallery.visualItemRect(card).center()
        assert gallery.viewport().visibleRegion().contains(point)
        steps.extend([(200, page('project-choice', cursor='A'))] * 2)
        visits, errors = [], []

        def act():
            d = QApplication.activeModalWidget()
            try:
                assert isinstance(d, ApiSettingsDialog)
                visits.append(len(paths))
                if len(visits) == 1:
                    d.step_buttons[1].click()
                    d.fields['base_url'].setText(base)
                    d.fields['provider_name'].setText('Fixture')
                    d.protocol.setCurrentIndex(d.protocol.findData('gemini'))
                    d.next_button.click()
                    fetch(d)
                    check_notice(d, locale, 'first')
                    QTest.keyClick(d.model_picker, Qt.Key.Key_Down)
                    assert d.fields['model'].text() == 'project-choice'
                    assert not load_api_session(window._ai_config_path).model
                    d.apply_button.click()
                else:
                    assert d.fields['model'].text() == 'project-choice'
                    assert d.protocol.currentData() == 'gemini' and d.fields['base_url'].text() == base
                    assert not choices(d) and not d.fields['api_key'].text()
                    d.fields['model'].setText('discard-this')
                    d.cancel_button.click()
            except BaseException as exc:
                errors.append(exc)
                if d is not None:
                    d.reject()

        QTimer.singleShot(60, act)
        QTest.mouseClick(gallery.viewport(), Qt.MouseButton.LeftButton, pos=point)
        if errors:
            raise errors[0]
        assert visits == [0]
        saved = load_api_session(window._ai_config_path)
        assert window.api_settings_session == saved and saved.model == 'project-choice'
        assert saved.base_url == base and saved.protocol == 'gemini' and not saved.api_key
        assert window.agent_engine_choice.currentData() == 'local'
        assert not window.agent_attach_frame.isChecked() and not window.agent_voice_upload.isChecked()
        config = window._ai_config_path.read_bytes()
        assert window.api_settings_action.isEnabled() and window.api_settings_action.isVisible()
        QTimer.singleShot(60, act)
        window.api_settings_action.trigger()
        if errors:
            raise errors[0]
        assert visits == [0, 2] and len(paths) == 2
        assert window._ai_config_path.read_bytes() == config
        assert window.api_settings_session == saved and window.project.to_dict() == before
        assert not window.editor.can_undo and not window.dirty
    finally:
        window.dirty = False
        window.closing = True
        window.close()
        QApplication.processEvents()
        set_locale(previous)

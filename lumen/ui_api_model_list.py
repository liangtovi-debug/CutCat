"""Qt transport used only by the explicit settings button."""
from time import monotonic

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

from .api_model_list import MAX_BYTES, MAX_MODELS, MAX_PAGES, ModelListError, parse_model_page


class ModelListFetch(QObject):
    completed = Signal(object, str)

    def __init__(self, plan, base, key, parent=None, manager=None):
        super().__init__(parent)
        self._plan, self._base, self._key = plan, base, key
        self._manager = manager if manager is not None else QNetworkAccessManager(self)
        if manager is None and QUrl(plan.urls[0]).host() in ('127.0.0.1', '::1', 'localhost'):
            self._manager.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._reply = None
        self._candidate = 0
        self._models = set()
        self._queries = set()
        self._body = bytearray()
        self._deadline = QTimer(self)
        self._expires = None
        self._deadline.setSingleShot(True)
        self._deadline.setTimerType(Qt.TimerType.PreciseTimer)
        self._deadline.timeout.connect(lambda: self._finish('timeout'))

    def start(self):
        if self._plan is None or self._expires is not None:
            return
        self._expires = monotonic() + 15
        self._deadline.start(15000)
        self._get()

    def _get(self, query=''):
        if monotonic() >= self._expires:
            self._finish('timeout')
            return
        url = self._plan.urls[self._candidate]
        request = QNetworkRequest(QUrl(url + ('?' + query if query else '')))
        req = QNetworkRequest
        request.setAttribute(req.Attribute.RedirectPolicyAttribute, req.RedirectPolicy.ManualRedirectPolicy)
        request.setAttribute(req.Attribute.CacheLoadControlAttribute, req.CacheLoadControl.AlwaysNetwork)
        request.setAttribute(req.Attribute.CacheSaveControlAttribute, False)
        request.setAttribute(req.Attribute.CookieLoadControlAttribute, req.LoadControl.Manual)
        request.setAttribute(req.Attribute.CookieSaveControlAttribute, req.LoadControl.Manual)
        request.setAttribute(req.Attribute.AuthenticationReuseAttribute, req.LoadControl.Manual)
        for name, value in self._plan.headers.items():
            request.setRawHeader(name.encode('ascii'), value.encode('ascii'))
        self._body.clear()
        reply = self._manager.get(request)
        self._reply = reply
        reply.setReadBufferSize(64 * 1024)
        reply.readyRead.connect(lambda: self._receive(reply))
        reply.finished.connect(lambda: self._ended(reply))

    def _receive(self, reply):
        if reply is not self._reply:
            return
        if monotonic() >= self._expires:
            self._finish('timeout')
            return
        remaining = MAX_BYTES + 1 - len(self._body)
        self._body.extend(bytes(reply.read(remaining)))
        if len(self._body) > MAX_BYTES:
            self._finish('large')

    def _ended(self, reply):
        if reply is not self._reply:
            return
        self._receive(reply)
        if reply is not self._reply:
            return
        self._reply = None
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) or 0
        error = reply.error()
        reply.deleteLater()
        if status in (404, 405):
            # Retry only a missing/unsupported endpoint, never a failed
            # transport that also happened to produce a status code.
            errors = QNetworkReply.NetworkError
            expected = errors.ContentNotFoundError if status == 404 else errors.ContentOperationNotPermittedError
            if error not in (errors.NoError, expected):
                self._finish('network')
                return
            if not self._queries and self._candidate + 1 < len(self._plan.urls):
                self._candidate += 1
                self._get()
                return
        if status != 200 or error != QNetworkReply.NetworkError.NoError:
            code = ('redirect' if 300 <= status < 400 else 'auth' if status == 401 else
                    'forbidden' if status == 403 else 'unsupported' if status in (404, 405) else
                    'busy' if status == 429 else 'network')
            self._finish(code)
            return
        try:
            models, next_query = parse_model_page(bytes(self._body), self._plan.protocol,
                                                 self._base, self._key)
            self._models.update(models)
            if len(self._models) > MAX_MODELS:
                raise ModelListError('large')
            if next_query:
                # These are the only safe partial outcomes. Even the page
                # closing the loop must pass parsing and all limits first.
                if next_query in self._queries or len(self._queries) >= MAX_PAGES - 1:
                    reason = 'loop' if next_query in self._queries else 'page_limit'
                    self._finish(reason if self._models else 'incomplete')
                    return
                self._queries.add(next_query)
                self._get(next_query)
                return
        except ModelListError as exc:
            self._finish(str(exc))
            return
        self._finish('' if self._models else 'empty')

    def cancel(self):
        self._deadline.stop()
        reply, self._reply = self._reply, None
        if reply is not None:
            reply.abort()
            reply.deleteLater()
        self._key = ''
        self._plan = None
        self._body.clear()
        self._models.clear()
        self._queries.clear()

    def _finish(self, code):
        if self._plan is None:
            return
        models = []
        if code in ('', 'loop', 'page_limit'):
            models = sorted(self._models, key=lambda name: (name.casefold(), name))
            # A busy event loop can deliver the timer after the final parse.
            if monotonic() >= self._expires:
                models, code = [], 'timeout'
        self.cancel()
        self.completed.emit(models, code)


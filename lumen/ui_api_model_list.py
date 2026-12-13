"""Qt transport used only by the explicit settings button."""
from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from .api_model_list import MAX_BYTES, MAX_MODELS, MAX_PAGES, ModelListError, parse_model_page


class ModelListFetch(QObject):
    completed = Signal(object, str)

    def __init__(self, plan, base, key, parent=None, manager=None):
        super().__init__(parent)
        self._plan, self._base, self._key = plan, base, key
        self._manager = manager if manager is not None else QNetworkAccessManager(self)
        self._reply = None
        self._candidate = 0
        self._models = set()
        self._queries = set()
        self._body = bytearray()
        self._deadline = QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(lambda: self._finish('timeout'))

    def start(self):
        self._deadline.start(15000)
        self._get()

    def _get(self, query=''):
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
        if (status in (404, 405) and not self._queries and
                self._candidate + 1 < len(self._plan.urls)):
            self._candidate += 1
            self._get()
            return
        if not 200 <= status < 300 or error != QNetworkReply.NetworkError.NoError:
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
                if len(self._queries) >= MAX_PAGES - 1 or next_query in self._queries:
                    raise ModelListError('incomplete')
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

    def _finish(self, code):
        models = [] if code else sorted(self._models, key=lambda name: (name.casefold(), name))
        self.cancel()
        self.completed.emit(models, code)


"""Beginner-oriented API settings with explicit, read-only model discovery.

Only explicit Apply replaces the caller's in-memory session. Cancel discards
edits. No secret is read from the environment and no
configuration is written to disk, projects, telemetry or logs.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QFrame, QSizePolicy

from .api_settings import (ApiSettingsSession, ApiSettingsValidationError, DEFAULT_API_BASE_URL,
                           normalize_base_url, provider_origin, validate_provider, validated_session)
from .api_model_list import ModelListError, plan_model_list
from .ui_api_model_list import ModelListFetch
from .i18n import tr
from .i18n_widgets import (QCheckBox, QComboBox, QDialog, QLabel, QLineEdit, QPushButton,
                           QScrollArea, QWidget)
# Explicit import also makes this optional panel's catalog visible to bundlers.
from .i18n_catalog_api_settings import DISCOVERY_NOTICES, MODEL_FETCH_MESSAGES, VALIDATION_MESSAGES


def _label(text, *, muted=False):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if muted:
        label.setStyleSheet('color: #9e9bb5; font-size: 12px;')
    return label


class ApiSettingsDialog(QDialog):
    applied = Signal(object)

    def __init__(self, session: ApiSettingsSession | None = None, parent=None):
        super().__init__(parent)
        self.original_session = session if isinstance(session, ApiSettingsSession) else ApiSettingsSession()
        self.session = self.original_session
        self._key_origin = provider_origin(self.original_session.base_url)
        self._prior_keys = {self.original_session.api_key} - {''}
        self._finished = False
        self._fetch = None
        self._provider_revision = 0
        self._list_revision = None
        self._picked_model_route = None
        self._active_step = 0
        self.setWindowTitle(tr('Custom model API'))
        self.setModal(True)
        self.setMinimumSize(440, 480)
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(min(650, max(440, available.width() - 40)),
                        min(740, max(480, available.height() - 40)))
        else:
            self.resize(650, 740)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(14)
        heading = _label(tr('Set up your AI, one step at a time'))
        heading.setStyleSheet('font-size: 21px; font-weight: 650;')
        root.addWidget(heading)
        root.addWidget(_label(tr('Configure an API model, then choose API in the Agent panel to use it.'), muted=True))
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(); steps = QVBoxLayout(content)
        steps.setContentsMargins(0, 0, 4, 0); steps.setSpacing(14)
        scroll.setWidget(content); root.addWidget(scroll, 1)
        self.scroll = scroll
        self.step_buttons = {}; self.step_hints = {}; self.step_bodies = {}; self.step_arrows = {}
        titles = {1: tr('Add AI provider'), 2: tr('Choose a model'), 3: tr('Start chatting')}
        for number in (1, 2, 3):
            card = QFrame(); card.setObjectName('apiStepCard')
            card.setStyleSheet('QFrame#apiStepCard { background: #191926; border: 1px solid #32304a; border-radius: 10px; }')
            box = QVBoxLayout(card); box.setContentsMargins(16, 14, 16, 14); box.setSpacing(9)
            row = QHBoxLayout(); row.setSpacing(13)
            badge = QLabel(str(number)); badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(36, 36)
            badge.setStyleSheet('background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #7958e6, stop:1 #9b7bf7); color: white; border: 1px solid #b49cff; border-radius: 18px; font-size: 17px; font-weight: 600;')
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            texts = QVBoxLayout(); texts.setSpacing(3)
            button = QPushButton(titles[number]); button.setFlat(True)
            button.setStyleSheet('QPushButton { text-align: left; font-size: 16px; font-weight: 650; padding: 0; border: 1px solid transparent; background: transparent; color: #f2efff; } QPushButton:focus { border-color: #9e82fa; background: #262040; } QPushButton:disabled { color: #75728c; }')
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False, n=number: self.show_step(n))
            texts.addWidget(button)
            hint = _label('', muted=True); texts.addWidget(hint)
            row.addLayout(texts, 1)
            arrow = QPushButton('›'); arrow.setFixedSize(32, 34); arrow.setAutoDefault(False)
            arrow.setAccessibleName(titles[number])
            arrow.setStyleSheet('QPushButton { border: 1px solid transparent; background: transparent; font-size: 26px; color: #a8a4c2; } QPushButton:focus { border-color: #9e82fa; background: #262040; } QPushButton:disabled { color: #67647d; }')
            arrow.clicked.connect(lambda checked=False, n=number: self.show_step(n))
            row.addWidget(arrow, 0, Qt.AlignmentFlag.AlignTop)
            self.step_arrows[number] = arrow
            box.addLayout(row)
            body = QWidget(); body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(51, 7, 0, 0); body_layout.setSpacing(8)
            box.addWidget(body); steps.addWidget(card)
            self.step_buttons[number] = button; self.step_hints[number] = hint
            self.step_bodies[number] = body
        provider = self.step_bodies[1].layout()
        self.fields = {}
        policy_card = QFrame()
        policy_card.setObjectName('aiPolicyNoticeCard')
        policy_card.setStyleSheet(
            'QFrame#aiPolicyNoticeCard { background: #261624; border: 1px solid #8a3350; border-radius: 8px; }'
        )
        policy_lay = QVBoxLayout(policy_card)
        policy_lay.setContentsMargins(10, 7, 10, 7)
        policy_lbl = _label(tr(
            'AI Ecosystem Policy: CutCat Studio has removed and actively blocks Claude / Anthropic APIs, models and MCP clients. '
            'Use Local Qwen / Ollama / LM Studio, OpenAI-compatible, Gemini or DeepSeek instead.'
        ))
        policy_lbl.setStyleSheet('color: #f6cad8; font-size: 12px;')
        policy_lay.addWidget(policy_lbl)
        provider.addWidget(policy_card)
        from .cutcat_agent import FREEFALL_PROVIDER_PRESETS
        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(6)
        self.provider_preset_combo = QComboBox()
        self.provider_preset_combo.addItem(tr('Quick provider preset (OpenAI / Gemini / DeepSeek / Ollama)…'), None)
        for p in FREEFALL_PROVIDER_PRESETS:
            self.provider_preset_combo.addItem(p['label'], p)
        self.provider_preset_combo.activated.connect(self._apply_provider_preset)
        preset_row.addWidget(self.provider_preset_combo, 1)
        provider.addLayout(preset_row)
        self._field(provider, 'provider_name', tr('Provider name (optional)'), tr('For example: My AI service'))
        self._field(provider, 'base_url', tr('API address (Base URL)'), DEFAULT_API_BASE_URL)
        provider.addWidget(_label(tr('Copy the API base address from your provider, including /v1 if specified. Not the website or the /chat/completions URL.'), muted=True))
        self._field(provider, 'api_key', tr('API key (you can add it later)'), tr('Paste the key from your provider'))
        self.fields['api_key'].setEchoMode(QLineEdit.EchoMode.Password)
        self.fields['api_key'].setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.show_key = QCheckBox(tr('Show key'))
        self.show_key.toggled.connect(lambda shown: self.fields['api_key'].setEchoMode(
            QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password))
        provider.addWidget(self.show_key)
        provider.addWidget(_label(tr('Applying saves these settings on this device. Only use a provider you trust.'), muted=True))
        self.next_button = QPushButton(tr('Next: choose a model')); self.next_button.setAutoDefault(False)
        self.next_button.clicked.connect(self.next_step); provider.addWidget(self.next_button)
        model = self.step_bodies[2].layout()
        self.fetch_button = QPushButton(tr('Fetch model list'))
        self.fetch_button.setAutoDefault(False); self.fetch_button.clicked.connect(self.fetch_models)
        model.addWidget(self.fetch_button)
        self.model_picker = QComboBox(); self.model_picker.setAccessibleName(tr('Available models'))
        self.model_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_picker.setMinimumContentsLength(14)
        self.model_picker.setPlaceholderText(tr('Choose a fetched model'))
        self.model_picker.activated.connect(self._select_model)
        self.model_picker.hide(); model.addWidget(self.model_picker)
        self.catalog_notice = _label('', muted=True)
        self.catalog_notice.hide()
        model.addWidget(self.catalog_notice)
        model.addWidget(_label(tr('If your provider does not list models, enter its exact model ID below.'), muted=True))
        self._field(model, 'model', tr('Model ID'), tr('For example: gpt-4.1-mini'))
        model.addWidget(_label(tr('Reasoning effort')))
        self.reasoning_effort = QComboBox()
        self.reasoning_effort.setAccessibleName(tr('Reasoning effort'))
        for effort_val, effort_label in (
            ('', 'Automatic (provider default)'),
            ('none', 'None (fastest)'),
            ('minimal', 'Minimal'),
            ('low', 'Low'),
            ('medium', 'Medium'),
            ('high', 'High'),
            ('xhigh', 'Extra High (xhigh)'),
            ('max', 'Ultra / Max (deepest)'),
        ):
            self.reasoning_effort.addItem(tr(effort_label), effort_val)
        orig_effort = getattr(self.original_session, 'reasoning_effort', '') or ''
        if orig_effort == 'ultra':
            orig_effort = 'max'
        eff_idx = self.reasoning_effort.findData(orig_effort)
        self.reasoning_effort.setCurrentIndex(max(0, eff_idx))
        self.reasoning_effort.currentIndexChanged.connect(self.invalidate)
        model.addWidget(self.reasoning_effort)
        self.step_bodies[3].layout().addWidget(_label(tr('The Agent starts in local mode. In API mode, sending a frame is optional.')))
        self.step_bodies[3].layout().addWidget(_label(tr('The applied API model can be used for movie editing. Choose API beside the movie buttons.')))
        self.step_bodies[3].show()
        self.step_buttons[3].setEnabled(False)
        self.step_arrows[3].setEnabled(False)
        steps.addStretch()
        self.advanced = QPushButton(tr('Advanced details')); self.advanced.setCheckable(True)
        self.advanced.setAutoDefault(False)
        self.advanced.setStyleSheet('text-align: left; padding: 7px;')
        root.addWidget(self.advanced)
        self.advanced_body = QWidget()
        advanced_layout = QVBoxLayout(self.advanced_body)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        self.protocol = QComboBox(); self.protocol.setAccessibleName(tr('API protocol'))
        self._protocol_options = [('auto', 'Automatic (recommended)'), ('openai', 'OpenAI compatible'),
                                  ('gemini', 'Gemini (Google)')]
        self._update_protocol_labels()
        selected = self.protocol.findData(self.original_session.protocol)
        self.protocol.setCurrentIndex(max(0, selected))
        self.protocol.currentIndexChanged.connect(self._provider_changed)
        advanced_layout.addWidget(_label(tr('API protocol')))
        advanced_layout.addWidget(self.protocol)
        advanced_layout.addWidget(_label(tr('Model lookup does not run a model. Use HTTPS, or a local IP and port without a key.'), muted=True))
        self.advanced_body.hide(); root.addWidget(self.advanced_body)
        self.advanced.toggled.connect(self.advanced_body.setVisible)
        self.advanced.toggled.connect(self._advanced_toggled)
        self._advanced_toggled(False)
        self.status = _label(tr('Nothing sent. Fill in the address and model, then check the fields.'), muted=True)
        self.status.setAccessibleName(tr('Configuration status'))
        root.addWidget(self.status)
        actions = QHBoxLayout(); actions.setSpacing(8)
        self.check_button = QPushButton(tr('Check fields'))
        self.check_button.setAutoDefault(False); self.check_button.clicked.connect(self.check_fields)
        self.test_button = QPushButton(tr('Test connection · unavailable'))
        self.test_button.setAutoDefault(False); self.test_button.setEnabled(False)
        self.test_button.setToolTip(tr('Online connections are not implemented. No key, text or media is sent.'))
        self.test_button.hide()
        actions.addWidget(self.check_button)
        actions.addStretch(); root.addLayout(actions)
        footer = QHBoxLayout()
        self.cancel_button = QPushButton(tr('Cancel')); self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = QPushButton(tr('Apply')); self.apply_button.setObjectName('primary')
        self.apply_button.setAutoDefault(False); self.apply_button.clicked.connect(self.apply_settings)
        footer.addStretch(); footer.addWidget(self.cancel_button); footer.addWidget(self.apply_button)
        root.addLayout(footer)
        for name, field in self.fields.items():
            value = getattr(self.original_session, name)
            text = value if isinstance(value, str) else ''
            if name == 'base_url' and not text:
                text = DEFAULT_API_BASE_URL
            field.setText(text)
            if name == 'model':
                field.textChanged.connect(self._model_changed)
            else:
                field.textChanged.connect(self._provider_changed)
        self._key_origin = provider_origin(self.fields['base_url'].text())
        self._refresh_steps()

    def _apply_provider_preset(self, index: int) -> None:
        preset = self.provider_preset_combo.itemData(index)
        if not isinstance(preset, dict):
            return
        self.fields['provider_name'].setText(preset.get('label', ''))
        self.fields['base_url'].setText(preset.get('base_url', ''))
        if preset.get('default_model'):
            self.fields['model'].setText(preset['default_model'])
        # Google's /openai bridge and all listed presets speak OpenAI-compatible chat completions.
        proto = 'openai'
        p_idx = self.protocol.findData(proto)
        if p_idx >= 0:
            self.protocol.setCurrentIndex(p_idx)
        self._refresh_steps()

    def _update_protocol_labels(self):
        for index, (protocol, label) in enumerate(self._protocol_options):
            if index >= self.protocol.count():
                self.protocol.addItem(tr(label), protocol)
            else:
                self.protocol.setItemText(index, tr(label))

    def _advanced_toggled(self, expanded):
        self.advanced.setText(tr('Advanced details ▾') if expanded else tr('Advanced details ▸'))

    def _field(self, layout, name, title, placeholder):
        label = _label(title)
        field = QLineEdit(); field.setAccessibleName(title); field.setPlaceholderText(placeholder)
        field.setMinimumHeight(34); label.setBuddy(field)
        field.setMaxLength({'provider_name': 120, 'base_url': 2048, 'model': 256, 'api_key': 8192}[name])
        layout.addWidget(label); layout.addWidget(field); self.fields[name] = field

    def values(self):
        return {name: field.text() for name, field in self.fields.items()}

    def _checked_values(self):
        data = self.values()
        if any(key in data['base_url'] for key in self._prior_keys):
            raise ApiSettingsValidationError('base_url', 'base_url_secret')
        return data

    def _provider_ready(self):
        try:
            data = self._checked_values()
            validate_provider(data['provider_name'], data['base_url'], data['api_key'])
            return True
        except ApiSettingsValidationError:
            return False

    def _candidate(self):
        return validated_session(
            **self._checked_values(),
            protocol=self.protocol.currentData(),
            reasoning_effort=self.reasoning_effort.currentData() or '',
        )

    def _refresh_steps(self):
        ready = self._provider_ready()
        self.step_buttons[2].setEnabled(ready)
        self.step_arrows[2].setEnabled(ready)
        self.fetch_button.setEnabled(ready and not self._finished and self._fetch is None)
        self.step_hints[1].setText(tr('Copy your provider’s API address and key.'))
        self.step_hints[2].setText(tr('Fetch models or enter a model ID.') if ready else tr('Complete step 1 first.'))
        self.step_hints[3].setText(tr('Choose API in the Agent panel.'))
        if not ready and self._active_step == 2:
            self._active_step = 1
        for number in (1, 2):
            self.step_bodies[number].setVisible(number == self._active_step)
        try:
            self._candidate(); valid = True
        except ApiSettingsValidationError:
            valid = False
        self.apply_button.setEnabled(valid and not self._finished)

    def invalidate(self, *_):
        self.status.setText(tr('Fields changed. Check again; no connection has been tested.'))
        self._refresh_steps()

    def _cancel_fetch(self):
        if self._fetch is not None:
            worker, self._fetch = self._fetch, None
            worker.cancel()
            worker.deleteLater()

    def _model_route(self):
        try:
            return (normalize_base_url(self.fields['base_url'].text()), self.protocol.currentData(),
                    self.fields['provider_name'].text().strip())
        except ApiSettingsValidationError:
            return None

    def _clear_catalog(self):
        self._list_revision = None
        self.model_picker.clear()
        self.model_picker.hide()
        self.model_picker.setAccessibleDescription('')
        self.catalog_notice.clear()
        self.catalog_notice.hide()

    def _provider_changed(self, *_):
        # Invalidate even on a change back to the same values. Never retain
        # a key in a request identity or associate old rows with a new key.
        self._provider_revision += 1
        origin = provider_origin(self.fields['base_url'].text())
        previous, self._key_origin = self._key_origin, origin
        if previous is not None and previous != origin and self.fields['api_key'].text():
            self._prior_keys.add(self.fields['api_key'].text())
            self.show_key.setChecked(False)
            # Handle this address edit once, including when clearing the old key.
            with QSignalBlocker(self.fields['api_key']):
                self.fields['api_key'].clear()
        self._cancel_fetch()
        self._clear_catalog()
        if self._picked_model_route is not None and self._picked_model_route != self._model_route():
            self._picked_model_route = None
            self.fields['model'].clear()
            self.invalidate()
            if self.sender() is self.fields['provider_name']:
                self.status.setText(tr('Provider changed. Fetch the model list again or enter a model ID.'))
            else:
                self.status.setText(tr('API address or protocol changed. Fetch the model list again or enter a model ID.'))
        else:
            self.invalidate()
            # Keep editable text on same-route key rotation, as for manual
            # entry. Its original URL/protocol still constrain a prior pick.
            if self.sender() is self.fields['api_key'] and self.fields['model'].text():
                self.status.setText(tr('The key changed. The existing model ID is unverified with this key.'))

    def _model_changed(self, text):
        # A direct edit is an explicit manual model override, not a pick from the list.
        self._picked_model_route = None
        self.model_picker.setCurrentIndex(self.model_picker.findText(text.strip()))
        self.invalidate()

    def _select_model(self, index):
        if self._list_revision == self._provider_revision and 0 <= index < self.model_picker.count():
            self.fields['model'].setText(self.model_picker.itemText(index))
            self._picked_model_route = self._model_route()
            if self._active_step == 2:
                QTimer.singleShot(0, self, lambda: self._reveal_catalog(prefer_model=True))

    def fetch_models(self):
        if self._finished or self._fetch is not None or not self._provider_ready():
            return
        try:
            data = self._checked_values()
            plan = plan_model_list(data['base_url'], data['api_key'], self.protocol.currentData())
        except ApiSettingsValidationError as exc:
            self._show_error(exc); return
        except ModelListError as exc:
            self.status.setText(tr(MODEL_FETCH_MESSAGES[str(exc)])); return
        self._clear_catalog()
        worker = ModelListFetch(plan, data['base_url'], data['api_key'], self)
        self._fetch = worker
        revision = self._provider_revision
        worker.completed.connect(lambda ids, code: self._fetch_finished(worker, revision, ids, code))
        self._refresh_steps()
        self.status.setText(tr('Fetching the model list…'))
        worker.start()

    def _fetch_finished(self, worker, revision, ids, code):
        if self._fetch is not worker or revision != self._provider_revision or self._finished:
            return
        self._fetch = None
        worker.deleteLater()
        if code not in DISCOVERY_NOTICES or not ids:
            self.status.setText(tr(MODEL_FETCH_MESSAGES.get(code, MODEL_FETCH_MESSAGES['incomplete'])))
        else:
            self._list_revision = revision
            self.model_picker.addItems(ids)
            self.model_picker.setCurrentIndex(self.model_picker.findText(self.fields['model'].text()))
            self.model_picker.show()
            notice = tr(DISCOVERY_NOTICES[code])
            self.model_picker.setAccessibleDescription(notice)
            self.catalog_notice.setText(notice)
            self.catalog_notice.show()
            self.status.setText(tr('Choose a model from the partial list or enter an ID.')
                                if code else tr('Model list ready. Choose a model.'))
            if self._active_step == 2:
                self.model_picker.setFocus()
                # Wait for wrapped text and the scroll range to settle.
                QTimer.singleShot(0, self, self._reveal_catalog)
        self._refresh_steps()

    def _reveal_catalog(self, *, prefer_model: bool = False):
        if self._list_revision != self._provider_revision or not self.catalog_notice.isVisible():
            return
        # Reveal one span in content coordinates. Sequentially revealing
        # individual widgets can clip a neighbour after text wrapping.
        content = self.scroll.widget()
        height = self.scroll.viewport().height()
        top = self.model_picker.mapTo(content, QPoint()).y()
        bottom = self.catalog_notice.mapTo(content, QPoint(0, self.catalog_notice.height())).y()
        field = self.fields['model']
        end = field.mapTo(content, QPoint(0, field.height())).y()
        button = self.fetch_button.mapTo(content, QPoint()).y()
        if prefer_model:
            if end - top <= height:
                bottom = end
            if bottom - button <= height:
                top = button
        else:
            if bottom - button <= height:
                top = button
            if end - top <= height:
                bottom = end
        margin = max(0, min(8, (height - (bottom - top)) // 2))
        bar = self.scroll.verticalScrollBar()
        bar.setValue(min(top - margin, max(bar.value(), bottom + margin - height)))

    def show_step(self, number):
        if number == 1 or (number == 2 and self._provider_ready()):
            self._active_step = number
            self._refresh_steps()
            if number == 2 and self._list_revision is not None:
                QTimer.singleShot(0, self, self._reveal_catalog)

    def _show_error(self, error):
        if error.code == 'base_url_https':
            self.status.setText(tr('Use HTTPS. HTTP is available only for 127.0.0.1 or [::1] with a port and no API key.'))
        else:
            self.status.setText(tr(VALIDATION_MESSAGES[error.code]))
        self.show_step(2 if error.field_name == 'model' else 1)
        self.fields[error.field_name].setFocus()

    def next_step(self):
        try:
            data = self._checked_values()
            validate_provider(data['provider_name'], data['base_url'], data['api_key'])
        except ApiSettingsValidationError as error:
            self._show_error(error); return
        self.show_step(2); self.fields['model'].setFocus()

    def check_fields(self):
        try:
            self._candidate()
        except ApiSettingsValidationError as error:
            self._show_error(error); return False
        self.status.setText(tr('Format looks correct. No connection was made; key and model availability are unverified.'))
        return True

    def apply_settings(self):
        if self._finished:
            return
        try:
            candidate = self._candidate()
        except ApiSettingsValidationError as error:
            self._show_error(error); return
        self._finished = True
        if candidate != self.original_session:
            self.session = candidate
            self.applied.emit(candidate)
        self.accept()

    def done(self, result):
        self._cancel_fetch()
        self._finished = True
        self.show_key.setChecked(False)
        self.fields['api_key'].clear()
        self._prior_keys.clear()
        super().done(result)


def open_api_settings(parent=None, session: ApiSettingsSession | None = None) -> ApiSettingsSession:
    """Return the original session on cancel, a replacement only after Apply.

    The caller retains the returned object in memory, invalidates old proposals
    on identity change, and may persist it separately from project files.
    """
    dialog = ApiSettingsDialog(session, parent)
    try:
        dialog.exec()
        return dialog.session
    finally:
        # QDialog is parent-owned: closing alone would retain old sessions and
        # credentials until the whole editor exits. Drop references immediately
        # and schedule Qt destruction; do not promise Python memory zeroization.
        dialog.fields['api_key'].clear()
        dialog.original_session = ApiSettingsSession()
        dialog.session = ApiSettingsSession()
        dialog.deleteLater()

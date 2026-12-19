"""Reviewed subtitle suggestions and actual-caption semantic search, local only."""
import copy
from dataclasses import asdict
import difflib
import json
from pathlib import Path
from PySide6.QtCore import QMetaObject, QObject, QStandardPaths, Qt, Signal, Slot
from PySide6.QtWidgets import (QApplication,QCheckBox,QComboBox,QFileDialog,QFormLayout,QGroupBox,QHBoxLayout,QLabel,QLineEdit,QListWidget,QListWidgetItem,QMessageBox,QPlainTextEdit,QScrollArea,QSizePolicy,QVBoxLayout,QWidget)
from .ai_config_store import (
    default_ai_config_path, load_api_session, load_mcp_preferences,
    quick_record_intact, save_api_session, save_mcp_preferences,
)
from .cutcat_agent import CutCatAgent
from .i18n import locale_events, tr, tr_error
from .i18n_widgets import QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QListWidgetItem, QPlainTextEdit
from .local_ai import ModelRegistry,inspect_model_files,verify_registered
from .mcp_server import CutCatMCPHandler, LocalMCPHttpServer, MCP_TOOLS
from .ui_asset_gallery import AssetGallery
from .ui_card_icons import tool_card_icon
from .ui_component_setup import open_component_setup
from .ui_controlled_assistant import ControlledAssistantMixin, _review_error


class _MainThreadInvoker(QObject):
    """Marshals background localhost MCP HTTP requests safely onto Qt's GUI thread without GIL deadlocks."""
    _dispatch = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._closed = False
        self._dispatch.connect(self._execute, Qt.ConnectionType.QueuedConnection)

    def close(self):
        self._closed = True

    @Slot(object)
    def _execute(self, box):
        fn, done, result_holder = box
        if self._closed:
            result_holder['error'] = RuntimeError('CutCat window is closing.')
            done.set()
            return
        try:
            result_holder['value'] = fn()
        except Exception as exc:
            result_holder['error'] = exc
        finally:
            done.set()

    def invoke(self, fn):
        import threading
        from PySide6.QtCore import QThread
        if self._closed:
            raise RuntimeError('CutCat window is closing.')
        app = QApplication.instance()
        if app is None or QThread.currentThread() is self.thread():
            return fn()
        done = threading.Event()
        holder: dict = {}
        self._dispatch.emit((fn, done, holder))
        if not done.wait(timeout=20.0):
            raise TimeoutError('CutCat main UI thread did not respond to MCP request in time.')
        if 'error' in holder:
            raise holder['error']
        return holder.get('value')

class LocalAIPanelMixin(ControlledAssistantMixin):
    def _populate_ai_quick_tools(self, *_):
        if not hasattr(self, 'ai_quick_tools'):
            return
        specs = (
            ('ai_cut', tr('AI Cut'), tr('Open AI Cut prompt dialog to assemble a draft using Quick, Local model, or API mode.')),
            ('ai_models', tr('Model paths'), tr('Show or hide local Qwen (proofreading) and MiniLM (semantic search) model path setup.')),
            ('ai_setup', tr('Setup'), tr('Local AI component setup: verify installed local runtimes and models (offline, no downloads).')),
            ('ai_api', tr('Model API'), tr('Configure custom OpenAI-compatible model API endpoint and key (only used when explicitly chosen).')),
        )
        self.ai_quick_tools.clear()
        for key, label, tip in specs:
            item = QListWidgetItem(tool_card_icon(key), label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(tip)
            self.ai_quick_tools.addItem(item)
        self.ai_quick_tools.reflow()

    def _trigger_ai_quick_tool(self, key: str):
        if key == 'ai_cut':
            self.open_sentence_movie()
        elif key == 'ai_models' and hasattr(self, 'ai_models_toggle'):
            self.ai_models_toggle.setChecked(not self.ai_models_toggle.isChecked())
        elif key == 'ai_setup':
            open_component_setup(self)
        elif key == 'ai_api':
            self.show_api_settings()

    def _resolve_ai_config_path(self) -> Path:
        ws = getattr(self, 'workspace_settings', None)
        if ws is not None:
            try:
                fname = ws.fileName()
                if fname and Path(fname).suffix.lower() in ('.ini', '.conf'):
                    return Path(fname).parent / 'cutcat-ai-config.json'
            except Exception:
                pass
        return default_ai_config_path()

    def build_ai_panel(self):
        from .api_settings import ApiSettingsSession
        self._ai_config_path = self._resolve_ai_config_path()
        self.api_settings_session = load_api_session(self._ai_config_path)
        self.assistant_job=None;self.semantic_job=None;self.modelverify_job=None
        self.ai_records={};self.ai_pending=None;self.search_index=None
        self.ai_review_request=None;self.ai_review_proposal=None;self.ai_review_editor=None;self.ai_generation=0;self._ai_loading=False
        self.model_registry=ModelRegistry(self._ai_config_path.parent / 'local-models.json')
        self._mcp_invoker = _MainThreadInvoker(self)
        self.mcp_handler = CutCatMCPHandler(
            lambda: self.editor,
            on_changed=self.changed,
            window=self,
            main_thread_invoker=self._mcp_invoker.invoke,
        )
        self.cutcat_agent = CutCatAgent(self.mcp_handler)
        mcp_enabled, mcp_port = load_mcp_preferences(self._ai_config_path)
        self.mcp_http_server = LocalMCPHttpServer(self.mcp_handler, port=mcp_port)
        scroll=QScrollArea();scroll.setWidgetResizable(True);panel=QWidget();layout=QVBoxLayout(panel);scroll.setWidget(panel)
        layout.setSpacing(7)

        # Hidden legacy action buttons retained for programmatic/test callers; surfaced visually via ai_quick_tools.
        self.api_settings_button = self._button(tr('Custom model API'), self.show_api_settings)
        self.api_settings_button.hide()
        self.component_setup_button = self._button(tr("Local AI component setup"), lambda: open_component_setup(self))
        self.component_setup_button.hide()
        layout.addWidget(self.api_settings_button)
        layout.addWidget(self.component_setup_button)

        # Top 4-card CapCut quick launcher with hover tooltips explaining every workflow.
        self.ai_quick_tools = AssetGallery('aiQuickTools', action=True, min_cell_w=66, max_rows=1, max_cols=4)
        self.ai_quick_tools.setAccessibleName(tr('Local AI quick tools'))
        self._populate_ai_quick_tools()
        self.ai_quick_tools.actionTriggered.connect(self._trigger_ai_quick_tool)
        locale_events.changed.connect(self._populate_ai_quick_tools)
        layout.addWidget(self.ai_quick_tools)

        # ── Built-in CutCat Editing Agent Chat (Voice + Frame Vision + MCP) ──
        agent_box = QGroupBox(tr('CutCat Built-in Agent'))
        agent_box.setToolTip(tr('Chat or speak directly with CutCat built-in Agent (with live frame vision) to edit clips, color, masks, beauty, FX tracks, portrait 9:16 layout, subtitles and compounds. Shares the exact same Agent engine as AI Cut.'))
        agent_v = QVBoxLayout(agent_box); agent_v.setSpacing(5)
        self.agent_status_label = QLabel('')
        self.agent_status_label.setObjectName('sectionHint')
        self.agent_status_label.setWordWrap(True)
        agent_v.addWidget(self.agent_status_label)
        self.agent_vision_toggle = QCheckBox(tr('Attach live frame vision (see current shot)'))
        self.agent_vision_toggle.setChecked(True)
        self.agent_vision_toggle.setMinimumWidth(0)
        self.agent_vision_toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.agent_vision_toggle.setToolTip(tr('Inspect the live monitor frame locally (face/lighting detection) and send it to multimodal API models when API mode is active.'))
        agent_v.addWidget(self.agent_vision_toggle)
        self.agent_chat_log = QPlainTextEdit()
        self.agent_chat_log.setObjectName('agentChatLog')
        self.agent_chat_log.setReadOnly(True)
        self.agent_chat_log.setMinimumHeight(96)
        self.agent_chat_log.setMaximumHeight(150)
        self.agent_chat_log.setPlaceholderText(tr('Tell or speak to CutCat Agent what to edit, e.g.:\n• "Look at this shot and auto-enhance lighting & beauty"\n• "Switch to 9:16 portrait, apply Peach Milk beauty + Face Relight"'))
        agent_v.addWidget(self.agent_chat_log)
        self.agent_prompt_input = QLineEdit()
        self.agent_prompt_input.setObjectName('agentPromptInput')
        self.agent_prompt_input.setPlaceholderText(tr('Describe your editing request and press Enter…'))
        self.agent_prompt_input.returnPressed.connect(self.send_agent_chat_prompt)
        agent_v.addWidget(self.agent_prompt_input)
        ag_btns = QHBoxLayout(); ag_btns.setContentsMargins(0, 0, 0, 0); ag_btns.setSpacing(4)
        self.agent_voice_button = self._button(tr('Voice Cut'), self.toggle_agent_voice_command)
        self.agent_voice_button.setObjectName('soundCatChip')
        self.agent_voice_button.setToolTip(tr('Click to speak an editing command (Freefall-style Talk-to-Edit via local Whisper or configured API), click again to execute.'))
        self.agent_send_button = self._button(tr('Run Agent'), self.send_agent_chat_prompt, True)
        self.agent_clear_button = self._button(tr('Clear'), self.clear_agent_chat)
        self.agent_undo_button = self._button(tr('Undo'), self.undo)
        for btn in (self.agent_voice_button, self.agent_send_button, self.agent_clear_button, self.agent_undo_button):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        ag_btns.addWidget(self.agent_voice_button, 2)
        ag_btns.addWidget(self.agent_send_button, 2)
        ag_btns.addWidget(self.agent_clear_button, 1)
        ag_btns.addWidget(self.agent_undo_button, 1)
        agent_v.addLayout(ag_btns)
        self._voice_recorder = None
        layout.addWidget(agent_box)

        # ── Local MCP Interface Card ─────────────────────────────────────────
        mcp_box = QGroupBox(tr('MCP Interface'))
        mcp_box.setToolTip(tr('Expose CutCat’s 18 video-editing tools over standard Model Context Protocol (JSON-RPC 2.0 on localhost 127.0.0.1) for external AI agents.'))
        mcp_v = QVBoxLayout(mcp_box); mcp_v.setSpacing(5)
        self.mcp_server_toggle = QCheckBox(tr('Enable local MCP server (127.0.0.1)'))
        self.mcp_server_toggle.setMinimumWidth(0)
        self.mcp_server_toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mcp_server_toggle.toggled.connect(self._toggle_mcp_server)
        mcp_v.addWidget(self.mcp_server_toggle)
        self.mcp_status_label = QLabel('')
        self.mcp_status_label.setObjectName('sectionHint')
        self.mcp_status_label.setWordWrap(True)
        mcp_v.addWidget(self.mcp_status_label)
        self.mcp_copy_config_button = self._button(tr('Copy MCP JSON'), self.copy_mcp_config_json)
        self.mcp_copy_config_button.setObjectName('soundCatChip')
        self.mcp_copy_config_button.setMinimumWidth(0)
        self.mcp_copy_config_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mcp_v.addWidget(self.mcp_copy_config_button)
        layout.addWidget(mcp_box)

        overview_tip = tr('Optional local models · no downloads or cloud fallback\nOne AI task at a time. Review every suggestion; a small model can make mistakes.')
        self.ai_model_status = QLabel(tr('Configuration auto-saves locally — no need to reconfigure on restart.'))
        self.ai_model_status.setObjectName('clipIdentityCard')
        self.ai_model_status.setWordWrap(True)
        self.ai_model_status.setToolTip(overview_tip)
        layout.addWidget(self.ai_model_status)

        # Collapsible local model path configuration (clean by default; hover shows exact file roles).
        self.ai_models_toggle = QCheckBox(tr('Local model files · Qwen & MiniLM'))
        self.ai_models_toggle.setMinimumWidth(0)
        self.ai_models_toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.ai_models_toggle.setToolTip(tr('Select and verify local model files.\n• Qwen proofreader: local runtime + .gguf model\n• MiniLM semantic search: model.onnx + tokenizer.json\nAuto-saved once verified; runs 100% offline.'))
        layout.addWidget(self.ai_models_toggle)
        self.ai_models_container = QWidget()
        models_box = QVBoxLayout(self.ai_models_container)
        models_box.setContentsMargins(0, 0, 0, 0)
        models_box.setSpacing(6)
        self.ai_fields={}
        for kind, title, roles, tip in (
            ('subtitle-assistant', tr('Subtitle assistant · Qwen'), ('runtime', 'model'),
             tr('Local Qwen subtitle proofreader: choose llama runtime executable and GGUF model, then click Verify local files.')),
            ('semantic-search', tr('Semantic search · MiniLM'), ('model', 'tokenizer'),
             tr('Local MiniLM semantic search: choose ONNX model and tokenizer.json, then click Verify local files.')),
        ):
            group=QGroupBox(title); group.setToolTip(tip); form=QFormLayout(group); fields={}
            for role in roles:
                field=QLineEdit();field.setPlaceholderText(tr('Existing local {role} file', role=tr(role.title())));fields[role]=field
                field.setToolTip(tip)
                row=QHBoxLayout();row.addWidget(field);row.addWidget(self._button(tr('Choose…'),lambda checked=False,f=field:self.choose_ai_file(f)));form.addRow(tr(role.title()),row)
                field.textChanged.connect(lambda value,k=kind:self.ai_paths_changed(k))
            self.ai_fields[kind]=fields
            verify_btn = self._button(tr('Verify local files'),lambda checked=False,k=kind:self.import_ai_model(k))
            verify_btn.setToolTip(tip)
            form.addRow(verify_btn)
            models_box.addWidget(group)
        self.ai_models_container.hide()
        self.ai_models_toggle.toggled.connect(self.ai_models_container.setVisible)
        layout.addWidget(self.ai_models_container)

        # Semantic subtitle search (immediately visible for fast lookup; hover shows usage steps).
        search_tip = tr('Semantic subtitle search (MiniLM).\n1. Verify MiniLM model files\n2. Build/refresh subtitle index\n3. Search by meaning and double-click any match to jump to its frame.')
        search=QGroupBox(tr('Semantic subtitle search')); search.setToolTip(search_tip)
        sform=QFormLayout(search); sform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.ai_query=QLineEdit(); self.ai_query.setPlaceholderText(tr('Find a topic, even with different words')); self.ai_query.setToolTip(search_tip)
        sform.addRow(self.ai_query)
        s_btns = QHBoxLayout(); s_btns.setSpacing(4)
        self.ai_index_button=self._button(tr('Build / refresh subtitle index'),self.build_semantic_index)
        self.ai_index_button.setToolTip(tr('Index saved subtitles locally with MiniLM so you can search by meaning.'))
        self.ai_search_button=self._button(tr('Search saved subtitles'),self.search_subtitles,True)
        self.ai_search_button.setToolTip(search_tip)
        for btn in (self.ai_index_button, self.ai_search_button):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        s_btns.addWidget(self.ai_index_button, 1); s_btns.addWidget(self.ai_search_button, 1)
        sform.addRow(s_btns)
        self.ai_search_status=QLabel(tr('No index yet. Results always point to real saved subtitles.'))
        self.ai_search_status.setWordWrap(True); self.ai_search_status.setStyleSheet('color: #8c88a8; font-size: 8.5pt;')
        self.ai_search_status.setToolTip(search_tip)
        sform.addRow(self.ai_search_status)
        self.ai_results=QListWidget();self.ai_results.setWordWrap(True);self.ai_results.setMinimumHeight(96);self.ai_results.setMaximumHeight(160)
        self.ai_results.setToolTip(tr('Double-click a result to seek directly to that subtitle on the timeline.'))
        self.ai_results.itemDoubleClicked.connect(self.jump_to_search_result);sform.addRow(self.ai_results)
        jump_btn = self._button(tr('Jump to selected result'),lambda:self.jump_to_search_result(self.ai_results.currentItem()))
        jump_btn.setToolTip(tr('Move playhead to the selected search result.'))
        sform.addRow(jump_btn)
        layout.addWidget(search)

        # Local Qwen subtitle proofreader (clean grouped card; verbose guidance in tooltips).
        proof_tip = tr('Local subtitle proofreading (Qwen).\n1. Verify Qwen model files\n2. Pick a saved subtitle and click Suggest correction\n3. Review the diff and apply text only (IDs and timing never change; 1 Undo restores).')
        proof = QGroupBox(tr('Subtitle proofreading · Qwen')); proof.setToolTip(proof_tip)
        pform = QFormLayout(proof); pform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.ai_caption_choice=QComboBox();self.ai_caption_choice.currentIndexChanged.connect(self.clear_ai_suggestion)
        self.ai_caption_choice.setToolTip(tr('Saved subtitle to proofread') + '\n' + proof_tip)
        pform.addRow(tr('Subtitle'), self.ai_caption_choice)
        self.ai_suggest_button=self._button(tr('Suggest correction'),self.suggest_subtitle,True)
        self.ai_suggest_button.setToolTip(proof_tip)
        pform.addRow(self.ai_suggest_button)
        self.ai_original=QPlainTextEdit();self.ai_original.setReadOnly(True);self.ai_original.setMaximumHeight(54)
        self.ai_original.setPlaceholderText(tr('Original · IDs and times stay unchanged'))
        self.ai_original.setToolTip(tr('Original · IDs and times stay unchanged'))
        pform.addRow(tr('Original'), self.ai_original)
        self.ai_proposed=QPlainTextEdit();self.ai_proposed.setMaximumHeight(68);self.ai_proposed.textChanged.connect(self.refresh_ai_diff)
        self.ai_proposed.setPlaceholderText(tr('Proposed text · review and edit before applying'))
        self.ai_proposed.setToolTip(tr('Proposed text · review and edit before applying'))
        pform.addRow(tr('Proposed'), self.ai_proposed)
        self.ai_diff=QPlainTextEdit();self.ai_diff.setReadOnly(True);self.ai_diff.setMaximumHeight(72)
        self.ai_diff.setToolTip(tr('Line-by-line diff between original subtitle and reviewed proposal.'))
        pform.addRow(tr('Diff'), self.ai_diff)
        self.ai_warning=QLabel(tr('No suggestion has been applied.'))
        self.ai_warning.setWordWrap(True); self.ai_warning.setStyleSheet('color: #8c88a8; font-size: 8.5pt;')
        self.ai_warning.setToolTip(proof_tip)
        pform.addRow(self.ai_warning)
        p_btns = QHBoxLayout(); p_btns.setSpacing(4)
        self.ai_revision_button=self._button(tr('Preview revised text'),self.preview_ai_revision)
        self.ai_apply_button=self._button(tr('Apply reviewed text only'),self.apply_ai_suggestion)
        for btn in (self.ai_revision_button, self.ai_apply_button):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.ai_revision_button.setToolTip(tr('Stage your edited text as a reviewable proposal before applying.'))
        self.ai_apply_button.setToolTip(tr('Replace only subtitle text; ID, timing and language stay unchanged (single Undo).'))
        p_btns.addWidget(self.ai_revision_button, 1); p_btns.addWidget(self.ai_apply_button, 1)
        pform.addRow(p_btns)
        reject_btn = self._button(tr('Reject / cancel subtitle suggestion'),self.cancel_controlled_edits)
        reject_btn.setToolTip(tr('Discard the current unapplied subtitle suggestion without touching the project.'))
        pform.addRow(reject_btn)
        layout.addWidget(proof)

        # Step 4: Controlled deterministic offline edits (compact group; full details on hover).
        layout.addWidget(self.build_controlled_assistant())
        layout.addStretch()
        try:
            records=self.model_registry.records()
            restored = 0
            for record in records:
                if record.kind in self.ai_fields:
                    for f in record.files:
                        if f.role in self.ai_fields[record.kind]:
                            field = self.ai_fields[record.kind][f.role]
                            field.blockSignals(True); field.setText(f.path); field.blockSignals(False)
                    if quick_record_intact(record):
                        self.ai_records[record.kind] = record
                        restored += 1
            if restored:
                self.ai_model_status.setText(tr('Auto-restored {count} verified local model(s) — ready to use without reconfiguring.', count=restored))
            elif records:
                self.ai_model_status.setText(tr('Saved local paths loaded. Verify files again before inference.'))
        except Exception as exc:self.ai_model_status.setText(tr('Local registry needs attention: {error}', error=tr_error(exc)))
        self._refresh_agent_and_mcp_status()
        # Only primary window (not secondary draft/compound tabs) auto-starts the localhost MCP server.
        if mcp_enabled and not getattr(self, '_protected_draft_projects', ()):
            self.mcp_server_toggle.setChecked(True)
        return scroll

    def _refresh_agent_and_mcp_status(self):
        if hasattr(self, 'agent_status_label'):
            sess = getattr(self, 'api_settings_session', None)
            if sess is not None and sess.base_url and sess.model:
                self.agent_status_label.setText(tr(
                    'API ready · Agent will use {model} automatically · {tools} MCP tools',
                    tools=len(MCP_TOOLS), model=sess.model,
                ))
            else:
                self.agent_status_label.setText(tr(
                    'Ready · Built-in CutCat Agent ({tools} MCP tools, works offline)',
                    tools=len(MCP_TOOLS),
                ))
        if hasattr(self, 'mcp_status_label'):
            srv = getattr(self, 'mcp_http_server', None)
            if srv is not None and srv.running:
                self.mcp_status_label.setText(tr('Running: {url}', url=srv.endpoint_url))
            else:
                self.mcp_status_label.setText(tr('Stopped · {tools} tools available', tools=len(MCP_TOOLS)))

    def _toggle_mcp_server(self, checked: bool):
        srv = getattr(self, 'mcp_http_server', None)
        if srv is None:
            return
        if checked:
            try:
                port = srv.start()
                try:
                    save_mcp_preferences(True, port, self._ai_config_path)
                except OSError:
                    pass
            except OSError as exc:
                self.mcp_server_toggle.blockSignals(True)
                self.mcp_server_toggle.setChecked(False)
                self.mcp_server_toggle.blockSignals(False)
                self.statusBar().showMessage(tr('Could not start MCP server: {error}', error=str(exc)), 6000)
        else:
            srv.stop()
            try:
                save_mcp_preferences(False, srv.port, self._ai_config_path)
            except OSError:
                pass
        self._refresh_agent_and_mcp_status()

    def copy_mcp_config_json(self):
        srv = getattr(self, 'mcp_http_server', None)
        if srv is None:
            return
        QApplication.clipboard().setText(srv.client_config_json())
        self.statusBar().showMessage(tr('Copied CutCat MCP server config JSON to clipboard.'), 5000)

    def _capture_current_agent_frame_rgb(self):
        """Grab the live monitor QImage as an `(H, W, 3)` uint8 RGB array for frame vision."""
        if not hasattr(self, 'video'):
            return None
        img = self.video.proxy_image if (self.video.proxy_frame is not None and not self.video.proxy_image.isNull()) else self.video.image
        if img is None or img.isNull() or img.width() < 16 or img.height() < 16:
            return None
        import numpy as np
        from PySide6.QtGui import QImage
        rgb = img.convertToFormat(QImage.Format.Format_RGB888)
        stride = rgb.bytesPerLine()
        raw = bytes(rgb.constBits())
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(rgb.height(), stride)[:, :rgb.width() * 3]
        return np.ascontiguousarray(arr.reshape(rgb.height(), rgb.width(), 3))

    def toggle_agent_voice_command(self):
        """Freefall-style Talk-to-Edit: click to record voice command, click again to transcribe & run."""
        from .voice_capture import VoiceCaptureError, VoiceCommandRecorder, transcribe_voice_command
        if self._voice_recorder is None:
            self._voice_recorder = VoiceCommandRecorder(self)
            self._voice_recorder.autoStopped.connect(self._finish_agent_voice_recording)
        if not self._voice_recorder.is_recording():
            try:
                self._voice_recorder.start()
            except VoiceCaptureError as exc:
                self.statusBar().showMessage(tr_error(exc), 6000)
                if hasattr(self, 'agent_chat_log'):
                    self.agent_chat_log.appendPlainText(f'🎙 {tr_error(exc)}\n')
                return
            self.agent_voice_button.setText(tr('Stop & Run'))
            self.statusBar().showMessage(tr('Listening… Speak your editing request, then click Stop & Run.'), 8000)
        else:
            self._finish_agent_voice_recording()

    def _finish_agent_voice_recording(self):
        if self._voice_recorder is None or not self._voice_recorder.is_recording():
            return
        from .voice_capture import VoiceCaptureError, transcribe_voice_command
        wav_path = self._voice_recorder.stop_to_wav()
        self.agent_voice_button.setText(tr('Voice Cut'))
        if wav_path is None:
            self.statusBar().showMessage(tr('Voice recording was too short.'), 4000)
            return
        session = copy.deepcopy(self.api_settings_session)

        def operation(cancel, progress):
            try:
                return transcribe_voice_command(wav_path, api_session=session)
            finally:
                try:
                    wav_path.unlink(missing_ok=True)
                except OSError:
                    pass

        def success(res):
            transcript, backend = res
            if hasattr(self, 'agent_chat_log'):
                self.agent_chat_log.appendPlainText(f'🎙 [{backend}] {transcript}')
            self.send_agent_chat_prompt(transcript)

        def failure(err):
            msg = tr_error(err)
            self.statusBar().showMessage(msg, 6000)
            if hasattr(self, 'agent_chat_log'):
                self.agent_chat_log.appendPlainText(f'🎙 {msg}\n')

        self.start_job(tr('Transcribing voice editing command…'), operation, success, 'voice_agent', failure=failure)

    def send_agent_chat_prompt(self, prompt_override: str | None = None, *, open_new_tab: bool = False):
        text = (prompt_override if prompt_override is not None else self.agent_prompt_input.text()).strip()
        if not text:
            return None
        if prompt_override is None:
            self.agent_prompt_input.clear()
        # Agent Chat is its own workflow. A configured API must be usable here
        # without first changing the unrelated movie-engine selector. Local
        # built-in planning remains the fallback when no API session exists.
        prefer_api = bool(self.api_settings_session.base_url and self.api_settings_session.model)
        use_vision = bool(hasattr(self, 'agent_vision_toggle') and self.agent_vision_toggle.isChecked())
        frame_rgb = self._capture_current_agent_frame_rgb() if use_vision else None
        result = self.cutcat_agent.run_prompt(
            text,
            api_session=self.api_settings_session,
            prefer_api=prefer_api,
            open_new_tab=open_new_tab,
            frame_rgb=frame_rgb,
        )
        if hasattr(self, 'agent_chat_log'):
            self.agent_chat_log.appendPlainText(f'▶ {text}')
            if result.vision_summary:
                vs = result.vision_summary
                self.agent_chat_log.appendPlainText(tr(
                    '👁 Vision: {w}×{h} · faces={faces} · luma={luma:.2f}{backlit}',
                    w=vs.get('width', 0),
                    h=vs.get('height', 0),
                    faces=vs.get('face_count', 0),
                    luma=float(vs.get('mean_luma', 0.0)),
                    backlit=tr(' · backlit face') if vs.get('is_backlit_face') else '',
                ))
            if result.backend == 'api-error':
                self.agent_chat_log.appendPlainText(tr('⚠ API Agent unavailable · local project was not changed'))
            self.agent_chat_log.appendPlainText(result.reply + '\n')
        self.statusBar().showMessage(result.reply.splitlines()[0], 6000)
        return result

    def clear_agent_chat(self):
        if hasattr(self, 'agent_chat_log'):
            self.agent_chat_log.clear()

    def show_api_settings(self):
        from .ui_api_settings import open_api_settings
        previous = self.api_settings_session
        session = open_api_settings(self, previous)
        if session is not previous:
            self.api_settings_session = session
            try:
                save_api_session(session, self._ai_config_path)
            except OSError:
                pass
            self._refresh_agent_and_mcp_status()
            # Configuration never selects a live provider. It does revoke
            # earlier review context, and is deliberately not part of Project.
            self.clear_ai_suggestion()
            self.statusBar().showMessage(tr('AI API configuration auto-saved — will restore automatically on next launch.'), 6000)

    def choose_ai_file(self,field):
        path,_=QFileDialog.getOpenFileName(self,tr('Choose an existing local model/runtime file'),'',tr('All files (*)'))
        if path:field.setText(path)
    def ai_paths_changed(self,kind):
        self.invalidate_controlled_reviews()
        self.ai_records.pop(kind,None)
        if kind=='semantic-search':self.search_index=None
        elif hasattr(self,'ai_original'):self.clear_ai_suggestion()
        if hasattr(self,'ai_results'):
            if kind=='semantic-search':self.ai_results.clear();self.ai_search_status.setText(tr('Model paths changed. Verify and rebuild the index.'))
            self.update_ai_controls()
    def import_ai_model(self,kind):
        if self.modelverify_job:return
        files={role:f.text().strip() for role,f in self.ai_fields[kind].items()}
        if not all(files.values()):QMessageBox.warning(self,tr('Local files required'),tr('Choose every listed file. Nothing is downloaded.'));return
        def operation(cancel,progress):return inspect_model_files(kind,files,label=kind,cancel=cancel)
        def success(record):
            if files!={role:f.text().strip() for role,f in self.ai_fields[kind].items()}:return
            try:self.model_registry.register(record)
            except Exception as exc:QMessageBox.warning(self,tr('Cannot save local model registration'),tr_error(exc));return
            self.ai_records[kind]=record
            self.ai_model_status.setText(tr('Verified {kind} locally. {size} MiB. License and runtime compatibility still require their documented checks.', kind=tr('Subtitle assistant · Qwen') if kind == 'subtitle-assistant' else tr('Semantic search · MiniLM'), size=sum(f.size_bytes for f in record.files)//1024**2))
            self.update_ai_controls()
        self.start_job(tr('Verifying local model files…'),operation,success,'modelverify')
    def clear_ai_suggestion(self,*_):
        self.invalidate_controlled_reviews()
        self.ai_pending=None
        if hasattr(self,'ai_original'):
            self._ai_loading=True
            self.ai_original.clear();self.ai_proposed.clear();self.ai_diff.setPlainText('')
            self._ai_loading=False
            self.ai_warning.setText(tr('No suggestion has been applied.'));self.update_ai_controls()
    def refresh_ai_diff(self):
        if not hasattr(self,'ai_diff'):return
        old=self.ai_original.toPlainText();new=self.ai_proposed.toPlainText()
        diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile='original', tofile='reviewed proposal', lineterm=''))
        self.ai_diff.setPlainText(tr('--- original\n+++ reviewed proposal\n{body}', body='\n'.join(diff[2:])) if diff else '')
        if not self._ai_loading and self.ai_review_proposal is not None:
            expected=self.ai_review_proposal.commands[0].value
            if new != expected:
                # Human edits are a different operation, never disguised as a
                # model correction. They need a fresh manual request + preview.
                self.invalidate_controlled_reviews()
                self.ai_warning.setText(tr('Human revision · not model proofreading. Click Preview revised text, then review and confirm again.'))
        # Older callers can stage a manual review tuple. Actual model completion
        # always sets ai_review_request first and passes local-proofreader gate.
        if (not self._ai_loading and self.ai_pending is not None
                and self.ai_review_request is None
                and getattr(self, '_ai_manual_tuple', None) is not self.ai_pending
                and new == self.ai_pending[2].suggested_text and new.strip()):
            self._ai_manual_tuple=self.ai_pending
            self.preview_ai_revision()
        self.update_ai_controls()

    def _check_ai_current(self, proposal):
        if self.ai_pending is None or self.ai_review_editor is not self.editor or proposal is not self.ai_review_proposal:
            raise ValueError('Project, selection or proposed values changed. Preview again.')
        revision,caption,_=self.ai_pending
        current=next((c for c in self.project.captions if c.id==caption.id),None)
        if (revision != self.revision or current != caption or self.ai_caption_choice.currentData()!=caption.id
                or self.ai_proposed.toPlainText()!=proposal.commands[0].value):
            raise ValueError('Project, selection or proposed values changed. Preview again.')
        self.review_gate.check_current(proposal,caption_ids=(caption.id,),clip_ids=())

    def preview_ai_revision(self):
        if self.ai_pending is None or not self.ai_proposed.toPlainText().strip():return
        if getattr(self, '_ai_pending_identity', None) is self.ai_pending and self._ai_pending_editor is not self.editor:
            self.clear_ai_suggestion();return
        revision,caption,_=self.ai_pending
        current=next((c for c in self.project.captions if c.id==caption.id),None)
        if revision!=self.revision or current!=caption or self.ai_caption_choice.currentData()!=caption.id:
            self.clear_ai_suggestion();return
        try:
            self.invalidate_controlled_reviews()
            gate=self._get_review_gate()
            self.ai_review_request=gate.begin(caption_ids=(caption.id,),clip_ids=(),adapter='manual-offline')
            raw=json.dumps({'schema_version':1,'commands':[{'op':'caption.replace_text','target_id':caption.id,'text':self.ai_proposed.toPlainText()}]},ensure_ascii=False)
            self.ai_review_proposal=gate.prepare(self.ai_review_request,raw)
            self.ai_review_editor=self.editor
            self._ai_manual_tuple=self.ai_pending
            self._ai_pending_identity=self.ai_pending;self._ai_pending_editor=self.editor
            self.ai_warning.setText(tr('Human revision preview · exact text only. Confirm to apply; one Undo restores the subtitle.'))
        except Exception as exc:
            self.invalidate_controlled_reviews()
            self.ai_warning.setText(tr('Proposal rejected: {error}',error=_review_error(exc)))
        self.update_ai_controls()
    def refresh_ai(self):
        self.refresh_controlled_assistant()
        cid=self.ai_caption_choice.currentData();self.ai_caption_choice.blockSignals(True);self.ai_caption_choice.clear()
        for c in self.project.captions:
            display_text = ' / '.join(c.text.splitlines())[:65]
            self.ai_caption_choice.addItem(tr('f{frame} · {text}', frame=c.start, text=display_text), c.id)
        index=self.ai_caption_choice.findData(cid)
        if index>=0:self.ai_caption_choice.setCurrentIndex(index)
        self.ai_caption_choice.blockSignals(False)
        if self.ai_pending and (self.ai_pending[0]!=self.revision or self.ai_review_editor is not self.editor):self.clear_ai_suggestion()
        if self.search_index is not None and not self.search_index.matches(self.project.captions):
            self.search_index=None;self.ai_results.clear();self.ai_search_status.setText(tr('Subtitles changed. Rebuild the local index.'))
        self.update_ai_controls()
    def update_ai_controls(self):
        if not hasattr(self,'ai_suggest_button'):return
        busy=any(getattr(self,name,None) for name in ('assistant_job','semantic_job','modelverify_job','tts_job','asr_job'))
        self.ai_suggest_button.setEnabled(not busy and 'subtitle-assistant' in self.ai_records and self.ai_caption_choice.count()>0)
        self.ai_apply_button.setEnabled(self.ai_review_proposal is not None and self.ai_pending is not None and bool(self.ai_proposed.toPlainText().strip()) and not busy)
        self.ai_revision_button.setEnabled(self.ai_pending is not None and bool(self.ai_proposed.toPlainText().strip()) and not busy)
        self.update_controlled_controls()
        self.ai_index_button.setEnabled(not busy and 'semantic-search' in self.ai_records and bool(self.project.captions))
        self.ai_search_button.setEnabled(not busy and self.search_index is not None)
    def suggest_subtitle(self):
        if self.assistant_job:return
        from .subtitle_ai import AssistantConfig,suggest_caption,PROMPT_VERSION
        caption=next((copy.deepcopy(c) for c in self.project.captions if c.id==self.ai_caption_choice.currentData()),None)
        record=self.ai_records.get('subtitle-assistant')
        if caption is None or record is None:return
        fields={f.role:f.path for f in record.files};config=AssistantConfig(fields['runtime'],fields['model'],threads=2)
        self.clear_ai_suggestion()
        try:
            gate=self._get_review_gate()
            provenance=tuple((f.role+'_sha256',f.sha256) for f in record.files if f.role in ('runtime','model'))+(('prompt_version',PROMPT_VERSION),)
            request=gate.begin(caption_ids=(caption.id,),clip_ids=(),adapter='local-proofreader',provenance=provenance)
        except Exception as exc:
            self.ai_warning.setText(tr('Proposal rejected: {error}',error=_review_error(exc)));return
        revision=self.revision;editor=self.editor;generation=self.ai_generation
        self.ai_review_request=request;self.ai_review_editor=editor
        # The operation receives only text/config, never Editor or the gate.
        source_text=json.loads(request.payload_json)['captions'][0]['text']
        def operation(cancel,progress):verify_registered(record,cancel);return suggest_caption(source_text,config,cancel=cancel,progress=progress)
        def success(result):
            if (self.editor is not editor or self.ai_generation!=generation or self.ai_review_request is not request
                    or self.revision!=revision or self.ai_caption_choice.currentData()!=caption.id
                    or self.ai_records.get('subtitle-assistant') is not record):
                self.ai_warning.setText(tr('Project/selection changed; suggestion discarded.'));return
            try:
                actual=getattr(result,'provenance',None)
                if any(getattr(actual,key,None)!=value for key,value in request.provenance):
                    raise ValueError('Local model identity changed; generate a new suggestion')
                raw=json.dumps({'schema_version':1,'commands':[{'op':'caption.replace_text','target_id':caption.id,'text':result.suggested_text}]},ensure_ascii=False)
                proposal=gate.prepare(request,raw)
                gate.check_current(proposal,caption_ids=(caption.id,),clip_ids=())
            except Exception as exc:
                self.clear_ai_suggestion();self.ai_warning.setText(tr('Proposal rejected: {error}',error=_review_error(exc)));return
            self.ai_pending=(revision,caption,result);self.ai_review_proposal=proposal
            self._ai_pending_identity=self.ai_pending;self._ai_pending_editor=editor
            self._ai_manual_tuple=self.ai_pending;self._ai_loading=True
            self.ai_original.setPlainText(caption.text);self.ai_proposed.setPlainText(result.suggested_text)
            self._ai_loading=False;self.refresh_ai_diff()
            self.ai_warning.setText(tr('Review meaning and facts before applying. {warnings}', warnings=_translated_warnings(result.warnings)))
            if hasattr(result,'provenance'):self.ai_warning.setToolTip(json.dumps(asdict(result.provenance),ensure_ascii=False,indent=2))
            self.update_ai_controls()
        self.start_job(tr('Generating a local subtitle suggestion…'),operation,success,'assistant')
    def apply_ai_suggestion(self):
        proposal=self.ai_review_proposal
        if proposal is None:return
        try:
            self._check_ai_current(proposal)
            message=tr('Replace only this subtitle’s text? Its ID, timing and language stay unchanged.')+'\n\n'+self.ai_diff.toPlainText()
            if QMessageBox.question(self,tr('Apply reviewed subtitle text?'),message,QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return
            self._check_ai_current(proposal)
            approval=self.review_gate.approve(proposal)
            receipt=self.review_gate.apply(proposal,approval,caption_ids=(self.ai_pending[1].id,),clip_ids=())
            self.clear_ai_suggestion()
            if receipt.changed:self.changed()
            self.ai_warning.setText(tr('Reviewed text applied. Undo restores the original subtitle.') if receipt.changed else tr('No change was needed. Project and undo history are unchanged.'))
        except Exception as exc:
            self.clear_ai_suggestion();self.ai_warning.setText(tr('Proposal rejected: {error}',error=_review_error(exc)))
    def build_semantic_index(self):
        if self.semantic_job:return
        from .semantic_search import SearchConfig,SemanticIndex
        record=self.ai_records.get('semantic-search')
        if record is None:return
        fields={f.role:f.path for f in record.files};config=SearchConfig(fields['model'],fields['tokenizer'],threads=2)
        captions=copy.deepcopy(self.project.captions);revision=self.revision
        def operation(cancel,progress):verify_registered(record,cancel);return SemanticIndex.build(captions,config,cancel=cancel,progress=progress)
        def success(index):
            if revision!=self.revision or self.ai_records.get('semantic-search') is not record or not index.matches(self.project.captions):self.ai_search_status.setText(tr('Subtitles changed during indexing. Rebuild.'));return
            self.search_index=index;self.ai_results.clear();self.ai_search_status.setText(tr('Indexed {count} saved subtitles locally. {truncated} long captions use only their first 128 model tokens.', count=len(captions), truncated=index.provenance.truncated_captions));self.update_ai_controls()
        self.start_job(tr('Building local semantic index…'),operation,success,'semantic')
    def search_subtitles(self):
        if self.semantic_job or self.search_index is None:return
        index=self.search_index;query=self.ai_query.text().strip();revision=self.revision
        if not query:return
        if not index.matches(self.project.captions):self.refresh_ai();return
        def operation(cancel,progress):return index.search(query,limit=5,cancel=cancel,progress=progress)
        def success(results):
            if revision!=self.revision or self.search_index is not index or query!=self.ai_query.text().strip() or not index.matches(self.project.captions):return
            self.ai_results.clear()
            for r in results:
                item=QListWidgetItem(tr('f{start}–{end} · similarity {score:.3f}\n{text}', start=r.start, end=r.start+r.duration, score=r.score, text=r.text));item.setData(Qt.ItemDataRole.UserRole,r);self.ai_results.addItem(item)
            self.ai_search_status.setText(tr('Similarity is not confidence. {count} long captions were truncated at 128 model tokens. Double-click to jump.', count=index.provenance.truncated_captions))
        self.start_job(tr('Searching subtitles locally…'),operation,success,'semantic')
    def jump_to_search_result(self,item):
        if item is None or self.search_index is None:return
        if not self.search_index.matches(self.project.captions):self.refresh_ai();return
        result=item.data(Qt.ItemDataRole.UserRole)
        current=next((c for c in self.project.captions if c.id==result.id),None)
        if current is None or (current.text,current.start,current.duration)!=(result.text,result.start,result.duration):return
        self.select_caption(current.id);self.seek_frame(current.start)


def _translated_warnings(warnings):
    """Keep nested translation metadata without altering model-generated content."""
    if not warnings:
        return ''
    result = tr(warnings[-1])
    for warning in reversed(warnings[:-1]):
        result = tr('{first}; {rest}', first=tr(warning), rest=result)
    return result

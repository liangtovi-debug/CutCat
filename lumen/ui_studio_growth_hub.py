"""Studio Growth & Creator Ecosystem Hub (Alan Strategy Plan Full Implementation).

5-tab unified studio dialog:
  1. Programmable Templates & User Preset Library (10 commercial-safe templates + save custom)
  2. BYOK Generative AI Media Studio (Voiceover & B-Roll -> auto-import & drop on timeline, explicit Cloud badge)
  3. Zero-Cloud Mobile LAN Media Drop (real scannable QR code + 6-digit PIN + live Wi-Fi inbox)
  4. Platform Publishing Presets & Bilingual Subtitle Assistant (1-click copy kit & dual-line captions)
  5. One-Click MCP 34-Tool Integration Hub (copy JSON config for open AI clients + Claude block proof)
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .generative_byok import generate_broll_image, generate_voiceover_audio
from .i18n import get_locale, tr
from .lan_mobile_ingest import LanDropServer, qr_matrix_to_qimage
from .media import probe
from .programmable_templates import (
    apply_programmable_template,
    list_all_templates,
    save_custom_template_from_project,
)
from .publish_presets import (
    PLATFORM_PUBLISH_PRESETS,
    apply_bilingual_subtitles,
    build_publish_copy_kit,
)


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


class StudioGrowthHubDialog(QDialog):
    """Unified 5-tab Studio Ecosystem Hub (Templates / BYOK Gen-AI / LAN QR Drop / Publish / MCP)."""

    def __init__(self, window, *, initial_tab: int = 0, parent=None):
        super().__init__(parent or window)
        self._window = window
        self._lan_server: LanDropServer | None = None
        self._lan_imported: set[str] = set()
        self.setWindowTitle('剪辑猫创作生态中心（可编程模板 · BYOK 生成 · 手机传素材 · 发布 · MCP）' if _is_zh() else tr('CutCat Creator Ecosystem Hub'))
        self.resize(900, 620)
        self.setStyleSheet(
            'QDialog { background: #100F1B; color: #EFEDFB; }'
            'QLabel { color: #EFEDFB; }'
            'QFrame#hubCard { background: #18162B; border: 1px solid #2F2B4D; border-radius: 10px; }'
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_templates_tab(), '🎬 可编程模板库' if _is_zh() else tr('Templates'))
        self.tabs.addTab(self._build_genai_tab(), '✨ BYOK 生成素材' if _is_zh() else tr('BYOK Gen-AI'))
        self.tabs.addTab(self._build_lan_tab(), '📱 手机扫码传素材' if _is_zh() else tr('Mobile LAN Drop'))
        self.tabs.addTab(self._build_publish_tab(), '🚀 发布与双语字幕' if _is_zh() else tr('Publish & Bilingual'))
        self.tabs.addTab(self._build_mcp_tab(), '🔌 MCP 一键接入' if _is_zh() else tr('MCP Hub'))
        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, int(initial_tab))))
        root.addWidget(self.tabs, 1)

        self.status_bar_lbl = QLabel('所有操作均遵循本地优先与单步 Ctrl+Z 撤销原则。' if _is_zh() else tr('All edits are local-first and atomically undoable (1 Undo).'))
        self.status_bar_lbl.setStyleSheet('color: #A79FD0; font-size: 9pt;')
        root.addWidget(self.status_bar_lbl)

        self._lan_poll = QTimer(self)
        self._lan_poll.setInterval(800)
        self._lan_poll.timeout.connect(self._poll_lan_inbox)

    # --- Tab 1: Programmable Templates ---
    def _build_templates_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)
        lay.addWidget(QLabel('内置 10 套 100% 可商用参数化模板（支持 AI Agent / MCP 直接调用）与用户自定义预设：'))

        self.tpl_list = QListWidget()
        self._reload_templates()
        lay.addWidget(self.tpl_list, 1)

        row = QHBoxLayout()
        apply_btn = QPushButton('⚡ 一键应用选中模板到当前工程（单步撤销）')
        apply_btn.clicked.connect(self._apply_selected_template)
        row.addWidget(apply_btn)

        self.custom_tpl_name = QLineEdit()
        self.custom_tpl_name.setPlaceholderText('输入新模板名称（保存当前画布/调色/动效为我的模板）…')
        row.addWidget(self.custom_tpl_name, 1)

        save_btn = QPushButton('💾 保存为我的模板')
        save_btn.clicked.connect(self._save_custom_template)
        row.addWidget(save_btn)
        lay.addLayout(row)
        return w

    def _reload_templates(self) -> None:
        self.tpl_list.clear()
        self._templates = list_all_templates()
        for t in self._templates:
            tag = '[自定义]' if t.is_custom else '[官方可商用]'
            self.tpl_list.addItem(f'{tag} {t.name_zh} ({t.width}×{t.height}) — {t.description_zh}')
        if self._templates:
            self.tpl_list.setCurrentRow(0)

    def _apply_selected_template(self) -> None:
        row = self.tpl_list.currentRow()
        if not 0 <= row < len(self._templates):
            return
        tpl = self._templates[row]
        res = apply_programmable_template(self._window.editor, tpl.id)
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.status_bar_lbl.setText(f'✅ 已应用模板「{tpl.name_zh}」（画布 {res["width"]}×{res["height"]}，同步更新 {res["clips_updated"]} 个片段，单步撤销）。')

    def _save_custom_template(self) -> None:
        name = self.custom_tpl_name.text().strip() or '我的专属风格模板'
        tpl = save_custom_template_from_project(self._window.project, name)
        self.custom_tpl_name.clear()
        self._reload_templates()
        self.status_bar_lbl.setText(f'💾 已保存自定义模板「{tpl.name_zh}」至本地预设库（MCP ID: {tpl.id}）。')

    # --- Tab 2: BYOK Generative AI Media Studio ---
    def _build_genai_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        self.cloud_cb = QCheckBox('☁️ 启用云端 BYOK 生成（显式云端调用，需填入开放 API 端点与自带 Key；不勾选则 100% 本机离线生成，绝不上传隐私）')
        self.cloud_cb.setChecked(False)
        lay.addWidget(self.cloud_cb)

        cfg_row = QHBoxLayout()
        self.gen_endpoint = QLineEdit()
        self.gen_endpoint.setPlaceholderText('开放 API 端点（如 https://holydreamshome.com/v1，主动拒绝 Claude/Anthropic）')
        self.gen_key = QLineEdit()
        self.gen_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.gen_key.setPlaceholderText('自带 API Key（仅内存使用，绝不落盘或外泄）')
        cfg_row.addWidget(self.gen_endpoint, 2)
        cfg_row.addWidget(self.gen_key, 2)
        lay.addLayout(cfg_row)

        # Voiceover generator
        v_card = QFrame(); v_card.setObjectName('hubCard')
        vl = QVBoxLayout(v_card)
        vl.addWidget(QLabel('<b>🎙️ 生成 AI 配音旁白并直接落入音轨</b>'))
        self.vo_text = QLineEdit('欢迎来到剪辑猫 Studio，本地极速剪辑从此开启！')
        vl.addWidget(self.vo_text)
        vo_btn = QPushButton('生成配音并加入时间线音轨（单步撤销）')
        vo_btn.clicked.connect(self._run_gen_voiceover)
        vl.addWidget(vo_btn)
        lay.addWidget(v_card)

        # B-roll image generator
        i_card = QFrame(); i_card.setObjectName('hubCard')
        il = QVBoxLayout(i_card)
        il.addWidget(QLabel('<b>🖼️ 生成场景 B-Roll / 电影标题卡并直接入轨</b>'))
        self.img_prompt = QLineEdit('赛博紫光电影工作室 · 4K 开场片头')
        il.addWidget(self.img_prompt)
        img_btn = QPushButton('生成画面并加入时间线视频轨（单步撤销）')
        img_btn.clicked.connect(self._run_gen_image)
        il.addWidget(img_btn)
        lay.addWidget(i_card)
        lay.addStretch(1)
        return w

    def _gen_out_dir(self) -> Path:
        d = Path.home() / '.cutcat' / 'generated_media'
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _run_gen_voiceover(self) -> None:
        import time
        out = self._gen_out_dir() / f'voiceover_{int(time.time())}.wav'
        try:
            res = generate_voiceover_audio(
                self.vo_text.text(), out,
                use_cloud_byok=self.cloud_cb.isChecked(),
                endpoint=self.gen_endpoint.text(),
                api_key=self.gen_key.text(),
            )
            media = probe(res.output_path)
            self._window.editor.add_media(media)
            a_track = self._window.project.audio_tracks[0]
            start_f = int(getattr(self._window.timeline, 'playhead', 0))
            self._window.editor.add_clip(media.id, a_track, start_f)
            if hasattr(self._window, 'refresh'):
                self._window.refresh()
            self.status_bar_lbl.setText(f'✅ {res.summary}（已自动导入并插入音轨 A1）。')
        except Exception as exc:
            self.status_bar_lbl.setText(f'❌ 生成失败：{exc}')

    def _run_gen_image(self) -> None:
        import time
        out = self._gen_out_dir() / f'broll_{int(time.time())}.png'
        try:
            res = generate_broll_image(
                self.img_prompt.text(), out,
                width=self._window.project.width,
                height=self._window.project.height,
                use_cloud_byok=self.cloud_cb.isChecked(),
                endpoint=self.gen_endpoint.text(),
                api_key=self.gen_key.text(),
            )
            media = probe(res.output_path)
            self._window.editor.add_media(media)
            v_track = self._window.project.video_tracks[0]
            start_f = int(getattr(self._window.timeline, 'playhead', 0))
            self._window.editor.add_clip(media.id, v_track, start_f)
            if hasattr(self._window, 'refresh'):
                self._window.refresh()
            self.status_bar_lbl.setText(f'✅ {res.summary}（已自动导入并插入轨道 V1）。')
        except Exception as exc:
            self.status_bar_lbl.setText(f'❌ 生成失败：{exc}')

    # --- Tab 3: Mobile LAN QR Drop ---
    def _build_lan_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setSpacing(14)

        left = QVBoxLayout()
        self.qr_lbl = QLabel('点击「启动局域网接收服务」生成可扫描二维码')
        self.qr_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.qr_lbl.setFixedSize(250, 250)
        self.qr_lbl.setStyleSheet('background: #18162B; border: 1px solid #353055; border-radius: 10px;')
        left.addWidget(self.qr_lbl)

        self.lan_url_lbl = QLabel('状态：未启动（纯本地 Wi-Fi，零云端）')
        self.lan_url_lbl.setWordWrap(True)
        self.lan_url_lbl.setStyleSheet('color: #C4B5FD; font-size: 9pt;')
        left.addWidget(self.lan_url_lbl)

        self.lan_toggle_btn = QPushButton('📡 启动局域网扫码接收服务')
        self.lan_toggle_btn.clicked.connect(self._toggle_lan_server)
        left.addWidget(self.lan_toggle_btn)
        left.addStretch(1)
        lay.addLayout(left)

        right = QVBoxLayout()
        right.addWidget(QLabel('<b>已接收的手机素材（自动无损导入素材库）：</b>'))
        self.lan_files_list = QListWidget()
        right.addWidget(self.lan_files_list, 1)
        lay.addLayout(right, 1)
        return w

    def _toggle_lan_server(self) -> None:
        if self._lan_server is not None and self._lan_server.is_running:
            self._lan_poll.stop()
            self._lan_server.stop()
            self._lan_server = None
            self.lan_toggle_btn.setText('📡 启动局域网扫码接收服务')
            self.lan_url_lbl.setText('状态：已停止')
            return
        inbox = Path.home() / '.cutcat' / 'lan_inbox'
        self._lan_server = LanDropServer(inbox_dir=inbox)
        url = self._lan_server.start()
        qimg = qr_matrix_to_qimage(url, scale=6, border=3)
        self.qr_lbl.setPixmap(QPixmap.fromImage(qimg).scaled(236, 236, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation))
        self.lan_url_lbl.setText(f'手机连同一 Wi-Fi 扫码或访问：\n{url}\n安全 PIN：{self._lan_server.pin}')
        self.lan_toggle_btn.setText('⏹ 停止局域网接收服务')
        self._lan_poll.start()

    def _poll_lan_inbox(self) -> None:
        if self._lan_server is None:
            return
        for p in list(self._lan_server.received_files):
            key = str(p)
            if key in self._lan_imported:
                continue
            self._lan_imported.add(key)
            self.lan_files_list.addItem(f'✅ {p.name} ({p.stat().st_size / (1024*1024):.2f} MB)')
            try:
                media = probe(p)
                self._window.editor.add_media(media)
                if hasattr(self._window, 'refresh'):
                    self._window.refresh()
                self.status_bar_lbl.setText(f'📱 手机素材 {p.name} 已自动无损导入素材库！')
            except Exception:
                pass

    # --- Tab 4: Publish Presets & Bilingual Captions ---
    def _build_publish_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.pub_combo = QComboBox()
        for p in PLATFORM_PUBLISH_PRESETS:
            self.pub_combo.addItem(p.name_zh, p.key)
        self.pub_combo.currentIndexChanged.connect(self._refresh_pub_copy)
        top.addWidget(self.pub_combo, 1)

        apply_spec_btn = QPushButton('套用平台画布与安全区')
        apply_spec_btn.clicked.connect(self._apply_pub_spec)
        top.addWidget(apply_spec_btn)

        bilingual_btn = QPushButton('🌐 一键生成双语字幕（单步撤销）')
        bilingual_btn.clicked.connect(self._run_bilingual)
        top.addWidget(bilingual_btn)
        lay.addLayout(top)

        self.pub_preview = QPlainTextEdit()
        self._refresh_pub_copy()
        lay.addWidget(self.pub_preview, 1)

        copy_btn = QPushButton('📋 一键复制标题 / 章节时间戳 / 热门标签到剪贴板')
        copy_btn.clicked.connect(self._copy_pub_text)
        lay.addWidget(copy_btn)
        return w

    def _refresh_pub_copy(self) -> None:
        key = str(self.pub_combo.currentData() or PLATFORM_PUBLISH_PRESETS[0].key)
        self.pub_preview.setPlainText(build_publish_copy_kit(self._window.project, key))

    def _apply_pub_spec(self) -> None:
        key = str(self.pub_combo.currentData() or '')
        preset = next((p for p in PLATFORM_PUBLISH_PRESETS if p.key == key), None)
        if preset is None:
            return
        self._window.editor.set_canvas_size(preset.width, preset.height)
        if hasattr(self._window, 'set_monitor_framing_guide'):
            self._window.set_monitor_framing_guide(preset.safe_guide)
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.status_bar_lbl.setText(f'✅ 已切换为「{preset.name_zh}」规范（{preset.width}×{preset.height}）。')

    def _run_bilingual(self) -> None:
        cnt = apply_bilingual_subtitles(self._window.editor)
        if hasattr(self._window, 'refresh'):
            self._window.refresh()
        self.status_bar_lbl.setText(f'🌐 已将 {cnt} 条字幕升级为双语双行格式（单步撤销）。')

    def _copy_pub_text(self) -> None:
        QApplication.clipboard().setText(self.pub_preview.toPlainText())
        self.status_bar_lbl.setText('📋 发布文案、章节与标签已复制到系统剪贴板！')

    # --- Tab 5: One-Click MCP 34-Tool Integration Hub ---
    def _build_mcp_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)
        lay.addWidget(QLabel('<b>🔌 CutCat 剪辑猫 34 工具标准 MCP 本地服务端（一键接入开放 AI Agent 客户端）</b>'))
        lay.addWidget(QLabel('支持 Antigravity、Cursor、Continue 及任意开放 JSON-RPC 2.0 MCP 客户端（自动执行抵制 Claude/Anthropic 拦截策略）。'))

        cfg_json = json.dumps({
            'mcpServers': {
                'cutcat': {
                    'url': 'http://127.0.0.1:18765/mcp',
                    'transport': 'http',
                },
            },
        }, indent=2, ensure_ascii=False)
        self.mcp_cfg_box = QPlainTextEdit(cfg_json)
        self.mcp_cfg_box.setReadOnly(True)
        lay.addWidget(self.mcp_cfg_box, 1)

        btn_row = QHBoxLayout()
        cp_http = QPushButton('📋 一键复制 HTTP MCP 配置（推荐 · 实时驱动当前界面）')
        cp_http.clicked.connect(lambda: (QApplication.clipboard().setText(self.mcp_cfg_box.toPlainText()), self.status_bar_lbl.setText('📋 HTTP MCP 配置已复制！')))
        btn_row.addWidget(cp_http)

        stdio_cmd = 'python -m lumen.mcp_server --project path/to/your_project.lumen'
        cp_stdio = QPushButton('📋 复制无界面 stdio 命令行接入指令')
        cp_stdio.clicked.connect(lambda: (QApplication.clipboard().setText(stdio_cmd), self.status_bar_lbl.setText('📋 stdio MCP 启动命令已复制！')))
        btn_row.addWidget(cp_stdio)
        lay.addLayout(btn_row)
        return w

    def closeEvent(self, event) -> None:
        self._lan_poll.stop()
        if self._lan_server is not None:
            self._lan_server.stop()
            self._lan_server = None
        super().closeEvent(event)

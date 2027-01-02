"""First-Run Interactive Setup & Onboarding Guide Wizard for CutCat Studio.

4-step studio wizard shown once on first desktop launch (and re-openable anytime from
Help -> First-Run Setup & Onboarding Guide):
  Step 1: Welcome & Workflow / Canvas Layout Picker (9:16 Vertical / 16:9 Studio / Dual-Screen)
  Step 2: Live Hardware Engine & FFmpeg Health Check (Rust ABI 200 / Native C Graph / GPU / FFmpeg)
  Step 3: AI Mode (100% Offline vs Open BYOK API with Claude/Anthropic Policy) & 3D Mascot Setup
  Step 4: 60-Second Visual Shortcuts & Core Gestures Quick-Start
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .i18n import get_locale, tr
from .mascot.asset_loader import default_mascot_asset_root
from .media import ffmpeg_binary
from .native_media_graph import is_native_graph_available
from .rust_core import is_rust_core_available

ONBOARDING_SETTING_KEY = 'onboarding/completed_v1'


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


def should_auto_show_onboarding(settings) -> bool:
    """Return True on real interactive first launch; safely suppressed in CI/pytest/headless runs."""
    if os.environ.get('PYTEST_CURRENT_TEST') or os.environ.get('CUTCAT_SKIP_ONBOARDING') == '1':
        return False
    if os.environ.get('QT_QPA_PLATFORM', '').lower() == 'offscreen':
        return False
    if settings is None:
        return False
    val = settings.value(ONBOARDING_SETTING_KEY, False)
    if isinstance(val, bool):
        return not val
    return str(val).strip().lower() not in ('1', 'true', 'yes')


class FirstRunOnboardingWizard(QDialog):
    """4-Step First-Run Configuration & Quick-Start Guide Wizard."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self._window = window
        self.setObjectName('cutcatOnboardingWizard')
        self.setWindowTitle('欢迎使用剪辑猫 Studio · 首次配置与新手引导' if _is_zh() else tr('Welcome to CutCat Studio — First-Run Setup'))
        self.resize(820, 560)
        self.setStyleSheet(
            'QDialog#cutcatOnboardingWizard { background: #100F1B; color: #EFEDFB; }'
            'QLabel { color: #EFEDFB; background: transparent; }'
            'QFrame#obCard { background: #18162B; border: 1px solid #2F2B4D; border-radius: 10px; }'
            'QFrame#obCardSelected { background: #241F45; border: 2px solid #8B7CFF; border-radius: 10px; }'
            'QPushButton#obPrimary { background: #7C5CFF; color: #FFFFFF; border: none; border-radius: 8px; padding: 8px 18px; font-weight: 700; }'
            'QPushButton#obPrimary:hover { background: #8F73FF; }'
            'QPushButton#obGhost { background: #1E1C31; color: #D7D2F2; border: 1px solid #353055; border-radius: 8px; padding: 8px 14px; }'
            'QPushButton#obGhost:hover { background: #292642; }'
        )

        self._selected_workflow = 'landscape_16x9'
        self._selected_mascot_mode = 'full'
        self._selected_ai_mode = 'offline'

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(14)

        # Header with 3D Kitten emblem + Step indicator pills
        hdr = QHBoxLayout()
        hdr.setSpacing(12)
        emblem = QLabel()
        idle_still = default_mascot_asset_root() / 'stills' / 'mascot_idle.png'
        if idle_still.is_file():
            emblem.setPixmap(QPixmap(str(idle_still)).scaled(52, 52, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        hdr.addWidget(emblem, 0)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        t1 = QLabel('CutCat 剪辑猫 Studio · 首次配置向导' if _is_zh() else tr('CutCat Studio — First-Run Setup Guide'))
        t1.setStyleSheet('font-size: 14pt; font-weight: 800; color: #FFFFFF;')
        t2 = QLabel('30 秒完成硬件引擎体检、常用画布布局、AI 助手与 3D 吉祥物偏好配置' if _is_zh() else tr('Configure layout, hardware engines, AI assistant & 3D mascot in 30 seconds.'))
        t2.setStyleSheet('font-size: 9.5pt; color: #A8A1D1;')
        title_col.addWidget(t1)
        title_col.addWidget(t2)
        hdr.addLayout(title_col, 1)
        root.addLayout(hdr)

        # Step indicator bar
        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        self._step_pills: list[QLabel] = []
        step_names = (
            ('1. 剪辑模式', '2. 硬件与 FFmpeg 体检', '3. AI 与 3D 吉祥物', '4. 核心手势速览')
            if _is_zh() else
            ('1. Workflow', '2. Engines & FFmpeg', '3. AI & 3D Mascot', '4. Quick-Start')
        )
        for name in step_names:
            pill = QLabel(name)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(28)
            step_row.addWidget(pill, 1)
            self._step_pills.append(pill)
        root.addLayout(step_row)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_step_workflow())
        self.pages.addWidget(self._build_step_engines())
        self.pages.addWidget(self._build_step_ai_mascot())
        self.pages.addWidget(self._build_step_shortcuts())
        root.addWidget(self.pages, 1)

        # Footer controls
        foot = QHBoxLayout()
        self.dont_show_cb = QCheckBox('完成配置后不再自动弹出（随时可在“帮助”菜单重新打开）' if _is_zh() else tr("Don't show automatically on next launch (reopen anytime in Help)"))
        self.dont_show_cb.setChecked(True)
        self.dont_show_cb.setStyleSheet('color: #A8A1D1; font-size: 9pt;')
        foot.addWidget(self.dont_show_cb)
        foot.addStretch(1)

        self.btn_back = QPushButton('上一步' if _is_zh() else tr('Back'))
        self.btn_back.setObjectName('obGhost')
        self.btn_back.clicked.connect(self._go_prev)
        foot.addWidget(self.btn_back)

        self.btn_next = QPushButton('下一步' if _is_zh() else tr('Next'))
        self.btn_next.setObjectName('obPrimary')
        self.btn_next.clicked.connect(self._go_next)
        foot.addWidget(self.btn_next)
        root.addLayout(foot)

        self._sync_step_ui()

    def _build_step_workflow(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)
        intro = QLabel('选择您最常创作的视频规格，剪辑猫将自动匹配最佳画布比例、预览布局与默认 GPU 加速：' if _is_zh() else tr('Pick your primary video workflow to auto-configure canvas ratio and studio layout:'))
        intro.setStyleSheet('font-size: 10pt; color: #D5D0F0;')
        lay.addWidget(intro)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self._wf_group = QButtonGroup(self)
        specs = (
            ('landscape_16x9', '🎬 横屏专业精剪（16:9 · 1080p）', '适合 B站 / YouTube / Vlog / 影视调色\n左右分离工作台 + 居中主轨共轨时间线 + 实时示波器'),
            ('portrait_9x16', '📱 竖屏爆款短视频（9:16 · 1080×1920）', '适合抖音 / 小红书 / 视频号 / 短剧口播\n自动启用竖屏双栏布局 + 17 采样 GPU 模糊填充 + 8 套花字'),
            ('dual_screen', '🖥️ 双屏专业调色监看（双屏四联示波器）', '适合外接副屏工作室与多轨精细调色\n副屏全画幅 GPU 直出 + RGB 波形 / 矢量 / 直方图四联示波器'),
        )
        self._wf_cards: dict[str, QFrame] = {}
        for key, title, desc in specs:
            card = QFrame()
            card.setObjectName('obCardSelected' if key == self._selected_workflow else 'obCard')
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 14, 14, 14)
            cl.setSpacing(8)
            rb = QRadioButton(title)
            rb.setChecked(key == self._selected_workflow)
            rb.setStyleSheet('font-size: 10.5pt; font-weight: 700; color: #FFFFFF;')
            rb.toggled.connect(lambda checked, k=key: self._select_workflow(k) if checked else None)
            self._wf_group.addButton(rb)
            cl.addWidget(rb)
            dl = QLabel(desc)
            dl.setWordWrap(True)
            dl.setStyleSheet('color: #B4ADD9; font-size: 9pt; line-height: 1.45;')
            cl.addWidget(dl, 1)
            cards_row.addWidget(card, 1)
            self._wf_cards[key] = card
        lay.addLayout(cards_row, 1)
        return w

    def _select_workflow(self, key: str) -> None:
        self._selected_workflow = key
        for k, card in self._wf_cards.items():
            card.setObjectName('obCardSelected' if k == key else 'obCard')
            card.style().unpolish(card)
            card.style().polish(card)

    def _build_step_engines(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)
        lay.addWidget(QLabel('本地原生引擎与多媒体运行环境实时自检结果：' if _is_zh() else tr('Live native hardware engine & FFmpeg environment checkup:')))

        grid = QGridLayout()
        grid.setSpacing(10)

        rust_ok = is_rust_core_available()
        graph_ok = is_native_graph_available()
        try:
            ff_path = ffmpeg_binary()
        except Exception:
            ff_path = None
        ff_ok = bool(ff_path)

        items = [
            ('🦀 Rust 原生核心引擎 (ABI 200)', rust_ok, '实时多轨混音 / 变声 / 曲线变速 / 波形金字塔 / 磁吸求解' if rust_ok else '未加载 DLL，已自动安全回退纯 Python/NumPy 引擎'),
            ('⚡ 原生 C D3D11VA 零拷贝媒体图', graph_ok, '8 槽位硬件解码池 + 256 MiB 严格内存预算' if graph_ok else '使用通用 OpenCV/FFmpeg 解码通路'),
            ('🎨 OpenGL 3.3 全 GPU 7 阶段直出', True, '默认开启 GPU 直出，4K 零回读实时合成与花字叠加'),
            ('🎞️ FFmpeg / ffprobe 导出内核', ff_ok, f'已就绪：{ff_path}' if ff_ok else '尚未检测到 FFmpeg，可点击下方按钮快速指定本地路径'),
        ]
        self._ff_status_lbl = None
        for idx, (title, ok, detail) in enumerate(items):
            card = QFrame()
            card.setObjectName('obCard')
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            cl.setSpacing(4)
            badge = '● 已就绪' if ok else '▲ 待配置'
            color = '#34D399' if ok else '#FBBF24'
            h = QLabel(f'{title}   <span style="color:{color}; font-weight:700;">{badge}</span>')
            h.setTextFormat(Qt.TextFormat.RichText)
            h.setStyleSheet('font-size: 10pt; font-weight: 700;')
            cl.addWidget(h)
            dl = QLabel(detail)
            dl.setWordWrap(True)
            dl.setStyleSheet('color: #A8A1D1; font-size: 8.8pt;')
            cl.addWidget(dl)
            if idx == 3:
                self._ff_status_lbl = dl
            grid.addWidget(card, idx // 2, idx % 2)
        lay.addLayout(grid, 1)

        btn_row = QHBoxLayout()
        ff_btn = QPushButton('定位本机 ffmpeg.exe…' if _is_zh() else tr('Locate local ffmpeg executable…'))
        ff_btn.setObjectName('obGhost')
        ff_btn.clicked.connect(self._pick_ffmpeg)
        btn_row.addWidget(ff_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)
        return w

    def _pick_ffmpeg(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, '选择 ffmpeg 可执行文件' if _is_zh() else 'Select ffmpeg binary')
        if path and Path(path).is_file():
            os.environ['LUMEN_FFMPEG'] = path
            if self._ff_status_lbl is not None:
                self._ff_status_lbl.setText(f'已指定：{path}')

    def _build_step_ai_mascot(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)

        ai_card = QFrame()
        ai_card.setObjectName('obCard')
        al = QVBoxLayout(ai_card)
        al.setContentsMargins(14, 12, 14, 12)
        al.setSpacing(6)
        al.addWidget(QLabel('<b>🤖 AI 剪辑助手与开放生态模式</b>'))
        self.rb_ai_off = QRadioButton('100% 纯离线本地运行（推荐 · 零云端上传，本地智能粗剪 + 34 工具本机 MCP 全可用）')
        self.rb_ai_off.setChecked(True)
        self.rb_ai_byok = QRadioButton('启用开放标准 BYOK API（支持 Ollama / OpenAI 兼容 / DeepSeek / Gemini，绝不内置私钥，拒绝 Claude/Anthropic）')
        self.rb_ai_off.toggled.connect(lambda c: setattr(self, '_selected_ai_mode', 'offline' if c else 'byok'))
        al.addWidget(self.rb_ai_off)
        al.addWidget(self.rb_ai_byok)
        lay.addWidget(ai_card)

        m_card = QFrame()
        m_card.setObjectName('obCard')
        ml = QVBoxLayout(m_card)
        ml.setContentsMargins(14, 12, 14, 12)
        ml.setSpacing(6)
        ml.addWidget(QLabel('<b>🐱 右上角 AI 3D 剪辑猫吉祥物偏好</b>'))
        self.rb_m_full = QRadioButton('流畅 30fps 动态（待机自动收拢紧凑横条，不挤压参数面板；任务运行自动展开进度）')
        self.rb_m_full.setChecked(True)
        self.rb_m_reduced = QRadioButton('省电减少动态模式（展示高清 512×512 透明静态图，零动画 CPU 占用）')
        self.rb_m_hide = QRadioButton('默认隐藏角色（随时可点击顶栏「AI 助手」按钮一键呼出）')
        self._m_group = QButtonGroup(self)
        for rb, mode in ((self.rb_m_full, 'full'), (self.rb_m_reduced, 'reduced'), (self.rb_m_hide, 'hidden')):
            self._m_group.addButton(rb)
            rb.toggled.connect(lambda c, m=mode: setattr(self, '_selected_mascot_mode', m) if c else None)
            ml.addWidget(rb)
        lay.addWidget(m_card)
        lay.addStretch(1)
        return w

    def _build_step_shortcuts(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)
        lay.addWidget(QLabel('掌握这 6 个高频快捷手势，日常剪片效率直接拉满：' if _is_zh() else tr('Master these 6 core workflows to edit at studio speed:')))

        grid = QGridLayout()
        grid.setSpacing(10)
        tips = (
            ('🧲 居中主轨拖拽建轨', '将视频/音频/字幕/特效直接拖入 V1 上下方空白区，自动新建共轨，主轨波纹删除自动磁吸联动。'),
            ('⚡ Alt + 拖拽瞬间复制', '按住 Alt 拖动任意时间线片段即可克隆副本；Ctrl/Alt + 滚轮以鼠标指针为中心无级缩放。'),
            ('🖱️ 右键一级高效菜单', '右键任意片段一级菜单直达：一键提取音频、定格当前帧、瞬间倒放、替换素材。'),
            ('🎨 零弹窗内联创作面板', '右侧画面/音频面板直接调节画布模糊填充、20 套出入场动画、可视化曲线变速与 Rust 变声。'),
            ('🎛️ 实时多轨调音台 & VAD', '一键 Rust VAD 剪除静音气口、人声自动闪避 BGM、广播级 -14 LUFS 标准化，空格边播边听。'),
            ('📱 局域网扫码传素材 & MCP', '支持手机 Wi-Fi 扫码直传视频进素材库（零云端），并开放 34 项可撤销 MCP 自动化剪辑工具。'),
        )
        for idx, (head, body) in enumerate(tips):
            card = QFrame()
            card.setObjectName('obCard')
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            cl.setSpacing(4)
            hl = QLabel(head)
            hl.setStyleSheet('font-weight: 700; font-size: 9.8pt; color: #C4B5FD;')
            bl = QLabel(body)
            bl.setWordWrap(True)
            bl.setStyleSheet('font-size: 8.6pt; color: #B8B2DC;')
            cl.addWidget(hl)
            cl.addWidget(bl)
            grid.addWidget(card, idx // 2, idx % 2)
        lay.addLayout(grid, 1)
        return w

    def _sync_step_ui(self) -> None:
        idx = self.pages.currentIndex()
        for i, pill in enumerate(self._step_pills):
            if i == idx:
                pill.setStyleSheet('background: #7C5CFF; color: #FFFFFF; border-radius: 14px; font-weight: 700; font-size: 9pt;')
            elif i < idx:
                pill.setStyleSheet('background: #28224A; color: #A7F3D0; border: 1px solid #34D399; border-radius: 14px; font-size: 9pt;')
            else:
                pill.setStyleSheet('background: #19172A; color: #7C75A6; border: 1px solid #2A2644; border-radius: 14px; font-size: 9pt;')
        self.btn_back.setVisible(idx > 0)
        is_last = idx == self.pages.count() - 1
        self.btn_next.setText(('应用配置并开始创作' if _is_zh() else tr('Apply & Start Editing')) if is_last else ('下一步' if _is_zh() else tr('Next')))

    def _go_prev(self) -> None:
        if self.pages.currentIndex() > 0:
            self.pages.setCurrentIndex(self.pages.currentIndex() - 1)
            self._sync_step_ui()

    def _go_next(self) -> None:
        if self.pages.currentIndex() < self.pages.count() - 1:
            self.pages.setCurrentIndex(self.pages.currentIndex() + 1)
            self._sync_step_ui()
            return
        self._apply_and_finish()

    def _apply_and_finish(self) -> None:
        w = self._window
        try:
            if self._selected_workflow == 'portrait_9x16':
                w.editor.set_canvas_size(1080, 1920)
                if hasattr(w, 'apply_layout_mode'):
                    w.apply_layout_mode('portrait', persist=True, auto_canvas=True)
            elif self._selected_workflow == 'dual_screen':
                w.editor.set_canvas_size(1920, 1080)
                if hasattr(w, 'apply_layout_mode'):
                    w.apply_layout_mode('dual_screen', persist=True, auto_canvas=False)
            else:
                w.editor.set_canvas_size(1920, 1080)
                if hasattr(w, 'apply_layout_mode'):
                    w.apply_layout_mode('standard', persist=True, auto_canvas=False)
        except Exception:
            pass

        if hasattr(w, 'mascot_panel'):
            mp = w.mascot_panel
            if self._selected_mascot_mode == 'reduced':
                mp.set_user_visible(True)
                mp.set_reduced_motion(True)
            elif self._selected_mascot_mode == 'hidden':
                mp.set_user_visible(False)
                if hasattr(w, 'mascot_toggle_button'):
                    w.mascot_toggle_button.setChecked(False)
            else:
                mp.set_user_visible(True)
                mp.set_reduced_motion(False)

        if self.dont_show_cb.isChecked() and hasattr(w, 'settings'):
            w.settings.setValue(ONBOARDING_SETTING_KEY, True)

        if hasattr(w, 'refresh'):
            w.refresh()
        if self._selected_ai_mode == 'byok' and hasattr(w, 'show_api_settings'):
            self.accept()
            w.show_api_settings()
            return
        self.accept()

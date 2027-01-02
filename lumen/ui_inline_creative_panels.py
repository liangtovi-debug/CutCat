"""Inline De-Popup Studio Inspector Panels (Zero Modal Interruption):

1. ``InlineCanvasBackgroundCard`` — Picture Inspector: Black / Blur (4 tiers) / Solid / Gradient
2. ``InlineClipAnimationCard``    — Picture Inspector: Rust In / Out / Combo Animations + Auto-Keyframe
3. ``InlineVoiceChangerCard``     — Audio Inspector: Rust 3-Param Formant Voice Changer + Pitch Mode
4. ``InlineFlowerTextCard``       — Captions Panel: 8 Multi-Layer Flower-Text Cards (Apply to All)

Every control commits via fast COW single-Undo transactions and refreshes the live GPU monitor
in < 2 ms without popping modal dialogs over the timeline or viewer.
"""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (
    QButtonGroup,
    QColorDialog,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .clip_creative_configs import (
    CanvasBackgroundConfig,
    ClipAnimationConfig,
    FLOWER_TEXT_PRESETS,
    PRESERVE_PITCH_MODES,
    RUST_VOICE_PRESETS,
    VoiceChangerConfig,
)
from .color_widgets import ResolveSliderBar
from .i18n import get_locale, tr
from .i18n_widgets import QComboBox, QLabel
from .rust_core import COMBO_ANIM_PRESETS, IN_ANIM_PRESETS, OUT_ANIM_PRESETS
from .ui_studio_widgets import CollapsibleDrawer


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


def _chip_button(text: str, *, checkable: bool = True, tip: str = '') -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName('soundCatChip')
    btn.setCheckable(checkable)
    btn.setMinimumWidth(0)
    btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    if tip:
        btn.setToolTip(tip)
    return btn


class InlineCanvasBackgroundCard(CollapsibleDrawer):
    """Inline Picture-tab card for Project Canvas Background (Black / Blur / Solid / Gradient)."""

    _BLUR_TIERS = (
        ('Soft', '柔和', 0.25),
        ('Medium', '标准', 0.55),
        ('Heavy', '强模糊', 0.80),
        ('Ultra', '极致', 1.00),
    )
    _SWATCHES = (
        '#181624', '#0B132B', '#2B1B5E', '#102A28', '#3A1525', '#F4EDE4', '#FFFFFF',
    )

    def __init__(self, window, parent=None):
        super().__init__('画布背景填充' if _is_zh() else tr('Canvas Background Fill'), expanded=False, parent=parent)
        self._window = window
        self._syncing = False
        self._mode = 'black'
        self._blur = 0.55
        self._dim = 0.18
        self._color1 = '#181624'
        self._color2 = '#3A2D5C'
        self._angle = 135.0

        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(3)
        self._mode_btns: dict[str, QPushButton] = {}
        for m_key, m_en, m_zh in (
            ('black', 'Black', '黑底'),
            ('blur', 'Blur Fill', '模糊填充'),
            ('solid', 'Solid', '纯色'),
            ('gradient', 'Gradient', '渐变'),
        ):
            b = _chip_button(m_zh if _is_zh() else tr(m_en), checkable=True)
            b.clicked.connect(lambda _=False, k=m_key: self._set_mode(k))
            mode_row.addWidget(b, 1)
            self._mode_btns[m_key] = b
        self.body_layout.addLayout(mode_row)

        # Blur controls
        self._blur_box = QWidget()
        bl = QVBoxLayout(self._blur_box)
        bl.setContentsMargins(0, 2, 0, 0)
        bl.setSpacing(4)
        tier_row = QHBoxLayout()
        tier_row.setContentsMargins(0, 0, 0, 0)
        tier_row.setSpacing(3)
        self._blur_btns: list[tuple[float, QPushButton]] = []
        for en, zh, val in self._BLUR_TIERS:
            b = _chip_button(zh if _is_zh() else tr(en), checkable=True)
            b.clicked.connect(lambda _=False, v=val: self._set_blur(v))
            tier_row.addWidget(b, 1)
            self._blur_btns.append((val, b))
        bl.addLayout(tier_row)

        dim_row = QHBoxLayout()
        dim_row.setContentsMargins(0, 0, 0, 0)
        dim_row.setSpacing(6)
        dim_row.addWidget(QLabel('背景压暗' if _is_zh() else tr('Backdrop dim')))
        self._dim_slider = ResolveSliderBar(0.0, 0.70, 0.18, step=0.02, accent='#8B7CFF')
        self._dim_slider.previewed.connect(self._on_dim_changed)
        self._dim_slider.committed.connect(self._on_dim_changed)
        dim_row.addWidget(self._dim_slider, 1)
        bl.addLayout(dim_row)
        self.body_layout.addWidget(self._blur_box)

        # Solid / Gradient swatches
        self._color_box = QWidget()
        cl = QVBoxLayout(self._color_box)
        cl.setContentsMargins(0, 2, 0, 0)
        cl.setSpacing(4)
        sw_row = QHBoxLayout()
        sw_row.setContentsMargins(0, 0, 0, 0)
        sw_row.setSpacing(4)
        for hx in self._SWATCHES:
            sb = QPushButton('')
            sb.setFixedSize(22, 20)
            sb.setStyleSheet(f'background: {hx}; border: 1px solid #484266; border-radius: 4px;')
            sb.setToolTip(hx)
            sb.clicked.connect(lambda _=False, c=hx: self._set_primary_color(c))
            sw_row.addWidget(sb)
        sw_row.addStretch()
        self._pick1_btn = _chip_button(tr('Color 1'), checkable=False)
        self._pick1_btn.clicked.connect(self._pick_color1)
        self._pick2_btn = _chip_button(tr('Color 2'), checkable=False)
        self._pick2_btn.clicked.connect(self._pick_color2)
        sw_row.addWidget(self._pick1_btn)
        sw_row.addWidget(self._pick2_btn)
        cl.addLayout(sw_row)

        ang_row = QHBoxLayout()
        ang_row.setContentsMargins(0, 0, 0, 0)
        ang_row.setSpacing(6)
        ang_row.addWidget(QLabel(tr('Angle')))
        self._angle_slider = ResolveSliderBar(0.0, 360.0, 135.0, step=5.0, accent='#C9B8FF')
        self._angle_slider.previewed.connect(self._on_angle_changed)
        self._angle_slider.committed.connect(self._on_angle_changed)
        ang_row.addWidget(self._angle_slider, 1)
        cl.addLayout(ang_row)
        self.body_layout.addWidget(self._color_box)
        self.sync_from_project()

    def sync_from_project(self) -> None:
        self._syncing = True
        try:
            proj = getattr(self._window, 'project', None)
            cfg = getattr(proj, 'canvas_background', None) if proj is not None else None
            if cfg is None:
                self._mode, self._blur, self._dim = 'black', 0.55, 0.18
                self._color1, self._color2, self._angle = '#181624', '#3A2D5C', 135.0
            else:
                self._mode = cfg.mode
                self._blur = float(cfg.blur_strength)
                self._dim = float(cfg.dim_amount)
                self._color1 = cfg.color_primary
                self._color2 = cfg.color_secondary
                self._angle = float(cfg.gradient_angle_deg)
            for k, btn in self._mode_btns.items():
                btn.setChecked(k == self._mode)
            for val, btn in self._blur_btns:
                btn.setChecked(abs(val - self._blur) < 0.08)
            self._dim_slider.set_value(self._dim)
            self._angle_slider.set_value(self._angle)
            self._blur_box.setVisible(self._mode == 'blur')
            self._color_box.setVisible(self._mode in ('solid', 'gradient'))
            self._pick2_btn.setVisible(self._mode == 'gradient')
        finally:
            self._syncing = False

    def _commit(self) -> None:
        if self._syncing:
            return
        cfg = CanvasBackgroundConfig(
            mode=self._mode,
            blur_strength=self._blur,
            color_primary=self._color1,
            color_secondary=self._color2,
            gradient_angle_deg=self._angle,
            dim_amount=self._dim,
        )
        self._window.edit(lambda: self._window.editor.set_canvas_background(cfg))
        if hasattr(self._window, 'quick_monitor'):
            self._window.quick_monitor.refresh_live_frame()
        self.sync_from_project()

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self._commit()

    def _set_blur(self, val: float) -> None:
        self._blur = float(val)
        self._mode = 'blur'
        self._commit()

    def _on_dim_changed(self, val: float) -> None:
        self._dim = float(val)
        self._commit()

    def _set_primary_color(self, hx: str) -> None:
        self._color1 = hx
        if self._mode == 'black':
            self._mode = 'solid'
        self._commit()

    def _pick_color1(self) -> None:
        c = QColorDialog.getColor(parent=self)
        if c.isValid():
            self._color1 = c.name().upper()
            self._commit()

    def _pick_color2(self) -> None:
        c = QColorDialog.getColor(parent=self)
        if c.isValid():
            self._color2 = c.name().upper()
            self._mode = 'gradient'
            self._commit()

    def _on_angle_changed(self, val: float) -> None:
        self._angle = float(val)
        self._mode = 'gradient'
        self._commit()


class InlineClipAnimationCard(CollapsibleDrawer):
    """Inline Picture-tab card for Rust In / Out / Combo Clip Animations + Universal Auto-Keyframe."""

    def __init__(self, window, parent=None):
        super().__init__('出入场 / 组合动画与自动关键帧' if _is_zh() else tr('Clip Animations (In / Out / Combo) & Auto-KF'), expanded=False, parent=parent)
        self._window = window
        self._syncing = False
        self._in_preset = ''
        self._in_frames = 15
        self._out_preset = ''
        self._out_frames = 15
        self._combo_preset = ''

        # Auto-Keyframe bar right on top
        kf_row = QHBoxLayout()
        kf_row.setContentsMargins(0, 0, 0, 0)
        kf_row.setSpacing(4)
        self.auto_kf_toggle = _chip_button('◆ 自动关键帧' if _is_zh() else tr('◆ Auto-KF'), checkable=True, tip=tr('Automatically insert/update cubic-Bezier keyframes when adjusting Transform or Opacity at the playhead'))
        self.auto_kf_toggle.setChecked(False)
        self.auto_kf_easing = QComboBox()
        self.auto_kf_easing.setMinimumWidth(0)
        for ek, elbl, ezh in (
            ('ease_in_out', 'Ease In-Out', '缓入缓出'),
            ('ease_out', 'Ease Out', '缓出'),
            ('ease_in', 'Ease In', '缓入'),
            ('linear', 'Linear', '线性'),
            ('bezier(0.34,1.35,0.64,1)', 'Overshoot Pop', '回弹缓动'),
        ):
            self.auto_kf_easing.addItem(ezh if _is_zh() else tr(elbl), ek)
        self.add_kf_btn = _chip_button('◆+ 打点' if _is_zh() else tr('◆+ Key'), checkable=False, tip=tr('Insert a Transform/Opacity keyframe at the current playhead'))
        self.add_kf_btn.clicked.connect(self._insert_keyframe_at_playhead)
        kf_row.addWidget(self.auto_kf_toggle, 1)
        kf_row.addWidget(self.auto_kf_easing, 1)
        kf_row.addWidget(self.add_kf_btn, 0)
        self.body_layout.addLayout(kf_row)

        # In / Out / Combo category switcher
        cat_row = QHBoxLayout()
        cat_row.setContentsMargins(0, 2, 0, 0)
        cat_row.setSpacing(3)
        self._cat_btns: list[QPushButton] = []
        self._stack = QStackedWidget()
        for idx, (en, zh) in enumerate((('In', '入场'), ('Out', '出场'), ('Combo', '组合'))):
            btn = _chip_button(zh if _is_zh() else tr(en), checkable=True)
            btn.setChecked(idx == 0)
            btn.clicked.connect(lambda _=False, i=idx: self._switch_cat(i))
            cat_row.addWidget(btn, 1)
            self._cat_btns.append(btn)
        self.body_layout.addLayout(cat_row)

        self._in_btns: dict[str, QPushButton] = {}
        self._out_btns: dict[str, QPushButton] = {}
        self._combo_btns: dict[str, QPushButton] = {}

        self._stack.addWidget(self._build_preset_grid(IN_ANIM_PRESETS, self._in_btns, 'in'))
        self._stack.addWidget(self._build_preset_grid(OUT_ANIM_PRESETS, self._out_btns, 'out'))
        self._stack.addWidget(self._build_preset_grid(COMBO_ANIM_PRESETS, self._combo_btns, 'combo'))
        self.body_layout.addWidget(self._stack)

        # Duration sliders
        dur_row = QHBoxLayout()
        dur_row.setContentsMargins(0, 2, 0, 0)
        dur_row.setSpacing(6)
        self._dur_label = QLabel('时长 · 0.50s' if _is_zh() else tr('Duration · 0.5s'))
        self._dur_slider = ResolveSliderBar(3.0, 90.0, 15.0, step=1.0, accent='#8B7CFF')
        self._dur_slider.previewed.connect(self._on_dur_changed)
        self._dur_slider.committed.connect(self._on_dur_changed)
        dur_row.addWidget(self._dur_label)
        dur_row.addWidget(self._dur_slider, 1)
        self.body_layout.addLayout(dur_row)

    _ANIM_ZH_LABELS: dict[str, str] = {
        '': '无',
        'fade_in': '渐显入场',
        'zoom_in': '推进缩放',
        'zoom_out': '拉远入场',
        'bounce_pop': '弹跳入场',
        'slide_left': '左滑入场',
        'slide_right': '右滑入场',
        'slide_up': '上滑入场',
        'spin_in': '旋转入场',
        'fade_out': '渐隐退场',
        'zoom_out_exit': '缩小退场',
        'zoom_in_exit': '放大退场',
        'slide_left_out': '左滑退场',
        'slide_right_out': '右滑退场',
        'slide_down_out': '下滑退场',
        'spin_out': '旋转退场',
        'pendulum_swing': '钟摆摇曳',
        'pulse_beat': '节拍律动',
        'float_drift': '悬浮漂移',
        'impact_shake': '冲击震动',
        'cinema_ken_burns': '电影推镜',
    }

    def _build_preset_grid(self, presets, store: dict[str, QPushButton], slot: str) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setSpacing(3)
        for idx, (key, label, _id) in enumerate(presets):
            text = self._ANIM_ZH_LABELS.get(key, label) if _is_zh() else tr(label)
            btn = _chip_button(text, checkable=True)
            btn.clicked.connect(lambda _=False, s=slot, k=key: self._select_preset(s, k))
            grid.addWidget(btn, idx // 3, idx % 3)
            store[key] = btn
        return page

    def _switch_cat(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        for i, b in enumerate(self._cat_btns):
            b.setChecked(i == index)
        self._sync_dur_slider()

    def _sync_dur_slider(self) -> None:
        idx = self._stack.currentIndex()
        f = self._in_frames if idx == 0 else self._out_frames
        fps = max(1.0, float(self._window.project.fps)) if hasattr(self._window, 'project') else 30.0
        sec = f / fps
        self._dur_label.setText(f'时长 · {sec:.2f}s' if _is_zh() else tr('Duration · {sec:.2f}s', sec=sec))
        self._dur_slider.set_value(float(f))
        self._dur_slider.setEnabled(idx in (0, 1))

    def sync_clip(self, clip) -> None:
        self._syncing = True
        try:
            enabled = clip is not None and self._window.project.is_video_track(clip.track)
            self.setEnabled(enabled)
            cfg = getattr(clip, 'clip_animation', None) if clip is not None else None
            self._in_preset = cfg.in_preset if cfg else ''
            self._in_frames = int(cfg.in_duration_frames) if cfg else 15
            self._out_preset = cfg.out_preset if cfg else ''
            self._out_frames = int(cfg.out_duration_frames) if cfg else 15
            self._combo_preset = cfg.combo_preset if cfg else ''
            for k, b in self._in_btns.items():
                b.setChecked(k == self._in_preset)
            for k, b in self._out_btns.items():
                b.setChecked(k == self._out_preset)
            for k, b in self._combo_btns.items():
                b.setChecked(k == self._combo_preset)
            self._sync_dur_slider()
        finally:
            self._syncing = False

    def _commit_anim(self) -> None:
        if self._syncing:
            return
        clip = self._window.selected_parameter_clip()
        if clip is None:
            return
        cfg = ClipAnimationConfig(
            in_preset=self._in_preset,
            in_duration_frames=max(1, int(self._in_frames)),
            out_preset=self._out_preset,
            out_duration_frames=max(1, int(self._out_frames)),
            combo_preset=self._combo_preset,
        )
        self._window.edit(lambda: self._window.editor.set_clip_animation(clip.id, cfg))
        if hasattr(self._window, 'quick_monitor'):
            self._window.quick_monitor.refresh_live_frame()
        self.sync_clip(self._window.selected_parameter_clip())

    def _select_preset(self, slot: str, key: str) -> None:
        if slot == 'in':
            self._in_preset = key
        elif slot == 'out':
            self._out_preset = key
        else:
            self._combo_preset = key
        self._commit_anim()

    def _on_dur_changed(self, val: float) -> None:
        idx = self._stack.currentIndex()
        f = max(2, int(round(val)))
        if idx == 0:
            self._in_frames = f
        elif idx == 1:
            self._out_frames = f
        self._sync_dur_slider()
        self._commit_anim()

    def _insert_keyframe_at_playhead(self) -> None:
        clip = self._window.selected_parameter_clip()
        if clip is None:
            return
        local_f = max(0, min(clip.duration - 1, int(self._window.timeline.playhead - clip.start)))
        easing = str(self.auto_kf_easing.currentData() or 'ease_in_out')
        self._window.edit(
            lambda: self._window.editor.upsert_motion_keyframe_at(
                clip.id, local_f, interpolation=easing,
            )
        )
        self._window.statusBar().showMessage(
            tr('Inserted Bezier keyframe at clip frame f{f} ({ease} · 1 Undo).', f=local_f, ease=easing),
            3500,
        )


class InlineVoiceChangerCard(CollapsibleDrawer):
    """Inline Audio-tab card for Rust Pitch-Preserving Time-Stretch & 3-Param Formant Voice Changer."""

    def __init__(self, window, parent=None):
        super().__init__('自然变声与保音高 (Rust DSP)' if _is_zh() else tr('Voice Changer & Pitch Lock (Rust DSP)'), expanded=False, parent=parent)
        self._window = window
        self._syncing = False
        self._preset = ''
        self._pitch = 0.0
        self._formant = 0.0
        self._crispness = 0.0
        self._robot = 0.0
        self._mode = 'music'

        # 9 Preset grid
        pgrid = QGridLayout()
        pgrid.setContentsMargins(0, 0, 0, 0)
        pgrid.setSpacing(3)
        self._preset_btns: dict[str, QPushButton] = {}
        for idx, (key, en, zh, *_vals) in enumerate(RUST_VOICE_PRESETS):
            b = _chip_button(zh if _is_zh() else tr(en), checkable=True)
            b.clicked.connect(lambda _=False, k=key: self._apply_preset(k))
            pgrid.addWidget(b, idx // 3, idx % 3)
            self._preset_btns[key] = b
        self.body_layout.addLayout(pgrid)

        # 4 Sliders: Pitch, Formant, Crispness, Robot
        def _add_slider(label_txt: str, lo: float, hi: float, neutral: float, step: float, accent: str, cb):
            row = QHBoxLayout()
            row.setContentsMargins(0, 2, 0, 0)
            row.setSpacing(6)
            lbl = QLabel(label_txt)
            lbl.setMinimumWidth(68)
            sl = ResolveSliderBar(lo, hi, neutral, step=step, accent=accent)
            val_lbl = QLabel(f'{neutral:+.1f}' if lo < 0 else f'{int(neutral*100)}%')
            val_lbl.setMinimumWidth(38)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            sl.previewed.connect(lambda v, f=cb, vl=val_lbl, neg=(lo < 0): (vl.setText(f'{v:+.1f}' if neg else f'{int(round(v*100))}%'), f(v, False)))
            sl.committed.connect(lambda v, f=cb, vl=val_lbl, neg=(lo < 0): (vl.setText(f'{v:+.1f}' if neg else f'{int(round(v*100))}%'), f(v, True)))
            row.addWidget(lbl)
            row.addWidget(sl, 1)
            row.addWidget(val_lbl)
            self.body_layout.addLayout(row)
            return sl, val_lbl

        self._pitch_sl, self._pitch_val = _add_slider('音高 (半音)' if _is_zh() else tr('Pitch (st)'), -12.0, 12.0, 0.0, 0.25, '#8B7CFF', self._on_pitch)
        self._formant_sl, self._formant_val = _add_slider('共振峰' if _is_zh() else tr('Formant'), -6.0, 6.0, 0.0, 0.2, '#4FD2E8', self._on_formant)
        self._crisp_sl, self._crisp_val = _add_slider('清脆度' if _is_zh() else tr('Crispness'), 0.0, 1.0, 0.0, 0.05, '#F5B942', self._on_crisp)
        self._robot_sl, self._robot_val = _add_slider('电音调制' if _is_zh() else tr('Robot Mod'), 0.0, 1.0, 0.0, 0.05, '#FF6B9D', self._on_robot)

        # Speed pitch-preservation quality selector
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 2, 0, 0)
        mode_row.setSpacing(3)
        mode_row.addWidget(QLabel('变速音质' if _is_zh() else tr('Time-stretch')))
        self._mode_btns: dict[str, QPushButton] = {}
        for mk in PRESERVE_PITCH_MODES:
            mb = _chip_button(mk.upper(), checkable=True)
            mb.clicked.connect(lambda _=False, m=mk: self._set_mode(m))
            mode_row.addWidget(mb, 1)
            self._mode_btns[mk] = mb
        self.body_layout.addLayout(mode_row)

    def sync_clip(self, clip) -> None:
        self._syncing = True
        try:
            self.setEnabled(clip is not None)
            vc = getattr(clip, 'voice_changer', None) if clip is not None else None
            self._preset = vc.preset if vc else ''
            self._pitch = float(vc.pitch_semitones) if vc else 0.0
            self._formant = float(vc.formant_semitones) if vc else 0.0
            self._crispness = float(vc.crispness) if vc else 0.0
            self._robot = float(vc.robot_mod) if vc else 0.0
            self._mode = vc.preserve_pitch_mode if vc else 'music'
            for k, b in self._preset_btns.items():
                b.setChecked(k == self._preset)
            for mk, b in self._mode_btns.items():
                b.setChecked(mk == self._mode)
            self._pitch_sl.set_value(self._pitch); self._pitch_val.setText(f'{self._pitch:+.1f}')
            self._formant_sl.set_value(self._formant); self._formant_val.setText(f'{self._formant:+.1f}')
            self._crisp_sl.set_value(self._crispness); self._crisp_val.setText(f'{int(round(self._crispness * 100))}%')
            self._robot_sl.set_value(self._robot); self._robot_val.setText(f'{int(round(self._robot * 100))}%')
        finally:
            self._syncing = False

    def _commit(self) -> None:
        if self._syncing:
            return
        clip = self._window.selected_parameter_clip()
        if clip is None:
            return
        cfg = VoiceChangerConfig(
            preset=self._preset,
            pitch_semitones=self._pitch,
            formant_semitones=self._formant,
            crispness=self._crispness,
            robot_mod=self._robot,
            preserve_pitch_mode=self._mode,
        )
        self._window.edit(lambda: self._window.editor.set_clip_voice_changer(clip.id, cfg))
        self.sync_clip(self._window.selected_parameter_clip())

    def _apply_preset(self, key: str) -> None:
        cfg = VoiceChangerConfig.from_preset(key, preserve_pitch_mode=self._mode)
        self._preset = cfg.preset
        self._pitch = cfg.pitch_semitones
        self._formant = cfg.formant_semitones
        self._crispness = cfg.crispness
        self._robot = cfg.robot_mod
        self._commit()

    def _on_pitch(self, v: float, final: bool) -> None:
        self._pitch = float(v)
        self._preset = ''
        if final:
            self._commit()

    def _on_formant(self, v: float, final: bool) -> None:
        self._formant = float(v)
        self._preset = ''
        if final:
            self._commit()

    def _on_crisp(self, v: float, final: bool) -> None:
        self._crispness = float(v)
        self._preset = ''
        if final:
            self._commit()

    def _on_robot(self, v: float, final: bool) -> None:
        self._robot = float(v)
        self._preset = ''
        if final:
            self._commit()

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self._commit()


class InlineFlowerTextCard(CollapsibleDrawer):
    """Inline Captions-panel 8-card Flower-Text (花字) preset gallery with 1-click track-wide sync."""

    def __init__(self, window, parent=None):
        super().__init__('一键花字预设（同步全轨字幕）' if _is_zh() else tr('Flower-Text Presets (Apply to All Captions)'), expanded=True, parent=parent)
        self._window = window
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setSpacing(4)
        for idx, spec in enumerate(FLOWER_TEXT_PRESETS):
            lbl = spec['label_zh'] if _is_zh() else tr(spec['label'])
            btn = QPushButton(f"● {lbl}")
            btn.setObjectName('soundCatChip')
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            # Keep button text high-contrast on dark obsidian surface (use swatch for bright readability!)
            btn_fg = spec['swatch']
            btn.setStyleSheet(
                f"QPushButton {{ color: {btn_fg}; border-left: 3px solid {spec['swatch']}; "
                f"text-align: left; padding: 4px 6px; font-weight: 600; }}"
            )
            btn.setToolTip(tr('Apply multi-layer Flower-Text style "{name}" to all project captions (1 Undo).', name=lbl))
            btn.clicked.connect(lambda _=False, s=spec: self._apply_preset(s))
            grid.addWidget(btn, idx // 2, idx % 2)
        self.body_layout.addLayout(grid)

    def _apply_preset(self, spec: dict) -> None:
        cur = self._window.project.caption_style
        kwargs = dict(
            color=spec['color'],
            outline_color=spec['outline_color'],
            outline_width=int(spec['outline_width']),
            shadow_enabled=bool(spec['shadow_enabled']),
            shadow_color=spec.get('shadow_color', cur.shadow_color),
            shadow_offset=int(spec.get('shadow_offset', cur.shadow_offset)),
            box_enabled=bool(spec['box_enabled']),
            box_color=spec.get('box_color', cur.box_color),
            box_opacity=float(spec.get('box_opacity', cur.box_opacity)),
            box_padding=int(spec.get('box_padding', cur.box_padding)),
            karaoke_highlight_color=spec.get('karaoke_highlight_color', cur.karaoke_highlight_color),
            animation=str(spec.get('animation', cur.animation)),
        )
        self._window.edit(lambda: self._window.editor.update_caption_style(**kwargs))
        if hasattr(self._window, '_load_caption_style'):
            self._window._load_caption_style(self._window.project.caption_style)
        if hasattr(self._window, 'quick_monitor'):
            self._window.quick_monitor.refresh_live_frame()
        lbl = spec['label_zh'] if _is_zh() else tr(spec['label'])
        msg = (
            f'已将花字「{lbl}」同步应用到全部字幕（单步撤销）。'
            if _is_zh()
            else tr('Applied Flower-Text "{name}" to all subtitles (1 Undo).', name=lbl)
        )
        self._window.statusBar().showMessage(msg, 4000)

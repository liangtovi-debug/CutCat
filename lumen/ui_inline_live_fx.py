"""Inline Right-Inspector Live FX Stack Panel with Playhead Keyframe Diamonds.

Embeds directly inside CutCat's right inspector so editors can toggle, reorder,
delete, adjust opacity + primary parameter, and insert/remove playhead keyframes
(◆) on every attached ``LiveFxNode`` without opening a modal dialog.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .i18n import tr
from .live_fx_stack import LiveFxNode, LiveFxStack, evaluate_node_params


# Short display labels + primary slider spec: (param_key, label, min_v, max_v, scale, fmt)
_NODE_PRIMARY_SPEC: dict[str, tuple[str, str, str, float, float, float, str]] = {
    'cst_transform': ('Camera CST', 'exposure_ev', 'EV', -2.0, 2.0, 100.0, '{:+.2f}'),
    'lens_undistort': ('Lens Undistort', 'k1', 'k1', -0.80, 0.40, 100.0, '{:+.2f}'),
    'camera_shake': ('Camera Shake', 'intensity', 'Intensity', 0.0, 1.50, 100.0, '{:.2f}'),
    'retro_glitch': ('RGB Glitch / VHS', 'intensity', 'Intensity', 0.0, 1.50, 100.0, '{:.2f}'),
    'callout_loupe': ('Magnifier Loupe', 'zoom_factor', 'Zoom', 1.20, 5.0, 100.0, '{:.2f}x'),
    'bokeh_tilt_shift': ('Depth Bokeh', 'blur_radius', 'Blur', 2.0, 36.0, 10.0, '{:.1f}px'),
    'watermark': ('Watermark', 'opacity', 'Alpha', 0.05, 1.0, 100.0, '{:.0%}'),
    'portrait_makeup': ('Portrait Makeup', 'lipstick', 'Lip', 0.0, 1.0, 100.0, '{:.0%}'),
    'pro_color_lab': ('Dehaze & HSL', 'dehaze', 'Dehaze', 0.0, 1.0, 100.0, '{:.0%}'),
    'brush_liquefy': ('Brush Liquefy', 'intensity', 'Warp', 0.0, 1.0, 100.0, '{:.0%}'),
    'particle_fx': ('Particle & Motion FX', 'intensity', 'Intensity', 0.0, 1.5, 100.0, '{:.0%}'),
    'occlusion_beauty_v4': ('Occlusion Beauty v4', 'strength', 'Smooth', 0.0, 1.0, 100.0, '{:.0%}'),
    'camera_3d': ('3D Camera Space', 'yaw_deg', 'Yaw', -45.0, 45.0, 10.0, '{:+.1f}°'),
    'roto_brush': ('Smart Roto Matte', 'bg_blur_sigma', 'Blur', 2.0, 36.0, 10.0, '{:.1f}px'),
}


def node_short_label(kind: str) -> str:
    spec = _NODE_PRIMARY_SPEC.get(kind)
    return tr(spec[0]) if spec else kind


def _has_keyframe_at(node: LiveFxNode, local_frame: int) -> bool:
    f = max(0, int(local_frame))
    return any(int(k.get('frame', -1)) == f for k in node.keyframes)


def _toggle_node_keyframe(node: LiveFxNode, local_frame: int) -> tuple[dict[str, Any], ...]:
    """Insert a keyframe capturing current evaluated params at ``local_frame``, or remove it if present."""
    f = max(0, int(local_frame))
    existing = [dict(k, params=dict(k['params'])) for k in node.keyframes]
    for i, kf in enumerate(existing):
        if int(kf['frame']) == f:
            existing.pop(i)
            return tuple(existing)
    evaluated = evaluate_node_params(node, f)
    spec = _NODE_PRIMARY_SPEC.get(node.kind)
    captured: dict[str, Any] = {}
    if spec is not None:
        pkey = spec[1]
        if pkey in evaluated:
            captured[pkey] = evaluated[pkey]
    # Also capture spatial coordinates when present so Loupe / Bokeh animate naturally
    for extra in ('target_x', 'target_y', 'radius', 'focus_x', 'focus_y', 'focus_radius'):
        if extra in evaluated:
            captured[extra] = evaluated[extra]
    existing.append({'frame': f, 'params': captured, 'easing': 'ease_in_out'})
    existing.sort(key=lambda item: int(item['frame']))
    return tuple(existing)


def _upsert_node_param(node: LiveFxNode, key: str, value: float, local_frame: int) -> dict[str, Any]:
    """Return kwargs for ``LiveFxStack.with_updated`` updating either a keyframe (when animated) or base params."""
    if not node.keyframes:
        return {'params': {key: float(value)}}
    f = max(0, int(local_frame))
    kfs = [dict(k, params=dict(k['params'])) for k in node.keyframes]
    for kf in kfs:
        if int(kf['frame']) == f:
            kf['params'][key] = float(value)
            return {'keyframes': tuple(kfs)}
    evaluated = evaluate_node_params(node, f)
    evaluated[key] = float(value)
    captured = {key: float(value)}
    for extra in ('target_x', 'target_y', 'radius', 'focus_x', 'focus_y', 'focus_radius'):
        if extra in evaluated and extra != key:
            captured[extra] = evaluated[extra]
    kfs.append({'frame': f, 'params': captured, 'easing': 'ease_in_out'})
    kfs.sort(key=lambda item: int(item['frame']))
    return {'keyframes': tuple(kfs)}


class InlineLiveFxPanel(QFrame):
    """Collapsible inline Live FX Stack panel embedded in MainWindow's right inspector."""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._window = window
        self._clip_id: str = ''
        self._playhead: int = 0
        self._expanded: bool = True
        self._syncing: bool = False
        self._rendered_signature: tuple[Any, ...] = ()

        self.setObjectName('inlineLiveFxPanel')
        self.setStyleSheet(
            'QFrame#inlineLiveFxPanel { background: #131520; border: 1px solid #262A3C; border-radius: 7px; }'
            'QFrame#liveFxNodeCard { background: #181B29; border: 1px solid #2C3147; border-radius: 6px; }'
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(7, 6, 7, 6)
        outer.setSpacing(5)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(4)
        self.toggle_btn = QPushButton(tr('▾ Live FX (0)'))
        self.toggle_btn.setFlat(True)
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setStyleSheet(
            'QPushButton { color: #D8CCFF; font-weight: 600; font-size: 8.5pt; text-align: left; padding: 1px 2px; border: none; }'
            'QPushButton:hover { color: #FFFFFF; }'
        )
        self.toggle_btn.clicked.connect(self._toggle_expanded)
        hdr.addWidget(self.toggle_btn, 1)

        self.studio_btn = QPushButton(tr('Studio…'))
        self.studio_btn.setObjectName('soundCatChip')
        self.studio_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.studio_btn.setFixedHeight(21)
        self.studio_btn.clicked.connect(lambda: self._window.open_live_fx_stack_dialog(0))
        hdr.addWidget(self.studio_btn, 0)
        outer.addLayout(hdr)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(5)
        outer.addWidget(self.body)

        self.empty_label = QLabel(tr('No Live FX nodes yet — pick one from Effects → Live FX.'))
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet('color: #7D849B; font-size: 8pt; padding: 2px 2px;')
        self.body_layout.addWidget(self.empty_label)

        self._node_widgets: list[QWidget] = []
        self.hide()

    def _toggle_expanded(self):
        self._expanded = not self._expanded
        self.body.setVisible(self._expanded)
        clip = self._current_clip()
        cnt = len(clip.live_fx_stack.nodes) if (clip and getattr(clip, 'live_fx_stack', None)) else 0
        arrow = '▾' if self._expanded else '▸'
        self.toggle_btn.setText(tr('{arrow} Live FX ({count})', arrow=arrow, count=cnt))

    def _current_clip(self):
        if not self._clip_id:
            return None
        return next((c for c in self._window.project.clips if c.id == self._clip_id), None)

    def _local_frame(self, clip) -> int:
        return max(0, int(self._playhead) - int(getattr(clip, 'start', 0)))

    def sync_clip(self, clip, playhead_frame: int) -> None:
        """Refresh inline node cards for ``clip`` at timeline ``playhead_frame``."""
        self._playhead = int(playhead_frame)
        if clip is None or not self._window.project.is_video_track(clip.track):
            self._clip_id = ''
            self._rendered_signature = ()
            self.hide()
            return
        self._clip_id = clip.id
        stack: LiveFxStack | None = getattr(clip, 'live_fx_stack', None)
        nodes = stack.nodes if isinstance(stack, LiveFxStack) else ()
        if not nodes:
            self._rendered_signature = (clip.id, 0)
            self.hide()
            return

        local_f = self._local_frame(clip)
        sig = (clip.id, stack.fingerprint(), local_f, self._expanded)
        self.show()
        arrow = '▾' if self._expanded else '▸'
        self.toggle_btn.setText(tr('{arrow} Live FX ({count})', arrow=arrow, count=len(nodes)))
        self.body.setVisible(self._expanded)
        if sig == self._rendered_signature:
            return
        self._rendered_signature = sig
        self._rebuild_cards(clip, nodes, local_f)

    def _clear_cards(self):
        for w in self._node_widgets:
            self.body_layout.removeWidget(w)
            w.deleteLater()
        self._node_widgets.clear()

    def _rebuild_cards(self, clip, nodes: tuple[LiveFxNode, ...], local_f: int):
        self._syncing = True
        try:
            self._clear_cards()
            self.empty_label.setVisible(len(nodes) == 0)
            for idx, node in enumerate(nodes):
                card = QFrame()
                card.setObjectName('liveFxNodeCard')
                cv = QVBoxLayout(card)
                cv.setContentsMargins(6, 5, 6, 5)
                cv.setSpacing(4)

                # Row 1: enable checkbox + keyframe diamond + reorder + delete
                r1 = QHBoxLayout()
                r1.setContentsMargins(0, 0, 0, 0)
                r1.setSpacing(3)

                chk = QCheckBox(node_short_label(node.kind))
                chk.setChecked(bool(node.enabled))
                chk.setStyleSheet('QCheckBox { color: #ECEAF6; font-size: 8.5pt; font-weight: 600; }')
                chk.toggled.connect(lambda checked, nid=node.id: self.set_node_enabled(nid, checked))
                r1.addWidget(chk, 1)

                has_kf = _has_keyframe_at(node, local_f)
                kf_count = len(node.keyframes)
                kf_btn = QPushButton(f'◆{kf_count}' if kf_count else '◆')
                kf_btn.setCheckable(True)
                kf_btn.setChecked(has_kf)
                kf_btn.setFixedHeight(20)
                kf_btn.setMinimumWidth(24)
                kf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                kf_btn.setToolTip(tr('Toggle keyframe at current playhead frame (f{frame})', frame=local_f))
                if has_kf:
                    kf_btn.setStyleSheet(
                        'QPushButton { background: #7C5CFF; color: #FFFFFF; border: 1px solid #C4B5FD; '
                        'border-radius: 4px; font-size: 8pt; font-weight: 700; padding: 0 4px; }'
                    )
                elif kf_count:
                    kf_btn.setStyleSheet(
                        'QPushButton { background: #262042; color: #C4B5FD; border: 1px solid #6D54CC; '
                        'border-radius: 4px; font-size: 8pt; padding: 0 4px; }'
                    )
                else:
                    kf_btn.setStyleSheet(
                        'QPushButton { background: #222638; color: #9BA3BE; border: 1px solid #353B54; '
                        'border-radius: 4px; font-size: 8pt; padding: 0 4px; }'
                        'QPushButton:hover { color: #FFFFFF; border-color: #7C5CFF; }'
                    )
                kf_btn.clicked.connect(lambda _=False, nid=node.id: self.toggle_keyframe_at_playhead(nid))
                r1.addWidget(kf_btn, 0)

                for sym, tip, delta in (('↑', tr('Move up'), -1), ('↓', tr('Move down'), 1)):
                    mv = QPushButton(sym)
                    mv.setFixedSize(20, 20)
                    mv.setToolTip(tip)
                    mv.setEnabled((idx > 0) if delta < 0 else (idx < len(nodes) - 1))
                    mv.setStyleSheet(
                        'QPushButton { background: #202434; color: #B8C0D9; border: 1px solid #31374F; '
                        'border-radius: 4px; font-size: 8pt; padding: 0; }'
                        'QPushButton:hover { border-color: #7C5CFF; color: #FFFFFF; }'
                    )
                    mv.clicked.connect(lambda _=False, nid=node.id, d=delta: self.move_node(nid, d))
                    r1.addWidget(mv, 0)

                rm = QPushButton('×')
                rm.setFixedSize(20, 20)
                rm.setToolTip(tr('Remove Live FX node'))
                rm.setStyleSheet(
                    'QPushButton { background: #2B1E28; color: #F59E9E; border: 1px solid #4A2B37; '
                    'border-radius: 4px; font-size: 9pt; font-weight: 700; padding: 0; }'
                    'QPushButton:hover { background: #EF4444; color: #FFFFFF; }'
                )
                rm.clicked.connect(lambda _=False, nid=node.id: self.remove_node(nid))
                r1.addWidget(rm, 0)
                cv.addLayout(r1)

                # Row 2: Mix Opacity slider
                r2 = QHBoxLayout()
                r2.setContentsMargins(0, 0, 0, 0)
                r2.setSpacing(5)
                op_lbl = QLabel(tr('Mix'))
                op_lbl.setStyleSheet('color: #8F97B2; font-size: 7.5pt;')
                op_lbl.setFixedWidth(36)
                op_sl = QSlider(Qt.Orientation.Horizontal)
                op_sl.setRange(0, 100)
                op_sl.setValue(int(round(node.opacity * 100)))
                op_val = QLabel(f'{int(round(node.opacity * 100))}%')
                op_val.setStyleSheet('color: #C7CEE3; font-size: 7.5pt; font-family: Consolas, monospace;')
                op_val.setFixedWidth(38)
                op_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                op_sl.valueChanged.connect(lambda v, lbl=op_val: lbl.setText(f'{v}%'))
                op_sl.sliderReleased.connect(lambda sl=op_sl, nid=node.id: self.set_node_opacity(nid, sl.value() / 100.0))
                r2.addWidget(op_lbl)
                r2.addWidget(op_sl, 1)
                r2.addWidget(op_val)
                cv.addLayout(r2)

                # Row 3: Primary parameter slider (evaluated at current playhead frame)
                spec = _NODE_PRIMARY_SPEC.get(node.kind)
                if spec is not None:
                    _title, pkey, plabel, pmin, pmax, pscale, pfmt = spec
                    eval_params = evaluate_node_params(node, local_f)
                    cur_v = float(eval_params.get(pkey, pmin))
                    cur_v = max(pmin, min(pmax, cur_v))
                    r3 = QHBoxLayout()
                    r3.setContentsMargins(0, 0, 0, 0)
                    r3.setSpacing(5)
                    p_lbl = QLabel(tr(plabel))
                    p_lbl.setStyleSheet('color: #8F97B2; font-size: 7.5pt;')
                    p_lbl.setFixedWidth(36)
                    p_sl = QSlider(Qt.Orientation.Horizontal)
                    p_sl.setRange(int(round(pmin * pscale)), int(round(pmax * pscale)))
                    p_sl.setValue(int(round(cur_v * pscale)))
                    p_val = QLabel(pfmt.format(cur_v))
                    p_val.setStyleSheet('color: #A78BFA; font-size: 7.5pt; font-family: Consolas, monospace;')
                    p_val.setFixedWidth(38)
                    p_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    p_sl.valueChanged.connect(lambda v, lbl=p_val, sc=pscale, fm=pfmt: lbl.setText(fm.format(v / sc)))
                    p_sl.sliderReleased.connect(
                        lambda sl=p_sl, nid=node.id, sc=pscale: self.set_node_primary_param(nid, sl.value() / sc)
                    )
                    r3.addWidget(p_lbl)
                    r3.addWidget(p_sl, 1)
                    r3.addWidget(p_val)
                    cv.addLayout(r3)

                self.body_layout.addWidget(card)
                self._node_widgets.append(card)
        finally:
            self._syncing = False

    def _commit_stack(self, clip_id: str, new_stack: LiveFxStack) -> None:
        self._window.edit(lambda: self._window.editor.update_clip(clip_id, live_fx_stack=new_stack))
        if hasattr(self._window, '_refresh_canvas_fx_overlay'):
            self._window._refresh_canvas_fx_overlay()

    def set_node_enabled(self, node_id: str, enabled: bool) -> None:
        if self._syncing:
            return
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        self._commit_stack(clip.id, clip.live_fx_stack.with_updated(node_id, enabled=bool(enabled)))

    def set_node_opacity(self, node_id: str, opacity: float) -> None:
        if self._syncing:
            return
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        self._commit_stack(clip.id, clip.live_fx_stack.with_updated(node_id, opacity=float(opacity)))

    def set_node_primary_param(self, node_id: str, value: float) -> None:
        if self._syncing:
            return
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        node = next((n for n in clip.live_fx_stack.nodes if n.id == node_id), None)
        if node is None:
            return
        spec = _NODE_PRIMARY_SPEC.get(node.kind)
        if spec is None:
            return
        changes = _upsert_node_param(node, spec[1], float(value), self._local_frame(clip))
        self._commit_stack(clip.id, clip.live_fx_stack.with_updated(node_id, **changes))

    def toggle_keyframe_at_playhead(self, node_id: str) -> None:
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        node = next((n for n in clip.live_fx_stack.nodes if n.id == node_id), None)
        if node is None:
            return
        new_kfs = _toggle_node_keyframe(node, self._local_frame(clip))
        self._commit_stack(clip.id, clip.live_fx_stack.with_updated(node_id, keyframes=new_kfs))

    def move_node(self, node_id: str, delta: int) -> None:
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        self._commit_stack(clip.id, clip.live_fx_stack.with_moved(node_id, int(delta)))

    def remove_node(self, node_id: str) -> None:
        clip = self._current_clip()
        if clip is None or not isinstance(getattr(clip, 'live_fx_stack', None), LiveFxStack):
            return
        self._commit_stack(clip.id, clip.live_fx_stack.with_removed(node_id))

"""Unified Timeline Keyframe & Bezier Easing Curve Dock Drawer (Studio 2.2)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .audio_gain import AudioGainKeyframe, evaluate_audio_gain_offset
from .audio_timing import SAMPLE_RATE
from .clip_motion import (
    BEZIER_PRESETS, DEFAULT_BEZIER, ClipMotionKeyframe,
    evaluate_clip_motion, format_bezier_interpolation, parse_bezier_interpolation,
)
from .i18n import locale_events, tr
from .ui_bezier_editor import BezierCurveCanvas
from .ui_keyframe_timeline import KeyframeTimeline


class UnifiedKeyframeDock(QFrame):
    """Collapsible studio drawer unifying Motion, Volume & Mask keyframes + live Bezier curve."""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window = window
        self._prop = 'motion'  # 'motion' | 'gain' | 'mask'
        self._selected_frame: int | None = None
        self._syncing = False
        self.setObjectName('unifiedKeyframeDock')
        self.setStyleSheet(
            '#unifiedKeyframeDock { background: #10121B; border: 1px solid #23283A; border-radius: 8px; }'
        )
        self.setMinimumHeight(148)
        self.setMaximumHeight(176)

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(10)

        # ── Left column: Property selector + Keyframe quick actions ──────────
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(5)
        self.header_lbl = QLabel(tr('Keyframe & Curve Editor'))
        self.header_lbl.setStyleSheet('color: #D8DDF2; font-size: 8.5pt; font-weight: 600;')
        left.addWidget(self.header_lbl)

        prop_row = QHBoxLayout()
        prop_row.setContentsMargins(0, 0, 0, 0)
        prop_row.setSpacing(4)
        self.prop_buttons: dict[str, QPushButton] = {}
        for key, lbl in (('motion', 'Motion'), ('gain', 'Volume'), ('mask', 'Mask')):
            btn = QPushButton(tr(lbl))
            btn.setObjectName('soundCatChip')
            btn.setCheckable(True)
            btn.setChecked(key == 'motion')
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self.select_property(k))
            prop_row.addWidget(btn)
            self.prop_buttons[key] = btn
        left.addLayout(prop_row)

        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(4)
        self.add_key_btn = QPushButton(tr('+ Key'))
        self.del_key_btn = QPushButton(tr('− Key'))
        self.prev_key_btn = QPushButton('◀')
        self.next_key_btn = QPushButton('▶')
        for b in (self.add_key_btn, self.del_key_btn, self.prev_key_btn, self.next_key_btn):
            b.setObjectName('soundCatChip')
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            act_row.addWidget(b)
        self.add_key_btn.setToolTip(tr('Add or update a keyframe at the current playhead frame'))
        self.del_key_btn.setToolTip(tr('Remove keyframe at the current playhead frame'))
        self.prev_key_btn.setToolTip(tr('Jump to previous keyframe'))
        self.next_key_btn.setToolTip(tr('Jump to next keyframe'))
        self.add_key_btn.clicked.connect(self.add_key_at_playhead)
        self.del_key_btn.clicked.connect(self.remove_key_at_playhead)
        self.prev_key_btn.clicked.connect(lambda: self.jump_key(-1))
        self.next_key_btn.clicked.connect(lambda: self.jump_key(1))
        left.addLayout(act_row)

        self.status_lbl = QLabel(tr('Select a clip to edit keyframes.'))
        self.status_lbl.setStyleSheet('color: #848BA6; font-size: 8pt;')
        self.status_lbl.setWordWrap(True)
        left.addWidget(self.status_lbl, 1)
        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setFixedWidth(215)
        root.addWidget(left_w)

        # ── Center: Clip-local interactive diamond keyframe strip ────────────
        center = QVBoxLayout()
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(4)
        self.kf_timeline = KeyframeTimeline(100, self)
        self.kf_timeline.frameRequested.connect(self._on_timeline_seek)
        self.kf_timeline.keySelected.connect(self._on_key_selected)
        self.kf_timeline.moveRequested.connect(self._on_key_moved)
        center.addWidget(self.kf_timeline, 1)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(3)
        self.bezier_preset_buttons: dict[str, QPushButton] = {}
        for pkey, plbl in (
            ('linear', 'Linear'),
            ('ease_in', 'Ease In'),
            ('ease_out', 'Ease Out'),
            ('ease_in_out', 'Smooth S'),
            ('expo_whip', 'Expo Whip'),
            ('elastic_overshoot', 'Overshoot'),
        ):
            pb = QPushButton(tr(plbl))
            pb.setObjectName('soundCatChip')
            pb.setCursor(Qt.CursorShape.PointingHandCursor)
            pb.setMinimumWidth(0)
            pb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pb.clicked.connect(lambda _=False, k=pkey: self._apply_bezier_preset(k))
            preset_row.addWidget(pb, 1)
            self.bezier_preset_buttons[pkey] = pb
        center.addLayout(preset_row)
        root.addLayout(center, 1)

        # ── Right: Live interactive Bezier easing curve editor ───────────────
        self.bezier_canvas = BezierCurveCanvas(self)
        self.bezier_canvas.setFixedWidth(188)
        self.bezier_canvas.setMinimumHeight(130)
        self.bezier_canvas.setMaximumHeight(154)
        self.bezier_canvas.changed.connect(self._on_bezier_changed)
        root.addWidget(self.bezier_canvas)

        locale_events.changed.connect(self._retranslate)

    def _retranslate(self, *_):
        self.header_lbl.setText(tr('Keyframe & Curve Editor'))
        for k, lbl in (('motion', 'Motion'), ('gain', 'Volume'), ('mask', 'Mask')):
            self.prop_buttons[k].setText(tr(lbl))
        self.add_key_btn.setText(tr('+ Key'))
        self.del_key_btn.setText(tr('− Key'))
        self.refresh()

    def _clip(self):
        return self.window.selected_parameter_clip()

    def _fps(self) -> float:
        return max(1.0, float(self.window.project.fps))

    def _frame_to_sample(self, local_frame: int) -> int:
        return int(round(int(local_frame) * SAMPLE_RATE / self._fps()))

    def _sample_to_frame(self, sample: int) -> int:
        return int(round(int(sample) * self._fps() / SAMPLE_RATE))

    def _local_frame(self, clip) -> int:
        return max(0, min(clip.duration - 1, int(self.window.timeline.playhead - clip.start)))

    def select_property(self, prop: str):
        if prop not in ('motion', 'gain', 'mask'):
            return
        self._prop = prop
        for k, btn in self.prop_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(k == prop)
            btn.blockSignals(False)
        self.refresh()

    def _frames_for_prop(self, clip) -> list[int]:
        if clip is None:
            return []
        if self._prop == 'motion':
            return sorted(int(k.frame) for k in getattr(clip, 'motion_keyframes', ()))
        if self._prop == 'gain':
            return sorted(set(self._sample_to_frame(k.sample) for k in getattr(clip, 'audio_gain_keyframes', ())))
        return sorted(int(k.frame) for k in getattr(clip.mask, 'center_keys', ()))

    def refresh(self):
        clip = self._clip()
        self._syncing = True
        try:
            if clip is None:
                self.kf_timeline.duration = 100
                self.kf_timeline.set_state((), 0, None)
                self.status_lbl.setText(tr('Select a clip to edit keyframes.'))
                for w in (self.add_key_btn, self.del_key_btn, self.prev_key_btn, self.next_key_btn, self.bezier_canvas):
                    w.setEnabled(False)
                for b in self.bezier_preset_buttons.values():
                    b.setEnabled(False)
                return
            locked = self.window.project.is_track_edit_locked(clip.track)
            local = self._local_frame(clip)
            frames = self._frames_for_prop(clip)
            if self._selected_frame not in frames:
                self._selected_frame = local if local in frames else (frames[0] if frames else None)
            self.kf_timeline.duration = max(1, int(clip.duration))
            self.kf_timeline.set_state(frames, local, self._selected_frame)
            is_vid = self.window.project.is_video_track(clip.track)
            prop_ok = (is_vid if self._prop in ('motion', 'mask') else True)
            self.add_key_btn.setEnabled(not locked and prop_ok)
            self.del_key_btn.setEnabled(not locked and prop_ok and (local in frames or self._selected_frame in frames))
            self.prev_key_btn.setEnabled(bool(frames))
            self.next_key_btn.setEnabled(bool(frames))
            motion_bezier_ok = (not locked and self._prop == 'motion' and bool(frames))
            self.bezier_canvas.setEnabled(motion_bezier_ok)
            for b in self.bezier_preset_buttons.values():
                b.setEnabled(motion_bezier_ok)
            if self._prop == 'motion' and frames:
                target_f = self._selected_frame if self._selected_frame in frames else frames[0]
                kf = next((k for k in clip.motion_keyframes if k.frame == target_f), None)
                parsed = parse_bezier_interpolation(kf.interpolation) if kf is not None else None
                self.bezier_canvas.set_bezier(parsed or DEFAULT_BEZIER, emit=False)
            self.status_lbl.setText(
                tr('{count} keyframe(s) · local f{frame}', count=len(frames), frame=local)
            )
        finally:
            self._syncing = False

    def _on_timeline_seek(self, local_frame: int):
        clip = self._clip()
        if clip is None:
            return
        self.window.seek_frame(int(clip.start) + int(local_frame))
        self.refresh()

    def _on_key_selected(self, local_frame: int):
        self._selected_frame = int(local_frame)
        self._on_timeline_seek(local_frame)

    def _on_key_moved(self, old_frame: int, new_frame: int):
        clip = self._clip()
        if clip is None or old_frame == new_frame or self.window.project.is_track_edit_locked(clip.track):
            return
        if self._prop == 'motion':
            keys = [deepcopy(k) for k in clip.motion_keyframes]
            if any(k.frame == new_frame for k in keys):
                return
            for i, k in enumerate(keys):
                if k.frame == old_frame:
                    keys[i] = replace(k, frame=int(new_frame))
                    break
            keys.sort(key=lambda k: k.frame)
            self._selected_frame = int(new_frame)
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, motion_keyframes=keys))
        elif self._prop == 'gain':
            new_sample = self._frame_to_sample(new_frame)
            keys = [deepcopy(k) for k in clip.audio_gain_keyframes]
            if any(k.sample == new_sample for k in keys):
                return
            for i, k in enumerate(keys):
                if self._sample_to_frame(k.sample) == old_frame:
                    keys[i] = replace(k, sample=new_sample)
                    break
            keys.sort(key=lambda k: k.sample)
            self._selected_frame = int(new_frame)
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, audio_gain_keyframes=keys))
        elif self._prop == 'mask':
            mask = deepcopy(clip.mask)
            if any(k.frame == new_frame for k in mask.center_keys):
                return
            for i, k in enumerate(mask.center_keys):
                if k.frame == old_frame:
                    mask.center_keys[i] = replace(k, frame=int(new_frame))
                    break
            mask.center_keys.sort(key=lambda k: k.frame)
            self._selected_frame = int(new_frame)
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, mask=mask))

    def add_key_at_playhead(self):
        clip = self._clip()
        if clip is None or self.window.project.is_track_edit_locked(clip.track):
            return
        local = self._local_frame(clip)
        if self._prop == 'motion':
            if not self.window.project.is_video_track(clip.track):
                return
            keys = [deepcopy(k) for k in clip.motion_keyframes if k.frame != local]
            if clip.motion_keyframes:
                x, y, scale, opacity = evaluate_clip_motion(clip.motion_keyframes, local)
            else:
                x, y, scale = float(clip.transform.x), float(clip.transform.y), float(clip.transform.scale)
                opacity = float(clip.composite.opacity)
            interp = format_bezier_interpolation(*self.bezier_canvas.bezier)
            keys.append(ClipMotionKeyframe(
                frame=local, x=x, y=y, scale=scale, opacity=opacity, interpolation=interp,
            ))
            keys.sort(key=lambda k: k.frame)
            self._selected_frame = local
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, motion_keyframes=keys))
        elif self._prop == 'gain':
            sample = self._frame_to_sample(local)
            keys = [deepcopy(k) for k in clip.audio_gain_keyframes if self._sample_to_frame(k.sample) != local]
            gval = evaluate_audio_gain_offset(clip.audio_gain_keyframes, sample) if clip.audio_gain_keyframes else 0.0
            keys.append(AudioGainKeyframe(sample=sample, offset_db=round(float(gval), 2), interpolation='linear'))
            keys.sort(key=lambda k: k.sample)
            self._selected_frame = local
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, audio_gain_keyframes=keys))
        elif self._prop == 'mask':
            from .clip_mask import set_center
            mask = deepcopy(clip.mask)
            if not mask.is_active():
                mask.shape = 'ellipse'
            cx, cy = mask.center_at(local)
            mask = set_center(mask, local, cx, cy)
            self._selected_frame = local
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, mask=mask))

    def remove_key_at_playhead(self):
        clip = self._clip()
        if clip is None or self.window.project.is_track_edit_locked(clip.track):
            return
        frames = self._frames_for_prop(clip)
        local = self._local_frame(clip)
        target = local if local in frames else (self._selected_frame if self._selected_frame in frames else None)
        if target is None:
            return
        if self._prop == 'motion':
            keys = [deepcopy(k) for k in clip.motion_keyframes if k.frame != target]
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, motion_keyframes=keys))
        elif self._prop == 'gain':
            keys = [deepcopy(k) for k in clip.audio_gain_keyframes if self._sample_to_frame(k.sample) != target]
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, audio_gain_keyframes=keys))
        elif self._prop == 'mask':
            mask = deepcopy(clip.mask)
            mask.center_keys = [k for k in mask.center_keys if k.frame != target]
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, mask=mask))

    def jump_key(self, direction: int):
        clip = self._clip()
        if clip is None:
            return
        frames = self._frames_for_prop(clip)
        if not frames:
            return
        local = self._local_frame(clip)
        if direction < 0:
            cands = [f for f in frames if f < local]
            target = cands[-1] if cands else frames[0]
        else:
            cands = [f for f in frames if f > local]
            target = cands[0] if cands else frames[-1]
        self._selected_frame = target
        self._on_timeline_seek(target)

    def _apply_bezier_preset(self, preset_key: str):
        coords = BEZIER_PRESETS.get(preset_key)
        if coords is None:
            return
        self.bezier_canvas.set_bezier(coords, emit=True)

    def _on_bezier_changed(self, coords: tuple[float, float, float, float]):
        if self._syncing or self._prop != 'motion':
            return
        clip = self._clip()
        if clip is None or not clip.motion_keyframes or self.window.project.is_track_edit_locked(clip.track):
            return
        frames = [k.frame for k in clip.motion_keyframes]
        target = self._selected_frame if self._selected_frame in frames else frames[0]
        interp = format_bezier_interpolation(*coords)
        keys = [deepcopy(k) for k in clip.motion_keyframes]
        changed = False
        for i, k in enumerate(keys):
            if k.frame == target:
                keys[i] = replace(k, interpolation=interp)
                changed = True
                break
        if changed:
            self.window.edit(lambda: self.window.editor.update_clip(clip.id, motion_keyframes=keys))

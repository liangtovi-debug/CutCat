"""Obsidian Studio dialog for one-click Beat-Synced AMV cuts & Cubic-Bezier motion."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from .beat_amv import (
    AMV_STYLE_CURVES,
    extract_beat_marker_frames,
    select_beat_cut_frames,
)
from .i18n import tr
from .ui_bezier_editor import BezierCurveCanvas


class AMVBeatSyncDialog(QDialog):
    """One-click beat-cut & Cubic-Bezier rhythm motion dialog (single atomic Undo)."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.setObjectName('amvBeatSyncDialog')
        self.setWindowTitle(tr('Beat-Sync AMV Studio'))
        self.setMinimumWidth(560)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Header banner
        header = QFrame()
        header.setStyleSheet(
            'QFrame { background: #171525; border: 1px solid #2b2842; border-radius: 10px; }'
        )
        hb = QHBoxLayout(header)
        hb.setContentsMargins(12, 10, 12, 10)
        self.beat_status_label = QLabel('')
        self.beat_status_label.setWordWrap(True)
        self.beat_status_label.setStyleSheet('border: none; color: #e6e3f7; font-weight: 600;')
        hb.addWidget(self.beat_status_label, 1)
        self.detect_beats_btn = QPushButton(tr('Detect audio beats'))
        self.detect_beats_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_beats_btn.clicked.connect(self._detect_soundtrack_beats)
        hb.addWidget(self.detect_beats_btn)
        root.addWidget(header)

        # Body: left controls, right live Bezier curve preview
        body = QHBoxLayout()
        body.setSpacing(14)

        left = QWidget()
        form = QFormLayout(left)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)

        self.soundtrack_combo = QComboBox()
        self.soundtrack_combo.setObjectName('amvSoundtrackChoice')
        self.soundtrack_combo.setAccessibleName(tr('Beat source'))
        self.soundtrack_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.soundtrack_combo.setMinimumContentsLength(16)
        form.addRow(tr('Beat source'), self.soundtrack_combo)

        self.scope_combo = QComboBox()
        self.scope_combo.addItem(tr('Selected video clip(s)'), 'selected')
        self.scope_combo.addItem(tr('All video clips on V1'), 'v1_all')
        self.scope_combo.currentIndexChanged.connect(self._refresh_summary)
        form.addRow(tr('Target clips'), self.scope_combo)

        self.cadence_combo = QComboBox()
        self.cadence_combo.addItem(tr('Every beat (fast AMV cuts)'), 1)
        self.cadence_combo.addItem(tr('Every 2 beats (standard rhythm)'), 2)
        self.cadence_combo.addItem(tr('Every 4 beats (lyrical / slow)'), 4)
        self.cadence_combo.addItem(tr('Do not split (motion only)'), 0)
        self.cadence_combo.setCurrentIndex(1)  # Default: every 2 beats
        self.cadence_combo.currentIndexChanged.connect(self._refresh_summary)
        form.addRow(tr('Beat split cadence'), self.cadence_combo)

        self.style_combo = QComboBox()
        self.style_combo.addItem(tr('Zoom Punch · Expo Whip'), 'zoom_punch')
        self.style_combo.addItem(tr('Whip Pan · Snap Punch'), 'whip_pan')
        self.style_combo.addItem(tr('Elastic Bounce · Overshoot'), 'elastic_bounce')
        self.style_combo.addItem(tr('Cinematic Breath · Smooth'), 'cinematic_breath')
        self.style_combo.addItem(tr('No motion (beat cuts only)'), 'none')
        self.style_combo.currentIndexChanged.connect(self._on_style_changed)
        form.addRow(tr('Bezier rhythm motion'), self.style_combo)

        self.intensity_spin = QDoubleSpinBox()
        self.intensity_spin.setRange(0.25, 1.50)
        self.intensity_spin.setSingleStep(0.10)
        self.intensity_spin.setDecimals(2)
        self.intensity_spin.setValue(1.00)
        self.intensity_spin.setSuffix(' ×')
        self.intensity_spin.setKeyboardTracking(False)
        self.intensity_spin.valueChanged.connect(self._refresh_summary)
        form.addRow(tr('Motion intensity'), self.intensity_spin)

        self.fx_combo = QComboBox()
        self.fx_combo.addItem(tr('No extra clip FX'), 'none')
        self.fx_combo.addItem(tr('Beat RGB Split Pulse (alternating)'), 'rgb_pulse')
        self.fx_combo.addItem(tr('35mm Cinema Film Grain'), 'cinema_grain')
        self.fx_combo.addItem(tr('AMV Pro · Film Grain + Beat RGB Split'), 'amv_pro')
        self.fx_combo.addItem(tr('Portrait Beauty · Soften'), 'portrait_glow')
        self.fx_combo.currentIndexChanged.connect(self._refresh_summary)
        form.addRow(tr('Beat clip style FX'), self.fx_combo)

        body.addWidget(left, 1)

        # Right live Bezier spline card
        curve_box = QFrame()
        curve_box.setStyleSheet(
            'QFrame { background: #141220; border: 1px solid #2b2842; border-radius: 10px; }'
        )
        cb = QVBoxLayout(curve_box)
        cb.setContentsMargins(10, 8, 10, 8)
        cb.setSpacing(6)
        curve_title = QLabel(tr('Easing curve preview'))
        curve_title.setStyleSheet('border: none; color: #b7b1d6; font-size: 11px; font-weight: 600;')
        cb.addWidget(curve_title)
        self.curve_canvas = BezierCurveCanvas(self)
        self.curve_canvas.setFixedSize(164, 136)
        self.curve_canvas.setEnabled(False)  # Display-only preview of preset curve
        cb.addWidget(self.curve_canvas, 0, Qt.AlignmentFlag.AlignCenter)
        self.curve_readout = QLabel('')
        self.curve_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.curve_readout.setStyleSheet('border: none; color: #a589ff; font-family: Consolas, monospace; font-size: 11px;')
        cb.addWidget(self.curve_readout)
        body.addWidget(curve_box, 0)

        root.addLayout(body)

        # Summary & action buttons
        self.summary_label = QLabel('')
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            'background: #1c1930; border: 1px solid #352f59; border-radius: 8px; '
            'padding: 8px 10px; color: #dcd8f5;'
        )
        root.addWidget(self.summary_label)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel_btn = QPushButton(tr('Cancel'))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr('Apply Beat-Sync AMV'))
        self.apply_btn.setProperty('primary', True)
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.clicked.connect(self._apply)
        actions.addWidget(cancel_btn)
        actions.addWidget(self.apply_btn)
        root.addLayout(actions)

        self._populate_soundtracks()
        self.soundtrack_combo.currentIndexChanged.connect(self._refresh_summary)

        # Default scope: selected if a video clip is selected, else V1 all
        if not self._resolve_target_clips('selected'):
            self.scope_combo.setCurrentIndex(1)
        self._on_style_changed()
        self._refresh_summary()

    def _resolve_target_clips(self, scope: str | None = None) -> list:
        project = self.window.project
        media_by_id = {m.id: m for m in project.media}
        mode = scope or self.scope_combo.currentData()
        if mode == 'selected':
            ids = set(getattr(self.window, 'selected_clip_ids', ()))
            single = self.window.selected_clip()
            if single is not None:
                ids.add(single.id)
            clips = [
                c for c in project.clips
                if c.id in ids and project.is_video_track(c.track)
                and c.media_id in media_by_id and media_by_id[c.media_id].has_video
            ]
        else:
            v1 = project.video_tracks[0] if project.video_tracks else 0
            clips = [
                c for c in project.clips
                if c.track == v1 and c.media_id in media_by_id and media_by_id[c.media_id].has_video
            ]
        clips.sort(key=lambda c: (c.track, c.start, c.id))
        return clips

    def _available_soundtracks(self):
        project = self.window.project
        media = {m.id: m for m in project.media if m.has_audio}
        return sorted(
            ((clip, media[clip.media_id]) for clip in project.clips
             if clip.source_audio_enabled and clip.media_id in media),
            key=lambda item: (not project.is_audio_track(item[0].track), item[0].muted,
                              item[0].start, project.track_row_index(item[0].track), item[0].id),
        )

    def _populate_soundtracks(self):
        from .ui import timecode

        project = self.window.project
        sources = self._available_soundtracks()
        combo = self.soundtrack_combo
        for clip, media in sources:
            track = self.window.timeline._track_display_label(clip.track)
            combo.addItem(f'{track} · {media.name} · {timecode(clip.start, project)}', clip.id)
        legacy, _ = extract_beat_marker_frames(project, legacy_only=True)
        if legacy:
            combo.addItem(tr('Legacy beat markers (no source)'), '')
        selected = self.window.selected_clip()
        if selected is not None and (project.is_audio_track(selected.track) or not any(
                project.is_audio_track(clip.track) for clip, _ in sources)):
            index = combo.findData(selected.id)
            if index >= 0:
                combo.setCurrentIndex(index)
        # Keep old single-source projects usable without assigning ownership
        # to markers that were saved before the project tracked it.
        if legacy and len(sources) <= 1 and not any(
                marker.soundtrack_clip_id is not None for marker in project.timeline_markers):
            combo.setCurrentIndex(combo.findData(''))
        if not combo.count():
            combo.addItem(tr('No soundtrack on the timeline'), None)
            combo.setEnabled(False)

    def _chosen_soundtrack_clip(self):
        owner = self.soundtrack_combo.currentData()
        if not owner:
            return None
        project = self.window.project
        clip = next((item for item in project.clips if item.id == owner), None)
        if clip is not None and clip.source_audio_enabled and any(
                m.id == clip.media_id and m.has_audio for m in project.media):
            return clip
        return None

    def _chosen_beats(self):
        project = self.window.project
        if self.soundtrack_combo.currentData() == '':
            return extract_beat_marker_frames(project, legacy_only=True)
        source = self._chosen_soundtrack_clip()
        if source is None:
            return [], None
        return extract_beat_marker_frames(project, soundtrack_clip_id=source.id)

    def _detect_soundtrack_beats(self):
        clip = self._chosen_soundtrack_clip()
        if clip is None:
            QMessageBox.warning(self, tr('Beat-Sync AMV Studio'), tr('No clip with an audio stream was found on the timeline.'))
            return
        from .audio_beat import detect_clip_beats
        try:
            res = detect_clip_beats(self.window.project, clip)
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, tr('Beat-Sync AMV Studio'), str(exc))
            return
        if not res.beat_frames:
            QMessageBox.information(self, tr('Beat-Sync AMV Studio'), tr('No distinct beats detected in the selected clip.'))
            return
        self.window.edit(lambda: self.window.editor.add_beat_markers(
            res.beat_frames, res.bpm, clip_start=clip.start,
            clip_end=clip.end, soundtrack_clip_id=clip.id,
        ))
        self._refresh_summary()

    def _on_style_changed(self):
        style = self.style_combo.currentData()
        pts = AMV_STYLE_CURVES.get(style)
        if pts is not None:
            self.curve_canvas.set_bezier(pts)
            self.curve_readout.setText(f'({pts[0]:.2f}, {pts[1]:.2f}, {pts[2]:.2f}, {pts[3]:.2f})')
            self.intensity_spin.setEnabled(True)
        else:
            self.curve_canvas.set_bezier((0.0, 0.0, 1.0, 1.0))
            self.curve_readout.setText(tr('Linear / None'))
            self.intensity_spin.setEnabled(False)
        self._refresh_summary()

    def _refresh_summary(self):
        beat_frames, bpm = self._chosen_beats()
        if beat_frames:
            bpm_text = f' · ~{int(round(bpm))} BPM' if bpm else ''
            self.beat_status_label.setText(
                tr('{count} timeline beat markers ready{bpm}', count=len(beat_frames), bpm=bpm_text)
            )
        elif self._chosen_soundtrack_clip() is not None:
            self.beat_status_label.setText(
                tr('No beat markers for this source. Detect audio beats to use it.')
            )
        else:
            self.beat_status_label.setText(tr('No beat source is available. Add a soundtrack to the timeline.'))
        self.detect_beats_btn.setEnabled(self._chosen_soundtrack_clip() is not None)

        targets = self._resolve_target_clips()
        cadence = int(self.cadence_combo.currentData())
        style = self.style_combo.currentData()
        fx_style = self.fx_combo.currentData()
        total_cuts = 0
        if cadence > 0 and beat_frames:
            for clip in targets:
                total_cuts += len(select_beat_cut_frames(beat_frames, clip.start, clip.end, cadence=cadence))
        final_segments = len(targets) + total_cuts

        can_apply = bool(targets) and (total_cuts > 0 or style != 'none' or fx_style != 'none')
        self.apply_btn.setEnabled(can_apply)
        fx_suffix = (
            tr(' + "{fx}"', fx=self.fx_combo.currentText())
            if fx_style != 'none' else ''
        )
        if not targets:
            self.summary_label.setText(tr('Add or select at least one video clip on the timeline to continue.'))
        elif total_cuts > 0 and style != 'none':
            self.summary_label.setText(tr(
                'Plan: split into {segments} beat-synced clips ({cuts} cuts) and apply "{style}" Cubic-Bezier motion{fx} (single Undo step).',
                segments=final_segments, cuts=total_cuts, style=self.style_combo.currentText(), fx=fx_suffix,
            ))
        elif total_cuts > 0:
            self.summary_label.setText(tr(
                'Plan: split into {segments} beat-synced clips ({cuts} cuts){fx} (single Undo step).',
                segments=final_segments, cuts=total_cuts, fx=fx_suffix,
            ))
        elif style != 'none' or fx_style != 'none':
            desc = self.style_combo.currentText() if style != 'none' else self.fx_combo.currentText()
            self.summary_label.setText(tr(
                'Plan: apply "{style}" to {segments} video clip(s) without splitting (single Undo step).',
                segments=final_segments, style=desc + (fx_suffix if style != 'none' else ''),
            ))
        else:
            self.summary_label.setText(tr('Detect beats or choose a motion preset to generate a Beat-Sync AMV edit.'))

    def _apply(self):
        targets = self._resolve_target_clips()
        if not targets:
            return
        beat_frames, _ = self._chosen_beats()
        cadence = int(self.cadence_combo.currentData())
        style = self.style_combo.currentData()
        fx_style = self.fx_combo.currentData()
        intensity = float(self.intensity_spin.value())
        clip_ids = [c.id for c in targets]
        result = self.window.edit(lambda: self.window.editor.apply_beat_amv_cuts_and_motion(
            clip_ids,
            beat_frames=beat_frames,
            cadence=cadence,
            motion_style=style,
            intensity=intensity,
            fx_style=fx_style,
        ))
        if result:
            self.window.select_clip(result[0].id)
            self.window.statusBar().showMessage(
                tr('Applied Beat-Sync AMV across {count} clip(s). Press Ctrl+Z to undo in one step.',
                   count=len(result)),
                8000,
            )
            self.accept()

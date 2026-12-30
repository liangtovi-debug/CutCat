"""Explicit, non-destructive delivery-profile selection before the filename.

The chooser never starts a render or changes project data.  A profile is exposed
only after backend validation and an explicit accept; closing/canceling exposes
no selection.  Preview quality is deliberately described separately.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import sys

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtWidgets import QDialogButtonBox, QHBoxLayout, QStyle, QStyleOptionComboBox, QVBoxLayout

from .color_output import (AV1_8BIT, H264_8BIT, H264_HW_8BIT, HEVC_8BIT, HEVC_HW_8BIT, PRORES_10BIT,
                           AV1_TARGET_BITRATE_DISABLED, BITRATE_ERROR, BITRATE_PROFILES, CUSTOM_SIZE_ERROR,
                           HEVC_MAIN10, HEVC_MAIN10_SW, MAIN10_CPU_UNAVAILABLE, MAIN10_UNAVAILABLE,
                           PRORES_RANGE_ERROR, detect_main10_encoder, validate_main10_rate,
                           av1_target_bitrate_blocked,
                           UHD_LANDSCAPE, UHD_PORTRAIT, UHD8_LANDSCAPE, ExportSettings,
                           validate_8k_timing,
                           validate_delivery_size, validate_export_profile, validate_video_bitrate)
from .export_bitrate_matrix import recommend_export_bitrates
from .export_timing import EXPORT_FPS, ExportTiming
from .i18n import locale_events, tr, tr_error
# Keep the optional catalog visible to frozen-app dependency collection.
from .i18n_catalog_color_foundation import VALIDATION_MESSAGES
from .i18n_widgets import (QCheckBox, QComboBox, QDialog, QGroupBox, QLabel, QLineEdit, QPushButton,
                           QScrollArea, QWidget)
from .media import ffmpeg_binary
from .ui_style import apply_ui_layout_tokens


_MAIN10_PROFILES = (HEVC_MAIN10.key, HEVC_MAIN10_SW.key)
_MAIN10_PROBES = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-main10')
_MAIN10_DRAFTS = 'Clear the custom bitrate and optical flow settings to use HEVC Main 10.'
_OUTPUT_RATES = {str(rate): rate for _, rate in EXPORT_FPS}
_OUTPUT_SIZES = {'3840x2160': UHD_LANDSCAPE, '2160x3840': UHD_PORTRAIT, '7680x4320': UHD8_LANDSCAPE}


def _note(text='', *, secondary=False):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if secondary:
        label.setProperty('secondaryText', True)
    return label


class ExportProfileDialog(QDialog):
    """Choose an SDR export; ``selected_profile`` is None until accepted."""

    def __init__(self, project, parent=None, *, include_resolution=False, marked_range=None):
        super().__init__(parent)
        self.project = project
        self._marked_range = marked_range if (
            isinstance(marked_range, tuple) and len(marked_range) == 2
            and marked_range[0] is not None and marked_range[1] is not None
            and marked_range[0] < marked_range[1]
        ) else None
        self.range_only_choice = None
        self._range_requested = self._marked_range is not None
        self.selected_profile: str | None = None
        self.selected_settings: ExportSettings | None = None
        self._finished = False
        self._validation_error: ValueError | None = None
        self.setWindowTitle(tr('Choose export format'))
        self.setModal(True)
        self.output_size_choice = None
        self.output_rate_choice = None
        self.optical_flow_choice = None
        self._optical_flow_requested = False
        self.video_bitrate = None
        self.bitrate_preset_choice = None
        self.main10_reset = None
        self._main10_probe = None
        self._probe_timer = QTimer(self)
        self._probe_timer.setInterval(30)
        self._probe_timer.timeout.connect(self._check_main10_result)
        self.setMinimumSize(380, 360)
        self.resize(640, 580)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(12)
        heading = _note(tr('Export color and quality'))
        heading.setProperty('sectionHeading', True)
        layout.addWidget(heading)
        if include_resolution:
            size_label = QLabel(tr('Output resolution'))
            self.output_size_choice = QComboBox()
            self.output_size_choice.setObjectName('exportOutputSize')
            self.output_size_choice.setAccessibleName(tr('Output resolution'))
            size_label.setBuddy(self.output_size_choice)
            self.output_size_choice.addItem(tr('Match project ({width} × {height})',
                                              width=project.width, height=project.height), None)
            self.output_size_choice.addItem(tr('4K landscape (3840 × 2160)'), '3840x2160')
            self.output_size_choice.addItem(tr('4K portrait (2160 × 3840)'), '2160x3840')
            self.output_size_choice.addItem(tr('Custom size'), 'custom')
            self.output_size_choice.addItem(tr('8K landscape (7680 × 4320, H.265 only)'), '7680x4320')
            layout.addWidget(size_label)
            layout.addWidget(self.output_size_choice)
            self.custom_size_fields = QWidget()
            fields = QHBoxLayout(self.custom_size_fields)
            fields.setContentsMargins(0, 0, 0, 0)
            self.custom_width = self._dimension_field(fields, tr('Width (px)'), 'exportCustomWidth', project.width)
            self.custom_height = self._dimension_field(fields, tr('Height (px)'), 'exportCustomHeight', project.height)
            layout.addWidget(self.custom_size_fields)
            self.uhd8_note = _note(tr('8K upscales up to a 4K project. It adds no source detail; requires H.265, up to 30 fps and automatic quality.'), secondary=True)
            layout.addWidget(self.uhd8_note)
            layout.addWidget(_note(tr('The whole picture fits without cropping or stretching. A different aspect ratio adds black bars.'), secondary=True))
        layout.addWidget(_note(tr('Choose the delivery format, then choose a new filename. Your project and source files stay unchanged.'), secondary=True))

        scroll = self._profile_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)
        if include_resolution:
            rate_label = QLabel(tr('Export frame rate'))
            self.output_rate_choice = QComboBox()
            self.output_rate_choice.setObjectName('exportFrameRate')
            self.output_rate_choice.setAccessibleName(tr('Export frame rate'))
            rate_label.setBuddy(self.output_rate_choice)
            self.output_rate_choice.addItem(tr('Match project ({fps} fps)', fps=f'{float(project.fps):g}'), None)
            for label, rate in EXPORT_FPS:
                self.output_rate_choice.addItem(tr('{fps} fps', fps=label), str(rate))
            body.addWidget(rate_label)
            body.addWidget(self.output_rate_choice)
            self.optical_flow_choice = QCheckBox(tr('Optical flow'))
            self.optical_flow_choice.setObjectName('exportOpticalFlow')
            body.addWidget(self.optical_flow_choice)
            self.flow_note = _note(secondary=True)
            body.addWidget(self.flow_note)
        group = QGroupBox(tr('Delivery format'))
        group_layout = QVBoxLayout(group)
        group_layout.setSpacing(10)
        self.profile_choice = QComboBox()
        self.profile_choice.setObjectName('exportProfileChoice')
        self.profile_choice.setAccessibleName(tr('Delivery format'))
        self.profile_choice.addItem(tr('H.264 · 8-bit SDR · MP4 (default)'), H264_8BIT.key)
        self.profile_choice.addItem(tr('ProRes 422 HQ · 10-bit SDR · MOV'), PRORES_10BIT.key)
        self.profile_choice.addItem(tr('H.264 · GPU Hardware Accelerated · MP4'), H264_HW_8BIT.key)
        self.profile_choice.addItem(tr('H.265 (HEVC) · GPU Hardware Accelerated · MP4'), HEVC_HW_8BIT.key)
        self.profile_choice.addItem(tr('H.265 (HEVC) · 8-bit SDR · MP4'), HEVC_8BIT.key)
        self.profile_choice.addItem(tr('AV1 · 8-bit SDR · MP4'), AV1_8BIT.key)
        if sys.platform == 'darwin':
            self.profile_choice.addItem(tr('HEVC Main 10 · VideoToolbox · MP4'), HEVC_MAIN10.key)
            self.profile_choice.addItem(tr('HEVC Main 10 · CPU · MP4'), HEVC_MAIN10_SW.key)
        self.profile_choice.setCurrentIndex(0)
        group_layout.addWidget(self.profile_choice)
        if self._marked_range is not None:
            r_start, r_end = self._marked_range
            self.range_only_choice = QCheckBox(
                tr('Export marked range only (I → O: f{start}–f{end}, {count} frames)',
                   start=r_start, end=r_end - 1, count=r_end - r_start)
            )
            self.range_only_choice.setObjectName('exportMarkedRangeOnly')
            self.range_only_choice.setChecked(self._range_requested)
            self.range_only_choice.toggled.connect(self._remember_range)
            group_layout.addWidget(self.range_only_choice)
        if include_resolution:
            preset_label = QLabel(tr('Bitrate preset'))
            self.bitrate_preset_choice = QComboBox()
            self.bitrate_preset_choice.setObjectName('exportBitratePreset')
            self.bitrate_preset_choice.setAccessibleName(tr('Bitrate preset'))
            preset_label.setBuddy(self.bitrate_preset_choice)
            self.bitrate_preset_choice.addItem(tr('Automatic (CRF)'), 'auto')
            self.bitrate_preset_choice.addItem(tr('Low (smaller file)'), 'low')
            self.bitrate_preset_choice.addItem(tr('Recommended (balanced)'), 'recommended')
            self.bitrate_preset_choice.addItem(tr('High (detail priority)'), 'high')
            self.bitrate_preset_choice.currentIndexChanged.connect(self._apply_bitrate_preset)
            group_layout.addWidget(preset_label)
            group_layout.addWidget(self.bitrate_preset_choice)
            self.video_bitrate = self._dimension_field(group_layout, tr('Target video bitrate (Mbps)'),
                                                        'exportVideoBitrate', '')
            self.video_bitrate.setPlaceholderText(tr('Automatic'))
            self.bitrate_note = _note(tr('Leave blank for automatic quality. The target is not a fixed bitrate or file size.'), secondary=True)
            group_layout.addWidget(self.bitrate_note)
            self.av1_bitrate_note = _note(tr('A target bitrate uses faster AV1 encoding, which can trade image detail for bitrate control.'), secondary=True)
            group_layout.addWidget(self.av1_bitrate_note)
            self.main10_reset = QPushButton(tr('Reset bitrate and optical flow'))
            self.main10_reset.setAutoDefault(False)
            self.main10_reset.clicked.connect(self._reset_main10_drafts)
            group_layout.addWidget(self.main10_reset)
        self.profile_detail = _note()
        group_layout.addWidget(self.profile_detail)
        self.profile_limits = _note()
        group_layout.addWidget(self.profile_limits)
        self.effect_note = _note(secondary=True)
        self.effect_note.setObjectName('exportEffectPrecision')
        group_layout.addWidget(self.effect_note)
        self.vignette_shape_note = _note(tr('Vignette radius / feather: 0.25–2; defaults 1 / 1 keep the original shape. Larger radius protects a wider center; higher feather spreads darkening inward. Preview / H.264 keep the legacy 8-bit path at defaults and use RGB8 for changed shapes; ProRes uses RGB16. These paths are not bit-identical. Shape processing is CPU-based and can be slow.'), secondary=True)
        self.vignette_shape_note.setObjectName('exportVignetteShape')
        self.vignette_shape_note.setVisible(any(effect.kind == 'vignette'
            for clip in project.clips for effect in clip.effects))
        group_layout.addWidget(self.vignette_shape_note)
        self.graphics_note = _note(secondary=True)
        self.graphics_note.setObjectName('exportGraphicsPrecision')
        group_layout.addWidget(self.graphics_note)
        body.addWidget(group)

        self.preview_note = _note(tr('Preview is an 8-bit H.264 proxy, even when exporting 10-bit. It is not a 10-bit output or display check; display calibration is not verified.'), secondary=True)
        body.addWidget(self.preview_note)
        self.validation_notice = _note()
        self.validation_notice.setObjectName('exportProfileValidation')
        self.validation_notice.setAccessibleName(tr('Export validation'))
        self.validation_notice.hide()
        body.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        # Keep a failed validation next to Continue, not below a scroll fold.
        layout.addWidget(self.validation_notice)

        self.buttons = QDialogButtonBox()
        self.continue_button = QPushButton(tr('Choose export filename…'))
        self.continue_button.setObjectName('primary')
        self.continue_button.setDefault(True)
        self.cancel_button = QPushButton(tr('Cancel'))
        self.cancel_button.setAutoDefault(False)
        self.buttons.addButton(self.continue_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(self.cancel_button, QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.profile_choice.currentIndexChanged.connect(self._profile_changed)
        if self.output_size_choice is not None:
            self.output_size_choice.currentIndexChanged.connect(self._profile_changed)
            self.custom_width.textChanged.connect(self._profile_changed)
            self.custom_height.textChanged.connect(self._profile_changed)
        if self.video_bitrate is not None:
            self.video_bitrate.textChanged.connect(self._clear_validation)
        if self.output_rate_choice is not None:
            self.output_rate_choice.currentIndexChanged.connect(self._profile_changed)
            self.optical_flow_choice.toggled.connect(self._remember_optical_flow)
            locale_events.changed.connect(self._update_optical_flow)
        locale_events.changed.connect(self._refresh_error)
        locale_events.changed.connect(self._fit_profile_controls)
        self._profile_changed()
        apply_ui_layout_tokens(self)

    @staticmethod
    def _dimension_field(layout, title, name, initial):
        label = QLabel(title)
        field = QLineEdit()
        field.setObjectName(name)
        field.setAccessibleName(title)
        field.setText(str(initial))
        label.setBuddy(field)
        layout.addWidget(label)
        layout.addWidget(field)
        return field

    def _selected_size(self):
        key = self.output_size_choice.currentData() if self.output_size_choice is not None else None
        if key != 'custom':
            return _OUTPUT_SIZES.get(key)
        values = [field.text().strip() for field in (self.custom_width, self.custom_height)]
        if any(not s or len(s) > 4 or not s.isascii() or not s.isdecimal() for s in values):
            raise ValueError(CUSTOM_SIZE_ERROR)
        size = tuple(map(int, values))
        validate_delivery_size(size)
        return size

    @staticmethod
    def _bitrate_supported(profile, size):
        return profile in BITRATE_PROFILES and size != UHD8_LANDSCAPE

    def _selected_bitrate(self, profile, size):
        if self.video_bitrate is None or not self._bitrate_supported(profile, size):
            return None
        value = self.video_bitrate.text().strip()
        if not value:
            return None
        if not re.fullmatch(r'[0-9]{1,3}(?:[.,][0-9]{1,3})?', value):
            raise ValueError(BITRATE_ERROR)
        whole, _, decimals = value.replace(',', '.').partition('.')
        kbps = int(whole) * 1000 + int(decimals.ljust(3, '0'))
        validate_video_bitrate(profile, kbps)
        return kbps

    def _main10_has_drafts(self):
        return (self.profile_choice.currentData() in _MAIN10_PROFILES
                and self.video_bitrate is not None
                and bool(self.video_bitrate.text().strip() or self._optical_flow_requested))

    def _reset_main10_drafts(self):
        self._optical_flow_requested = False
        if self.bitrate_preset_choice is not None:
            with QSignalBlocker(self.bitrate_preset_choice):
                self.bitrate_preset_choice.setCurrentIndex(0)
        self.video_bitrate.clear()
        self._profile_changed()

    def _effective_export_dims_and_fps(self) -> tuple[int, int, float]:
        w, h = int(self.project.width), int(self.project.height)
        if self.output_size_choice is not None:
            key = self.output_size_choice.currentData()
            if key == 'custom':
                try:
                    w = max(32, int(self.custom_width.text().strip()))
                    h = max(32, int(self.custom_height.text().strip()))
                except (ValueError, AttributeError):
                    pass
            elif key in _OUTPUT_SIZES:
                w, h = _OUTPUT_SIZES[key]
        fps = float(self.project.fps)
        if self.output_rate_choice is not None:
            rkey = self.output_rate_choice.currentData()
            if rkey in _OUTPUT_RATES:
                fps = float(_OUTPUT_RATES[rkey])
        return w, h, fps

    def _apply_bitrate_preset(self, *_):
        if self.bitrate_preset_choice is None or self.video_bitrate is None:
            return
        tier = self.bitrate_preset_choice.currentData()
        if tier == 'auto':
            self.video_bitrate.clear()
            return
        profile = self.profile_choice.currentData()
        size = _OUTPUT_SIZES.get(self.output_size_choice.currentData()) if self.output_size_choice is not None else None
        if not self._bitrate_supported(profile, size) or av1_target_bitrate_blocked(profile):
            return
        w, h, fps = self._effective_export_dims_and_fps()
        rec = recommend_export_bitrates(w, h, fps, profile)
        self.video_bitrate.setText(rec.formatted_mbps(tier))

    def _remember_range(self, checked):
        if self.range_only_choice.isEnabled():
            self._range_requested = checked
            self._clear_validation()

    def _remember_optical_flow(self, checked):
        if self.optical_flow_choice.isEnabled():
            self._optical_flow_requested = checked
            self._clear_validation()

    def _update_optical_flow(self, *_):
        if self.optical_flow_choice is None:
            return
        rate = _OUTPUT_RATES.get(self.output_rate_choice.currentData())
        try:
            size = self._selected_size()
            error = ExportTiming(rate).optical_flow_error(self.project, self.profile_choice.currentData(), size)
        except ValueError:
            error = CUSTOM_SIZE_ERROR
        self.optical_flow_choice.setEnabled(error is None)
        # Show only the effective value without discarding the user's draft.
        with QSignalBlocker(self.optical_flow_choice):
            self.optical_flow_choice.setChecked(error is None and self._optical_flow_requested)
        self.flow_note.setText(tr(error or 'Optical flow generates intermediate frames. It can be slow and may distort complex motion. Audio timing is unchanged.'))

    def _profile_changed(self, *_):
        if self.output_size_choice is not None:
            self.custom_size_fields.setVisible(self.output_size_choice.currentData() == 'custom')
            self.uhd8_note.setVisible(self.output_size_choice.currentData() == '7680x4320')
        self._update_optical_flow()
        if self.video_bitrate is not None:
            supported = self._bitrate_supported(self.profile_choice.currentData(),
                                                _OUTPUT_SIZES.get(self.output_size_choice.currentData()))
            self.video_bitrate.setEnabled(supported)
            if self.bitrate_preset_choice is not None:
                preset_ok = supported and not av1_target_bitrate_blocked(self.profile_choice.currentData())
                self.bitrate_preset_choice.setEnabled(preset_ok)
                if preset_ok and self.bitrate_preset_choice.currentData() != 'auto':
                    self._apply_bitrate_preset()
            self.bitrate_note.setVisible(supported)
            self.av1_bitrate_note.setVisible(supported and self.profile_choice.currentData() == AV1_8BIT.key)
            if av1_target_bitrate_blocked(self.profile_choice.currentData()):
                self.av1_bitrate_note.setText(tr(AV1_TARGET_BITRATE_DISABLED))
        if self.range_only_choice is not None:
            can_range = self.profile_choice.currentData() != PRORES_10BIT.key
            self.range_only_choice.setEnabled(can_range)
            # A format change must not silently turn a marked export into a full one.
            with QSignalBlocker(self.range_only_choice):
                self.range_only_choice.setChecked(can_range and self._range_requested)
        self._clear_validation()
        if self.profile_choice.currentData() == PRORES_10BIT.key:
            self.profile_detail.setText(tr('SDR Rec.709 only. The graded RGB16 cache clamps values to 0–1, then the export converts to 10-bit YUV 4:2:2. This is not HDR or an unbounded floating-point master.'))
            self.profile_limits.setText(tr('Existing basic captions and verified static PNG stickers are supported without reducing the background video to 8-bit. Gaussian blur and high-precision radial vignette are supported in native RGB16. Negative, monochrome, saturation boost and sepia tone also work in RGB16 on clips and FX tracks. Runtime checks require working 10-bit drawtext for captions, 10-bit overlay for stickers and RGB16 effects. Failures block export; there is no silent fallback. Animated sticker packs and unverified clip effects remain blocked. Disable them or choose H.264. ProRes files are substantially larger.'))
            self.effect_note.setText(tr('Blur and radial vignette use encoded Rec.709 RGB code values, not linear light or HDR. Blur Sigma: 0–30 project pixels; vignette amount: 0–1. The high-precision radial vignette is not bit-identical to the legacy 8-bit preview. Zero or disabled effects are bypassed. Clip-effect keyframes are not supported. High-bit blur uses conservative CPU processing and may export more slowly. High-precision radial vignette can substantially slow export.'))
            self.effect_note.show()
            self.graphics_note.setText(tr('Sticker artwork is still rendered by Qt into an 8-bit RGBA layer. Legacy gamma-coded SDR numeric appearance is retained, not linear-light blending, sRGB-to-Rec.709 transfer conversion, or ICC/HDR color management.'))
            self.graphics_note.show()
        else:
            self.effect_note.clear()
            self.effect_note.hide()
            self.graphics_note.clear()
            self.graphics_note.hide()
            if self.profile_choice.currentData() in _MAIN10_PROFILES:
                self.profile_detail.setText(tr('H.265 10-bit YUV 4:2:0 in MP4. Output is SDR Rec.709. Apple Log is converted to SDR. HDR and Log passthrough are unavailable.'))
                self.profile_limits.setText(tr('Automatic bitrate, up to 4K UHD and 60 fps. Optical flow is unavailable. The selected encoder must pass verification. An 8-bit source gains no extra detail.'))
                return
            if self.profile_choice.currentData() == HEVC_HW_8BIT.key:
                self.profile_detail.setText(tr('H.265 (HEVC) GPU Accelerated: hardware encoding via NVENC / AMF / QSV / VideoToolbox.'))
                self.profile_limits.setText(tr('Requires a supported GPU driver. Choose CPU H.265 if no compatible GPU encoder is present.'))
                return
            if self.profile_choice.currentData() == H264_HW_8BIT.key:
                self.profile_detail.setText(tr('H.264 GPU Accelerated: hardware encoding via NVENC / AMF / QSV / VideoToolbox.'))
                self.profile_limits.setText(tr('Requires a supported GPU driver. Choose CPU H.264 if no compatible GPU encoder is present.'))
                return
            if self.profile_choice.currentData() == HEVC_8BIT.key:
                self.profile_detail.setText(tr('H.265 (HEVC): 8-bit Rec.709 SDR in MP4. Uses CPU encoding; playback requires HEVC support.'))
                self.profile_limits.setText(tr('Supports up to 4K UHD or 8K landscape at up to 30 fps with automatic quality. No HDR, 10-bit or GPU encoding for this format.'))
                return
            if self.profile_choice.currentData() == AV1_8BIT.key:
                self.profile_detail.setText(tr('AV1: 8-bit Rec.709 SDR in MP4. CPU encoding can be slow; playback requires AV1 support.'))
                self.profile_limits.setText(tr('Supports output up to 4K UHD. No HDR, 10-bit or GPU encoding for this format.'))
                return
            self.profile_detail.setText(tr('Standard SDR Rec.709 delivery: H.264, 8-bit YUV 4:2:0 in MP4. Smaller files for everyday sharing.'))
            self.profile_limits.setText(tr('Uses the existing effects, sticker and caption pipeline. Higher-bit-depth sources are delivered as 8-bit; this profile is not HDR.'))

    def _clear_validation(self, *_):
        # A late probe must never confirm a different choice or a closed dialog.
        self._probe_timer.stop()
        if self._main10_probe is not None:
            self._main10_probe.cancel()
            self._main10_probe = None
        self.continue_button.setEnabled(True)
        if self.main10_reset is not None:
            self.main10_reset.setVisible(self._main10_has_drafts())
        self.selected_profile = self.selected_settings = None
        self._validation_error = None
        self.validation_notice.clear()
        self.validation_notice.hide()

    def _refresh_error(self, *_):
        if self._validation_error is None:
            return
        error = str(self._validation_error)
        detail = tr(error) if error in VALIDATION_MESSAGES else tr_error(self._validation_error)
        self.validation_notice.setText(tr('This export format cannot be used:\n{error}', error=detail))
        self.validation_notice.show()

    def _check_main10_result(self):
        probe = self._main10_probe
        if probe is None or not probe.done():
            return
        self._clear_validation()
        try:
            encoder = probe.result()
        except Exception:
            encoder = None
        software = self.profile_choice.currentData() == HEVC_MAIN10_SW.key
        if encoder != ('libx265' if software else 'hevc_videotoolbox'):
            self._validation_error = ValueError(MAIN10_CPU_UNAVAILABLE if software else MAIN10_UNAVAILABLE)
            self._refresh_error()
            return
        self._accept_settings(main10_checked=True)

    def accept(self):
        self._accept_settings(main10_checked=False)

    def _accept_settings(self, *, main10_checked):
        if self._finished or self._main10_probe is not None:
            return
        profile = self.profile_choice.currentData()
        rate_key = self.output_rate_choice.currentData() if self.output_rate_choice is not None else None
        rate = _OUTPUT_RATES.get(rate_key)
        try:
            if profile == PRORES_10BIT.key and self._range_requested:
                raise ValueError(PRORES_RANGE_ERROR)
            if self._main10_has_drafts():
                raise ValueError(_MAIN10_DRAFTS)
            size = self._selected_size()
            bitrate = self._selected_bitrate(profile, size)
            flow = (self._optical_flow_requested
                    and ExportTiming(rate).optical_flow_error(self.project, profile, size) is None)
            validate_export_profile(self.project, profile, output_size=size)
            timing = ExportTiming(rate, flow)
            validate_8k_timing(self.project, size, timing, bitrate)
            timing.validate_optical_flow(self.project, profile, size)
            if profile in _MAIN10_PROFILES:
                validate_main10_rate(timing.rate(self.project))
                if not main10_checked:
                    self._main10_probe = _MAIN10_PROBES.submit(
                        detect_main10_encoder, ffmpeg_binary(), software=profile == HEVC_MAIN10_SW.key)
                    self._validation_error = None
                    self.validation_notice.setText(tr('Checking the selected HEVC Main 10 encoder…'))
                    self.validation_notice.show()
                    self.continue_button.setEnabled(False)
                    self._probe_timer.start()
                    return
        except ValueError as exc:
            self.selected_profile = self.selected_settings = None
            self._validation_error = exc
            self._refresh_error()
            return
        self.selected_profile = profile
        fw = (
            self._marked_range
            if (self.range_only_choice is not None and self.range_only_choice.isEnabled()
                and self.range_only_choice.isChecked() and self._marked_range is not None)
            else None
        )
        self.selected_settings = ExportSettings(profile, size, rate, flow, bitrate, frame_window=fw)
        self._finished = True
        super().accept()

    def reject(self):
        self._clear_validation()
        self._finished = True
        super().reject()

    def _fit_profile_controls(self, *_):
        # The compact inspector policy ignores combo size hints. Reserve the
        # widest translated delivery option and its native arrow here, including
        # the initial content hint Cocoa may have cached before layout styling.
        combo = self.profile_choice
        option = QStyleOptionComboBox()
        combo.initStyleOption(option)
        metrics = combo.fontMetrics()
        longest = max(metrics.horizontalAdvance(combo.itemText(i)) for i in range(combo.count()))
        styled = combo.style().sizeFromContents(QStyle.ContentsType.CT_ComboBox, option,
                                                QSize(longest, metrics.height()), combo)
        group = combo.parentWidget()
        scroll = self._profile_scroll
        insets = (group.contentsMargins() + group.layout().contentsMargins()
                  + scroll.widget().layout().contentsMargins())
        required = max(styled.width(), combo.minimumSizeHint().width()) + insets.left() + insets.right()
        margins = self.layout().contentsMargins()
        width = (max(required, scroll.widget().minimumSizeHint().width()) + margins.left() + margins.right()
                 + 2 * scroll.frameWidth() + scroll.verticalScrollBar().sizeHint().width())
        limit = self.screen().availableGeometry().width() - 32
        self.setMinimumWidth(max(380, min(width, limit)))

    def showEvent(self, event):
        # A reused dialog must not leak an earlier accepted selection.
        self._finished = False
        if self.optical_flow_choice is not None:
            self._optical_flow_requested = False
            self._update_optical_flow()
        if self.video_bitrate is not None:
            self.video_bitrate.clear()
        self._clear_validation()
        self._fit_profile_controls()
        super().showEvent(event)


def choose_export_profile(project, parent=None) -> str | None:
    """Return a validated profile key, or None on Cancel/Escape/window close.

    Call this before any save-filename dialog or render job.  The render engine
    also validates its snapshot, protecting non-UI callers and later changes.
    """
    dialog = ExportProfileDialog(project, parent)
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.selected_profile
        return None
    finally:
        dialog.deleteLater()


def choose_export_settings(project, parent=None, *, marked_range=None) -> ExportSettings | None:
    """The desktop export entry: validated profile plus optional output size and I/O range."""
    dialog = ExportProfileDialog(project, parent, include_resolution=True, marked_range=marked_range)
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.selected_settings
        return None
    finally:
        dialog.deleteLater()

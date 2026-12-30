"""Tests for the 3-tier export bitrate matrix and ExportProfileDialog integration."""
from fractions import Fraction
import pytest

from lumen.color_output import (
    AV1_8BIT,
    H264_8BIT,
    HEVC_8BIT,
    PRORES_10BIT,
    av1_target_bitrate_blocked,
    validate_video_bitrate,
)
from lumen.export_bitrate_matrix import (
    BITRATE_TIERS,
    FPS_BUCKETS,
    RESOLUTION_TIERS,
    matrix_cell_count,
    nearest_resolution_tier,
    recommend_export_bitrates,
)
from lumen.model import Project


def test_bitrate_matrix_covers_70_h264_h265_cells_and_validates():
    assert matrix_cell_count() == 70
    for profile in (H264_8BIT.key, HEVC_8BIT.key, AV1_8BIT.key):
        for res in RESOLUTION_TIERS:
            w = int(round(res * 16 / 9))
            for fps in FPS_BUCKETS:
                rec = recommend_export_bitrates(w, res, fps, profile)
                assert rec.low_mbps < rec.recommended_mbps < rec.high_mbps
                for tier in BITRATE_TIERS:
                    kbps = rec.kbps_for(tier)
                    if not av1_target_bitrate_blocked(profile):
                        validate_video_bitrate(profile, kbps)


def test_bitrate_matrix_h265_more_efficient_than_h264_and_orientation_invariant():
    land = recommend_export_bitrates(1920, 1080, 30, H264_8BIT.key)
    port = recommend_export_bitrates(1080, 1920, 30, H264_8BIT.key)
    assert land == port
    assert land.resolution_tier == 1080
    assert (land.low_mbps, land.recommended_mbps, land.high_mbps) == (8.0, 12.0, 15.0)

    hevc = recommend_export_bitrates(1920, 1080, 30, HEVC_8BIT.key)
    assert hevc.recommended_mbps < land.recommended_mbps
    assert nearest_resolution_tier(2160, 3840) == 2160


def test_export_profile_dialog_bitrate_preset_updates_field():
    from PySide6.QtWidgets import QApplication
    from lumen.ui_color_export import ExportProfileDialog

    QApplication.instance() or QApplication([])
    project = Project(width=1920, height=1080)
    dlg = ExportProfileDialog(project, include_resolution=True)
    try:
        # Default stays automatic (empty text) to preserve existing defaults
        assert dlg.bitrate_preset_choice.currentData() == 'auto'
        assert dlg.video_bitrate.text() == ''

        # Selecting 'recommended' populates 12 Mbps for 1080p30 H.264
        idx_rec = dlg.bitrate_preset_choice.findData('recommended')
        dlg.bitrate_preset_choice.setCurrentIndex(idx_rec)
        assert dlg.video_bitrate.text() == '12'

        # Switching to H.265 automatically recalculates to 10.2 Mbps
        idx_hevc = dlg.profile_choice.findData(HEVC_8BIT.key)
        dlg.profile_choice.setCurrentIndex(idx_hevc)
        assert dlg.video_bitrate.text() == '10.2'

        # Switching to ProRes disables bitrate preset cleanly
        idx_prores = dlg.profile_choice.findData(PRORES_10BIT.key)
        dlg.profile_choice.setCurrentIndex(idx_prores)
        assert not dlg.bitrate_preset_choice.isEnabled()

        # Switching back to H.264 + 'auto' clears target bitrate
        dlg.profile_choice.setCurrentIndex(dlg.profile_choice.findData(H264_8BIT.key))
        dlg.bitrate_preset_choice.setCurrentIndex(dlg.bitrate_preset_choice.findData('auto'))
        assert dlg.video_bitrate.text() == ''
    finally:
        dlg.close()
        dlg.deleteLater()

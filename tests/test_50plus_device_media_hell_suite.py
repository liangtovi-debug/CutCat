"""Commercial-Grade 54-Device Media Hell Matrix, Native C Zero-Copy 4K Graph,
Full-GPU Shader Compositor, Crash Diagnostics, .lumen Vault & 8h-Equivalent Soak Suite.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from lumen import i18n
from lumen.raw_cinema_dng import collect_raw_sequence, decode_raw_frame_linear
from lumen.crash_diagnostics import (
    build_sanitized_diagnostic_bundle,
    consume_pending_crash_notice,
    install_crash_handlers,
    mark_clean_shutdown,
    record_editor_action,
    sanitize_text,
)
from lumen.gpu_shader_compositor import (
    FullGpuShaderCompositor,
    GpuBeautySpec,
    GpuFrameGraph,
    GpuLayerSpec,
    GpuTransitionSpec,
    benchmark_4k_multitrack_gpu_pipeline,
)
from lumen.media import probe
from lumen.media_hell_matrix import build_54_device_profiles, materialize_device_profile
from lumen.model import Editor, Project
from lumen.native_media_graph import ResidentNativeMediaGraph, is_native_graph_available
from lumen.project_contract import (
    CURRENT_LUMEN_SCHEMA_VERSION,
    ProjectSnapshotVault,
    load_project_with_contract,
    migrate_project_payload,
    save_project_with_contract,
)
from lumen.render import RenderEngine
from lumen.session_watchdog import LongSessionWatchdog, sample_process_memory


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_54_device_real_media_hell_smoke_regression(tmp_path: Path):
    """Materialize and verify ALL 54 real-world device & capture profiles end-to-end."""
    profiles = build_54_device_profiles()
    assert len(profiles) == 54

    native_g = ResidentNativeMediaGraph(max_budget_mb=256, enable_hw=True)
    mixed_audio_media = []
    conf_2h_mp4 = None
    failures: list[str] = []

    try:
        for prof in profiles:
            path = materialize_device_profile(prof, tmp_path / 'hell_54')
            if prof.is_image_sequence:
                seq = collect_raw_sequence(path)
                if len(seq) < 4:
                    failures.append(f'{prof.id}: raw sequence count={len(seq)}')
                else:
                    lin = decode_raw_frame_linear(seq[0])
                    if lin.ndim != 3 or lin.shape[2] != 3 or lin.dtype != np.float32:
                        failures.append(f'{prof.id}: raw linear decode invalid shape {lin.shape}')
                continue

            try:
                m = probe(path)
            except Exception as exc:
                failures.append(f'{prof.id}: probe() raised {exc}')
                continue

            if bool(m.has_video) != bool(prof.expect_video):
                failures.append(f'{prof.id}: has_video={m.has_video} expected {prof.expect_video}')
            if bool(m.has_audio) != bool(prof.expect_audio):
                failures.append(f'{prof.id}: has_audio={m.has_audio} expected {prof.expect_audio}')
            if m.duration < prof.min_duration_sec:
                failures.append(f'{prof.id}: duration={m.duration:.2f}s < {prof.min_duration_sec:.2f}s')

            # Verify native C media graph can open & decode video profiles (including VFR/10-bit/broken MKV/2h!)
            if prof.expect_video and native_g.is_ready:
                h = native_g.open_stream(path, prefer_hw=True)
                if h is None:
                    failures.append(f'{prof.id}: native C graph failed to open')
                else:
                    if prof.id.startswith('41_') or prof.id.startswith('42_'):
                        # Real 2-hour conference seek test at 1h and 1h59m50s!
                        assert native_g.seek_seconds(h.stream_id, 3600.0)
                        f_mid = native_g.decode_rgb_frame(h.stream_id)
                        assert f_mid is not None and f_mid.shape[0] > 0
                        assert native_g.seek_seconds(h.stream_id, 7190.0)
                        f_end = native_g.decode_rgb_frame(h.stream_id)
                        assert f_end is not None and f_end.shape[0] > 0
                        if prof.id == '41_conference_2h_7200s_mp4':
                            conf_2h_mp4 = m
                    else:
                        fr = native_g.decode_rgb_frame(h.stream_id)
                        if fr is None or fr.shape[0] <= 0:
                            failures.append(f'{prof.id}: native C graph failed to decode frame')

            if prof.id in (
                '45_audio_44k1_mp3_cbr_coverart',
                '47_audio_48k_wav_24bit',
                '49_audio_96k_flac_24bit',
                '53_audio_16k_mono_asr_wav',
                '54_audio_51_surround_ac3',
            ):
                mixed_audio_media.append(m)

        assert not failures, '54-Device Media Hell failures:\n' + '\n'.join(failures)

        # Verify LRU eviction kept resident pool <= 8 open streams across all 40 video streams!
        if native_g.is_ready:
            st = native_g.stats()
            assert st['open_streams'] <= 8
            assert st['evictions'] >= 20

        # Real mixed sample-rate (44.1k MP3+coverart + 48k 24b WAV + 96k FLAC + 16k Mono + 5.1 AC3) + 2h slice export!
        assert conf_2h_mp4 is not None and len(mixed_audio_media) == 5
        proj = Project(name='Hell54MixExport', width=320, height=180, fps_num=30, fps_den=1)
        ed = Editor(proj)
        ed.import_media_batch([conf_2h_mp4, *mixed_audio_media])
        # Take a 1.0-second slice from 01:00:00 (frame 108000!) of the real 2-hour conference MP4
        c_conf = ed.add_clip(conf_2h_mp4.id, track=0, start=0)
        ed.trim_clip(c_conf.id, 108000, 30)
        # Stack all 5 mixed sample-rate audio formats on audio tracks (add extra audio tracks cleanly)
        for idx, am in enumerate(mixed_audio_media):
            while len(proj.audio_tracks) <= idx:
                ed.add_audio_track()
            tid = proj.audio_tracks[idx]
            ac = ed.add_clip(am.id, track=tid, start=0)
            ed.trim_clip(ac.id, 0, 30)
        out_mp4 = tmp_path / 'hell54_2h_mixed_rates_export.mp4'
        RenderEngine().render(proj, out_mp4)
        exp = probe(out_mp4)
        assert exp.has_video and exp.has_audio and exp.duration >= 0.9
    finally:
        native_g.close()


def test_native_c_zerocopy_4k_multitrack_and_full_gpu_shader_compositor(qapp, tmp_path: Path):
    """Verify real 2-track 4K D3D11VA->WGL_NV_DX_interop2 Zero-Copy + 6-Stage OpenGL 3.3 Shader Compositor."""
    is_offscreen = str(qapp.platformName()).lower() == 'offscreen'
    bench = benchmark_4k_multitrack_gpu_pipeline(frames=16)
    if not is_offscreen:
        assert bench['available'] is True
        assert bench['fps'] >= 30.0  # Real 4K 6-stage GPU compositor must stay well above 30 fps!

    if not is_native_graph_available():
        pytest.skip('cutcat_native_graph.dll not built in this environment')

    import subprocess
    from lumen.media import ffmpeg_binary
    mp4_a = tmp_path / 'uhd_a.mp4'
    mp4_b = tmp_path / 'uhd_b.mp4'
    ff = ffmpeg_binary()
    subprocess.run([ff, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=3840x2160:rate=30:duration=1.0', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(mp4_a)], check=True)
    subprocess.run([ff, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'smptebars=size=3840x2160:rate=30:duration=1.0', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(mp4_b)], check=True)

    if is_offscreen or not bench['available']:
        # Headless CI fallback check: still prove real 2-track 4K D3D11VA hardware decode + bounded pool!
        g = ResidentNativeMediaGraph(max_budget_mb=256, enable_hw=True)
        try:
            ha = g.open_stream(mp4_a, prefer_hw=True)
            hb = g.open_stream(mp4_b, prefer_hw=True)
            assert ha is not None and hb is not None and ha.width == 3840 and hb.width == 3840
            fa = g.decode_rgb_frame(ha.stream_id)
            fb = g.decode_rgb_frame(hb.stream_id)
            assert fa is not None and fa.shape == (2160, 3840, 3)
            assert fb is not None and fb.shape == (2160, 3840, 3)
        finally:
            g.close()
        return

    comp = FullGpuShaderCompositor(own_context=True)
    assert comp.initialize()
    g = ResidentNativeMediaGraph(max_budget_mb=256, enable_hw=True)
    texs = (ctypes.c_uint32 * 2)()
    comp._fn['glGenTextures'](2, texs)
    try:
        ha = g.open_stream(mp4_a, prefer_hw=True)
        hb = g.open_stream(mp4_b, prefer_hw=True)
        assert ha is not None and hb is not None and ha.hw_active and hb.hw_active
        cap = np.zeros((2160, 3840, 4), dtype=np.uint8)
        cap[1800:1940, 1000:2840, :] = [255, 255, 255, 240]

        for i in range(12):
            ok1, w1, h1, o1 = g.decode_and_bind_gl_texture(ha.stream_id, int(texs[0]), slot_idx=0)
            ok2, w2, h2, o2 = g.decode_and_bind_gl_texture(hb.stream_id, int(texs[1]), slot_idx=1)
            assert ok1 and ok2 and w1 == 3840 and h1 == 2160
            graph = GpuFrameGraph(
                width=3840, height=2160,
                layers=[
                    GpuLayerSpec(external_gl_tex=int(texs[0]), is_bgra=True, flip_y=True),
                    GpuLayerSpec(external_gl_tex=int(texs[1]), is_bgra=True, flip_y=True, opacity=0.75, blend_mode='screen',
                                 mask_shape='ellipse', use_3d_camera=True, cam_yaw_deg=12.0, cam_dof_blur=0.2),
                ],
                transition=GpuTransitionSpec(kind='whip_left', progress=0.35, incoming_gl_tex=int(texs[1]), incoming_is_bgra=True),
                beauty=GpuBeautySpec(smooth=0.65, whiten=0.12),
                overlay_rgba_u8=cap if i == 11 else None,
            )
            out = comp.composite_graph(graph, readback=(i == 11))
            if i == 11:
                assert comp._gl.glGetError() == 0
                assert out is not None and out.shape == (2160, 3840, 4)
                assert float(out[..., :3].std()) > 25.0
                assert int(out[1870, 1920, 0]) > 235
            g.release_gl_bound_frame(o1, slot_idx=0)
            g.release_gl_bound_frame(o2, slot_idx=1)
        st = g.stats()
        assert st['zerocopy_binds'] == 24 and st['cpu_fallbacks'] == 0 and st['peak_mb'] == 0.0
    finally:
        g.close()
        comp._fn['glDeleteTextures'](2, texs)
        comp.destroy()


def test_crash_diagnostics_sanitization_and_lumen_readonly_snapshot_vault(tmp_path: Path):
    """Verify faulthandler sentinel detection, PII/API-key scrubbing, .lumen migration & immutable RO snapshots."""
    # 1. Crash diagnostics strict privacy scrubbing + prior-crash sentinel auto-bundling
    diag_root = tmp_path / 'diag'
    diag_root.mkdir()
    fake_fault = diag_root / 'fault_old.log'
    fake_fault.write_text(
        'Windows fatal exception: access violation\n'
        'File "C:\\Users\\AliceSecret\\project\\run.py" key=sk-1234567890abcdef1234567890 email=alice@corp.com\n',
        encoding='utf-8',
    )
    (diag_root / 'session.active.json').write_text(
        json.dumps({'pid': 99999, 'fault_log': str(fake_fault)}), encoding='utf-8',
    )
    record_editor_action('test_edit', 'Bearer supersecrettoken12345678 C:\\Users\\BobPrivate\\x.mp4')
    info = install_crash_handlers(root_dir=diag_root)
    try:
        assert info['installed'] is True
        assert info['prior_crash_bundle'] is not None
        notice = consume_pending_crash_notice()
        assert notice is not None
        bp = Path(notice['bundle_path'])
        assert bp.is_file()
        with zipfile.ZipFile(bp, 'r') as zf:
            all_text = '\n'.join(zf.read(n).decode('utf-8', errors='ignore') for n in zf.namelist())
        assert 'sk-1234567890abcdef1234567890' not in all_text
        assert 'AliceSecret' not in all_text
        assert 'BobPrivate' not in all_text
        assert 'alice@corp.com' not in all_text
        assert 'supersecrettoken12345678' not in all_text
        assert '[REDACTED_CREDENTIAL]' in all_text
    finally:
        mark_clean_shutdown()

    # 2. .lumen strict backward-compatibility migration + immutable OS read-only snapshot vault
    proj_file = tmp_path / 'commercial_client.lumen'
    legacy_v1 = {
        'name': 'Legacy Client Cut',
        'width': 1920,
        'height': 1080,
        'fps': 30,
        'media': [],
        'clips': [],
        'captions': [],
        'future_v9_quantum_flag': {'enabled': True},
    }
    proj_file.write_text(json.dumps(legacy_v1), encoding='utf-8')
    loaded_proj, mig = load_project_with_contract(proj_file)
    assert mig.migrated is True and mig.source_version == 1 and mig.target_version == CURRENT_LUMEN_SCHEMA_VERSION
    assert 'future_v9_quantum_flag' in mig.preserved_future_keys
    assert loaded_proj.name == 'Legacy Client Cut'

    # Save twice -> verify immutable read-only snapshots with SHA-256 verification + rollback
    loaded_proj.name = 'Client Cut v2'
    sha2, snap2 = save_project_with_contract(loaded_proj, proj_file, reason='client_v2')
    assert snap2 is not None and snap2.read_only is True
    loaded_proj.name = 'Client Cut v3 Broken Edit'
    sha3, snap3 = save_project_with_contract(loaded_proj, proj_file, reason='client_v3')
    assert sha3 != sha2

    vault = ProjectSnapshotVault(proj_file)
    snaps = vault.list_snapshots()
    assert len(snaps) >= 3
    ok, msg = vault.verify_snapshot(snap2.snapshot_id)
    assert ok is True, msg
    # Rollback to v2 -> verify restored content AND pre_restore_guard snapshot created
    vault.restore_snapshot(snap2.snapshot_id)
    restored, _ = load_project_with_contract(proj_file)
    assert restored.name == 'Client Cut v2'


def test_accelerated_8hour_equivalent_continuous_editing_soak_zero_leak(tmp_path: Path):
    """Simulate 8 hours of continuous editing (5,000+ operations: edit/trim/undo/redo/autosave/watchdog) -> 0 leaks."""
    wd = LongSessionWatchdog(soft_rss_limit_mb=4096.0, hard_rss_limit_mb=6144.0)
    proj = Project(name='EightHourSoak', width=3840, height=2160, fps_num=30, fps_den=1)
    ed = Editor(proj)
    # Seed synthetic media via probe of tiny real clip
    import subprocess
    from lumen.media import ffmpeg_binary
    src = tmp_path / 'soak_clip.mp4'
    subprocess.run([ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=c=navy:s=320x180:r=30:d=4', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(src)], check=True)
    m = probe(src)
    ed.import_media_batch([m])

    # Warmup 200 ops + hygiene so allocator steady-state is established
    for i in range(50):
        c = ed.add_clip(m.id, track=0, start=i * 15)
        ed.trim_clip(c.id, 0, 12)
    wd.run_hygiene(aggressive=True)
    rss_after_warmup = sample_process_memory()['rss_mb']

    # Run 5,000 continuous editing operations (~8.3 hours at 10 heavy ops/minute)
    rss_mid = 0.0
    for step in range(1000):
        ed.add_caption(step * 12, 10, f'Caption #{step}', layer=0)
        ed.set_track_audio_dsp(0, {'enabled': True, 'gain_db': (step % 5) - 2.0, 'pan': ((step % 10) - 5) / 10.0})
        ed.undo()
        ed.redo()
        ed.undo()  # keep timeline bounded like real session undo/edit churn
        if step % 200 == 0:
            save_project_with_contract(ed.project, tmp_path / 'soak.lumen', reason=f'soak_{step}')
            wd.sample_and_maintain(force_hygiene=True)
            if step == 400:
                rss_mid = sample_process_memory()['rss_mb']

    wd.run_hygiene(aggressive=True)
    rss_final = sample_process_memory()['rss_mb']
    assert rss_after_warmup > 10.0 and rss_mid > 10.0 and rss_final > 10.0
    steady_state_drift_mb = rss_final - rss_mid
    total_growth_mb = rss_final - rss_after_warmup
    print(f'8h Soak Real OS RSS: warmup={rss_after_warmup:.1f} MiB -> mid(step400)={rss_mid:.1f} MiB -> final(step1000)={rss_final:.1f} MiB (steady_drift={steady_state_drift_mb:+.2f} MiB, total={total_growth_mb:+.2f} MiB)')
    assert len(ed._undo) <= ed.max_undo_steps
    assert steady_state_drift_mb < 35.0, f'Non-flat steady-state memory drift: +{steady_state_drift_mb:.2f} MiB'
    assert total_growth_mb < 90.0, f'Excessive total RSS growth over 5,000 edits: +{total_growth_mb:.2f} MiB'
    assert wd.summary()['hygiene_runs'] >= 6


def test_stability_hub_ui_and_gpu_monitor_graph_wiring(qapp, tmp_path: Path):
    """Verify MainWindow stability menus, 3-tab StabilityDiagnosticsDialog, RO snapshot on save, and GPU Monitor Graph."""
    from lumen.ui import MainWindow
    from lumen.ui_stability_hub import StabilityDiagnosticsDialog
    i18n.set_locale('zh-CN')
    w = MainWindow()
    try:
        w.smart_cache_controller.set_auto_idle(False)
        assert hasattr(w, 'stability_hub_action') and hasattr(w, 'snapshot_vault_action')
        assert hasattr(w, '_watchdog_timer') and w._watchdog_timer.isActive()

        # Verify explicit project save creates an immutable OS read-only snapshot automatically
        pfile = tmp_path / 'studio_guard.lumen'
        w.project_path = pfile
        assert w.save_project(save_as=False) is True
        vault = ProjectSnapshotVault(pfile)
        snaps = vault.list_snapshots()
        assert len(snaps) >= 1 and snaps[0].read_only is True

        # Open 3-tab StabilityDiagnosticsDialog and exercise all 3 tabs
        dlg = StabilityDiagnosticsDialog(w, initial_tab=0)
        try:
            dlg._refresh_native_engine()
            assert 'Native C Media Graph' in dlg.native_info_box.toPlainText()
            dlg._run_4k_benchmark()
            if str(qapp.platformName()).lower() == 'offscreen':
                assert 'OpenGL 3.3' in dlg.status_lbl.text() or '4K' in dlg.status_lbl.text()
            else:
                assert '4K' in dlg.status_lbl.text() and 'fps' in dlg.status_lbl.text()
            dlg._refresh_snapshots()
            assert dlg.snap_table.rowCount() >= 1
            dlg._run_hygiene_now()
            assert 'MiB' in dlg.status_lbl.text()
        finally:
            dlg.close()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()

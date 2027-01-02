"""54-Device Real-World Media Compatibility & Stress Matrix Generator.

Synthesizes 54 real FFmpeg bitstreams matching production camera, smartphone VFR,
10-bit Log/HDR, broadcast MXF/TS, OBS dropped-frame MKV/FLV, broken-index
containers, 2-hour (7200s) conference recordings, and mixed 44.1k/48k/96k/5.1
audio timelines for automated commercial-grade regression testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Callable

from .media import ffmpeg_binary


@dataclass(frozen=True)
class DeviceMediaProfile:
    id: str
    category: str
    description: str
    filename: str
    expect_video: bool
    expect_audio: bool
    min_duration_sec: float
    is_image_sequence: bool = False
    allow_broken_seek: bool = False


def _run_ff(args: list[str]) -> None:
    cmd = [ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', *args]
    subprocess.run(cmd, check=True, timeout=60)


def _vorbis_encoder() -> str:
    """Select the available Vorbis encoder for the configured FFmpeg build.

    Homebrew's minimal macOS bottle exposes FFmpeg's native ``vorbis``
    encoder, while some full builds also provide ``libvorbis``.  Both produce
    the same WebM Vorbis stream required by this profile.
    """
    result = subprocess.run(
        [ffmpeg_binary(), '-hide_banner', '-encoders'],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    encoders = {line.split()[1] for line in result.stdout.splitlines()
                if len(line.split()) >= 2 and line.lstrip().startswith('A')}
    if 'libvorbis' in encoders:
        return 'libvorbis'
    if 'vorbis' in encoders:
        return 'vorbis'
    raise RuntimeError('Configured FFmpeg has no Vorbis audio encoder')


def _gen_base_2s_loop(work_dir: Path, name: str, v_args: list[str], a_args: list[str], loops: int, out_path: Path) -> None:
    """Create a real multi-hour (e.g. 7200s) media file in ~1.5s via stream-copied GOP looping."""
    seg = work_dir / f'_seg_{name}'
    _run_ff([
        '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=15:duration=10',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=10',
        *v_args, *a_args, str(seg),
    ])
    lst = work_dir / f'_list_{name}.txt'
    line = f"file '{seg.as_posix()}'\n"
    lst.write_text(line * loops, encoding='utf-8')
    _run_ff(['-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', str(out_path)])


def _gen_audio_2h_loop(work_dir: Path, name: str, a_args: list[str], loops: int, out_path: Path) -> None:
    seg = work_dir / f'_aseg_{name}'
    _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=520:sample_rate=48000:duration=20', *a_args, str(seg)])
    lst = work_dir / f'_alist_{name}.txt'
    lst.write_text(f"file '{seg.as_posix()}'\n" * loops, encoding='utf-8')
    _run_ff(['-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', str(out_path)])


def build_54_device_profiles() -> list[DeviceMediaProfile]:
    """Return all 54 real-world device & capture compatibility profiles."""
    return [
        # --- Category 1: Smartphone VFR & Rotation (10) ---
        DeviceMediaProfile('01_iphone16_hevc_10bit_hlg_vfr_rot90', 'smartphone_vfr', 'iPhone 16 Pro HEVC 10-bit HLG VFR 90deg', '01_iphone_hlg_vfr_r90.mov', True, True, 0.8),
        DeviceMediaProfile('02_iphone16_apple_log_hevc_10bit_rot270', 'smartphone_vfr', 'iPhone 16 Pro Apple Log 10-bit 270deg', '02_iphone_applelog_r270.mov', True, True, 0.8),
        DeviceMediaProfile('03_iphone_prores422hq_10bit_mov', 'smartphone_vfr', 'iPhone ProRes 422 HQ 10-bit MOV + PCM', '03_iphone_prores422hq.mov', True, True, 0.8),
        DeviceMediaProfile('04_iphone_slomo_120fps_vfr', 'smartphone_vfr', 'iPhone Slow-Mo 120fps VFR MP4', '04_iphone_slomo_120.mp4', True, True, 0.8),
        DeviceMediaProfile('05_iphone_pq_hdr10_60fps', 'smartphone_vfr', 'iPhone HDR10 PQ 59.94fps MOV', '05_iphone_pq_5994.mov', True, True, 0.8),
        DeviceMediaProfile('06_android_h264_vfr_rot90_44k1', 'smartphone_vfr', 'Android H.264 full-range BT.601 VFR 90deg 44.1k', '06_android_vfr_r90.mp4', True, True, 0.8),
        DeviceMediaProfile('07_android_hevc_vfr_rot180_48k', 'smartphone_vfr', 'Android HEVC VFR 180deg upside-down 48k', '07_android_vfr_r180.mp4', True, True, 0.8),
        DeviceMediaProfile('08_android_hdr10_pq_vfr_rot270', 'smartphone_vfr', 'Android HDR10+ PQ 10-bit VFR 270deg', '08_android_pq_r270.mp4', True, True, 0.8),
        DeviceMediaProfile('09_android_lowlight_vfr_18_30', 'smartphone_vfr', 'Android low-light extreme VFR 18-30fps', '09_android_lowlight_vfr.mp4', True, True, 0.8),
        DeviceMediaProfile('10_smartphone_native_9x16_60fps', 'smartphone_vfr', 'Smartphone native 9:16 60fps H.264', '10_phone_9x16_60.mp4', True, True, 0.8),

        # --- Category 2: Action Cams & Drones 10-bit (8) ---
        DeviceMediaProfile('11_gopro_hevc_10bit_gplog_5994', 'action_drone', 'GoPro HERO13 HEVC 10-bit GP-Log 59.94fps', '11_gopro_10bit_gplog.mp4', True, True, 0.8),
        DeviceMediaProfile('12_gopro_h264_8bit_2997', 'action_drone', 'GoPro H.264 8-bit 29.97fps timecode', '12_gopro_h264_2997.mp4', True, True, 0.8),
        DeviceMediaProfile('13_dji_mavic_hevc_10bit_dlogm_silent', 'action_drone', 'DJI Mavic HEVC 10-bit D-Log M (video-only)', '13_dji_dlogm_silent.mp4', True, False, 0.8),
        DeviceMediaProfile('14_dji_pocket3_hevc_10bit_hlg_50', 'action_drone', 'DJI Pocket 3 HEVC 10-bit HLG 50fps PAL', '14_dji_pocket3_hlg50.mp4', True, True, 0.8),
        DeviceMediaProfile('15_dji_action4_h264_25fps_pal', 'action_drone', 'DJI Action 4 H.264 25fps PAL', '15_dji_action4_25.mp4', True, True, 0.8),
        DeviceMediaProfile('16_dji_vertical_9x16_hevc_10bit', 'action_drone', 'DJI Vertical 9:16 HEVC 10-bit', '16_dji_9x16_10bit.mp4', True, True, 0.8),
        DeviceMediaProfile('17_insta360_equirect_2to1_h264', 'action_drone', 'Insta360 2:1 Equirectangular H.264', '17_insta360_h264.mp4', True, True, 0.8),
        DeviceMediaProfile('18_insta360_equirect_2to1_hevc10', 'action_drone', 'Insta360 2:1 Equirectangular HEVC 10-bit', '18_insta360_hevc10.mp4', True, True, 0.8),

        # --- Category 3: Cinema / Mirrorless RAW, Log & Broadcast (12) ---
        DeviceMediaProfile('19_sony_fx3_slog3_10bit_422_23976', 'cinema_log_raw', 'Sony FX3 S-Log3 10-bit 4:2:2 23.976 + 24b PCM', '19_sony_fx3_slog3.mov', True, True, 0.8),
        DeviceMediaProfile('20_sony_a7s3_xavchs_hevc_10bit_50', 'cinema_log_raw', 'Sony A7S III XAVC-HS HEVC 10-bit 50fps', '20_sony_a7s3_50.mov', True, True, 0.8),
        DeviceMediaProfile('21_canon_r5_clog3_hevc_10bit_422', 'cinema_log_raw', 'Canon R5 C-Log3 HEVC 10-bit 4:2:2 29.97', '21_canon_r5_clog3.mov', True, True, 0.8),
        DeviceMediaProfile('22_canon_c70_h264_10bit_422_24', 'cinema_log_raw', 'Canon C70 H.264 10-bit 4:2:2 24fps PCM', '22_canon_c70_24.mov', True, True, 0.8),
        DeviceMediaProfile('23_panasonic_gh6_vlog_prores_422', 'cinema_log_raw', 'Panasonic GH6 V-Log ProRes 422 25fps', '23_panasonic_gh6_vlog.mov', True, True, 0.8),
        DeviceMediaProfile('24_panasonic_s5ii_vlog_hevc10_60', 'cinema_log_raw', 'Panasonic S5II V-Log HEVC 10-bit 59.94', '24_panasonic_s5ii.mp4', True, True, 0.8),
        DeviceMediaProfile('25_fuji_xh2s_flog2_prores_23976', 'cinema_log_raw', 'Fujifilm X-H2S F-Log2 ProRes LT 23.976', '25_fuji_flog2_prores.mov', True, True, 0.8),
        DeviceMediaProfile('26_fuji_xh2s_flog2_hevc10_30', 'cinema_log_raw', 'Fujifilm X-H2S F-Log2 HEVC 10-bit 30fps', '26_fuji_flog2_hevc.mov', True, True, 0.8),
        DeviceMediaProfile('27_cinemadng_16bit_linear_seq', 'cinema_log_raw', 'CinemaDNG 16-bit Linear RGB TIFF Sequence', '27_cinemadng_seq', True, False, 0.0, is_image_sequence=True),
        DeviceMediaProfile('28_broadcast_mxf_mpeg2_1080i_tff', 'cinema_log_raw', 'Broadcast MXF MPEG-2 4:2:2 Interlaced TFF', '28_broadcast_tff.mxf', True, True, 0.8),
        DeviceMediaProfile('29_broadcast_mpegts_h264_bff', 'cinema_log_raw', 'Broadcast MPEG-TS H.264 Interlaced BFF', '29_broadcast_bff.ts', True, True, 0.8),
        DeviceMediaProfile('30_cinema_anamorphic_2x_21x9', 'cinema_log_raw', 'Cinema Anamorphic 2x SAR 24fps', '30_anamorphic_2x.mp4', True, True, 0.8),

        # --- Category 4: OBS Dropped Frames, Screen Capture & Broken Containers (10) ---
        DeviceMediaProfile('31_obs_mkv_h264_dropped_vfr', 'obs_broken', 'OBS MKV H.264 dropped-frame VFR stream', '31_obs_dropped.mkv', True, True, 0.8),
        DeviceMediaProfile('32_obs_flv_h264_44k1_offset', 'obs_broken', 'OBS FLV H.264 + 44.1kHz nonzero start_time', '32_obs_live.flv', True, True, 0.8),
        DeviceMediaProfile('33_broken_index_mkv_truncated', 'obs_broken', 'Broken-index truncated-tail MKV recovery', '33_broken_index.mkv', True, True, 0.5, allow_broken_seek=True),
        DeviceMediaProfile('34_broken_index_flv_raw', 'obs_broken', 'FLV missing metadata keyframes index', '34_broken_flv.flv', True, True, 0.5, allow_broken_seek=True),
        DeviceMediaProfile('35_non_faststart_moov_end_mp4', 'obs_broken', 'Non-faststart MP4 with trailing moov atom', '35_moov_end.mp4', True, True, 0.8),
        DeviceMediaProfile('36_fragmented_fmp4_dash', 'obs_broken', 'Fragmented fMP4 (frag_keyframe+empty_moov)', '36_fragmented.mp4', True, True, 0.8),
        DeviceMediaProfile('37_webm_vp9_opus_48k', 'obs_broken', 'WebM VP9 + Opus 48kHz', '37_webm_vp9.webm', True, True, 0.8),
        DeviceMediaProfile('38_webm_vp8_vorbis_44k1', 'obs_broken', 'WebM VP8 + Vorbis 44.1kHz', '38_webm_vp8.webm', True, True, 0.8),
        DeviceMediaProfile('39_screen_capture_lowfps_vfr', 'obs_broken', 'Screen Capture low-fps VFR (7-30fps)', '39_screen_vfr.mp4', True, True, 0.8),
        DeviceMediaProfile('40_bt601_non_mod16_audio_delay', 'obs_broken', 'Non-mod16 BT.601 + 150ms audio offset', '40_nonmod16_offset.mp4', True, True, 0.8),

        # --- Category 5: Ultra-Long 2-Hour (7200s) Conference & Podcast Recordings (4) ---
        DeviceMediaProfile('41_conference_2h_7200s_mp4', 'long_2hour', '2-Hour (7200s) CFR Conference Recording MP4', '41_conf_2h.mp4', True, True, 7150.0),
        DeviceMediaProfile('42_conference_2h_7200s_mkv', 'long_2hour', '2-Hour (7200s) MKV Conference Recording', '42_conf_2h.mkv', True, True, 7150.0),
        DeviceMediaProfile('43_podcast_2h_7200s_m4a', 'long_2hour', '2-Hour (7200s) 48kHz AAC Podcast M4A', '43_podcast_2h.m4a', False, True, 7150.0),
        DeviceMediaProfile('44_podcast_2h_7200s_opus_ogg', 'long_2hour', '2-Hour (7200s) 48kHz Opus Speech OGG', '44_podcast_2h.ogg', False, True, 7150.0),

        # --- Category 6: Mixed Sample-Rate & Channel-Layout Audio Hell (10) ---
        DeviceMediaProfile('45_audio_44k1_mp3_cbr_coverart', 'mixed_audio', '44.1kHz MP3 CBR + Embedded ID3v2 Cover Art', '45_44k1_coverart.mp3', False, True, 0.8),
        DeviceMediaProfile('46_audio_44k1_mp3_vbr', 'mixed_audio', '44.1kHz Stereo MP3 VBR', '46_44k1_vbr.mp3', False, True, 0.8),
        DeviceMediaProfile('47_audio_48k_wav_24bit', 'mixed_audio', '48kHz Stereo WAV 24-bit PCM', '47_48k_24b.wav', False, True, 0.8),
        DeviceMediaProfile('48_audio_48k_wav_32f', 'mixed_audio', '48kHz Stereo WAV 32-bit Float PCM', '48_48k_32f.wav', False, True, 0.8),
        DeviceMediaProfile('49_audio_96k_flac_24bit', 'mixed_audio', '96kHz Hi-Res Stereo FLAC 24-bit', '49_96k_hires.flac', False, True, 0.8),
        DeviceMediaProfile('50_audio_96k_wav_24bit', 'mixed_audio', '96kHz Hi-Res Stereo WAV 24-bit', '50_96k_hires.wav', False, True, 0.8),
        DeviceMediaProfile('51_audio_32k_mono_m4a', 'mixed_audio', '32kHz Mono Voice Memo AAC M4A', '51_32k_mono.m4a', False, True, 0.8),
        DeviceMediaProfile('52_audio_22k05_mono_wav', 'mixed_audio', '22.05kHz Mono Legacy WAV', '52_22k05_mono.wav', False, True, 0.8),
        DeviceMediaProfile('53_audio_16k_mono_asr_wav', 'mixed_audio', '16kHz Mono Speech/ASR WAV', '53_16k_mono.wav', False, True, 0.8),
        DeviceMediaProfile('54_audio_51_surround_ac3', 'mixed_audio', '5.1 Surround 6-Channel 48kHz AC3', '54_51_surround.ac3', False, True, 0.8),
    ]


def materialize_device_profile(profile: DeviceMediaProfile, root_dir: Path) -> Path:
    """Generate the real FFmpeg bitstream on disk for ``profile`` (idempotent if already present)."""
    root_dir.mkdir(parents=True, exist_ok=True)
    out = root_dir / profile.filename
    if out.exists():
        return out

    pid = profile.id
    v_std = ['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30:duration=1.2']
    a_48 = ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1.2']
    a_44 = ['-f', 'lavfi', '-i', 'sine=frequency=523:sample_rate=44100:duration=1.2']

    if pid == '01_iphone16_hevc_10bit_hlg_vfr_rot90':
        _run_ff([*v_std, *a_48, '-vf', 'setpts=PTS+0.008*sin(N)/TB', '-fps_mode', 'vfr',
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc',
                 '-tag:v', 'hvc1', '-metadata:s:v:0', 'rotate=90', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '02_iphone16_apple_log_hevc_10bit_rot270':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', '-tag:v', 'hvc1',
                 '-metadata:s:v:0', 'rotate=270', '-metadata', 'comment=Apple Log', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '03_iphone_prores422hq_10bit_mov':
        _run_ff([*v_std, *a_48, '-c:v', 'prores_ks', '-profile:v', '3', '-pix_fmt', 'yuv422p10le',
                 '-c:a', 'pcm_s16le', '-ac', '2', str(out)])
    elif pid == '04_iphone_slomo_120fps_vfr':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=120:duration=1.0', *a_48,
                 '-vf', 'setpts=PTS+0.002*sin(N)/TB', '-fps_mode', 'vfr',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '05_iphone_pq_hdr10_60fps':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=60000/1001:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc',
                 '-tag:v', 'hvc1', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '06_android_h264_vfr_rot90_44k1':
        _run_ff([*v_std, *a_44, '-vf', 'setpts=PTS+0.012*cos(N)/TB', '-fps_mode', 'vfr',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuvj420p',
                 '-colorspace', 'smpte170m', '-metadata:s:v:0', 'rotate=90', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '07_android_hevc_vfr_rot180_48k':
        _run_ff([*v_std, *a_48, '-vf', 'setpts=PTS+0.010*sin(N*0.7)/TB', '-fps_mode', 'vfr',
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                 '-metadata:s:v:0', 'rotate=180', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '08_android_hdr10_pq_vfr_rot270':
        _run_ff([*v_std, *a_48, '-vf', 'setpts=PTS+0.009*sin(N)/TB', '-fps_mode', 'vfr',
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc',
                 '-metadata:s:v:0', 'rotate=270', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '09_android_lowlight_vfr_18_30':
        _run_ff([*v_std, *a_44, '-vf', 'select=not(eq(mod(n\\,4)\\,2)),setpts=PTS', '-fps_mode', 'vfr',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '10_smartphone_native_9x16_60fps':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=180x320:rate=60:duration=1.2', *a_48,
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '11_gopro_hevc_10bit_gplog_5994':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=60000/1001:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-tag:v', 'hvc1', '-metadata', 'comment=GoPro GP-Log', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '12_gopro_h264_8bit_2997':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30000/1001:duration=1.2', *a_48,
                 '-timecode', '01:02:03:04', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '13_dji_mavic_hevc_10bit_dlogm_silent':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30000/1001:duration=1.2',
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', '-tag:v', 'hvc1', '-an', str(out)])
    elif pid == '14_dji_pocket3_hevc_10bit_hlg_50':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=50:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc',
                 '-tag:v', 'hvc1', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '15_dji_action4_h264_25fps_pal':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=25:duration=1.2', *a_48,
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '16_dji_vertical_9x16_hevc_10bit':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=180x320:rate=30:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '17_insta360_equirect_2to1_h264':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=384x192:rate=30:duration=1.2', *a_48,
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '18_insta360_equirect_2to1_hevc10':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=384x192:rate=30:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '19_sony_fx3_slog3_10bit_422_23976':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24000/1001:duration=1.2', *a_48,
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv422p10le',
                 '-metadata', 'comment=S-Log3/S-Gamut3.Cine', '-c:a', 'pcm_s24be', '-ac', '2', str(out)])
    elif pid == '20_sony_a7s3_xavchs_hevc_10bit_50':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=50:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
                 '-c:a', 'pcm_s16be', '-ac', '2', str(out)])
    elif pid == '21_canon_r5_clog3_hevc_10bit_422':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30000/1001:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv422p10le', '-tag:v', 'hvc1',
                 '-metadata', 'comment=Canon Log 3', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '22_canon_c70_h264_10bit_422_24':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=1.2', *a_48,
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv422p10le',
                 '-c:a', 'pcm_s24le', '-ac', '2', str(out)])
    elif pid == '23_panasonic_gh6_vlog_prores_422':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=25:duration=1.2', *a_48,
                 '-c:v', 'prores_ks', '-profile:v', '2', '-pix_fmt', 'yuv422p10le',
                 '-metadata', 'comment=Panasonic V-Log', '-c:a', 'pcm_s24le', '-ac', '2', str(out)])
    elif pid == '24_panasonic_s5ii_vlog_hevc10_60':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=60000/1001:duration=1.2', *a_48,
                 '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '25_fuji_xh2s_flog2_prores_23976':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24000/1001:duration=1.2', *a_48,
                 '-c:v', 'prores_ks', '-profile:v', '1', '-pix_fmt', 'yuv422p10le',
                 '-metadata', 'comment=Fujifilm F-Log2', '-c:a', 'pcm_s16le', '-ac', '2', str(out)])
    elif pid == '26_fuji_xh2s_flog2_hevc10_30':
        _run_ff([*v_std, *a_48, '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le',
                 '-tag:v', 'hvc1', '-metadata', 'comment=F-Log2', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '27_cinemadng_16bit_linear_seq':
        out.mkdir(parents=True, exist_ok=True)
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=24:duration=0.25',
                 '-pix_fmt', 'rgb48le', str(out / 'frame_%04d.tiff')])
    elif pid == '28_broadcast_mxf_mpeg2_1080i_tff':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=720x576:rate=25:duration=1.2', *a_48,
                 '-flags', '+ilme+ildct', '-top', '1', '-c:v', 'mpeg2video', '-pix_fmt', 'yuv422p',
                 '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2', str(out)])
    elif pid == '29_broadcast_mpegts_h264_bff':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30000/1001:duration=1.2', *a_48,
                 '-flags', '+ilme+ildct', '-top', '0', '-c:v', 'libx264', '-preset', 'ultrafast',
                 '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', '-f', 'mpegts', str(out)])
    elif pid == '30_cinema_anamorphic_2x_21x9':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=320x270:rate=24:duration=1.2', *a_48,
                 '-vf', 'setsar=2/1', '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '31_obs_mkv_h264_dropped_vfr':
        _run_ff([*v_std, *a_48, '-vf', 'select=not(eq(mod(n\\,7)\\,3)),setpts=PTS', '-fps_mode', 'vfr',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '32_obs_flv_h264_44k1_offset':
        _run_ff([*v_std, *a_44, '-output_ts_offset', '12.5',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '33_broken_index_mkv_truncated':
        full = root_dir / '_full_33.mkv'
        _run_ff([*v_std, *a_48, '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '10',
                 '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(full)])
        raw = full.read_bytes()
        # Truncate last 8% to destroy Matroska trailing Cues index (real-world OBS crash file!)
        out.write_bytes(raw[: int(len(raw) * 0.92)])
        full.unlink(missing_ok=True)
    elif pid == '34_broken_index_flv_raw':
        _run_ff([*v_std, *a_44, '-flvflags', 'no_metadata',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '35_non_faststart_moov_end_mp4':
        _run_ff([*v_std, *a_48, '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '36_fragmented_fmp4_dash':
        _run_ff([*v_std, *a_48, '-movflags', 'frag_keyframe+empty_moov+default_base_moof',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '37_webm_vp9_opus_48k':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=24:duration=1.0',
                 '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1.0',
                 '-c:v', 'libvpx-vp9', '-speed', '8', '-deadline', 'realtime', '-c:a', 'libopus', str(out)])
    elif pid == '38_webm_vp8_vorbis_44k1':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=24:duration=1.0',
                 '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=1.0',
                 '-c:v', 'libvpx', '-speed', '8', '-deadline', 'realtime', '-strict', '-2',
                 '-c:a', _vorbis_encoder(), '-ac', '2', str(out)])
    elif pid == '39_screen_capture_lowfps_vfr':
        _run_ff([*v_std, *a_44, '-vf', 'select=eq(mod(n\\,4)\\,0)+gt(n\\,22),setpts=PTS', '-fps_mode', 'vfr',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '40_bt601_non_mod16_audio_delay':
        _run_ff(['-f', 'lavfi', '-i', 'testsrc2=size=426x240:rate=30:duration=1.2',
                 '-itsoffset', '0.15', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1.2',
                 '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                 '-colorspace', 'smpte170m', '-c:a', 'aac', '-ac', '2', str(out)])
    elif pid == '41_conference_2h_7200s_mp4':
        _gen_base_2s_loop(
            root_dir, '41.mp4',
            ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '38', '-g', '15', '-pix_fmt', 'yuv420p'],
            ['-c:a', 'aac', '-b:a', '32k', '-ac', '1'],
            loops=720, out_path=out,
        )
    elif pid == '42_conference_2h_7200s_mkv':
        _gen_base_2s_loop(
            root_dir, '42.mkv',
            ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '38', '-g', '15', '-pix_fmt', 'yuv420p'],
            ['-c:a', 'aac', '-b:a', '32k', '-ac', '1'],
            loops=720, out_path=out,
        )
    elif pid == '43_podcast_2h_7200s_m4a':
        _gen_audio_2h_loop(root_dir, '43.m4a', ['-c:a', 'aac', '-b:a', '32k', '-ac', '2'], loops=360, out_path=out)
    elif pid == '44_podcast_2h_7200s_opus_ogg':
        _gen_audio_2h_loop(root_dir, '44.ogg', ['-c:a', 'libopus', '-b:a', '24k', '-ac', '1'], loops=360, out_path=out)
    elif pid == '45_audio_44k1_mp3_cbr_coverart':
        cover = root_dir / '_cover_45.jpg'
        _run_ff(['-f', 'lavfi', '-i', 'color=c=blue:s=128x128:d=0.1', '-frames:v', '1', str(cover)])
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=1.2', '-i', str(cover),
                 '-map', '0:a', '-map', '1:v', '-c:a', 'libmp3lame', '-b:a', '128k', '-ac', '2',
                 '-c:v', 'mjpeg', '-disposition:v:0', 'attached_pic', str(out)])
    elif pid == '46_audio_44k1_mp3_vbr':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=523:sample_rate=44100:duration=1.2',
                 '-c:a', 'libmp3lame', '-q:a', '4', '-ac', '2', str(out)])
    elif pid == '47_audio_48k_wav_24bit':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=587:sample_rate=48000:duration=1.2',
                 '-c:a', 'pcm_s24le', '-ac', '2', str(out)])
    elif pid == '48_audio_48k_wav_32f':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=659:sample_rate=48000:duration=1.2',
                 '-c:a', 'pcm_f32le', '-ac', '2', str(out)])
    elif pid == '49_audio_96k_flac_24bit':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=784:sample_rate=96000:duration=1.2',
                 '-c:a', 'flac', '-sample_fmt', 's32', '-ac', '2', str(out)])
    elif pid == '50_audio_96k_wav_24bit':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=96000:duration=1.2',
                 '-c:a', 'pcm_s24le', '-ac', '2', str(out)])
    elif pid == '51_audio_32k_mono_m4a':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=330:sample_rate=32000:duration=1.2',
                 '-c:a', 'aac', '-ac', '1', str(out)])
    elif pid == '52_audio_22k05_mono_wav':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=293:sample_rate=22050:duration=1.2',
                 '-c:a', 'pcm_s16le', '-ac', '1', str(out)])
    elif pid == '53_audio_16k_mono_asr_wav':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=261:sample_rate=16000:duration=1.2',
                 '-c:a', 'pcm_s16le', '-ac', '1', str(out)])
    elif pid == '54_audio_51_surround_ac3':
        _run_ff(['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=1.2',
                 '-af', 'pan=5.1|FL=c0|FR=c0|FC=0.5*c0|LFE=0.2*c0|BL=0.4*c0|BR=0.4*c0',
                 '-c:a', 'ac3', '-b:a', '384k', str(out)])
    else:
        raise ValueError(f'Unknown profile: {pid}')
    return out

//! CutCat Studio Native Rust Core Engine (`cutcat_rust_core.dll` / `libcutcat_rust_core.dylib`).
//!
//! Exports a stable, thread-safe, panic-free C ABI (`ABI = 100`) bridging Rust's zero-cost
//! machine code into CutCat's Python/Qt/OpenGL runtime & FFmpeg export pipeline.

pub mod audio_dsp;
pub mod audio_mixer;
pub mod bezier_anim;
pub mod color_lut;
pub mod curve_speed;
pub mod offset_map;
pub mod speech_tools;
pub mod timeline_solver;
pub mod waveform_peaks;

use std::slice;

pub const RUST_CORE_ABI_VERSION: i32 = 200;

#[no_mangle]
pub extern "C" fn cc_rust_abi_version() -> i32 {
    RUST_CORE_ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_fnv1a64(data: *const u8, len: usize) -> u64 {
    if data.is_null() || len == 0 {
        return 0xcbf29ce484222325;
    }
    timeline_solver::fnv1a_64(slice::from_raw_parts(data, len))
}

#[no_mangle]
pub extern "C" fn cc_rust_bezier_eval(u: f64, cx1: f64, cy1: f64, cx2: f64, cy2: f64) -> f64 {
    bezier_anim::eval_cubic_bezier(u, cx1, cy1, cx2, cy2)
}

#[no_mangle]
pub extern "C" fn cc_rust_named_easing_eval(u: f64, mode: i32) -> f64 {
    bezier_anim::eval_named_easing(u, mode)
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_eval_clip_animation(
    local_frame: f64,
    total_frames: f64,
    fps: f64,
    in_preset: i32,
    in_frames: f64,
    out_preset: i32,
    out_frames: f64,
    combo_preset: i32,
    out_pose: *mut bezier_anim::AnimPose,
) -> i32 {
    if out_pose.is_null() {
        return -1;
    }
    *out_pose = bezier_anim::eval_clip_animation(
        local_frame,
        total_frames,
        fps,
        in_preset,
        in_frames,
        out_preset,
        out_frames,
        combo_preset,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_curve_speed_duration(
    xs: *const f64,
    ys: *const f64,
    n_pts: usize,
    source_len: f64,
) -> f64 {
    if xs.is_null() || ys.is_null() || n_pts == 0 {
        return source_len.max(0.0);
    }
    curve_speed::curve_speed_duration(
        slice::from_raw_parts(xs, n_pts),
        slice::from_raw_parts(ys, n_pts),
        source_len,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_curve_speed_map_times(
    xs: *const f64,
    ys: *const f64,
    n_pts: usize,
    source_len: f64,
    target_times: *const f64,
    out_source_times: *mut f64,
    out_inst_speeds: *mut f64,
    n_queries: usize,
) -> f64 {
    if xs.is_null()
        || ys.is_null()
        || target_times.is_null()
        || out_source_times.is_null()
        || out_inst_speeds.is_null()
        || n_pts == 0
        || n_queries == 0
    {
        return 0.0;
    }
    curve_speed::curve_speed_map_times(
        slice::from_raw_parts(xs, n_pts),
        slice::from_raw_parts(ys, n_pts),
        source_len,
        slice::from_raw_parts(target_times, n_queries),
        slice::from_raw_parts_mut(out_source_times, n_queries),
        slice::from_raw_parts_mut(out_inst_speeds, n_queries),
    )
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_audio_stretch_and_voice_f32(
    input_stereo: *const f32,
    in_frames: usize,
    out_stereo: *mut f32,
    out_frames: usize,
    sample_rate: u32,
    source_frame_map: *const f64, // nullable for constant speed ratio
    map_len: usize,
    pitch_semitones: f32,
    formant_semitones: f32,
    crispness: f32,
    robot_mod: f32,
    limiter_db: f32,
    fast_mode: i32,
) -> i32 {
    if input_stereo.is_null() || out_stereo.is_null() || out_frames == 0 {
        return -1;
    }
    let in_slice = if in_frames > 0 {
        slice::from_raw_parts(input_stereo, in_frames * 2)
    } else {
        &[]
    };
    let map_opt = if !source_frame_map.is_null() && map_len > 0 {
        Some(slice::from_raw_parts(source_frame_map, map_len))
    } else {
        None
    };
    let rendered = audio_dsp::process_stretch_and_voice(
        in_slice,
        in_frames,
        out_frames,
        sample_rate,
        map_opt,
        pitch_semitones,
        formant_semitones,
        crispness,
        robot_mod,
        limiter_db,
        fast_mode != 0,
    );
    let out_slice = slice::from_raw_parts_mut(out_stereo, out_frames * 2);
    out_slice.copy_from_slice(&rendered[..out_frames * 2]);
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_bake_perceptual_lut_u8(
    size: usize,
    params: *const color_lut::PerceptualColorParams,
    out_rgb: *mut u8,
    out_len: usize,
) -> i32 {
    if params.is_null() || out_rgb.is_null() || size < 2 || out_len < size * size * size * 3 {
        return -1;
    }
    color_lut::bake_perceptual_lut_u8(size, &*params, slice::from_raw_parts_mut(out_rgb, out_len));
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_build_offset_map_rg32f(
    strokes: *const offset_map::LiquefyStrokeC,
    n_strokes: usize,
    grid_w: usize,
    grid_h: usize,
    smooth_passes: usize,
    out_rg: *mut f32,
    out_len: usize,
) -> i32 {
    if out_rg.is_null() || grid_w < 8 || grid_h < 8 || out_len < grid_w * grid_h * 2 {
        return -1;
    }
    let st_slice = if !strokes.is_null() && n_strokes > 0 {
        slice::from_raw_parts(strokes, n_strokes)
    } else {
        &[]
    };
    offset_map::build_offset_map_rg32f(
        st_slice,
        grid_w,
        grid_h,
        smooth_passes,
        slice::from_raw_parts_mut(out_rg, out_len),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_apply_offset_map_rgb_u8(
    src_rgb: *const u8,
    width: usize,
    height: usize,
    offset_rg: *const f32,
    grid_w: usize,
    grid_h: usize,
    intensity: f32,
    dst_rgb: *mut u8,
) -> i32 {
    if src_rgb.is_null()
        || offset_rg.is_null()
        || dst_rgb.is_null()
        || width == 0
        || height == 0
        || grid_w < 2
        || grid_h < 2
    {
        return -1;
    }
    let px = width * height * 3;
    offset_map::apply_offset_map_rgb_u8(
        slice::from_raw_parts(src_rgb, px),
        width,
        height,
        slice::from_raw_parts(offset_rg, grid_w * grid_h * 2),
        grid_w,
        grid_h,
        intensity,
        slice::from_raw_parts_mut(dst_rgb, px),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_solve_magnetic_attachments(
    main_changes: *const timeline_solver::MainSpanChange,
    n_changes: usize,
    items: *const timeline_solver::AttachedItemSpan,
    n_items: usize,
    out_new_starts: *mut i64,
) -> i32 {
    if out_new_starts.is_null() || (n_items > 0 && items.is_null()) {
        return -1;
    }
    if n_items == 0 {
        return 0;
    }
    let changes_slice = if !main_changes.is_null() && n_changes > 0 {
        slice::from_raw_parts(main_changes, n_changes)
    } else {
        &[]
    };
    timeline_solver::solve_magnetic_attachments(
        changes_slice,
        slice::from_raw_parts(items, n_items),
        slice::from_raw_parts_mut(out_new_starts, n_items),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_process_track_dsp_f32(
    stereo: *mut f32,
    n_frames: usize,
    sample_rate: u32,
    params: *const audio_mixer::TrackDspParamsC,
    out_meter: *mut audio_mixer::AudioMeterOut,
) -> i32 {
    if stereo.is_null() || params.is_null() || n_frames == 0 {
        return -1;
    }
    let meter = audio_mixer::process_track_dsp_inplace(
        slice::from_raw_parts_mut(stereo, n_frames * 2),
        sample_rate,
        &*params,
    );
    if !out_meter.is_null() {
        *out_meter = meter;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_mix_add_stereo_ramp_f32(
    src_stereo: *const f32,
    dst_stereo: *mut f32,
    n_frames: usize,
    gain_start: f32,
    gain_end: f32,
    pan: f32,
) -> i32 {
    if src_stereo.is_null() || dst_stereo.is_null() || n_frames == 0 {
        return -1;
    }
    audio_mixer::mix_add_stereo_ramp(
        slice::from_raw_parts(src_stereo, n_frames * 2),
        slice::from_raw_parts_mut(dst_stereo, n_frames * 2),
        gain_start,
        gain_end,
        pan,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_apply_volume_envelope_f32(
    stereo: *mut f32,
    n_frames: usize,
    sample_rate: u32,
    block_start_sec: f64,
    key_times: *const f64,
    key_dbs: *const f32,
    n_keys: usize,
) -> i32 {
    if stereo.is_null() || n_frames == 0 {
        return -1;
    }
    if key_times.is_null() || key_dbs.is_null() || n_keys == 0 {
        return 0;
    }
    audio_mixer::apply_volume_envelope_inplace(
        slice::from_raw_parts_mut(stereo, n_frames * 2),
        sample_rate,
        block_start_sec,
        slice::from_raw_parts(key_times, n_keys),
        slice::from_raw_parts(key_dbs, n_keys),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_compute_waveform_peaks_f32(
    pcm: *const f32,
    total_samples: usize,
    channels: usize,
    samples_per_bin: usize,
    out_bins: *mut waveform_peaks::PeakBinC,
    max_bins: usize,
) -> i64 {
    if pcm.is_null() || out_bins.is_null() || total_samples == 0 || max_bins == 0 {
        return 0;
    }
    waveform_peaks::compute_waveform_peaks(
        slice::from_raw_parts(pcm, total_samples),
        channels,
        samples_per_bin,
        slice::from_raw_parts_mut(out_bins, max_bins),
    ) as i64
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_detect_silence_ranges_f32(
    pcm: *const f32,
    total_samples: usize,
    channels: usize,
    sample_rate: u32,
    threshold_db: f32,
    min_silence_sec: f64,
    pad_sec: f64,
    out_spans: *mut speech_tools::SilenceSpanC,
    max_spans: usize,
) -> i64 {
    if pcm.is_null() || out_spans.is_null() || total_samples == 0 || max_spans == 0 {
        return 0;
    }
    speech_tools::detect_silence_ranges(
        slice::from_raw_parts(pcm, total_samples),
        channels,
        sample_rate,
        threshold_db,
        min_silence_sec,
        pad_sec,
        slice::from_raw_parts_mut(out_spans, max_spans),
    ) as i64
}

#[no_mangle]
pub unsafe extern "C" fn cc_rust_compute_ducking_curve_db_f32(
    dialogue_pcm: *const f32,
    total_samples: usize,
    channels: usize,
    sample_rate: u32,
    speech_thresh_db: f32,
    duck_db: f32,
    attack_sec: f32,
    release_sec: f32,
    step_hz: f32,
    out_db: *mut f32,
    max_steps: usize,
) -> i64 {
    if dialogue_pcm.is_null() || out_db.is_null() || total_samples == 0 || max_steps == 0 {
        return 0;
    }
    speech_tools::compute_auto_ducking_curve_db(
        slice::from_raw_parts(dialogue_pcm, total_samples),
        channels,
        sample_rate,
        speech_thresh_db,
        duck_db,
        attack_sec,
        release_sec,
        step_hz,
        slice::from_raw_parts_mut(out_db, max_steps),
    ) as i64
}

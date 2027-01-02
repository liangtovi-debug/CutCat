//! Cubic Bezier keyframe solver (`findBezierT`) and non-destructive In / Out / Combo
//! clip animation evaluator.

use std::f64::consts::PI;

/// Solve `x(t) = u` for `t in [0, 1]` on a 1D cubic Bezier with endpoints (0,0) and (1,1)
/// and control points `(cx1, cy1)`, `(cx2, cy2)`, then return `y(t)`.
#[inline]
pub fn eval_cubic_bezier(u: f64, cx1: f64, cy1: f64, cx2: f64, cy2: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    if (cx1 - cy1).abs() < 1e-6 && (cx2 - cy2).abs() < 1e-6 {
        return u;
    }
    let cx1 = cx1.clamp(0.0, 1.0);
    let cx2 = cx2.clamp(0.0, 1.0);

    // Sample curve X(t) = 3*(1-t)^2*t*cx1 + 3*(1-t)*t^2*cx2 + t^3
    // In Horner form: ((a_x * t + b_x) * t + c_x) * t
    let c_x = 3.0 * cx1;
    let b_x = 3.0 * (cx2 - cx1) - c_x;
    let a_x = 1.0 - c_x - b_x;

    let c_y = 3.0 * cy1;
    let b_y = 3.0 * (cy2 - cy1) - c_y;
    let a_y = 1.0 - c_y - b_y;

    let sample_x = |t: f64| -> f64 { ((a_x * t + b_x) * t + c_x) * t };
    let sample_dx = |t: f64| -> f64 { (3.0 * a_x * t + 2.0 * b_x) * t + c_x };
    let sample_y = |t: f64| -> f64 { ((a_y * t + b_y) * t + c_y) * t };

    // 1. Fast Newton-Raphson iterations
    let mut t = u;
    for _ in 0..8 {
        let err = sample_x(t) - u;
        if err.abs() < 1e-7 {
            return sample_y(t);
        }
        let d = sample_dx(t);
        if d.abs() < 1e-6 {
            break;
        }
        t = (t - err / d).clamp(0.0, 1.0);
    }

    // 2. Guaranteed monotone bisection fallback
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    t = u;
    for _ in 0..20 {
        let x = sample_x(t);
        if (x - u).abs() < 1e-7 {
            break;
        }
        if u > x {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_y(t)
}

/// Named easing mode IDs:
/// 0 = linear, 1 = ease_in, 2 = ease_out, 3 = ease_in_out, 4 = overshoot_pop, 5 = hold
#[inline]
pub fn eval_named_easing(u: f64, mode: i32) -> f64 {
    let t = u.clamp(0.0, 1.0);
    match mode {
        0 => t,
        1 => eval_cubic_bezier(t, 0.42, 0.0, 1.0, 1.0),
        2 => eval_cubic_bezier(t, 0.0, 0.0, 0.58, 1.0),
        3 => eval_cubic_bezier(t, 0.42, 0.0, 0.58, 1.0),
        4 => eval_cubic_bezier(t, 0.34, 1.56, 0.64, 1.0),
        5 => {
            if t < 1.0 {
                0.0
            } else {
                1.0
            }
        }
        _ => eval_cubic_bezier(t, 0.25, 0.1, 0.25, 1.0),
    }
}

/// Output delta struct written by `eval_clip_animation`.
/// Composes multiplicatively/additively over user base transform:
/// - `dx`, `dy`: normalized canvas translation offset (-1..1)
/// - `scale_x`, `scale_y`: scale multipliers (1.0 = identity)
/// - `rot_deg`: rotation offset in degrees (0.0 = identity)
/// - `opacity`: opacity multiplier in [0..1] (1.0 = identity)
/// - `blur_dx`, `blur_dy`: directional motion blur UV vector
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AnimPose {
    pub dx: f64,
    pub dy: f64,
    pub scale_x: f64,
    pub scale_y: f64,
    pub rot_deg: f64,
    pub opacity: f64,
    pub blur_dx: f64,
    pub blur_dy: f64,
}

impl Default for AnimPose {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            rot_deg: 0.0,
            opacity: 1.0,
            blur_dx: 0.0,
            blur_dy: 0.0,
        }
    }
}

fn compose_pose(a: AnimPose, b: AnimPose) -> AnimPose {
    AnimPose {
        dx: a.dx + b.dx,
        dy: a.dy + b.dy,
        scale_x: a.scale_x * b.scale_x,
        scale_y: a.scale_y * b.scale_y,
        rot_deg: a.rot_deg + b.rot_deg,
        opacity: (a.opacity * b.opacity).clamp(0.0, 1.0),
        blur_dx: a.blur_dx + b.blur_dx,
        blur_dy: a.blur_dy + b.blur_dy,
    }
}

/// In Preset IDs:
/// 0 = none
/// 1 = fade_in
/// 2 = zoom_in (0.62 -> 1.0)
/// 3 = zoom_out (1.38 -> 1.0)
/// 4 = bounce_pop (elastic overshoot 0.45 -> 1.08 -> 1.0)
/// 5 = slide_left (from right +0.55 -> 0)
/// 6 = slide_right (from left -0.55 -> 0)
/// 7 = slide_up (from bottom +0.48 -> 0)
/// 8 = spin_in (-28 deg + zoom 0.7 -> 0, 1.0)
fn eval_in_preset(id: i32, u: f64) -> AnimPose {
    let mut p = AnimPose::default();
    if id <= 0 || u >= 1.0 {
        return p;
    }
    let t = u.clamp(0.0, 1.0);
    let ease = eval_cubic_bezier(t, 0.16, 1.0, 0.30, 1.0);
    let vel = (1.0 - ease).max(0.0);
    match id {
        1 => {
            p.opacity = eval_cubic_bezier(t, 0.25, 0.1, 0.25, 1.0);
        }
        2 => {
            let s = 0.62 + 0.38 * ease;
            p.scale_x = s;
            p.scale_y = s;
            p.opacity = (t * 2.2).clamp(0.0, 1.0);
            p.blur_dx = 0.012 * vel;
            p.blur_dy = 0.012 * vel;
        }
        3 => {
            let s = 1.38 - 0.38 * ease;
            p.scale_x = s;
            p.scale_y = s;
            p.opacity = (t * 2.2).clamp(0.0, 1.0);
            p.blur_dx = 0.012 * vel;
            p.blur_dy = 0.012 * vel;
        }
        4 => {
            let over = eval_cubic_bezier(t, 0.34, 1.56, 0.64, 1.0);
            let s = (0.45 + 0.55 * over).max(0.05);
            p.scale_x = s;
            p.scale_y = s;
            p.opacity = (t * 2.8).clamp(0.0, 1.0);
        }
        5 => {
            p.dx = 0.55 * (1.0 - ease);
            p.opacity = (t * 2.4).clamp(0.0, 1.0);
            p.blur_dx = 0.028 * vel;
        }
        6 => {
            p.dx = -0.55 * (1.0 - ease);
            p.opacity = (t * 2.4).clamp(0.0, 1.0);
            p.blur_dx = -0.028 * vel;
        }
        7 => {
            p.dy = 0.48 * (1.0 - ease);
            p.opacity = (t * 2.4).clamp(0.0, 1.0);
            p.blur_dy = 0.026 * vel;
        }
        8 => {
            let s = 0.68 + 0.32 * ease;
            p.scale_x = s;
            p.scale_y = s;
            p.rot_deg = -28.0 * (1.0 - ease);
            p.opacity = (t * 2.5).clamp(0.0, 1.0);
            p.blur_dx = 0.016 * vel;
            p.blur_dy = -0.016 * vel;
        }
        _ => {}
    }
    p
}

/// Out Preset IDs:
/// 0 = none
/// 1 = fade_out
/// 2 = zoom_out_exit (1.0 -> 0.62)
/// 3 = zoom_in_exit (1.0 -> 1.38)
/// 4 = slide_left_out (0 -> -0.55)
/// 5 = slide_right_out (0 -> +0.55)
/// 6 = slide_down_out (0 -> +0.48)
/// 7 = spin_out (0 -> +28 deg, 1.0 -> 0.68)
fn eval_out_preset(id: i32, u: f64) -> AnimPose {
    let mut p = AnimPose::default();
    if id <= 0 || u <= 0.0 {
        return p;
    }
    let t = u.clamp(0.0, 1.0);
    let ease = eval_cubic_bezier(t, 0.70, 0.0, 0.84, 0.0);
    let fade = (1.0 - eval_cubic_bezier(t, 0.42, 0.0, 1.0, 1.0)).clamp(0.0, 1.0);
    match id {
        1 => {
            p.opacity = fade;
        }
        2 => {
            let s = (1.0 - 0.38 * ease).max(0.1);
            p.scale_x = s;
            p.scale_y = s;
            p.opacity = fade;
            p.blur_dx = 0.012 * ease;
            p.blur_dy = 0.012 * ease;
        }
        3 => {
            let s = 1.0 + 0.38 * ease;
            p.scale_x = s;
            p.scale_y = s;
            p.opacity = fade;
            p.blur_dx = 0.014 * ease;
            p.blur_dy = 0.014 * ease;
        }
        4 => {
            p.dx = -0.55 * ease;
            p.opacity = fade;
            p.blur_dx = -0.028 * ease;
        }
        5 => {
            p.dx = 0.55 * ease;
            p.opacity = fade;
            p.blur_dx = 0.028 * ease;
        }
        6 => {
            p.dy = 0.48 * ease;
            p.opacity = fade;
            p.blur_dy = 0.026 * ease;
        }
        7 => {
            let s = (1.0 - 0.32 * ease).max(0.1);
            p.scale_x = s;
            p.scale_y = s;
            p.rot_deg = 28.0 * ease;
            p.opacity = fade;
            p.blur_dx = 0.016 * ease;
            p.blur_dy = 0.016 * ease;
        }
        _ => {}
    }
    p
}

/// Combo / Loop Preset IDs:
/// 0 = none
/// 1 = pendulum_swing (gentle damped/continuous pendulum rotation + sway)
/// 2 = pulse_beat (rhythmic zoom pulse 1.0 <-> 1.07)
/// 3 = float_drift (3D-like organic floating drift)
/// 4 = impact_shake (energetic entry impact decaying into steady hold)
/// 5 = cinema_ken_burns (smooth slow documentary push-in 1.0 -> 1.12)
fn eval_combo_preset(id: i32, u_clip: f64, time_sec: f64) -> AnimPose {
    let mut p = AnimPose::default();
    if id <= 0 {
        return p;
    }
    let u = u_clip.clamp(0.0, 1.0);
    match id {
        1 => {
            let phase = 2.0 * PI * 0.85 * time_sec;
            p.rot_deg = 3.8 * phase.sin();
            p.dx = 0.022 * phase.sin();
            p.dy = 0.008 * (phase * 2.0).cos() - 0.008;
            p.scale_x = 1.04;
            p.scale_y = 1.04;
        }
        2 => {
            let phase = 2.0 * PI * 1.8 * time_sec;
            let pulse = 0.5 * (1.0 - phase.cos());
            let s = 1.0 + 0.065 * pulse * pulse;
            p.scale_x = s;
            p.scale_y = s;
        }
        3 => {
            let px = (2.0 * PI * 0.45 * time_sec).sin() * 0.025;
            let py = (2.0 * PI * 0.32 * time_sec + 1.1).sin() * 0.020;
            p.dx = px;
            p.dy = py;
            p.rot_deg = (2.0 * PI * 0.28 * time_sec).sin() * 1.2;
            p.scale_x = 1.06;
            p.scale_y = 1.06;
        }
        4 => {
            let decay = (-4.5 * time_sec).exp();
            let sx = (2.0 * PI * 16.0 * time_sec).sin() * 0.045 * decay;
            let sy = (2.0 * PI * 21.0 * time_sec + 0.8).cos() * 0.035 * decay;
            p.dx = sx;
            p.dy = sy;
            p.rot_deg = (2.0 * PI * 13.0 * time_sec).sin() * 2.8 * decay;
            let s = 1.0 + 0.08 * decay;
            p.scale_x = s;
            p.scale_y = s;
            p.blur_dx = sx * 0.45;
            p.blur_dy = sy * 0.45;
        }
        5 => {
            let ease = eval_cubic_bezier(u, 0.25, 0.1, 0.25, 1.0);
            let s = 1.0 + 0.12 * ease;
            p.scale_x = s;
            p.scale_y = s;
            p.dx = -0.02 * ease;
            p.dy = -0.012 * ease;
        }
        _ => {}
    }
    p
}

pub fn eval_clip_animation(
    local_frame: f64,
    total_frames: f64,
    fps: f64,
    in_preset: i32,
    in_frames: f64,
    out_preset: i32,
    out_frames: f64,
    combo_preset: i32,
) -> AnimPose {
    let tot = total_frames.max(1.0);
    let f = local_frame.clamp(0.0, tot);
    let fps_safe = fps.max(1.0);
    let mut pose = AnimPose::default();

    if in_preset > 0 && in_frames > 0.5 && f < in_frames {
        let u_in = (f / in_frames).clamp(0.0, 1.0);
        pose = compose_pose(pose, eval_in_preset(in_preset, u_in));
    }
    if out_preset > 0 && out_frames > 0.5 {
        let out_start = (tot - out_frames).max(0.0);
        if f > out_start {
            let u_out = ((f - out_start) / out_frames).clamp(0.0, 1.0);
            pose = compose_pose(pose, eval_out_preset(out_preset, u_out));
        }
    }
    if combo_preset > 0 {
        let u_clip = (f / tot).clamp(0.0, 1.0);
        let t_sec = f / fps_safe;
        pose = compose_pose(pose, eval_combo_preset(combo_preset, u_clip, t_sec));
    }
    pose
}

//! Closed-form Logarithmic-Mean Polyline Curve Speed Integrator & Analytic Time-Mapper.
//!
//! For control points `(x_i, y_i)` where `x in [0, 1]` is normalized source progress
//! and `y in [0.1, 16.0]` is instantaneous speed:
//!   On segment `[x_i, x_{i+1}]` of source length `dx * L`, speed varies linearly wrt `x`:
//!     `v(x) = y_i + k * (x - x_i)`, where `k = (y_{i+1} - y_i) / dx`.
//!   Since `dt_target = L * dx_source / v(x)`:
//!     `Delta_T_i = \int_{x_i}^{x_{i+1}} L / v(x) dx = dx * L * ln(y_{i+1} / y_i) / (y_{i+1} - y_i)`
//!   And the inverse mapping `t_target -> x_source` inside segment `i` has an exact closed-form exponential:
//!     `x(tau) = x_i + dx * y_i * (exp(tau * (y_{i+1} - y_i) / (dx * L)) - 1) / (y_{i+1} - y_i)`!
//!   Zero discretization drift, C0 continuous speed everywhere, O(log K) binary search per query!

const MIN_SPEED: f64 = 0.10;
const MAX_SPEED: f64 = 16.0;
const FLAT_EPS: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
struct Segment {
    x0: f64,
    dx: f64,
    y0: f64,
    y1: f64,
    t0: f64,
    dt: f64,
}

fn build_segments(xs: &[f64], ys: &[f64], source_len: f64) -> (Vec<Segment>, f64) {
    let n = xs.len().min(ys.len());
    let l = source_len.max(1e-6);
    if n == 0 {
        return (
            vec![Segment {
                x0: 0.0,
                dx: 1.0,
                y0: 1.0,
                y1: 1.0,
                t0: 0.0,
                dt: l,
            }],
            l,
        );
    }
    if n == 1 {
        let s = ys[0].clamp(MIN_SPEED, MAX_SPEED);
        let dt = l / s;
        return (
            vec![Segment {
                x0: 0.0,
                dx: 1.0,
                y0: s,
                y1: s,
                t0: 0.0,
                dt,
            }],
            dt,
        );
    }

    let mut pts: Vec<(f64, f64)> = (0..n)
        .map(|i| (xs[i].clamp(0.0, 1.0), ys[i].clamp(MIN_SPEED, MAX_SPEED)))
        .collect();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if pts[0].0 > 0.0 {
        pts.insert(0, (0.0, pts[0].1));
    } else {
        pts[0].0 = 0.0;
    }
    let last_idx = pts.len() - 1;
    if pts[last_idx].0 < 1.0 {
        pts.push((1.0, pts[last_idx].1));
    } else {
        pts[last_idx].0 = 1.0;
    }

    let mut segs = Vec::with_capacity(pts.len() - 1);
    let mut t_acc = 0.0_f64;
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        let dx = x1 - x0;
        if dx <= 1e-9 {
            continue;
        }
        let dy = y1 - y0;
        let dt = if dy.abs() < FLAT_EPS {
            (dx * l) / (0.5 * (y0 + y1))
        } else {
            (dx * l * (y1 / y0).ln()) / dy
        };
        segs.push(Segment {
            x0,
            dx,
            y0,
            y1,
            t0: t_acc,
            dt: dt.max(1e-9),
        });
        t_acc += dt.max(1e-9);
    }

    if segs.is_empty() {
        let s = pts[0].1;
        let dt = l / s;
        segs.push(Segment {
            x0: 0.0,
            dx: 1.0,
            y0: s,
            y1: s,
            t0: 0.0,
            dt,
        });
        t_acc = dt;
    }
    (segs, t_acc)
}

pub fn curve_speed_duration(xs: &[f64], ys: &[f64], source_len: f64) -> f64 {
    let (_segs, total_t) = build_segments(xs, ys, source_len);
    total_t
}

/// Map an array of target timeline positions `target_times` in `[0, total_target_duration]`
/// to exact `source_times` in `[0, source_len]` and `inst_speeds` (`v(x)`).
pub fn curve_speed_map_times(
    xs: &[f64],
    ys: &[f64],
    source_len: f64,
    target_times: &[f64],
    out_source_times: &mut [f64],
    out_inst_speeds: &mut [f64],
) -> f64 {
    let l = source_len.max(1e-6);
    let (segs, total_t) = build_segments(xs, ys, l);
    let m = target_times
        .len()
        .min(out_source_times.len())
        .min(out_inst_speeds.len());

    for i in 0..m {
        let t = target_times[i].clamp(0.0, total_t);
        // Binary search segment containing target time `t`
        let idx = match segs.binary_search_by(|s| {
            if t < s.t0 {
                std::cmp::Ordering::Greater
            } else if t > s.t0 + s.dt {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) {
            Ok(k) => k,
            Err(k) => k.saturating_sub(1).min(segs.len() - 1),
        };
        let seg = segs[idx];
        let tau = (t - seg.t0).clamp(0.0, seg.dt);
        let dy = seg.y1 - seg.y0;
        let local_u = if dy.abs() < FLAT_EPS {
            (tau / seg.dt).clamp(0.0, 1.0)
        } else {
            let expo = (tau * dy / (seg.dx * l)).exp();
            ((seg.y0 * (expo - 1.0)) / dy).clamp(0.0, 1.0)
        };
        let x = (seg.x0 + seg.dx * local_u).clamp(0.0, 1.0);
        let v = (seg.y0 + dy * local_u).clamp(MIN_SPEED, MAX_SPEED);
        out_source_times[i] = (x * l).clamp(0.0, l);
        out_inst_speeds[i] = v;
    }
    total_t
}

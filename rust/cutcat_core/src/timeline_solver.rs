//! Magnetic Main-Track (`V1`) Ripple & Cross-Track Attachment Solver + Fast 64-bit FNV-1a Hash.
//!
//! Resolves how attached items on secondary lanes (B-roll `V2+`, captions, stickers, FX, SFX `A1+`)
//! shift when `V1` main-track clips are ripple-deleted, trimmed, reordered, or gap-closed,
//! ensuring zero lane overlaps while keeping attached items anchored to their parent `V1` scene!

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MainSpanChange {
    pub old_start: i64,
    pub old_end: i64,
    pub new_start: i64, // < 0 means this main-track clip was deleted!
    pub new_end: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttachedItemSpan {
    pub lane_id: i32,
    pub start: i64,
    pub duration: i64,
    pub locked: i32,
}

/// Compute collision-free new `start` frames for every attached item across all lanes.
pub fn solve_magnetic_attachments(
    main_changes: &[MainSpanChange],
    items: &[AttachedItemSpan],
    out_new_starts: &mut [i64],
) {
    let n = items.len().min(out_new_starts.len());
    if n == 0 {
        return;
    }

    // 1. Compute desired raw start for each item from its parent V1 anchor
    let mut desired: Vec<i64> = Vec::with_capacity(n);
    for i in 0..n {
        let it = items[i];
        if it.locked != 0 || main_changes.is_empty() {
            desired.push(it.start);
            continue;
        }
        // Find matching parent main-track clip containing `it.start` (or closest preceding clip)
        let mut matched: Option<&MainSpanChange> = None;
        for mc in main_changes {
            if mc.old_start <= it.start && it.start < mc.old_end {
                matched = Some(mc);
                break;
            }
        }
        if matched.is_none() {
            // Fallback: anchor to the closest preceding main-track clip that moved
            let mut best_end = i64::MIN;
            for mc in main_changes {
                if mc.old_end <= it.start && mc.old_end > best_end {
                    best_end = mc.old_end;
                    matched = Some(mc);
                }
            }
        }

        let target_start = if let Some(mc) = matched {
            if mc.new_start >= 0 {
                // Parent survived and moved/trimmed: preserve relative offset from parent start
                let rel = it.start - mc.old_start;
                (mc.new_start + rel).max(0)
            } else {
                // Parent was ripple-deleted: shift left by the deleted parent's span
                // up to the deletion cut point
                let cut_len = (mc.old_end - mc.old_start).max(0);
                if it.start >= mc.old_end {
                    (it.start - cut_len).max(0)
                } else {
                    mc.old_start.max(0)
                }
            }
        } else {
            it.start
        };
        desired.push(target_start);
    }

    // 2. Enforce non-overlap per `lane_id` while preserving relative chronological order
    let mut by_lane: std::collections::BTreeMap<i32, Vec<usize>> = std::collections::BTreeMap::new();
    for i in 0..n {
        by_lane.entry(items[i].lane_id).or_default().push(i);
    }

    for (_lane, mut indices) in by_lane {
        indices.sort_by_key(|&idx| (desired[idx], items[idx].start, idx));
        // Pin locked items first, push unlocked items forward if needed so zero overlaps occur
        let mut cursor: i64 = 0;
        for &idx in &indices {
            if items[idx].locked != 0 {
                out_new_starts[idx] = items[idx].start;
                cursor = cursor.max(items[idx].start + items[idx].duration.max(1));
            } else {
                let mut s = desired[idx].max(cursor);
                // Also check if placing `[s, s + dur)` collides with any future locked item on this lane
                let dur = items[idx].duration.max(1);
                loop {
                    let mut collided_end: Option<i64> = None;
                    for &other in &indices {
                        if items[other].locked != 0 {
                            let os = items[other].start;
                            let oe = os + items[other].duration.max(1);
                            if s < oe && os < s + dur {
                                collided_end = Some(oe);
                                break;
                            }
                        }
                    }
                    if let Some(oe) = collided_end {
                        s = oe;
                    } else {
                        break;
                    }
                }
                out_new_starts[idx] = s;
                cursor = s + dur;
            }
        }
    }
}

/// Fast deterministic 64-bit FNV-1a hash for COW dirty-node & GPU cache fingerprinting.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

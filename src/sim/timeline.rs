//! Synthetic video timeline fixture.
//!
//! Generates a list of frames at a configured rate with periodic IDRs and
//! optional recording gaps. Each frame's payload is a deterministic
//! 16-byte header `[ts_ms i64 LE | source_gop_ms i64 LE]` so the
//! [`super::FakeDecoder`] can recover the timestamp from the bytes it
//! receives, mirroring the way the real decoder's output PTS is keyed.

use std::sync::Arc;

use crate::cache::EncodedFrame;

#[derive(Debug, Clone)]
pub struct TimelineSpec {
    pub start_ms: i64,
    pub duration_ms: i64,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub gop_period_ms: i64,
    pub gaps: Vec<(i64, i64)>,
    pub frame_bytes: usize,
    pub keyframe_bytes: usize,
}

impl TimelineSpec {
    pub fn smooth_30fps(start_ms: i64, duration_ms: i64) -> Self {
        Self {
            start_ms,
            duration_ms,
            frame_rate_num: 30,
            frame_rate_den: 1,
            gop_period_ms: 1_000,
            gaps: Vec::new(),
            frame_bytes: 200,
            keyframe_bytes: 2_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimelineFrame {
    pub ts_ms: i64,
    pub is_key: bool,
    pub gop_start_ms: i64,
    pub data: Arc<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct GopSpec {
    pub start_ms: i64,
    pub end_ms: i64,
    pub next_ms: i64,
}

/// In-memory deterministic video timeline.
pub struct VideoTimeline {
    pub frames: Vec<TimelineFrame>,
    pub gops: Vec<GopSpec>,
}

impl VideoTimeline {
    pub fn build(spec: &TimelineSpec) -> Self {
        let frame_period_ms =
            (1_000 * spec.frame_rate_den as i64) / (spec.frame_rate_num.max(1) as i64);
        let mut frames: Vec<TimelineFrame> = Vec::new();
        let mut current_gop_start = spec.start_ms;
        let end_ms = spec.start_ms + spec.duration_ms;
        let mut ts = spec.start_ms;
        while ts < end_ms {
            if in_gap(ts, &spec.gaps) {
                ts += frame_period_ms.max(1);
                continue;
            }
            let is_key = ts == spec.start_ms
                || (ts - current_gop_start) >= spec.gop_period_ms
                || prev_frame_was_in_gap(&frames, ts, frame_period_ms);
            if is_key {
                current_gop_start = ts;
            }
            let frame_bytes = if is_key {
                spec.keyframe_bytes
            } else {
                spec.frame_bytes
            };
            frames.push(TimelineFrame {
                ts_ms: ts,
                is_key,
                gop_start_ms: current_gop_start,
                data: synth_payload(ts, current_gop_start, frame_bytes),
            });
            ts += frame_period_ms.max(1);
        }
        let gops = derive_gops(&frames);
        Self { frames, gops }
    }

    /// Build a `Chunk` payload starting from the earliest frame whose
    /// `ts_ms >= target_ms`, snapped backward to that frame's containing
    /// GOP start. Returns up to `max_gops` consecutive GOPs plus the
    /// `next_ms` value the server would attach.
    pub fn chunk_starting_at(
        &self,
        target_ms: i64,
        max_gops: usize,
    ) -> Option<(Vec<EncodedFrame>, i64)> {
        self.chunk_at_gop_index(self.gop_index_at_or_after(target_ms)?, max_gops)
    }

    pub fn chunk_for_seek(
        &self,
        target_ms: i64,
        max_gops: usize,
        snap_small_forward_gaps_to_previous_gop: bool,
    ) -> Option<(Vec<EncodedFrame>, i64)> {
        let snap_gop_idx = if snap_small_forward_gaps_to_previous_gop {
            self.gop_index_for_vgs_seek(target_ms)?
        } else {
            self.gop_index_at_or_after(target_ms)?
        };
        self.chunk_at_gop_index(snap_gop_idx, max_gops)
    }

    pub fn keyframe_preview_for_seek(
        &self,
        target_ms: i64,
        nearest: bool,
    ) -> Option<(Vec<EncodedFrame>, i64)> {
        let gop_idx = if nearest {
            self.nearest_gop_index(target_ms)?
        } else {
            self.gop_index_at_or_after(target_ms)?
        };
        let gop = &self.gops[gop_idx];
        let frame = self.frames.iter().find(|f| f.ts_ms == gop.start_ms)?;
        Some((
            vec![EncodedFrame {
                ts_ms: frame.ts_ms,
                is_key: frame.is_key,
                data: frame.data.clone(),
            }],
            gop.next_ms,
        ))
    }

    fn gop_index_at_or_after(&self, target_ms: i64) -> Option<usize> {
        self.gops.iter().position(|g| g.end_ms >= target_ms)
    }

    fn gop_index_for_vgs_seek(&self, target_ms: i64) -> Option<usize> {
        if let Some((idx, _)) = self
            .gops
            .iter()
            .enumerate()
            .find(|(_, g)| target_ms > g.end_ms && target_ms < g.next_ms)
        {
            return Some(idx);
        }
        self.gop_index_at_or_after(target_ms)
    }

    fn nearest_gop_index(&self, target_ms: i64) -> Option<usize> {
        let after = self
            .gops
            .iter()
            .enumerate()
            .find(|(_, g)| g.start_ms >= target_ms);
        let before = self
            .gops
            .iter()
            .enumerate()
            .rev()
            .find(|(_, g)| g.start_ms <= target_ms);
        match (before, after) {
            (Some((bi, bg)), Some((ai, ag))) => {
                let before_dist = target_ms.saturating_sub(bg.start_ms).abs();
                let after_dist = ag.start_ms.saturating_sub(target_ms).abs();
                if before_dist <= after_dist {
                    Some(bi)
                } else {
                    Some(ai)
                }
            }
            (Some((bi, _)), None) => Some(bi),
            (None, Some((ai, _))) => Some(ai),
            (None, None) => None,
        }
    }

    fn chunk_at_gop_index(
        &self,
        snap_gop_idx: usize,
        max_gops: usize,
    ) -> Option<(Vec<EncodedFrame>, i64)> {
        let last_idx = (snap_gop_idx + max_gops.max(1)).min(self.gops.len()) - 1;
        let last_gop = &self.gops[last_idx];
        let start_ts = self.gops[snap_gop_idx].start_ms;
        let end_ts = last_gop.end_ms;
        let mut frames: Vec<EncodedFrame> = Vec::new();
        for f in &self.frames {
            if f.ts_ms < start_ts {
                continue;
            }
            if f.ts_ms > end_ts {
                break;
            }
            frames.push(EncodedFrame {
                ts_ms: f.ts_ms,
                is_key: f.is_key,
                data: f.data.clone(),
            });
        }
        Some((frames, last_gop.next_ms))
    }

    pub fn first_ts(&self) -> i64 {
        self.frames.first().map(|f| f.ts_ms).unwrap_or(0)
    }

    pub fn last_ts(&self) -> i64 {
        self.frames.last().map(|f| f.ts_ms).unwrap_or(0)
    }
}

fn in_gap(ts: i64, gaps: &[(i64, i64)]) -> bool {
    for (lo, hi) in gaps {
        if ts >= *lo && ts < *hi {
            return true;
        }
    }
    false
}

fn prev_frame_was_in_gap(frames: &[TimelineFrame], ts: i64, frame_period_ms: i64) -> bool {
    let Some(prev) = frames.last() else {
        return false;
    };
    (ts - prev.ts_ms) > frame_period_ms.saturating_mul(2)
}

fn synth_payload(ts_ms: i64, gop_start_ms: i64, frame_bytes: usize) -> Arc<Vec<u8>> {
    let mut buf = vec![0u8; frame_bytes.max(16)];
    buf[0..8].copy_from_slice(&ts_ms.to_le_bytes());
    buf[8..16].copy_from_slice(&gop_start_ms.to_le_bytes());
    Arc::new(buf)
}

/// Decode the synthetic header back into `(ts_ms, gop_start_ms)`.
pub fn parse_payload(data: &[u8]) -> Option<(i64, i64)> {
    if data.len() < 16 {
        return None;
    }
    let mut ts_bytes = [0u8; 8];
    let mut gop_bytes = [0u8; 8];
    ts_bytes.copy_from_slice(&data[0..8]);
    gop_bytes.copy_from_slice(&data[8..16]);
    Some((i64::from_le_bytes(ts_bytes), i64::from_le_bytes(gop_bytes)))
}

fn derive_gops(frames: &[TimelineFrame]) -> Vec<GopSpec> {
    let mut gops: Vec<GopSpec> = Vec::new();
    let mut current_start: Option<i64> = None;
    let mut last_ts: i64 = 0;
    for f in frames {
        if f.is_key {
            if let Some(start) = current_start {
                gops.push(GopSpec {
                    start_ms: start,
                    end_ms: last_ts,
                    next_ms: f.ts_ms,
                });
            }
            current_start = Some(f.ts_ms);
        }
        last_ts = f.ts_ms;
    }
    if let Some(start) = current_start {
        gops.push(GopSpec {
            start_ms: start,
            end_ms: last_ts,
            next_ms: last_ts + 33,
        });
    }
    gops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_a_smooth_timeline_with_periodic_keyframes() {
        let spec = TimelineSpec::smooth_30fps(0, 2_000);
        let tl = VideoTimeline::build(&spec);
        // 30 fps over 2s ≈ 60 frames.
        assert!(
            tl.frames.len() >= 58 && tl.frames.len() <= 62,
            "got {}",
            tl.frames.len()
        );
        let keys: Vec<i64> = tl
            .frames
            .iter()
            .filter(|f| f.is_key)
            .map(|f| f.ts_ms)
            .collect();
        assert!(keys.contains(&0));
        assert!(keys.iter().any(|&t| t >= 1_000));
    }

    #[test]
    fn header_round_trip() {
        let spec = TimelineSpec::smooth_30fps(500, 100);
        let tl = VideoTimeline::build(&spec);
        for f in &tl.frames {
            let (ts, gop) = parse_payload(&f.data).unwrap();
            assert_eq!(ts, f.ts_ms);
            assert_eq!(gop, f.gop_start_ms);
        }
    }

    #[test]
    fn chunk_starting_at_returns_aligned_gop() {
        let spec = TimelineSpec::smooth_30fps(0, 5_000);
        let tl = VideoTimeline::build(&spec);
        let (frames, _next_ms) = tl.chunk_starting_at(2_500, 1).expect("chunk");
        assert!(frames.first().unwrap().is_key);
        assert!(frames.first().unwrap().ts_ms <= 2_500);
        assert!(frames.last().unwrap().ts_ms > 2_500);
    }

    #[test]
    fn gaps_are_skipped() {
        let mut spec = TimelineSpec::smooth_30fps(0, 5_000);
        spec.gaps = vec![(2_000, 3_000)];
        let tl = VideoTimeline::build(&spec);
        let in_gap_count = tl
            .frames
            .iter()
            .filter(|f| f.ts_ms >= 2_000 && f.ts_ms < 3_000)
            .count();
        assert_eq!(in_gap_count, 0);
        let after_gap_first_key = tl.frames.iter().find(|f| f.ts_ms >= 3_000 && f.is_key);
        assert!(after_gap_first_key.is_some(), "expected re-IDR after gap");
    }
}

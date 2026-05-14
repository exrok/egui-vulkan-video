//! Sorted-by-frame-timestamp cache of decoded NV12 frames, with a
//! freshness-aware lookup that classifies the canonical frame relative to a
//! target playhead.
//!
//! The old [`std::collections::VecDeque`]-based cache had two problems:
//!   1. Push order tracked decode order, not PTS order. After a server seek
//!      that produced frames overlapping or behind already-buffered frames
//!      the deque ended up unsorted, and `iter().rev().find` returned the
//!      wrong frame.
//!   2. `frame_at` returned the latest decoded frame whose ts was at-or-below
//!      the playhead, regardless of how stale it was. A 400ms-behind frame
//!      was treated identically to a fresh one, so when a chunk's decoded
//!      frames trickled in past a forward jump the UI re-blitted each one
//!      and visibly replayed the past at the repaint cadence.
//!
//! [`DecodedCache`] is a [`BTreeMap`] keyed by the VGS global frame timestamp,
//! so insert order is irrelevant and lookups are `O(log n)`.
//! [`DecodedCache::lookup`] returns the latest decoded frame whose timestamp
//! is at or before the requested playhead. That floor-by-timestamp rule is
//! the same rule the ML annotation overlay uses, so video and boxes stay
//! synchronized even when the playhead lands between recorded frames.
//!
//! Textures are stored as a cfg-aliased [`TexturePayload`] so the UI
//! thread can clone cheaply and dedup blits by pointer identity rather
//! than by timestamp. Production carries `Arc<wgpu::Texture>`, tests
//! carry a CPU-only stand-in.

use std::collections::BTreeMap;

use crate::decoder::DecodedFrame;
use crate::payload::TexturePayload;

/// Sorted decoded-frame cache, bounded by frame count and a time window
/// around the latest announced playhead.
pub struct DecodedCache {
    frames: BTreeMap<i64, CachedDecodedFrame>,
    bytes_used: usize,
    bytes_budget: usize,
    keep_behind_ms: i64,
    keep_ahead_ms: i64,
}

pub struct CachedDecodedFrame {
    pub frame: DecodedFrame,
    pub frame_id: u64,
    pub epoch: u64,
    pub estimated_duration_ms: i64,
    pub byte_size: usize,
}

/// Classification of the floor decoded frame relative to a target playhead.
pub enum FrameLookup {
    /// Frame is within `freshness_window_ms` of the playhead. Safe to blit.
    Ready {
        ts_ms: i64,
        frame_id: u64,
        epoch: u64,
        estimated_duration_ms: i64,
        texture: TexturePayload,
    },
    /// Floor frame is older than the ready window but within `hold_ms`. The UI
    /// may present it during motion, with overlays keyed to this frame's
    /// timestamp, while the worker continues chasing the exact floor target.
    Stale {
        ts_ms: i64,
        frame_id: u64,
        epoch: u64,
        estimated_duration_ms: i64,
        texture: TexturePayload,
        age_ms: i64,
    },
    /// Nothing close enough. UI shows the last blitted texture plus a badge.
    Buffering,
}

impl DecodedCache {
    pub fn new(bytes_budget: usize, keep_behind_ms: i64, keep_ahead_ms: i64) -> Self {
        Self {
            frames: BTreeMap::new(),
            bytes_used: 0,
            bytes_budget,
            keep_behind_ms,
            keep_ahead_ms,
        }
    }

    pub fn insert(&mut self, frame: CachedDecodedFrame) {
        let key = frame.frame.ts_ms;
        let byte_size = frame.byte_size;
        if let Some(previous) = self.frames.insert(key, frame) {
            self.bytes_used = self.bytes_used.saturating_sub(previous.byte_size);
        }
        self.bytes_used = self.bytes_used.saturating_add(byte_size);
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn set_budget(&mut self, bytes_budget: usize) {
        self.bytes_budget = bytes_budget;
    }

    pub fn first_ts(&self) -> Option<i64> {
        self.frames.keys().next().copied()
    }

    pub fn last_ts(&self) -> Option<i64> {
        self.frames.keys().next_back().copied()
    }

    pub fn contains(&self, ts_ms: i64) -> bool {
        self.frames.contains_key(&ts_ms)
    }

    /// Returns true if any cached frame's PTS falls in `[lo, hi]`. Planner
    /// coverage checks use this on specific windows because stale state like
    /// `last_fed` can claim a GOP was fed even when its outputs were evicted
    /// by `evict_for_playhead` shortly after.
    pub fn frames_in_range(&self, lo: i64, hi: i64) -> bool {
        self.frames.range(lo..=hi).next().is_some()
    }

    pub fn frames_in_range_for_epoch(&self, lo: i64, hi: i64, epoch: u64) -> bool {
        self.frames
            .range(lo..=hi)
            .any(|(_, frame)| frame.epoch == epoch)
    }

    pub fn last_ts_for_epoch(&self, epoch: u64) -> Option<i64> {
        self.frames
            .iter()
            .rev()
            .find_map(|(&ts, frame)| (frame.epoch == epoch).then_some(ts))
    }

    pub fn floor_ts_for_epoch(&self, t_ms: i64, epoch: u64) -> Option<i64> {
        self.frames
            .range(..=t_ms)
            .rev()
            .find_map(|(&ts, frame)| (frame.epoch == epoch).then_some(ts))
    }

    pub fn clear(&mut self) {
        self.frames.clear();
        self.bytes_used = 0;
    }

    /// Drop everything at or after `t_ms`. Used right before a server-seek
    /// to `t_ms` so the about-to-be-replaced future window is gone.
    pub fn retain_before(&mut self, t_ms: i64) {
        let tail = self.frames.split_off(&t_ms);
        for frame in tail.into_values() {
            self.bytes_used = self.bytes_used.saturating_sub(frame.byte_size);
        }
    }

    /// Return the canonical frame for `t_ms`, classified by freshness.
    ///
    /// The canonical frame is the latest decoded frame with
    /// `frame_ts_ms <= t_ms`; future frames are never returned for a target
    /// because overlays are keyed to exact VGS frame timestamps.
    pub fn lookup(&self, t_ms: i64, freshness_window_ms: i64, hold_ms: i64) -> FrameLookup {
        let Some((&ts, frame)) = self.frames.range(..=t_ms).next_back() else {
            return FrameLookup::Buffering;
        };
        classify_cached_frame(ts, frame, t_ms, freshness_window_ms, hold_ms)
    }

    pub fn lookup_for_epoch(
        &self,
        t_ms: i64,
        epoch: u64,
        freshness_window_ms: i64,
        hold_ms: i64,
    ) -> FrameLookup {
        let Some((&ts, frame)) = self
            .frames
            .range(..=t_ms)
            .rev()
            .find(|(_, frame)| frame.epoch == epoch)
        else {
            return FrameLookup::Buffering;
        };
        classify_cached_frame(ts, frame, t_ms, freshness_window_ms, hold_ms)
    }

    /// Drop frames outside `[playhead - keep_behind, playhead + keep_ahead]`
    /// and enforce the byte-budget cap.
    ///
    /// Cap eviction protects the frame nearest the playhead and drops the
    /// farthest retained edge. Presentation has its own short queue, but
    /// keeping the nearest decoded texture avoids seek/scrub loops where
    /// the exact target frame is decoded and immediately evicted.
    pub fn evict_for_playhead(&mut self, playhead_ms: i64) {
        let lo = playhead_ms.saturating_sub(self.keep_behind_ms);
        let hi = playhead_ms.saturating_add(self.keep_ahead_ms);
        let drop_keys: Vec<i64> = self
            .frames
            .keys()
            .copied()
            .filter(|&ts| ts < lo || ts > hi)
            .collect();
        for key in drop_keys {
            self.remove(key);
        }
        while self.bytes_used > self.bytes_budget {
            let Some(first) = self.first_ts() else {
                break;
            };
            let Some(last) = self.last_ts() else { break };
            let first_dist = (playhead_ms - first).abs();
            let last_dist = (last - playhead_ms).abs();
            let drop_key = if first < playhead_ms && first_dist > 100 {
                first
            } else if first_dist > last_dist {
                first
            } else if last_dist > first_dist {
                last
            } else if first < playhead_ms {
                first
            } else {
                last
            };
            self.remove(drop_key);
        }
    }

    fn remove(&mut self, key: i64) {
        if let Some(frame) = self.frames.remove(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(frame.byte_size);
        }
    }
}

fn classify_cached_frame(
    ts: i64,
    frame: &CachedDecodedFrame,
    t_ms: i64,
    freshness_window_ms: i64,
    hold_ms: i64,
) -> FrameLookup {
    let signed_age = t_ms - ts;
    let age = signed_age.abs();
    if age <= freshness_window_ms {
        FrameLookup::Ready {
            ts_ms: ts,
            frame_id: frame.frame_id,
            epoch: frame.epoch,
            estimated_duration_ms: frame.estimated_duration_ms,
            texture: frame.frame.texture.clone(),
        }
    } else if age <= hold_ms {
        FrameLookup::Stale {
            ts_ms: ts,
            frame_id: frame.frame_id,
            epoch: frame.epoch,
            estimated_duration_ms: frame.estimated_duration_ms,
            texture: frame.frame.texture.clone(),
            age_ms: signed_age,
        }
    } else {
        FrameLookup::Buffering
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload::TestPayload;
    use std::sync::Arc;

    fn frame(ts_ms: i64) -> CachedDecodedFrame {
        CachedDecodedFrame {
            frame: DecodedFrame {
                ts_ms,
                texture: Arc::new(TestPayload {
                    ts_ms,
                    seq: ts_ms as u64,
                    source_gop_ms: 0,
                }),
            },
            frame_id: ts_ms as u64,
            epoch: 1,
            estimated_duration_ms: 33,
            byte_size: 1,
        }
    }

    fn populate(cache: &mut DecodedCache, timestamps: &[i64]) {
        for ts in timestamps {
            cache.insert(frame(*ts));
        }
    }

    #[test]
    fn lookup_within_window_returns_ready() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[100, 133, 166]);
        let r = c.lookup(140, 50, 1_000);
        match r {
            FrameLookup::Ready { ts_ms, .. } => assert_eq!(ts_ms, 133),
            other => panic!("expected Ready, got {:?}", discriminant_name(&other)),
        }
    }

    #[test]
    fn lookup_outside_window_returns_stale() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[100]);
        let r = c.lookup(500, 50, 1_000);
        match r {
            FrameLookup::Stale { ts_ms, age_ms, .. } => {
                assert_eq!(ts_ms, 100);
                assert_eq!(age_ms, 400);
            }
            other => panic!("expected Stale, got {:?}", discriminant_name(&other)),
        }
    }

    #[test]
    fn lookup_far_returns_buffering() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[100]);
        let r = c.lookup(5_000, 50, 1_000);
        assert!(matches!(r, FrameLookup::Buffering));
    }

    #[test]
    fn lookup_empty_returns_buffering() {
        let c = DecodedCache::new(120, 2_000, 4_000);
        assert!(matches!(c.lookup(0, 50, 1_000), FrameLookup::Buffering));
    }

    #[test]
    fn lookup_for_epoch_ignores_stale_epoch_and_future_frames() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        c.insert(CachedDecodedFrame {
            epoch: 1,
            ..frame(100)
        });
        c.insert(CachedDecodedFrame {
            epoch: 2,
            ..frame(140)
        });

        assert!(matches!(
            c.lookup_for_epoch(100, 2, 50, 1_000),
            FrameLookup::Buffering
        ));

        match c.lookup_for_epoch(150, 2, 50, 1_000) {
            FrameLookup::Ready { ts_ms, epoch, .. } => {
                assert_eq!(ts_ms, 140);
                assert_eq!(epoch, 2);
            }
            other => panic!(
                "expected epoch-filtered Ready, got {:?}",
                discriminant_name(&other)
            ),
        }
    }

    #[test]
    fn lookup_uses_floor_frame_not_future_nearest() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[0, 100]);
        let r = c.lookup(50, 50, 1_000);
        match r {
            FrameLookup::Ready { ts_ms, .. } => {
                assert_eq!(ts_ms, 0);
            }
            other => panic!("expected Ready, got {:?}", discriminant_name(&other)),
        }

        match c.lookup(99, 50, 1_000) {
            FrameLookup::Stale { ts_ms, .. } | FrameLookup::Ready { ts_ms, .. } => {
                assert_eq!(ts_ms, 0, "future frame at 100 must not be selected")
            }
            other => panic!(
                "expected a floor lookup, got {:?}",
                discriminant_name(&other)
            ),
        }
    }

    #[test]
    fn evict_for_playhead_keeps_window() {
        let mut c = DecodedCache::new(120, 1_000, 1_000);
        populate(&mut c, &[0, 500, 1_000, 1_500, 2_000, 2_500, 3_000]);
        c.evict_for_playhead(1_500);
        assert!(c.contains(500));
        assert!(c.contains(1_500));
        assert!(c.contains(2_500));
        assert!(!c.contains(0));
        assert!(!c.contains(3_000));
    }

    #[test]
    fn evict_at_capacity_drops_past_when_present() {
        let mut c = DecodedCache::new(2, 10_000, 10_000);
        populate(&mut c, &[0, 100, 200]);
        c.evict_for_playhead(150);
        assert!(c.contains(100));
        assert!(c.contains(200));
        assert!(!c.contains(0));
    }

    #[test]
    fn evict_at_capacity_startup_edge_protects_target() {
        // With a presentation queue the exact target frame is more important
        // than far-future lead; dropping it can make scrubs re-decode forever.
        let mut c = DecodedCache::new(2, 10_000, 10_000);
        populate(&mut c, &[1_000, 1_033, 1_066]);
        c.evict_for_playhead(1_000);
        assert!(c.contains(1_000));
        assert!(c.contains(1_033));
        assert!(!c.contains(1_066));
    }

    #[test]
    fn evict_at_capacity_backward_scrub_drops_future() {
        // Playhead landed before any cached frame; drop the farthest
        // future to make room for the soon-to-be-fetched window.
        let mut c = DecodedCache::new(2, 10_000, 10_000);
        populate(&mut c, &[1_000, 1_100, 1_200]);
        c.evict_for_playhead(500);
        assert!(c.contains(1_000));
        assert!(c.contains(1_100));
        assert!(!c.contains(1_200));
    }

    #[test]
    fn frames_in_range_detects_partial() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[100, 200, 300]);
        assert!(c.frames_in_range(150, 250));
        assert!(c.frames_in_range(100, 100));
        assert!(c.frames_in_range(300, 300));
        assert!(!c.frames_in_range(0, 50));
        assert!(!c.frames_in_range(400, 500));
    }

    #[test]
    fn retain_before_drops_tail() {
        let mut c = DecodedCache::new(120, 2_000, 4_000);
        populate(&mut c, &[100, 200, 300, 400]);
        c.retain_before(250);
        assert!(c.contains(100));
        assert!(c.contains(200));
        assert!(!c.contains(300));
        assert!(!c.contains(400));
    }

    fn discriminant_name(lookup: &FrameLookup) -> &'static str {
        match lookup {
            FrameLookup::Ready { .. } => "Ready",
            FrameLookup::Stale { .. } => "Stale",
            FrameLookup::Buffering => "Buffering",
        }
    }
}

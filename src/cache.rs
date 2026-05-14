//! Encoded H.26x bytes cache. Stores raw NAL units grouped into GOPs (one
//! per IDR), so the decode side can re-feed them locally for backward
//! scrubs without another network round trip.
//!
//! Two-tier picture:
//!   * [`EncodedCache`] (this module) — raw bytes, large window
//!     (~30 s at 4 Mbps with the default 64 MiB budget). Cheap to keep.
//!   * [`crate::decoded::DecodedCache`] — GPU NV12 textures, narrow
//!     window around the playhead. Expensive but indexed by display PTS.
//!
//! GOP boundaries are detected from the `is_key` flag carried on every
//! transport-provided encoded frame. A chunk may contain multiple GOPs if the
//! backing store stitches consecutive segments together; the cache splits on
//! every `is_key=true` so the decoder always gets a fresh IDR when it crosses
//! a GOP boundary.

use std::collections::BTreeMap;
use std::sync::Arc;

/// Minimum `next_ms - end_ms` span required for [`EncodedCache::effective_target`]
/// to treat the range between two cached GOPs as a recording gap to skip over.
/// At 30fps the natural `next_ms - end_ms` between adjacent IDRs is ~33ms (one
/// frame interval), so this threshold has to comfortably exceed that.
pub const GAP_THRESHOLD_MS: i64 = 200;

/// One IDR-to-next-IDR group of pictures. Frames are stored in decode
/// order (the order the wire delivered them), with `frames[0].is_key`
/// always true. Display-order reordering happens inside the decoder.
pub struct EncodedGop {
    pub start_ms: i64,
    pub end_ms: i64,
    /// False for keyframe-preview responses. Preview stubs are useful for
    /// immediate display but must not be treated as full encoded coverage.
    pub complete: bool,
    /// `chunk.next` from the server-side response that delivered this GOP.
    /// For a final GOP in a multi-GOP chunk it's the natural continuation
    /// timestamp the server will respond to next; for an earlier GOP in
    /// the same chunk it's the start of the GOP that immediately follows.
    pub next_ms: i64,
    pub frames: Vec<EncodedFrame>,
    pub bytes: usize,
}

impl EncodedGop {
    /// Latest encoded frame timestamp in this GOP at or before `t_ms`.
    ///
    /// VGS frame timestamps are the synchronization clock used by annotations,
    /// so exact-target selection must be floor-by-frame-timestamp rather than
    /// nearest-keyframe or nearest-decoded-frame.
    pub fn floor_frame_ts(&self, t_ms: i64) -> Option<i64> {
        self.frames
            .iter()
            .rev()
            .find(|frame| frame.ts_ms <= t_ms)
            .map(|frame| frame.ts_ms)
    }
}

pub struct EncodedFrame {
    pub ts_ms: i64,
    pub is_key: bool,
    pub data: Arc<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AddChunkSummary {
    pub frame_count: usize,
    pub first_ts: Option<i64>,
    pub last_ts: Option<i64>,
    pub next_ms: i64,
    pub inserted_gops: usize,
    pub replaced_gops: usize,
}

impl AddChunkSummary {
    pub fn advanced_past(&self, target_ms: i64) -> bool {
        self.last_ts.is_some_and(|ts| ts >= target_ms) || self.next_ms > target_ms
    }
}

pub struct EncodedCache {
    gops: BTreeMap<i64, EncodedGop>,
    bytes_used: usize,
    bytes_budget: usize,
}

impl EncodedCache {
    pub fn new(bytes_budget: usize) -> Self {
        Self {
            gops: BTreeMap::new(),
            bytes_used: 0,
            bytes_budget,
        }
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn gop_count(&self) -> usize {
        self.gops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gops.is_empty()
    }

    /// All GOPs in start-time order. Used by the planner to find the
    /// latest-known continuation point.
    pub fn gops(&self) -> impl DoubleEndedIterator<Item = &EncodedGop> {
        self.gops.values()
    }

    /// GOP whose `[start_ms, end_ms]` range brackets `t_ms`. None if `t_ms`
    /// falls in a gap or outside the cached range.
    pub fn gop_for(&self, t_ms: i64) -> Option<&EncodedGop> {
        let (_, gop) = self.gops.range(..=t_ms).next_back()?;
        if gop.start_ms <= t_ms && t_ms <= gop.end_ms {
            Some(gop)
        } else {
            None
        }
    }

    /// GOP whose `start_ms` exactly matches `start_ms`. Direct lookup
    /// — used by the worker to fetch the GOP it already chose during
    /// planning.
    pub fn gop_for_start(&self, start_ms: i64) -> Option<&EncodedGop> {
        self.gops.get(&start_ms)
    }

    /// Remove one cached GOP by start timestamp, returning it if present.
    pub fn remove_gop(&mut self, start_ms: i64) -> Option<EncodedGop> {
        let removed = self.gops.remove(&start_ms)?;
        self.bytes_used = self.bytes_used.saturating_sub(removed.bytes);
        Some(removed)
    }

    /// First GOP whose `start_ms >= t_ms`. Used by the planner to bridge
    /// the inter-GOP gap: if `resume_from` falls between GOP_A's end and
    /// GOP_B's start, [`gop_for`] returns `None` but the right next action
    /// is to decode GOP_B.
    pub fn gop_at_or_after(&self, t_ms: i64) -> Option<&EncodedGop> {
        self.gops.range(t_ms..).next().map(|(_, g)| g)
    }

    /// Return the GOP and frame timestamp for the exact display target:
    /// greatest known frame timestamp `<= t_ms`.
    ///
    /// This intentionally returns a frame from the previous GOP when `t_ms`
    /// falls into the small interval between a GOP's last display timestamp
    /// and the next keyframe. That is the frame the overlay stream expects.
    pub fn floor_frame_at_or_before(&self, t_ms: i64) -> Option<(i64, i64)> {
        let (&gop_start, gop) = self.gops.range(..=t_ms).next_back()?;
        if !gop.complete {
            return None;
        }
        if t_ms > gop.end_ms && t_ms >= gop.next_ms {
            return None;
        }
        let frame_ts = gop.floor_frame_ts(t_ms)?;
        Some((gop_start, frame_ts))
    }

    /// If `t_ms` falls inside a known *recording gap* (after a GOP's
    /// `end_ms` but before its `next_ms`, AND `next_ms - end_ms` is larger
    /// than [`GAP_THRESHOLD_MS`]), return `next_ms` so the planner jumps
    /// past the void instead of seeking into it forever. Otherwise return
    /// `t_ms` unchanged.
    ///
    /// The threshold matters: every adjacent pair of GOPs has a small
    /// `next_ms - end_ms` gap of one frame interval (~33ms at 30fps), because
    /// `end_ms` is the *decode-order* last frame's PTS, not the display-order
    /// last frame's PTS. Without the threshold, every normal IDR boundary
    /// gets treated as a gap and the planner skips over the GOP that
    /// actually contains the seek target.
    pub fn effective_target(&self, t_ms: i64) -> i64 {
        if let Some((_, gop)) = self.gops.range(..=t_ms).next_back() {
            let span = gop.next_ms.saturating_sub(gop.end_ms);
            if gop.complete && t_ms > gop.end_ms && t_ms < gop.next_ms && span > GAP_THRESHOLD_MS {
                return gop.next_ms;
            }
        }
        t_ms
    }

    /// Canonicalize a timestamp before it goes onto the VGS wire.
    ///
    /// A request for the small display-time gap between a GOP's decode-order
    /// `end_ms` and its `next_ms` can be snapped backward by the server to the
    /// same keyframe-aligned chunk we already have. Locally we still preserve
    /// the small gap so the planner can pick already-cached adjacent GOPs, but
    /// over the network the only progress-making request is the next keyframe.
    pub fn canonical_fetch_target(&self, t_ms: i64) -> i64 {
        if let Some((_, gop)) = self.gops.range(..=t_ms).next_back()
            && gop.complete
            && t_ms > gop.end_ms
            && t_ms <= gop.next_ms
        {
            return gop.next_ms;
        }
        t_ms
    }

    /// Append a chunk's frames. The chunk is split on `is_key=true`
    /// boundaries. `chunk_next_ms` is attached to the final GOP; earlier
    /// GOPs in the same chunk get the next GOP's start as their `next_ms`.
    ///
    /// Invariant: callers always feed chunks aligned so the first frame
    /// is a keyframe, and two GOPs never straddle the same time range. The
    /// insert path replaces a same-`start_ms` entry, but doesn't reconcile
    /// neighbour ranges — the server's GOP-aligned delivery makes that
    /// reconciliation unnecessary in practice.
    pub fn add_chunk(&mut self, frames: Vec<EncodedFrame>, chunk_next_ms: i64) -> AddChunkSummary {
        self.add_chunk_with_coverage(frames, chunk_next_ms, true)
    }

    pub fn add_chunk_with_coverage(
        &mut self,
        frames: Vec<EncodedFrame>,
        chunk_next_ms: i64,
        complete: bool,
    ) -> AddChunkSummary {
        let mut summary = AddChunkSummary {
            frame_count: frames.len(),
            first_ts: frames.first().map(|f| f.ts_ms),
            last_ts: frames.last().map(|f| f.ts_ms),
            next_ms: chunk_next_ms,
            inserted_gops: 0,
            replaced_gops: 0,
        };
        if frames.is_empty() {
            return summary;
        }
        let mut current: Vec<EncodedFrame> = Vec::new();
        let mut pending: Option<EncodedGop> = None;
        for frame in frames {
            if frame.is_key && !current.is_empty() {
                // Close the previous GOP; its `next_ms` is this new
                // keyframe's ts. The actual insert is deferred so we can
                // overwrite `next_ms` with `chunk_next_ms` on the final
                // GOP without an extra pass.
                if let Some(prev) = pending.take() {
                    summary.note_insert(self.insert_gop(prev));
                }
                pending = Some(build_gop(
                    std::mem::take(&mut current),
                    frame.ts_ms,
                    complete,
                ));
            }
            current.push(frame);
        }
        if let Some(prev) = pending.take() {
            summary.note_insert(self.insert_gop(prev));
        }
        if !current.is_empty() {
            summary.note_insert(self.insert_gop(build_gop(current, chunk_next_ms, complete)));
        }
        summary
    }

    fn insert_gop(&mut self, gop: EncodedGop) -> InsertOutcome {
        let bytes = gop.bytes;
        let start = gop.start_ms;
        if !gop.complete
            && let Some(existing) = self.gops.get(&start)
            && existing.complete
        {
            return InsertOutcome::Ignored;
        }
        let replaced = if let Some(old) = self.gops.insert(start, gop) {
            self.bytes_used = self.bytes_used.saturating_sub(old.bytes);
            true
        } else {
            false
        };
        self.bytes_used += bytes;
        if replaced {
            InsertOutcome::Replaced
        } else {
            InsertOutcome::Inserted
        }
    }

    /// Drop GOPs farthest from `playhead_ms` until the byte budget holds.
    /// Distance-weighted rather than strict LRU: a rapid back-and-forth
    /// scrub keeps recent context on both sides of the playhead instead of
    /// nuking the older one.
    ///
    /// `O(log N)` per eviction: GOPs are sorted by `start_ms`, so the
    /// farthest one from any playhead is always at one of the two ends of
    /// the [`BTreeMap`]. Compare the two endpoints and pop whichever is
    /// farther.
    pub fn evict_around(&mut self, playhead_ms: i64) {
        while self.bytes_used > self.bytes_budget {
            let (first_key, first_dist) = match self.gops.iter().next() {
                Some((&k, g)) => (k, (playhead_ms - (g.start_ms + g.end_ms) / 2).abs()),
                None => return,
            };
            let (last_key, last_dist) = match self.gops.iter().next_back() {
                Some((&k, g)) => (k, (playhead_ms - (g.start_ms + g.end_ms) / 2).abs()),
                None => return,
            };
            let drop_key = if first_dist >= last_dist {
                first_key
            } else {
                last_key
            };
            let Some(removed) = self.gops.remove(&drop_key) else {
                return;
            };
            self.bytes_used = self.bytes_used.saturating_sub(removed.bytes);
        }
    }

    /// Nearest keyframe ts to `t_ms`, in either direction.
    pub fn nearest_keyframe(&self, t_ms: i64) -> Option<i64> {
        super::nearest_in_btree(&self.gops, t_ms).map(|(k, _)| k)
    }
}

impl AddChunkSummary {
    fn note_insert(&mut self, outcome: InsertOutcome) {
        match outcome {
            InsertOutcome::Inserted => {
                self.inserted_gops = self.inserted_gops.saturating_add(1);
            }
            InsertOutcome::Replaced => {
                self.replaced_gops = self.replaced_gops.saturating_add(1);
            }
            InsertOutcome::Ignored => {}
        }
    }
}

enum InsertOutcome {
    Inserted,
    Replaced,
    Ignored,
}

fn build_gop(frames: Vec<EncodedFrame>, next_ms: i64, complete: bool) -> EncodedGop {
    let start_ms = frames.first().expect("non-empty GOP").ts_ms;
    let end_ms = frames.last().expect("non-empty GOP").ts_ms;
    let bytes: usize = frames.iter().map(|f| f.data.len()).sum();
    EncodedGop {
        start_ms,
        end_ms,
        complete,
        next_ms,
        frames,
        bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ef(ts: i64, is_key: bool, bytes: usize) -> EncodedFrame {
        EncodedFrame {
            ts_ms: ts,
            is_key,
            data: Arc::new(vec![0u8; bytes]),
        }
    }

    #[test]
    fn add_chunk_splits_on_keyframe() {
        // Two GOPs in one chunk: IDR at 0, IDR at 100.
        let frames = vec![
            ef(0, true, 100),
            ef(33, false, 50),
            ef(66, false, 50),
            ef(100, true, 100),
            ef(133, false, 50),
        ];
        let mut cache = EncodedCache::new(1024 * 1024);
        cache.add_chunk(frames, 200);

        assert_eq!(cache.gop_count(), 2);
        let g0 = cache.gop_for_start(0).unwrap();
        assert_eq!(g0.start_ms, 0);
        assert_eq!(g0.end_ms, 66);
        assert_eq!(
            g0.next_ms, 100,
            "non-final GOP's next_ms is next GOP's start"
        );
        assert_eq!(g0.frames.len(), 3);

        let g1 = cache.gop_for_start(100).unwrap();
        assert_eq!(g1.start_ms, 100);
        assert_eq!(g1.end_ms, 133);
        assert_eq!(g1.next_ms, 200, "final GOP's next_ms is chunk's next_ms");
        assert_eq!(g1.frames.len(), 2);
    }

    #[test]
    fn gop_for_brackets_the_range() {
        let mut cache = EncodedCache::new(1024 * 1024);
        cache.add_chunk(vec![ef(100, true, 10), ef(133, false, 10)], 200);
        assert!(cache.gop_for(50).is_none(), "before any GOP");
        assert_eq!(cache.gop_for(100).map(|g| g.start_ms), Some(100));
        assert_eq!(cache.gop_for(120).map(|g| g.start_ms), Some(100));
        assert_eq!(cache.gop_for(133).map(|g| g.start_ms), Some(100));
        assert!(cache.gop_for(150).is_none(), "in gap after end_ms=133");
    }

    #[test]
    fn nearest_keyframe_breaks_ties_toward_earlier() {
        let mut cache = EncodedCache::new(1024 * 1024);
        cache.add_chunk(vec![ef(0, true, 10)], 100);
        cache.add_chunk(vec![ef(100, true, 10)], 200);
        // Equidistant from 0 and 100: pick the earlier one.
        assert_eq!(cache.nearest_keyframe(50), Some(0));
        assert_eq!(cache.nearest_keyframe(49), Some(0));
        assert_eq!(cache.nearest_keyframe(51), Some(100));
        assert_eq!(cache.nearest_keyframe(-10), Some(0));
        assert_eq!(cache.nearest_keyframe(1000), Some(100));
    }

    #[test]
    fn evict_around_drops_farthest_first() {
        let mut cache = EncodedCache::new(150); // budget tight enough to force eviction
        cache.add_chunk(vec![ef(0, true, 50)], 100);
        cache.add_chunk(vec![ef(100, true, 50)], 200);
        cache.add_chunk(vec![ef(200, true, 50)], 300);
        assert_eq!(cache.bytes_used(), 150);
        cache.add_chunk(vec![ef(300, true, 50)], 400);
        cache.evict_around(0);
        // Playhead at 0 — drop the GOP centered farthest from 0 (the 300 one).
        assert!(cache.gop_for_start(300).is_none());
        assert!(cache.gop_for_start(0).is_some());
        assert!(cache.bytes_used() <= 150);
    }

    #[test]
    fn replacing_a_gop_does_not_double_count_bytes() {
        let mut cache = EncodedCache::new(10_000);
        cache.add_chunk(vec![ef(0, true, 100)], 100);
        let bytes_before = cache.bytes_used();
        // Same start_ms, different bytes — simulates a re-fetch.
        cache.add_chunk(vec![ef(0, true, 80)], 100);
        assert_eq!(cache.bytes_used(), 80, "old GOP's bytes were released");
        assert_ne!(cache.bytes_used(), bytes_before + 80);
    }
}

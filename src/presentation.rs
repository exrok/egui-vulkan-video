//! Small decoded-frame presentation queue.
//!
//! The decoded cache is an opportunistic GPU texture cache. Presentation is a
//! stricter contract: only frames from the active epoch are eligible, and every
//! lookup uses the latest frame at or before the playhead. Active scrubbing is
//! treated as rate-controlled playback, not nearest-frame preview, because ML
//! overlays must match the displayed frame's exact VGS timestamp.

use std::collections::VecDeque;

use crate::decoded::{CachedDecodedFrame, FrameLookup};
use crate::payload::TexturePayload;

#[derive(Clone)]
pub struct PresentationFrame {
    pub frame_id: u64,
    pub ts_ms: i64,
    pub estimated_duration_ms: i64,
    pub deadline_ms: i64,
    pub epoch: u64,
    pub texture: TexturePayload,
}

pub struct PresentationQueue {
    frames: VecDeque<PresentationFrame>,
    capacity: usize,
}

impl PresentationQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            frames: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn retain_epoch(&mut self, epoch: u64) {
        self.frames.retain(|frame| frame.epoch == epoch);
    }

    pub fn insert(&mut self, decoded: &CachedDecodedFrame) {
        let duration = decoded.estimated_duration_ms.max(1);
        let frame = PresentationFrame {
            frame_id: decoded.frame_id,
            ts_ms: decoded.frame.ts_ms,
            estimated_duration_ms: duration,
            deadline_ms: decoded.frame.ts_ms.saturating_add(duration),
            epoch: decoded.epoch,
            texture: decoded.frame.texture.clone(),
        };

        if let Some(existing) = self
            .frames
            .iter_mut()
            .find(|existing| existing.ts_ms == frame.ts_ms)
        {
            *existing = frame;
        } else {
            let insert_at = self
                .frames
                .iter()
                .position(|existing| existing.ts_ms > frame.ts_ms)
                .unwrap_or(self.frames.len());
            self.frames.insert(insert_at, frame);
        }

        while self.frames.len() > self.capacity {
            self.frames.pop_front();
        }
    }

    pub fn lookup(
        &mut self,
        t_ms: i64,
        active_epoch: u64,
        scrub: bool,
        freshness_window_ms: i64,
        hold_ms: i64,
    ) -> FrameLookup {
        self.frames.retain(|frame| {
            frame.epoch == active_epoch && frame.deadline_ms.saturating_add(hold_ms) >= t_ms
        });
        let _ = scrub;
        self.lookup_playback(t_ms, active_epoch, freshness_window_ms, hold_ms)
    }

    fn lookup_playback(
        &self,
        t_ms: i64,
        active_epoch: u64,
        freshness_window_ms: i64,
        hold_ms: i64,
    ) -> FrameLookup {
        let Some(frame) = self
            .frames
            .iter()
            .rev()
            .find(|frame| frame.epoch == active_epoch && frame.ts_ms <= t_ms)
        else {
            return FrameLookup::Buffering;
        };
        classify(frame, t_ms, freshness_window_ms, hold_ms)
    }
}

fn classify(
    frame: &PresentationFrame,
    t_ms: i64,
    freshness_window_ms: i64,
    hold_ms: i64,
) -> FrameLookup {
    let signed_age = t_ms - frame.ts_ms;
    let age = signed_age.abs();
    if age <= freshness_window_ms
        || (signed_age >= 0 && t_ms < frame.deadline_ms.saturating_add(freshness_window_ms))
    {
        FrameLookup::Ready {
            ts_ms: frame.ts_ms,
            frame_id: frame.frame_id,
            epoch: frame.epoch,
            estimated_duration_ms: frame.estimated_duration_ms,
            texture: frame.texture.clone(),
        }
    } else if age <= hold_ms {
        FrameLookup::Stale {
            ts_ms: frame.ts_ms,
            frame_id: frame.frame_id,
            epoch: frame.epoch,
            estimated_duration_ms: frame.estimated_duration_ms,
            texture: frame.texture.clone(),
            age_ms: signed_age,
        }
    } else {
        FrameLookup::Buffering
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoded::CachedDecodedFrame;
    use crate::decoder::DecodedFrame;
    use crate::payload::TestPayload;
    use std::sync::Arc;

    fn cached(ts_ms: i64, frame_id: u64, epoch: u64) -> CachedDecodedFrame {
        CachedDecodedFrame {
            frame: DecodedFrame {
                ts_ms,
                texture: Arc::new(TestPayload {
                    ts_ms,
                    seq: frame_id,
                    source_gop_ms: 0,
                }),
            },
            frame_id,
            epoch,
            estimated_duration_ms: 33,
            byte_size: 1,
        }
    }

    #[test]
    fn playback_uses_latest_frame_not_future_nearest() {
        let mut q = PresentationQueue::new(4);
        q.insert(&cached(100, 1, 7));
        q.insert(&cached(140, 2, 7));

        match q.lookup(130, 7, false, 50, 1_000) {
            FrameLookup::Ready { ts_ms, .. } => assert_eq!(ts_ms, 100),
            _ => panic!("expected ready frame"),
        }
    }

    #[test]
    fn scrub_uses_floor_frame_for_overlay_sync() {
        let mut q = PresentationQueue::new(4);
        q.insert(&cached(100, 1, 7));
        q.insert(&cached(140, 2, 7));

        match q.lookup(130, 7, true, 50, 1_000) {
            FrameLookup::Ready { ts_ms, .. } => assert_eq!(ts_ms, 100),
            _ => panic!("expected floor frame"),
        }
    }

    #[test]
    fn old_epoch_is_not_presented() {
        let mut q = PresentationQueue::new(4);
        q.insert(&cached(100, 1, 6));

        assert!(matches!(
            q.lookup(100, 7, false, 50, 1_000),
            FrameLookup::Buffering
        ));
    }
}

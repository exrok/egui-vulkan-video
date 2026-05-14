//! Scripted chunk source for tests. Owns a [`VideoTimeline`] and emits
//! [`crate::sm::Event::ChunkArrived`] / `StreamDescription` events
//! after configurable per-request latencies.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::sm::{self, Event, StreamParameters};

use super::timeline::VideoTimeline;

#[derive(Debug, Clone)]
pub struct SourceConfig {
    /// Number of ms between `request(target_ms)` and the chunk arriving.
    pub seek_latency_ms: i64,
    /// How many GOPs the server stitches into each chunk response.
    pub chunk_max_gops: usize,
    /// Optional dimensions surfaced in the synthetic StreamDescription.
    pub pixel_dimensions: (u32, u32),
    /// Codec string surfaced in the synthetic StreamDescription.
    pub codec: String,
    /// Frame-rate tuple surfaced in the synthetic StreamDescription.
    pub frame_rate: Option<(u32, u32)>,
    /// When true, model the production VGS behaviour observed in freeze
    /// traces: a seek into the tiny interval after a GOP's last decode-order
    /// frame may return the previous keyframe-aligned chunk again.
    pub snap_small_forward_gaps_to_previous_gop: bool,
    /// When true, replaceable requests that have already entered the remote
    /// server still produce responses. This models WAN traces where the local
    /// I/O queue can be collapsed, but in-flight PullSeek requests cannot be
    /// unsent.
    pub replaceable_requests_survive_until_response: bool,
}

impl Default for SourceConfig {
    fn default() -> Self {
        Self {
            seek_latency_ms: 0,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "h264".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        }
    }
}

struct PendingRequest {
    request_id: sm::FetchId,
    target_ms: i64,
    available_at_ms: i64,
    replaceable: bool,
    mode: sm::FetchMode,
    max_frames: u32,
    max_bytes: u32,
}

pub struct FakeSource {
    timeline: Arc<VideoTimeline>,
    config: SourceConfig,
    pending: VecDeque<PendingRequest>,
    description_due: bool,
}

impl FakeSource {
    pub fn new(timeline: Arc<VideoTimeline>, config: SourceConfig) -> Self {
        Self {
            timeline,
            config,
            pending: VecDeque::new(),
            description_due: true,
        }
    }

    /// Queue a seek. The chunk surfaces after `seek_latency_ms`.
    pub fn request(
        &mut self,
        request_id: sm::FetchId,
        target_ms: i64,
        current_ms: i64,
        replace_pending: bool,
        mode: sm::FetchMode,
        max_frames: u32,
        max_bytes: u32,
    ) {
        if replace_pending && !self.config.replaceable_requests_survive_until_response {
            let barrier = self.pending.iter().rposition(|queued| !queued.replaceable);
            let mut index = 0usize;
            self.pending.retain(|queued| {
                let keep = index == 0
                    || barrier.is_some_and(|barrier| index <= barrier)
                    || !queued.replaceable;
                index = index.saturating_add(1);
                keep
            });
        }
        self.pending.push_back(PendingRequest {
            request_id,
            target_ms,
            available_at_ms: current_ms + self.config.seek_latency_ms,
            replaceable: replace_pending,
            mode,
            max_frames,
            max_bytes,
        });
    }

    /// Emit any events whose time has come. Always emits the synthetic
    /// `StreamDescription` once on first call so the SM has params.
    pub fn tick(&mut self, current_ms: i64) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.description_due {
            self.description_due = false;
            out.push(Event::StreamDescription {
                params: StreamParameters {
                    pixel_dimensions: self.config.pixel_dimensions,
                    codec: self.config.codec.clone(),
                    frame_rate: self.config.frame_rate,
                },
                extra_data: Vec::new(),
            });
            // Implicit first chunk so the worker has something to feed
            // without waiting for an explicit seek. Mirrors the
            // Production chunk streams may send a fresh description before
            // each chunk when codec parameters change.
            if let Some((frames, next_ms)) = self
                .timeline
                .chunk_starting_at(self.timeline.first_ts(), self.config.chunk_max_gops)
            {
                out.push(Event::ChunkArrived {
                    request_id: None,
                    requested_ms: Some(self.timeline.first_ts()),
                    first_frame_ms: frames.first().map(|f| f.ts_ms),
                    last_frame_ms: frames.last().map(|f| f.ts_ms),
                    frames,
                    next_ms,
                    status: sm::ChunkStatus::Ok,
                });
            }
        }
        while let Some(head) = self.pending.front() {
            if head.available_at_ms > current_ms {
                break;
            }
            let head = self.pending.pop_front().expect("front just checked");
            let chunk = match head.mode {
                sm::FetchMode::FullGop => self.timeline.chunk_for_seek(
                    head.target_ms,
                    self.config.chunk_max_gops,
                    self.config.snap_small_forward_gaps_to_previous_gop,
                ),
                sm::FetchMode::KeyframePreview => self
                    .timeline
                    .keyframe_preview_for_seek(head.target_ms, false),
                sm::FetchMode::NearestKeyframePreview => self
                    .timeline
                    .keyframe_preview_for_seek(head.target_ms, true),
            };
            if let Some((mut frames, next_ms)) = chunk {
                if head.max_frames > 0 {
                    frames.truncate(head.max_frames as usize);
                }
                if head.max_bytes > 0 {
                    let mut total = 0usize;
                    frames.retain(|frame| {
                        let next_total = total.saturating_add(frame.data.len());
                        if next_total <= head.max_bytes as usize {
                            total = next_total;
                            true
                        } else {
                            false
                        }
                    });
                }
                out.push(Event::ChunkArrived {
                    request_id: Some(head.request_id),
                    requested_ms: Some(head.target_ms),
                    first_frame_ms: frames.first().map(|f| f.ts_ms),
                    last_frame_ms: frames.last().map(|f| f.ts_ms),
                    frames,
                    next_ms,
                    status: sm::ChunkStatus::Ok,
                });
            }
        }
        out
    }

    /// Mark the next call to `tick` as needing a re-emission of the
    /// stream description (used by reconnect tests).
    pub fn reset_description(&mut self) {
        self.description_due = true;
    }
}

// Re-export a convenience constructor so test code can write
// `sm::Event::StreamDescription { .. }` without pulling `super::sm`.
pub use sm::Event as SmEvent;

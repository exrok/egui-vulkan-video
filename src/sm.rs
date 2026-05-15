//! Worker state machine.
//!
//! Design:
//!   * [`apply_event`] mutates the state in response to one external
//!     event. It emits no commands. Side effects (repaint, error)
//!     become state fields.
//!   * [`next_action`] is a pure function of state that returns at most
//!     one [`Action`] — the single thing the runtime should do next.
//!     Returning `None` means "park".
//!
//! The runtime loop is then trivially bounded:
//!
//! ```text
//! apply_event(state, event)
//! while let Some(action) = next_action(state) {
//!     for ev in execute(action) {
//!         apply_event(state, ev);
//!     }
//! }
//! ```
//!
//! Each iteration mutates state monotonically (cursor advances, cache
//! fills, flags transition through one cycle), so the loop terminates.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::cache::{EncodedCache, EncodedFrame, EncodedGop};
use crate::decoded::{CachedDecodedFrame, DecodedCache};
use crate::decoder::{DecodedFrame, DecoderConfig, VideoCodec};
use crate::presentation::PresentationQueue;

pub type FetchId = u64;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub lead_ms: i64,
    pub scrub_lead_ms: i64,
    pub high_speed_lead_ms: i64,
    pub keep_behind_ms: i64,
    pub keep_ahead_ms: i64,
    pub scrub_keep_behind_ms: i64,
    pub scrub_keep_ahead_ms: i64,
    pub max_frames: usize,
    pub late_drop_ms: i64,
    pub natural_continuation_ms: i64,
    pub park_idle_ms: u64,
    pub reorder_tolerance_ms: i64,
    pub ready_window_ms: i64,
    pub scrub_ready_window_ms: i64,
    pub high_speed_ready_window_ms: i64,
    pub max_lookup_gap_ms: i64,
    pub seek_settling_jump_ms: i64,
    pub scrub_replace_jump_ms: i64,
    pub scrub_yield_jump_ms: i64,
    pub high_speed_threshold: f32,
    pub preview_max_frames: u32,
    pub preview_max_bytes: u32,
    pub decoded_budget_bytes: usize,
    pub scrub_decoded_budget_bytes: usize,
    pub presentation_queue_frames: usize,
    pub feed_run_max_frames: usize,
    pub feed_run_max_bytes: usize,
    pub feed_run_max_span_ms: i64,
    pub scrub_feed_run_max_frames: usize,
    pub scrub_feed_run_max_bytes: usize,
    pub scrub_feed_run_max_span_ms: i64,
}

impl Config {
    pub const fn defaults() -> Self {
        Self {
            lead_ms: 3_000,
            scrub_lead_ms: 2_000,
            high_speed_lead_ms: 2_000,
            keep_behind_ms: 2_000,
            keep_ahead_ms: 4_000,
            scrub_keep_behind_ms: 2_000,
            scrub_keep_ahead_ms: 4_000,
            max_frames: 120,
            late_drop_ms: 500,
            natural_continuation_ms: 500,
            park_idle_ms: 250,
            reorder_tolerance_ms: 0,
            ready_window_ms: 50,
            scrub_ready_window_ms: 40,
            high_speed_ready_window_ms: 40,
            max_lookup_gap_ms: 1_000,
            seek_settling_jump_ms: 500,
            scrub_replace_jump_ms: 500,
            scrub_yield_jump_ms: 250,
            high_speed_threshold: 8.0,
            preview_max_frames: 1,
            preview_max_bytes: 512 * 1024,
            decoded_budget_bytes: 384 * 1024 * 1024,
            scrub_decoded_budget_bytes: 64 * 1024 * 1024,
            presentation_queue_frames: 8,
            feed_run_max_frames: 8,
            feed_run_max_bytes: 2 * 1024 * 1024,
            feed_run_max_span_ms: 300,
            scrub_feed_run_max_frames: 8,
            scrub_feed_run_max_bytes: 2 * 1024 * 1024,
            scrub_feed_run_max_span_ms: 300,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamParameters {
    pub pixel_dimensions: (u32, u32),
    pub codec: String,
    pub frame_rate: Option<(u32, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaybackIntent {
    Normal { speed: f32 },
    Scrub,
    SeekSettling,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchMode {
    FullGop,
    KeyframePreview,
    NearestKeyframePreview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkStatus {
    Ok,
    GapAdvanced,
    PastEnd,
    CameraNotFound,
    SegmentNotFound,
    IoError,
    TooLarge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchInFlight {
    pub id: FetchId,
    pub target_ms: i64,
    pub mode: FetchMode,
    pub replaceable: bool,
}

pub struct WorkerState {
    pub encoded: EncodedCache,
    pub decoded: DecodedCache,
    pub presentation: PresentationQueue,
    pub playhead_ms: i64,
    pub scrubbing: bool,
    pub playback_speed: f32,
    pub last_playhead_delta_ms: i64,
    pub intent: PlaybackIntent,
    /// Monotonic high-water mark of fed PTS across all GOPs. Used by
    /// `next_action` as the resume cursor.
    pub last_fed_ts: Option<i64>,
    /// GOP currently being fed. `None` means no decode in progress.
    pub current_decode_gop: Option<i64>,
    /// Highest PTS fed inside the *current* GOP. Reset when the current
    /// GOP changes.
    pub current_decode_last_fed_ts: Option<i64>,
    pub current_decode_epoch: u64,
    pub current_decode_materialize_after_ms: Option<i64>,
    /// Next encoded frame index to feed inside the current GOP. This must be
    /// index-based rather than timestamp-based because some VGS H.265 streams
    /// contain distinct encoded frames with duplicate PTS values.
    pub current_decode_next_frame_index: Option<usize>,
    /// A GOP that needs to be flushed but the Flush action has not yet
    /// been emitted. Set on cancellation or GOP exhaustion. Cleared in
    /// `next_action` once Flush is returned (transitions to
    /// `flush_in_flight`).
    pub flush_pending: Option<PendingFlush>,
    /// A flush has been emitted; we are waiting for the
    /// `Event::DecoderFlushed` response. While set, `next_action`
    /// returns `None` so no parallel cascade is started.
    pub flush_in_flight: Option<PendingFlush>,
    /// Decoder reset requested after abandoning obsolete decode state.
    pub reset_pending: bool,
    /// Codec parameters from `StreamDescription`, ready to be applied via
    /// `Action::Configure`. Cleared once emitted.
    pub configure_pending: Option<DecoderConfig>,
    pub fetch_in_flight: Option<FetchInFlight>,
    pub fetch_playhead_ms: Option<i64>,
    fetch_modes: BTreeMap<FetchId, FetchMode>,
    pub next_fetch_id: FetchId,
    pub blocked_fetch_target: Option<i64>,
    pub known_gaps: BTreeMap<i64, i64>,
    pub params: Option<StreamParameters>,
    pub keyframes: BTreeSet<i64>,
    pub epoch: u64,
    pub next_frame_id: u64,
    pub shutting_down: bool,
    pub stats: WorkerStats,
    pub config: Config,
    /// Side-effect flag: the runtime should request a UI repaint and
    /// clear this.
    pub repaint_pending: bool,
    /// Side-effect: latest reported error.
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerStats {
    pub seeks_issued: u64,
    pub cache_decodes: u64,
    pub frames_decoded: u64,
    pub gop_cancellations: u64,
    pub playhead_changes: u64,
    pub stale_chunks_dropped: u64,
    pub preview_seeks_issued: u64,
    pub stale_epoch_frames_dropped: u64,
    pub dependency_frames_dropped: u64,
    pub pooled_texture_allocations: u64,
    pub pooled_texture_reuses: u64,
    pub pooled_texture_overflow_allocations: u64,
    pub pooled_texture_copy_fallback_frames: u64,
    pub pooled_texture_direct_dst_frames: u64,
    pub pooled_texture_reuse_waits: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingFlush {
    pub gop_start_ms: i64,
    pub epoch: u64,
    pub materialize_after_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedRunFrame {
    pub frame_index: usize,
    pub ts_ms: i64,
    pub data: Arc<Vec<u8>>,
}

impl WorkerState {
    pub fn new(encoded_budget_bytes: usize, start_playhead_ms: i64, config: Config) -> Self {
        Self {
            encoded: EncodedCache::new(encoded_budget_bytes),
            decoded: DecodedCache::new(
                config.decoded_budget_bytes,
                config.keep_behind_ms,
                config.keep_ahead_ms,
            ),
            presentation: PresentationQueue::new(config.presentation_queue_frames),
            playhead_ms: start_playhead_ms,
            scrubbing: false,
            playback_speed: 1.0,
            last_playhead_delta_ms: 0,
            intent: PlaybackIntent::Normal { speed: 1.0 },
            last_fed_ts: None,
            current_decode_gop: None,
            current_decode_last_fed_ts: None,
            current_decode_epoch: 1,
            current_decode_materialize_after_ms: None,
            current_decode_next_frame_index: None,
            flush_pending: None,
            flush_in_flight: None,
            reset_pending: false,
            configure_pending: None,
            fetch_in_flight: None,
            fetch_playhead_ms: None,
            fetch_modes: BTreeMap::new(),
            next_fetch_id: 1,
            blocked_fetch_target: None,
            known_gaps: BTreeMap::new(),
            params: None,
            keyframes: BTreeSet::new(),
            epoch: 1,
            next_frame_id: 1,
            shutting_down: false,
            stats: WorkerStats::default(),
            config,
            repaint_pending: false,
            last_error: None,
        }
    }

    pub fn reset_stream(&mut self) {
        self.decoded.clear();
        self.presentation.clear();
        self.keyframes.clear();
        self.bump_epoch();
        self.last_fed_ts = None;
        self.current_decode_gop = None;
        self.current_decode_last_fed_ts = None;
        self.current_decode_epoch = self.epoch;
        self.current_decode_materialize_after_ms = None;
        self.current_decode_next_frame_index = None;
        self.flush_pending = None;
        self.flush_in_flight = None;
        self.reset_pending = false;
        self.configure_pending = None;
        self.fetch_in_flight = None;
        self.fetch_playhead_ms = None;
        self.fetch_modes.clear();
        self.blocked_fetch_target = None;
        self.known_gaps.clear();
        self.params = None;
    }

    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1).max(1);
        self.presentation.clear();
    }

    /// Consume the repaint flag.
    pub fn take_repaint(&mut self) -> bool {
        let r = self.repaint_pending;
        self.repaint_pending = false;
        r
    }

    /// Consume the error flag.
    pub fn take_error(&mut self) -> Option<String> {
        self.last_error.take()
    }
}

pub enum Event {
    PlayheadChanged {
        t_ms: i64,
        scrubbing: bool,
        playback_speed: f32,
    },
    StreamDescription {
        params: StreamParameters,
        extra_data: Vec<u8>,
    },
    ChunkArrived {
        request_id: Option<FetchId>,
        requested_ms: Option<i64>,
        first_frame_ms: Option<i64>,
        last_frame_ms: Option<i64>,
        frames: Vec<EncodedFrame>,
        next_ms: i64,
        status: ChunkStatus,
    },
    DecoderOutput {
        gop_start_ms: i64,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        frames: Vec<DecodedFrame>,
    },
    DecoderFlushed {
        gop_start_ms: i64,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        frames: Vec<DecodedFrame>,
    },
    DecoderError(String),
    NetworkError(String),
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    FeedRun {
        gop_start_ms: i64,
        start_frame_index: usize,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        frames: Vec<FeedRunFrame>,
    },
    Flush {
        pending: PendingFlush,
    },
    Seek {
        request_id: FetchId,
        target_ms: i64,
        mode: FetchMode,
        replace_pending: bool,
        max_frames: u32,
        max_bytes: u32,
    },
    Configure {
        config: DecoderConfig,
    },
    ResetDecoder,
    Shutdown,
}

/// Mutate `state` in response to `event`. No actions are returned.
pub fn apply_event(state: &mut WorkerState, event: Event) {
    if state.shutting_down {
        return;
    }
    match event {
        Event::Shutdown => {
            state.shutting_down = true;
        }
        Event::PlayheadChanged {
            t_ms,
            scrubbing,
            playback_speed,
        } => {
            let playback_speed = playback_speed.max(0.0);
            let unchanged = state.playhead_ms == t_ms
                && state.scrubbing == scrubbing
                && (state.playback_speed - playback_speed).abs() < f32::EPSILON;
            if unchanged {
                return;
            }
            let previous_playhead = state.playhead_ms;
            let previous_scrubbing = state.scrubbing;
            state.playhead_ms = t_ms;
            state.scrubbing = scrubbing;
            state.playback_speed = playback_speed;
            state.last_playhead_delta_ms = t_ms.saturating_sub(previous_playhead);
            state.intent = classify_intent(
                previous_playhead,
                t_ms,
                previous_scrubbing,
                scrubbing,
                playback_speed,
                state.config.seek_settling_jump_ms,
            );
            state.stats.playhead_changes = state.stats.playhead_changes.saturating_add(1);
            if let Some(fed) = state.last_fed_ts {
                let too_far_ahead = fed > t_ms.saturating_add(keep_ahead_ms(state));
                let too_far_behind = fed < t_ms.saturating_sub(keep_behind_ms(state));
                if too_far_ahead || too_far_behind {
                    state.last_fed_ts = None;
                }
            }
            evict_decoded(state, t_ms);
            // Cancel an in-flight GOP feed if the playhead has wandered
            // outside its neighbourhood. Normal playback drains the decoder;
            // scrub jumps reset it so obsolete frames do not add latency.
            if let Some(gop_start) = state.current_decode_gop
                && let Some(gop) = state.encoded.gop_for_start(gop_start)
                && !gop_intersects_retention_window(state, gop.start_ms, gop.end_ms)
            {
                cancel_current_decode(state, gop_start);
                state.stats.gop_cancellations = state.stats.gop_cancellations.saturating_add(1);
            }
        }
        Event::StreamDescription { params, extra_data } => {
            let codec = VideoCodec::from_codec_string(&params.codec);
            let codec_string = params.codec.clone();
            state.params = Some(params);
            if let Some(codec) = codec {
                state.configure_pending = Some(DecoderConfig { codec, extra_data });
            } else {
                state.configure_pending = None;
                state.last_error = Some(format!(
                    "VGS stream codec {codec_string:?} is not supported; expected avc1/avc3 or hvc1/hev1"
                ));
                state.repaint_pending = true;
            }
        }
        Event::ChunkArrived {
            request_id,
            requested_ms,
            first_frame_ms,
            last_frame_ms: _,
            frames,
            next_ms,
            status,
        } => {
            let matching_fetch =
                request_id.and_then(|id| state.fetch_in_flight.filter(|fetch| fetch.id == id));
            let response_mode = request_id.and_then(|id| state.fetch_modes.remove(&id));
            let stale_request = request_id.is_some_and(|id| id != 0) && matching_fetch.is_none();
            if stale_request && status != ChunkStatus::Ok && status != ChunkStatus::GapAdvanced {
                state.stats.stale_chunks_dropped =
                    state.stats.stale_chunks_dropped.saturating_add(1);
                return;
            }
            if status != ChunkStatus::Ok && status != ChunkStatus::GapAdvanced {
                if matching_fetch.is_some() {
                    state.fetch_in_flight = None;
                    state.fetch_playhead_ms = None;
                }
                if let Some(requested) = requested_ms {
                    if status == ChunkStatus::GapAdvanced
                        && let Some(first) = first_frame_ms
                    {
                        insert_known_gap(&mut state.known_gaps, requested, first);
                    }
                    state.blocked_fetch_target = Some(requested);
                }
                state.last_error = Some(format!("VGS chunk status {status:?} at {requested_ms:?}"));
                state.repaint_pending = true;
                return;
            }
            let complete_chunk = matching_fetch
                .map(|fetch| fetch.mode == FetchMode::FullGop)
                .or_else(|| response_mode.map(|mode| mode == FetchMode::FullGop))
                .unwrap_or(true);
            let summary = state
                .encoded
                .add_chunk_with_coverage(frames, next_ms, complete_chunk);
            if let Some(requested) = requested_ms {
                note_gap_from_response(state, requested, first_frame_ms.or(summary.first_ts));
            }
            state.encoded.evict_around(state.playhead_ms);
            if let Some(fetch) = matching_fetch {
                state.fetch_in_flight = None;
                state.fetch_playhead_ms = None;
                let requested = requested_ms.unwrap_or(fetch.target_ms);
                if summary.advanced_past(requested) {
                    state.blocked_fetch_target = None;
                } else {
                    state.blocked_fetch_target = Some(fetch.target_ms);
                    state.last_error = Some(format!(
                        "VGS fetch made no progress at {} ({} frames, next={})",
                        fetch.target_ms, summary.frame_count, summary.next_ms
                    ));
                }
            }
            state.repaint_pending = true;
        }
        Event::DecoderOutput {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames,
        } => {
            absorb_frames(
                state,
                gop_start_ms,
                epoch,
                materialize_after_ms,
                frames,
                false,
            );
        }
        Event::DecoderFlushed {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames,
        } => {
            absorb_frames(
                state,
                gop_start_ms,
                epoch,
                materialize_after_ms,
                frames,
                true,
            );
            if state
                .flush_in_flight
                .is_some_and(|pending| pending.gop_start_ms == gop_start_ms)
            {
                state.flush_in_flight = None;
            }
        }
        Event::DecoderError(msg) => {
            let failed_gop = state
                .current_decode_gop
                .or_else(|| state.flush_in_flight.map(|pending| pending.gop_start_ms));
            state.last_error = Some(msg);
            if let Some(gop_start) = failed_gop
                && let Some(gop) = state.encoded.remove_gop(gop_start)
            {
                insert_known_gap(&mut state.known_gaps, gop.start_ms, gop.next_ms);
            }
            // Force a decoder reset on the next `next_action` by
            // dropping the current decode state; the resulting cascade
            // will issue a `ResetDecoder`.
            state.current_decode_gop = None;
            state.current_decode_last_fed_ts = None;
            state.current_decode_next_frame_index = None;
            state.current_decode_materialize_after_ms = None;
            state.flush_pending = None;
            state.flush_in_flight = None;
            state.last_fed_ts = None;
            state.bump_epoch();
            state.reset_pending = true;
        }
        Event::NetworkError(msg) => {
            state.last_error = Some(msg);
            state.reset_stream();
        }
    }
}

fn absorb_frames(
    state: &mut WorkerState,
    gop_start_ms: i64,
    epoch: u64,
    materialize_after_ms: Option<i64>,
    frames: Vec<DecodedFrame>,
    is_flush: bool,
) {
    // Frames from a stale GOP (output landing after we already moved
    // on) are still useful: insert them into the cache, the
    // playhead-window eviction will drop them later if they're far
    // behind. The cancellation discipline lives in `next_action` —
    // refusing to start parallel cascades — not in dropping output.
    let _ = is_flush;
    if frames.is_empty() {
        return;
    }
    if epoch != state.epoch {
        state.stats.stale_epoch_frames_dropped = state
            .stats
            .stale_epoch_frames_dropped
            .saturating_add(frames.len() as u64);
        return;
    }
    let mut emitted: u64 = 0;
    for frame in frames {
        if materialize_after_ms.is_some_and(|cutoff| frame.ts_ms < cutoff) {
            state.stats.dependency_frames_dropped =
                state.stats.dependency_frames_dropped.saturating_add(1);
            continue;
        }
        if frame.ts_ms == gop_start_ms {
            state.keyframes.insert(frame.ts_ms);
        }
        let cached = CachedDecodedFrame {
            frame,
            frame_id: state.next_frame_id,
            epoch,
            estimated_duration_ms: estimated_frame_duration_ms(state),
            byte_size: decoded_frame_byte_size(state),
        };
        state.next_frame_id = state.next_frame_id.saturating_add(1).max(1);
        state.presentation.insert(&cached);
        state.decoded.insert(cached);
        emitted = emitted.saturating_add(1);
    }
    state.stats.frames_decoded = state.stats.frames_decoded.saturating_add(emitted);
    let ph = state.playhead_ms;
    evict_decoded(state, ph);
    state.repaint_pending = true;
}

fn evict_decoded(state: &mut WorkerState, playhead_ms: i64) {
    state.decoded.set_budget(decoded_budget_bytes(state));
    state.decoded.evict_for_playhead(playhead_ms);
    state.presentation.retain_epoch(state.epoch);
    let decoded = &state.decoded;
    state.keyframes.retain(|ts| decoded.contains(*ts));
}

fn cancel_current_decode(state: &mut WorkerState, gop_start_ms: i64) {
    if matches!(state.intent, PlaybackIntent::Scrub) {
        state.bump_epoch();
        state.reset_pending = true;
        state.last_fed_ts = None;
    } else {
        state.flush_pending = Some(PendingFlush {
            gop_start_ms,
            epoch: state.current_decode_epoch,
            materialize_after_ms: state.current_decode_materialize_after_ms,
        });
    }
    state.current_decode_gop = None;
    state.current_decode_last_fed_ts = None;
    state.current_decode_next_frame_index = None;
    state.current_decode_materialize_after_ms = None;
}

fn reset_current_decode(state: &mut WorkerState) {
    state.bump_epoch();
    state.reset_pending = true;
    state.last_fed_ts = None;
    state.current_decode_gop = None;
    state.current_decode_last_fed_ts = None;
    state.current_decode_next_frame_index = None;
    state.current_decode_materialize_after_ms = None;
}

fn classify_intent(
    previous_playhead_ms: i64,
    next_playhead_ms: i64,
    previous_scrubbing: bool,
    scrubbing: bool,
    playback_speed: f32,
    seek_settling_jump_ms: i64,
) -> PlaybackIntent {
    if scrubbing {
        return PlaybackIntent::Scrub;
    }
    let jump_threshold = if previous_scrubbing {
        seek_settling_jump_ms
    } else {
        ((seek_settling_jump_ms as f32) * playback_speed.max(1.0)).round() as i64
    };
    let jumped = (next_playhead_ms - previous_playhead_ms).abs() > jump_threshold;
    if previous_scrubbing || jumped {
        PlaybackIntent::SeekSettling
    } else {
        PlaybackIntent::Normal {
            speed: playback_speed.max(0.0),
        }
    }
}

fn high_speed(state: &WorkerState) -> bool {
    matches!(state.intent, PlaybackIntent::Normal { speed } if speed >= state.config.high_speed_threshold)
}

fn ready_window_ms(state: &WorkerState) -> i64 {
    match state.intent {
        PlaybackIntent::Scrub => state.config.scrub_ready_window_ms,
        PlaybackIntent::Normal { .. } if high_speed(state) => {
            state.config.high_speed_ready_window_ms
        }
        PlaybackIntent::Normal { .. } | PlaybackIntent::SeekSettling => {
            state.config.ready_window_ms
        }
    }
}

fn lead_ms(state: &WorkerState) -> i64 {
    match state.intent {
        PlaybackIntent::Scrub => {
            if fast_scrub(state) {
                state.config.high_speed_lead_ms
            } else {
                state.config.scrub_lead_ms
            }
        }
        PlaybackIntent::Normal { speed } => {
            if speed > 1.0 {
                accelerated_playback_lead_ms(state, speed)
            } else {
                state.config.lead_ms
            }
        }
        PlaybackIntent::SeekSettling => 0,
    }
}

fn fast_scrub(state: &WorkerState) -> bool {
    matches!(state.intent, PlaybackIntent::Scrub)
        && (state.playback_speed >= state.config.high_speed_threshold
            || state.last_playhead_delta_ms.abs() >= state.config.scrub_yield_jump_ms)
}

fn accelerated_playback_lead_ms(state: &WorkerState, speed: f32) -> i64 {
    let base_lead = state.config.lead_ms.max(0);
    let max_lead = keep_ahead_ms(state)
        .saturating_sub(ready_window_ms(state).saturating_mul(2))
        .max(base_lead);
    let preferred = if let Some(model) = learned_gop_timing_model(state) {
        base_lead.saturating_add(model.period_ms)
    } else {
        ((base_lead as f32) * speed.max(1.0)).round() as i64
    };
    preferred.clamp(base_lead, max_lead)
}

fn keep_behind_ms(state: &WorkerState) -> i64 {
    if matches!(state.intent, PlaybackIntent::Scrub) {
        state.config.scrub_keep_behind_ms
    } else {
        state.config.keep_behind_ms
    }
}

fn keep_ahead_ms(state: &WorkerState) -> i64 {
    if matches!(state.intent, PlaybackIntent::Scrub) {
        state.config.scrub_keep_ahead_ms
    } else {
        state.config.keep_ahead_ms
    }
}

fn decoded_budget_bytes(state: &WorkerState) -> usize {
    if matches!(state.intent, PlaybackIntent::Scrub)
        && state.playback_speed <= 1.0
        && state.last_playhead_delta_ms == 0
    {
        state.config.scrub_decoded_budget_bytes
    } else {
        state.config.decoded_budget_bytes
    }
}

fn estimated_frame_duration_ms(state: &WorkerState) -> i64 {
    let Some(params) = state.params.as_ref() else {
        return 33;
    };
    let Some((num, den)) = params.frame_rate else {
        return 33;
    };
    if num == 0 || den == 0 {
        return 33;
    }
    let duration_from_fps = div_round_u64(1_000u64.saturating_mul(den as u64), num as u64);
    if duration_from_fps <= 1_000 {
        return duration_from_fps.max(1) as i64;
    }
    // Some VGS descriptions carry a stream time-base-like ratio
    // (e.g. 900000/27000000 for 30fps) rather than fps. If the direct
    // interpretation is implausibly slow, invert it before clamping.
    div_round_u64(1_000u64.saturating_mul(num as u64), den as u64).clamp(1, 1_000) as i64
}

fn div_round_u64(num: u64, den: u64) -> u64 {
    if den == 0 {
        return 0;
    }
    (num.saturating_add(den / 2)) / den
}

fn decoded_frame_byte_size(state: &WorkerState) -> usize {
    let Some(params) = state.params.as_ref() else {
        return 0;
    };
    let (w, h) = params.pixel_dimensions;
    (w as usize).saturating_mul(h as usize).saturating_mul(3) / 2
}

fn materialize_after_ms(state: &WorkerState) -> Option<i64> {
    match state.intent {
        PlaybackIntent::Normal { .. } | PlaybackIntent::Scrub => None,
        PlaybackIntent::SeekSettling => Some(
            effective_target(state, state.playhead_ms).saturating_sub(
                keep_behind_ms(state)
                    .max(ready_window_ms(state))
                    .max(estimated_frame_duration_ms(state)),
            ),
        ),
    }
}

fn preview_only(_state: &WorkerState) -> bool {
    false
}

fn seek_mode(_state: &WorkerState) -> FetchMode {
    FetchMode::FullGop
}

fn full_gop_fetch_target(state: &WorkerState, target_ms: i64) -> i64 {
    state.encoded.canonical_fetch_target(target_ms)
}

fn equivalent_fetch_request(
    state: &WorkerState,
    in_flight: FetchInFlight,
    target_ms: i64,
    mode: FetchMode,
) -> bool {
    if in_flight.mode != mode {
        return false;
    }
    if in_flight.target_ms == target_ms {
        return true;
    }
    mode == FetchMode::FullGop && same_learned_full_gop_key(state, in_flight.target_ms, target_ms)
}

fn same_learned_full_gop_key(state: &WorkerState, a_ms: i64, b_ms: i64) -> bool {
    let Some(a_key) = learned_full_gop_key(state, a_ms) else {
        return false;
    };
    learned_full_gop_key(state, b_ms) == Some(a_key)
}

fn learned_full_gop_key(state: &WorkerState, target_ms: i64) -> Option<i64> {
    let target_ms = state.encoded.canonical_fetch_target(target_ms);
    if let Some(gop) = state.encoded.gop_for(target_ms)
        && gop.complete
    {
        return Some(gop.start_ms);
    }
    let model = learned_gop_timing_model(state)?;
    Some(periodic_floor_timestamp(
        model.latest_start_ms,
        target_ms,
        model.period_ms,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GopTimingModel {
    latest_start_ms: i64,
    period_ms: i64,
}

fn learned_gop_timing_model(state: &WorkerState) -> Option<GopTimingModel> {
    const MIN_STABLE_GOPS: usize = 1;

    let mut period_ms: Option<i64> = None;
    let mut latest_start_ms: Option<i64> = None;
    let mut next_start_ms: Option<i64> = None;
    let mut stable_gops = 0usize;
    for gop in state.encoded.gops().rev() {
        if !gop.complete {
            if stable_gops > 0 {
                break;
            }
            continue;
        }
        let span = gop.next_ms.saturating_sub(gop.start_ms);
        if !(500..=10_000).contains(&span) {
            if stable_gops > 0 {
                break;
            }
            continue;
        }
        if let Some(period) = period_ms {
            let tolerance_ms = gop_period_tolerance_ms(period);
            let stable_span = (span - period).abs() <= tolerance_ms;
            let contiguous =
                next_start_ms.is_none_or(|next| (gop.next_ms - next).abs() <= tolerance_ms);
            if !stable_span || !contiguous {
                break;
            }
        } else {
            period_ms = Some(span);
            latest_start_ms = Some(gop.start_ms);
        }
        next_start_ms = Some(gop.start_ms);
        stable_gops = stable_gops.saturating_add(1);
    }
    if stable_gops < MIN_STABLE_GOPS {
        return None;
    }
    Some(GopTimingModel {
        latest_start_ms: latest_start_ms?,
        period_ms: period_ms?,
    })
}

fn gop_period_tolerance_ms(period_ms: i64) -> i64 {
    (period_ms / 10).clamp(50, 250)
}

fn periodic_floor_timestamp(origin_ms: i64, target_ms: i64, period_ms: i64) -> i64 {
    if period_ms <= 0 {
        return target_ms;
    }
    let delta = target_ms.saturating_sub(origin_ms);
    let floor = delta.div_euclid(period_ms);
    origin_ms.saturating_add(floor.saturating_mul(period_ms))
}

fn replace_pending(state: &WorkerState) -> bool {
    matches!(state.intent, PlaybackIntent::Scrub) || high_speed(state)
}

fn note_gap_from_response(state: &mut WorkerState, requested_ms: i64, first_ts: Option<i64>) {
    let Some(first_ts) = first_ts else { return };
    if first_ts <= requested_ms.saturating_add(state.config.ready_window_ms) {
        return;
    }
    insert_known_gap(&mut state.known_gaps, requested_ms, first_ts);
}

fn insert_known_gap(gaps: &mut BTreeMap<i64, i64>, start_ms: i64, end_ms: i64) {
    if end_ms <= start_ms {
        return;
    }
    let mut start = start_ms;
    let mut end = end_ms;
    let mut remove: Vec<i64> = Vec::new();
    if let Some((&prev_start, &prev_end)) = gaps.range(..=start_ms).next_back()
        && prev_end >= start_ms
    {
        start = start.min(prev_start);
        end = end.max(prev_end);
        remove.push(prev_start);
    }
    for (&gap_start, &gap_end) in gaps.range(start_ms..=end_ms) {
        if gap_start > end {
            break;
        }
        start = start.min(gap_start);
        end = end.max(gap_end);
        remove.push(gap_start);
    }
    for key in remove {
        gaps.remove(&key);
    }
    gaps.insert(start, end);
}

fn effective_target(state: &WorkerState, t_ms: i64) -> i64 {
    let gap_target = state
        .known_gaps
        .range(..=t_ms)
        .next_back()
        .and_then(|(&start, &end)| (t_ms >= start && t_ms < end).then_some(end))
        .unwrap_or(t_ms);
    state.encoded.effective_target(gap_target)
}

fn playhead_has_ready_frame(state: &WorkerState) -> bool {
    let effective_playhead = effective_target(state, state.playhead_ms);
    if let Some((_, exact_ts)) = exact_target_frame(state, effective_playhead) {
        return state
            .decoded
            .frames_in_range_for_epoch(exact_ts, exact_ts, state.epoch);
    }
    state.decoded.frames_in_range_for_epoch(
        effective_playhead.saturating_sub(ready_window_ms(state)),
        effective_playhead.saturating_add(ready_window_ms(state)),
        state.epoch,
    )
}

fn exact_target_frame(state: &WorkerState, effective_playhead: i64) -> Option<(i64, i64)> {
    state.encoded.floor_frame_at_or_before(effective_playhead)
}

/// Compute the single next action the runtime should perform. Returns
/// `None` when there's nothing to do (idle / buffering / awaiting an
/// async response).
///
/// The function mutates state only to record that an action is being
/// emitted (e.g. transitioning `flush_pending` → `flush_in_flight`). It
/// is idempotent: calling it twice with no intervening event returns
/// either the same action followed by `None`, or `None` directly.
pub fn next_action(state: &mut WorkerState) -> Option<Action> {
    if state.shutting_down {
        return Some(Action::Shutdown);
    }
    if let Some(config) = state.configure_pending.take() {
        return Some(Action::Configure { config });
    }
    if state.reset_pending {
        state.reset_pending = false;
        state.flush_pending = None;
        state.flush_in_flight = None;
        return Some(Action::ResetDecoder);
    }
    if let Some(pending) = state.flush_pending.take() {
        state.flush_in_flight = Some(pending);
        return Some(Action::Flush { pending });
    }
    if state.flush_in_flight.is_some() {
        return None;
    }
    if let Some(gop_start) = state.current_decode_gop {
        if current_decode_should_retarget_for_scrub(state, gop_start) {
            cancel_current_decode(state, gop_start);
            return next_action(state);
        }
        if current_decode_should_drop_for_moving_playhead(state, gop_start) {
            reset_current_decode(state);
            return next_action(state);
        }
        if matches!(state.intent, PlaybackIntent::Scrub)
            && state.current_decode_last_fed_ts.is_some()
            && state.last_playhead_delta_ms.abs() >= state.config.scrub_yield_jump_ms
            && playhead_has_ready_frame(state)
        {
            return None;
        }
        if let Some(gop) = state.encoded.gop_for_start(gop_start)
            && !gop_intersects_retention_window(state, gop.start_ms, gop.end_ms)
        {
            cancel_current_decode(state, gop_start);
            return next_action(state);
        }
        if let Some(action) = next_feed_run_for_current(state, gop_start) {
            return Some(action);
        }
        // GOP exhausted: schedule flush. Next call returns the Flush.
        state.flush_pending = Some(PendingFlush {
            gop_start_ms: gop_start,
            epoch: state.current_decode_epoch,
            materialize_after_ms: state.current_decode_materialize_after_ms,
        });
        state.current_decode_gop = None;
        state.current_decode_last_fed_ts = None;
        state.current_decode_next_frame_index = None;
        state.current_decode_materialize_after_ms = None;
        return next_action(state);
    }
    plan_new_target(state)
}

fn current_decode_should_retarget_for_scrub(state: &WorkerState, gop_start_ms: i64) -> bool {
    if !matches!(state.intent, PlaybackIntent::Scrub)
        || state.playback_speed >= state.config.high_speed_threshold
        || playhead_has_ready_frame(state)
    {
        return false;
    }
    let Some(gop) = state.encoded.gop_for_start(gop_start_ms) else {
        return false;
    };
    let effective_playhead = effective_target(state, state.playhead_ms);
    let focus_ms = effective_playhead;
    let tolerance_ms = ready_window_ms(state);
    focus_ms > gop.end_ms.saturating_add(tolerance_ms)
}

fn current_decode_should_drop_for_moving_playhead(state: &WorkerState, gop_start_ms: i64) -> bool {
    if !moving_playhead(state) || playhead_has_ready_frame(state) {
        return false;
    }
    let Some(gop) = state.encoded.gop_for_start(gop_start_ms) else {
        return false;
    };
    let effective_playhead = effective_target(state, state.playhead_ms);
    gop.end_ms.saturating_add(state.config.late_drop_ms) < effective_playhead
}

fn moving_playhead(state: &WorkerState) -> bool {
    match state.intent {
        PlaybackIntent::Normal { speed } => speed > 1.0,
        PlaybackIntent::Scrub => state.playback_speed > 1.0,
        PlaybackIntent::SeekSettling => false,
    }
}

fn next_feed_run_for_current(state: &WorkerState, gop_start_ms: i64) -> Option<Action> {
    let gop = state.encoded.gop_for_start(gop_start_ms)?;
    let start_frame_index = state.current_decode_next_frame_index.unwrap_or(0);
    if preview_only(state) && start_frame_index > 0 {
        return None;
    }
    let required_end_ms = required_gop_end_ms(state, gop)?;
    if state
        .current_decode_last_fed_ts
        .is_some_and(|ts| ts >= required_end_ms)
    {
        return None;
    }
    let mut frames = Vec::new();
    let max_frames = feed_run_max_frames(state);
    let max_bytes = feed_run_max_bytes(state);
    let max_span_ms = feed_run_max_span_ms(state);
    let mut bytes = 0usize;
    let mut first_ts: Option<i64> = None;
    for frame_index in start_frame_index..gop.frames.len() {
        let frame = &gop.frames[frame_index];
        if frame.ts_ms > required_end_ms {
            break;
        }
        if preview_only(state) && frame_index > start_frame_index {
            break;
        }
        if frames.len() >= max_frames {
            break;
        }
        let next_bytes = bytes.saturating_add(frame.data.len());
        if !frames.is_empty() && next_bytes > max_bytes {
            break;
        }
        if let Some(first_ts) = first_ts
            && !frames.is_empty()
            && frame.ts_ms.saturating_sub(first_ts).abs() > max_span_ms
        {
            break;
        }
        first_ts.get_or_insert(frame.ts_ms);
        bytes = next_bytes;
        frames.push(FeedRunFrame {
            frame_index,
            ts_ms: frame.ts_ms,
            data: Arc::clone(&frame.data),
        });
    }
    if frames.is_empty() {
        return None;
    }
    Some(Action::FeedRun {
        gop_start_ms: gop.start_ms,
        start_frame_index,
        epoch: state.current_decode_epoch,
        materialize_after_ms: state.current_decode_materialize_after_ms,
        frames,
    })
}

fn feed_run_max_frames(state: &WorkerState) -> usize {
    (if matches!(state.intent, PlaybackIntent::Scrub) {
        state.config.scrub_feed_run_max_frames
    } else {
        state.config.feed_run_max_frames
    })
    .max(1)
}

fn feed_run_max_bytes(state: &WorkerState) -> usize {
    (if matches!(state.intent, PlaybackIntent::Scrub) {
        state.config.scrub_feed_run_max_bytes
    } else {
        state.config.feed_run_max_bytes
    })
    .max(1)
}

fn feed_run_max_span_ms(state: &WorkerState) -> i64 {
    (if matches!(state.intent, PlaybackIntent::Scrub) {
        state.config.scrub_feed_run_max_span_ms
    } else {
        state.config.feed_run_max_span_ms
    })
    .max(1)
}

fn plan_new_target(state: &mut WorkerState) -> Option<Action> {
    let playhead = state.playhead_ms;
    let effective_playhead = effective_target(state, playhead);
    if let Some(action) = plan_missing_floor_target_backfill(state, effective_playhead) {
        return Some(action);
    }
    // A stale frame can be presented while the playhead is moving, but it must
    // not satisfy target planning. The worker still needs to materialize the
    // exact floor frame for the requested playhead instead of parking on a
    // merely presentable older frame.
    let playhead_ready = state.decoded.frames_in_range_for_epoch(
        effective_playhead.saturating_sub(ready_window_ms(state)),
        effective_playhead.saturating_add(ready_window_ms(state)),
        state.epoch,
    );
    let lead_ms = lead_ms(state);
    if let Some((exact_gop_start, exact_ts)) = exact_target_frame(state, effective_playhead) {
        let exact_ready = state
            .decoded
            .frames_in_range_for_epoch(exact_ts, exact_ts, state.epoch);
        if !exact_ready {
            return start_feeding(state, exact_gop_start);
        }
    }
    if matches!(state.intent, PlaybackIntent::Scrub) {
        if let Some(gop_start_ms) = state
            .encoded
            .gop_for(effective_playhead)
            .map(|g| g.start_ms)
        {
            let (start_ms, end_ms, required_end_ms) = {
                let gop = state.encoded.gop_for_start(gop_start_ms)?;
                let required_end_ms = required_gop_end_ms(state, gop)?;
                (gop.start_ms, gop.end_ms, required_end_ms)
            };
            let already_covers = gop_decoded_completely(
                &state.decoded,
                state.epoch,
                state.playhead_ms,
                start_ms,
                required_end_ms,
                end_ms,
                gop_coverage_tolerance_ms(state),
            );
            if !already_covers {
                return start_feeding(state, start_ms);
            }
            if lead_ms == 0 && playhead_ready {
                return None;
            }
        } else if lead_ms == 0 && playhead_ready {
            return None;
        }
    } else if lead_ms == 0 && playhead_ready {
        return None;
    }
    if let Some(action) = plan_cached_backfill_behind(state, effective_playhead, playhead_ready) {
        return Some(action);
    }
    if let Some(prefetch_target) =
        reverse_scrub_prefetch_target(state, effective_playhead, playhead_ready)
    {
        return plan_reverse_scrub_prefetch(state, prefetch_target);
    }
    let lead_target = decoded_budget_window_hi(state)
        .map(|budget_hi| effective_playhead.saturating_add(lead_ms).min(budget_hi))
        .unwrap_or_else(|| effective_playhead.saturating_add(lead_ms));
    let lead_covered = state.decoded.frames_in_range_for_epoch(
        lead_target.saturating_sub(state.config.max_lookup_gap_ms),
        lead_target.saturating_add(state.config.max_lookup_gap_ms),
        state.epoch,
    );
    let last_decoded = state.decoded.last_ts_for_epoch(state.epoch);
    let lead_satisfied =
        playhead_ready && lead_covered && last_decoded.is_some_and(|t| t >= lead_target);
    if lead_satisfied {
        return None;
    }

    // Resume from wherever the cache currently ends — if no useful
    // frames near the playhead, resume from the playhead itself.
    let near_playhead = playhead_ready;
    let resume_raw = if near_playhead {
        state
            .last_fed_ts
            .or(last_decoded)
            .unwrap_or(effective_playhead)
            + 1
    } else {
        effective_playhead
    };
    let resume_from = effective_target(state, resume_raw);

    let forward_bridge_ms = if near_playhead {
        state.config.natural_continuation_ms
    } else {
        ready_window_ms(state)
    };
    let Some(gop_start_ms) = pick_gop(state, resume_from, forward_bridge_ms) else {
        let natural = state
            .encoded
            .gops()
            .next_back()
            .filter(|last| {
                (last.next_ms - resume_from).abs() < state.config.natural_continuation_ms
            })
            .map(|last| last.next_ms);
        let target_ms = natural.unwrap_or(resume_from);
        return seek_if_new(state, target_ms);
    };

    plan_from_cached_gop(state, gop_start_ms)
}

fn plan_missing_floor_target_backfill(
    state: &mut WorkerState,
    effective_playhead: i64,
) -> Option<Action> {
    if exact_target_frame(state, effective_playhead).is_some() {
        return None;
    }
    if state
        .decoded
        .floor_ts_for_epoch(effective_playhead, state.epoch)
        .is_some_and(|ts| effective_playhead.saturating_sub(ts) <= gop_coverage_tolerance_ms(state))
    {
        return None;
    }
    let next_gop = state.encoded.gop_at_or_after(effective_playhead)?;
    if next_gop.start_ms <= effective_playhead {
        return None;
    }
    let frame_duration_ms = estimated_frame_duration_ms(state).max(1);
    let tolerance_ms = gop_coverage_tolerance_ms(state).max(frame_duration_ms);
    if next_gop.start_ms.saturating_sub(effective_playhead) > tolerance_ms {
        return None;
    }
    let backfill_target = effective_playhead.saturating_sub(frame_duration_ms);
    if backfill_target >= effective_playhead {
        return None;
    }
    seek_if_new(state, backfill_target)
}

fn plan_cached_backfill_behind(
    state: &mut WorkerState,
    effective_playhead: i64,
    playhead_ready: bool,
) -> Option<Action> {
    if !matches!(state.intent, PlaybackIntent::SeekSettling)
        || !playhead_ready
        || state.playback_speed > 1.0
    {
        return None;
    }
    let backfill_target = effective_playhead.saturating_sub(keep_behind_ms(state));
    let current_gop_start = state.encoded.gop_for(effective_playhead)?.start_ms;
    if backfill_target >= current_gop_start {
        return None;
    }
    let gop_start_ms = state
        .encoded
        .gop_for(backfill_target)
        .filter(|gop| gop.complete)
        .map(|gop| gop.start_ms)?;
    let (start_ms, required_end_ms) = {
        let gop = state.encoded.gop_for_start(gop_start_ms)?;
        let required_end_ms = required_gop_end_ms(state, gop)?;
        (gop.start_ms, required_end_ms)
    };
    let tolerance_ms = gop_coverage_tolerance_ms(state).max(0);
    let tolerated_end = required_end_ms.saturating_sub(tolerance_ms).max(start_ms);
    let already_covers =
        state
            .decoded
            .frames_in_range_for_epoch(tolerated_end, required_end_ms, state.epoch);
    if already_covers {
        None
    } else {
        start_feeding(state, start_ms)
    }
}

fn reverse_scrub_prefetch_target(
    state: &WorkerState,
    effective_playhead: i64,
    playhead_ready: bool,
) -> Option<i64> {
    if !matches!(state.intent, PlaybackIntent::Scrub)
        || state.last_playhead_delta_ms >= 0
        || !playhead_ready
    {
        return None;
    }
    let lead_ms = lead_ms(state);
    if lead_ms <= 0 {
        return None;
    }
    let current_gop = state.encoded.gop_for(effective_playhead)?;
    let prefetch_target = effective_playhead.saturating_sub(lead_ms);
    if prefetch_target >= current_gop.start_ms {
        return None;
    }
    Some(prefetch_target)
}

fn plan_reverse_scrub_prefetch(state: &mut WorkerState, prefetch_target: i64) -> Option<Action> {
    if let Some(gop_start_ms) = state
        .encoded
        .gop_for(prefetch_target)
        .filter(|gop| gop.complete)
        .map(|gop| gop.start_ms)
    {
        let (start_ms, end_ms, required_end_ms) = {
            let gop = state.encoded.gop_for_start(gop_start_ms)?;
            let required_end_ms = required_gop_end_ms(state, gop)?;
            (gop.start_ms, gop.end_ms, required_end_ms)
        };
        let already_covers = gop_decoded_completely(
            &state.decoded,
            state.epoch,
            state.playhead_ms,
            start_ms,
            required_end_ms,
            end_ms,
            gop_coverage_tolerance_ms(state),
        );
        if !already_covers {
            return start_feeding(state, start_ms);
        }
        return None;
    }
    seek_if_new(state, prefetch_target)
}

fn start_feeding(state: &mut WorkerState, gop_start_ms: i64) -> Option<Action> {
    let gop = state.encoded.gop_for_start(gop_start_ms)?;
    if !gop_intersects_retention_window(state, gop.start_ms, gop.end_ms) {
        return None;
    }
    state.current_decode_gop = Some(gop_start_ms);
    state.current_decode_last_fed_ts = None;
    state.current_decode_next_frame_index = Some(0);
    state.current_decode_epoch = state.epoch;
    state.current_decode_materialize_after_ms = materialize_after_ms(state);
    state.stats.cache_decodes = state.stats.cache_decodes.saturating_add(1);
    next_feed_run_for_current(state, gop_start_ms)
}

fn plan_from_cached_gop(state: &mut WorkerState, mut gop_start_ms: i64) -> Option<Action> {
    loop {
        let (start_ms, end_ms, next_ms, required_end_ms) = {
            let gop = state.encoded.gop_for_start(gop_start_ms)?;
            let required_end_ms = required_gop_end_ms(state, gop)?;
            (gop.start_ms, gop.end_ms, gop.next_ms, required_end_ms)
        };
        // If the entire GOP sits outside the playhead's retention window,
        // its frames would evict the moment we insert them. Park instead of
        // decoding work that cannot become visible.
        if !gop_intersects_retention_window(state, start_ms, end_ms) {
            return None;
        }
        let already_covers = gop_decoded_completely(
            &state.decoded,
            state.epoch,
            state.playhead_ms,
            start_ms,
            required_end_ms,
            end_ms,
            gop_coverage_tolerance_ms(state),
        );
        if !already_covers {
            return start_feeding(state, start_ms);
        }
        if next_ms <= start_ms {
            state.last_error = Some(format!(
                "VGS GOP at {start_ms} has non-advancing next_ms={next_ms}"
            ));
            return None;
        }
        if state.encoded.gop_for_start(next_ms).is_some() {
            gop_start_ms = next_ms;
            continue;
        }
        return seek_if_new(state, next_ms);
    }
}

fn gop_intersects_retention_window(state: &WorkerState, start_ms: i64, end_ms: i64) -> bool {
    let window_hi = state.playhead_ms.saturating_add(keep_ahead_ms(state));
    let window_lo = state.playhead_ms.saturating_sub(keep_behind_ms(state));
    start_ms <= window_hi && end_ms >= window_lo
}

fn pick_gop(state: &WorkerState, resume_from: i64, max_forward_bridge_ms: i64) -> Option<i64> {
    let allow_incomplete = preview_only(state);
    if let Some(gop) = state.encoded.gop_for(resume_from)
        && (allow_incomplete || gop.complete)
    {
        return Some(gop.start_ms);
    }
    if let Some(gop) = state.encoded.gops().rev().find(|gop| {
        (allow_incomplete || gop.complete)
            && gop.end_ms < resume_from
            && resume_from.saturating_sub(gop.end_ms) <= max_forward_bridge_ms
    }) {
        return Some(gop.start_ms);
    }
    state
        .encoded
        .gop_at_or_after(resume_from)
        .filter(|g| {
            (allow_incomplete || g.complete) && g.start_ms - resume_from <= max_forward_bridge_ms
        })
        .map(|g| g.start_ms)
}

fn required_gop_end_ms(state: &WorkerState, gop: &EncodedGop) -> Option<i64> {
    if preview_only(state) {
        return Some(gop.start_ms);
    }

    let retention_hi = state.playhead_ms.saturating_add(keep_ahead_ms(state));
    let useful_hi = match state.intent {
        PlaybackIntent::Scrub | PlaybackIntent::SeekSettling => {
            effective_target(state, state.playhead_ms).saturating_add(lead_ms(state))
        }
        PlaybackIntent::Normal { .. } => retention_hi,
    };
    let mut target_hi = retention_hi.min(useful_hi);
    if let Some(budget_hi) = decoded_budget_window_hi(state) {
        target_hi = target_hi.min(budget_hi);
    }
    if let Some(frame) = gop
        .frames
        .iter()
        .rev()
        .find(|frame| frame.ts_ms <= target_hi)
    {
        return Some(frame.ts_ms);
    }

    // A playhead can legitimately land in the one-frame display-time gap
    // between a GOP's decode-order tail and the next keyframe. In that case
    // the nearest presentable frame is the next GOP's first frame, so allow a
    // small forward bridge instead of parking with an empty decoded cache.
    gop.frames
        .first()
        .filter(|frame| frame.ts_ms <= target_hi.saturating_add(ready_window_ms(state)))
        .map(|frame| frame.ts_ms)
}

fn decoded_budget_window_hi(state: &WorkerState) -> Option<i64> {
    let bytes_per_frame = decoded_frame_byte_size(state);
    if bytes_per_frame == 0 {
        return None;
    }
    let frame_capacity = decoded_budget_bytes(state) / bytes_per_frame;
    if frame_capacity == 0 {
        return Some(effective_target(state, state.playhead_ms));
    }
    let frame_duration_ms = estimated_frame_duration_ms(state);
    let window_start = materialize_after_ms(state).unwrap_or_else(|| {
        effective_target(state, state.playhead_ms)
            .saturating_sub(ready_window_ms(state).max(frame_duration_ms.saturating_mul(3)))
    });
    Some(
        window_start.saturating_add(
            frame_duration_ms.saturating_mul(frame_capacity.saturating_sub(3) as i64),
        ),
    )
}

fn gop_coverage_tolerance_ms(state: &WorkerState) -> i64 {
    state
        .config
        .reorder_tolerance_ms
        .max(ready_window_ms(state))
        .max(estimated_frame_duration_ms(state))
}

/// "Done" with a GOP from the planner's point of view means one of:
///
/// 1. The decoded cache has a frame near the last frame in this GOP that
///    is retainable for the current playhead, which means a previous feed
///    ran far enough through the useful part of the GOP to provide
///    continuous coverage.
/// 2. The GOP is entirely behind the playhead, so even if the cache
///    evicted its frames the user will never look at them.
///
/// Crucially this does NOT use `last_fed_ts` as a "decoded" stand-in.
/// Treating "we sent frames to the decoder once" as equivalent to "the
/// frames are usable now" was the source of the post-scrub freeze: the
/// playhead-window eviction drops just-decoded frames, the planner sees
/// `last_fed_ts >= gop.end` and skips re-decoding, the lookup returns
/// `Buffering` indefinitely.
fn gop_decoded_completely(
    decoded: &DecodedCache,
    epoch: u64,
    playhead_ms: i64,
    start_ms: i64,
    required_end_ms: i64,
    end_ms: i64,
    reorder_tolerance_ms: i64,
) -> bool {
    let tolerance_ms = reorder_tolerance_ms.max(0);
    let tolerated_end = required_end_ms.saturating_sub(tolerance_ms).max(start_ms);
    if decoded.frames_in_range_for_epoch(tolerated_end, required_end_ms, epoch) {
        return true;
    }
    end_ms.saturating_add(tolerance_ms) < playhead_ms
}

fn seek_if_new(state: &mut WorkerState, target_ms: i64) -> Option<Action> {
    let mode = seek_mode(state);
    let target_ms = if mode == FetchMode::FullGop {
        full_gop_fetch_target(state, target_ms)
    } else {
        state.encoded.canonical_fetch_target(target_ms)
    };
    let replaceable = replace_pending(state);
    let (max_frames, max_bytes) = if mode == FetchMode::FullGop {
        (0, 0)
    } else if replaceable {
        (
            state.config.preview_max_frames,
            state.config.preview_max_bytes,
        )
    } else {
        (0, 0)
    };
    if let Some(in_flight) = state.fetch_in_flight {
        if state.fetch_playhead_ms == Some(state.playhead_ms) {
            return None;
        }
        let same_request = equivalent_fetch_request(state, in_flight, target_ms, mode);
        if same_request || (!replaceable && !in_flight.replaceable) {
            return None;
        }
    }
    if state.blocked_fetch_target == Some(target_ms) {
        return None;
    }
    let request_id = state.next_fetch_id;
    state.next_fetch_id = state.next_fetch_id.saturating_add(1).max(1);
    state.fetch_in_flight = Some(FetchInFlight {
        id: request_id,
        target_ms,
        mode,
        replaceable,
    });
    state.fetch_playhead_ms = Some(state.playhead_ms);
    remember_fetch_mode(state, request_id, mode);
    state.stats.seeks_issued = state.stats.seeks_issued.saturating_add(1);
    if mode != FetchMode::FullGop {
        state.stats.preview_seeks_issued = state.stats.preview_seeks_issued.saturating_add(1);
    }
    Some(Action::Seek {
        request_id,
        target_ms,
        mode,
        replace_pending: replaceable,
        max_frames,
        max_bytes,
    })
}

fn remember_fetch_mode(state: &mut WorkerState, request_id: FetchId, mode: FetchMode) {
    const FETCH_MODE_HISTORY: usize = 128;
    state.fetch_modes.insert(request_id, mode);
    while state.fetch_modes.len() > FETCH_MODE_HISTORY {
        let Some(oldest) = state.fetch_modes.keys().next().copied() else {
            break;
        };
        state.fetch_modes.remove(&oldest);
    }
}

/// Called by the runtime right after applying a `FeedRun` action so the
/// per-GOP cursor and the global high-water mark advance.
pub fn note_feed_run(state: &mut WorkerState, gop_start_ms: i64, frames: &[FeedRunFrame]) {
    for frame in frames {
        note_fed(state, gop_start_ms, frame.frame_index, frame.ts_ms);
    }
}

/// Called by tests and by [`note_feed_run`] for each submitted frame.
pub fn note_fed(state: &mut WorkerState, gop_start_ms: i64, frame_index: usize, ts_ms: i64) {
    let prev = state.last_fed_ts.unwrap_or(i64::MIN);
    let next = if ts_ms < prev.saturating_sub(1_000) {
        ts_ms
    } else {
        prev.max(ts_ms)
    };
    state.last_fed_ts = Some(next);
    let per_gop_prev = state.current_decode_last_fed_ts.unwrap_or(i64::MIN);
    state.current_decode_last_fed_ts = Some(per_gop_prev.max(ts_ms));
    if state.current_decode_gop == Some(gop_start_ms) {
        let next_index = frame_index.saturating_add(1);
        let previous = state.current_decode_next_frame_index.unwrap_or(0);
        state.current_decode_next_frame_index = Some(previous.max(next_index));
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

    fn new_state() -> WorkerState {
        WorkerState::new(64 * 1024 * 1024, 0, Config::defaults())
    }

    fn seed_one_gop(state: &mut WorkerState, start_ms: i64, count: usize, next_ms: i64) {
        let mut frames = Vec::with_capacity(count);
        for i in 0..count {
            let ts = start_ms + (i as i64) * 33;
            frames.push(ef(ts, i == 0, 100));
        }
        state.encoded.add_chunk(frames, next_ms);
    }

    fn dummy_decoded(ts_ms: i64, source_gop_ms: i64) -> CachedDecodedFrame {
        CachedDecodedFrame {
            frame: DecodedFrame {
                ts_ms,
                texture: std::sync::Arc::new(crate::payload::TestPayload {
                    ts_ms,
                    seq: ts_ms as u64,
                    source_gop_ms,
                }),
            },
            frame_id: ts_ms as u64,
            epoch: 1,
            estimated_duration_ms: 33,
            byte_size: 1,
        }
    }

    fn full_fetch(id: FetchId, target_ms: i64) -> FetchInFlight {
        FetchInFlight {
            id,
            target_ms,
            mode: FetchMode::FullGop,
            replaceable: false,
        }
    }

    fn expect_feed_run(action: Option<Action>) -> (i64, usize, i64, usize) {
        match action {
            Some(Action::FeedRun {
                gop_start_ms,
                frames,
                ..
            }) => {
                let first = frames
                    .first()
                    .expect("FeedRun must include at least one frame");
                (gop_start_ms, first.frame_index, first.ts_ms, frames.len())
            }
            other => panic!("expected FeedRun, got {:?}", other),
        }
    }

    fn expect_flush_gop(action: Option<Action>) -> i64 {
        match action {
            Some(Action::Flush { pending }) => pending.gop_start_ms,
            other => panic!("expected Flush, got {:?}", other),
        }
    }

    fn chunk_arrived(
        request_id: Option<FetchId>,
        requested_ms: Option<i64>,
        frames: Vec<EncodedFrame>,
        next_ms: i64,
    ) -> Event {
        Event::ChunkArrived {
            request_id,
            requested_ms,
            first_frame_ms: frames.first().map(|f| f.ts_ms),
            last_frame_ms: frames.last().map(|f| f.ts_ms),
            frames,
            next_ms,
            status: ChunkStatus::Ok,
        }
    }

    #[test]
    fn next_action_none_when_lead_satisfied() {
        let mut state = new_state();
        state.playhead_ms = 0;
        for ts in [0i64, 33, 66, 100, 1_000, 2_000, 3_000, 3_100] {
            state.decoded.insert(dummy_decoded(ts, 0));
        }
        assert!(next_action(&mut state).is_none());
    }

    #[test]
    fn estimated_frame_duration_accepts_fps_or_timebase_ratios() {
        let mut state = new_state();
        state.params = Some(StreamParameters {
            pixel_dimensions: (1_920, 1_080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
        });
        assert_eq!(estimated_frame_duration_ms(&state), 33);

        state.params.as_mut().unwrap().frame_rate = Some((900_000, 27_000_000));
        assert_eq!(estimated_frame_duration_ms(&state), 33);
    }

    #[test]
    fn accelerated_playback_coalesced_delta_is_not_seek_settling() {
        assert_eq!(
            classify_intent(1_000, 1_900, false, false, 3.0, 500),
            PlaybackIntent::Normal { speed: 3.0 }
        );
        assert_eq!(
            classify_intent(1_000, 2_600, false, false, 3.0, 500),
            PlaybackIntent::SeekSettling
        );
    }

    #[test]
    fn moving_scrub_keeps_normal_decoded_budget() {
        let mut state = new_state();
        state.intent = PlaybackIntent::Scrub;
        state.playback_speed = 4.0;
        assert_eq!(
            decoded_budget_bytes(&state),
            state.config.decoded_budget_bytes
        );

        state.playback_speed = 1.0;
        assert_eq!(
            decoded_budget_bytes(&state),
            state.config.scrub_decoded_budget_bytes
        );
    }

    #[test]
    fn disjoint_decoded_ranges_do_not_satisfy_lead() {
        let mut state = new_state();
        state.playhead_ms = 10_000;
        // This mirrors the production trace failure: one decoded island sits
        // behind the playhead and another sits ahead, so the global decoded
        // high-water mark looks healthy even though lookup at the playhead is
        // Buffering.
        for ts in [8_100i64, 8_133, 11_500, 11_533] {
            state.decoded.insert(dummy_decoded(ts, ts));
        }

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                target_ms: 10_000,
                ..
            })
        ));
    }

    #[test]
    fn stale_playhead_frame_does_not_satisfy_display_demand() {
        let mut state = new_state();
        state.playhead_ms = 8_950;
        seed_one_gop(&mut state, 7_198, 16, 7_731);
        seed_one_gop(&mut state, 7_731, 16, 8_266);
        state.decoded.insert(dummy_decoded(8_030, 7_731));
        state.last_fed_ts = Some(8_030);

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                target_ms: 8_950,
                ..
            })
        ));
    }

    #[test]
    fn stale_future_gop_does_not_satisfy_display_demand() {
        let mut state = new_state();
        state.playhead_ms = 8_322;
        seed_one_gop(&mut state, 8_664, 16, 9_197);
        state.decoded.insert(dummy_decoded(8_664, 8_664));
        state.last_fed_ts = Some(8_664);

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                target_ms: 8_322,
                ..
            })
        ));
    }

    #[test]
    fn seek_settling_fetches_floor_frame_across_one_frame_gap() {
        let mut state = new_state();
        state.playhead_ms = 22_113;
        state.intent = PlaybackIntent::SeekSettling;
        seed_one_gop(&mut state, 22_143, 61, 24_156);

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                target_ms: 22_080,
                mode: FetchMode::FullGop,
                ..
            })
        ));
    }

    #[test]
    fn seek_settling_reuses_cached_tail_across_one_frame_gap() {
        let mut state = new_state();
        state.playhead_ms = 22_113;
        state.intent = PlaybackIntent::SeekSettling;
        seed_one_gop(&mut state, 20_130, 61, 22_143);

        let action = next_action(&mut state);
        match action {
            Some(Action::FeedRun {
                gop_start_ms,
                frames,
                ..
            }) => {
                assert_eq!(gop_start_ms, 20_130);
                assert_eq!(frames.first().map(|frame| frame.ts_ms), Some(20_130));
            }
            other => panic!("expected cached-tail FeedRun, got {other:?}"),
        }
    }

    #[test]
    fn response_after_requested_time_records_gap_and_decodes_gap_end() {
        let mut state = new_state();
        state.playhead_ms = 5_500;
        state.fetch_in_flight = Some(full_fetch(1, 5_500));
        apply_event(
            &mut state,
            chunk_arrived(
                Some(1),
                Some(5_500),
                vec![ef(8_019, true, 50), ef(8_052, false, 50)],
                8_500,
            ),
        );

        assert_eq!(state.known_gaps.get(&5_500), Some(&8_019));
        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::FeedRun {
                gop_start_ms: 8_019,
                ref frames,
                ..
            }) if frames.first().is_some_and(|frame| frame.ts_ms == 8_019)
        ));
    }

    #[test]
    fn exact_target_gop_is_fed_before_prefetching_past_it() {
        let mut state = new_state();
        state.playhead_ms = 9_080;
        seed_one_gop(&mut state, 8_019, 31, 9_042);
        seed_one_gop(&mut state, 9_042, 31, 10_065);
        seed_one_gop(&mut state, 10_065, 31, 11_088);
        state.decoded.insert(dummy_decoded(8_019, 8_019));
        state.decoded.insert(dummy_decoded(9_009, 8_019));
        state.decoded.insert(dummy_decoded(9_042, 9_042));
        state.decoded.insert(dummy_decoded(10_032, 9_042));

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::FeedRun {
                gop_start_ms: 9_042,
                ref frames,
                ..
            }) if frames.first().is_some_and(|frame| frame.ts_ms == 9_042)
        ));
    }

    #[test]
    fn sparse_partial_gop_is_not_treated_as_complete() {
        let mut state = new_state();
        state.playhead_ms = 10_000;
        seed_one_gop(&mut state, 10_000, 16, 10_533);
        seed_one_gop(&mut state, 10_533, 16, 11_066);

        // This mirrors a flushed mid-decode GOP: the keyframe survived in
        // the decoded cache, but the tail of the GOP never arrived. The
        // planner must re-feed this GOP from its keyframe instead of
        // skipping ahead and leaving a sparse cache behind the playhead.
        state.decoded.insert(dummy_decoded(10_000, 10_000));
        state.last_fed_ts = Some(10_000);

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::FeedRun {
                gop_start_ms: 10_000,
                ref frames,
                ..
            }) if frames.first().is_some_and(|frame| frame.ts_ms == 10_000)
        ));
    }

    #[test]
    fn scrub_backfills_sparse_cached_gop_before_idling() {
        let mut state = new_state();
        seed_one_gop(&mut state, 1_000, 16, 1_533);
        state.decoded.insert(dummy_decoded(1_000, 1_000));
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 1_100,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::FeedRun {
                gop_start_ms: 1_000,
                ref frames,
                ..
            }) if frames.first().is_some_and(|frame| frame.ts_ms == 1_000)
        ));
    }

    #[test]
    fn scrub_prefetches_after_current_gop_is_complete() {
        let mut state = new_state();
        state.playhead_ms = 1_000;
        seed_one_gop(&mut state, 1_000, 16, 1_533);
        for i in 0..16 {
            let ts = 1_000 + i * 33;
            state.decoded.insert(dummy_decoded(ts, 1_000));
        }
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 1_100,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::Seek {
                target_ms: 1_533,
                replace_pending: true,
                mode: FetchMode::FullGop,
                max_frames: 0,
                max_bytes: 0,
                ..
            })
        ));
    }

    #[test]
    fn scrub_full_gop_fetches_are_replaceable_without_preview_limits() {
        let mut state = new_state();
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 5_000,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::Seek {
                target_ms: 5_000,
                replace_pending: true,
                mode: FetchMode::FullGop,
                max_frames: 0,
                max_bytes: 0,
                ..
            })
        ));
    }

    #[test]
    fn fast_scrub_fetches_full_gops_not_previews() {
        let mut state = new_state();
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 10_500,
                scrubbing: true,
                playback_speed: 16.0,
            },
        );

        assert!(matches!(
            seek_if_new(&mut state, 10_500),
            Some(Action::Seek {
                target_ms: 10_500,
                replace_pending: true,
                mode: FetchMode::FullGop,
                max_frames: 0,
                max_bytes: 0,
                ..
            })
        ));
        assert_eq!(state.stats.preview_seeks_issued, 0);
    }

    #[test]
    fn replaceable_full_gop_fetches_share_learned_gop_boundary() {
        let mut state = new_state();
        seed_one_gop(&mut state, 6_000, 61, 8_000);
        seed_one_gop(&mut state, 8_000, 61, 10_000);
        seed_one_gop(&mut state, 10_000, 61, 12_000);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 13_234,
                scrubbing: true,
                playback_speed: 16.0,
            },
        );

        let Some(Action::Seek {
            target_ms,
            mode,
            replace_pending,
            ..
        }) = seek_if_new(&mut state, 13_234)
        else {
            panic!("expected first full GOP seek");
        };
        assert_eq!(mode, FetchMode::FullGop);
        assert!(replace_pending);
        assert_eq!(target_ms, 13_234);

        assert!(
            seek_if_new(&mut state, 13_800).is_none(),
            "same predicted GOP should reuse the in-flight full fetch"
        );
        assert_eq!(state.stats.seeks_issued, 1);
    }

    #[test]
    fn same_full_gop_fetch_is_suppressed_when_replaceability_changes() {
        let mut state = new_state();
        state.playhead_ms = 13_200;
        state.fetch_in_flight = Some(FetchInFlight {
            id: 7,
            target_ms: 13_234,
            mode: FetchMode::FullGop,
            replaceable: true,
        });
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 13_234,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(
            seek_if_new(&mut state, 13_234).is_none(),
            "an in-flight fetch for the same GOP must not be duplicated just because replaceability changed"
        );
        assert_eq!(state.stats.seeks_issued, 0);
    }

    #[test]
    fn same_learned_full_gop_fetch_is_suppressed_when_replaceability_changes() {
        let mut state = new_state();
        seed_one_gop(&mut state, 6_000, 61, 8_000);
        seed_one_gop(&mut state, 8_000, 61, 10_000);
        seed_one_gop(&mut state, 10_000, 61, 12_000);
        state.playhead_ms = 13_760;
        state.fetch_in_flight = Some(FetchInFlight {
            id: 7,
            target_ms: 13_234,
            mode: FetchMode::FullGop,
            replaceable: true,
        });
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 13_800,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(
            seek_if_new(&mut state, 13_800).is_none(),
            "an in-flight fetch for the learned GOP interval must not be duplicated just because replaceability changed"
        );
        assert_eq!(state.stats.seeks_issued, 0);
    }

    #[test]
    fn learned_full_gop_fetch_equivalence_extrapolates_backward() {
        let mut state = new_state();
        seed_one_gop(&mut state, 14_000, 61, 16_000);
        state.playhead_ms = 13_760;
        state.fetch_in_flight = Some(FetchInFlight {
            id: 7,
            target_ms: 13_234,
            mode: FetchMode::FullGop,
            replaceable: true,
        });
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 13_800,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(
            seek_if_new(&mut state, 13_800).is_none(),
            "a learned GOP cadence should classify nearby earlier targets in the same inferred interval"
        );
        assert_eq!(state.stats.seeks_issued, 0);
    }

    #[test]
    fn replaceable_full_gop_fetches_advance_to_distinct_learned_boundary() {
        let mut state = new_state();
        seed_one_gop(&mut state, 6_000, 61, 8_000);
        seed_one_gop(&mut state, 8_000, 61, 10_000);
        seed_one_gop(&mut state, 10_000, 61, 12_000);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 13_234,
                scrubbing: true,
                playback_speed: 16.0,
            },
        );

        let Some(Action::Seek {
            target_ms: first_target,
            ..
        }) = seek_if_new(&mut state, 13_234)
        else {
            panic!("expected first full GOP seek");
        };
        assert_eq!(first_target, 13_234);

        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 14_200,
                scrubbing: true,
                playback_speed: 16.0,
            },
        );

        let Some(Action::Seek {
            target_ms: second_target,
            mode,
            replace_pending,
            ..
        }) = seek_if_new(&mut state, 14_200)
        else {
            panic!("expected replacement seek for the next predicted GOP");
        };
        assert_eq!(mode, FetchMode::FullGop);
        assert!(replace_pending);
        assert_eq!(second_target, 14_200);
        assert_eq!(state.stats.seeks_issued, 2);
    }

    #[test]
    fn small_step_scrub_fetches_are_replaceable() {
        let mut state = new_state();
        state.playhead_ms = 1_000;
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 1_067,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::Seek {
                target_ms: 1_067,
                replace_pending: true,
                mode: FetchMode::FullGop,
                max_frames: 0,
                max_bytes: 0,
                ..
            })
        ));
    }

    #[test]
    fn high_speed_small_step_scrub_fetches_are_replaceable() {
        let mut state = new_state();
        state.playhead_ms = 1_000;
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 1_067,
                scrubbing: true,
                playback_speed: 10.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::Seek {
                target_ms: 1_067,
                replace_pending: true,
                mode: FetchMode::FullGop,
                max_frames: 0,
                max_bytes: 0,
                ..
            })
        ));
    }

    #[test]
    fn scrub_cancellation_resets_decoder_without_flushing_stale_gop() {
        let mut state = new_state();
        seed_one_gop(&mut state, 0, 30, 1_000);
        state.current_decode_gop = Some(0);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 10_000,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert_eq!(state.current_decode_gop, None);
        assert!(state.flush_pending.is_none());
        assert!(matches!(
            next_action(&mut state),
            Some(Action::ResetDecoder)
        ));
    }

    #[test]
    fn scrub_cancellation_clears_obsolete_resume_cursor() {
        let mut state = new_state();
        state.intent = PlaybackIntent::Scrub;
        state.current_decode_gop = Some(1_000);
        state.last_fed_ts = Some(1_297);

        cancel_current_decode(&mut state, 1_000);

        assert_eq!(state.last_fed_ts, None);
        assert!(state.reset_pending);
    }

    #[test]
    fn scrub_retargets_cached_gop_instead_of_draining_retained_old_gop() {
        let mut state = new_state();
        seed_one_gop(&mut state, 1_000, 61, 3_000);
        seed_one_gop(&mut state, 4_000, 61, 6_000);
        state.current_decode_gop = Some(1_000);
        state.current_decode_last_fed_ts = Some(1_297);
        state.current_decode_next_frame_index = Some(10);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 4_000,
                scrubbing: true,
                playback_speed: 1.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::ResetDecoder)
        ));
        assert_eq!(state.current_decode_gop, None);
    }

    #[test]
    fn six_x_playback_keeps_more_than_one_second_of_decode_runway() {
        let mut state = new_state();
        state.playhead_ms = 10_000;
        state.playback_speed = 6.0;
        state.intent = PlaybackIntent::Normal { speed: 6.0 };
        seed_one_gop(&mut state, 11_000, 61, 13_000);
        state.decoded.insert(dummy_decoded(10_000, 10_000));
        state.decoded.insert(dummy_decoded(11_000, 10_000));
        state.last_fed_ts = Some(11_000);

        let action = next_action(&mut state);
        assert!(
            matches!(
                action,
                Some(Action::FeedRun {
                    gop_start_ms: 11_000,
                    ..
                })
            ),
            "6x playback should continue filling cached GOPs instead of idling with only ~1s of decoded lead; got {action:?}"
        );
    }

    #[test]
    fn accelerated_playback_drops_gop_that_cannot_catch_playhead() {
        let mut state = new_state();
        seed_one_gop(&mut state, 1_000, 61, 3_000);
        state.playhead_ms = 3_600;
        state.playback_speed = 4.0;
        state.intent = PlaybackIntent::Normal { speed: 4.0 };
        state.current_decode_gop = Some(1_000);
        state.current_decode_last_fed_ts = Some(1_500);
        state.current_decode_next_frame_index = Some(16);
        state.last_fed_ts = Some(1_500);

        assert!(matches!(
            next_action(&mut state),
            Some(Action::ResetDecoder)
        ));
        assert_eq!(state.current_decode_gop, None);
        assert!(state.last_fed_ts.is_none());
    }

    #[test]
    fn high_speed_scrub_drops_gop_that_cannot_catch_playhead() {
        let mut state = new_state();
        seed_one_gop(&mut state, 1_000, 61, 3_000);
        state.playhead_ms = 3_600;
        state.playback_speed = 12.0;
        state.intent = PlaybackIntent::Scrub;
        state.current_decode_gop = Some(1_000);
        state.current_decode_last_fed_ts = Some(1_500);
        state.current_decode_next_frame_index = Some(16);
        state.last_fed_ts = Some(1_500);

        assert!(matches!(
            next_action(&mut state),
            Some(Action::ResetDecoder)
        ));
        assert_eq!(state.current_decode_gop, None);
        assert!(state.last_fed_ts.is_none());
    }

    #[test]
    fn high_speed_scrub_decodes_cached_display_gop_before_predicting_ahead() {
        let mut state = new_state();
        seed_one_gop(&mut state, 10_500, 61, 12_550);
        state.playhead_ms = 12_400;
        state.playback_speed = 16.0;
        state.intent = PlaybackIntent::Scrub;

        assert!(matches!(
            next_action(&mut state),
            Some(Action::FeedRun {
                gop_start_ms: 10_500,
                ..
            })
        ));
    }

    #[test]
    fn seek_when_no_encoded_coverage() {
        let mut state = new_state();
        state.playhead_ms = 5_000;
        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                request_id: 1,
                target_ms: 5_000,
                ..
            })
        ));
        assert_eq!(state.stats.seeks_issued, 1);
    }

    #[test]
    fn feed_when_gop_present() {
        let mut state = new_state();
        state.playhead_ms = 0;
        seed_one_gop(&mut state, 0, 30, 1_000);
        let action = next_action(&mut state);
        let (gop_start_ms, _frame_index, ts_ms, frame_count) = expect_feed_run(action);
        assert_eq!(gop_start_ms, 0);
        assert_eq!(ts_ms, 0);
        assert!(frame_count > 1, "expected batch feed to submit a run");
        assert_eq!(state.current_decode_gop, Some(0));
    }

    #[test]
    fn feed_run_size_stays_bounded_for_decoder_responsiveness() {
        let mut state = new_state();
        state.playhead_ms = 1_500;
        seed_one_gop(&mut state, 0, 61, 2_000);

        let Some(Action::FeedRun { frames, .. }) = next_action(&mut state) else {
            panic!("expected FeedRun");
        };
        assert_eq!(
            frames.len(),
            state.config.feed_run_max_frames,
            "large GOP feeds must stay bounded so playhead changes can retarget between decode batches"
        );
    }

    #[test]
    fn duplicate_pts_frames_are_fed_by_index() {
        let mut state = new_state();
        state.playhead_ms = 0;
        state.encoded.add_chunk(
            vec![
                ef(0, true, 50),
                ef(33, false, 50),
                ef(33, false, 50),
                ef(66, false, 50),
            ],
            100,
        );

        let Some(Action::FeedRun {
            gop_start_ms,
            frames,
            ..
        }) = next_action(&mut state)
        else {
            panic!("expected FeedRun");
        };
        assert_eq!(gop_start_ms, 0);
        let indexes: Vec<(usize, i64)> = frames
            .iter()
            .map(|frame| (frame.frame_index, frame.ts_ms))
            .collect();
        assert_eq!(indexes, vec![(0, 0), (1, 33), (2, 33), (3, 66)]);
    }

    #[test]
    fn decoder_error_skips_failed_gop_after_reset() {
        let mut state = new_state();
        state.playhead_ms = 20;
        seed_one_gop(&mut state, 0, 4, 100);
        seed_one_gop(&mut state, 100, 4, 200);

        let (gop_start_ms, frame_index, ts_ms, _frame_count) =
            expect_feed_run(next_action(&mut state));
        assert_eq!((gop_start_ms, frame_index, ts_ms), (0, 0, 0));

        apply_event(&mut state, Event::DecoderError("bad reference".into()));

        assert!(state.encoded.gop_for_start(0).is_none());
        assert_eq!(state.known_gaps.get(&0), Some(&100));
        assert_eq!(state.current_decode_gop, None);
        assert!(state.flush_in_flight.is_none());
        assert!(matches!(
            next_action(&mut state),
            Some(Action::ResetDecoder)
        ));

        let (gop_start_ms, frame_index, ts_ms, _frame_count) =
            expect_feed_run(next_action(&mut state));
        assert_eq!((gop_start_ms, frame_index, ts_ms), (100, 0, 100));
    }

    #[test]
    fn duplicate_seek_target_returns_none() {
        let mut state = new_state();
        state.playhead_ms = 5_000;
        let _ = next_action(&mut state);
        assert_eq!(state.stats.seeks_issued, 1);
        let action = next_action(&mut state);
        assert!(action.is_none());
        assert_eq!(state.stats.seeks_issued, 1);
    }

    #[test]
    fn playhead_far_jump_resets_last_fed() {
        let mut state = new_state();
        state.last_fed_ts = Some(1_000);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 30_000,
                scrubbing: false,
                playback_speed: 1.0,
            },
        );
        assert!(state.last_fed_ts.is_none());
    }

    #[test]
    fn playhead_inside_gop_does_not_cancel() {
        let mut state = new_state();
        seed_one_gop(&mut state, 0, 30, 1_000);
        state.current_decode_gop = Some(0);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 100,
                scrubbing: false,
                playback_speed: 1.0,
            },
        );
        assert_eq!(state.current_decode_gop, Some(0));
        assert_eq!(state.stats.gop_cancellations, 0);
        assert!(state.flush_pending.is_none());
    }

    #[test]
    fn playhead_outside_gop_schedules_flush() {
        let mut state = new_state();
        seed_one_gop(&mut state, 0, 30, 1_000);
        state.current_decode_gop = Some(0);
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 10_000,
                scrubbing: false,
                playback_speed: 1.0,
            },
        );
        assert_eq!(state.current_decode_gop, None);
        assert_eq!(
            state.flush_pending.map(|pending| pending.gop_start_ms),
            Some(0)
        );
        // Next call surfaces the Flush.
        let action = next_action(&mut state);
        assert_eq!(expect_flush_gop(action), 0);
        assert_eq!(
            state.flush_in_flight.map(|pending| pending.gop_start_ms),
            Some(0)
        );
        // While in flight, no further work.
        assert!(next_action(&mut state).is_none());
    }

    #[test]
    fn shutdown_is_terminal() {
        let mut state = new_state();
        apply_event(&mut state, Event::Shutdown);
        assert!(state.shutting_down);
        assert!(matches!(next_action(&mut state), Some(Action::Shutdown)));
    }

    #[test]
    fn chunk_arrived_inserts_and_clears_matching_fetch() {
        let mut state = new_state();
        state.fetch_in_flight = Some(full_fetch(7, 0));
        apply_event(
            &mut state,
            chunk_arrived(
                Some(7),
                Some(0),
                vec![ef(0, true, 50), ef(33, false, 50)],
                200,
            ),
        );
        assert_eq!(state.encoded.gop_count(), 1);
        assert!(state.fetch_in_flight.is_none());
        assert!(state.repaint_pending);
    }

    #[test]
    fn stale_full_gop_chunk_is_cached_without_clearing_current_fetch() {
        let mut state = new_state();
        state.fetch_in_flight = Some(full_fetch(8, 1_000));
        apply_event(
            &mut state,
            chunk_arrived(
                Some(7),
                Some(0),
                vec![ef(0, true, 50), ef(33, false, 50)],
                200,
            ),
        );
        assert_eq!(state.fetch_in_flight, Some(full_fetch(8, 1_000)));
        assert_eq!(
            state.encoded.gop_count(),
            1,
            "stale full-GOP responses can still provide useful scrub coverage"
        );
    }

    #[test]
    fn stale_failed_chunk_does_not_clear_current_fetch() {
        let mut state = new_state();
        state.fetch_in_flight = Some(full_fetch(8, 1_000));
        apply_event(
            &mut state,
            Event::ChunkArrived {
                request_id: Some(7),
                requested_ms: Some(0),
                first_frame_ms: None,
                last_frame_ms: None,
                frames: Vec::new(),
                next_ms: 0,
                status: ChunkStatus::SegmentNotFound,
            },
        );
        assert_eq!(state.fetch_in_flight, Some(full_fetch(8, 1_000)));
        assert_eq!(state.encoded.gop_count(), 0);
        assert_eq!(state.stats.stale_chunks_dropped, 1);
    }

    #[test]
    fn moving_scrub_seek_is_replaceable_below_high_speed_threshold() {
        let mut state = new_state();
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 100,
                scrubbing: true,
                playback_speed: 2.0,
            },
        );

        assert!(matches!(
            next_action(&mut state),
            Some(Action::Seek {
                replace_pending: true,
                ..
            })
        ));
    }

    #[test]
    fn fetch_after_gop_boundary_uses_next_keyframe_not_gap_timestamp() {
        let mut state = new_state();
        state.playhead_ms = 0;
        seed_one_gop(&mut state, 0, 31, 1_023);
        for i in 0..31 {
            let ts = i * 33;
            state.decoded.insert(dummy_decoded(ts, 0));
        }
        state.last_fed_ts = Some(990);

        let action = next_action(&mut state);
        assert!(matches!(
            action,
            Some(Action::Seek {
                target_ms: 1_023,
                ..
            })
        ));
    }

    #[test]
    fn preview_keyframe_does_not_create_recording_gap_for_full_fetch() {
        let mut state = new_state();
        state.params = Some(StreamParameters {
            pixel_dimensions: (1_920, 1_080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
        });
        state.fetch_in_flight = Some(FetchInFlight {
            id: 7,
            target_ms: 10_000,
            mode: FetchMode::NearestKeyframePreview,
            replaceable: true,
        });
        apply_event(
            &mut state,
            chunk_arrived(Some(7), Some(10_000), vec![ef(10_000, true, 1_000)], 12_000),
        );
        apply_event(
            &mut state,
            Event::PlayheadChanged {
                t_ms: 10_500,
                scrubbing: false,
                playback_speed: 1.0,
            },
        );

        let Some(Action::Seek {
            target_ms, mode, ..
        }) = next_action(&mut state)
        else {
            panic!("expected full GOP fetch for target inside preview-only GOP");
        };
        assert_eq!(mode, FetchMode::FullGop);
        assert_eq!(
            target_ms, 10_500,
            "preview keyframe stubs must not skip the undecoded interval as a recording gap"
        );
    }

    #[test]
    fn gop_exhaustion_emits_flush_then_idles() {
        let mut state = new_state();
        seed_one_gop(&mut state, 0, 2, 1_000);
        // Pretend we already fed both frames.
        state.current_decode_gop = Some(0);
        state.current_decode_last_fed_ts = Some(33);
        state.current_decode_next_frame_index = Some(2);
        state.last_fed_ts = Some(33);
        let action = next_action(&mut state);
        assert_eq!(expect_flush_gop(action), 0);
        assert_eq!(
            state.flush_in_flight.map(|pending| pending.gop_start_ms),
            Some(0)
        );
        // No more work until DecoderFlushed lands.
        assert!(next_action(&mut state).is_none());
    }
}

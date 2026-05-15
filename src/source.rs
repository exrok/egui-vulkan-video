//! Public surface of the video background source. Spawns a [`runtime::Runtime`]
//! that drives the worker state machine and exposes the UI-facing
//! interface: `set_playhead`, `frame_at`, `stats`, `record_blit_lag`.
//!
//! All scheduling logic lives in [`crate::sm`]. All network I/O lives
//! in [`crate::io_thread`]. This file is the boundary between the UI
//! thread and those subsystems.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpu_video::VulkanDevice;

use crate::decoded::FrameLookup;
use crate::recorder::{LookupKind, TracedLookup};
use crate::runtime::{self, Runtime, SharedState};
use crate::sm;
use crate::transport::SharedVideoStreamFactory;

/// Keep this much decoded video ahead of the playhead.
pub const LEAD_MS: i64 = 3_000;
/// Drop decoded frames more than this far behind the playhead.
pub const KEEP_BEHIND_MS: i64 = 2_000;
/// Drop decoded frames more than this far ahead of the playhead.
pub const KEEP_AHEAD_MS: i64 = 4_000;
/// A frame is `Ready` if its ts is within this window of the playhead.
pub const FRESHNESS_WINDOW_MS: i64 = 50;
/// Scrub lookups must stay within one 30fps frame of the playhead to be
/// `Ready`. Older floor frames are classified as `Stale`; the UI may still
/// present them during motion while the worker chases the exact target.
pub const SCRUB_FRESHNESS_WINDOW_MS: i64 = 40;
/// Forward scrubs move the playhead by more than one frame per repaint. A
/// nearby decoded frame is preferable to freezing, but the window stays small
/// enough that duplicate-frame checks still catch stalled presentation.
pub const MOVING_SCRUB_FRESHNESS_WINDOW_MS: i64 = 120;
/// High-speed drag scrubs prioritize motion over exact frame accuracy; showing
/// a nearby decoded frame is better than freezing while the exact GOP catches
/// up.
pub const FAST_SCRUB_FRESHNESS_WINDOW_MS: i64 = 2_000;
/// Repaint-only scrub updates often repeat the exact same playhead a few
/// milliseconds after a large drag step. Do not let those immediately reset
/// the worker's measured scrub speed back to 1x.
const SCRUB_SPEED_HOLD: Duration = Duration::from_millis(100);
/// A frame older than [`FRESHNESS_WINDOW_MS`] but younger than this is
/// classified `Stale`.
pub const HOLD_MS: i64 = 1_000;
/// Upper bound for motion-only stale presentation. Fast playback and direct
/// manipulation can outrun WAN fetch/decode latency by many seconds; keeping
/// these frames presentable avoids a frozen panel while the exact target GOP is
/// still the worker's highest priority.
pub const MOTION_HOLD_MS: i64 = 20_000;
/// Abandon a mid-flight GOP decode if the playhead has moved this far
/// outside the GOP's `[start_ms, end_ms]`.
pub const LATE_DROP_MS: i64 = 500;
/// Encoded-byte cache budget.
pub const ENCODED_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Network read timeout for the inner I/O thread.
///
/// The I/O thread owns both socket reads and queued seek writes. While it is
/// blocked in `read_message`, a newly queued seek cannot go onto the wire until
/// the read timeout fires. Keep this close to one display frame so timeline
/// seeks feel immediate even when the server is otherwise idle.
pub const READ_TIMEOUT_MS: u64 = 16;

/// Inclusive lower bounds of each bucket in `lag_hist`, in ms.
pub const LAG_BUCKET_BOUNDS_MS: [u32; 11] = [0, 17, 34, 50, 67, 100, 200, 500, 1000, 2000, 5000];

fn lookup_hold_ms(state: &sm::WorkerState) -> i64 {
    if state.scrubbing
        && (state.playback_speed >= state.config.high_speed_threshold
            || state.last_playhead_delta_ms.abs() >= state.config.scrub_yield_jump_ms)
    {
        return MOTION_HOLD_MS;
    }
    if state.scrubbing && state.last_playhead_delta_ms < 0 {
        return HOLD_MS.max(KEEP_BEHIND_MS);
    }
    if state.playback_speed <= 1.0 {
        return HOLD_MS;
    }
    (((HOLD_MS as f32) * state.playback_speed).round() as i64).clamp(HOLD_MS, MOTION_HOLD_MS)
}

fn lookup_freshness_window_ms(state: &sm::WorkerState) -> i64 {
    if state.scrubbing && state.playback_speed >= state.config.high_speed_threshold {
        FAST_SCRUB_FRESHNESS_WINDOW_MS
    } else if state.scrubbing && state.playback_speed > 1.0 {
        MOVING_SCRUB_FRESHNESS_WINDOW_MS
    } else if state.scrubbing || state.playback_speed >= state.config.high_speed_threshold {
        SCRUB_FRESHNESS_WINDOW_MS
    } else {
        FRESHNESS_WINDOW_MS
    }
}

fn lag_bucket(lag_ms: u32) -> usize {
    LAG_BUCKET_BOUNDS_MS
        .partition_point(|&b| b <= lag_ms)
        .saturating_sub(1)
}

/// Clonable stream parameters for the UI status bar.
#[derive(Debug, Clone)]
pub struct StreamParameters {
    pub pixel_dimensions: (u32, u32),
    pub codec: String,
    pub frame_rate: Option<(u32, u32)>,
}

impl From<&sm::StreamParameters> for StreamParameters {
    fn from(value: &sm::StreamParameters) -> Self {
        Self {
            pixel_dimensions: value.pixel_dimensions,
            codec: value.codec.clone(),
            frame_rate: value.frame_rate,
        }
    }
}

/// Counters surfaced to the UI. The pure worker counters live inside the
/// state machine; the UI lag histogram is updated by the UI thread.
#[derive(Debug, Clone, Default)]
pub struct VgsStats {
    pub seeks_issued: u64,
    pub preview_seeks_issued: u64,
    pub stale_chunks_dropped: u64,
    pub cache_decodes: u64,
    pub encoded_bytes: usize,
    pub decoded_frames: usize,
    pub decoded_bytes: usize,
    pub presentation_frames: usize,
    pub stale_epoch_frames_dropped: u64,
    pub dependency_frames_dropped: u64,
    pub pooled_texture_allocations: u64,
    pub pooled_texture_reuses: u64,
    pub pooled_texture_overflow_allocations: u64,
    pub pooled_texture_copy_fallback_frames: u64,
    pub pooled_texture_direct_dst_frames: u64,
    pub pooled_texture_reuse_waits: u64,
    pub last_lag_ms: u32,
    pub lag_hist: [u32; 11],
    pub blits_total: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentStatus {
    Ready,
    CatchingExactTarget,
    Buffering,
}

pub struct FrameAt {
    pub frame: FrameLookup,
    pub requested_playhead_ms: i64,
    pub exact_target_frame_ts_ms: Option<i64>,
    pub displayed_frame_ts_ms: Option<i64>,
    pub present_status: PresentStatus,
    pub buffer_len: usize,
    pub params: Option<StreamParameters>,
    pub error: Option<String>,
}

/// UI handle to the background video runtime.
pub struct VideoSource {
    shared: Arc<SharedState>,
    runtime: Runtime,
    last_playhead_sent: Mutex<Option<PlayheadSample>>,
}

struct PlayheadSample {
    t_ms: i64,
    scrubbing: bool,
    speed_key: u32,
    instant: Instant,
}

fn coalesced_playhead_sample(
    last: Option<&PlayheadSample>,
    t_ms: i64,
    scrubbing: bool,
    playback_speed: f32,
    now: Instant,
) -> Option<(PlayheadSample, f32)> {
    if scrubbing
        && let Some(prev) = last
        && prev.scrubbing
        && prev.t_ms == t_ms
        && now.saturating_duration_since(prev.instant) < SCRUB_SPEED_HOLD
    {
        return None;
    }

    let mut effective_speed = playback_speed.max(0.0);
    if let Some(prev) = last {
        let wall_ms = now.saturating_duration_since(prev.instant).as_secs_f32() * 1_000.0;
        let video_ms = (t_ms - prev.t_ms).abs() as f32;
        if wall_ms >= 1.0 && video_ms > 0.0 {
            effective_speed = effective_speed.max(video_ms / wall_ms);
        }
    }
    let speed_key = (effective_speed * 100.0).round() as u32;
    if last.as_ref().is_some_and(|prev| {
        prev.t_ms == t_ms && prev.scrubbing == scrubbing && prev.speed_key == speed_key
    }) {
        return None;
    }
    Some((
        PlayheadSample {
            t_ms,
            scrubbing,
            speed_key,
            instant: now,
        },
        effective_speed,
    ))
}

impl VideoSource {
    pub fn new(
        stream_factory: SharedVideoStreamFactory,
        start_ms: i64,
        vulkan_device: Arc<VulkanDevice>,
        egui_ctx: egui::Context,
    ) -> Self {
        let shared = runtime::new_shared(start_ms, ENCODED_CACHE_BYTES, egui_ctx);
        let runtime = Runtime::spawn(stream_factory, vulkan_device, Arc::clone(&shared));
        Self {
            shared,
            runtime,
            last_playhead_sent: Mutex::new(None),
        }
    }

    /// UI announces the current playhead.
    pub fn set_playhead(&self, t_utc_ms: i64, scrubbing: bool, playback_speed: f32) {
        let mut last = self.last_playhead_sent.lock().unwrap();
        let now = Instant::now();
        let Some((next, effective_speed)) =
            coalesced_playhead_sample(last.as_ref(), t_utc_ms, scrubbing, playback_speed, now)
        else {
            return;
        };
        *last = Some(next);
        drop(last);
        self.runtime.send(sm::Event::PlayheadChanged {
            t_ms: t_utc_ms,
            scrubbing,
            playback_speed: effective_speed,
        });
    }

    /// Snapshot of the worker's counters plus UI-side lag.
    pub fn stats(&self) -> VgsStats {
        let state = self.shared.state.lock().unwrap();
        let blit = self.shared.blit_stats.lock().unwrap();
        VgsStats {
            seeks_issued: state.stats.seeks_issued,
            preview_seeks_issued: state.stats.preview_seeks_issued,
            stale_chunks_dropped: state.stats.stale_chunks_dropped,
            cache_decodes: state.stats.cache_decodes,
            encoded_bytes: state.encoded.bytes_used(),
            decoded_frames: state.decoded.len(),
            decoded_bytes: state.decoded.bytes_used(),
            presentation_frames: state.presentation.len(),
            stale_epoch_frames_dropped: state.stats.stale_epoch_frames_dropped,
            dependency_frames_dropped: state.stats.dependency_frames_dropped,
            pooled_texture_allocations: state.stats.pooled_texture_allocations,
            pooled_texture_reuses: state.stats.pooled_texture_reuses,
            pooled_texture_overflow_allocations: state.stats.pooled_texture_overflow_allocations,
            pooled_texture_copy_fallback_frames: state.stats.pooled_texture_copy_fallback_frames,
            pooled_texture_direct_dst_frames: state.stats.pooled_texture_direct_dst_frames,
            pooled_texture_reuse_waits: state.stats.pooled_texture_reuse_waits,
            last_lag_ms: blit.last_lag_ms,
            lag_hist: blit.lag_hist,
            blits_total: blit.blits_total,
        }
    }

    /// Called by the UI right after a successful `Ready` blit.
    pub fn record_blit_lag(&self, lag_ms: u32) {
        let mut blit = self.shared.blit_stats.lock().unwrap();
        blit.last_lag_ms = lag_ms;
        blit.blits_total = blit.blits_total.saturating_add(1);
        let bucket = lag_bucket(lag_ms);
        if let Some(slot) = blit.lag_hist.get_mut(bucket) {
            *slot = slot.saturating_add(1);
        }
    }

    /// Classified lookup of the floor frame for `t_utc_ms`, plus a snapshot
    /// of the buffer depth and any error / codec parameters the UI shows.
    ///
    /// During normal and slow scrubs, require the floor decoded frame to stay
    /// within one display frame of the playhead. During trace-speed drag
    /// scrubs, prefer a nearby floor frame over freezing while the exact GOP
    /// catches up.
    pub fn frame_at(&self, t_utc_ms: i64) -> FrameAt {
        let mut state = self.shared.state.lock().unwrap();
        let window = lookup_freshness_window_ms(&state);
        let hold_ms = lookup_hold_ms(&state);
        let exact_target_frame_ts_ms = state
            .encoded
            .floor_frame_at_or_before(t_utc_ms)
            .map(|(_, ts)| ts);
        let frame = lookup_presentable_frame(&mut state, t_utc_ms, window, hold_ms);
        let displayed_frame_ts_ms = lookup_ts_ms(&frame);
        let present_status =
            classify_present_status(&frame, exact_target_frame_ts_ms, displayed_frame_ts_ms);
        let buffer_len = state.decoded.len();
        let params = state.params.as_ref().map(StreamParameters::from);
        drop(state);
        let error = self.shared.error.lock().unwrap().clone();
        if let Some(r) = self.shared.recorder.as_ref() {
            r.record_lookup(traced_lookup(t_utc_ms, &frame, buffer_len));
        }
        FrameAt {
            frame,
            requested_playhead_ms: t_utc_ms,
            exact_target_frame_ts_ms,
            displayed_frame_ts_ms,
            present_status,
            buffer_len,
            params,
            error,
        }
    }
}

pub(crate) fn lookup_presentable_frame(
    state: &mut sm::WorkerState,
    t_utc_ms: i64,
    window: i64,
    hold_ms: i64,
) -> FrameLookup {
    let epoch = state.epoch;
    let scrubbing = state.scrubbing;
    let queued = state
        .presentation
        .lookup(t_utc_ms, epoch, scrubbing, window, hold_ms);
    let cached = state
        .decoded
        .lookup_for_epoch(t_utc_ms, epoch, window, hold_ms);
    best_floor_lookup(t_utc_ms, queued, cached)
}

fn best_floor_lookup(t_utc_ms: i64, queued: FrameLookup, cached: FrameLookup) -> FrameLookup {
    match (&queued, &cached) {
        (FrameLookup::Ready { .. }, FrameLookup::Ready { .. }) => {
            if lookup_distance_ms(t_utc_ms, &cached) <= lookup_distance_ms(t_utc_ms, &queued) {
                cached
            } else {
                queued
            }
        }
        (FrameLookup::Ready { .. }, _) => queued,
        (_, FrameLookup::Ready { .. }) => cached,
        (FrameLookup::Buffering, FrameLookup::Stale { .. })
        | (FrameLookup::Stale { .. }, FrameLookup::Stale { .. }) => {
            if lookup_distance_ms(t_utc_ms, &cached) <= lookup_distance_ms(t_utc_ms, &queued) {
                cached
            } else {
                queued
            }
        }
        (FrameLookup::Stale { .. }, FrameLookup::Buffering) => queued,
        _ => queued,
    }
}

fn lookup_distance_ms(t_utc_ms: i64, lookup: &FrameLookup) -> i64 {
    match lookup {
        FrameLookup::Ready { ts_ms, .. } | FrameLookup::Stale { ts_ms, .. } => {
            t_utc_ms.saturating_sub(*ts_ms).abs()
        }
        FrameLookup::Buffering => i64::MAX,
    }
}

fn lookup_ts_ms(lookup: &FrameLookup) -> Option<i64> {
    match lookup {
        FrameLookup::Ready { ts_ms, .. } | FrameLookup::Stale { ts_ms, .. } => Some(*ts_ms),
        FrameLookup::Buffering => None,
    }
}

fn classify_present_status(
    frame: &FrameLookup,
    exact_target_frame_ts_ms: Option<i64>,
    displayed_frame_ts_ms: Option<i64>,
) -> PresentStatus {
    match frame {
        FrameLookup::Buffering => PresentStatus::Buffering,
        FrameLookup::Stale { .. } => PresentStatus::CatchingExactTarget,
        FrameLookup::Ready { .. } => {
            if exact_target_frame_ts_ms.is_some()
                && exact_target_frame_ts_ms == displayed_frame_ts_ms
            {
                PresentStatus::Ready
            } else {
                PresentStatus::CatchingExactTarget
            }
        }
    }
}

impl Drop for VideoSource {
    fn drop(&mut self) {
        // Mark shutting_down so any in-flight `step` short-circuits, then
        // let `Runtime::drop` join the runtime thread (which sends
        // Event::Shutdown and unblocks the loop).
        self.shared.state.lock().unwrap().shutting_down = true;
        self.runtime.send(sm::Event::Shutdown);
    }
}

fn traced_lookup(t_ms: i64, frame: &FrameLookup, buffer_len: usize) -> TracedLookup {
    let (kind, ts_ms, age_ms) = match frame {
        FrameLookup::Ready { ts_ms, .. } => (LookupKind::Ready, Some(*ts_ms), Some(t_ms - ts_ms)),
        FrameLookup::Stale { ts_ms, age_ms, .. } => {
            (LookupKind::Stale, Some(*ts_ms), Some(*age_ms))
        }
        FrameLookup::Buffering => (LookupKind::Buffering, None, None),
    };
    TracedLookup {
        t_ms,
        kind,
        ts_ms,
        age_ms,
        buffer_len,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoded::CachedDecodedFrame;
    use crate::decoder::DecodedFrame;
    use crate::payload::TestPayload;

    fn sample(t_ms: i64, scrubbing: bool, speed: f32, instant: Instant) -> PlayheadSample {
        PlayheadSample {
            t_ms,
            scrubbing,
            speed_key: (speed * 100.0).round() as u32,
            instant,
        }
    }

    fn decoded(ts_ms: i64, frame_id: u64, epoch: u64) -> CachedDecodedFrame {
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
    fn decoded_cache_fallback_prevents_presentation_queue_freeze() {
        let mut config = sm::Config::defaults();
        config.presentation_queue_frames = 4;
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, config);
        for (idx, ts) in [1_000i64, 1_070, 1_098, 1_132, 1_170]
            .into_iter()
            .enumerate()
        {
            let frame = decoded(ts, idx as u64 + 1, state.epoch);
            state
                .decoded
                .insert(decoded(ts, idx as u64 + 1, state.epoch));
            state.presentation.insert(&frame);
        }

        assert!(matches!(
            state
                .presentation
                .lookup(1_000, state.epoch, false, 50, HOLD_MS),
            FrameLookup::Buffering
        ));
        match lookup_presentable_frame(&mut state, 1_000, 50, HOLD_MS) {
            FrameLookup::Ready { ts_ms, .. } => assert_eq!(ts_ms, 1_000),
            _ => panic!("expected decoded-cache Ready fallback"),
        }
    }

    #[test]
    fn scrub_uses_floor_ready_frame_across_queue_and_cache() {
        let mut config = sm::Config::defaults();
        config.presentation_queue_frames = 4;
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 2_178, config);
        state.scrubbing = true;
        state.playback_speed = 4.0;

        let cached = decoded(2_178, 1, state.epoch);
        let queued = decoded(2_277, 2, state.epoch);
        state.decoded.insert(cached);
        state.presentation.insert(&queued);

        match lookup_presentable_frame(&mut state, 2_178, MOVING_SCRUB_FRESHNESS_WINDOW_MS, HOLD_MS)
        {
            FrameLookup::Ready { ts_ms, .. } => assert_eq!(ts_ms, 2_178),
            _ => panic!("expected floor Ready frame"),
        }
    }

    #[test]
    fn repeated_scrub_timestamp_within_hold_is_coalesced() {
        let start = Instant::now();
        let previous = sample(1_000, true, 30.0, start);

        let next = coalesced_playhead_sample(
            Some(&previous),
            1_000,
            true,
            1.0,
            start + Duration::from_millis(6),
        );

        assert!(
            next.is_none(),
            "same-timestamp repaint should not downgrade an active fast scrub to 1x"
        );
    }

    #[test]
    fn repeated_scrub_timestamp_after_hold_can_update_speed() {
        let start = Instant::now();
        let previous = sample(1_000, true, 30.0, start);

        let next = coalesced_playhead_sample(
            Some(&previous),
            1_000,
            true,
            1.0,
            start + SCRUB_SPEED_HOLD + Duration::from_millis(1),
        );

        let (_, effective_speed) = next.expect("same timestamp after hold should be emitted");
        assert_eq!(effective_speed, 1.0);
    }

    #[test]
    fn normal_playback_uses_measured_speed_when_playhead_moves_faster_than_reported() {
        let start = Instant::now();
        let previous = sample(1_000, false, 4.0, start);

        let next = coalesced_playhead_sample(
            Some(&previous),
            1_125,
            false,
            4.0,
            start + Duration::from_millis(16),
        );

        let (_, effective_speed) = next.expect("advanced playhead sample should be emitted");
        assert!(
            effective_speed > 7.0,
            "effective speed should reflect the observed playhead delta, got {effective_speed}"
        );
    }

    #[test]
    fn accelerated_playback_uses_longer_hold_window() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.playback_speed = 4.0;
        assert!(
            lookup_hold_ms(&state) > HOLD_MS,
            "4x playback should classify lagging decoded frames as stale instead of buffering"
        );
    }

    #[test]
    fn moving_playhead_uses_longer_hold_window() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.playback_speed = 4.0;
        assert!(
            lookup_hold_ms(&state) > HOLD_MS,
            "moving playheads should classify lagging decoded frames as stale instead of buffering"
        );
    }

    #[test]
    fn reverse_scrub_uses_longer_hold_window() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.scrubbing = true;
        state.last_playhead_delta_ms = -100;
        assert_eq!(lookup_hold_ms(&state), KEEP_BEHIND_MS);
    }

    #[test]
    fn high_speed_scrub_uses_motion_hold_window() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.scrubbing = true;
        state.playback_speed = 24.0;
        assert_eq!(lookup_hold_ms(&state), MOTION_HOLD_MS);
    }

    #[test]
    fn large_scrub_delta_uses_motion_hold_window_even_at_low_reported_speed() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.scrubbing = true;
        state.playback_speed = 1.0;
        state.last_playhead_delta_ms = state.config.scrub_yield_jump_ms;
        assert_eq!(lookup_hold_ms(&state), MOTION_HOLD_MS);
    }

    #[test]
    fn moving_scrub_uses_wider_ready_window_than_single_step_scrub() {
        let mut state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        state.scrubbing = true;
        state.playback_speed = 4.0;
        assert_eq!(
            lookup_freshness_window_ms(&state),
            MOVING_SCRUB_FRESHNESS_WINDOW_MS
        );

        state.playback_speed = 1.0;
        assert_eq!(
            lookup_freshness_window_ms(&state),
            SCRUB_FRESHNESS_WINDOW_MS
        );
    }

    #[test]
    fn one_x_playhead_keeps_strict_hold_window() {
        let state = sm::WorkerState::new(64 * 1024 * 1024, 1_000, sm::Config::defaults());
        assert_eq!(lookup_hold_ms(&state), HOLD_MS);
    }
}

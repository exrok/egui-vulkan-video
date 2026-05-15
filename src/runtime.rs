//! Production glue between the worker state machine and the real
//! `VideoDecoder` / caller-supplied stream / egui context.
//!
//! Loop shape:
//!   1. Wait for one inbound [`sm::Event`] on the channel (with a
//!      configurable park timeout so we can re-plan on idle).
//!   2. Lock the shared [`sm::WorkerState`], call [`sm::step`], collect
//!      the commands, drop the lock.
//!   3. Apply each command to the world: real decoder, real network,
//!      egui repaint. Decoder output is fed back as a new event.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use gpu_video::VulkanDevice;

use crate::decoder::{DecoderConfig, VideoDecoder};
use crate::io_thread::IoThread;
use crate::recorder::{Recorder, traced_decode, traced_decode_failure, traced_seek_io};
use crate::sm;
use crate::transport::SharedVideoStreamFactory;

/// State shared between the runtime thread and the UI.
pub struct SharedState {
    /// The full state machine. Worker locks for `step`; UI locks for
    /// `frame_at` and `stats` reads.
    pub state: Mutex<sm::WorkerState>,
    /// Last reported error, surfaced to the UI status line.
    pub error: Mutex<Option<String>>,
    /// UI-side blit-lag histogram. Maintained by [`record_blit_lag`].
    pub blit_stats: Mutex<BlitStats>,
    /// egui context for `request_repaint` from the runtime thread.
    pub egui_ctx: egui::Context,
    /// Optional event-stream recorder. Set via `VGS_TRACE_PATH` env var
    /// at startup. `None` means no trace is being written.
    pub recorder: Option<Arc<Recorder>>,
}

#[derive(Debug, Clone, Default)]
pub struct BlitStats {
    pub last_lag_ms: u32,
    pub lag_hist: [u32; 11],
    pub blits_total: u64,
}

/// Construct a fresh shared state with the configured starting playhead.
pub fn new_shared(
    start_playhead_ms: i64,
    encoded_budget_bytes: usize,
    egui_ctx: egui::Context,
) -> Arc<SharedState> {
    let state = sm::WorkerState::new(
        encoded_budget_bytes,
        start_playhead_ms,
        sm::Config::defaults(),
    );
    Arc::new(SharedState {
        state: Mutex::new(state),
        error: Mutex::new(None),
        blit_stats: Mutex::new(BlitStats::default()),
        egui_ctx,
        recorder: Recorder::from_env().map(Arc::new),
    })
}

/// Inbox sender plus the runtime thread handle. Dropping it triggers a
/// clean shutdown.
pub struct Runtime {
    inbox_tx: Sender<sm::Event>,
    handle: Option<JoinHandle<()>>,
}

impl Runtime {
    /// Spawn the runtime thread. It manages its own I/O thread and
    /// reconnects on network errors.
    pub fn spawn(
        stream_factory: SharedVideoStreamFactory,
        vulkan_device: Arc<VulkanDevice>,
        shared: Arc<SharedState>,
    ) -> Self {
        let (inbox_tx, inbox_rx) = mpsc::channel::<sm::Event>();
        let inbox_tx_for_thread = inbox_tx.clone();
        let handle = std::thread::Builder::new()
            .name("egui-video-rt".to_owned())
            .spawn(move || {
                run_outer(
                    stream_factory,
                    vulkan_device,
                    shared,
                    inbox_rx,
                    inbox_tx_for_thread,
                );
            })
            .expect("spawn vgs runtime thread");
        Self {
            inbox_tx,
            handle: Some(handle),
        }
    }

    /// Push an event onto the runtime inbox. Used by `VideoSource` for
    /// UI-driven events (`PlayheadChanged`, `Shutdown`).
    pub fn send(&self, event: sm::Event) {
        let _ = self.inbox_tx.send(event);
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.inbox_tx.send(sm::Event::Shutdown);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_outer(
    stream_factory: SharedVideoStreamFactory,
    vulkan_device: Arc<VulkanDevice>,
    shared: Arc<SharedState>,
    inbox_rx: Receiver<sm::Event>,
    inbox_tx: Sender<sm::Event>,
) {
    let mut next_start = {
        let state = shared.state.lock().unwrap();
        state.playhead_ms
    };
    loop {
        {
            let mut state = shared.state.lock().unwrap();
            if state.shutting_down {
                return;
            }
            state.reset_stream();
        }
        match run_session(
            Arc::clone(&stream_factory),
            next_start,
            &vulkan_device,
            &shared,
            &inbox_rx,
            &inbox_tx,
        ) {
            SessionEnd::Shutdown => return,
            SessionEnd::Error(msg) => {
                *shared.error.lock().unwrap() = Some(msg);
                shared.egui_ctx.request_repaint();
                if drain_for_shutdown(&inbox_rx, Duration::from_secs(2)) {
                    return;
                }
                next_start = shared.state.lock().unwrap().playhead_ms;
            }
        }
    }
}

enum SessionEnd {
    Shutdown,
    Error(String),
}

fn run_session(
    stream_factory: SharedVideoStreamFactory,
    start_ms: i64,
    vulkan_device: &Arc<VulkanDevice>,
    shared: &Arc<SharedState>,
    inbox_rx: &Receiver<sm::Event>,
    inbox_tx: &Sender<sm::Event>,
) -> SessionEnd {
    *shared.error.lock().unwrap() = None;
    let io = match IoThread::spawn(
        stream_factory,
        start_ms,
        inbox_tx.clone(),
        shared.recorder.clone(),
    ) {
        Ok(io) => io,
        Err(err) => return SessionEnd::Error(err),
    };
    let mut decoder: Option<VideoDecoder> = None;
    let mut last_pending_config: Option<DecoderConfig> = None;
    let park_ms: u64 = sm::Config::defaults().park_idle_ms;
    loop {
        let event = match inbox_rx.recv_timeout(Duration::from_millis(park_ms)) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => {
                match drain(
                    &mut decoder,
                    &mut last_pending_config,
                    vulkan_device,
                    &io,
                    shared,
                    inbox_rx,
                    inbox_tx,
                ) {
                    Ok(()) => continue,
                    Err(end) => return end,
                }
            }
            Err(RecvTimeoutError::Disconnected) => return SessionEnd::Shutdown,
        };
        let events = coalesced_inbox_events(event, inbox_rx);
        {
            let mut state = shared.state.lock().unwrap();
            for event in events {
                record_and_apply(&mut state, shared, event);
            }
        }
        match drain(
            &mut decoder,
            &mut last_pending_config,
            vulkan_device,
            &io,
            shared,
            inbox_rx,
            inbox_tx,
        ) {
            Ok(()) => {}
            Err(end) => return end,
        }
    }
}

fn coalesced_inbox_events(first: sm::Event, inbox_rx: &Receiver<sm::Event>) -> Vec<sm::Event> {
    let mut latest_playhead: Option<sm::Event> = None;
    let mut events: Vec<sm::Event> = Vec::new();
    let mut saw_shutdown = false;
    absorb_inbox_event(first, &mut latest_playhead, &mut events, &mut saw_shutdown);
    loop {
        match inbox_rx.try_recv() {
            Ok(event) => {
                absorb_inbox_event(event, &mut latest_playhead, &mut events, &mut saw_shutdown);
            }
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                saw_shutdown = true;
                break;
            }
        }
    }
    if saw_shutdown {
        return vec![sm::Event::Shutdown];
    }
    let mut out = Vec::with_capacity(events.len() + usize::from(latest_playhead.is_some()));
    if let Some(event) = latest_playhead {
        out.push(event);
    }
    out.extend(events);
    out
}

fn absorb_inbox_event(
    event: sm::Event,
    latest_playhead: &mut Option<sm::Event>,
    events: &mut Vec<sm::Event>,
    saw_shutdown: &mut bool,
) {
    match event {
        sm::Event::PlayheadChanged { .. } => {
            *latest_playhead = Some(event);
        }
        sm::Event::Shutdown => {
            *saw_shutdown = true;
        }
        other => events.push(other),
    }
}

fn consume_side_effects(state: &mut sm::WorkerState, shared: &Arc<SharedState>) {
    if state.take_repaint() {
        shared.egui_ctx.request_repaint();
    }
    if let Some(err) = state.take_error() {
        *shared.error.lock().unwrap() = Some(err);
        shared.egui_ctx.request_repaint();
    }
}

fn record_and_apply(state: &mut sm::WorkerState, shared: &Arc<SharedState>, event: sm::Event) {
    let clears_error = event_clears_error(&event);
    if let Some(r) = shared.recorder.as_ref() {
        r.record_event(&event);
    }
    sm::apply_event(state, event);
    if clears_error {
        clear_error(shared);
    }
    consume_side_effects(state, shared);
}

fn event_clears_error(event: &sm::Event) -> bool {
    matches!(
        event,
        sm::Event::DecoderOutput { .. } | sm::Event::DecoderFlushed { .. }
    )
}

fn clear_error(shared: &Arc<SharedState>) {
    let mut error = shared.error.lock().unwrap();
    if error.take().is_some() {
        shared.egui_ctx.request_repaint();
    }
}

fn drain(
    decoder: &mut Option<VideoDecoder>,
    last_pending_config: &mut Option<DecoderConfig>,
    vulkan_device: &Arc<VulkanDevice>,
    io: &IoThread,
    shared: &Arc<SharedState>,
    inbox_rx: &Receiver<sm::Event>,
    inbox_tx: &Sender<sm::Event>,
) -> Result<(), SessionEnd> {
    loop {
        apply_pending_events(shared, inbox_rx)?;
        let action = {
            let mut state = shared.state.lock().unwrap();
            consume_side_effects(&mut state, shared);
            sm::next_action(&mut state)
        };
        let Some(action) = action else { return Ok(()) };
        if let Some(r) = shared.recorder.as_ref() {
            r.record_action(&action);
        }
        match apply(
            action,
            decoder,
            last_pending_config,
            vulkan_device,
            io,
            shared,
            inbox_tx,
        ) {
            ApplyOutcome::Continue => {}
            ApplyOutcome::Shutdown => return Err(SessionEnd::Shutdown),
            ApplyOutcome::SessionError(msg) => return Err(SessionEnd::Error(msg)),
        }
    }
}

fn apply_pending_events(
    shared: &Arc<SharedState>,
    inbox_rx: &Receiver<sm::Event>,
) -> Result<(), SessionEnd> {
    let first = match inbox_rx.try_recv() {
        Ok(event) => event,
        Err(TryRecvError::Empty) => return Ok(()),
        Err(TryRecvError::Disconnected) => return Err(SessionEnd::Shutdown),
    };
    let events = coalesced_inbox_events(first, inbox_rx);
    let mut state = shared.state.lock().unwrap();
    for event in events {
        record_and_apply(&mut state, shared, event);
    }
    Ok(())
}

enum ApplyOutcome {
    Continue,
    Shutdown,
    SessionError(String),
}

fn apply(
    action: sm::Action,
    decoder: &mut Option<VideoDecoder>,
    last_pending_config: &mut Option<DecoderConfig>,
    vulkan_device: &Arc<VulkanDevice>,
    io: &IoThread,
    shared: &Arc<SharedState>,
    inbox_tx: &Sender<sm::Event>,
) -> ApplyOutcome {
    match action {
        sm::Action::Seek {
            request_id,
            target_ms,
            mode,
            replace_pending,
            max_frames,
            max_bytes,
        } => {
            if let Some(r) = shared.recorder.as_ref() {
                r.record_seek_queued(traced_seek_io(
                    request_id,
                    target_ms,
                    mode,
                    replace_pending,
                    max_frames,
                    max_bytes,
                ));
            }
            io.request_seek(
                request_id,
                target_ms,
                mode,
                replace_pending,
                max_frames,
                max_bytes,
            );
            ApplyOutcome::Continue
        }
        sm::Action::FeedRun {
            gop_start_ms,
            start_frame_index: _,
            epoch,
            materialize_after_ms,
            frames,
        } => {
            let Some(dec) = decoder.as_mut() else {
                return ApplyOutcome::SessionError("decoder uninitialised before feed run".into());
            };
            {
                let mut state = shared.state.lock().unwrap();
                sm::note_feed_run(&mut state, gop_start_ms, &frames);
            }
            let first_ts = frames.first().map(|frame| frame.ts_ms);
            if let Some(r) = shared.recorder.as_ref() {
                r.record_decode_start(traced_decode(
                    gop_start_ms,
                    first_ts,
                    frames.len(),
                    0,
                    "feed_run",
                ));
            }
            let started = std::time::Instant::now();
            let event = match dec.decode_many(
                frames
                    .iter()
                    .map(|frame| (frame.ts_ms, frame.data.as_slice())),
            ) {
                Ok(frames) => {
                    let frame_count = frames.len();
                    if let Some(r) = shared.recorder.as_ref() {
                        r.record_decode_output(traced_decode(
                            gop_start_ms,
                            first_ts,
                            frame_count,
                            started.elapsed().as_millis() as i64,
                            "feed_run",
                        ));
                    }
                    sm::Event::DecoderOutput {
                        gop_start_ms,
                        epoch,
                        materialize_after_ms,
                        frames,
                    }
                }
                Err(err) => {
                    let msg = format!("decode: {err}");
                    if let Some(r) = shared.recorder.as_ref() {
                        r.record_decode_failure(traced_decode_failure(
                            gop_start_ms,
                            first_ts,
                            started.elapsed().as_millis() as i64,
                            "feed_run",
                            msg.clone(),
                        ));
                    }
                    sm::Event::DecoderError(msg)
                }
            };
            let pool_stats = dec.output_pool_stats();
            {
                let mut state = shared.state.lock().unwrap();
                record_pool_stats(&mut state, pool_stats);
                record_and_apply(&mut state, shared, event);
            }
            ApplyOutcome::Continue
        }
        sm::Action::Flush { pending } => {
            let Some(dec) = decoder.as_mut() else {
                return ApplyOutcome::Continue;
            };
            let gop_start_ms = pending.gop_start_ms;
            if let Some(r) = shared.recorder.as_ref() {
                r.record_decode_start(traced_decode(gop_start_ms, None, 0, 0, "flush"));
            }
            let started = std::time::Instant::now();
            let event = match dec.flush() {
                Ok(frames) => {
                    let frame_count = frames.len();
                    if let Some(r) = shared.recorder.as_ref() {
                        r.record_decode_output(traced_decode(
                            gop_start_ms,
                            None,
                            frame_count,
                            started.elapsed().as_millis() as i64,
                            "flush",
                        ));
                    }
                    sm::Event::DecoderFlushed {
                        gop_start_ms,
                        epoch: pending.epoch,
                        materialize_after_ms: pending.materialize_after_ms,
                        frames,
                    }
                }
                Err(err) => {
                    let msg = format!("flush: {err}");
                    if let Some(r) = shared.recorder.as_ref() {
                        r.record_decode_failure(traced_decode_failure(
                            gop_start_ms,
                            None,
                            started.elapsed().as_millis() as i64,
                            "flush",
                            msg.clone(),
                        ));
                    }
                    sm::Event::DecoderError(msg)
                }
            };
            let pool_stats = dec.output_pool_stats();
            {
                let mut state = shared.state.lock().unwrap();
                record_pool_stats(&mut state, pool_stats);
                record_and_apply(&mut state, shared, event);
            }
            ApplyOutcome::Continue
        }
        sm::Action::ResetDecoder => {
            *decoder = None;
            if let Some(config) = last_pending_config.clone() {
                rebuild_decoder(decoder, vulkan_device, config, inbox_tx);
            }
            ApplyOutcome::Continue
        }
        sm::Action::Configure { config } => {
            *last_pending_config = Some(config.clone());
            match decoder.as_mut() {
                Some(dec) if dec.codec() == config.codec => {
                    if let Err(err) = dec.set_extra_data(config.extra_data) {
                        let _ = inbox_tx
                            .send(sm::Event::DecoderError(format!("configure decoder: {err}")));
                    }
                }
                _ => {
                    rebuild_decoder(decoder, vulkan_device, config, inbox_tx);
                }
            }
            ApplyOutcome::Continue
        }
        sm::Action::Shutdown => ApplyOutcome::Shutdown,
    }
}

fn record_pool_stats(state: &mut sm::WorkerState, stats: gpu_video::WgpuOutputPoolStats) {
    state.stats.pooled_texture_allocations = stats.allocations;
    state.stats.pooled_texture_reuses = stats.reuses;
    state.stats.pooled_texture_overflow_allocations = stats.overflow_allocations;
    state.stats.pooled_texture_copy_fallback_frames = stats.copy_fallback_frames;
    state.stats.pooled_texture_direct_dst_frames = stats.direct_dst_frames;
    state.stats.pooled_texture_reuse_waits = stats.reuse_waits;
}

fn rebuild_decoder(
    decoder: &mut Option<VideoDecoder>,
    vulkan_device: &Arc<VulkanDevice>,
    config: DecoderConfig,
    inbox_tx: &Sender<sm::Event>,
) {
    let codec = config.codec;
    match VideoDecoder::new(vulkan_device, config) {
        Ok(dec) => *decoder = Some(dec),
        Err(err) => {
            let _ = inbox_tx.send(sm::Event::DecoderError(format!(
                "create {} decoder: {err}",
                codec.label()
            )));
        }
    }
}

fn drain_for_shutdown(inbox_rx: &Receiver<sm::Event>, wait: Duration) -> bool {
    let deadline = std::time::Instant::now() + wait;
    while let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) {
        match inbox_rx.recv_timeout(remaining) {
            Ok(sm::Event::Shutdown) => return true,
            Ok(_) => continue,
            Err(RecvTimeoutError::Timeout) => return false,
            Err(RecvTimeoutError::Disconnected) => return true,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ph(t_ms: i64) -> sm::Event {
        sm::Event::PlayheadChanged {
            t_ms,
            scrubbing: false,
            playback_speed: 1.0,
        }
    }

    #[test]
    fn coalesces_playhead_bursts_to_latest() {
        let (tx, rx) = mpsc::channel();
        tx.send(ph(10)).unwrap();
        tx.send(sm::Event::NetworkError("net".into())).unwrap();
        tx.send(ph(20)).unwrap();

        let events = coalesced_inbox_events(ph(0), &rx);
        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            sm::Event::PlayheadChanged { t_ms: 20, .. }
        ));
        assert!(matches!(events[1], sm::Event::NetworkError(_)));
    }

    #[test]
    fn coalesced_shutdown_wins() {
        let (tx, rx) = mpsc::channel();
        tx.send(ph(10)).unwrap();
        tx.send(sm::Event::Shutdown).unwrap();
        tx.send(ph(20)).unwrap();

        let events = coalesced_inbox_events(ph(0), &rx);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], sm::Event::Shutdown));
    }

    #[test]
    fn decoder_success_clears_shared_error() {
        let shared = Arc::new(SharedState {
            state: Mutex::new(sm::WorkerState::new(1024 * 1024, 0, sm::Config::defaults())),
            error: Mutex::new(Some("decode failed".into())),
            blit_stats: Mutex::new(BlitStats::default()),
            egui_ctx: egui::Context::default(),
            recorder: None,
        });
        let mut state = shared.state.lock().unwrap();

        record_and_apply(
            &mut state,
            &shared,
            sm::Event::DecoderOutput {
                gop_start_ms: 0,
                epoch: 1,
                materialize_after_ms: None,
                frames: Vec::new(),
            },
        );

        assert!(shared.error.lock().unwrap().is_none());
    }
}

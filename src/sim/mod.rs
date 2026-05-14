//! Deterministic test simulator for the worker state machine.
//!
//! No threads, no real time, no GPU. The simulator owns a
//! [`crate::sm::WorkerState`] directly and drives it via
//! `apply_event` + `next_action`. The loop is bounded by construction:
//! each external event admits at most one outstanding action, so the
//! cascade depth is `O(work needed)`, not `O(2^GOPs)`.

pub mod fake_decoder;
pub mod fake_source;
pub mod invariants;
#[cfg(test)]
mod random;
#[cfg(test)]
mod scenarios;
pub mod timeline;

use std::sync::Arc;

use crate::sm::{self, Action, Event, WorkerState};

pub use fake_decoder::{FakeDecoder, FakeDecoderConfig};
pub use fake_source::{FakeSource, SourceConfig};
pub use invariants::{InvariantTrace, Observation};
pub use timeline::{TimelineSpec, VideoTimeline};

pub struct Simulator {
    pub state: WorkerState,
    pub decoder: FakeDecoder,
    pub source: FakeSource,
    pub trace: InvariantTrace,
    pub clock_ms: i64,
    /// Belt-and-braces guard. If a single `inject` ever loops more than
    /// this many iterations, something is fundamentally broken and we'd
    /// rather panic with a clear message than hang. The plan-and-act
    /// invariant means real cascades are bounded by GOP count × frames
    /// per GOP, which on a 30s timeline is in the thousands.
    pub max_drain_iters: usize,
}

impl Simulator {
    pub fn new(
        timeline: Arc<VideoTimeline>,
        decoder_config: FakeDecoderConfig,
        source_config: SourceConfig,
        start_playhead_ms: i64,
    ) -> Self {
        let state = WorkerState::new(64 * 1024 * 1024, start_playhead_ms, sm::Config::defaults());
        Self {
            state,
            decoder: FakeDecoder::new(decoder_config),
            source: FakeSource::new(timeline, source_config),
            trace: InvariantTrace::recording(),
            clock_ms: 0,
            max_drain_iters: 200_000,
        }
    }

    /// Push one external event into the state machine, then run
    /// `next_action` until it returns `None`. Each action may produce at
    /// most one follow-up event which is applied immediately.
    pub fn inject(&mut self, event: Event) {
        self.trace.note_event(self.clock_ms, &event);
        sm::apply_event(&mut self.state, event);
        self.drain();
    }

    /// Advance simulated time and drain any chunks the source delivers.
    pub fn advance(&mut self, ms: i64) {
        assert!(ms >= 0, "advance() must move forward");
        self.clock_ms = self.clock_ms.saturating_add(ms);
        let events = self.source.tick(self.clock_ms);
        for ev in events {
            self.inject(ev);
        }
        // No explicit Plan event in the new model. `next_action` is
        // pulled directly each call, so the only thing to do here is
        // ensure repaint flags etc. are consumed.
        self.drain();
    }

    fn drain(&mut self) {
        let mut iters = 0usize;
        let mut tail_log: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        while let Some(action) = sm::next_action(&mut self.state) {
            iters += 1;
            if iters > self.max_drain_iters.saturating_sub(60) {
                let summary = match &action {
                    Action::Seek {
                        request_id,
                        target_ms,
                        ..
                    } => {
                        format!("Seek(id={request_id},target={target_ms})")
                    }
                    Action::FeedRun {
                        gop_start_ms,
                        start_frame_index,
                        frames,
                        ..
                    } => {
                        let end = frames
                            .last()
                            .map(|f| f.frame_index)
                            .unwrap_or(*start_frame_index);
                        format!(
                            "FeedRun(gop={gop_start_ms},idx={start_frame_index}..={end},n={})",
                            frames.len()
                        )
                    }
                    Action::Flush { pending } => format!("Flush({})", pending.gop_start_ms),
                    Action::ResetDecoder => "Reset".into(),
                    Action::Configure { .. } => "Configure".into(),
                    Action::Shutdown => "Shutdown".into(),
                };
                let snap = format!(
                    "cur={:?} flush={:?}/{:?} last_fed={:?} cursor={:?} \
                     next_idx={:?} decoded={}({:?}..={:?}) enc_gops={} last_seek={:?}",
                    self.state.current_decode_gop,
                    self.state.flush_pending,
                    self.state.flush_in_flight,
                    self.state.last_fed_ts,
                    self.state.current_decode_last_fed_ts,
                    self.state.current_decode_next_frame_index,
                    self.state.decoded.len(),
                    self.state.decoded.first_ts(),
                    self.state.decoded.last_ts(),
                    self.state.encoded.gop_count(),
                    self.state.fetch_in_flight,
                );
                tail_log.push_back(format!("[{iters}] {summary} | {snap}"));
            }
            self.trace.note_action(self.clock_ms, &action);
            self.apply(action);
            if iters >= self.max_drain_iters {
                let log: Vec<String> = tail_log.into_iter().collect();
                panic!(
                    "simulator drain exceeded {} iters at playhead={}.\nlast actions:\n{}",
                    self.max_drain_iters,
                    self.state.playhead_ms,
                    log.join("\n"),
                );
            }
        }
    }

    fn apply(&mut self, action: Action) {
        match action {
            Action::Seek {
                request_id,
                target_ms,
                mode,
                replace_pending,
                max_frames,
                max_bytes,
                ..
            } => {
                self.source.request(
                    request_id,
                    target_ms,
                    self.clock_ms,
                    replace_pending,
                    mode,
                    max_frames,
                    max_bytes,
                );
            }
            Action::FeedRun {
                gop_start_ms,
                epoch,
                materialize_after_ms,
                frames,
                ..
            } => {
                sm::note_feed_run(&mut self.state, gop_start_ms, &frames);
                let mut decoded = Vec::new();
                for frame in &frames {
                    decoded.extend(self.decoder.decode(frame.ts_ms, frame.data.as_slice()));
                }
                self.clock_ms = self.clock_ms.saturating_add(
                    self.decoder
                        .config
                        .decode_wall_time_ms
                        .max(0)
                        .saturating_mul(frames.len() as i64),
                );
                let event = Event::DecoderOutput {
                    gop_start_ms,
                    epoch,
                    materialize_after_ms,
                    frames: decoded,
                };
                self.trace.note_event(self.clock_ms, &event);
                sm::apply_event(&mut self.state, event);
            }
            Action::Flush { pending } => {
                let frames = self.decoder.flush();
                self.clock_ms = self
                    .clock_ms
                    .saturating_add(self.decoder.config.flush_wall_time_ms.max(0));
                let event = Event::DecoderFlushed {
                    gop_start_ms: pending.gop_start_ms,
                    epoch: pending.epoch,
                    materialize_after_ms: pending.materialize_after_ms,
                    frames,
                };
                self.trace.note_event(self.clock_ms, &event);
                sm::apply_event(&mut self.state, event);
            }
            Action::ResetDecoder => {
                self.decoder = FakeDecoder::new(self.decoder.config);
            }
            Action::Configure { .. } => {
                // Fake decoder is stateless w.r.t. SPS/PPS.
            }
            Action::Shutdown => {
                self.state.shutting_down = true;
            }
        }
        // Side-effect flags get consumed by the runtime; tests look at
        // them through the trace.
        let _ = self.state.take_repaint();
        let _ = self.state.take_error();
    }
}

//! Observation log + invariant assertions.
//!
//! Every `inject` and every applied action records an [`Observation`].
//! Tests query the trace at the end of a scenario to assert lag bounds,
//! cache hit ratios, and other behavioural properties.

use crate::sm::{Action, Event};

#[derive(Debug, Clone)]
pub struct Observation {
    pub tick_ms: i64,
    pub kind: ObservationKind,
}

#[derive(Debug, Clone)]
pub enum ObservationKind {
    Event(EventTag),
    Action(ActionTag),
}

#[derive(Debug, Clone)]
pub enum EventTag {
    PlayheadChanged {
        t_ms: i64,
        scrubbing: bool,
        playback_speed: f32,
    },
    StreamDescription,
    ChunkArrived {
        request_id: Option<u64>,
        requested_ms: Option<i64>,
        status: String,
        frame_count: usize,
        next_ms: i64,
    },
    DecoderOutput {
        gop_start_ms: i64,
        frame_count: usize,
    },
    DecoderFlushed {
        gop_start_ms: i64,
        frame_count: usize,
    },
    DecoderError(String),
    NetworkError(String),
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum ActionTag {
    Seek {
        request_id: u64,
        target_ms: i64,
        mode: String,
        replace_pending: bool,
    },
    FeedRun {
        gop_start_ms: i64,
        start_frame_index: usize,
        frame_count: usize,
        first_ts_ms: Option<i64>,
        last_ts_ms: Option<i64>,
    },
    Flush {
        gop_start_ms: i64,
    },
    ResetDecoder,
    Configure,
    Shutdown,
}

#[derive(Debug, Default)]
pub struct InvariantTrace {
    pub observations: Option<Vec<Observation>>,
    counters: Counters,
}

#[derive(Debug, Default, Clone)]
struct Counters {
    seeks_issued: usize,
    feeds_issued: usize,
    flushes_issued: usize,
    seek_targets: Vec<i64>,
    forbidden_reseek_target: Option<i64>,
    forbidden_reseek_count: usize,
    consec_run_gop: Option<i64>,
    consec_run_len: usize,
    consec_run_frames: usize,
    consec_run_max_no_op: usize,
}

impl InvariantTrace {
    pub fn recording() -> Self {
        Self {
            observations: Some(Vec::new()),
            counters: Counters::default(),
        }
    }

    pub fn counters_only() -> Self {
        Self {
            observations: None,
            counters: Counters::default(),
        }
    }

    pub fn note_event(&mut self, tick_ms: i64, event: &Event) {
        let tag = match event {
            Event::PlayheadChanged {
                t_ms,
                scrubbing,
                playback_speed,
            } => EventTag::PlayheadChanged {
                t_ms: *t_ms,
                scrubbing: *scrubbing,
                playback_speed: *playback_speed,
            },
            Event::StreamDescription { .. } => EventTag::StreamDescription,
            Event::ChunkArrived {
                request_id,
                requested_ms,
                frames,
                next_ms,
                status,
                ..
            } => {
                if let Some(requested) = requested_ms {
                    let last_ts = frames.last().map(|f| f.ts_ms);
                    let response_says_advance =
                        last_ts.is_some_and(|ts| ts < *requested) && *next_ms > *requested;
                    let response_made_no_progress =
                        last_ts.is_none_or(|ts| ts < *requested) && *next_ms <= *requested;
                    if response_says_advance || response_made_no_progress {
                        self.counters.forbidden_reseek_target = Some(*requested);
                    } else if self.counters.forbidden_reseek_target == Some(*requested) {
                        self.counters.forbidden_reseek_target = None;
                    }
                }
                EventTag::ChunkArrived {
                    request_id: *request_id,
                    requested_ms: *requested_ms,
                    status: format!("{status:?}"),
                    frame_count: frames.len(),
                    next_ms: *next_ms,
                }
            }
            Event::DecoderOutput {
                gop_start_ms,
                frames,
                ..
            } => {
                if self.counters.consec_run_gop == Some(*gop_start_ms) {
                    self.counters.consec_run_frames =
                        self.counters.consec_run_frames.saturating_add(frames.len());
                }
                EventTag::DecoderOutput {
                    gop_start_ms: *gop_start_ms,
                    frame_count: frames.len(),
                }
            }
            Event::DecoderFlushed {
                gop_start_ms,
                frames,
                ..
            } => EventTag::DecoderFlushed {
                gop_start_ms: *gop_start_ms,
                frame_count: frames.len(),
            },
            Event::DecoderError(msg) => EventTag::DecoderError(msg.clone()),
            Event::NetworkError(msg) => EventTag::NetworkError(msg.clone()),
            Event::Shutdown => EventTag::Shutdown,
        };
        if let Some(observations) = self.observations.as_mut() {
            observations.push(Observation {
                tick_ms,
                kind: ObservationKind::Event(tag),
            });
        }
    }

    pub fn note_action(&mut self, tick_ms: i64, action: &Action) {
        match action {
            Action::Seek { target_ms, .. } => {
                self.counters.seeks_issued = self.counters.seeks_issued.saturating_add(1);
                if !self.counters.seek_targets.contains(target_ms) {
                    self.counters.seek_targets.push(*target_ms);
                }
                if self.counters.forbidden_reseek_target == Some(*target_ms) {
                    self.counters.forbidden_reseek_count =
                        self.counters.forbidden_reseek_count.saturating_add(1);
                } else {
                    self.counters.forbidden_reseek_target = None;
                }
            }
            Action::FeedRun { gop_start_ms, .. } => {
                self.counters.feeds_issued = self.counters.feeds_issued.saturating_add(1);
                if self.counters.consec_run_gop == Some(*gop_start_ms) {
                    self.counters.consec_run_len = self.counters.consec_run_len.saturating_add(1);
                } else {
                    let prev_len = self.counters.consec_run_len;
                    let prev_frames = self.counters.consec_run_frames;
                    if prev_len > 0 && prev_frames == 0 {
                        self.counters.consec_run_max_no_op =
                            self.counters.consec_run_max_no_op.max(prev_len);
                    }
                    self.counters.consec_run_gop = Some(*gop_start_ms);
                    self.counters.consec_run_len = 1;
                    self.counters.consec_run_frames = 0;
                }
            }
            Action::Flush { .. } => {
                self.counters.flushes_issued = self.counters.flushes_issued.saturating_add(1);
            }
            _ => {}
        }
        if let Some(observations) = self.observations.as_mut() {
            let tag = match action {
                Action::Seek {
                    request_id,
                    target_ms,
                    mode,
                    replace_pending,
                    ..
                } => ActionTag::Seek {
                    request_id: *request_id,
                    target_ms: *target_ms,
                    mode: format!("{mode:?}"),
                    replace_pending: *replace_pending,
                },
                Action::FeedRun {
                    gop_start_ms,
                    start_frame_index,
                    frames,
                    ..
                } => ActionTag::FeedRun {
                    gop_start_ms: *gop_start_ms,
                    start_frame_index: *start_frame_index,
                    frame_count: frames.len(),
                    first_ts_ms: frames.first().map(|frame| frame.ts_ms),
                    last_ts_ms: frames.last().map(|frame| frame.ts_ms),
                },
                Action::Flush { pending } => ActionTag::Flush {
                    gop_start_ms: pending.gop_start_ms,
                },
                Action::ResetDecoder => ActionTag::ResetDecoder,
                Action::Configure { .. } => ActionTag::Configure,
                Action::Shutdown => ActionTag::Shutdown,
            };
            observations.push(Observation {
                tick_ms,
                kind: ObservationKind::Action(tag),
            });
        }
    }

    pub fn seeks_issued(&self) -> usize {
        self.counters.seeks_issued
    }

    pub fn feeds_issued(&self) -> usize {
        self.counters.feeds_issued
    }

    pub fn flushes_issued(&self) -> usize {
        self.counters.flushes_issued
    }

    pub fn unique_seek_targets(&self) -> usize {
        self.counters.seek_targets.len()
    }

    pub fn assert_no_no_op_decode_spin(&self, max_consecutive: usize) {
        let mut max_no_op = self.counters.consec_run_max_no_op;
        if self.counters.consec_run_len > 0 && self.counters.consec_run_frames == 0 {
            max_no_op = max_no_op.max(self.counters.consec_run_len);
        }
        if max_no_op > max_consecutive {
            panic!(
                "no-op decode spin: {max_no_op} consecutive Feed actions \
                 produced zero output frames"
            );
        }
    }

    pub fn check_no_forbidden_reseek(&self) -> Result<(), String> {
        if self.counters.forbidden_reseek_count > 0 {
            Err(format!(
                "seek livelock: {} re-seeks to non-canonical/no-progress target {:?}",
                self.counters.forbidden_reseek_count, self.counters.forbidden_reseek_target
            ))
        } else {
            Ok(())
        }
    }

    pub fn assert_no_forbidden_reseek(&self) {
        self.check_no_forbidden_reseek()
            .unwrap_or_else(|msg| panic!("{msg}"));
    }
}

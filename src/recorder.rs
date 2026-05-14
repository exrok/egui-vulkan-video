//! Event-stream recorder for the VGS worker state machine.
//!
//! The runtime calls [`Recorder::record`] right before every
//! [`crate::sm::apply_event`]. The serialized stream captures the
//! *shape* of each event — timestamps, frame counts, GOP starts — but
//! not the actual GPU textures or H.26x payloads. That's enough to
//! replay the trace through the simulator and reproduce any observed
//! state-machine bug.
//!
//! Enable via `VGS_TRACE_PATH=/tmp/foo.jsonl` (or the equivalent CLI
//! flag on the binary). One JSON object per line.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use jsony::Jsony;

use crate::cache::EncodedFrame;
use crate::decoder::DecodedFrame;
use crate::sm::{Action, ChunkStatus, Event, FetchMode, StreamParameters};

/// One line in the trace file. Three kinds of records interleaved:
/// inputs the runtime received (`Event`), decisions the state machine
/// emitted (`Action`), and UI-side lookups (`Lookup`). Together they
/// give a complete picture of cause-and-effect across the worker.
#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TraceLine {
    pub wallclock_ms: i64,
    pub record: TraceRecord,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub enum TraceRecord {
    Event(TracedEventBody),
    Action(TracedActionBody),
    Lookup(TracedLookup),
    SeekQueued(TracedSeekIo),
    SeekSent(TracedSeekIo),
    DecodeStart(TracedDecode),
    DecodeOutput(TracedDecode),
    DecodeFailure(TracedDecodeFailure),
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub enum TracedEventBody {
    PlayheadChanged {
        t_ms: i64,
        scrubbing: bool,
        playback_speed: f32,
    },
    StreamDescription {
        pixel_dim_w: u32,
        pixel_dim_h: u32,
        codec: String,
        frame_rate_num: u32,
        frame_rate_den: u32,
        extra_data_len: usize,
    },
    ChunkArrived {
        request_id: Option<u64>,
        requested_ms: Option<i64>,
        first_frame_ms: Option<i64>,
        last_frame_ms: Option<i64>,
        status: String,
        frames: Vec<EncodedFrameMeta>,
        next_ms: i64,
    },
    DecoderOutput {
        gop_start_ms: i64,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        ts_ms_list: Vec<i64>,
    },
    DecoderFlushed {
        gop_start_ms: i64,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        ts_ms_list: Vec<i64>,
    },
    DecoderError(String),
    NetworkError(String),
    Shutdown,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub enum TracedActionBody {
    Seek {
        request_id: u64,
        target_ms: i64,
        mode: String,
        replace_pending: bool,
        max_frames: u32,
        max_bytes: u32,
    },
    FeedRun {
        gop_start_ms: i64,
        start_frame_index: usize,
        frame_count: usize,
        first_ts_ms: Option<i64>,
        last_ts_ms: Option<i64>,
        epoch: u64,
        materialize_after_ms: Option<i64>,
        bytes: usize,
        payload_hash: u64,
        nal_units: Vec<TracedNalUnit>,
        nal_parse_error: Option<String>,
    },
    Flush {
        gop_start_ms: i64,
    },
    ResetDecoder,
    Configure {
        codec: String,
        extra_data_len: usize,
    },
    Shutdown,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TracedLookup {
    pub t_ms: i64,
    pub kind: LookupKind,
    pub ts_ms: Option<i64>,
    pub age_ms: Option<i64>,
    pub buffer_len: usize,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TracedSeekIo {
    pub request_id: u64,
    pub target_ms: i64,
    pub mode: String,
    pub replace_pending: bool,
    pub max_frames: u32,
    pub max_bytes: u32,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TracedDecode {
    pub gop_start_ms: i64,
    pub input_ts_ms: Option<i64>,
    pub frame_count: usize,
    pub wall_time_ms: i64,
    pub operation: String,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TracedDecodeFailure {
    pub gop_start_ms: i64,
    pub input_ts_ms: Option<i64>,
    pub wall_time_ms: i64,
    pub operation: String,
    pub error: String,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub enum LookupKind {
    Ready,
    Stale,
    Buffering,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct EncodedFrameMeta {
    pub ts_ms: i64,
    pub is_key: bool,
    pub size: usize,
}

#[derive(Debug, Clone, Jsony)]
#[jsony(Json)]
pub struct TracedNalUnit {
    pub offset: usize,
    pub len: usize,
    pub h264_type: Option<u8>,
    pub h265_type: Option<u8>,
}

pub struct Recorder {
    inner: Mutex<Inner>,
    start: Instant,
}

struct Inner {
    file: BufWriter<File>,
}

impl Recorder {
    /// Open the trace file at `path`, truncating if it exists.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        Ok(Self {
            inner: Mutex::new(Inner {
                file: BufWriter::new(file),
            }),
            start: Instant::now(),
        })
    }

    /// Open via the `VGS_TRACE_PATH` env var if set. Logs a warning on
    /// failure but never panics — recording is best-effort.
    pub fn from_env() -> Option<Self> {
        let path = std::env::var_os("VGS_TRACE_PATH")?;
        match Self::open(Path::new(&path)) {
            Ok(r) => {
                eprintln!("[vgs:trace] recording to {}", path.to_string_lossy());
                Some(r)
            }
            Err(err) => {
                eprintln!(
                    "[vgs:trace] failed to open {}: {err}",
                    path.to_string_lossy()
                );
                None
            }
        }
    }

    pub fn record_event(&self, event: &Event) {
        self.write(TraceRecord::Event(body_of(event)));
    }

    pub fn record_action(&self, action: &Action) {
        self.write(TraceRecord::Action(action_body_of(action)));
    }

    pub fn record_lookup(&self, lookup: TracedLookup) {
        self.write(TraceRecord::Lookup(lookup));
    }

    pub fn record_seek_queued(&self, seek: TracedSeekIo) {
        self.write(TraceRecord::SeekQueued(seek));
    }

    pub fn record_seek_sent(&self, seek: TracedSeekIo) {
        self.write(TraceRecord::SeekSent(seek));
    }

    pub fn record_decode_start(&self, decode: TracedDecode) {
        self.write(TraceRecord::DecodeStart(decode));
    }

    pub fn record_decode_output(&self, decode: TracedDecode) {
        self.write(TraceRecord::DecodeOutput(decode));
    }

    pub fn record_decode_failure(&self, failure: TracedDecodeFailure) {
        self.write(TraceRecord::DecodeFailure(failure));
    }

    fn write(&self, record: TraceRecord) {
        let wallclock_ms = self.start.elapsed().as_millis() as i64;
        let line_obj = TraceLine {
            wallclock_ms,
            record,
        };
        let line = jsony::to_json(&line_obj);
        let mut inner = self.inner.lock().unwrap();
        let _ = writeln!(inner.file, "{line}");
    }

    /// Flush any buffered bytes. Called on graceful shutdown.
    pub fn flush(&self) {
        let mut inner = self.inner.lock().unwrap();
        let _ = inner.file.flush();
    }
}

fn body_of(event: &Event) -> TracedEventBody {
    match event {
        Event::PlayheadChanged {
            t_ms,
            scrubbing,
            playback_speed,
        } => TracedEventBody::PlayheadChanged {
            t_ms: *t_ms,
            scrubbing: *scrubbing,
            playback_speed: *playback_speed,
        },
        Event::StreamDescription { params, extra_data } => {
            stream_description_body(params, extra_data)
        }
        Event::ChunkArrived {
            request_id,
            requested_ms,
            first_frame_ms,
            last_frame_ms,
            frames,
            next_ms,
            status,
        } => TracedEventBody::ChunkArrived {
            request_id: *request_id,
            requested_ms: *requested_ms,
            first_frame_ms: *first_frame_ms,
            last_frame_ms: *last_frame_ms,
            status: chunk_status_name(*status).to_string(),
            frames: frames.iter().map(meta_of_encoded).collect(),
            next_ms: *next_ms,
        },
        Event::DecoderOutput {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames,
        } => TracedEventBody::DecoderOutput {
            gop_start_ms: *gop_start_ms,
            epoch: *epoch,
            materialize_after_ms: *materialize_after_ms,
            ts_ms_list: frames.iter().map(|f: &DecodedFrame| f.ts_ms).collect(),
        },
        Event::DecoderFlushed {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames,
        } => TracedEventBody::DecoderFlushed {
            gop_start_ms: *gop_start_ms,
            epoch: *epoch,
            materialize_after_ms: *materialize_after_ms,
            ts_ms_list: frames.iter().map(|f: &DecodedFrame| f.ts_ms).collect(),
        },
        Event::DecoderError(msg) => TracedEventBody::DecoderError(msg.clone()),
        Event::NetworkError(msg) => TracedEventBody::NetworkError(msg.clone()),
        Event::Shutdown => TracedEventBody::Shutdown,
    }
}

fn meta_of_encoded(frame: &EncodedFrame) -> EncodedFrameMeta {
    EncodedFrameMeta {
        ts_ms: frame.ts_ms,
        is_key: frame.is_key,
        size: frame.data.len(),
    }
}

fn stream_description_body(params: &StreamParameters, extra_data: &[u8]) -> TracedEventBody {
    let (num, den) = params.frame_rate.unwrap_or((0, 0));
    TracedEventBody::StreamDescription {
        pixel_dim_w: params.pixel_dimensions.0,
        pixel_dim_h: params.pixel_dimensions.1,
        codec: params.codec.clone(),
        frame_rate_num: num,
        frame_rate_den: den,
        extra_data_len: extra_data.len(),
    }
}

fn action_body_of(action: &Action) -> TracedActionBody {
    match action {
        Action::Seek {
            request_id,
            target_ms,
            mode,
            replace_pending,
            max_frames,
            max_bytes,
        } => TracedActionBody::Seek {
            request_id: *request_id,
            target_ms: *target_ms,
            mode: fetch_mode_name(*mode).to_string(),
            replace_pending: *replace_pending,
            max_frames: *max_frames,
            max_bytes: *max_bytes,
        },
        Action::FeedRun {
            gop_start_ms,
            start_frame_index,
            epoch,
            materialize_after_ms,
            frames,
        } => {
            let first = frames.first();
            let last = frames.last();
            let bytes = frames.iter().map(|frame| frame.data.len()).sum();
            let payload_hash = fnv1a64_frames(frames.iter().map(|frame| frame.data.as_slice()));
            let (nal_units, nal_parse_error) = match first {
                Some(first) => match summarize_length_prefixed_nals(first.data.as_slice()) {
                    Ok(summary) => (summary.nal_units, None),
                    Err(err) => (Vec::new(), Some(err.to_string())),
                },
                None => (Vec::new(), None),
            };
            TracedActionBody::FeedRun {
                gop_start_ms: *gop_start_ms,
                start_frame_index: *start_frame_index,
                frame_count: frames.len(),
                first_ts_ms: first.map(|frame| frame.ts_ms),
                last_ts_ms: last.map(|frame| frame.ts_ms),
                epoch: *epoch,
                materialize_after_ms: *materialize_after_ms,
                bytes,
                payload_hash,
                nal_units,
                nal_parse_error,
            }
        }
        Action::Flush { pending } => TracedActionBody::Flush {
            gop_start_ms: pending.gop_start_ms,
        },
        Action::ResetDecoder => TracedActionBody::ResetDecoder,
        Action::Configure { config } => TracedActionBody::Configure {
            codec: config.codec.label().to_string(),
            extra_data_len: config.extra_data.len(),
        },
        Action::Shutdown => TracedActionBody::Shutdown,
    }
}

struct NalSummary {
    nal_units: Vec<TracedNalUnit>,
}

fn summarize_length_prefixed_nals(data: &[u8]) -> anyhow::Result<NalSummary> {
    const MAX_TRACE_NALS_PER_FRAME: usize = 16;
    let mut pos = 0usize;
    let mut nal_units = Vec::new();
    while pos < data.len() {
        if pos + 4 > data.len() {
            anyhow::bail!("truncated NAL length prefix at offset {pos}");
        }
        let offset = pos;
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("NAL length overflow"))?;
        if end > data.len() {
            anyhow::bail!(
                "NAL of {len} bytes overruns buffer (have {} remaining)",
                data.len() - pos
            );
        }
        if nal_units.len() < MAX_TRACE_NALS_PER_FRAME {
            let payload = &data[pos..end];
            nal_units.push(TracedNalUnit {
                offset,
                len,
                h264_type: payload.first().map(|byte| byte & 0x1f),
                h265_type: payload.first().map(|byte| (byte >> 1) & 0x3f),
            });
        }
        pos = end;
    }
    Ok(NalSummary { nal_units })
}

fn fnv1a64_frames<'a>(frames: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for data in frames {
        for byte in data {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

pub fn traced_seek_io(
    request_id: u64,
    target_ms: i64,
    mode: FetchMode,
    replace_pending: bool,
    max_frames: u32,
    max_bytes: u32,
) -> TracedSeekIo {
    TracedSeekIo {
        request_id,
        target_ms,
        mode: fetch_mode_name(mode).to_string(),
        replace_pending,
        max_frames,
        max_bytes,
    }
}

pub fn traced_decode(
    gop_start_ms: i64,
    input_ts_ms: Option<i64>,
    frame_count: usize,
    wall_time_ms: i64,
    operation: &'static str,
) -> TracedDecode {
    TracedDecode {
        gop_start_ms,
        input_ts_ms,
        frame_count,
        wall_time_ms,
        operation: operation.to_string(),
    }
}

pub fn traced_decode_failure(
    gop_start_ms: i64,
    input_ts_ms: Option<i64>,
    wall_time_ms: i64,
    operation: &'static str,
    error: String,
) -> TracedDecodeFailure {
    TracedDecodeFailure {
        gop_start_ms,
        input_ts_ms,
        wall_time_ms,
        operation: operation.to_string(),
        error,
    }
}

fn fetch_mode_name(mode: FetchMode) -> &'static str {
    match mode {
        FetchMode::FullGop => "FullGop",
        FetchMode::KeyframePreview => "KeyframePreview",
        FetchMode::NearestKeyframePreview => "NearestKeyframePreview",
    }
}

fn chunk_status_name(status: ChunkStatus) -> &'static str {
    match status {
        ChunkStatus::Ok => "Ok",
        ChunkStatus::GapAdvanced => "GapAdvanced",
        ChunkStatus::PastEnd => "PastEnd",
        ChunkStatus::CameraNotFound => "CameraNotFound",
        ChunkStatus::SegmentNotFound => "SegmentNotFound",
        ChunkStatus::IoError => "IoError",
        ChunkStatus::TooLarge => "TooLarge",
    }
}

#[cfg(any(test, feature = "vgs-sim"))]
fn parse_chunk_status(status: &str) -> ChunkStatus {
    match status {
        "Ok" => ChunkStatus::Ok,
        "GapAdvanced" => ChunkStatus::GapAdvanced,
        "PastEnd" => ChunkStatus::PastEnd,
        "CameraNotFound" => ChunkStatus::CameraNotFound,
        "SegmentNotFound" => ChunkStatus::SegmentNotFound,
        "IoError" => ChunkStatus::IoError,
        "TooLarge" => ChunkStatus::TooLarge,
        _ => ChunkStatus::IoError,
    }
}

/// Read a trace file and reconstruct the sequence of `(wallclock_ms,
/// sm::Event)` tuples. Encoded payloads and decoded textures are
/// rehydrated as synthetic stand-ins suitable for feeding into the
/// state machine.
#[cfg(any(test, feature = "vgs-sim"))]
pub fn load_trace(path: &Path) -> io::Result<Vec<(i64, Event)>> {
    use std::io::{BufRead, BufReader};
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out: Vec<(i64, Event)> = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let parsed: TraceLine = jsony::from_json(&line).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {line_no}: {err:?}"),
            )
        })?;
        if let TraceRecord::Event(body) = parsed.record {
            out.push((parsed.wallclock_ms, rehydrate(body)));
        }
    }
    Ok(out)
}

#[cfg(any(test, feature = "vgs-sim"))]
fn rehydrate(body: TracedEventBody) -> Event {
    match body {
        TracedEventBody::PlayheadChanged {
            t_ms,
            scrubbing,
            playback_speed,
        } => Event::PlayheadChanged {
            t_ms,
            scrubbing,
            playback_speed,
        },
        TracedEventBody::StreamDescription {
            pixel_dim_w,
            pixel_dim_h,
            codec,
            frame_rate_num,
            frame_rate_den,
            extra_data_len,
        } => {
            let frame_rate = if frame_rate_den == 0 {
                None
            } else {
                Some((frame_rate_num, frame_rate_den))
            };
            Event::StreamDescription {
                params: StreamParameters {
                    pixel_dimensions: (pixel_dim_w, pixel_dim_h),
                    codec,
                    frame_rate,
                },
                extra_data: vec![0u8; extra_data_len],
            }
        }
        TracedEventBody::ChunkArrived {
            request_id,
            requested_ms,
            first_frame_ms,
            last_frame_ms,
            status,
            frames,
            next_ms,
        } => {
            let frames: Vec<EncodedFrame> = frames
                .into_iter()
                .map(|m| EncodedFrame {
                    ts_ms: m.ts_ms,
                    is_key: m.is_key,
                    data: synth_frame_payload(m.ts_ms, m.size),
                })
                .collect();
            Event::ChunkArrived {
                request_id,
                requested_ms,
                first_frame_ms,
                last_frame_ms,
                frames,
                next_ms,
                status: parse_chunk_status(&status),
            }
        }
        TracedEventBody::DecoderOutput {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            ts_ms_list,
        } => Event::DecoderOutput {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames: ts_ms_list
                .into_iter()
                .map(|ts| synth_decoded(ts, gop_start_ms))
                .collect(),
        },
        TracedEventBody::DecoderFlushed {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            ts_ms_list,
        } => Event::DecoderFlushed {
            gop_start_ms,
            epoch,
            materialize_after_ms,
            frames: ts_ms_list
                .into_iter()
                .map(|ts| synth_decoded(ts, gop_start_ms))
                .collect(),
        },
        TracedEventBody::DecoderError(msg) => Event::DecoderError(msg),
        TracedEventBody::NetworkError(msg) => Event::NetworkError(msg),
        TracedEventBody::Shutdown => Event::Shutdown,
    }
}

#[cfg(any(test, feature = "vgs-sim"))]
fn synth_frame_payload(ts_ms: i64, size: usize) -> std::sync::Arc<Vec<u8>> {
    let mut buf = vec![0u8; size.max(16)];
    buf[0..8].copy_from_slice(&ts_ms.to_le_bytes());
    buf[8..16].copy_from_slice(&ts_ms.to_le_bytes());
    std::sync::Arc::new(buf)
}

#[cfg(any(test, feature = "vgs-sim"))]
fn synth_decoded(ts_ms: i64, source_gop_ms: i64) -> DecodedFrame {
    DecodedFrame {
        ts_ms,
        texture: std::sync::Arc::new(crate::payload::TestPayload {
            ts_ms,
            seq: ts_ms as u64,
            source_gop_ms,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sm::{self, Config, WorkerState};

    fn make_event_playhead(t_ms: i64) -> Event {
        Event::PlayheadChanged {
            t_ms,
            scrubbing: false,
            playback_speed: 1.0,
        }
    }

    fn write_jsonl(path: &Path, lines: &[&str]) {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        for line in lines {
            writeln!(f, "{line}").unwrap();
        }
    }

    #[test]
    fn record_then_replay_round_trip() {
        let dir = std::env::temp_dir().join(format!("vgs-trace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rt.jsonl");

        let recorder = Recorder::open(&path).unwrap();
        recorder.record_event(&make_event_playhead(100));
        recorder.record_event(&make_event_playhead(200));
        recorder.record_event(&Event::Shutdown);
        recorder.flush();
        drop(recorder);

        let events = load_trace(&path).unwrap();
        assert_eq!(events.len(), 3);
        assert!(matches!(
            events[0].1,
            Event::PlayheadChanged { t_ms: 100, .. }
        ));
        assert!(matches!(
            events[1].1,
            Event::PlayheadChanged { t_ms: 200, .. }
        ));
        assert!(matches!(events[2].1, Event::Shutdown));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn replay_drives_state_machine_without_panic() {
        // Hand-craft a minimal trace and feed it through the state
        // machine. Demonstrates the replay path is wired up end-to-end.
        let dir = std::env::temp_dir().join(format!("vgs-trace-rep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rep.jsonl");

        let trace = [
            r#"{"wallclock_ms":0,"record":{"Event":{"PlayheadChanged":{"t_ms":0,"scrubbing":false,"playback_speed":1.0}}}}"#,
            r#"{"wallclock_ms":1,"record":{"Event":{"StreamDescription":{"pixel_dim_w":1920,"pixel_dim_h":1080,"codec":"h264","frame_rate_num":30,"frame_rate_den":1,"extra_data_len":0}}}}"#,
            r#"{"wallclock_ms":2,"record":{"Event":{"ChunkArrived":{"request_id":null,"requested_ms":null,"first_frame_ms":0,"last_frame_ms":33,"status":"Ok","frames":[{"ts_ms":0,"is_key":true,"size":200},{"ts_ms":33,"is_key":false,"size":200}],"next_ms":200}}}}"#,
            r#"{"wallclock_ms":3,"record":{"Event":"Shutdown"}}"#,
        ];
        write_jsonl(&path, &trace);

        let events = load_trace(&path).unwrap();
        let mut state = WorkerState::new(64 * 1024 * 1024, 0, Config::defaults());
        for (_wallclock_ms, event) in events {
            sm::apply_event(&mut state, event);
        }
        assert!(state.shutting_down);
        assert_eq!(state.encoded.gop_count(), 1);

        std::fs::remove_dir_all(&dir).ok();
    }
}

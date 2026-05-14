//! Object-safe transport boundary for encoded video chunks.
//!
//! This crate owns decode, buffering, presentation, and the seek planner. A
//! caller supplies a [`VideoStreamFactory`] that knows how to open a concrete
//! backing protocol and convert its messages into these protocol-neutral
//! events.

use std::sync::Arc;
use std::time::Duration;

use crate::cache::EncodedFrame;
use crate::sm::{ChunkStatus, FetchId, FetchMode, StreamParameters};

#[derive(Debug, Clone, Copy)]
pub struct StreamOpenRequest {
    pub start_ms: i64,
    pub read_timeout: Duration,
}

#[derive(Debug, Clone, Copy)]
pub struct StreamSeekRequest {
    pub request_id: FetchId,
    pub target_ms: i64,
    pub mode: FetchMode,
    pub replace_pending: bool,
    pub max_frames: u32,
    pub max_bytes: u32,
}

pub enum StreamMessage {
    StreamDescription {
        params: StreamParameters,
        extra_data: Vec<u8>,
    },
    Chunk {
        request_id: Option<FetchId>,
        requested_ms: Option<i64>,
        first_frame_ms: Option<i64>,
        last_frame_ms: Option<i64>,
        frames: Vec<EncodedFrame>,
        next_ms: i64,
        status: ChunkStatus,
    },
}

#[derive(Debug)]
pub enum StreamReadError {
    WouldBlock,
    Eof,
    Fatal(String),
}

impl std::fmt::Display for StreamReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WouldBlock => write!(f, "read timed out"),
            Self::Eof => write!(f, "connection closed"),
            Self::Fatal(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for StreamReadError {}

pub trait VideoStream: Send {
    fn send_seek(&mut self, request: StreamSeekRequest) -> Result<(), String>;
    fn read_message(&mut self) -> Result<StreamMessage, StreamReadError>;
    fn shutdown(&mut self);
}

pub trait VideoStreamFactory: Send + Sync {
    fn open(&self, request: StreamOpenRequest) -> Result<Box<dyn VideoStream>, String>;

    fn thread_name(&self) -> String {
        "egui-video-io".to_owned()
    }
}

pub type SharedVideoStreamFactory = Arc<dyn VideoStreamFactory>;

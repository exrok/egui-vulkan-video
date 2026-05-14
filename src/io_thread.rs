//! Network I/O thread.
//!
//! Owns a caller-supplied [`VideoStream`](crate::transport::VideoStream) and
//! runs on its own [`std::thread`]. Two channels connect it to the runtime:
//!   * `seek_rx` — inbound seek-target requests from the runtime.
//!   * `inbox_tx` — outbound [`sm::Event`]s the runtime consumes.
//!
//! The thread loops on `client.read_message()` with the configured
//! per-syscall timeout. Between reads it drains pending seek requests so
//! the runtime never blocks on the wire. This is the structural fix that
//! lets decode-from-cache progress while a fetch is in flight.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::recorder::{Recorder, traced_seek_io};
use crate::sm;
use crate::source::READ_TIMEOUT_MS;
use crate::transport::{
    SharedVideoStreamFactory, StreamMessage, StreamOpenRequest, StreamReadError, StreamSeekRequest,
    VideoStream,
};

/// A stream may send a description before each chunk when codec parameters
/// change. Receiving a long run of descriptions with no chunk means the peer
/// is not producing the chunk stream the player expects.
const MAX_CONSECUTIVE_DESCRIPTIONS_WITHOUT_CHUNK: u32 = 64;

/// Handle to the I/O thread. Dropping it signals shutdown.
pub struct IoThread {
    seek_tx: Sender<IoCmd>,
    handle: Option<JoinHandle<()>>,
}

enum IoCmd {
    Seek(WireRequest),
    Shutdown,
}

#[derive(Debug, Clone, Copy)]
struct WireRequest {
    id: sm::FetchId,
    target_ms: i64,
    mode: sm::FetchMode,
    replace_pending: bool,
    max_frames: u32,
    max_bytes: u32,
}

impl IoThread {
    /// Open the caller-supplied stream and spawn the read loop. Returns the
    /// handle on success.
    pub fn spawn(
        stream_factory: SharedVideoStreamFactory,
        start_ms: i64,
        inbox_tx: Sender<sm::Event>,
        recorder: Option<Arc<Recorder>>,
    ) -> Result<Self, String> {
        let thread_name = stream_factory.thread_name();
        let stream = stream_factory.open(StreamOpenRequest {
            start_ms,
            read_timeout: Duration::from_millis(READ_TIMEOUT_MS),
        })?;
        let (seek_tx, seek_rx) = std::sync::mpsc::channel::<IoCmd>();
        let handle = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || run(stream, seek_rx, inbox_tx, recorder))
            .map_err(|err| format!("spawn vgs io thread: {err}"))?;
        Ok(Self {
            seek_tx,
            handle: Some(handle),
        })
    }

    /// Queue a seek. If the channel is closed the runtime is already
    /// shutting down — drop the request silently.
    pub fn request_seek(
        &self,
        request_id: sm::FetchId,
        target_ms: i64,
        mode: sm::FetchMode,
        replace_pending: bool,
        max_frames: u32,
        max_bytes: u32,
    ) {
        let _ = self.seek_tx.send(IoCmd::Seek(WireRequest {
            id: request_id,
            target_ms,
            mode,
            replace_pending,
            max_frames,
            max_bytes,
        }));
    }

    /// Signal shutdown. Idempotent.
    pub fn shutdown(&mut self) {
        let _ = self.seek_tx.send(IoCmd::Shutdown);
    }
}

impl Drop for IoThread {
    fn drop(&mut self) {
        self.shutdown();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn run(
    mut stream: Box<dyn VideoStream>,
    seek_rx: Receiver<IoCmd>,
    inbox_tx: Sender<sm::Event>,
    recorder: Option<Arc<Recorder>>,
) {
    let mut pending: VecDeque<WireRequest> = VecDeque::new();
    let mut consecutive_descriptions = 0u32;
    loop {
        loop {
            match seek_rx.try_recv() {
                Ok(IoCmd::Seek(request)) => {
                    enqueue_wire_request(&mut pending, request);
                }
                Ok(IoCmd::Shutdown) | Err(TryRecvError::Disconnected) => {
                    stream.shutdown();
                    return;
                }
                Err(TryRecvError::Empty) => break,
            }
        }

        while let Some(next) = pending.pop_front() {
            if let Err(err) = stream.send_seek(StreamSeekRequest {
                request_id: next.id,
                target_ms: next.target_ms,
                mode: next.mode,
                replace_pending: next.replace_pending,
                max_frames: next.max_frames,
                max_bytes: next.max_bytes,
            }) {
                send_network_error(&inbox_tx, format!("send_seek: {err}"));
                return;
            }
            if let Some(recorder) = recorder.as_ref() {
                recorder.record_seek_sent(traced_seek_io(
                    next.id,
                    next.target_ms,
                    next.mode,
                    next.replace_pending,
                    next.max_frames,
                    next.max_bytes,
                ));
            }
        }

        match stream.read_message() {
            Ok(StreamMessage::StreamDescription { params, extra_data }) => {
                consecutive_descriptions = consecutive_descriptions.saturating_add(1);
                if inbox_tx
                    .send(sm::Event::StreamDescription { params, extra_data })
                    .is_err()
                {
                    return;
                }
                if consecutive_descriptions > MAX_CONSECUTIVE_DESCRIPTIONS_WITHOUT_CHUNK {
                    send_network_error(
                        &inbox_tx,
                        format!(
                            "video stream sent {consecutive_descriptions} StreamDescription messages without a Chunk response"
                        ),
                    );
                    return;
                }
            }
            Ok(StreamMessage::Chunk {
                request_id,
                requested_ms,
                first_frame_ms,
                last_frame_ms,
                next_ms,
                status,
                frames,
            }) => {
                consecutive_descriptions = 0;
                if inbox_tx
                    .send(sm::Event::ChunkArrived {
                        request_id,
                        requested_ms,
                        first_frame_ms,
                        last_frame_ms,
                        frames,
                        next_ms,
                        status,
                    })
                    .is_err()
                {
                    return;
                }
            }
            Err(StreamReadError::WouldBlock) => continue,
            Err(StreamReadError::Eof) => {
                send_network_error(&inbox_tx, "connection closed".into());
                return;
            }
            Err(err) => {
                send_network_error(&inbox_tx, format!("read: {err}"));
                return;
            }
        }
    }
}

fn send_network_error(inbox_tx: &Sender<sm::Event>, msg: String) {
    eprintln!("[egui-video] {msg}");
    let _ = inbox_tx.send(sm::Event::NetworkError(msg));
}

fn enqueue_wire_request(pending: &mut VecDeque<WireRequest>, request: WireRequest) {
    if !request.replace_pending {
        pending.push_back(request);
        return;
    }
    let barrier = pending.iter().rposition(|queued| !queued.replace_pending);
    let mut index = 0usize;
    pending.retain(|queued| {
        let keep = barrier.is_some_and(|barrier| index <= barrier) || !queued.replace_pending;
        index = index.saturating_add(1);
        keep
    });
    pending.push_back(request);
}

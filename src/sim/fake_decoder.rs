//! In-memory H.264-shaped decoder for tests.
//!
//! Parses the synthetic 16-byte header out of each fed payload to recover
//! `(ts_ms, source_gop_ms)`. Queues frames and releases them in FIFO order
//! after a configurable reorder delay so the simulator can reproduce
//! B-frame latency without involving a real codec.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::decoder::DecodedFrame;
use crate::payload::TestPayload;
use crate::sim::timeline;

#[derive(Debug, Clone, Copy)]
pub struct FakeDecoderConfig {
    /// Hold this many fed frames inside the decoder before they're
    /// released as output. Models the H.264 reorder buffer.
    pub reorder_delay_frames: usize,
    /// Simulated wall-clock time spent in each feed/decode call.
    pub decode_wall_time_ms: i64,
    /// Simulated wall-clock time spent flushing the decoder.
    pub flush_wall_time_ms: i64,
}

impl Default for FakeDecoderConfig {
    fn default() -> Self {
        Self {
            reorder_delay_frames: 0,
            decode_wall_time_ms: 0,
            flush_wall_time_ms: 0,
        }
    }
}

pub struct FakeDecoder {
    pub config: FakeDecoderConfig,
    queue: VecDeque<DecodedFrame>,
    next_seq: u64,
}

impl FakeDecoder {
    pub fn new(config: FakeDecoderConfig) -> Self {
        Self {
            config,
            queue: VecDeque::new(),
            next_seq: 0,
        }
    }

    pub fn decode(&mut self, ts_ms: i64, data: &[u8]) -> Vec<DecodedFrame> {
        let (parsed_ts, source_gop_ms) = timeline::parse_payload(data).unwrap_or((ts_ms, ts_ms));
        let frame = DecodedFrame {
            ts_ms: parsed_ts,
            texture: Arc::new(TestPayload {
                ts_ms: parsed_ts,
                seq: self.next_seq,
                source_gop_ms,
            }),
        };
        self.next_seq = self.next_seq.saturating_add(1);
        self.queue.push_back(frame);
        let mut out: Vec<DecodedFrame> = Vec::new();
        while self.queue.len() > self.config.reorder_delay_frames {
            if let Some(ready) = self.queue.pop_front() {
                out.push(ready);
            } else {
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<DecodedFrame> {
        let mut out: Vec<DecodedFrame> = Vec::with_capacity(self.queue.len());
        while let Some(f) = self.queue.pop_front() {
            out.push(f);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_payload(ts_ms: i64, gop_ms: i64) -> Box<[u8]> {
        let mut buf = vec![0u8; 16];
        buf[0..8].copy_from_slice(&ts_ms.to_le_bytes());
        buf[8..16].copy_from_slice(&gop_ms.to_le_bytes());
        buf.into_boxed_slice()
    }

    #[test]
    fn no_reorder_releases_immediately() {
        let mut dec = FakeDecoder::new(FakeDecoderConfig {
            reorder_delay_frames: 0,
            ..FakeDecoderConfig::default()
        });
        let out = dec.decode(0, &make_payload(0, 0));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].ts_ms, 0);
    }

    #[test]
    fn reorder_delays_first_output() {
        let mut dec = FakeDecoder::new(FakeDecoderConfig {
            reorder_delay_frames: 2,
            ..FakeDecoderConfig::default()
        });
        assert!(dec.decode(0, &make_payload(0, 0)).is_empty());
        assert!(dec.decode(33, &make_payload(33, 0)).is_empty());
        let out = dec.decode(66, &make_payload(66, 0));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].ts_ms, 0);
    }

    #[test]
    fn flush_drains_in_order() {
        let mut dec = FakeDecoder::new(FakeDecoderConfig {
            reorder_delay_frames: 5,
            ..FakeDecoderConfig::default()
        });
        for ts in [0i64, 33, 66] {
            dec.decode(ts, &make_payload(ts, 0));
        }
        let flushed = dec.flush();
        let timestamps: Vec<i64> = flushed.iter().map(|f| f.ts_ms).collect();
        assert_eq!(timestamps, vec![0, 33, 66]);
    }
}

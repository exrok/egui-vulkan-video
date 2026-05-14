//! Seeded random-walk fuzzer over the worker state machine.
//!
//! Each seed generates a deterministic configuration (timeline, decoder
//! reorder delay, network latency, gap density) and a deterministic
//! event sequence. The simulator runs the script and the trace asserts
//! the invariants every seed must satisfy.
//!
//! Override the number of seeds with `VGS_SIM_SEEDS=N cargo test`.

use std::sync::Arc;

use oorandom::Rand64;

use crate::decoded::FrameLookup;
use crate::sm::Event;
use crate::source::{FRESHNESS_WINDOW_MS, HOLD_MS};

use super::{
    FakeDecoder, FakeDecoderConfig, FakeSource, InvariantTrace, Simulator, SourceConfig,
    TimelineSpec, VideoTimeline,
};

const DEFAULT_SEEDS: u64 = 256;
const MAX_STEPS_PER_SEED: usize = 10_000;
const TIMELINE_DURATION_MS: i64 = 30_000;

fn rand_in_range(rng: &mut Rand64, lo: i64, hi: i64) -> i64 {
    assert!(hi > lo);
    let span = (hi - lo) as u64;
    lo + (rng.rand_u64() % span) as i64
}

fn rand_usize_in(rng: &mut Rand64, lo: usize, hi: usize) -> usize {
    assert!(hi > lo);
    let span = (hi - lo) as u64;
    lo + (rng.rand_u64() % span) as usize
}

fn rand_bool(rng: &mut Rand64) -> bool {
    rng.rand_u64() & 1 == 1
}

fn build_spec(rng: &mut Rand64) -> TimelineSpec {
    let mut spec = TimelineSpec::smooth_30fps(0, TIMELINE_DURATION_MS);
    spec.frame_bytes = rand_usize_in(rng, 100, 800);
    spec.keyframe_bytes = rand_usize_in(rng, 2_000, 128_000);
    // Up to two random gaps, each up to 5% of timeline.
    let gap_count = (rng.rand_u64() % 3) as usize;
    let mut gaps: Vec<(i64, i64)> = Vec::new();
    for _ in 0..gap_count {
        let center = rand_in_range(rng, 3_000, 27_000);
        let half_width = rand_in_range(rng, 100, 1_500);
        gaps.push((center - half_width, center + half_width));
    }
    spec.gaps = gaps;
    spec
}

fn build_decoder(rng: &mut Rand64) -> FakeDecoderConfig {
    FakeDecoderConfig {
        reorder_delay_frames: rand_usize_in(rng, 0, 5),
        ..FakeDecoderConfig::default()
    }
}

fn build_source(rng: &mut Rand64) -> SourceConfig {
    SourceConfig {
        seek_latency_ms: rand_in_range(rng, 0, 500),
        chunk_max_gops: rand_usize_in(rng, 1, 4),
        pixel_dimensions: (1920, 1080),
        codec: "h264".to_string(),
        frame_rate: Some((30, 1)),
        snap_small_forward_gaps_to_previous_gop: rand_bool(rng),
        replaceable_requests_survive_until_response: rand_bool(rng),
    }
}

fn run_seed(seed: u64) -> Result<(), String> {
    let mut rng = Rand64::new(seed as u128);
    let spec = build_spec(&mut rng);
    let decoder = build_decoder(&mut rng);
    let source = build_source(&mut rng);
    let timeline = Arc::new(VideoTimeline::build(&spec));
    let mut sim = Simulator {
        state: crate::sm::WorkerState::new(64 * 1024 * 1024, 0, crate::sm::Config::defaults()),
        decoder: FakeDecoder::new(decoder),
        source: FakeSource::new(Arc::clone(&timeline), source.clone()),
        trace: InvariantTrace::counters_only(),
        clock_ms: 0,
        max_drain_iters: 200_000,
    };

    // Warmup until the first chunk is decoded.
    sim.advance(2_000);

    let mut last_settled_check_target: Option<i64> = None;
    let mut steps = 0usize;
    let mut playhead_change_count: u64 = 0;
    while steps < MAX_STEPS_PER_SEED && sim.clock_ms < TIMELINE_DURATION_MS - 2_000 {
        steps += 1;
        let delta_ms = rand_in_range(&mut rng, 5, 100);
        let scrubbing = rand_bool(&mut rng);
        let direction: i64 = if rand_bool(&mut rng) { 1 } else { -1 };
        let jump_ms = direction * rand_in_range(&mut rng, 0, 2_000);
        let raw_target = sim.state.playhead_ms.saturating_add(jump_ms);
        let target = raw_target.clamp(0, TIMELINE_DURATION_MS - 1_000);
        sim.inject(Event::PlayheadChanged {
            t_ms: target,
            scrubbing,
            playback_speed: 1.0,
        });
        playhead_change_count = playhead_change_count.saturating_add(1);
        sim.advance(delta_ms);

        // Periodically verify a settled non-scrubbing target. Skip the
        // checks when we're inside a known gap because the simulator's
        // "ready" frame is the first post-gap one, not the requested ts.
        if !scrubbing && last_settled_check_target != Some(target) && !in_gap(target, &spec.gaps) {
            last_settled_check_target = Some(target);
            for _ in 0..200 {
                sim.advance(10);
                if matches!(
                    sim.state
                        .decoded
                        .lookup(target, FRESHNESS_WINDOW_MS, HOLD_MS),
                    FrameLookup::Ready { .. } | FrameLookup::Stale { .. }
                ) {
                    break;
                }
            }
        }
    }

    sim.trace.assert_no_no_op_decode_spin(50);
    sim.trace
        .check_no_forbidden_reseek()
        .map_err(|msg| format!("{msg}; spec={spec:?}; decoder={decoder:?}; source={source:?}"))?;

    // Each playhead change typically triggers one seek for the
    // requested target, plus one per fetched-ahead GOP during the
    // convergence-check window. With `chunk_max_gops=1` and a 500 ms
    // network latency the worst case is roughly "one seek per GOP of
    // simulated time"; bound at 30 to catch genuine thrash patterns.
    let seeks_per_change = if playhead_change_count == 0 {
        0.0
    } else {
        sim.trace.seeks_issued() as f64 / playhead_change_count as f64
    };
    if seeks_per_change > 30.0 {
        return Err(format!(
            "seek thrash: {} seeks over {} playhead changes (ratio {:.2}); \
             spec={spec:?}; decoder={decoder:?}; source={source:?}",
            sim.trace.seeks_issued(),
            playhead_change_count,
            seeks_per_change
        ));
    }
    Ok(())
}

fn in_gap(ts: i64, gaps: &[(i64, i64)]) -> bool {
    for (lo, hi) in gaps {
        if ts >= *lo && ts < *hi {
            return true;
        }
    }
    false
}

#[test]
fn random_walks_pass_invariants() {
    let seeds: u64 = std::env::var("VGS_SIM_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_SEEDS);
    let first_seed: u64 = std::env::var("VGS_SIM_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut failures: Vec<(u64, String)> = Vec::new();
    for seed in first_seed..first_seed.saturating_add(seeds) {
        match std::panic::catch_unwind(|| run_seed(seed)) {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => failures.push((seed, msg)),
            Err(payload) => failures.push((seed, panic_payload_to_string(payload))),
        }
    }
    if !failures.is_empty() {
        let preview: Vec<String> = failures
            .iter()
            .take(5)
            .map(|(s, m)| format!("seed {s}: {m}"))
            .collect();
        panic!(
            "{} of {} seeds failed; first {}: {}",
            failures.len(),
            seeds,
            preview.len(),
            preview.join(" | ")
        );
    }
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic with non-string payload".to_string()
    }
}

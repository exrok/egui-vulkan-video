//! Scripted scenario tests. Each one drives the [`Simulator`] through a
//! sequence of events that mimics a real user interaction (smooth
//! playback, click-seek, scrub, gap traversal) and asserts on the trace.

use std::sync::Arc;

use crate::decoded::FrameLookup;
use crate::sm::{Config, Event};

use super::invariants::{ActionTag, EventTag, ObservationKind};
use super::{FakeDecoderConfig, Simulator, SourceConfig, TimelineSpec, VideoTimeline};
use crate::source::{
    FAST_SCRUB_FRESHNESS_WINDOW_MS, FRESHNESS_WINDOW_MS, HOLD_MS, KEEP_BEHIND_MS,
    MOVING_SCRUB_FRESHNESS_WINDOW_MS, SCRUB_FRESHNESS_WINDOW_MS, lookup_presentable_frame,
};

const SINGLE_FRAME_DISPLAY_LAG_MS: i64 = 40;

fn build(
    spec: TimelineSpec,
    decoder: FakeDecoderConfig,
    source: SourceConfig,
    start_playhead_ms: i64,
) -> Simulator {
    let timeline = Arc::new(VideoTimeline::build(&spec));
    Simulator::new(timeline, decoder, source, start_playhead_ms)
}

fn warmup(sim: &mut Simulator, ms: i64) {
    sim.advance(ms);
}

fn lookup_at(sim: &Simulator, t_ms: i64) -> FrameLookup {
    lookup_at_with(sim, t_ms, FRESHNESS_WINDOW_MS)
}

fn lookup_at_with(sim: &Simulator, t_ms: i64, window_ms: i64) -> FrameLookup {
    sim.state.decoded.lookup(t_ms, window_ms, HOLD_MS)
}

fn presentable_lookup_at_with(sim: &mut Simulator, t_ms: i64, window_ms: i64) -> FrameLookup {
    lookup_presentable_frame(&mut sim.state, t_ms, window_ms, HOLD_MS)
}

fn assert_ready(sim: &Simulator, t_ms: i64, ctx: &str) {
    assert_ready_with(sim, t_ms, FRESHNESS_WINDOW_MS, ctx);
}

fn assert_ready_with(sim: &Simulator, t_ms: i64, window_ms: i64, ctx: &str) {
    match lookup_at_with(sim, t_ms, window_ms) {
        FrameLookup::Ready { .. } => {}
        FrameLookup::Stale { age_ms, ts_ms, .. } => panic!(
            "{ctx}: expected Ready at t={t_ms} (window={window_ms}), got Stale ts={ts_ms} age={age_ms} \
             buf={} encoded_gops={} seeks={} feeds={}",
            sim.state.decoded.len(),
            sim.state.encoded.gop_count(),
            sim.trace.seeks_issued(),
            sim.trace.feeds_issued(),
        ),
        FrameLookup::Buffering => panic!(
            "{ctx}: expected Ready at t={t_ms} (window={window_ms}), got Buffering \
             buf={} encoded_gops={} seeks={} feeds={}",
            sim.state.decoded.len(),
            sim.state.encoded.gop_count(),
            sim.trace.seeks_issued(),
            sim.trace.feeds_issued(),
        ),
    }
}

fn ready_age_within_frame(sim: &Simulator, t_ms: i64, ctx: &str) -> Result<i64, String> {
    match lookup_at_with(sim, t_ms, SINGLE_FRAME_DISPLAY_LAG_MS) {
        FrameLookup::Ready { ts_ms, .. } => Ok((t_ms - ts_ms).abs()),
        FrameLookup::Stale { age_ms, ts_ms, .. } => Err(format!(
            "{ctx}: frame older than one display frame at t={t_ms}: ts={ts_ms} age={age_ms} \
             buf={} encoded_gops={} seeks={} feeds={}",
            sim.state.decoded.len(),
            sim.state.encoded.gop_count(),
            sim.trace.seeks_issued(),
            sim.trace.feeds_issued(),
        )),
        FrameLookup::Buffering => Err(format!(
            "{ctx}: missed frame at t={t_ms}: Buffering \
             buf={} encoded_gops={} seeks={} feeds={}",
            sim.state.decoded.len(),
            sim.state.encoded.gop_count(),
            sim.trace.seeks_issued(),
            sim.trace.feeds_issued(),
        )),
    }
}

fn fast_scrub_nonreplaceable_seeks(sim: &Simulator) -> usize {
    let Some(observations) = sim.trace.observations.as_ref() else {
        return 0;
    };
    let high_speed_threshold = Config::defaults().high_speed_threshold;
    let mut fast_scrub = false;
    let mut count = 0usize;
    for observation in observations {
        match &observation.kind {
            ObservationKind::Event(EventTag::PlayheadChanged {
                scrubbing,
                playback_speed,
                ..
            }) => {
                fast_scrub = *scrubbing && *playback_speed >= high_speed_threshold;
            }
            ObservationKind::Action(ActionTag::Seek {
                replace_pending, ..
            }) if fast_scrub && !replace_pending => {
                count = count.saturating_add(1);
            }
            _ => {}
        }
    }
    count
}

fn moving_scrub_nonreplaceable_seeks(sim: &Simulator) -> usize {
    let Some(observations) = sim.trace.observations.as_ref() else {
        return 0;
    };
    let mut moving_scrub = false;
    let mut count = 0usize;
    for observation in observations {
        match &observation.kind {
            ObservationKind::Event(EventTag::PlayheadChanged {
                scrubbing,
                playback_speed,
                ..
            }) => {
                moving_scrub = *scrubbing && *playback_speed > 1.0;
            }
            ObservationKind::Action(ActionTag::Seek {
                replace_pending, ..
            }) if moving_scrub && !replace_pending => {
                count = count.saturating_add(1);
            }
            _ => {}
        }
    }
    count
}

fn unique_seek_targets_with_mode(sim: &Simulator, mode: &str) -> usize {
    let Some(observations) = sim.trace.observations.as_ref() else {
        return 0;
    };
    let mut targets: Vec<i64> = Vec::new();
    for observation in observations {
        if let ObservationKind::Action(ActionTag::Seek {
            target_ms,
            mode: seek_mode,
            ..
        }) = &observation.kind
            && seek_mode == mode
            && !targets.contains(target_ms)
        {
            targets.push(*target_ms);
        }
    }
    targets.len()
}

fn seek_actions_with_mode(sim: &Simulator, mode: &str) -> usize {
    let Some(observations) = sim.trace.observations.as_ref() else {
        return 0;
    };
    observations
        .iter()
        .filter(|observation| {
            matches!(
                &observation.kind,
                ObservationKind::Action(ActionTag::Seek {
                    mode: seek_mode,
                    ..
                }) if seek_mode == mode
            )
        })
        .count()
}

#[test]
fn scenario_01_cold_start_smooth_1x() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    for i in 0..600i64 {
        let t = i * 33;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
        if t > 1_500 && t < 28_000 {
            assert_ready(&sim, t, "smooth-1x");
        }
    }
    assert_eq!(
        sim.state.stats.gop_cancellations, 0,
        "smooth playback must not cancel mid-GOP"
    );
}

#[test]
fn scenario_02_smooth_2x() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    for i in 0..300i64 {
        let t = i * 67;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(67);
        if t > 1_500 && t < 18_000 {
            assert_ready(&sim, t, "smooth-2x");
        }
    }
}

#[test]
fn scenario_03_smooth_0_5x() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    for i in 0..600i64 {
        let t = i * 16;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(16);
        if t > 1_500 && t < 8_000 {
            assert_ready(&sim, t, "smooth-0.5x");
        }
    }
}

#[test]
fn scenario_04_click_seek_forward_small() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    // Play to 5000.
    for i in 0..151i64 {
        sim.inject(Event::PlayheadChanged {
            t_ms: i * 33,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
    }
    // Click-seek to 5500.
    sim.inject(Event::PlayheadChanged {
        t_ms: 5_500,
        scrubbing: false,
        playback_speed: 1.0,
    });
    let before_ms = sim.clock_ms;
    // Drive sim until Ready or 500 ms elapsed.
    let mut converged = false;
    for _ in 0..50 {
        sim.advance(10);
        if matches!(lookup_at(&sim, 5_500), FrameLookup::Ready { .. }) {
            converged = true;
            break;
        }
    }
    let elapsed = sim.clock_ms - before_ms;
    assert!(
        converged,
        "click-seek did not converge to Ready within {elapsed} ms; \
         buf={} seeks={} feeds={}",
        sim.state.decoded.len(),
        sim.trace.seeks_issued(),
        sim.trace.feeds_issued(),
    );
    assert!(
        elapsed <= 500,
        "click-seek convergence too slow: {elapsed} ms"
    );
}

#[test]
fn scenario_05_click_seek_forward_beyond_cache() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 60_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    // Play to 5000.
    for i in 0..151i64 {
        sim.inject(Event::PlayheadChanged {
            t_ms: i * 33,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
    }
    // Jump to 25_000 (far beyond cached encoded window).
    sim.inject(Event::PlayheadChanged {
        t_ms: 25_000,
        scrubbing: false,
        playback_speed: 1.0,
    });
    let before = sim.clock_ms;
    let mut converged = false;
    for _ in 0..100 {
        sim.advance(10);
        if matches!(lookup_at(&sim, 25_000), FrameLookup::Ready { .. }) {
            converged = true;
            break;
        }
    }
    let elapsed = sim.clock_ms - before;
    assert!(converged, "far click-seek didn't converge in {elapsed} ms");
    assert!(elapsed <= 1_000, "convergence took {elapsed} ms");
}

#[test]
fn scenario_06_click_seek_backward_within_encoded_cache() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    // Play to 10_000.
    for i in 0..303i64 {
        sim.inject(Event::PlayheadChanged {
            t_ms: i * 33,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
    }
    let seeks_before = sim.trace.seeks_issued();
    // Click backward to 8_000 (still within ENCODED_CACHE_BYTES window).
    sim.inject(Event::PlayheadChanged {
        t_ms: 8_000,
        scrubbing: false,
        playback_speed: 1.0,
    });
    let mut converged = false;
    for _ in 0..50 {
        sim.advance(10);
        if matches!(lookup_at(&sim, 8_000), FrameLookup::Ready { .. }) {
            converged = true;
            break;
        }
    }
    assert!(converged, "backward click-seek didn't converge to Ready");
    let seeks_after = sim.trace.seeks_issued();
    assert!(
        seeks_after - seeks_before <= 1,
        "backward seek inside encoded cache must not require network seek; got {} new seeks",
        seeks_after - seeks_before
    );
}

#[test]
fn scenario_07_click_seek_backward_beyond_cache() {
    // Use a tight encoded budget (~3 GOPs) so early playback content gets
    // dropped from the encoded cache by the time we scrub back.
    let timeline = Arc::new(VideoTimeline::build(&TimelineSpec::smooth_30fps(0, 60_000)));
    let mut sim = Simulator {
        state: crate::sm::WorkerState::new(20_000, 0, crate::sm::Config::defaults()),
        decoder: super::FakeDecoder::new(FakeDecoderConfig::default()),
        source: super::FakeSource::new(timeline, SourceConfig::default()),
        trace: super::InvariantTrace::recording(),
        clock_ms: 0,
        max_drain_iters: 200_000,
    };
    warmup(&mut sim, 1_500);
    for i in 0..900i64 {
        sim.inject(Event::PlayheadChanged {
            t_ms: i * 33,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
    }
    // After ~30s of playback with the tight budget, the GOP at 1_000 is
    // no longer in the encoded cache. Jumping back forces a fresh fetch.
    sim.inject(Event::PlayheadChanged {
        t_ms: 1_000,
        scrubbing: false,
        playback_speed: 1.0,
    });
    let mut converged = false;
    for _ in 0..200 {
        sim.advance(10);
        if matches!(lookup_at(&sim, 1_000), FrameLookup::Ready { .. }) {
            converged = true;
            break;
        }
    }
    assert!(
        converged,
        "far backward seek didn't converge; buf={} encoded_gops={} seeks={} feeds={}",
        sim.state.decoded.len(),
        sim.state.encoded.gop_count(),
        sim.trace.seeks_issued(),
        sim.trace.feeds_issued(),
    );
}

#[test]
fn scenario_08_scrub_storm() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    let scrub_targets = [
        2_000i64, 8_000, 3_500, 12_000, 5_500, 9_000, 4_000, 7_500, 2_500, 6_500,
    ];
    for &t in scrub_targets.iter().cycle().take(50) {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 1.0,
        });
        sim.advance(10);
    }
    sim.inject(Event::PlayheadChanged {
        t_ms: 6_500,
        scrubbing: false,
        playback_speed: 1.0,
    });
    let mut converged = false;
    for _ in 0..50 {
        sim.advance(10);
        if matches!(lookup_at(&sim, 6_500), FrameLookup::Ready { .. }) {
            converged = true;
            break;
        }
    }
    assert!(
        converged,
        "post-scrub settle did not become Ready within 500 ms; buf={} encoded_gops={} seeks={} feeds={}",
        sim.state.decoded.len(),
        sim.state.encoded.gop_count(),
        sim.trace.seeks_issued(),
        sim.trace.feeds_issued(),
    );
    let unique_seeks = sim.trace.unique_seek_targets();
    assert!(
        unique_seeks <= 12,
        "scrub-storm caused too many distinct seek targets ({unique_seeks})"
    );
    assert_eq!(
        sim.state.stats.preview_seeks_issued, 0,
        "active scrubbing should not request sparse preview frames"
    );
}

#[test]
fn scenario_09_recording_gap_mid_stream() {
    let mut spec = TimelineSpec::smooth_30fps(0, 12_000);
    spec.gaps = vec![(5_000, 8_000)];
    let mut sim = build(
        spec,
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    for i in 0..360i64 {
        let t = i * 33;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
    }
    // Each chunk_max_gops=1 fetch delivers one GOP, so playing through
    // 9 surviving GOPs (12s minus a 3s gap) is ~9 seeks. The actual
    // invariant being tested: no infinite seek loop at the gap.
    let gop_count = sim.state.encoded.gop_count() + sim.state.keyframes.len();
    assert!(
        sim.trace.seeks_issued() <= gop_count + 2,
        "gap-traversal seek count {} far exceeds GOP count {gop_count}",
        sim.trace.seeks_issued()
    );
    sim.trace.assert_no_no_op_decode_spin(50);
}

#[test]
fn scenario_10_slow_network_plus_reorder_delay() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            ..FakeDecoderConfig::default()
        },
        SourceConfig {
            seek_latency_ms: 200,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "h264".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 3_000);
    for i in 0..600i64 {
        let t = i * 33;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
        sim.advance(33);
        if t > 3_500 && t < 20_000 {
            match lookup_at(&sim, t) {
                FrameLookup::Ready { .. } => {}
                FrameLookup::Stale { age_ms, .. } if age_ms.abs() <= 200 => {}
                other => panic!(
                    "slow-net: lag too large at t={t}: {:?} buf={}",
                    discriminant(&other),
                    sim.state.decoded.len()
                ),
            }
        }
    }
}

#[test]
fn scenario_11_snapback_boundary_does_not_seek_livelock() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 10_000),
        FakeDecoderConfig::default(),
        SourceConfig {
            snap_small_forward_gaps_to_previous_gop: true,
            ..SourceConfig::default()
        },
        0,
    );
    warmup(&mut sim, 4_000);
    sim.trace.assert_no_forbidden_reseek();
    assert!(
        sim.trace.seeks_issued() <= 8,
        "snap-back source caused seek churn: {} seeks",
        sim.trace.seeks_issued()
    );
}

/// Dragging the seek head forward at 5x must feel like 5x playback: after
/// the scrub buffer is established, lookups should miss at most one frame
/// and the displayed frame must stay within one 30fps frame of the playhead.
#[test]
fn scenario_12_scrub_forward_5x_is_smooth() {
    let mut sim = build(
        TimelineSpec::smooth_30fps(0, 30_000),
        FakeDecoderConfig::default(),
        SourceConfig::default(),
        0,
    );
    warmup(&mut sim, 1_500);
    let cancellations_before = sim.state.stats.gop_cancellations;
    // 5x at 60 fps UI repaint ≈ 165 ms of video per tick. Step in 16 ms
    // wall increments so the simulator gets a chance to feed/decode
    // between PlayheadChanged events.
    let scrub_step_ms: i64 = 165;
    let wall_step_ms: i64 = 16;
    let mut t = 1_500i64;
    let mut missed = 0usize;
    let mut max_abs_age = 0i64;
    let mut first_miss: Option<String> = None;
    while t < 28_000 {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 1.0,
        });
        sim.advance(wall_step_ms);
        if t > 3_000 && t < 27_000 {
            match ready_age_within_frame(&sim, t, "scrub-5x-fwd") {
                Ok(age) => max_abs_age = max_abs_age.max(age),
                Err(msg) => {
                    missed = missed.saturating_add(1);
                    first_miss.get_or_insert(msg);
                }
            }
        }
        t += scrub_step_ms;
    }
    assert!(
        missed <= 1,
        "5x forward scrub missed too many frames ({missed}, max_abs_age={max_abs_age} ms): {}",
        first_miss.unwrap_or_else(|| "no miss detail".to_string())
    );
    assert_eq!(
        sim.state.stats.gop_cancellations, cancellations_before,
        "5x forward scrub should not cancel any in-flight GOP"
    );
    assert_eq!(
        sim.state.stats.preview_seeks_issued, 0,
        "forward scrub should fetch full GOPs, not keyframe previews"
    );
}

#[test]
fn scenario_13_buffered_forward_scrub_stays_within_one_frame() {
    let mut spec = TimelineSpec::smooth_30fps(0, 30_000);
    // Production VGS recordings in the regression trace use roughly
    // half-second GOPs. Use that cadence so the test catches planners that
    // chase the current GOP instead of prebuffering the next one.
    spec.gop_period_ms = 533;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            ..FakeDecoderConfig::default()
        },
        SourceConfig {
            seek_latency_ms: 20,
            chunk_max_gops: 1,
            pixel_dimensions: (1280, 720),
            codec: "h264".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_000);

    let scrub_step_ms: i64 = 67;
    let wall_step_ms: i64 = 16;
    let start_t = 2_000i64;
    let mut t = start_t;
    let mut missed = 0usize;
    let mut max_abs_age = 0i64;
    let mut first_miss: Option<String> = None;
    while t < 24_000 {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 1.0,
        });
        sim.advance(wall_step_ms);
        if t > start_t + 1_000 {
            match ready_age_within_frame(&sim, t, "buffered-forward-scrub") {
                Ok(age) => max_abs_age = max_abs_age.max(age),
                Err(msg) => {
                    missed = missed.saturating_add(1);
                    first_miss.get_or_insert(msg);
                }
            }
        }
        t += scrub_step_ms;
    }

    assert_eq!(
        missed,
        0,
        "buffered forward scrub missed frames after warmup (max_abs_age={max_abs_age} ms): {}",
        first_miss.unwrap_or_else(|| "no miss detail".to_string())
    );
    let traversed_gops = ((t - start_t) / 533) as usize + 1;
    assert!(
        sim.trace.unique_seek_targets() <= traversed_gops + 4,
        "buffered forward scrub issued too many distinct seek targets: {} for about {traversed_gops} GOPs",
        sim.trace.unique_seek_targets()
    );
    assert_eq!(
        sim.state.stats.preview_seeks_issued, 0,
        "buffered forward scrub should fetch full GOPs, not previews"
    );
}

#[test]
fn scenario_14_trace_burst_scrub_converges_to_latest_target() {
    let mut spec = TimelineSpec::smooth_30fps(0, 40_000);
    spec.gop_period_ms = 533;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 6,
            flush_wall_time_ms: 12,
        },
        SourceConfig {
            seek_latency_ms: 17,
            chunk_max_gops: 1,
            pixel_dimensions: (1280, 720),
            codec: "h264".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 1_500);

    // Extracted from the first multi-second bad run in /tmp/scrub.jsonl:
    // wall-clock deltas around 3888..4099 ms and the corresponding forward
    // playhead deltas. This is the production pattern that produced a long
    // Buffering/Stale run while VGS chased obsolete scrub positions.
    const TRACE_BURST: &[(i64, i64)] = &[
        (0, 0),
        (12, 533),
        (18, 1_391),
        (24, 2_257),
        (30, 3_360),
        (42, 4_216),
        (42, 5_070),
        (49, 5_714),
        (55, 6_786),
        (61, 7_428),
        (67, 8_073),
        (74, 8_711),
        (80, 8_923),
        (86, 9_350),
        (92, 9_563),
        (98, 9_777),
        (105, 9_988),
        (111, 10_192),
        (117, 10_361),
        (136, 10_499),
        (154, 10_625),
        (160, 11_036),
        (167, 11_463),
        (173, 11_888),
        (179, 12_313),
        (185, 12_740),
        (191, 13_378),
        (203, 14_016),
        (205, 14_655),
        (211, 15_080),
    ];
    let start_t = 5_000i64;
    let burst_start_clock = sim.clock_ms;
    let mut final_t = start_t;
    for &(wall, offset) in TRACE_BURST {
        let scheduled_clock = burst_start_clock + wall;
        if sim.clock_ms < scheduled_clock {
            sim.advance(scheduled_clock - sim.clock_ms);
        }
        final_t = start_t + offset;
        sim.inject(Event::PlayheadChanged {
            t_ms: final_t,
            scrubbing: true,
            playback_speed: 1.0,
        });
    }

    let mut converged = false;
    let converge_start_ms = sim.clock_ms;
    let mut converge_elapsed_ms = 0i64;
    let mut first_miss: Option<String> = None;
    for _ in 0..9 {
        sim.advance(16);
        match ready_age_within_frame(&sim, final_t, "trace-burst-scrub") {
            Ok(_) => {
                converged = true;
                converge_elapsed_ms = sim.clock_ms - converge_start_ms;
                break;
            }
            Err(msg) => {
                first_miss.get_or_insert(msg);
            }
        }
    }
    assert!(
        converged,
        "trace-shaped scrub burst did not converge to the latest target within 144 ms: {}",
        first_miss.unwrap_or_else(|| "no miss detail".to_string())
    );
    assert!(
        converge_elapsed_ms <= 144,
        "trace-shaped scrub burst converged too slowly: {converge_elapsed_ms} ms"
    );
    assert_eq!(
        sim.state.stats.preview_seeks_issued, 0,
        "trace-shaped scrub burst should use full GOPs, not previews"
    );
}

#[test]
fn scenario_15_trace_drag_does_not_freeze_during_active_scrub() {
    let mut spec = TimelineSpec::smooth_30fps(0, 80_000);
    spec.gop_period_ms = 533;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 6,
            flush_wall_time_ms: 12,
        },
        SourceConfig {
            seek_latency_ms: 17,
            chunk_max_gops: 1,
            pixel_dimensions: (1280, 720),
            codec: "h264".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 1_500);

    // First 80 active-scrub points from the latest /tmp/scrub.jsonl. The
    // production failure was a near-continuous Buffering run over this shape,
    // even though chunks were arriving and decoding.
    const TRACE_DRAG: &[(i64, i64)] = &[
        (0, 0),
        (10, 543),
        (16, 816),
        (23, 1_359),
        (29, 1_632),
        (35, 1_905),
        (47, 2_132),
        (53, 2_341),
        (59, 2_609),
        (63, 2_882),
        (69, 3_152),
        (75, 3_695),
        (82, 3_968),
        (88, 4_238),
        (94, 4_784),
        (100, 5_327),
        (107, 5_873),
        (116, 6_143),
        (122, 6_411),
        (128, 6_669),
        (134, 6_939),
        (140, 7_207),
        (152, 7_426),
        (170, 7_592),
        (192, 7_734),
        (198, 8_002),
        (220, 8_247),
        (227, 8_397),
        (233, 8_609),
        (240, 8_879),
        (252, 9_119),
        (265, 9_308),
        (277, 9_474),
        (290, 9_642),
        (296, 9_843),
        (303, 10_106),
        (315, 11_195),
        (325, 11_733),
        (344, 11_947),
        (357, 12_113),
        (369, 12_273),
        (376, 12_768),
        (382, 13_311),
        (388, 13_584),
        (401, 13_837),
        (413, 14_005),
        (419, 14_206),
        (428, 14_454),
        (434, 14_997),
        (441, 15_540),
        (448, 15_813),
        (454, 16_086),
        (466, 16_313),
        (498, 16_463),
        (506, 16_611),
        (515, 17_414),
        (521, 17_957),
        (527, 18_230),
        (534, 18_501),
        (538, 19_317),
        (549, 19_589),
        (556, 19_862),
        (569, 20_097),
        (575, 20_263),
        (595, 20_625),
        (601, 20_890),
        (607, 21_706),
        (618, 22_249),
        (625, 22_522),
        (631, 23_065),
        (637, 23_611),
        (644, 24_154),
        (644, 24_424),
        (660, 24_664),
        (666, 24_873),
        (673, 25_110),
        (679, 25_383),
        (685, 25_926),
        (691, 26_472),
        (698, 26_742),
    ];

    let start_t = 5_000i64;
    let burst_start_clock = sim.clock_ms;
    let mut idx = 0usize;
    let mut current_t = start_t;
    let mut miss_start: Option<i64> = None;
    let mut longest_miss = 0i64;
    let sample_end = TRACE_DRAG.last().unwrap().0 + 300;
    let mut sample_wall = 0i64;
    while sample_wall <= sample_end {
        while idx < TRACE_DRAG.len() && TRACE_DRAG[idx].0 <= sample_wall {
            let scheduled_clock = burst_start_clock + TRACE_DRAG[idx].0;
            if sim.clock_ms < scheduled_clock {
                sim.advance(scheduled_clock - sim.clock_ms);
            }
            current_t = start_t + TRACE_DRAG[idx].1;
            let playback_speed = if idx > 0 {
                let dt_ms = (TRACE_DRAG[idx].0 - TRACE_DRAG[idx - 1].0).max(1);
                let dv_ms = (TRACE_DRAG[idx].1 - TRACE_DRAG[idx - 1].1).abs();
                (dv_ms as f32 / dt_ms as f32).max(1.0)
            } else {
                1.0
            };
            sim.inject(Event::PlayheadChanged {
                t_ms: current_t,
                scrubbing: true,
                playback_speed,
            });
            idx += 1;
        }

        let scheduled_clock = burst_start_clock + sample_wall;
        if sim.clock_ms < scheduled_clock {
            sim.advance(scheduled_clock - sim.clock_ms);
        }
        if sample_wall >= 300 {
            match lookup_at_with(&sim, current_t, FAST_SCRUB_FRESHNESS_WINDOW_MS) {
                FrameLookup::Ready { .. } => {
                    if let Some(start) = miss_start.take() {
                        longest_miss = longest_miss.max(sample_wall - start);
                    }
                }
                FrameLookup::Stale { .. } | FrameLookup::Buffering => {
                    miss_start.get_or_insert(sample_wall);
                }
            }
        }
        sample_wall += 16;
    }
    if let Some(start) = miss_start {
        longest_miss = longest_miss.max(sample_end - start);
    }

    assert!(
        longest_miss <= 250,
        "trace-shaped active scrub froze for {longest_miss} ms"
    );
    assert_eq!(
        fast_scrub_nonreplaceable_seeks(&sim),
        0,
        "fast trace-shaped scrub emitted non-replaceable seeks"
    );
}

#[test]
fn scenario_16_remote_h265_fast_scrub_does_not_spam_preview_requests() {
    let mut spec = TimelineSpec::smooth_30fps(0, 120_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 800;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 50,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_000);

    // Remote trace shape: high-speed direct manipulation over 2s H.265 GOPs.
    // Preview frames were observed to add server load without making this
    // path smooth, so the worker should stick to full GOP fetches and collapse
    // nearby targets to learned GOP boundaries.
    const REMOTE_DRAG: &[(i64, i64)] = &[
        (0, 0),
        (10, 543),
        (16, 816),
        (23, 1_359),
        (29, 1_632),
        (35, 1_905),
        (47, 2_132),
        (53, 2_341),
        (59, 2_609),
        (63, 2_882),
        (69, 3_152),
        (75, 3_695),
        (82, 3_968),
        (88, 4_238),
        (94, 4_784),
        (100, 5_327),
        (107, 5_873),
        (116, 6_143),
        (122, 6_411),
        (128, 6_669),
        (134, 6_939),
        (140, 7_207),
        (152, 7_426),
        (170, 7_592),
        (192, 7_734),
        (198, 8_002),
        (220, 8_247),
        (227, 8_397),
        (233, 8_609),
        (240, 8_879),
        (252, 9_119),
        (265, 9_308),
        (277, 9_474),
        (290, 9_642),
        (296, 9_843),
        (303, 10_106),
        (315, 11_195),
        (325, 11_733),
        (344, 11_947),
        (357, 12_113),
    ];

    let start_t = 10_000i64;
    let burst_start_clock = sim.clock_ms;
    let seeks_before_drag = sim.trace.seeks_issued();
    let mut idx = 0usize;
    let mut current_t = start_t;
    let mut miss_start: Option<i64> = None;
    let mut longest_miss = 0i64;
    let sample_end = REMOTE_DRAG.last().unwrap().0 + 500;
    let mut sample_wall = 0i64;
    while sample_wall <= sample_end {
        while idx < REMOTE_DRAG.len() && REMOTE_DRAG[idx].0 <= sample_wall {
            let scheduled_clock = burst_start_clock + REMOTE_DRAG[idx].0;
            if sim.clock_ms < scheduled_clock {
                sim.advance(scheduled_clock - sim.clock_ms);
            }
            current_t = start_t + REMOTE_DRAG[idx].1;
            let playback_speed = if idx > 0 {
                let dt_ms = (REMOTE_DRAG[idx].0 - REMOTE_DRAG[idx - 1].0).max(1);
                let dv_ms = (REMOTE_DRAG[idx].1 - REMOTE_DRAG[idx - 1].1).abs();
                (dv_ms as f32 / dt_ms as f32).max(1.0)
            } else {
                1.0
            };
            sim.inject(Event::PlayheadChanged {
                t_ms: current_t,
                scrubbing: true,
                playback_speed,
            });
            idx += 1;
        }

        let scheduled_clock = burst_start_clock + sample_wall;
        if sim.clock_ms < scheduled_clock {
            sim.advance(scheduled_clock - sim.clock_ms);
        }
        if sample_wall >= 300 {
            match lookup_at_with(&sim, current_t, FAST_SCRUB_FRESHNESS_WINDOW_MS) {
                FrameLookup::Ready { .. } => {
                    if let Some(start) = miss_start.take() {
                        longest_miss = longest_miss.max(sample_wall - start);
                    }
                }
                FrameLookup::Stale { .. } | FrameLookup::Buffering => {
                    miss_start.get_or_insert(sample_wall);
                }
            }
        }
        sample_wall += 16;
    }
    if let Some(start) = miss_start {
        longest_miss = longest_miss.max(sample_end - start);
    }

    let traversed_gops =
        ((REMOTE_DRAG.last().unwrap().1 - REMOTE_DRAG.first().unwrap().1) / 2_000) as usize + 1;
    assert_eq!(
        seek_actions_with_mode(&sim, "NearestKeyframePreview"),
        0,
        "remote H.265 fast scrub should not issue preview seeks"
    );
    let unique_full_targets = unique_seek_targets_with_mode(&sim, "FullGop");
    assert!(
        unique_full_targets <= traversed_gops + 4,
        "remote H.265 fast scrub should coalesce full GOP seeks: unique_full_targets={unique_full_targets} traversed_gops={traversed_gops}"
    );
    assert!(
        sim.trace.seeks_issued() <= seeks_before_drag + (traversed_gops + 2) * 2,
        "remote H.265 fast scrub chased too many network targets: before={} after={} longest_miss={longest_miss}ms",
        seeks_before_drag,
        sim.trace.seeks_issued(),
    );

    sim.inject(Event::PlayheadChanged {
        t_ms: current_t,
        scrubbing: false,
        playback_speed: 1.0,
    });
    sim.advance(900);
    assert_ready_with(
        &sim,
        current_t,
        FAST_SCRUB_FRESHNESS_WINDOW_MS,
        "remote-h265-settled-after-fast-scrub",
    );
}

#[test]
fn scenario_17_remote_h265_slow_and_fast_scrubs_do_not_preview() {
    let mut spec = TimelineSpec::smooth_30fps(0, 60_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 800;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 20,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_000);

    let start_t = 8_000i64;
    let mut t = start_t;
    let end_t = start_t + 10_000;
    while t <= end_t {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: if t < start_t + 4_000 { 4.0 } else { 16.0 },
        });
        sim.advance(16);
        t += 256;
    }

    let traversed_gops = ((end_t - start_t) / 2_000) as usize + 1;
    assert_eq!(
        seek_actions_with_mode(&sim, "NearestKeyframePreview"),
        0,
        "remote H.265 scrubs should not issue preview seeks"
    );
    let unique_full_targets = unique_seek_targets_with_mode(&sim, "FullGop");
    assert!(
        unique_full_targets <= traversed_gops + 3,
        "remote H.265 full GOP targets should be coalesced by GOP: unique_full_targets={unique_full_targets} traversed_gops={traversed_gops}"
    );
}

#[test]
fn scenario_18_remote_h265_scrub_settles_without_preview_stubs() {
    let mut spec = TimelineSpec::smooth_30fps(0, 60_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 800;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 20,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_000);

    sim.inject(Event::PlayheadChanged {
        t_ms: 10_900,
        scrubbing: true,
        playback_speed: 16.0,
    });
    sim.advance(80);
    assert_eq!(
        seek_actions_with_mode(&sim, "NearestKeyframePreview"),
        0,
        "remote H.265 scrub should not seed preview-only GOPs"
    );

    sim.inject(Event::PlayheadChanged {
        t_ms: 12_500,
        scrubbing: false,
        playback_speed: 1.0,
    });
    sim.advance(1_000);
    assert_ready_with(
        &sim,
        12_500,
        SINGLE_FRAME_DISPLAY_LAG_MS,
        "remote-h265-full-gop-settled-fill",
    );
}

#[test]
fn scenario_19_remote_h265_6x_playback_keeps_decode_runway() {
    let mut spec = TimelineSpec::smooth_30fps(0, 60_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 1_600;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 20,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_500);

    let mut t = 2_000i64;
    let mut miss_start: Option<i64> = None;
    let mut longest_miss = 0i64;
    let mut first_miss: Option<String> = None;
    for wall_elapsed in (0..=2_000i64).step_by(16) {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 6.0,
        });
        sim.advance(16);

        match ready_age_within_frame(&sim, t, "remote-h265-6x-playback") {
            Ok(_) => {
                if let Some(start) = miss_start.take() {
                    longest_miss = longest_miss.max(wall_elapsed - start);
                }
            }
            Err(msg) => {
                first_miss.get_or_insert(msg);
                miss_start.get_or_insert(wall_elapsed);
            }
        }
        t += 96;
    }
    if let Some(start) = miss_start {
        longest_miss = longest_miss.max(2_000 - start);
    }

    assert!(
        longest_miss <= 250,
        "remote H.265 6x playback lost display-ready coverage for {longest_miss} ms: {}",
        first_miss.unwrap_or_else(|| "no miss detail".to_string())
    );
}

#[test]
fn scenario_20_remote_h265_moving_scrub_seeks_are_replaceable() {
    let mut spec = TimelineSpec::smooth_30fps(0, 60_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 1_600;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 80,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_500);

    let start_t = 12_000i64;
    let mut t = start_t;
    for _ in 0..40 {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 4.0,
        });
        sim.advance(16);
        t += 64;
    }

    assert_eq!(
        moving_scrub_nonreplaceable_seeks(&sim),
        0,
        "active scrub seeks should be replaceable even below the fast-scrub threshold"
    );
}

#[test]
fn scenario_21_remote_h265_uncancelable_scrub_responses_are_decoded() {
    let mut spec = TimelineSpec::smooth_30fps(0, 300_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 2_400;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 24,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: true,
        },
        0,
    );
    warmup(&mut sim, 2_500);

    let feeds_before = sim.trace.feeds_issued();
    let mut t = 50_000i64;
    for _ in 0..36 {
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 75.0,
        });
        sim.advance(16);
        t += 1_200;
    }

    assert!(
        sim.trace.feeds_issued() > feeds_before,
        "remote scrub should decode useful stale full-GOP responses instead of only chasing newer seek targets"
    );
}

#[test]
fn scenario_22_seek_then_play_timebase_rate_does_not_freeze() {
    let mut spec = TimelineSpec::smooth_30fps(0, 60_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 1_600;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 24,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((900_000, 27_000_000)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_500);

    let mut t = 12_100i64;
    sim.inject(Event::PlayheadChanged {
        t_ms: t,
        scrubbing: true,
        playback_speed: 120.0,
    });
    sim.advance(64);
    sim.inject(Event::PlayheadChanged {
        t_ms: t,
        scrubbing: false,
        playback_speed: 1.0,
    });

    let mut longest_miss = 0i64;
    let mut miss_start: Option<i64> = None;
    let mut first_miss: Option<String> = None;
    for wall_elapsed in (0..=2_000i64).step_by(16) {
        sim.advance(16);
        match presentable_lookup_at_with(&mut sim, t, FRESHNESS_WINDOW_MS) {
            FrameLookup::Ready { .. } => {
                if let Some(start) = miss_start.take() {
                    longest_miss = longest_miss.max(wall_elapsed - start);
                }
            }
            FrameLookup::Stale { ts_ms, age_ms, .. } => {
                let msg = format!("stale ts={ts_ms} age={age_ms} t={t}");
                first_miss.get_or_insert(msg);
                miss_start.get_or_insert(wall_elapsed);
            }
            FrameLookup::Buffering => {
                first_miss.get_or_insert(format!(
                    "buffering t={t} decoded={} presentation={} seeks={} feeds={}",
                    sim.state.decoded.len(),
                    sim.state.presentation.len(),
                    sim.trace.seeks_issued(),
                    sim.trace.feeds_issued(),
                ));
                miss_start.get_or_insert(wall_elapsed);
            }
        }
        t += 16;
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: 1.0,
        });
    }
    if let Some(start) = miss_start {
        longest_miss = longest_miss.max(2_000 - start);
    }

    assert!(
        longest_miss <= 250,
        "seek-then-play froze for {longest_miss} ms: {}",
        first_miss.unwrap_or_else(|| "no miss detail".to_string())
    );
}

#[test]
fn scenario_23_remote_h265_4x_playback_has_no_60hz_duplicates() {
    let mut spec = TimelineSpec::smooth_30fps(0, 90_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 2_400;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 24,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 2_500);

    let start_t = 2_000i64;
    let interval_ms = 16i64;
    let speed = 4i64;
    let settle_ms = 1_000i64;
    let duration_ms = 5_000i64;
    let mut last_ready_ts: Option<i64> = None;
    let mut duplicates = 0u32;
    let mut first_duplicate: Option<String> = None;

    for wall_elapsed in (0..=duration_ms).step_by(interval_ms as usize) {
        let t = start_t.saturating_add(wall_elapsed.saturating_mul(speed));
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: false,
            playback_speed: speed as f32,
        });
        sim.advance(interval_ms);

        let lookup = presentable_lookup_at_with(&mut sim, t, FRESHNESS_WINDOW_MS);
        if wall_elapsed < settle_ms {
            continue;
        }
        match lookup {
            FrameLookup::Ready { ts_ms, .. } => {
                if last_ready_ts == Some(ts_ms) {
                    duplicates = duplicates.saturating_add(1);
                    first_duplicate.get_or_insert_with(|| {
                        format!(
                            "wall_elapsed={wall_elapsed} t={t} repeated_ts={ts_ms} \
                             decoded={} presentation={} seeks={} feeds={}",
                            sim.state.decoded.len(),
                            sim.state.presentation.len(),
                            sim.trace.seeks_issued(),
                            sim.trace.feeds_issued(),
                        )
                    });
                }
                last_ready_ts = Some(ts_ms);
            }
            FrameLookup::Stale { ts_ms, age_ms, .. } => panic!(
                "remote H.265 4x/60Hz playback went stale after settle: \
                 wall_elapsed={wall_elapsed} t={t} ts={ts_ms} age={age_ms} \
                 decoded={} presentation={} seeks={} feeds={}",
                sim.state.decoded.len(),
                sim.state.presentation.len(),
                sim.trace.seeks_issued(),
                sim.trace.feeds_issued(),
            ),
            FrameLookup::Buffering => panic!(
                "remote H.265 4x/60Hz playback buffered after settle: \
                 wall_elapsed={wall_elapsed} t={t} decoded={} presentation={} seeks={} feeds={}",
                sim.state.decoded.len(),
                sim.state.presentation.len(),
                sim.trace.seeks_issued(),
                sim.trace.feeds_issued(),
            ),
        }
    }

    assert_eq!(
        duplicates,
        0,
        "remote H.265 4x/60Hz playback repeated displayed timestamps: {}",
        first_duplicate.unwrap_or_else(|| "no duplicate detail".to_string())
    );
}

#[test]
fn scenario_24_remote_h265_4x_forward_scrub_has_no_60hz_duplicates() {
    let mut spec = TimelineSpec::smooth_30fps(0, 90_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 2_400;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 24,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 3_000);

    let start_t = 3_000i64;
    let interval_ms = 16i64;
    let speed = 4i64;
    let settle_ms = 750i64;
    let duration_ms = 5_000i64;
    let mut last_ready_ts: Option<i64> = None;
    let mut duplicates = 0u32;
    let mut first_duplicate: Option<String> = None;

    for wall_elapsed in (0..=duration_ms).step_by(interval_ms as usize) {
        let t = start_t.saturating_add(wall_elapsed.saturating_mul(speed));
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: speed as f32,
        });
        sim.advance(interval_ms);

        let lookup = presentable_lookup_at_with(&mut sim, t, MOVING_SCRUB_FRESHNESS_WINDOW_MS);
        if wall_elapsed < settle_ms {
            continue;
        }
        match lookup {
            FrameLookup::Ready { ts_ms, .. } => {
                if last_ready_ts == Some(ts_ms) {
                    duplicates = duplicates.saturating_add(1);
                    first_duplicate.get_or_insert_with(|| {
                        format!(
                            "wall_elapsed={wall_elapsed} t={t} repeated_ts={ts_ms} \
                             decoded={} presentation={} seeks={} feeds={}",
                            sim.state.decoded.len(),
                            sim.state.presentation.len(),
                            sim.trace.seeks_issued(),
                            sim.trace.feeds_issued(),
                        )
                    });
                }
                last_ready_ts = Some(ts_ms);
            }
            FrameLookup::Stale { ts_ms, age_ms, .. } => panic!(
                "remote H.265 4x/60Hz forward scrub went stale after settle: \
                 wall_elapsed={wall_elapsed} t={t} ts={ts_ms} age={age_ms} \
                 decoded={} presentation={} seeks={} feeds={}",
                sim.state.decoded.len(),
                sim.state.presentation.len(),
                sim.trace.seeks_issued(),
                sim.trace.feeds_issued(),
            ),
            FrameLookup::Buffering => panic!(
                "remote H.265 4x/60Hz forward scrub buffered after settle: \
                 wall_elapsed={wall_elapsed} t={t} decoded={} presentation={} seeks={} feeds={}",
                sim.state.decoded.len(),
                sim.state.presentation.len(),
                sim.trace.seeks_issued(),
                sim.trace.feeds_issued(),
            ),
        }
    }

    assert_eq!(
        duplicates,
        0,
        "remote H.265 4x/60Hz forward scrub repeated displayed timestamps: {}",
        first_duplicate.unwrap_or_else(|| "no duplicate detail".to_string())
    );
}

#[test]
fn scenario_25_trace_shaped_fast_forward_scrub_has_no_long_pause() {
    let mut spec = TimelineSpec::smooth_30fps(0, 90_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 2_400;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 150,
            chunk_max_gops: 1,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: true,
        },
        0,
    );
    warmup(&mut sim, 3_000);

    // Extracted from the long active-scrub pause in /tmp/lag.jsonl:
    // wall-clock delta ms, playhead delta ms from the start of the drag.
    let drag: &[(i64, i64)] = &[
        (0, 0),
        (4, 29),
        (10, 67),
        (18, 90),
        (23, 119),
        (29, 142),
        (35, 172),
        (42, 195),
        (48, 222),
        (54, 251),
        (60, 280),
        (67, 303),
        (73, 339),
        (79, 377),
        (85, 406),
        (92, 451),
        (98, 499),
        (104, 548),
        (110, 602),
        (117, 660),
        (123, 719),
        (129, 753),
        (135, 794),
        (142, 838),
        (148, 870),
        (161, 918),
        (184, 988),
        (207, 1105),
        (230, 1263),
        (253, 1416),
        (276, 1639),
        (299, 1777),
        (305, 1816),
        (310, 1833),
        (317, 1851),
        (323, 1862),
        (329, 1880),
        (335, 1897),
        (342, 1909),
        (348, 1939),
        (354, 1969),
        (360, 2007),
        (367, 2031),
        (373, 2080),
        (379, 2125),
        (386, 2163),
        (392, 2200),
        (398, 2233),
        (404, 2274),
        (410, 2303),
        (417, 2332),
        (423, 2367),
        (429, 2391),
        (435, 2429),
        (442, 2459),
        (448, 2482),
        (454, 2506),
        (460, 2529),
        (467, 2547),
        (473, 2570),
        (479, 2581),
        (486, 2599),
        (492, 2622),
        (505, 2662),
        (528, 2757),
        (551, 2931),
        (574, 3090),
        (597, 3211),
        (620, 3365),
        (643, 3544),
        (666, 3684),
        (689, 3820),
        (692, 3855),
        (698, 3891),
        (704, 3937),
        (710, 3999),
        (717, 4064),
        (723, 4153),
        (729, 4244),
        (735, 4340),
        (742, 4471),
        (748, 4556),
        (754, 4641),
        (760, 4762),
        (767, 4818),
        (773, 4865),
        (779, 4910),
        (785, 4945),
        (792, 4968),
        (798, 4992),
        (804, 5009),
        (810, 5038),
        (817, 5055),
        (823, 5085),
        (829, 5114),
        (836, 5149),
        (842, 5188),
        (848, 5233),
        (854, 5268),
        (860, 5315),
        (867, 5354),
        (878, 5392),
        (901, 5518),
        (924, 5618),
        (947, 5665),
        (970, 5788),
        (973, 5840),
        (979, 5897),
        (985, 5959),
        (992, 6007),
        (998, 6058),
        (1004, 6103),
        (1010, 6156),
        (1017, 6174),
        (1023, 6214),
        (1029, 6237),
        (1035, 6271),
        (1042, 6294),
        (1048, 6321),
        (1054, 6350),
        (1061, 6373),
        (1067, 6403),
        (1073, 6432),
        (1079, 6461),
        (1085, 6479),
        (1092, 6508),
        (1098, 6531),
        (1104, 6570),
        (1110, 6605),
        (1117, 6644),
        (1123, 6705),
        (1129, 6761),
        (1135, 6855),
        (1151, 7005),
        (1174, 7256),
        (1197, 7363),
        (1220, 7508),
        (1243, 7683),
        (1266, 7875),
        (1289, 8136),
        (1312, 8328),
        (1321, 8364),
        (1343, 8562),
        (1366, 8715),
        (1389, 8884),
        (1413, 9076),
        (1435, 9233),
        (1458, 9466),
    ];

    let start_t = 23_000i64;
    let settle_ms = 300i64;
    let mut prev_wall = 0i64;
    let mut prev_offset = 0i64;
    let mut last_displayed_ts: Option<i64> = None;
    let mut max_no_update_span = 0i64;
    let mut no_update_start: Option<i64> = None;
    let mut max_lag = 0i64;

    for &(wall_elapsed, offset) in drag {
        let wall_delta = wall_elapsed.saturating_sub(prev_wall).max(0);
        let offset_delta = offset.saturating_sub(prev_offset).abs();
        let speed = if wall_delta > 0 {
            (offset_delta as f32 / wall_delta as f32).max(1.0)
        } else {
            1.0
        };
        let t = start_t.saturating_add(offset);
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: speed,
        });
        sim.advance(wall_delta);

        let window = if sim.state.playback_speed >= Config::defaults().high_speed_threshold {
            FAST_SCRUB_FRESHNESS_WINDOW_MS
        } else {
            MOVING_SCRUB_FRESHNESS_WINDOW_MS
        };
        let lookup = presentable_lookup_at_with(&mut sim, t, window);
        if wall_elapsed >= settle_ms {
            let displayed_ts = match lookup {
                FrameLookup::Ready { ts_ms, .. } => Some(ts_ms),
                FrameLookup::Stale { ts_ms, age_ms, .. }
                    if speed > 1.0
                        && age_ms >= 0
                        && last_displayed_ts.is_none_or(|last| ts_ms > last) =>
                {
                    Some(ts_ms)
                }
                FrameLookup::Stale { .. } | FrameLookup::Buffering => None,
            };
            if let Some(ts_ms) = displayed_ts
                && last_displayed_ts != Some(ts_ms)
            {
                if let Some(started) = no_update_start.take() {
                    max_no_update_span = max_no_update_span.max(wall_elapsed - started);
                }
                max_lag = max_lag.max(t.saturating_sub(ts_ms).max(0));
                last_displayed_ts = Some(ts_ms);
            } else {
                no_update_start.get_or_insert(wall_elapsed);
            }
        }
        prev_wall = wall_elapsed;
        prev_offset = offset;
    }
    if let Some(started) = no_update_start {
        max_no_update_span = max_no_update_span.max(drag.last().unwrap().0 - started);
    }

    assert!(
        max_no_update_span <= 100,
        "trace-shaped fast scrub held the same displayed frame for {max_no_update_span}ms; \
         decoded={} presentation={} seeks={} feeds={}",
        sim.state.decoded.len(),
        sim.state.presentation.len(),
        sim.trace.seeks_issued(),
        sim.trace.feeds_issued(),
    );
    assert!(
        max_lag <= FAST_SCRUB_FRESHNESS_WINDOW_MS,
        "trace-shaped fast scrub exceeded fast-scrub lag window: {max_lag}ms"
    );
}

#[test]
fn scenario_26_trace_shaped_slow_reverse_scrub_has_no_long_pause() {
    let mut spec = TimelineSpec::smooth_30fps(0, 90_000);
    spec.gop_period_ms = 2_000;
    spec.frame_bytes = 2_400;
    spec.keyframe_bytes = 96 * 1024;
    let mut sim = build(
        spec,
        FakeDecoderConfig {
            reorder_delay_frames: 2,
            decode_wall_time_ms: 7,
            flush_wall_time_ms: 15,
        },
        SourceConfig {
            seek_latency_ms: 0,
            chunk_max_gops: 6,
            pixel_dimensions: (1920, 1080),
            codec: "hvc1.1.6.L123.00".to_string(),
            frame_rate: Some((30, 1)),
            snap_small_forward_gaps_to_previous_gop: false,
            replaceable_requests_survive_until_response: false,
        },
        0,
    );
    warmup(&mut sim, 3_000);

    let start_t = 6_190i64;
    sim.inject(Event::PlayheadChanged {
        t_ms: start_t,
        scrubbing: false,
        playback_speed: 1.0,
    });
    sim.advance(1_000);

    // Extracted from the slow reverse scrub pause in /tmp/back.jsonl.
    let drag: &[(i64, i64)] = &[
        (0, 0),
        (18, -7),
        (35, -29),
        (45, -34),
        (71, -79),
        (97, -93),
        (123, -98),
        (149, -105),
        (175, -128),
        (183, -137),
        (311, -141),
        (373, -142),
        (389, -150),
        (395, -163),
        (406, -172),
        (436, -204),
        (459, -208),
        (482, -237),
        (505, -291),
        (528, -332),
        (544, -337),
        (551, -340),
        (574, -342),
        (589, -345),
        (601, -348),
        (608, -352),
        (620, -355),
        (635, -362),
        (658, -385),
        (682, -421),
        (706, -453),
        (730, -462),
        (898, -462),
    ];

    let settle_ms = 200i64;
    let mut prev_wall = 0i64;
    let mut prev_offset = 0i64;
    let mut last_motion_wall = 0i64;
    let mut last_displayed_ts: Option<i64> = None;
    let mut max_no_update_span = 0i64;
    let mut no_update_start: Option<i64> = None;
    let mut max_no_update_detail = String::new();

    for &(wall_elapsed, offset) in drag {
        let wall_delta = wall_elapsed.saturating_sub(prev_wall).max(0);
        let target_moved = offset != prev_offset;
        if target_moved {
            last_motion_wall = wall_elapsed;
        }
        let t = start_t.saturating_add(offset);
        sim.inject(Event::PlayheadChanged {
            t_ms: t,
            scrubbing: true,
            playback_speed: 1.0,
        });
        sim.advance(wall_delta);

        let lookup =
            lookup_presentable_frame(&mut sim.state, t, SCRUB_FRESHNESS_WINDOW_MS, KEEP_BEHIND_MS);
        if wall_elapsed >= settle_ms {
            let displayed_ts = match lookup {
                FrameLookup::Ready { ts_ms, .. } => Some(ts_ms),
                FrameLookup::Stale { ts_ms, .. }
                    if last_displayed_ts.is_none_or(|last| ts_ms < last) =>
                {
                    Some(ts_ms)
                }
                FrameLookup::Stale { .. } | FrameLookup::Buffering => None,
            };
            if let Some(ts_ms) = displayed_ts
                && last_displayed_ts != Some(ts_ms)
            {
                if let Some(started) = no_update_start.take() {
                    let span = wall_elapsed - started;
                    if span > max_no_update_span {
                        max_no_update_span = span;
                        max_no_update_detail = format!(
                            "start={started} end={wall_elapsed} t={t} displayed={ts_ms} last_before={:?}",
                            last_displayed_ts
                        );
                    }
                }
                last_displayed_ts = Some(ts_ms);
            } else {
                if target_moved {
                    no_update_start.get_or_insert(wall_elapsed);
                }
            }
        }
        prev_wall = wall_elapsed;
        prev_offset = offset;
    }
    if let Some(started) = no_update_start {
        let span = last_motion_wall.saturating_sub(started);
        if span > max_no_update_span {
            max_no_update_span = span;
            max_no_update_detail = format!(
                "start={started} end={} last_displayed={:?}",
                last_motion_wall, last_displayed_ts
            );
        }
    }

    assert!(
        max_no_update_span <= 160,
        "trace-shaped slow reverse scrub held the same displayed frame for {max_no_update_span}ms ({max_no_update_detail}); \
         decoded={} presentation={} seeks={} feeds={} dependency_drops={}",
        sim.state.decoded.len(),
        sim.state.presentation.len(),
        sim.trace.seeks_issued(),
        sim.trace.feeds_issued(),
        sim.state.stats.dependency_frames_dropped,
    );
    assert!(
        sim.trace.seeks_issued() <= 1,
        "cached reverse scrub should not chase network seeks; seeks={}",
        sim.trace.seeks_issued(),
    );
    assert_eq!(
        sim.state.stats.dependency_frames_dropped, 0,
        "active reverse scrub must materialize reference-decoded frames for preview"
    );
}

fn discriminant(lookup: &FrameLookup) -> &'static str {
    match lookup {
        FrameLookup::Ready { .. } => "Ready",
        FrameLookup::Stale { .. } => "Stale",
        FrameLookup::Buffering => "Buffering",
    }
}

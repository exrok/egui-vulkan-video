use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use eframe::{egui, egui_wgpu, wgpu};
use egui_vulkan_video::Nv12Display;
use gpu_video::{
    EncodedInputChunk, VulkanDevice, WgpuDecodedTexture, WgpuOutputPoolConfig,
    parameters::DecoderParameters,
};

fn main() -> eframe::Result {
    let config = Config::parse().unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });

    let bytestream = h265_bytestream(&config.input).map_err(app_creation_error)?;
    let (bootstrap, setup) = egui_vulkan_video::bootstrap().map_err(app_creation_error)?;
    let vulkan_device = Arc::clone(&bootstrap.vulkan_device);

    let mut native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("NV12 render perf")
            .with_inner_size([1280.0, 820.0]),
        ..Default::default()
    };
    native_options.wgpu_options.present_mode = wgpu::PresentMode::AutoNoVsync;
    native_options.wgpu_options.desired_maximum_frame_latency = Some(2);
    native_options.wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::Existing(setup);

    eframe::run_native(
        "NV12 render perf",
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(RenderPerfApp::new(
                cc,
                config,
                bytestream,
                vulkan_device,
            )))
        }),
    )
}

fn app_creation_error(err: anyhow::Error) -> eframe::Error {
    eframe::Error::AppCreation(Box::new(std::io::Error::other(err.to_string())))
}

#[derive(Debug, Clone)]
struct Config {
    input: PathBuf,
    max_frames: usize,
    copies: usize,
    mode: RenderMode,
    workload: Workload,
    decoder: DecoderKind,
    seek_frames: usize,
    sync_gpu: bool,
    reset_display: bool,
}

impl Config {
    fn parse() -> anyhow::Result<Self> {
        let mut input = PathBuf::from("/tmp/test.mkv");
        let mut max_frames = 120usize;
        let mut copies = 1usize;
        let mut mode = RenderMode::Direct;
        let mut workload = Workload::Playthrough;
        let mut decoder = DecoderKind::Pooled;
        let mut seek_frames = 16usize;
        let mut sync_gpu = true;
        let mut reset_display = false;

        let mut args = std::env::args().skip(1).peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    println!(
                        "usage: nv12-render-perf [INPUT.mkv|INPUT.h265] [--workload play|seek|render] [--decoder pooled|legacy] [--seek-frames N] [--max-frames N] [--copies N] [--mode direct|rgba] [--no-sync-gpu] [--reset-display]\n\
                         defaults: INPUT=/tmp/test.mkv, --workload play, --decoder pooled, --seek-frames 16, --max-frames 120, --copies 1, --mode direct\n\
                         --workload play decodes the file forward once without predecoded frame caching"
                    );
                    std::process::exit(0);
                }
                "--workload" => {
                    let value = args
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("--workload requires seek or render"))?;
                    workload = Workload::parse(&value)?;
                }
                "--decoder" => {
                    let value = args
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("--decoder requires pooled or legacy"))?;
                    decoder = DecoderKind::parse(&value)?;
                }
                "--seek-frames" => {
                    seek_frames = parse_next(&mut args, "--seek-frames")?;
                }
                "--max-frames" => {
                    max_frames = parse_next(&mut args, "--max-frames")?;
                }
                "--copies" => {
                    copies = parse_next(&mut args, "--copies")?;
                }
                "--mode" => {
                    let value = args
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("--mode requires direct or rgba"))?;
                    mode = RenderMode::parse(&value)?;
                }
                "--no-sync-gpu" => {
                    sync_gpu = false;
                }
                "--keep-display" => {
                    reset_display = false;
                }
                "--reset-display" => {
                    reset_display = true;
                }
                _ if arg.starts_with("--workload=") => {
                    workload = Workload::parse(&arg["--workload=".len()..])?;
                }
                _ if arg.starts_with("--decoder=") => {
                    decoder = DecoderKind::parse(&arg["--decoder=".len()..])?;
                }
                _ if arg.starts_with("--seek-frames=") => {
                    seek_frames = arg["--seek-frames=".len()..].parse()?;
                }
                _ if arg.starts_with("--max-frames=") => {
                    max_frames = arg["--max-frames=".len()..].parse()?;
                }
                _ if arg.starts_with("--copies=") => {
                    copies = arg["--copies=".len()..].parse()?;
                }
                _ if arg.starts_with("--mode=") => {
                    mode = RenderMode::parse(&arg["--mode=".len()..])?;
                }
                _ if arg.starts_with('-') => anyhow::bail!("unknown option {arg}"),
                _ => input = PathBuf::from(arg),
            }
        }

        Ok(Self {
            input,
            max_frames,
            copies: copies.clamp(1, 64),
            mode,
            workload,
            decoder,
            seek_frames: seek_frames.max(1),
            sync_gpu,
            reset_display,
        })
    }
}

fn parse_next<T: std::str::FromStr>(
    args: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    name: &str,
) -> anyhow::Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    args.next()
        .ok_or_else(|| anyhow::anyhow!("{name} requires a value"))?
        .parse()
        .with_context(|| format!("invalid value for {name}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderMode {
    Direct,
    RgbaFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Workload {
    Playthrough,
    SeekLoop,
    CachedRender,
}

impl Workload {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "play" | "playthrough" | "first" | "first-pass" => Ok(Self::Playthrough),
            "seek" | "seek-loop" | "pipeline" => Ok(Self::SeekLoop),
            "render" | "cached" | "render-only" => Ok(Self::CachedRender),
            _ => anyhow::bail!("--workload must be play, seek, or render"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Playthrough => "playthrough",
            Self::SeekLoop => "seek loop",
            Self::CachedRender => "cached render",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecoderKind {
    Pooled,
    Legacy,
}

impl DecoderKind {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "pooled" | "pool" => Ok(Self::Pooled),
            "legacy" | "non-pool" | "nonpool" => Ok(Self::Legacy),
            _ => anyhow::bail!("--decoder must be pooled or legacy"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Pooled => "pooled",
            Self::Legacy => "legacy",
        }
    }
}

impl RenderMode {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "direct" => Ok(Self::Direct),
            "rgba" | "fallback" => Ok(Self::RgbaFallback),
            _ => anyhow::bail!("--mode must be direct or rgba"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct NV12",
            Self::RgbaFallback => "RGBA fallback",
        }
    }
}

struct RenderPerfApp {
    config: Config,
    bytestream: Vec<u8>,
    vulkan_device: Arc<VulkanDevice>,
    frames: Vec<WgpuDecodedTexture>,
    display: Option<Nv12Display>,
    frame_idx: usize,
    playing: bool,
    stats: RuntimeStats,
    playthrough: PlaythroughState,
    seek_stats: SeekStats,
    decode_stats: DecodeStats,
}

impl RenderPerfApp {
    fn new(
        _cc: &eframe::CreationContext<'_>,
        config: Config,
        bytestream: Vec<u8>,
        vulkan_device: Arc<VulkanDevice>,
    ) -> Self {
        Self {
            config,
            bytestream,
            vulkan_device,
            frames: Vec::new(),
            display: None,
            frame_idx: 0,
            playing: true,
            stats: RuntimeStats::default(),
            playthrough: PlaythroughState::default(),
            seek_stats: SeekStats::default(),
            decode_stats: DecodeStats::default(),
        }
    }

    fn ensure_preloaded(&mut self) -> anyhow::Result<()> {
        if self.frames.is_empty() {
            let preload = preload_frames(
                &self.bytestream,
                self.config.max_frames,
                &self.vulkan_device,
            )?;
            self.decode_stats = preload.stats;
            self.frames = preload.frames;
        }
        Ok(())
    }

    fn ensure_display(&mut self, render_state: &egui_wgpu::RenderState) -> anyhow::Result<()> {
        if self.display.is_none() {
            let first = self
                .frames
                .first()
                .ok_or_else(|| anyhow::anyhow!("no decoded frames loaded"))?;
            self.display = Some(Nv12Display::new(
                render_state,
                first.width(),
                first.height(),
            )?);
        }
        Ok(())
    }

    fn advance_frame(&mut self) {
        if self.playing && !self.frames.is_empty() {
            self.frame_idx = (self.frame_idx + 1) % self.frames.len();
        }
    }

    fn draw_video(
        &mut self,
        ui: &mut egui::Ui,
        render_state: &egui_wgpu::RenderState,
    ) -> anyhow::Result<()> {
        match self.config.workload {
            Workload::Playthrough => self.draw_playthrough(ui, render_state),
            Workload::CachedRender => self.draw_cached_video(ui, render_state),
            Workload::SeekLoop => self.draw_seek_loop(ui, render_state),
        }
    }

    fn draw_playthrough(
        &mut self,
        ui: &mut egui::Ui,
        render_state: &egui_wgpu::RenderState,
    ) -> anyhow::Result<()> {
        if self.config.reset_display {
            self.display = None;
        }
        if self.playing {
            self.playthrough
                .advance(&self.vulkan_device, &self.bytestream, self.config.decoder)?;
        }

        let Some((width, height)) = self
            .playthrough
            .current
            .as_ref()
            .map(|frame| (frame.width(), frame.height()))
        else {
            ui.allocate_rect(ui.available_rect_before_wrap(), egui::Sense::hover());
            return Ok(());
        };
        let rect = ui.available_rect_before_wrap();
        let size = egui::vec2(width as f32, height as f32);
        let tile = fit_rect(rect, size);
        self.ensure_display_for(render_state, width, height)?;
        let display = self.display.as_mut().expect("display initialized");
        let frame = self
            .playthrough
            .current
            .as_ref()
            .expect("current frame dimensions were read");
        let render_id = self.playthrough.presented_frames;

        match (self.config.mode, frame) {
            (RenderMode::Direct, SeekFrame::Pooled(frame))
                if Nv12Display::direct_nv12_supported(render_state) =>
            {
                ui.painter()
                    .add(display.paint_callback(tile, render_id, frame)?);
            }
            (RenderMode::Direct, SeekFrame::Legacy(texture))
                if Nv12Display::direct_nv12_supported(render_state) =>
            {
                ui.painter()
                    .add(display.paint_texture_callback(tile, render_id, texture)?);
            }
            (_, SeekFrame::Pooled(frame)) => {
                display.blit_pooled(render_state, render_id, frame)?;
                paint_fallback(
                    ui,
                    render_state,
                    display,
                    tile,
                    frame.width(),
                    frame.height(),
                )?;
            }
            (_, SeekFrame::Legacy(texture)) => {
                display.blit_texture(render_state, render_id, texture)?;
                paint_fallback(
                    ui,
                    render_state,
                    display,
                    tile,
                    texture.width(),
                    texture.height(),
                )?;
            }
        }

        if self.config.sync_gpu {
            let _ = render_state
                .device
                .poll(wgpu::PollType::wait_indefinitely());
        }
        ui.allocate_rect(rect, egui::Sense::hover());
        Ok(())
    }

    fn draw_cached_video(
        &mut self,
        ui: &mut egui::Ui,
        render_state: &egui_wgpu::RenderState,
    ) -> anyhow::Result<()> {
        self.ensure_preloaded()?;
        self.ensure_display(render_state)?;
        let frame_idx = self.frame_idx;
        let frame_pos = frame_idx % self.frames.len();
        let frame = &self.frames[frame_pos];
        let display = self.display.as_mut().expect("display initialized");
        if display.size() != (frame.width(), frame.height()) {
            display.resize(render_state, frame.width(), frame.height());
        }

        let rect = ui.available_rect_before_wrap();
        let tiles = video_tiles(
            rect,
            egui::vec2(frame.width() as f32, frame.height() as f32),
            self.config.copies,
        );

        match self.config.mode {
            RenderMode::Direct if Nv12Display::direct_nv12_supported(render_state) => {
                for tile in tiles {
                    ui.painter()
                        .add(display.paint_callback(tile, frame_idx as u64, frame)?);
                }
            }
            RenderMode::Direct | RenderMode::RgbaFallback => {
                display.blit_pooled(render_state, frame_idx as u64, frame)?;
                let texture_id = display.fallback_texture_id(render_state)?;
                for tile in tiles {
                    egui::Image::from_texture((
                        texture_id,
                        egui::vec2(frame.width() as f32, frame.height() as f32),
                    ))
                    .fit_to_exact_size(tile.size())
                    .paint_at(ui, tile);
                }
            }
        }

        ui.allocate_rect(rect, egui::Sense::hover());
        Ok(())
    }

    fn draw_seek_loop(
        &mut self,
        ui: &mut egui::Ui,
        render_state: &egui_wgpu::RenderState,
    ) -> anyhow::Result<()> {
        if self.config.reset_display {
            self.display = None;
        }
        let selected_frame = self.seek_stats.iterations as usize % self.config.seek_frames;
        let decode = decode_seek_iteration(
            &self.vulkan_device,
            &self.bytestream,
            self.config.decoder,
            self.config.seek_frames,
            selected_frame,
        )?;

        let render_id = self.seek_stats.iterations;
        let decoded_frames = decode.decoded_frames;
        let decode_elapsed = decode.elapsed;
        let pool_stats = decode.pool_stats;

        let rect = ui.available_rect_before_wrap();
        let size = egui::vec2(decode.frame.width() as f32, decode.frame.height() as f32);
        let tile = fit_rect(rect, size);
        self.ensure_display_for(render_state, decode.frame.width(), decode.frame.height())?;
        let display = self.display.as_mut().expect("display initialized");

        match (self.config.mode, &decode.frame) {
            (RenderMode::Direct, SeekFrame::Pooled(frame))
                if Nv12Display::direct_nv12_supported(render_state) =>
            {
                ui.painter()
                    .add(display.paint_callback(tile, render_id, frame)?);
            }
            (RenderMode::Direct, SeekFrame::Legacy(texture))
                if Nv12Display::direct_nv12_supported(render_state) =>
            {
                ui.painter()
                    .add(display.paint_texture_callback(tile, render_id, texture)?);
            }
            (_, SeekFrame::Pooled(frame)) => {
                display.blit_pooled(render_state, render_id, frame)?;
                paint_fallback(
                    ui,
                    render_state,
                    display,
                    tile,
                    frame.width(),
                    frame.height(),
                )?;
            }
            (_, SeekFrame::Legacy(texture)) => {
                display.blit_texture(render_state, render_id, texture)?;
                paint_fallback(
                    ui,
                    render_state,
                    display,
                    tile,
                    texture.width(),
                    texture.height(),
                )?;
            }
        }

        if self.config.sync_gpu {
            let _ = render_state
                .device
                .poll(wgpu::PollType::wait_indefinitely());
        }

        ui.allocate_rect(rect, egui::Sense::hover());
        self.seek_stats
            .record(decode_elapsed, decoded_frames, pool_stats);
        Ok(())
    }

    fn ensure_display_for(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        width: u32,
        height: u32,
    ) -> anyhow::Result<()> {
        if self.display.is_none() {
            self.display = Some(Nv12Display::new(render_state, width, height)?);
        }
        let display = self.display.as_mut().expect("display initialized");
        if display.size() != (width, height) {
            display.resize(render_state, width, height);
        }
        Ok(())
    }
}

impl eframe::App for RenderPerfApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let update_start = Instant::now();
        ui.ctx().request_repaint();

        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "{} frames, {:.1} MiB NV12 retained",
                self.frames.len(),
                self.decode_stats.retained_mib
            ));
            ui.separator();
            ui.label(format!("workload: {}", self.config.workload.label()));
            ui.selectable_value(
                &mut self.config.workload,
                Workload::Playthrough,
                "playthrough",
            );
            ui.selectable_value(&mut self.config.workload, Workload::SeekLoop, "seek loop");
            ui.selectable_value(
                &mut self.config.workload,
                Workload::CachedRender,
                "cached render",
            );
            ui.separator();
            ui.label(format!("decoder: {}", self.config.decoder.label()));
            ui.selectable_value(&mut self.config.decoder, DecoderKind::Pooled, "pooled");
            ui.selectable_value(&mut self.config.decoder, DecoderKind::Legacy, "legacy");
            ui.add(egui::Slider::new(&mut self.config.seek_frames, 1..=244).text("seek frames"));
            ui.checkbox(&mut self.config.sync_gpu, "sync gpu");
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("mode: {}", self.config.mode.label()));
            ui.selectable_value(&mut self.config.mode, RenderMode::Direct, "direct NV12");
            ui.selectable_value(&mut self.config.mode, RenderMode::RgbaFallback, "RGBA");
            ui.checkbox(&mut self.playing, "play");
            if ui.button("restart").clicked() {
                self.playthrough.reset();
                self.frame_idx = 0;
            }
            ui.add(egui::Slider::new(&mut self.config.copies, 1..=64).text("copies"));
            ui.checkbox(&mut self.config.reset_display, "reset display");
            if !self.frames.is_empty() {
                ui.add(
                    egui::Slider::new(&mut self.frame_idx, 0..=self.frames.len() - 1).text("frame"),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            let display_stats = self
                .display
                .as_ref()
                .map(Nv12Display::stats)
                .unwrap_or_default();
            ui.label(format!("fps {:.1}", self.stats.fps()));
            ui.label(format!("update avg {:.3} ms", self.stats.avg_update_ms()));
            ui.label(format!("update p95 {:.3} ms", self.stats.p95_update_ms()));
            ui.label(format!("direct paints {}", display_stats.direct_paints));
            ui.label(format!("rgba blits {}", display_stats.rgba_blits));
            ui.label(format!(
                "fallback allocs {}",
                display_stats.rgba_fallback_allocations
            ));
            ui.label(format!(
                "pool allocs {} reuses {} overflow {} waits {}",
                self.decode_stats.pool_allocations,
                self.decode_stats.pool_reuses,
                self.decode_stats.pool_overflow_allocations,
                self.decode_stats.pool_reuse_waits
            ));
            if self.playthrough.presented_frames > 0 {
                ui.label(format!(
                    "playthrough running fps {:.1} loops {}",
                    self.playthrough.playback_fps(),
                    self.playthrough.completed_loops
                ));
                ui.label(format!(
                    "presented {} decoded {} pending {}",
                    self.playthrough.presented_frames,
                    self.playthrough.decoded_frames,
                    self.playthrough.pending.len()
                ));
                ui.label(format!(
                    "decode avg {:.3} ms p95 {:.3} ms",
                    self.playthrough.avg_decode_ms(),
                    self.playthrough.p95_decode_ms()
                ));
                ui.label(format!(
                    "pool allocs {} reuses {}",
                    self.playthrough.pool_allocations, self.playthrough.pool_reuses
                ));
            }
            if self.seek_stats.iterations > 0 {
                ui.label(format!(
                    "seek it/s {:.2}",
                    self.seek_stats.iterations_per_sec()
                ));
                ui.label(format!(
                    "seek decode avg {:.3} ms p95 {:.3} ms",
                    self.seek_stats.avg_decode_ms(),
                    self.seek_stats.p95_decode_ms()
                ));
                ui.label(format!(
                    "seek frames/iter {:.1}",
                    self.seek_stats.avg_decoded_frames()
                ));
                ui.label(format!(
                    "seek pool allocs/iter {:.1} reuses/iter {:.1}",
                    self.seek_stats.avg_pool_allocations(),
                    self.seek_stats.avg_pool_reuses()
                ));
            }
        });
        ui.separator();

        if let Some(render_state) = frame.wgpu_render_state() {
            if let Err(err) = self.draw_video(ui, render_state) {
                ui.colored_label(egui::Color32::RED, err.to_string());
            }
        } else {
            ui.colored_label(egui::Color32::RED, "eframe is not using the WGPU renderer");
        }

        self.advance_frame();
        self.stats.record(update_start.elapsed());
    }
}

fn video_tiles(rect: egui::Rect, video_size: egui::Vec2, copies: usize) -> Vec<egui::Rect> {
    let copies = copies.max(1);
    let cols = (copies as f32).sqrt().ceil() as usize;
    let rows = copies.div_ceil(cols);
    let cell_w = rect.width() / cols as f32;
    let cell_h = rect.height() / rows as f32;
    let mut out = Vec::with_capacity(copies);

    for idx in 0..copies {
        let col = idx % cols;
        let row = idx / cols;
        let cell_min = egui::pos2(
            rect.left() + col as f32 * cell_w,
            rect.top() + row as f32 * cell_h,
        );
        let cell = egui::Rect::from_min_size(cell_min, egui::vec2(cell_w, cell_h));
        out.push(fit_rect(cell, video_size));
    }
    out
}

fn fit_rect(bounds: egui::Rect, content_size: egui::Vec2) -> egui::Rect {
    let scale = (bounds.width() / content_size.x)
        .min(bounds.height() / content_size.y)
        .max(0.0);
    let size = content_size * scale;
    egui::Rect::from_center_size(bounds.center(), size)
}

fn paint_fallback(
    ui: &mut egui::Ui,
    render_state: &egui_wgpu::RenderState,
    display: &mut Nv12Display,
    tile: egui::Rect,
    width: u32,
    height: u32,
) -> anyhow::Result<()> {
    let texture_id = display.fallback_texture_id(render_state)?;
    egui::Image::from_texture((texture_id, egui::vec2(width as f32, height as f32)))
        .fit_to_exact_size(tile.size())
        .paint_at(ui, tile);
    Ok(())
}

#[derive(Default)]
struct RuntimeStats {
    updates: VecDeque<Duration>,
    frame_intervals: VecDeque<Duration>,
    last_update: Option<Instant>,
}

impl RuntimeStats {
    fn record(&mut self, update_duration: Duration) {
        let now = Instant::now();
        if let Some(last) = self.last_update.replace(now) {
            self.frame_intervals
                .push_back(now.saturating_duration_since(last));
            while self.frame_intervals.len() > 240 {
                self.frame_intervals.pop_front();
            }
        }
        self.updates.push_back(update_duration);
        while self.updates.len() > 240 {
            self.updates.pop_front();
        }
    }

    fn fps(&self) -> f64 {
        let Some(avg) = average_duration(&self.frame_intervals) else {
            return 0.0;
        };
        1.0 / avg.as_secs_f64()
    }

    fn avg_update_ms(&self) -> f64 {
        average_duration(&self.updates)
            .map(|duration| duration.as_secs_f64() * 1_000.0)
            .unwrap_or(0.0)
    }

    fn p95_update_ms(&self) -> f64 {
        if self.updates.is_empty() {
            return 0.0;
        }
        let mut values = self.updates.iter().copied().collect::<Vec<_>>();
        values.sort_unstable();
        let idx = ((values.len() - 1) as f32 * 0.95).round() as usize;
        values[idx].as_secs_f64() * 1_000.0
    }
}

fn average_duration(samples: &VecDeque<Duration>) -> Option<Duration> {
    if samples.is_empty() {
        return None;
    }
    let nanos = samples.iter().map(Duration::as_nanos).sum::<u128>() / samples.len() as u128;
    Some(Duration::from_nanos(nanos as u64))
}

#[derive(Default)]
struct SeekStats {
    iterations: u64,
    total_elapsed: Duration,
    decode_samples: VecDeque<Duration>,
    decoded_frames: u64,
    pool_allocations: u64,
    pool_reuses: u64,
}

impl SeekStats {
    fn record(
        &mut self,
        decode_elapsed: Duration,
        decoded_frames: usize,
        pool_stats: Option<gpu_video::WgpuOutputPoolStats>,
    ) {
        self.iterations = self.iterations.saturating_add(1);
        self.total_elapsed = self.total_elapsed.saturating_add(decode_elapsed);
        self.decoded_frames = self.decoded_frames.saturating_add(decoded_frames as u64);
        self.decode_samples.push_back(decode_elapsed);
        while self.decode_samples.len() > 120 {
            self.decode_samples.pop_front();
        }
        if let Some(pool_stats) = pool_stats {
            self.pool_allocations = self.pool_allocations.saturating_add(pool_stats.allocations);
            self.pool_reuses = self.pool_reuses.saturating_add(pool_stats.reuses);
        }
    }

    fn iterations_per_sec(&self) -> f64 {
        if self.total_elapsed.is_zero() {
            0.0
        } else {
            self.iterations as f64 / self.total_elapsed.as_secs_f64()
        }
    }

    fn avg_decode_ms(&self) -> f64 {
        average_duration(&self.decode_samples)
            .map(|duration| duration.as_secs_f64() * 1_000.0)
            .unwrap_or(0.0)
    }

    fn p95_decode_ms(&self) -> f64 {
        if self.decode_samples.is_empty() {
            return 0.0;
        }
        let mut values = self.decode_samples.iter().copied().collect::<Vec<_>>();
        values.sort_unstable();
        let idx = ((values.len() - 1) as f32 * 0.95).round() as usize;
        values[idx].as_secs_f64() * 1_000.0
    }

    fn avg_decoded_frames(&self) -> f64 {
        if self.iterations == 0 {
            0.0
        } else {
            self.decoded_frames as f64 / self.iterations as f64
        }
    }

    fn avg_pool_allocations(&self) -> f64 {
        if self.iterations == 0 {
            0.0
        } else {
            self.pool_allocations as f64 / self.iterations as f64
        }
    }

    fn avg_pool_reuses(&self) -> f64 {
        if self.iterations == 0 {
            0.0
        } else {
            self.pool_reuses as f64 / self.iterations as f64
        }
    }
}

#[derive(Default)]
struct PlaythroughState {
    decoder_kind: Option<DecoderKind>,
    decoder: Option<PlayDecoder>,
    byte_offset: usize,
    pending: VecDeque<SeekFrame>,
    current: Option<SeekFrame>,
    finished: bool,
    completed_loops: u64,
    presented_frames: u64,
    decoded_frames: u64,
    decode_samples: VecDeque<Duration>,
    pool_allocations: u64,
    pool_reuses: u64,
    started_at: Option<Instant>,
    finished_at: Option<Instant>,
}

impl PlaythroughState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn restart_file(&mut self) {
        self.decoder = None;
        self.byte_offset = 0;
        self.pending.clear();
        self.current = None;
        self.finished = false;
        self.finished_at = None;
        self.completed_loops = self.completed_loops.saturating_add(1);
    }

    fn advance(
        &mut self,
        vulkan_device: &Arc<VulkanDevice>,
        bytestream: &[u8],
        decoder_kind: DecoderKind,
    ) -> anyhow::Result<()> {
        if self.decoder_kind.is_some_and(|kind| kind != decoder_kind) {
            self.reset();
        }
        if self.finished && self.pending.is_empty() {
            self.restart_file();
        }
        if self.decoder.is_none() {
            self.decoder_kind = Some(decoder_kind);
            self.decoder = Some(PlayDecoder::new(vulkan_device, decoder_kind)?);
            if self.started_at.is_none() {
                self.started_at = Some(Instant::now());
            }
        }

        if self.pending.is_empty() {
            self.decode_until_pending(bytestream)?;
        }
        if let Some(next) = self.pending.pop_front() {
            self.current = Some(next);
            self.presented_frames = self.presented_frames.saturating_add(1);
        } else if self.finished && self.finished_at.is_none() {
            self.finished_at = Some(Instant::now());
        }
        Ok(())
    }

    fn decode_until_pending(&mut self, bytestream: &[u8]) -> anyhow::Result<()> {
        while self.pending.is_empty() && !self.finished {
            let decoder = self.decoder.as_mut().expect("decoder initialized");
            let start = Instant::now();
            let outputs = if self.byte_offset < bytestream.len() {
                let end = (self.byte_offset + PLAYTHROUGH_CHUNK_BYTES).min(bytestream.len());
                let chunk = &bytestream[self.byte_offset..end];
                self.byte_offset = end;
                decoder.decode(chunk)?
            } else {
                self.finished = true;
                let flushed = decoder.flush()?;
                self.finished_at = Some(Instant::now());
                flushed
            };
            let elapsed = start.elapsed();
            self.decode_samples.push_back(elapsed);
            while self.decode_samples.len() > 240 {
                self.decode_samples.pop_front();
            }
            self.decoded_frames = self.decoded_frames.saturating_add(outputs.len() as u64);
            self.pending.extend(outputs);
            if let Some(stats) = decoder.pool_stats() {
                self.pool_allocations = stats.allocations;
                self.pool_reuses = stats.reuses;
            }
        }
        Ok(())
    }

    fn avg_decode_ms(&self) -> f64 {
        average_duration(&self.decode_samples)
            .map(|duration| duration.as_secs_f64() * 1_000.0)
            .unwrap_or(0.0)
    }

    fn p95_decode_ms(&self) -> f64 {
        if self.decode_samples.is_empty() {
            return 0.0;
        }
        let mut values = self.decode_samples.iter().copied().collect::<Vec<_>>();
        values.sort_unstable();
        let idx = ((values.len() - 1) as f32 * 0.95).round() as usize;
        values[idx].as_secs_f64() * 1_000.0
    }

    fn elapsed_secs(&self) -> f64 {
        match (self.started_at, self.finished_at) {
            (Some(start), Some(end)) => end.saturating_duration_since(start).as_secs_f64(),
            (Some(start), None) => start.elapsed().as_secs_f64(),
            _ => 0.0,
        }
    }

    fn playback_fps(&self) -> f64 {
        let elapsed = self.elapsed_secs();
        if elapsed <= 0.0 {
            0.0
        } else {
            self.presented_frames as f64 / elapsed
        }
    }
}

const PLAYTHROUGH_CHUNK_BYTES: usize = 4096;

enum PlayDecoder {
    Pooled(gpu_video::WgpuPooledTexturesDecoderH265),
    Legacy(gpu_video::WgpuTexturesDecoderH265),
}

impl PlayDecoder {
    fn new(vulkan_device: &Arc<VulkanDevice>, decoder_kind: DecoderKind) -> anyhow::Result<Self> {
        match decoder_kind {
            DecoderKind::Pooled => Ok(Self::Pooled(
                vulkan_device.create_wgpu_pooled_textures_decoder_h265(
                    DecoderParameters::default(),
                    WgpuOutputPoolConfig::default(),
                )?,
            )),
            DecoderKind::Legacy => Ok(Self::Legacy(
                vulkan_device.create_wgpu_textures_decoder_h265(DecoderParameters::default())?,
            )),
        }
    }

    fn decode(&mut self, chunk: &[u8]) -> anyhow::Result<Vec<SeekFrame>> {
        let input = EncodedInputChunk {
            data: chunk,
            pts: None,
        };
        match self {
            Self::Pooled(decoder) => Ok(decoder
                .decode(input)?
                .into_iter()
                .map(|frame| SeekFrame::Pooled(frame.data))
                .collect()),
            Self::Legacy(decoder) => Ok(decoder
                .decode(input)?
                .into_iter()
                .map(|frame| SeekFrame::Legacy(frame.data))
                .collect()),
        }
    }

    fn flush(&mut self) -> anyhow::Result<Vec<SeekFrame>> {
        match self {
            Self::Pooled(decoder) => Ok(decoder
                .flush()?
                .into_iter()
                .map(|frame| SeekFrame::Pooled(frame.data))
                .collect()),
            Self::Legacy(decoder) => Ok(decoder
                .flush()?
                .into_iter()
                .map(|frame| SeekFrame::Legacy(frame.data))
                .collect()),
        }
    }

    fn pool_stats(&self) -> Option<gpu_video::WgpuOutputPoolStats> {
        match self {
            Self::Pooled(decoder) => Some(decoder.output_pool_stats()),
            Self::Legacy(_) => None,
        }
    }
}

struct SeekDecodeOutput {
    frame: SeekFrame,
    decoded_frames: usize,
    elapsed: Duration,
    pool_stats: Option<gpu_video::WgpuOutputPoolStats>,
}

enum SeekFrame {
    Pooled(WgpuDecodedTexture),
    Legacy(wgpu::Texture),
}

impl SeekFrame {
    fn width(&self) -> u32 {
        match self {
            Self::Pooled(frame) => frame.width(),
            Self::Legacy(texture) => texture.width(),
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Pooled(frame) => frame.height(),
            Self::Legacy(texture) => texture.height(),
        }
    }
}

struct PreloadedFrames {
    frames: Vec<WgpuDecodedTexture>,
    stats: DecodeStats,
}

#[derive(Default)]
struct DecodeStats {
    retained_mib: f64,
    pool_allocations: u64,
    pool_reuses: u64,
    pool_overflow_allocations: u64,
    pool_reuse_waits: u64,
}

fn preload_frames(
    bytestream: &[u8],
    max_frames: usize,
    vulkan_device: &Arc<VulkanDevice>,
) -> anyhow::Result<PreloadedFrames> {
    let frames = decode_h265_frames(vulkan_device, &bytestream, max_frames)?;
    anyhow::ensure!(frames.frames.len() > 0, "no frames decoded");
    Ok(frames)
}

fn decode_seek_iteration(
    vulkan_device: &Arc<VulkanDevice>,
    bytestream: &[u8],
    decoder: DecoderKind,
    target_frames: usize,
    selected_frame: usize,
) -> anyhow::Result<SeekDecodeOutput> {
    match decoder {
        DecoderKind::Pooled => {
            decode_seek_pooled(vulkan_device, bytestream, target_frames, selected_frame)
        }
        DecoderKind::Legacy => {
            decode_seek_legacy(vulkan_device, bytestream, target_frames, selected_frame)
        }
    }
}

fn decode_seek_pooled(
    vulkan_device: &Arc<VulkanDevice>,
    bytestream: &[u8],
    target_frames: usize,
    selected_frame: usize,
) -> anyhow::Result<SeekDecodeOutput> {
    let start = Instant::now();
    let mut decoder = vulkan_device.create_wgpu_pooled_textures_decoder_h265(
        DecoderParameters::default(),
        WgpuOutputPoolConfig::default(),
    )?;
    let mut frames = Vec::with_capacity(target_frames);
    feed_pooled_until(&mut decoder, bytestream, target_frames, &mut frames)?;
    if frames.is_empty() {
        for frame in decoder.flush()? {
            frames.push(frame.data);
            if frames.len() >= target_frames {
                break;
            }
        }
    }
    let decoded_frames = frames.len();
    let select_index = selected_frame.min(frames.len().saturating_sub(1));
    let frame = (!frames.is_empty())
        .then(|| frames.remove(select_index))
        .ok_or_else(|| anyhow::anyhow!("seek iteration decoded no pooled frames"))?;
    let pool_stats = decoder.output_pool_stats();
    Ok(SeekDecodeOutput {
        frame: SeekFrame::Pooled(frame),
        decoded_frames,
        elapsed: start.elapsed(),
        pool_stats: Some(pool_stats),
    })
}

fn feed_pooled_until(
    decoder: &mut gpu_video::WgpuPooledTexturesDecoderH265,
    bytestream: &[u8],
    target_frames: usize,
    frames: &mut Vec<WgpuDecodedTexture>,
) -> anyhow::Result<()> {
    for chunk in bytestream.chunks(256) {
        let decoded = decoder.decode(EncodedInputChunk {
            data: chunk,
            pts: None,
        })?;
        for frame in decoded {
            frames.push(frame.data);
            if frames.len() >= target_frames {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn decode_seek_legacy(
    vulkan_device: &Arc<VulkanDevice>,
    bytestream: &[u8],
    target_frames: usize,
    selected_frame: usize,
) -> anyhow::Result<SeekDecodeOutput> {
    let start = Instant::now();
    let mut decoder =
        vulkan_device.create_wgpu_textures_decoder_h265(DecoderParameters::default())?;
    let mut frames = Vec::with_capacity(target_frames);
    for chunk in bytestream.chunks(256) {
        let decoded = decoder.decode(EncodedInputChunk {
            data: chunk,
            pts: None,
        })?;
        for frame in decoded {
            frames.push(frame.data);
            if frames.len() >= target_frames {
                let decoded_frames = frames.len();
                let select_index = selected_frame.min(frames.len().saturating_sub(1));
                let frame = frames.remove(select_index);
                return Ok(SeekDecodeOutput {
                    frame: SeekFrame::Legacy(frame),
                    decoded_frames,
                    elapsed: start.elapsed(),
                    pool_stats: None,
                });
            }
        }
    }
    for frame in decoder.flush()? {
        frames.push(frame.data);
        if frames.len() >= target_frames {
            break;
        }
    }
    let decoded_frames = frames.len();
    let select_index = selected_frame.min(frames.len().saturating_sub(1));
    let frame = (!frames.is_empty())
        .then(|| frames.remove(select_index))
        .ok_or_else(|| anyhow::anyhow!("seek iteration decoded no legacy frames"))?;
    Ok(SeekDecodeOutput {
        frame: SeekFrame::Legacy(frame),
        decoded_frames,
        elapsed: start.elapsed(),
        pool_stats: None,
    })
}

fn decode_h265_frames(
    vulkan_device: &std::sync::Arc<VulkanDevice>,
    bytestream: &[u8],
    max_frames: usize,
) -> anyhow::Result<PreloadedFrames> {
    let mut decoder = vulkan_device.create_wgpu_pooled_textures_decoder_h265(
        DecoderParameters::default(),
        WgpuOutputPoolConfig::default(),
    )?;
    let mut frames = Vec::new();
    let limit = (max_frames > 0).then_some(max_frames);
    for chunk in bytestream.chunks(256) {
        let decoded = decoder.decode(EncodedInputChunk {
            data: chunk,
            pts: None,
        })?;
        for frame in decoded {
            frames.push(frame.data);
            if limit.is_some_and(|limit| frames.len() >= limit) {
                return Ok(preloaded(frames, decoder.output_pool_stats()));
            }
        }
    }
    for frame in decoder.flush()? {
        frames.push(frame.data);
        if limit.is_some_and(|limit| frames.len() >= limit) {
            break;
        }
    }
    Ok(preloaded(frames, decoder.output_pool_stats()))
}

fn preloaded(
    frames: Vec<WgpuDecodedTexture>,
    pool_stats: gpu_video::WgpuOutputPoolStats,
) -> PreloadedFrames {
    let retained_mib = frames
        .first()
        .map(|frame| {
            let bytes_per_frame = frame.width() as f64 * frame.height() as f64 * 1.5;
            bytes_per_frame * frames.len() as f64 / (1024.0 * 1024.0)
        })
        .unwrap_or(0.0);
    PreloadedFrames {
        frames,
        stats: DecodeStats {
            retained_mib,
            pool_allocations: pool_stats.allocations,
            pool_reuses: pool_stats.reuses,
            pool_overflow_allocations: pool_stats.overflow_allocations,
            pool_reuse_waits: pool_stats.reuse_waits,
        },
    }
}

fn h265_bytestream(input: &Path) -> anyhow::Result<Vec<u8>> {
    if input
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| matches!(ext, "h265" | "hevc"))
    {
        return std::fs::read(input).with_context(|| format!("read {}", input.display()));
    }

    let out = std::env::temp_dir().join(format!(
        "nv12_render_perf_{}_{}.h265",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let status = std::process::Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-i")
        .arg(input)
        .arg("-map")
        .arg("0:v:0")
        .arg("-c:v")
        .arg("copy")
        .arg("-bsf:v")
        .arg("hevc_mp4toannexb")
        .arg("-f")
        .arg("hevc")
        .arg(&out)
        .status()
        .context("run ffmpeg")?;
    anyhow::ensure!(
        status.success(),
        "ffmpeg failed extracting {}",
        input.display()
    );
    let bytes = std::fs::read(&out).with_context(|| format!("read {}", out.display()))?;
    let _ = std::fs::remove_file(out);
    Ok(bytes)
}

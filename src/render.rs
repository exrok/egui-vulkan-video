//! Render decoded NV12 frames on the same `wgpu::Device` as egui.
//!
//! The primary path installs an egui-wgpu paint callback that samples NV12
//! planes directly in egui's render pass. The older NV12->RGBA display target
//! path is kept as a lazy fallback for callers that still need an egui texture
//! id or a pre-egui blit.

use egui_wgpu::RenderState;
use gpu_video::{
    FrameMetadata, OutputFrame, WgpuDecodedTexture, WgpuNv12ToRgbaConverter,
    parameters::{ColorRange, ColorSpace, WgpuConverterParameters},
};

pub struct Nv12Display {
    direct: Option<Nv12DirectRenderer>,
    fallback: Option<RgbaFallback>,
    stats: Nv12DisplayStats,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nv12RenderPath {
    DirectNv12,
    RgbaFallback,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Nv12DisplayStats {
    pub rgba_blits: u64,
    pub direct_paints: u64,
    pub skipped_rgba_blits: u64,
    pub rgba_fallback_allocations: u64,
}

struct CachedInputBindGroup {
    frame_id: u64,
    bind_group: wgpu::BindGroup,
}

const INPUT_BIND_GROUP_CACHE_FRAMES: usize = 8;
const DIRECT_BIND_GROUP_CACHE_FRAMES: usize = 8;

impl Nv12Display {
    pub fn new(render_state: &RenderState, width: u32, height: u32) -> anyhow::Result<Self> {
        let direct = Self::direct_nv12_supported(render_state)
            .then(|| Nv12DirectRenderer::new(&render_state.device, render_state.target_format));
        Ok(Self {
            direct,
            fallback: None,
            stats: Nv12DisplayStats::default(),
            width,
            height,
        })
    }

    pub fn direct_nv12_supported(render_state: &RenderState) -> bool {
        let required_features = wgpu::Features::TEXTURE_FORMAT_NV12;
        let required_usages = wgpu::TextureUsages::TEXTURE_BINDING;
        let nv12_features = render_state
            .adapter
            .get_texture_format_features(wgpu::TextureFormat::NV12);

        render_state.adapter.features().contains(required_features)
            && render_state.device.features().contains(required_features)
            && nv12_features.allowed_usages.contains(required_usages)
    }

    pub fn active_path(&self) -> Nv12RenderPath {
        if self.direct.is_some() {
            Nv12RenderPath::DirectNv12
        } else {
            Nv12RenderPath::RgbaFallback
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn fallback_texture_id(
        &mut self,
        render_state: &RenderState,
    ) -> anyhow::Result<egui::TextureId> {
        Ok(self.ensure_fallback(render_state)?.egui_texture_id)
    }

    pub fn stats(&self) -> Nv12DisplayStats {
        self.stats
    }

    pub fn resize(&mut self, render_state: &RenderState, width: u32, height: u32) {
        if (width, height) == (self.width, self.height) {
            return;
        }
        self.width = width;
        self.height = height;
        if let Some(fallback) = self.fallback.as_mut() {
            fallback.resize(render_state, width, height);
        }
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        render_state: &RenderState,
        frame_id: u64,
        nv12: &WgpuDecodedTexture,
        desired_size: egui::Vec2,
    ) -> anyhow::Result<egui::Response> {
        let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
        if self.direct.is_some() {
            ui.painter().add(self.paint_callback(rect, frame_id, nv12)?);
        } else {
            self.blit_pooled(render_state, frame_id, nv12)?;
            let texture_id = self.fallback_texture_id(render_state)?;
            egui::Image::from_texture((
                texture_id,
                egui::vec2(self.width.max(1) as f32, self.height.max(1) as f32),
            ))
            .fit_to_exact_size(desired_size)
            .paint_at(ui, rect);
        }
        Ok(response)
    }

    /// Build an egui-wgpu paint callback that samples the NV12 planes directly
    /// in egui's render pass. This skips the persistent RGBA display target and
    /// the extra pre-egui blit submit.
    pub fn paint_callback(
        &mut self,
        rect: egui::Rect,
        frame_id: u64,
        nv12: &WgpuDecodedTexture,
    ) -> anyhow::Result<egui::PaintCallback> {
        self.paint_texture_callback(rect, frame_id, nv12.texture())
    }

    pub fn paint_texture_callback(
        &mut self,
        rect: egui::Rect,
        frame_id: u64,
        nv12: &wgpu::Texture,
    ) -> anyhow::Result<egui::PaintCallback> {
        let direct = self
            .direct
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("direct NV12 rendering is not supported"))?;
        let bind_group = direct.cached_bind_group(frame_id, nv12);
        self.stats.direct_paints = self.stats.direct_paints.saturating_add(1);
        self.stats.skipped_rgba_blits = self.stats.skipped_rgba_blits.saturating_add(1);
        Ok(egui_wgpu::Callback::new_paint_callback(
            rect,
            Nv12PaintCallback {
                pipeline: direct.pipeline.clone(),
                bind_group,
            },
        ))
    }

    #[doc(hidden)]
    pub fn render_direct_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_id: u64,
        nv12: &WgpuDecodedTexture,
        dst_view: &wgpu::TextureView,
    ) -> anyhow::Result<()> {
        let direct = self
            .direct
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("direct NV12 rendering is not supported"))?;
        let bind_group = direct.cached_bind_group(frame_id, nv12.texture());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vgs direct nv12 offscreen"),
        });
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vgs direct nv12 offscreen pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            render_pass.set_pipeline(&direct.pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        self.stats.direct_paints = self.stats.direct_paints.saturating_add(1);
        self.stats.skipped_rgba_blits = self.stats.skipped_rgba_blits.saturating_add(1);
        Ok(())
    }

    pub fn blit_pooled(
        &mut self,
        render_state: &RenderState,
        frame_id: u64,
        nv12: &WgpuDecodedTexture,
    ) -> anyhow::Result<()> {
        self.blit_texture(render_state, frame_id, nv12.texture())
    }

    pub fn blit_texture(
        &mut self,
        render_state: &RenderState,
        frame_id: u64,
        nv12: &wgpu::Texture,
    ) -> anyhow::Result<()> {
        let fallback = self.ensure_fallback(render_state)?;
        let bind_group = fallback.cached_input_bind_group(frame_id, nv12)?;
        let mut encoder =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vgs nv12->rgba"),
                });
        fallback
            .converter
            .convert(&mut encoder, &bind_group, &fallback.target_view);
        render_state.queue.submit(Some(encoder.finish()));
        self.stats.rgba_blits = self.stats.rgba_blits.saturating_add(1);
        Ok(())
    }

    fn ensure_fallback(&mut self, render_state: &RenderState) -> anyhow::Result<&mut RgbaFallback> {
        if self.fallback.is_none() {
            self.fallback = Some(RgbaFallback::new(render_state, self.width, self.height)?);
            self.stats.rgba_fallback_allocations =
                self.stats.rgba_fallback_allocations.saturating_add(1);
        }
        Ok(self.fallback.as_mut().expect("fallback was initialized"))
    }
}

impl Nv12Display {
    /// Convert one pooled NV12 frame onto the egui-registered RGBA target.
    /// Prefer [`Self::show`] or [`Self::paint_callback`] for new egui-wgpu
    /// integrations.
    pub fn blit(
        &mut self,
        render_state: &RenderState,
        frame_id: u64,
        nv12: &WgpuDecodedTexture,
    ) -> anyhow::Result<()> {
        self.blit_pooled(render_state, frame_id, nv12)
    }
}

struct RgbaFallback {
    converter: WgpuNv12ToRgbaConverter,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    egui_texture_id: egui::TextureId,
    input_bind_groups: std::collections::VecDeque<CachedInputBindGroup>,
}

impl RgbaFallback {
    fn new(render_state: &RenderState, width: u32, height: u32) -> anyhow::Result<Self> {
        let converter = WgpuNv12ToRgbaConverter::new(
            &render_state.device,
            WgpuConverterParameters {
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
            },
        )
        .map_err(|err| anyhow::anyhow!("WgpuNv12ToRgbaConverter::new failed: {err}"))?;
        let (target, target_view) = create_target(&render_state.device, width, height);
        let egui_texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            &target_view,
            wgpu::FilterMode::Linear,
        );
        Ok(Self {
            converter,
            target,
            target_view,
            egui_texture_id,
            input_bind_groups: std::collections::VecDeque::new(),
        })
    }

    fn resize(&mut self, render_state: &RenderState, width: u32, height: u32) {
        let (texture, view) = create_target(&render_state.device, width, height);
        let mut renderer = render_state.renderer.write();
        renderer.free_texture(&self.egui_texture_id);
        self.egui_texture_id =
            renderer.register_native_texture(&render_state.device, &view, wgpu::FilterMode::Linear);
        drop(renderer);
        self.target = texture;
        self.target_view = view;
        self.input_bind_groups.clear();
    }

    fn cached_input_bind_group(
        &mut self,
        frame_id: u64,
        nv12: &wgpu::Texture,
    ) -> anyhow::Result<wgpu::BindGroup> {
        if let Some(pos) = self
            .input_bind_groups
            .iter()
            .position(|cached| cached.frame_id == frame_id)
        {
            let cached = self
                .input_bind_groups
                .remove(pos)
                .expect("cache position came from iter");
            let bind_group = cached.bind_group.clone();
            self.input_bind_groups.push_back(cached);
            return Ok(bind_group);
        }

        // The converter checks that the synthetic metadata matches the
        // BT709/limited parameters it was constructed with.
        let synthetic = OutputFrame {
            data: nv12.clone(),
            metadata: FrameMetadata {
                pts: None,
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
            },
        };
        let bind_group = self
            .converter
            .create_input_bind_group(&synthetic)
            .map_err(|err| anyhow::anyhow!("create_input_bind_group failed: {err}"))?;
        self.input_bind_groups.push_back(CachedInputBindGroup {
            frame_id,
            bind_group: bind_group.clone(),
        });
        while self.input_bind_groups.len() > INPUT_BIND_GROUP_CACHE_FRAMES {
            self.input_bind_groups.pop_front();
        }
        Ok(bind_group)
    }
}

struct Nv12DirectRenderer {
    device: wgpu::Device,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    bind_groups: std::collections::VecDeque<CachedInputBindGroup>,
}

impl Nv12DirectRenderer {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vgs direct nv12 bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vgs direct nv12 sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("nv12_direct.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vgs direct nv12 pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vgs direct nv12 pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(target_format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            device: device.clone(),
            pipeline,
            bind_group_layout,
            sampler,
            bind_groups: std::collections::VecDeque::new(),
        }
    }

    fn cached_bind_group(&mut self, frame_id: u64, texture: &wgpu::Texture) -> wgpu::BindGroup {
        if let Some(pos) = self
            .bind_groups
            .iter()
            .position(|cached| cached.frame_id == frame_id)
        {
            let cached = self
                .bind_groups
                .remove(pos)
                .expect("cache position came from iter");
            let bind_group = cached.bind_group.clone();
            self.bind_groups.push_back(cached);
            return bind_group;
        }

        let y_plane_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("vgs direct nv12 y plane view"),
            format: Some(wgpu::TextureFormat::R8Unorm),
            aspect: wgpu::TextureAspect::Plane0,
            ..Default::default()
        });
        let uv_plane_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("vgs direct nv12 uv plane view"),
            format: Some(wgpu::TextureFormat::Rg8Unorm),
            aspect: wgpu::TextureAspect::Plane1,
            ..Default::default()
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vgs direct nv12 bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&y_plane_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&uv_plane_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.bind_groups.push_back(CachedInputBindGroup {
            frame_id,
            bind_group: bind_group.clone(),
        });
        while self.bind_groups.len() > DIRECT_BIND_GROUP_CACHE_FRAMES {
            self.bind_groups.pop_front();
        }
        bind_group
    }
}

struct Nv12PaintCallback {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
}

impl egui_wgpu::CallbackTrait for Nv12PaintCallback {
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &egui_wgpu::CallbackResources,
    ) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

fn create_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vgs display target"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

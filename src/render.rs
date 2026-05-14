//! Hold a persistent `Rgba8Unorm` texture registered with egui-wgpu, and
//! provide a per-frame `blit` that runs `gpu_video::WgpuNv12ToRgbaConverter`
//! to write decoded NV12 frames into it. The display texture lives on the
//! same `wgpu::Device` as the decoder (shared via [`super::bootstrap`]),
//! so no CPU readback ever happens.

use egui_wgpu::RenderState;
use gpu_video::{
    FrameMetadata, OutputFrame, WgpuNv12ToRgbaConverter,
    parameters::{ColorRange, ColorSpace, WgpuConverterParameters},
};

pub struct Nv12Display {
    converter: WgpuNv12ToRgbaConverter,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    egui_texture_id: egui::TextureId,
    input_bind_groups: std::collections::VecDeque<CachedInputBindGroup>,
    width: u32,
    height: u32,
}

struct CachedInputBindGroup {
    frame_id: u64,
    bind_group: wgpu::BindGroup,
}

const INPUT_BIND_GROUP_CACHE_FRAMES: usize = 8;

impl Nv12Display {
    pub fn new(render_state: &RenderState, width: u32, height: u32) -> anyhow::Result<Self> {
        let device = &render_state.device;
        let converter = WgpuNv12ToRgbaConverter::new(
            device,
            WgpuConverterParameters {
                color_space: ColorSpace::BT709,
                color_range: ColorRange::Limited,
            },
        )
        .map_err(|err| anyhow::anyhow!("WgpuNv12ToRgbaConverter::new failed: {err}"))?;

        let (target, target_view) = create_target(device, width, height);
        let egui_texture_id = render_state.renderer.write().register_native_texture(
            device,
            &target_view,
            wgpu::FilterMode::Linear,
        );
        Ok(Self {
            converter,
            target,
            target_view,
            egui_texture_id,
            input_bind_groups: std::collections::VecDeque::new(),
            width,
            height,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn egui_texture_id(&self) -> egui::TextureId {
        self.egui_texture_id
    }

    pub fn resize(&mut self, render_state: &RenderState, width: u32, height: u32) {
        if (width, height) == (self.width, self.height) {
            return;
        }
        let (texture, view) = create_target(&render_state.device, width, height);
        let mut renderer = render_state.renderer.write();
        renderer.free_texture(&self.egui_texture_id);
        self.egui_texture_id =
            renderer.register_native_texture(&render_state.device, &view, wgpu::FilterMode::Linear);
        drop(renderer);
        self.target = texture;
        self.target_view = view;
        self.width = width;
        self.height = height;
    }

    /// Convert one NV12 frame onto the egui-registered RGBA target. Entirely
    /// GPU-resident: cached input plane bind group, one render pass, one submit.
    pub fn blit(
        &mut self,
        render_state: &RenderState,
        frame_id: u64,
        nv12: &wgpu::Texture,
    ) -> anyhow::Result<()> {
        let bind_group = self.cached_input_bind_group(frame_id, nv12)?;
        let mut encoder =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vgs nv12->rgba"),
                });
        self.converter
            .convert(&mut encoder, &bind_group, &self.target_view);
        render_state.queue.submit(Some(encoder.finish()));
        Ok(())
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

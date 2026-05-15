mod nv12_to_rgba;
mod rgba_to_nv12;

pub use nv12_to_rgba::*;
pub use rgba_to_nv12::*;

use crate::device::{ColorRange, ColorSpace};

use std::sync::Mutex;

/// Configuration for pooled wgpu decoder outputs.
///
/// The pool preallocates `initial_textures` reusable outputs and grows retained
/// capacity on demand up to `max_textures`. If callers hold more decoded frames
/// than that, overflow frames use one-shot textures rather than growing the
/// retained pool without bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuOutputPoolConfig {
    pub initial_textures: usize,
    pub max_textures: usize,
}

impl Default for WgpuOutputPoolConfig {
    fn default() -> Self {
        Self {
            initial_textures: 8,
            max_textures: 12,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WgpuOutputPoolStats {
    pub allocations: u64,
    pub reuses: u64,
    pub overflow_allocations: u64,
    pub copy_fallback_frames: u64,
    pub direct_dst_frames: u64,
    pub reuse_waits: u64,
}

/// A decoded NV12 texture leased from a decoder output pool.
///
/// The underlying `wgpu::Texture` remains valid for the lifetime of this
/// handle. Dropping the handle returns its pool slot to the decoder after a
/// conservative wgpu-device poll at the next reuse point.
pub struct WgpuDecodedTexture {
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    slot_id: u64,
    generation: u64,
    on_drop: Mutex<Option<Box<dyn FnOnce() + Send + 'static>>>,
}

impl WgpuDecodedTexture {
    pub(crate) fn new(
        texture: wgpu::Texture,
        width: u32,
        height: u32,
        slot_id: u64,
        generation: u64,
        on_drop: impl FnOnce() + Send + 'static,
    ) -> Self {
        Self {
            texture,
            width,
            height,
            slot_id,
            generation,
            on_drop: Mutex::new(Some(Box::new(on_drop))),
        }
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn slot_id(&self) -> u64 {
        self.slot_id
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
}

impl Drop for WgpuDecodedTexture {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.lock().unwrap().take() {
            on_drop();
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum WgpuConverterInitError {
    // TODO: Remove once we add more converters
    #[error("Only limited range BT709 is supported")]
    OnlyLimitedBT709Supported,

    #[error(
        "Provided frame does not match the converter's parameters. Expected {expected:?}, actual {actual:?}"
    )]
    IncompatibleFrame {
        expected: (ColorSpace, ColorRange),
        actual: (ColorSpace, ColorRange),
    },
}

/// Parameters for NV12 <-> RGBA texture conversion.
///
/// Used by [`WgpuNv12ToRgbaConverter`] and [`WgpuRgbaToNv12Converter`] to describe
/// the color properties of the NV12 textures.
#[derive(Debug, Clone, Copy)]
pub struct WgpuConverterParameters {
    /// The color space of the NV12 data.
    pub color_space: ColorSpace,

    /// Whether the NV12 data uses full or limited sample range.
    pub color_range: ColorRange,
}

struct WgpuSampler {
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
}

impl WgpuSampler {
    fn new(device: &wgpu::Device) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            }],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(&sampler),
            }],
        });

        Self { bgl, bg }
    }
}

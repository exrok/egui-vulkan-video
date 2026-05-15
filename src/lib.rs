//! Egui-friendly Vulkan video playback. The player decodes recorded H.26x
//! video straight onto the same `wgpu::Device` that egui-wgpu draws with,
//! so raw frames never leave the GPU.
//!
//! Architecture:
//!   * [`bootstrap`] is called in `main.rs` BEFORE `eframe::run_native` so the
//!     `gpu_video::VulkanDevice` it builds becomes eframe's wgpu device too.
//!     This is the only way to display decoded NV12 textures in egui without
//!     a CPU readback.
//!   * [`VideoSource`] (in [`source`]) owns a background thread that reads
//!     encoded chunks from a caller-supplied transport, decodes H.264 / H.265
//!     NAL units into NV12 `wgpu::Texture`s via [`decoder::VideoDecoder`],
//!     and buffers decoded frames timestamp-ordered.
//!   * [`Nv12Display`] (in [`render`]) paints decoded NV12 planes directly in
//!     egui-wgpu's render pass when the adapter supports it. The older
//!     NV12->RGBA texture path is allocated lazily only for fallback callers.
//!
//! On macOS this whole crate is `#[cfg]`-gated off because `gpu-video` only
//! builds on Linux + Windows. Consumers should cfg-gate their UI affordances
//! the same way.

#![cfg(not(target_os = "macos"))]

pub mod cache;
pub mod decoded;
pub mod decoder;
pub mod io_thread;
pub mod payload;
pub mod presentation;
pub mod recorder;
pub mod render;
pub mod runtime;
#[cfg(any(test, feature = "vgs-sim"))]
pub mod sim;
pub mod sm;
pub mod source;
pub mod transport;

use std::collections::BTreeMap;

/// Return the `(key, value)` entry in `map` whose key minimises `|key - t|`.
/// Ties go to the earlier key, matching the "previous-or-equal" preference
/// of both [`crate::decoded::DecodedCache::lookup`] and
/// [`crate::cache::EncodedCache::nearest_keyframe`].
pub(crate) fn nearest_in_btree<V>(map: &BTreeMap<i64, V>, t: i64) -> Option<(i64, &V)> {
    let behind = map.range(..=t).next_back();
    let ahead = map.range((t + 1)..).next();
    match (behind, ahead) {
        (Some((&b, bv)), Some((&a, av))) => {
            if t - b <= a - t {
                Some((b, bv))
            } else {
                Some((a, av))
            }
        }
        (Some((&b, bv)), None) => Some((b, bv)),
        (None, Some((&a, av))) => Some((a, av)),
        (None, None) => None,
    }
}

use std::sync::Arc;

use egui_wgpu::WgpuSetupExisting;
use gpu_video::{
    VulkanDevice, VulkanInstance, parameters::VulkanAdapterDescriptor,
    parameters::VulkanDeviceDescriptor,
};

pub use render::{Nv12Display, Nv12DisplayStats, Nv12RenderPath};
pub use source::VideoSource;

/// Handle to the gpu-video Vulkan context. Cloned into every [`VideoSource`]
/// the GUI spawns so the decoder writes textures on the same device that
/// egui-wgpu samples them on.
pub struct VideoBootstrap {
    pub vulkan_device: Arc<VulkanDevice>,
}

/// Build a `VulkanDevice` and return the `WgpuSetupExisting` that eframe
/// needs to adopt it. Must be called before `eframe::run_native`.
pub fn bootstrap() -> anyhow::Result<(VideoBootstrap, WgpuSetupExisting)> {
    let vulkan_instance = VulkanInstance::new()
        .map_err(|err| anyhow::anyhow!("VulkanInstance::new failed: {err}"))?;

    let adapter_descriptor = VulkanAdapterDescriptor {
        supports_decoding: true,
        supports_encoding: false,
        compatible_surface: None,
    };
    let adapter = vulkan_instance
        .create_adapter(&adapter_descriptor)
        .map_err(|err| anyhow::anyhow!("VulkanInstance::create_adapter failed: {err}"))?;

    let vulkan_device = adapter
        .create_device(&VulkanDeviceDescriptor::default())
        .map_err(|err| anyhow::anyhow!("VulkanAdapter::create_device failed: {err}"))?;

    let setup = WgpuSetupExisting {
        instance: vulkan_instance.wgpu_instance(),
        adapter: vulkan_device.wgpu_adapter(),
        device: vulkan_device.wgpu_device(),
        queue: vulkan_device.wgpu_queue(),
    };

    let bootstrap = VideoBootstrap { vulkan_device };
    Ok((bootstrap, setup))
}

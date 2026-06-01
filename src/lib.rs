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
    VulkanDevice, VulkanInstance,
    capabilities::VulkanAdapterSelectionReport,
    parameters::{VulkanAdapterDescriptor, VulkanDeviceDescriptor, VulkanDeviceSelector},
};

pub use render::{Nv12Display, Nv12DisplayStats, Nv12RenderPath};
pub use source::VideoSource;

/// Handle to the gpu-video Vulkan context. Cloned into every [`VideoSource`]
/// the GUI spawns so the decoder writes textures on the same device that
/// egui-wgpu samples them on.
pub struct VideoBootstrap {
    pub vulkan_device: Arc<VulkanDevice>,
    pub adapter_report: VulkanAdapterSelectionReport,
}

#[derive(Debug, Clone, Default)]
pub struct BootstrapOptions {
    pub device_selector: Option<VulkanDeviceSelector>,
}

impl BootstrapOptions {
    pub fn from_env() -> anyhow::Result<Self> {
        let device_selector = match std::env::var("VGS_VULKAN_DEVICE") {
            Ok(value) if !value.trim().is_empty() => Some(parse_vulkan_device_selector(&value)?),
            _ => None,
        };
        Ok(Self { device_selector })
    }
}

/// Build a `VulkanDevice` and return the `WgpuSetupExisting` that eframe
/// needs to adopt it. Must be called before `eframe::run_native`.
pub fn bootstrap() -> anyhow::Result<(VideoBootstrap, WgpuSetupExisting)> {
    bootstrap_with_options(BootstrapOptions::from_env()?)
}

pub fn bootstrap_with_options(
    options: BootstrapOptions,
) -> anyhow::Result<(VideoBootstrap, WgpuSetupExisting)> {
    let vulkan_instance = VulkanInstance::new()
        .map_err(|err| anyhow::anyhow!("VulkanInstance::new failed: {err}"))?;

    let adapter_descriptor = VulkanAdapterDescriptor {
        supports_decoding: true,
        supports_encoding: false,
        compatible_surface: None,
        device_selector: options.device_selector,
    };
    let adapter_report = vulkan_instance
        .adapter_selection_report(&adapter_descriptor)
        .map_err(|err| anyhow::anyhow!("VulkanInstance::adapter_selection_report failed: {err}"))?;
    let adapter = vulkan_instance
        .create_adapter(&adapter_descriptor)
        .map_err(|err| {
            anyhow::anyhow!("VulkanInstance::create_adapter failed: {err}\n{adapter_report}")
        })?;

    let vulkan_device = adapter
        .create_device(&VulkanDeviceDescriptor::default())
        .map_err(|err| {
            anyhow::anyhow!("VulkanAdapter::create_device failed: {err}\n{adapter_report}")
        })?;

    let setup = WgpuSetupExisting {
        instance: vulkan_instance.wgpu_instance(),
        adapter: vulkan_device.wgpu_adapter(),
        device: vulkan_device.wgpu_device(),
        queue: vulkan_device.wgpu_queue(),
    };

    let bootstrap = VideoBootstrap {
        vulkan_device,
        adapter_report,
    };
    Ok((bootstrap, setup))
}

pub fn parse_vulkan_device_selector(value: &str) -> anyhow::Result<VulkanDeviceSelector> {
    let value = value.trim();
    if value.is_empty() {
        anyhow::bail!("empty Vulkan device selector");
    }

    if let Ok(index) = value.parse::<usize>() {
        return Ok(VulkanDeviceSelector {
            index: Some(index),
            ..Default::default()
        });
    }

    let mut selector = VulkanDeviceSelector::default();
    for raw_part in value.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }

        let Some((key, raw_value)) = part.split_once('=') else {
            if selector.name_substring.replace(part.to_owned()).is_some() {
                anyhow::bail!("duplicate Vulkan device name selector");
            }
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let raw_value = raw_value.trim();
        if raw_value.is_empty() {
            anyhow::bail!("empty value in Vulkan device selector part {part:?}");
        }

        match key.as_str() {
            "index" | "idx" | "i" => {
                if selector
                    .index
                    .replace(raw_value.parse::<usize>().map_err(|err| {
                        anyhow::anyhow!("invalid Vulkan device index {raw_value:?}: {err}")
                    })?)
                    .is_some()
                {
                    anyhow::bail!("duplicate Vulkan device index selector");
                }
            }
            "vendor" | "vendor_id" | "vendor-id" => {
                if selector
                    .vendor_id
                    .replace(parse_u32_selector(raw_value, "vendor id")?)
                    .is_some()
                {
                    anyhow::bail!("duplicate Vulkan device vendor selector");
                }
            }
            "device" | "device_id" | "device-id" => {
                if selector
                    .device_id
                    .replace(parse_u32_selector(raw_value, "device id")?)
                    .is_some()
                {
                    anyhow::bail!("duplicate Vulkan device id selector");
                }
            }
            "name" | "contains" | "substring" => {
                if selector
                    .name_substring
                    .replace(raw_value.to_owned())
                    .is_some()
                {
                    anyhow::bail!("duplicate Vulkan device name selector");
                }
            }
            _ => anyhow::bail!("unknown Vulkan device selector key {key:?}"),
        }
    }

    if selector.is_empty() {
        anyhow::bail!("empty Vulkan device selector");
    }
    Ok(selector)
}

fn parse_u32_selector(value: &str, label: &str) -> anyhow::Result<u32> {
    let value = value.trim();
    if let Some(hex) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16)
            .map_err(|err| anyhow::anyhow!("invalid Vulkan device {label} {value:?}: {err}"))
    } else {
        value
            .parse::<u32>()
            .map_err(|err| anyhow::anyhow!("invalid Vulkan device {label} {value:?}: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::parse_vulkan_device_selector;

    #[test]
    fn parses_vulkan_device_selector_index() {
        let selector = parse_vulkan_device_selector("2").unwrap();
        assert_eq!(selector.index, Some(2));
        assert_eq!(selector.vendor_id, None);
        assert_eq!(selector.device_id, None);
        assert_eq!(selector.name_substring, None);
    }

    #[test]
    fn parses_vulkan_device_selector_fields() {
        let selector =
            parse_vulkan_device_selector("vendor=0x10de, device=9234, name=NVIDIA").unwrap();
        assert_eq!(selector.index, None);
        assert_eq!(selector.vendor_id, Some(0x10de));
        assert_eq!(selector.device_id, Some(9234));
        assert_eq!(selector.name_substring.as_deref(), Some("NVIDIA"));
    }
}

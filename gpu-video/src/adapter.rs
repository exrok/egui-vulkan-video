use ash::vk;
use std::{
    ffi::CStr,
    fmt::{self, Debug},
    sync::Arc,
};
use tracing::{debug, debug_span, warn};

#[cfg(feature = "wgpu")]
use wgpu::hal::{DynAdapter, vulkan::Api as VkApi};

use crate::{
    VulkanDevice, VulkanInitError, VulkanInstance,
    capabilities::EncodeCapabilities,
    device::{
        DECODE_CODEC_EXTENSIONS, DECODE_EXTENSIONS, ENCODE_CODEC_EXTENSIONS, ENCODE_EXTENSIONS,
        REQUIRED_EXTENSIONS, VulkanDeviceDescriptor,
        caps::{DecodeCapabilities, NativeDecodeCapabilities, NativeEncodeCapabilities},
        queues::{QueueIndex, QueueIndices},
    },
};

/// Represents a handle to a physical device.
/// Can be used to create [`VulkanDevice`].
pub struct VulkanAdapter<'a> {
    #[cfg(feature = "wgpu")]
    pub(crate) wgpu_adapter: wgpu::hal::ExposedAdapter<VkApi>,

    pub(crate) instance: &'a VulkanInstance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) queue_indices: QueueIndices<'static>,
    pub(crate) decode_capabilities: Option<NativeDecodeCapabilities>,
    pub(crate) encode_capabilities: Option<NativeEncodeCapabilities>,
    pub(crate) info: AdapterInfo,
}

impl<'a> VulkanAdapter<'a> {
    fn new(
        vulkan_instance: &'a VulkanInstance,
        physical_device_index: usize,
        device: vk::PhysicalDevice,
    ) -> Option<Self> {
        let instance = &vulkan_instance.instance;

        let properties = unsafe { instance.get_physical_device_properties(device) };
        let device_name = properties
            .device_name_as_c_str()
            .map(CStr::to_string_lossy)
            .unwrap_or("unknown".into());

        let _span = debug_span!("creating adapter", device_name = %device_name).entered();

        #[cfg(feature = "wgpu")]
        let wgpu_adapter = expose_wgpu_adapter(vulkan_instance, device)?;

        let mut vk_13_features = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk_13_features);

        unsafe { instance.get_physical_device_features2(device, &mut features) };
        let extensions = match unsafe { instance.enumerate_device_extension_properties(device) } {
            Ok(ext) => ext,
            Err(err) => {
                warn!("Couldn't enumerate device extension properties: {err}");
                return None;
            }
        };

        if vk_13_features.synchronization2 == vk::FALSE {
            debug!("device does not support the required synchronization2 feature");
            return None;
        }

        if let Err(missing) = check_extensions(REQUIRED_EXTENSIONS, &extensions) {
            debug!(missing_extensions = ?missing, "device is missing some required extensions",);
            return None;
        }

        let has_decode_extensions = check_extensions(DECODE_EXTENSIONS, &extensions).is_ok();
        let supported_decode_codec_extensions =
            supported_extensions(DECODE_CODEC_EXTENSIONS, &extensions);
        let supports_any_decoding =
            has_decode_extensions && !supported_decode_codec_extensions.is_empty();
        let supported_decode_operations =
            extensions_to_codec_operations(&supported_decode_codec_extensions);

        let has_encode_extensions = check_extensions(ENCODE_EXTENSIONS, &extensions).is_ok();
        let supported_encode_codec_extensions =
            supported_extensions(ENCODE_CODEC_EXTENSIONS, &extensions);
        let supports_any_encoding =
            has_encode_extensions && !supported_encode_codec_extensions.is_empty();
        let supported_encode_operations =
            extensions_to_codec_operations(&supported_encode_codec_extensions);

        if !supports_any_decoding && !supports_any_encoding {
            debug!("device does not support encoding or decoding extensions");
            return None;
        }

        let queues_len =
            unsafe { instance.get_physical_device_queue_family_properties2_len(device) };
        let mut queues = vec![vk::QueueFamilyProperties2::default(); queues_len];
        let mut video_properties = vec![vk::QueueFamilyVideoPropertiesKHR::default(); queues_len];
        let mut query_result_status_properties =
            vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); queues_len];

        for ((queue, video_properties), query_result_properties) in queues
            .iter_mut()
            .zip(video_properties.iter_mut())
            .zip(query_result_status_properties.iter_mut())
        {
            *queue = queue
                .push_next(query_result_properties)
                .push_next(video_properties);
        }

        unsafe { instance.get_physical_device_queue_family_properties2(device, &mut queues) };

        let decode_capabilities =
            NativeDecodeCapabilities::query(instance, device, supported_decode_operations);

        let encode_capabilities =
            NativeEncodeCapabilities::query(instance, device, supported_encode_operations);

        let queue_counts = queues
            .iter()
            .map(|q| q.queue_family_properties.queue_count)
            .collect::<Vec<_>>();

        let transfer_queue_idx = queues
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_family_properties
                    .queue_flags
                    .contains(vk::QueueFlags::TRANSFER)
                    && !q
                        .queue_family_properties
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS)
            })
            .map(|(i, _)| i)?;

        let compute_queue_idx = queues
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_family_properties
                    .queue_flags
                    .contains(vk::QueueFlags::COMPUTE)
                    && !q
                        .queue_family_properties
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS)
            })
            .map(|(i, _)| i)?;

        let graphics_transfer_compute_queue_idx = queues
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_family_properties.queue_flags.contains(
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER | vk::QueueFlags::COMPUTE,
                )
            })
            .map(|(i, _)| i)?;

        let decode_queue_idx = match supports_any_decoding {
            true => find_video_queue_idx(
                &queues,
                vk::QueueFlags::VIDEO_DECODE_KHR,
                // TODO: for now, we only look for a single queue that supports all decoding
                supported_decode_operations,
            ),
            false => None,
        };
        let encode_queue_idx = match supports_any_encoding {
            true => find_video_queue_idx(
                &queues,
                vk::QueueFlags::VIDEO_ENCODE_KHR,
                // TODO: for now, we only look for a single queue that supports all encoding
                supported_encode_operations,
            ),
            false => None,
        };

        if decode_queue_idx.is_none() && encode_queue_idx.is_none() {
            debug!("device does not have any queues that support video operations");
            return None;
        }

        debug!("decode capabilities: {decode_capabilities:#?}");
        debug!("encode capabilities: {encode_capabilities:#?}");

        let (driver_name, driver_info) = match properties.api_version >= vk::API_VERSION_1_2 {
            true => {
                let mut driver_properties = vk::PhysicalDeviceDriverProperties::default();
                let mut properties2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut driver_properties);
                unsafe {
                    instance.get_physical_device_properties2(device, &mut properties2);
                }

                let driver_name = driver_properties
                    .driver_name_as_c_str()
                    .map(CStr::to_string_lossy)
                    .unwrap_or("unknown".into())
                    .into_owned();
                let driver_info = driver_properties
                    .driver_info_as_c_str()
                    .map(CStr::to_string_lossy)
                    .unwrap_or_default()
                    .into_owned();
                (driver_name, driver_info)
            }
            false => ("unknown".to_owned(), "".to_owned()),
        };

        let decode_profile_names = decode_capability_names(&decode_capabilities.user_facing());
        let encode_profile_names = encode_capability_names(&encode_capabilities.user_facing());
        let supports_decoding = decode_queue_idx.is_some() && !decode_profile_names.is_empty();
        let supports_encoding = encode_queue_idx.is_some() && !encode_profile_names.is_empty();

        if !supports_decoding && !supports_encoding {
            debug!("device does not expose usable video profiles");
            return None;
        }

        let info = AdapterInfo {
            index: physical_device_index,
            name: device_name.into_owned(),
            driver_name,
            driver_info,
            device_type: properties.device_type,
            device_properties: properties,
            supports_decoding,
            supports_encoding,
            decode_capabilities: decode_capabilities.user_facing(),
            encode_capabilities: encode_capabilities.user_facing(),
        };

        Some(Self {
            #[cfg(feature = "wgpu")]
            wgpu_adapter,

            instance: vulkan_instance,
            physical_device: device,
            queue_indices: QueueIndices {
                transfer: QueueIndex {
                    family_index: transfer_queue_idx,
                    queue_count: queue_counts[transfer_queue_idx] as usize,
                    video_properties: video_properties[transfer_queue_idx],
                    query_result_status_properties: query_result_status_properties
                        [transfer_queue_idx],
                },
                compute: QueueIndex {
                    family_index: compute_queue_idx,
                    queue_count: queue_counts[compute_queue_idx] as usize,
                    video_properties: video_properties[compute_queue_idx],
                    query_result_status_properties: query_result_status_properties
                        [compute_queue_idx],
                },
                h264_decode: decode_queue_idx.map(|idx| QueueIndex {
                    family_index: idx,
                    queue_count: queue_counts[idx] as usize,
                    video_properties: video_properties[idx],
                    query_result_status_properties: query_result_status_properties[idx],
                }),
                encode: encode_queue_idx.map(|idx| QueueIndex {
                    family_index: idx,
                    queue_count: queue_counts[idx] as usize,
                    video_properties: video_properties[idx],
                    query_result_status_properties: query_result_status_properties[idx],
                }),
                graphics_transfer_compute: QueueIndex {
                    family_index: graphics_transfer_compute_queue_idx,
                    queue_count: 1, // Currently we can only handle 1 queue
                    video_properties: video_properties[graphics_transfer_compute_queue_idx],
                    query_result_status_properties: query_result_status_properties
                        [graphics_transfer_compute_queue_idx],
                },
            },
            decode_capabilities: if supports_any_decoding {
                Some(decode_capabilities)
            } else {
                None
            },
            encode_capabilities: if supports_any_encoding {
                Some(encode_capabilities)
            } else {
                None
            },
            info,
        })
    }

    pub fn supports_decoding(&self) -> bool {
        self.info.supports_decoding
    }

    pub fn supports_encoding(&self) -> bool {
        self.info.supports_encoding
    }

    #[cfg(feature = "wgpu")]
    pub fn supports_surface(&self, surface: &wgpu::Surface<'_>) -> bool {
        unsafe {
            surface
                .as_hal::<VkApi>()
                .and_then(|surface| {
                    self.wgpu_adapter
                        .adapter
                        .surface_capabilities(&surface as &wgpu::hal::vulkan::Surface)
                })
                .is_some()
        }
    }

    pub fn create_device(
        self,
        descriptor: &VulkanDeviceDescriptor,
    ) -> Result<Arc<VulkanDevice>, VulkanInitError> {
        Ok(VulkanDevice::new(self.instance, self, descriptor)?.into())
    }

    pub fn info(&self) -> &AdapterInfo {
        &self.info
    }
}

// TODO: maybe there should be a way of specifying power preference / device preference (like wgpu)
/// Describes a [`VulkanAdapter`].
/// Used by [`VulkanInstance::create_adapter`]
#[cfg(feature = "wgpu")]
pub struct VulkanAdapterDescriptor<'a> {
    pub supports_decoding: bool,
    pub supports_encoding: bool,
    pub compatible_surface: Option<&'a wgpu::Surface<'a>>,
    pub device_selector: Option<VulkanDeviceSelector>,
}

#[cfg(not(feature = "wgpu"))]
pub struct VulkanAdapterDescriptor {
    pub supports_decoding: bool,
    pub supports_encoding: bool,
    pub device_selector: Option<VulkanDeviceSelector>,
}

#[cfg(feature = "wgpu")]
impl Default for VulkanAdapterDescriptor<'_> {
    fn default() -> Self {
        Self {
            supports_decoding: true,
            supports_encoding: false,
            compatible_surface: None,
            device_selector: None,
        }
    }
}

#[cfg(not(feature = "wgpu"))]
impl Default for VulkanAdapterDescriptor {
    fn default() -> Self {
        Self {
            supports_decoding: true,
            supports_encoding: false,
            device_selector: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VulkanDeviceSelector {
    pub index: Option<usize>,
    pub vendor_id: Option<u32>,
    pub device_id: Option<u32>,
    pub name_substring: Option<String>,
}

impl VulkanDeviceSelector {
    pub fn is_empty(&self) -> bool {
        self.index.is_none()
            && self.vendor_id.is_none()
            && self.device_id.is_none()
            && self.name_substring.is_none()
    }

    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(index) = self.index {
            parts.push(format!("index={index}"));
        }
        if let Some(vendor_id) = self.vendor_id {
            parts.push(format!("vendor=0x{vendor_id:04x}"));
        }
        if let Some(device_id) = self.device_id {
            parts.push(format!("device=0x{device_id:04x}"));
        }
        if let Some(name_substring) = &self.name_substring {
            parts.push(format!("name contains {name_substring:?}"));
        }
        if parts.is_empty() {
            "none".to_owned()
        } else {
            parts.join(", ")
        }
    }

    pub(crate) fn matches_info(&self, info: &AdapterInfo) -> bool {
        self.matches_device_fields(
            info.index,
            info.device_properties.vendor_id,
            info.device_properties.device_id,
            &info.name,
        )
    }

    fn matches_diagnostic(&self, diagnostic: &VulkanAdapterDiagnostic) -> bool {
        self.matches_device_fields(
            diagnostic.index,
            diagnostic.vendor_id,
            diagnostic.device_id,
            &diagnostic.name,
        )
    }

    fn matches_device_fields(
        &self,
        index: usize,
        vendor_id: u32,
        device_id: u32,
        name: &str,
    ) -> bool {
        if self.index.is_some_and(|selected| selected != index) {
            return false;
        }
        if self.vendor_id.is_some_and(|selected| selected != vendor_id) {
            return false;
        }
        if self.device_id.is_some_and(|selected| selected != device_id) {
            return false;
        }
        if let Some(name_substring) = &self.name_substring {
            let name = name.to_ascii_lowercase();
            let name_substring = name_substring.to_ascii_lowercase();
            if !name.contains(&name_substring) {
                return false;
            }
        }
        true
    }
}

pub struct AdapterInfo {
    pub index: usize,
    pub name: String,
    pub driver_name: String,
    pub driver_info: String,
    pub device_type: vk::PhysicalDeviceType,
    pub supports_decoding: bool,
    pub supports_encoding: bool,
    pub device_properties: vk::PhysicalDeviceProperties,
    pub decode_capabilities: DecodeCapabilities,
    pub encode_capabilities: EncodeCapabilities,
}

impl Debug for AdapterInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        let version = {
            let version = self.device_properties.api_version;
            let major = vk::api_version_major(version);
            let minor = vk::api_version_minor(version);
            let patch = vk::api_version_patch(version);

            format!("{major}.{minor}.{patch}")
        };
        f.debug_struct("AdapterInfo")
            .field("index", &self.index)
            .field("name", &self.name)
            .field("device_type", &self.device_type)
            .field("api_version", &version)
            .field("driver", &self.driver_name)
            .field("driver_info", &self.driver_info)
            .field("vendor", &self.device_properties.vendor_id)
            .field("device", &self.device_properties.device_id)
            .field("supports_decoding", &self.supports_decoding)
            .field("supports_encoding", &self.supports_encoding)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct VulkanAdapterSelectionReport {
    pub requires_decoding: bool,
    pub requires_encoding: bool,
    pub compatible_surface_required: bool,
    pub device_selector: Option<VulkanDeviceSelector>,
    pub selected_device_index: Option<usize>,
    pub devices: Vec<VulkanAdapterDiagnostic>,
}

impl fmt::Display for VulkanAdapterSelectionReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Vulkan adapter selection report:")?;
        let selector = self
            .device_selector
            .as_ref()
            .map(VulkanDeviceSelector::describe)
            .unwrap_or_else(|| "none".to_owned());
        writeln!(
            f,
            "  requirements: decode={} encode={} surface={} selector={}",
            self.requires_decoding,
            self.requires_encoding,
            self.compatible_surface_required,
            selector
        )?;
        match self.selected_device_index {
            Some(index) => writeln!(f, "  selected physical device: #{index}")?,
            None => writeln!(f, "  selected physical device: none")?,
        }

        if self.devices.is_empty() {
            writeln!(f, "  no Vulkan physical devices were enumerated")?;
            return Ok(());
        }

        writeln!(f, "  considered physical devices:")?;
        for device in &self.devices {
            let status = if device.selected {
                "selected"
            } else if device.is_suitable() {
                "suitable"
            } else {
                "discarded"
            };
            writeln!(
                f,
                "    #{index}: {name} ({device_type:?}) vendor=0x{vendor:04x} device=0x{device_id:04x} api={api_version} status={status}",
                index = device.index,
                name = device.name,
                device_type = device.device_type,
                vendor = device.vendor_id,
                device_id = device.device_id,
                api_version = device.api_version,
            )?;
            writeln!(
                f,
                "      driver: {} {}",
                device.driver_name, device.driver_info
            )?;
            writeln!(
                f,
                "      wgpu_exposed={} synchronization2={} surface_compatible={}",
                device.wgpu_exposed,
                device.synchronization2,
                optional_bool(device.surface_compatible)
            )?;
            writeln!(
                f,
                "      required_extensions_missing={}",
                join_or_none(&device.required_extensions_missing)
            )?;
            writeln!(
                f,
                "      decode: base_ext={} codecs={} queue={} profiles={}",
                device.decode_extension_present,
                join_or_none(&device.decode_codec_extensions),
                optional_usize(device.decode_queue_family_index),
                join_or_none(&device.decode_profiles)
            )?;
            writeln!(
                f,
                "      encode: base_ext={} codecs={} queue={} profiles={}",
                device.encode_extension_present,
                join_or_none(&device.encode_codec_extensions),
                optional_usize(device.encode_queue_family_index),
                join_or_none(&device.encode_profiles)
            )?;
            writeln!(
                f,
                "      support queues: transfer={} compute={} graphics_transfer_compute={}",
                optional_usize(device.transfer_queue_family_index),
                optional_usize(device.compute_queue_family_index),
                optional_usize(device.graphics_transfer_compute_queue_family_index)
            )?;
            if !device.gpu_video_rejection_reasons.is_empty() {
                writeln!(
                    f,
                    "      gpu-video rejection: {}",
                    device.gpu_video_rejection_reasons.join("; ")
                )?;
            }
            if !device.descriptor_rejection_reasons.is_empty() {
                writeln!(
                    f,
                    "      descriptor rejection: {}",
                    device.descriptor_rejection_reasons.join("; ")
                )?;
            }
            if !device.queue_families.is_empty() {
                writeln!(f, "      queue families:")?;
                for queue in &device.queue_families {
                    writeln!(
                        f,
                        "        q{} count={} flags={} video_ops={} query_result_status={}",
                        queue.index,
                        queue.queue_count,
                        format_queue_flags(queue.queue_flags),
                        format_video_operations(queue.video_codec_operations),
                        queue.query_result_status_support
                    )?;
                }
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct VulkanAdapterDiagnostic {
    pub index: usize,
    pub name: String,
    pub driver_name: String,
    pub driver_info: String,
    pub device_type: vk::PhysicalDeviceType,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: String,
    pub wgpu_exposed: bool,
    pub synchronization2: bool,
    pub surface_compatible: Option<bool>,
    pub required_extensions_missing: Vec<String>,
    pub decode_extension_present: bool,
    pub decode_codec_extensions: Vec<String>,
    pub encode_extension_present: bool,
    pub encode_codec_extensions: Vec<String>,
    pub decode_queue_family_index: Option<usize>,
    pub encode_queue_family_index: Option<usize>,
    pub transfer_queue_family_index: Option<usize>,
    pub compute_queue_family_index: Option<usize>,
    pub graphics_transfer_compute_queue_family_index: Option<usize>,
    pub supports_decoding: bool,
    pub supports_encoding: bool,
    pub decode_profiles: Vec<String>,
    pub encode_profiles: Vec<String>,
    pub queue_families: Vec<VulkanQueueFamilyDiagnostic>,
    pub gpu_video_rejection_reasons: Vec<String>,
    pub descriptor_rejection_reasons: Vec<String>,
    pub selected: bool,
}

impl VulkanAdapterDiagnostic {
    pub fn is_suitable(&self) -> bool {
        self.gpu_video_rejection_reasons.is_empty() && self.descriptor_rejection_reasons.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct VulkanQueueFamilyDiagnostic {
    pub index: usize,
    pub queue_count: u32,
    pub queue_flags: vk::QueueFlags,
    pub video_codec_operations: vk::VideoCodecOperationFlagsKHR,
    pub query_result_status_support: bool,
}

/// This macro will iterate over the `p_next` chain of the base struct until it finds a struct,
/// which matches the given type. After that it will execute the given action on the found struct.
///
/// # Example
/// ```ignore
/// unsafe {
///     find_ext!(queue_family_properties, found_extension @ ash::vk::QueueFamilyVideoPropertiesKHR => {
///         dbg!(found_extension)
///     });
/// }
/// ```
#[cfg_attr(doctest, macro_export)]
macro_rules! find_ext {
    ($base:expr, $var:ident @ $ext:ty => $action:stmt) => {
        let mut next = $base.p_next.cast::<ash::vk::BaseOutStructure>();
        while !next.is_null() {
            ash::match_out_struct!(match next {
                $var @ $ext => {
                    $action
                    break;
                }
            });

            next = (*next).p_next;
        }
    };
}

pub(crate) fn iter_adapters<'a>(
    vulkan_instance: &'a VulkanInstance,
) -> Result<impl Iterator<Item = VulkanAdapter<'a>> + 'a, VulkanInitError> {
    let physical_devices = unsafe { vulkan_instance.instance.enumerate_physical_devices()? };
    Ok(physical_devices
        .into_iter()
        .enumerate()
        .filter_map(move |(index, device)| VulkanAdapter::new(vulkan_instance, index, device)))
}

pub(crate) fn adapter_selection_report(
    vulkan_instance: &VulkanInstance,
    descriptor: &VulkanAdapterDescriptor,
) -> Result<VulkanAdapterSelectionReport, VulkanInitError> {
    let physical_devices = unsafe { vulkan_instance.instance.enumerate_physical_devices()? };
    let mut devices = physical_devices
        .into_iter()
        .enumerate()
        .map(|(index, device)| inspect_physical_device(vulkan_instance, descriptor, index, device))
        .collect::<Vec<_>>();
    let selected_device_index = devices
        .iter()
        .find(|device| device.is_suitable())
        .map(|device| device.index);

    if let Some(selected_device_index) = selected_device_index
        && let Some(device) = devices
            .iter_mut()
            .find(|device| device.index == selected_device_index)
    {
        device.selected = true;
    }

    #[cfg(feature = "wgpu")]
    let compatible_surface_required = descriptor.compatible_surface.is_some();
    #[cfg(not(feature = "wgpu"))]
    let compatible_surface_required = false;

    Ok(VulkanAdapterSelectionReport {
        requires_decoding: descriptor.supports_decoding,
        requires_encoding: descriptor.supports_encoding,
        compatible_surface_required,
        device_selector: descriptor.device_selector.clone(),
        selected_device_index,
        devices,
    })
}

fn inspect_physical_device(
    vulkan_instance: &VulkanInstance,
    descriptor: &VulkanAdapterDescriptor,
    index: usize,
    device: vk::PhysicalDevice,
) -> VulkanAdapterDiagnostic {
    let instance = &vulkan_instance.instance;
    let properties = unsafe { instance.get_physical_device_properties(device) };
    let name = properties
        .device_name_as_c_str()
        .map(CStr::to_string_lossy)
        .unwrap_or("unknown".into())
        .into_owned();
    let api_version = format_api_version(properties.api_version);
    let (driver_name, driver_info) = driver_properties(instance, device, &properties);

    #[cfg(feature = "wgpu")]
    let wgpu_adapter = expose_wgpu_adapter(vulkan_instance, device);
    #[cfg(feature = "wgpu")]
    let wgpu_exposed = wgpu_adapter.is_some();
    #[cfg(not(feature = "wgpu"))]
    let wgpu_exposed = true;

    #[cfg(feature = "wgpu")]
    let surface_compatible = descriptor.compatible_surface.map(|surface| unsafe {
        surface
            .as_hal::<VkApi>()
            .and_then(|surface| {
                wgpu_adapter.as_ref().and_then(|adapter| {
                    adapter
                        .adapter
                        .surface_capabilities(&surface as &wgpu::hal::vulkan::Surface)
                })
            })
            .is_some()
    });
    #[cfg(not(feature = "wgpu"))]
    let surface_compatible = None;

    let mut gpu_video_rejection_reasons = Vec::new();
    let mut descriptor_rejection_reasons = Vec::new();

    #[cfg(feature = "wgpu")]
    if !wgpu_exposed {
        gpu_video_rejection_reasons.push("wgpu could not expose this physical device".to_owned());
    }

    let mut vk_13_features = vk::PhysicalDeviceVulkan13Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk_13_features);
    unsafe { instance.get_physical_device_features2(device, &mut features) };
    let synchronization2 = vk_13_features.synchronization2 == vk::TRUE;
    if !synchronization2 {
        gpu_video_rejection_reasons
            .push("missing required Vulkan synchronization2 feature".to_owned());
    }

    let mut required_extensions_missing = Vec::new();
    let mut decode_extension_present = false;
    let mut decode_codec_extensions = Vec::new();
    let mut encode_extension_present = false;
    let mut encode_codec_extensions = Vec::new();
    let mut supported_decode_operations = vk::VideoCodecOperationFlagsKHR::empty();
    let mut supported_encode_operations = vk::VideoCodecOperationFlagsKHR::empty();

    match unsafe { instance.enumerate_device_extension_properties(device) } {
        Ok(extensions) => {
            if let Err(missing) = check_extensions(REQUIRED_EXTENSIONS, &extensions) {
                required_extensions_missing = cstr_names(&missing);
                gpu_video_rejection_reasons.push(format!(
                    "missing required device extensions: {}",
                    join_or_none(&required_extensions_missing)
                ));
            }

            decode_extension_present = check_extensions(DECODE_EXTENSIONS, &extensions).is_ok();
            let supported_decode_codec_extensions =
                supported_extensions(DECODE_CODEC_EXTENSIONS, &extensions);
            decode_codec_extensions = cstr_names(&supported_decode_codec_extensions);
            supported_decode_operations =
                extensions_to_codec_operations(&supported_decode_codec_extensions);

            encode_extension_present = check_extensions(ENCODE_EXTENSIONS, &extensions).is_ok();
            let supported_encode_codec_extensions =
                supported_extensions(ENCODE_CODEC_EXTENSIONS, &extensions);
            encode_codec_extensions = cstr_names(&supported_encode_codec_extensions);
            supported_encode_operations =
                extensions_to_codec_operations(&supported_encode_codec_extensions);

            if (!decode_extension_present || decode_codec_extensions.is_empty())
                && (!encode_extension_present || encode_codec_extensions.is_empty())
            {
                gpu_video_rejection_reasons.push(
                    "missing Vulkan Video encode/decode extension set (need base queue extension plus at least one codec extension)"
                        .to_owned(),
                );
            }
        }
        Err(err) => {
            gpu_video_rejection_reasons.push(format!(
                "could not enumerate device extension properties: {err}"
            ));
        }
    }

    let queues_len = unsafe { instance.get_physical_device_queue_family_properties2_len(device) };
    let mut queues = vec![vk::QueueFamilyProperties2::default(); queues_len];
    let mut video_properties = vec![vk::QueueFamilyVideoPropertiesKHR::default(); queues_len];
    let mut query_result_status_properties =
        vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); queues_len];

    for ((queue, video_properties), query_result_properties) in queues
        .iter_mut()
        .zip(video_properties.iter_mut())
        .zip(query_result_status_properties.iter_mut())
    {
        *queue = queue
            .push_next(query_result_properties)
            .push_next(video_properties);
    }

    unsafe { instance.get_physical_device_queue_family_properties2(device, &mut queues) };

    let queue_families = queues
        .iter()
        .enumerate()
        .map(|(queue_index, queue)| {
            let mut video_codec_operations = vk::VideoCodecOperationFlagsKHR::empty();
            let mut query_result_status_support = false;
            unsafe {
                find_ext!(queue, video_properties @ vk::QueueFamilyVideoPropertiesKHR => {
                    video_codec_operations = video_properties.video_codec_operations;
                });
                find_ext!(queue, query_result_status_properties @ vk::QueueFamilyQueryResultStatusPropertiesKHR => {
                    query_result_status_support =
                        query_result_status_properties.query_result_status_support == vk::TRUE;
                });
            }

            VulkanQueueFamilyDiagnostic {
                index: queue_index,
                queue_count: queue.queue_family_properties.queue_count,
                queue_flags: queue.queue_family_properties.queue_flags,
                video_codec_operations,
                query_result_status_support,
            }
        })
        .collect::<Vec<_>>();

    let transfer_queue_family_index = find_transfer_queue_idx(&queues);
    if transfer_queue_family_index.is_none() {
        gpu_video_rejection_reasons.push("missing non-graphics transfer queue family".to_owned());
    }

    let compute_queue_family_index = find_compute_queue_idx(&queues);
    if compute_queue_family_index.is_none() {
        gpu_video_rejection_reasons.push("missing non-graphics compute queue family".to_owned());
    }

    let graphics_transfer_compute_queue_family_index =
        find_graphics_transfer_compute_queue_idx(&queues);
    if graphics_transfer_compute_queue_family_index.is_none() {
        gpu_video_rejection_reasons
            .push("missing graphics+transfer+compute queue family for wgpu".to_owned());
    }

    let has_decode_extension_set = decode_extension_present && !decode_codec_extensions.is_empty();
    let decode_queue_family_index = has_decode_extension_set
        .then(|| {
            find_video_queue_idx(
                &queues,
                vk::QueueFlags::VIDEO_DECODE_KHR,
                supported_decode_operations,
            )
        })
        .flatten();

    let has_encode_extension_set = encode_extension_present && !encode_codec_extensions.is_empty();
    let encode_queue_family_index = has_encode_extension_set
        .then(|| {
            find_video_queue_idx(
                &queues,
                vk::QueueFlags::VIDEO_ENCODE_KHR,
                supported_encode_operations,
            )
        })
        .flatten();

    if decode_queue_family_index.is_none() && encode_queue_family_index.is_none() {
        gpu_video_rejection_reasons
            .push("missing video queue family for advertised codec operations".to_owned());
    }

    let decode_capabilities =
        NativeDecodeCapabilities::query(instance, device, supported_decode_operations);
    let decode_profiles = if has_decode_extension_set {
        decode_capability_names(&decode_capabilities.user_facing())
    } else {
        Vec::new()
    };
    let encode_capabilities =
        NativeEncodeCapabilities::query(instance, device, supported_encode_operations);
    let encode_profiles = if has_encode_extension_set {
        encode_capability_names(&encode_capabilities.user_facing())
    } else {
        Vec::new()
    };

    let supports_decoding = decode_queue_family_index.is_some() && !decode_profiles.is_empty();
    let supports_encoding = encode_queue_family_index.is_some() && !encode_profiles.is_empty();
    if !supports_decoding && !supports_encoding {
        gpu_video_rejection_reasons.push(
            "no usable Vulkan Video decode or encode profile remained after queue/capability checks"
                .to_owned(),
        );
    }

    let partial = VulkanAdapterDiagnostic {
        index,
        name,
        driver_name,
        driver_info,
        device_type: properties.device_type,
        vendor_id: properties.vendor_id,
        device_id: properties.device_id,
        api_version,
        wgpu_exposed,
        synchronization2,
        surface_compatible,
        required_extensions_missing,
        decode_extension_present,
        decode_codec_extensions,
        encode_extension_present,
        encode_codec_extensions,
        decode_queue_family_index,
        encode_queue_family_index,
        transfer_queue_family_index,
        compute_queue_family_index,
        graphics_transfer_compute_queue_family_index,
        supports_decoding,
        supports_encoding,
        decode_profiles,
        encode_profiles,
        queue_families,
        gpu_video_rejection_reasons,
        descriptor_rejection_reasons: Vec::new(),
        selected: false,
    };

    if let Some(selector) = &descriptor.device_selector
        && !selector.matches_diagnostic(&partial)
    {
        descriptor_rejection_reasons.push(format!(
            "does not match requested device selector ({})",
            selector.describe()
        ));
    }
    if descriptor.supports_decoding && !partial.supports_decoding {
        descriptor_rejection_reasons.push(format!(
            "descriptor requires decoding support ({})",
            decode_rejection_detail(&partial)
        ));
    }
    if descriptor.supports_encoding && !partial.supports_encoding {
        descriptor_rejection_reasons.push(format!(
            "descriptor requires encoding support ({})",
            encode_rejection_detail(&partial)
        ));
    }
    if partial.surface_compatible == Some(false) {
        descriptor_rejection_reasons
            .push("descriptor requires compatibility with the requested surface".to_owned());
    }

    VulkanAdapterDiagnostic {
        descriptor_rejection_reasons,
        ..partial
    }
}

/// Returns the list of missing extensions
fn check_extensions<'a>(
    required_extensions: &'a [&'a CStr],
    available_extensions: &'a [vk::ExtensionProperties],
) -> Result<(), Vec<&'a CStr>> {
    let missing = required_extensions
        .iter()
        .copied()
        .filter(|&required_name| {
            !available_extensions.iter().any(|ext| {
                let Ok(name) = ext.extension_name_as_c_str() else {
                    return false;
                };

                name == required_name
            })
        })
        .collect::<Vec<_>>();

    if !missing.is_empty() {
        return Err(missing);
    }

    Ok(())
}

fn supported_extensions<'a>(
    required_extensions: &'a [&'a CStr],
    available_extensions: &'a [vk::ExtensionProperties],
) -> Vec<&'a CStr> {
    required_extensions
        .iter()
        .copied()
        .filter(|&required_name| {
            available_extensions.iter().any(|ext| {
                let Ok(name) = ext.extension_name_as_c_str() else {
                    return false;
                };

                name == required_name
            })
        })
        .collect()
}

fn extensions_to_codec_operations(extensions: &[&CStr]) -> vk::VideoCodecOperationFlagsKHR {
    extensions
        .iter()
        .copied()
        .fold(vk::VideoCodecOperationFlagsKHR::empty(), |acc, ext| {
            acc | match ext {
                name if name == vk::KHR_VIDEO_ENCODE_H264_NAME => {
                    vk::VideoCodecOperationFlagsKHR::ENCODE_H264
                }
                name if name == vk::KHR_VIDEO_ENCODE_H265_NAME => {
                    vk::VideoCodecOperationFlagsKHR::ENCODE_H265
                }
                name if name == vk::KHR_VIDEO_DECODE_H264_NAME => {
                    vk::VideoCodecOperationFlagsKHR::DECODE_H264
                }
                name if name == vk::KHR_VIDEO_DECODE_H265_NAME => {
                    vk::VideoCodecOperationFlagsKHR::DECODE_H265
                }
                _ => vk::VideoCodecOperationFlagsKHR::empty(),
            }
        })
}

fn find_transfer_queue_idx(queues: &[vk::QueueFamilyProperties2<'_>]) -> Option<usize> {
    queues
        .iter()
        .enumerate()
        .find(|(_, q)| {
            q.queue_family_properties
                .queue_flags
                .contains(vk::QueueFlags::TRANSFER)
                && !q
                    .queue_family_properties
                    .queue_flags
                    .intersects(vk::QueueFlags::GRAPHICS)
        })
        .map(|(i, _)| i)
}

fn find_compute_queue_idx(queues: &[vk::QueueFamilyProperties2<'_>]) -> Option<usize> {
    queues
        .iter()
        .enumerate()
        .find(|(_, q)| {
            q.queue_family_properties
                .queue_flags
                .contains(vk::QueueFlags::COMPUTE)
                && !q
                    .queue_family_properties
                    .queue_flags
                    .intersects(vk::QueueFlags::GRAPHICS)
        })
        .map(|(i, _)| i)
}

fn find_graphics_transfer_compute_queue_idx(
    queues: &[vk::QueueFamilyProperties2<'_>],
) -> Option<usize> {
    queues
        .iter()
        .enumerate()
        .find(|(_, q)| {
            q.queue_family_properties.queue_flags.contains(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER | vk::QueueFlags::COMPUTE,
            )
        })
        .map(|(i, _)| i)
}

fn find_video_queue_idx(
    queues: &[vk::QueueFamilyProperties2<'_>],
    queue_flag: vk::QueueFlags,
    video_codec_operation: vk::VideoCodecOperationFlagsKHR,
) -> Option<usize> {
    for (i, queue) in queues.iter().enumerate() {
        if !queue
            .queue_family_properties
            .queue_flags
            .contains(queue_flag)
        {
            continue;
        }

        unsafe {
            find_ext!(queue, video_properties @ vk::QueueFamilyVideoPropertiesKHR =>
                if video_properties
                    .video_codec_operations
                    .contains(video_codec_operation)
                {
                    return Some(i);
                }
            );
        }
    }

    None
}

fn driver_properties(
    instance: &crate::wrappers::Instance,
    device: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
) -> (String, String) {
    match properties.api_version >= vk::API_VERSION_1_2 {
        true => {
            let mut driver_properties = vk::PhysicalDeviceDriverProperties::default();
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut driver_properties);
            unsafe {
                instance.get_physical_device_properties2(device, &mut properties2);
            }

            let driver_name = driver_properties
                .driver_name_as_c_str()
                .map(CStr::to_string_lossy)
                .unwrap_or("unknown".into())
                .into_owned();
            let driver_info = driver_properties
                .driver_info_as_c_str()
                .map(CStr::to_string_lossy)
                .unwrap_or_default()
                .into_owned();
            (driver_name, driver_info)
        }
        false => ("unknown".to_owned(), "".to_owned()),
    }
}

fn format_api_version(version: u32) -> String {
    let major = vk::api_version_major(version);
    let minor = vk::api_version_minor(version);
    let patch = vk::api_version_patch(version);
    format!("{major}.{minor}.{patch}")
}

fn cstr_names(names: &[&CStr]) -> Vec<String> {
    names
        .iter()
        .map(|name| name.to_string_lossy().into_owned())
        .collect()
}

fn decode_capability_names(caps: &DecodeCapabilities) -> Vec<String> {
    let mut profiles = Vec::new();
    if let Some(h264) = caps.h264 {
        if h264.baseline_profile.is_some() {
            profiles.push("H.264 baseline".to_owned());
        }
        if h264.main_profile.is_some() {
            profiles.push("H.264 main".to_owned());
        }
        if h264.high_profile.is_some() {
            profiles.push("H.264 high".to_owned());
        }
    }
    if let Some(h265) = caps.h265
        && h265.main_profile.is_some()
    {
        profiles.push("H.265 main".to_owned());
    }
    profiles
}

fn encode_capability_names(caps: &EncodeCapabilities) -> Vec<String> {
    let mut profiles = Vec::new();
    if let Some(h264) = caps.h264 {
        if h264.baseline_profile.is_some() {
            profiles.push("H.264 baseline".to_owned());
        }
        if h264.main_profile.is_some() {
            profiles.push("H.264 main".to_owned());
        }
        if h264.high_profile.is_some() {
            profiles.push("H.264 high".to_owned());
        }
    }
    if let Some(h265) = caps.h265
        && h265.main_profile.is_some()
    {
        profiles.push("H.265 main".to_owned());
    }
    profiles
}

fn join_or_none(values: &[String]) -> String {
    if values.is_empty() {
        "none".to_owned()
    } else {
        values.join(", ")
    }
}

fn optional_usize(value: Option<usize>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "none".to_owned())
}

fn optional_bool(value: Option<bool>) -> String {
    value
        .map(|value| value.to_string())
        .unwrap_or_else(|| "not checked".to_owned())
}

fn format_queue_flags(flags: vk::QueueFlags) -> String {
    if flags.is_empty() {
        "none".to_owned()
    } else {
        format!("{flags:?}")
    }
}

fn format_video_operations(flags: vk::VideoCodecOperationFlagsKHR) -> String {
    if flags.is_empty() {
        "none".to_owned()
    } else {
        let mut names = Vec::new();
        if flags.contains(vk::VideoCodecOperationFlagsKHR::DECODE_H264) {
            names.push("decode_h264");
        }
        if flags.contains(vk::VideoCodecOperationFlagsKHR::DECODE_H265) {
            names.push("decode_h265");
        }
        if flags.contains(vk::VideoCodecOperationFlagsKHR::ENCODE_H264) {
            names.push("encode_h264");
        }
        if flags.contains(vk::VideoCodecOperationFlagsKHR::ENCODE_H265) {
            names.push("encode_h265");
        }
        if names.is_empty() {
            format!("{flags:?}")
        } else {
            names.join(", ")
        }
    }
}

fn decode_rejection_detail(device: &VulkanAdapterDiagnostic) -> String {
    if !device.decode_extension_present {
        "missing VK_KHR_video_decode_queue".to_owned()
    } else if device.decode_codec_extensions.is_empty() {
        "missing H.264/H.265 decode codec extension".to_owned()
    } else if device.decode_queue_family_index.is_none() {
        format!(
            "no queue family advertises required decode operations for codecs {}",
            join_or_none(&device.decode_codec_extensions)
        )
    } else if device.decode_profiles.is_empty() {
        "decode queue exists, but no usable NV12 H.264/H.265 decode profile could be queried"
            .to_owned()
    } else {
        "decode capability was rejected by another required adapter check".to_owned()
    }
}

fn encode_rejection_detail(device: &VulkanAdapterDiagnostic) -> String {
    if !device.encode_extension_present {
        "missing VK_KHR_video_encode_queue".to_owned()
    } else if device.encode_codec_extensions.is_empty() {
        "missing H.264/H.265 encode codec extension".to_owned()
    } else if device.encode_queue_family_index.is_none() {
        format!(
            "no queue family advertises required encode operations for codecs {}",
            join_or_none(&device.encode_codec_extensions)
        )
    } else if device.encode_profiles.is_empty() {
        "encode queue exists, but no usable H.264/H.265 encode profile could be queried".to_owned()
    } else {
        "encode capability was rejected by another required adapter check".to_owned()
    }
}

#[cfg(feature = "wgpu")]
fn expose_wgpu_adapter(
    vulkan_instance: &VulkanInstance,
    device: vk::PhysicalDevice,
) -> Option<wgpu::hal::ExposedAdapter<VkApi>> {
    let wgpu_instance = &vulkan_instance.wgpu_instance;
    let wgpu_instance = unsafe { wgpu_instance.as_hal::<VkApi>() }.unwrap();
    wgpu_instance.expose_adapter(device)
}

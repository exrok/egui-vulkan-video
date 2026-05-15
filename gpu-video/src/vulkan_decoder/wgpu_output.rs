use std::sync::{Arc, Mutex};

use ash::vk;

use crate::{
    VulkanDecoderError, VulkanDevice, WgpuDecodedTexture, WgpuOutputPoolConfig,
    WgpuOutputPoolStats,
    wrappers::{Image, ImageLayoutTracker, SemaphoreWaitValue},
};

use super::{DecodeSubmissionImageInfo, DecoderTracker, DecoderTrackerWaitState};

pub(crate) struct WgpuOutputTexturePool {
    vulkan_device: Arc<VulkanDevice>,
    image_layout_tracker: Arc<Mutex<ImageLayoutTracker>>,
    config: WgpuOutputPoolConfig,
    inner: Arc<Mutex<PoolInner>>,
}

struct PoolInner {
    slots: Vec<PoolSlot>,
    available: Vec<usize>,
    retired: Vec<usize>,
    next_slot_id: u64,
    stats: WgpuOutputPoolStats,
}

struct PoolSlot {
    id: u64,
    generation: u64,
    image: Arc<Image>,
    texture: wgpu::Texture,
    in_use: bool,
}

struct AcquiredSlot {
    index: usize,
    id: u64,
    generation: u64,
    image: Arc<Image>,
    texture: wgpu::Texture,
}

struct OutputTexture {
    image: Arc<Image>,
    texture: wgpu::Texture,
}

enum AcquiredTexture {
    Pooled(AcquiredSlot),
    Overflow(OutputTexture),
}

impl AcquiredTexture {
    fn image(&self) -> &Arc<Image> {
        match self {
            Self::Pooled(slot) => &slot.image,
            Self::Overflow(output) => &output.image,
        }
    }
}

impl WgpuOutputTexturePool {
    pub(crate) fn new(
        vulkan_device: Arc<VulkanDevice>,
        image_layout_tracker: Arc<Mutex<ImageLayoutTracker>>,
        config: WgpuOutputPoolConfig,
    ) -> Self {
        let max_textures = config.max_textures.max(1);
        Self {
            vulkan_device,
            image_layout_tracker,
            config: WgpuOutputPoolConfig {
                initial_textures: config.initial_textures.min(max_textures),
                max_textures,
            },
            inner: Arc::new(Mutex::new(PoolInner {
                slots: Vec::new(),
                available: Vec::new(),
                retired: Vec::new(),
                next_slot_id: 1,
                stats: WgpuOutputPoolStats::default(),
            })),
        }
    }

    pub(crate) fn stats(&self) -> WgpuOutputPoolStats {
        self.inner.lock().unwrap().stats
    }

    pub(crate) fn copy_decode_output(
        &mut self,
        tracker: &mut DecoderTracker,
        decode_output: &DecodeSubmissionImageInfo,
    ) -> Result<WgpuDecodedTexture, VulkanDecoderError> {
        let extent = vk::Extent3D {
            width: decode_output.cropped_extent.width,
            height: decode_output.cropped_extent.height,
            depth: 1,
        };
        self.reset_for_extent_if_needed(extent);
        self.ensure_initial_capacity(extent)?;
        let output = self.acquire_texture(extent)?;
        let image = Arc::clone(output.image());
        self.copy_into_slot(tracker, decode_output, &image, extent)?;

        match output {
            AcquiredTexture::Pooled(slot) => {
                let inner = Arc::clone(&self.inner);
                let slot_index = slot.index;
                Ok(WgpuDecodedTexture::new(
                    slot.texture,
                    extent.width,
                    extent.height,
                    slot.id,
                    slot.generation,
                    move || retire_slot(&inner, slot_index),
                ))
            }
            AcquiredTexture::Overflow(output) => Ok(WgpuDecodedTexture::new(
                output.texture,
                extent.width,
                extent.height,
                0,
                0,
                || {},
            )),
        }
    }

    fn ensure_initial_capacity(&mut self, extent: vk::Extent3D) -> Result<(), VulkanDecoderError> {
        loop {
            let should_allocate = {
                let inner = self.inner.lock().unwrap();
                inner.slots.len() < self.config.initial_textures
            };
            if !should_allocate {
                return Ok(());
            }
            self.allocate_slot(extent)?;
        }
    }

    fn reset_for_extent_if_needed(&mut self, extent: vk::Extent3D) {
        let needs_reset = {
            let inner = self.inner.lock().unwrap();
            inner
                .slots
                .first()
                .is_some_and(|slot| slot.image.extent != extent)
        };
        if !needs_reset {
            return;
        }

        let _ = self
            .vulkan_device
            .wgpu_device()
            .poll(wgpu::PollType::wait_indefinitely());
        let mut inner = self.inner.lock().unwrap();
        inner.slots.clear();
        inner.available.clear();
        inner.retired.clear();
    }

    fn acquire_texture(
        &mut self,
        extent: vk::Extent3D,
    ) -> Result<AcquiredTexture, VulkanDecoderError> {
        loop {
            if let Some(slot) = self.try_take_available(extent)? {
                return Ok(AcquiredTexture::Pooled(slot));
            }

            if self.reclaim_retired_slots()? {
                continue;
            }

            let can_allocate = {
                let inner = self.inner.lock().unwrap();
                inner.slots.len() < self.config.max_textures
            };
            if can_allocate {
                self.allocate_slot(extent)?;
                continue;
            }

            return self
                .allocate_overflow_texture(extent)
                .map(AcquiredTexture::Overflow);
        }
    }

    fn reclaim_retired_slots(&self) -> Result<bool, VulkanDecoderError> {
        let had_retired = {
            let inner = self.inner.lock().unwrap();
            !inner.retired.is_empty()
        };
        if !had_retired {
            return Ok(false);
        }

        let _ = self
            .vulkan_device
            .wgpu_device()
            .poll(wgpu::PollType::wait_indefinitely());
        let mut inner = self.inner.lock().unwrap();
        let retired = std::mem::take(&mut inner.retired);
        for index in retired {
            if let Some(slot) = inner.slots.get(index)
                && !slot.in_use
            {
                inner.available.push(index);
            }
        }
        inner.stats.reuse_waits = inner.stats.reuse_waits.saturating_add(1);
        Ok(true)
    }

    fn try_take_available(
        &mut self,
        extent: vk::Extent3D,
    ) -> Result<Option<AcquiredSlot>, VulkanDecoderError> {
        let mut inner = self.inner.lock().unwrap();
        while let Some(index) = inner.available.pop() {
            let Some(slot) = inner.slots.get_mut(index) else {
                continue;
            };
            if slot.image.extent != extent {
                continue;
            }
            if slot.in_use {
                continue;
            }
            slot.in_use = true;
            slot.generation = slot.generation.saturating_add(1).max(1);
            let id = slot.id;
            let generation = slot.generation;
            let image = Arc::clone(&slot.image);
            let texture = slot.texture.clone();
            inner.stats.reuses = inner.stats.reuses.saturating_add(1);
            return Ok(Some(AcquiredSlot {
                index,
                id,
                generation,
                image,
                texture,
            }));
        }
        Ok(None)
    }

    fn allocate_slot(&mut self, extent: vk::Extent3D) -> Result<(), VulkanDecoderError> {
        let output = self.create_output_texture(extent)?;
        let mut inner = self.inner.lock().unwrap();
        let id = inner.next_slot_id;
        inner.next_slot_id = inner.next_slot_id.saturating_add(1).max(1);
        let index = inner.slots.len();
        inner.slots.push(PoolSlot {
            id,
            generation: 0,
            image: output.image,
            texture: output.texture,
            in_use: false,
        });
        inner.available.push(index);
        inner.stats.allocations = inner.stats.allocations.saturating_add(1);
        Ok(())
    }

    fn allocate_overflow_texture(
        &mut self,
        extent: vk::Extent3D,
    ) -> Result<OutputTexture, VulkanDecoderError> {
        let output = self.create_output_texture(extent)?;
        let mut inner = self.inner.lock().unwrap();
        inner.stats.overflow_allocations = inner.stats.overflow_allocations.saturating_add(1);
        Ok(output)
    }

    fn create_output_texture(
        &self,
        extent: vk::Extent3D,
    ) -> Result<OutputTexture, VulkanDecoderError> {
        let queue_indices = [
            self.vulkan_device.queues.transfer.family_index as u32,
            self.vulkan_device.queues.wgpu.family_index as u32,
        ];
        let create_info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&queue_indices)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = Arc::new(Image::new(
            self.vulkan_device.allocator.clone(),
            &create_info,
            Arc::clone(&self.image_layout_tracker),
        )?);
        let texture = import_wgpu_texture(&self.vulkan_device, Arc::clone(&image), extent);
        Ok(OutputTexture { image, texture })
    }

    fn copy_into_slot(
        &mut self,
        tracker: &mut DecoderTracker,
        decode_output: &DecodeSubmissionImageInfo,
        image: &Image,
        extent: vk::Extent3D,
    ) -> Result<SemaphoreWaitValue, VulkanDecoderError> {
        let mut cmd_buffer = tracker.command_buffer_pools.transfer.begin_buffer()?;

        decode_output.image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            decode_output.layer,
        )?;

        image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
        )?;

        let copy_info = [
            vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: decode_output.layer,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .src_offset(vk::Offset3D::default())
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .dst_offset(vk::Offset3D::default())
                .extent(extent),
            vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: decode_output.layer,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .src_offset(vk::Offset3D::default())
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .dst_offset(vk::Offset3D::default())
                .extent(vk::Extent3D {
                    width: extent.width / 2,
                    height: extent.height / 2,
                    ..extent
                }),
        ];

        unsafe {
            self.vulkan_device.device.cmd_copy_image(
                cmd_buffer.buffer(),
                decode_output.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                **image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy_info,
            );
        }

        image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::COPY..vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::TRANSFER_WRITE..vk::AccessFlags2::NONE,
            vk::ImageLayout::GENERAL,
            0,
        )?;

        let wait_value = self.vulkan_device.queues.transfer.submit_chain_semaphore(
            cmd_buffer.end()?,
            tracker,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::DownloadImageToBuffer,
        )?;
        tracker.wait_for(wait_value, u64::MAX)?;

        let mut inner = self.inner.lock().unwrap();
        inner.stats.copy_fallback_frames = inner.stats.copy_fallback_frames.saturating_add(1);
        Ok(wait_value)
    }
}

fn retire_slot(inner: &Arc<Mutex<PoolInner>>, index: usize) {
    let mut inner = inner.lock().unwrap();
    let Some(slot) = inner.slots.get_mut(index) else {
        return;
    };
    slot.in_use = false;
    inner.retired.push(index);
}

fn import_wgpu_texture(
    vulkan_device: &VulkanDevice,
    image: Arc<Image>,
    extent: vk::Extent3D,
) -> wgpu::Texture {
    let wgpu_device = unsafe {
        vulkan_device
            .wgpu_device()
            .as_hal::<wgpu::hal::vulkan::Api>()
            .unwrap()
    };
    let image_clone = Arc::clone(&image);
    let hal_texture = unsafe {
        wgpu_device.texture_from_raw(
            **image,
            &wgpu::hal::TextureDescriptor {
                label: Some("vulkan pooled video output texture"),
                usage: wgpu::TextureUses::RESOURCE
                    | wgpu::TextureUses::COPY_DST
                    | wgpu::TextureUses::COPY_SRC,
                memory_flags: wgpu::hal::MemoryFlags::empty(),
                size: wgpu::Extent3d {
                    width: extent.width,
                    height: extent.height,
                    depth_or_array_layers: extent.depth,
                },
                dimension: wgpu::TextureDimension::D2,
                sample_count: 1,
                view_formats: Vec::new(),
                format: wgpu::TextureFormat::NV12,
                mip_level_count: 1,
            },
            Some(Box::new(move || {
                drop(image_clone);
            })),
            wgpu::hal::vulkan::TextureMemory::External,
        )
    };

    unsafe {
        vulkan_device
            .wgpu_device()
            .create_texture_from_hal::<wgpu::hal::vulkan::Api>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("vulkan pooled video output texture"),
                    usage: wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    size: wgpu::Extent3d {
                        width: extent.width,
                        height: extent.height,
                        depth_or_array_layers: extent.depth,
                    },
                    dimension: wgpu::TextureDimension::D2,
                    sample_count: 1,
                    view_formats: &[],
                    format: wgpu::TextureFormat::NV12,
                    mip_level_count: 1,
                },
            )
    }
}

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
};

use ash::vk;
use rustc_hash::FxHashMap;

use crate::{
    RawFrameData, VulkanDecoderError,
    codec::h265::{
        H265Codec, H265VkParameters,
        parameters::{
            H265DecodeProfileInfo, VkH265PictureParameterSet, VkH265SequenceParameterSet,
            VkH265VideoParameterSet, vk_to_h265_level_idc,
        },
    },
    device::{ColorRange, ColorSpace, H265DecodingDevice},
    parser::{
        h265::{Pps, Sps, Vps},
        h265_decoder_instructions::DecoderInstructionH265,
        h265_reference_manager::{DecodeInformationH265, ReferenceIdH265},
    },
    wrappers::{
        Buffer, CodingImageBundle, DecodedPicturesBuffer, DecodingQueryPool, ImageLayoutTracker,
        ImageWithView, OpenCommandBuffer, VideoSession, VideoSessionParameters,
    },
};
#[cfg(feature = "wgpu")]
use crate::{WgpuDecodedTexture, WgpuOutputPoolConfig, WgpuOutputPoolStats};

#[cfg(feature = "wgpu")]
use super::wgpu_output::WgpuOutputTexturePool;
use super::{
    DecodeResult, DecodeResultMetadata, DecodeSubmissionImageInfo, DecoderCommandBufferPools,
    DecoderTracker, DecoderTrackerWaitState, ImageModifiers, InFlightDecodeResources,
};
use crate::wrappers::*;

pub(crate) struct H265VulkanDecoder<'a> {
    video_session_resources: Option<H265VideoSessionResources<'a>>,
    pub(crate) tracker: DecoderTracker,
    reference_id_to_dpb_slot_index: FxHashMap<ReferenceIdH265, usize>,
    pending_vps: FxHashMap<u8, Vps>,
    decoding_device: Arc<H265DecodingDevice>,
    usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    image_modifiers: ImageModifiers,
    #[cfg(feature = "wgpu")]
    wgpu_output_pool: Option<WgpuOutputTexturePool>,
}

pub(crate) struct H265DecodeSubmission<'borrow, 'decoder> {
    pub(crate) decode_result: DecodeResult<DecodeSubmissionImageInfo>,
    pub(crate) decoder: &'borrow mut H265VulkanDecoder<'decoder>,
    pub(crate) input_buffer: H265DecodeInputBuffer,
    pub(crate) decode_query_pool: Option<Arc<DecodingQueryPool>>,
    #[cfg_attr(not(feature = "transcoder"), allow(dead_code))]
    pub(crate) semaphore_wait_value: SemaphoreWaitValue,
    #[cfg_attr(not(feature = "transcoder"), allow(dead_code))]
    pub(crate) in_flight_resources: InFlightDecodeResources,
}

impl<'a, 'b> H265DecodeSubmission<'a, 'b> {
    fn download_output(self) -> Result<DecodeResult<RawFrameData>, VulkanDecoderError> {
        let raw_frame_data = self.decoder.download_output(&self.decode_result.frame)?;
        let frame = RawFrameData {
            frame: raw_frame_data,
            width: self.decode_result.frame.cropped_extent.width,
            height: self.decode_result.frame.cropped_extent.height,
        };

        self.finish(frame)
    }

    #[cfg(feature = "wgpu")]
    fn output_to_wgpu_texture(self) -> Result<DecodeResult<wgpu::Texture>, VulkanDecoderError> {
        let wgpu_texture = self
            .decoder
            .output_to_wgpu_texture(&self.decode_result.frame)?;

        self.finish(wgpu_texture)
    }

    #[cfg(feature = "wgpu")]
    fn output_to_pooled_wgpu_texture(
        self,
        pool_config: WgpuOutputPoolConfig,
    ) -> Result<DecodeResult<WgpuDecodedTexture>, VulkanDecoderError> {
        let wgpu_texture = self
            .decoder
            .output_to_pooled_wgpu_texture(&self.decode_result.frame, pool_config)?;

        self.finish(wgpu_texture)
    }

    fn finish<T>(self, output: T) -> Result<DecodeResult<T>, VulkanDecoderError> {
        self.input_buffer.release_to_pool();

        if let Some(query_pool) = self.decode_query_pool {
            query_pool.check_results_blocking()?;
        }

        Ok(DecodeResult {
            frame: output,
            metadata: self.decode_result.metadata,
        })
    }
}

impl H265VulkanDecoder<'_> {
    pub(crate) fn new(
        decoding_device: Arc<H265DecodingDevice>,
        usage_flags: crate::parameters::DecoderUsageFlags,
        image_modifiers: ImageModifiers,
    ) -> Result<Self, VulkanDecoderError> {
        let command_buffer_pools = DecoderCommandBufferPools {
            transfer: CommandBufferPool::new(
                decoding_device.vulkan_device.clone(),
                decoding_device.vulkan_device.queues.transfer.family_index,
            )?,
            decode: CommandBufferPool::new(
                decoding_device.vulkan_device.clone(),
                decoding_device.h265_decode_queues.family_index,
            )?,
        };

        let tracker = Tracker::new(
            decoding_device.vulkan_device.device.clone(),
            command_buffer_pools,
            Some("h265 decoder"),
        )?;

        let usage_info = vk::VideoDecodeUsageInfoKHR::default().video_usage_hints(usage_flags);

        Ok(Self {
            decoding_device,
            video_session_resources: None,
            tracker,
            reference_id_to_dpb_slot_index: Default::default(),
            pending_vps: Default::default(),
            usage_info,
            image_modifiers,
            #[cfg(feature = "wgpu")]
            wgpu_output_pool: None,
        })
    }
}

impl<'a> H265VulkanDecoder<'a> {
    pub(crate) fn decode_to_bytes(
        &mut self,
        decoder_instructions: &[DecoderInstructionH265],
    ) -> Result<Vec<DecodeResult<RawFrameData>>, VulkanDecoderError> {
        let mut result = Vec::new();
        for instruction in decoder_instructions {
            if let Some(output) = self.decode(instruction)? {
                result.push(output.download_output()?);
            }
        }
        Ok(result)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn decode_to_wgpu_textures(
        &mut self,
        decoder_instructions: &[DecoderInstructionH265],
    ) -> Result<Vec<DecodeResult<wgpu::Texture>>, VulkanDecoderError> {
        let mut result = Vec::new();
        for instruction in decoder_instructions {
            if let Some(output) = self.decode(instruction)? {
                result.push(output.output_to_wgpu_texture()?);
            }
        }
        Ok(result)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn decode_to_pooled_wgpu_textures(
        &mut self,
        decoder_instructions: &[DecoderInstructionH265],
        pool_config: WgpuOutputPoolConfig,
    ) -> Result<Vec<DecodeResult<WgpuDecodedTexture>>, VulkanDecoderError> {
        let mut result = Vec::new();
        for instruction in decoder_instructions {
            if let Some(output) = self.decode(instruction)? {
                result.push(output.output_to_pooled_wgpu_texture(pool_config)?);
            }
        }
        Ok(result)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn wgpu_output_pool_stats(&self) -> WgpuOutputPoolStats {
        self.wgpu_output_pool
            .as_ref()
            .map(WgpuOutputTexturePool::stats)
            .unwrap_or_default()
    }

    fn decode<'b>(
        &'b mut self,
        instruction: &DecoderInstructionH265,
    ) -> Result<Option<H265DecodeSubmission<'b, 'a>>, VulkanDecoderError> {
        match instruction {
            DecoderInstructionH265::Decode {
                decode_info,
                reference_id,
            } => return self.do_decode(decode_info, *reference_id, false).map(Some),
            DecoderInstructionH265::Idr {
                decode_info,
                reference_id,
            } => return self.do_decode(decode_info, *reference_id, true).map(Some),
            DecoderInstructionH265::Drop { reference_ids } => {
                for reference_id in reference_ids {
                    match self.reference_id_to_dpb_slot_index.remove(reference_id) {
                        Some(dpb_idx) => self
                            .video_session_resources
                            .as_mut()
                            .map(|s| s.free_reference_picture(dpb_idx)),
                        None => return Err(VulkanDecoderError::NonExistentReferenceRequested),
                    };
                }
            }
            DecoderInstructionH265::Vps(vps) => self.process_vps(vps)?,
            DecoderInstructionH265::Sps(sps) => self.process_sps(sps)?,
            DecoderInstructionH265::Pps(pps) => self.process_pps(pps)?,
        }
        Ok(None)
    }

    fn process_vps(&mut self, vps: &Vps) -> Result<(), VulkanDecoderError> {
        match self.video_session_resources.as_mut() {
            Some(session) => session.process_vps(vps.clone())?,
            None => {
                self.pending_vps
                    .insert(vps.vps_video_parameter_set_id, vps.clone());
            }
        }
        Ok(())
    }

    fn process_sps(&mut self, sps: &Sps) -> Result<(), VulkanDecoderError> {
        match self.video_session_resources.as_mut() {
            Some(session) => session.process_sps(sps.clone(), self.usage_info)?,
            None => {
                let initial_vps = self
                    .pending_vps
                    .drain()
                    .map(|(_, vps)| vps)
                    .collect::<Vec<_>>();
                let resources = H265VideoSessionResources::new_from_sps(
                    &self.decoding_device,
                    self.tracker.command_buffer_pools.decode.begin_buffer()?,
                    initial_vps,
                    sps.clone(),
                    self.usage_info,
                    &mut self.tracker,
                    self.image_modifiers,
                )?;
                self.video_session_resources = Some(resources)
            }
        }
        Ok(())
    }

    fn process_pps(&mut self, pps: &Pps) -> Result<(), VulkanDecoderError> {
        self.video_session_resources
            .as_mut()
            .ok_or(VulkanDecoderError::NoSession)?
            .process_pps(pps.clone())?;
        Ok(())
    }

    fn do_decode<'b>(
        &'b mut self,
        decode_information: &'_ DecodeInformationH265,
        reference_id: ReferenceIdH265,
        is_idr: bool,
    ) -> Result<H265DecodeSubmission<'b, 'a>, VulkanDecoderError> {
        let video_session_resources = self
            .video_session_resources
            .as_mut()
            .ok_or(VulkanDecoderError::NoSession)?;

        let sps = video_session_resources
            .sps
            .get(&decode_information.sps_id)
            .ok_or(VulkanDecoderError::InvalidInputData(format!(
                "Unknown SPS id {}",
                decode_information.sps_id
            )))?;

        let (width, height) = sps.cropped_size();
        let cropped_extent = vk::Extent2D { width, height };
        let color_space = ColorSpace::from(sps);
        let color_range = ColorRange::from(sps);

        if is_idr {
            video_session_resources.ensure_session(
                &self.decoding_device,
                self.tracker.command_buffer_pools.decode.begin_buffer()?,
                &mut self.tracker,
            )?;
        }

        let size = (decode_information.bitstream.len() as u64).next_multiple_of(
            self.decoding_device
                .profile_capabilities
                .video_capabilities
                .min_bitstream_buffer_size_alignment,
        );

        let mut buffer = video_session_resources.decode_buffer_pool.buffer()?;
        buffer.upload_data(
            &decode_information.bitstream,
            size,
            &video_session_resources.parameters.profile_info,
        )?;

        if is_idr {
            video_session_resources
                .decoding_images
                .reset_all_allocations();
            self.reference_id_to_dpb_slot_index = Default::default();
        }

        let mut cmd_buffer = self.tracker.command_buffer_pools.decode.begin_buffer()?;

        video_session_resources
            .decoding_images
            .dpb
            .image
            .image_with_view
            .transition_layout(
                &mut cmd_buffer,
                vk::PipelineStageFlags2::VIDEO_DECODE_KHR
                    ..vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                    ..vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_READ_KHR,
                vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
                vk::ImageSubresourceRange {
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                },
            )?;

        if let Some(dst) = &video_session_resources.decoding_images.dst_image {
            dst.image_with_view.transition_layout(
                &mut cmd_buffer,
                vk::PipelineStageFlags2::VIDEO_DECODE_KHR
                    ..vk::PipelineStageFlags2::VIDEO_DECODE_KHR,
                vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                    ..vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR
                        | vk::AccessFlags2::VIDEO_DECODE_READ_KHR,
                vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                vk::ImageSubresourceRange {
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                },
            )?;
        }

        let memory_barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
            .src_access_mask(vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
            .dst_access_mask(
                vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR,
            );

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .cmd_pipeline_barrier2(
                    cmd_buffer.buffer(),
                    &vk::DependencyInfo::default().memory_barriers(&[memory_barrier]),
                )
        };

        if let Some(pool) = video_session_resources.decode_query_pool.as_ref() {
            pool.reset(cmd_buffer.buffer());
        }

        let reference_slots = video_session_resources
            .decoding_images
            .reference_slot_info();
        let begin_info = vk::VideoBeginCodingInfoKHR::default()
            .video_session(video_session_resources.video_session.session)
            .video_session_parameters(video_session_resources.parameters_manager.parameters())
            .reference_slots(&reference_slots);

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .video_queue_ext
                .cmd_begin_video_coding_khr(cmd_buffer.buffer(), &begin_info)
        };

        if is_idr {
            let control_info = vk::VideoCodingControlInfoKHR::default()
                .flags(vk::VideoCodingControlFlagsKHR::RESET);

            unsafe {
                self.decoding_device
                    .vulkan_device
                    .device
                    .video_queue_ext
                    .cmd_control_video_coding_khr(cmd_buffer.buffer(), &control_info)
            };
        }

        let new_reference_slot_index = video_session_resources
            .decoding_images
            .allocate_reference_picture()?;

        let new_reference_slot_std_reference_info = decode_information.picture_info.into();
        let mut new_reference_slot_dpb_slot_info = vk::VideoDecodeH265DpbSlotInfoKHR::default()
            .std_reference_info(&new_reference_slot_std_reference_info);

        let new_reference_slot_video_picture_resource_info = video_session_resources
            .decoding_images
            .video_resource_info(new_reference_slot_index)
            .unwrap();

        let setup_reference_slot = vk::VideoReferenceSlotInfoKHR::default()
            .picture_resource(new_reference_slot_video_picture_resource_info)
            .slot_index(new_reference_slot_index as i32)
            .push_next(&mut new_reference_slot_dpb_slot_info);

        let reference_slots = video_session_resources
            .decoding_images
            .reference_slot_info();
        let references_std_ref_info = prepare_references_std_ref_info(decode_information);
        let mut references_dpb_slot_info =
            prepare_references_dpb_slot_info(&references_std_ref_info);
        let pic_reference_slots = prepare_reference_list_slot_info(
            &self.reference_id_to_dpb_slot_index,
            &reference_slots,
            &mut references_dpb_slot_info,
            decode_information,
        )?;

        let std_picture_info =
            std_picture_info(decode_information, &self.reference_id_to_dpb_slot_index)?;
        let mut decode_h265_picture_info = vk::VideoDecodeH265PictureInfoKHR::default()
            .std_picture_info(&std_picture_info)
            .slice_segment_offsets(&decode_information.slice_segment_offsets);

        let dst_picture_resource_info = &video_session_resources
            .decoding_images
            .target_picture_resource_info(new_reference_slot_index)
            .unwrap();
        let (target_image, target_layer) = video_session_resources
            .decoding_images
            .target_info(new_reference_slot_index);

        let decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(*buffer.buffer)
            .src_buffer_offset(0)
            .src_buffer_range(size)
            .dst_picture_resource(*dst_picture_resource_info)
            .setup_reference_slot(&setup_reference_slot)
            .reference_slots(&pic_reference_slots)
            .push_next(&mut decode_h265_picture_info);

        if let Some(pool) = video_session_resources.decode_query_pool.as_ref() {
            pool.begin_query(cmd_buffer.buffer());
        }

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .video_decode_queue_ext
                .cmd_decode_video_khr(cmd_buffer.buffer(), &decode_info)
        };

        if let Some(pool) = video_session_resources.decode_query_pool.as_ref() {
            pool.end_query(cmd_buffer.buffer());
        }

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .video_queue_ext
                .cmd_end_video_coding_khr(
                    cmd_buffer.buffer(),
                    &vk::VideoEndCodingInfoKHR::default(),
                )
        };

        let semaphore_wait_value = self
            .decoding_device
            .h265_decode_queues
            .submit_chain_semaphore(
                cmd_buffer.end()?,
                &mut self.tracker,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                DecoderTrackerWaitState::Decode,
            )?;

        self.reference_id_to_dpb_slot_index
            .insert(reference_id, new_reference_slot_index);

        let in_flight_resources = InFlightDecodeResources {
            _video_session: video_session_resources.video_session.clone(),
            _video_session_params: video_session_resources
                .parameters_manager
                .parameters
                .clone(),
            _dpb_image_with_view: video_session_resources
                .decoding_images
                .dpb_image_with_view(),
            _dst_image_with_view: video_session_resources
                .decoding_images
                .dst_image_with_view(),
        };

        Ok(H265DecodeSubmission {
            decode_result: DecodeResult {
                frame: DecodeSubmissionImageInfo {
                    image: target_image,
                    layer: target_layer as u32,
                    cropped_extent,
                },
                metadata: DecodeResultMetadata {
                    pic_order_cnt: decode_information.picture_info.pic_order_cnt_val,
                    max_num_reorder_frames: video_session_resources
                        .parameters
                        .max_num_reorder_frames,
                    is_idr,
                    pts: decode_information.pts,
                    color_space,
                    color_range,
                },
            },
            semaphore_wait_value,
            decode_query_pool: video_session_resources.decode_query_pool.clone(),
            in_flight_resources,
            input_buffer: buffer,
            decoder: self,
        })
    }

    #[cfg(feature = "wgpu")]
    fn output_to_wgpu_texture(
        &mut self,
        decode_output: &DecodeSubmissionImageInfo,
    ) -> Result<wgpu::Texture, VulkanDecoderError> {
        let wgpu_device = unsafe {
            self.decoding_device
                .wgpu_device()
                .as_hal::<wgpu::hal::vulkan::Api>()
                .unwrap()
        };
        let copy_extent = vk::Extent3D {
            width: decode_output.cropped_extent.width,
            height: decode_output.cropped_extent.height,
            depth: 1,
        };

        let queue_indices = [
            self.decoding_device.queues.transfer.family_index as u32,
            self.decoding_device.queues.wgpu.family_index as u32,
        ];

        let create_info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(copy_extent)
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

        let image = Image::new(
            self.decoding_device.allocator.clone(),
            &create_info,
            self.tracker.image_layout_tracker.clone(),
        )?;

        let mut cmd_buffer = self.tracker.command_buffer_pools.transfer.begin_buffer()?;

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
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .extent(copy_extent),
            vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: decode_output.layer,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    base_array_layer: 0,
                    mip_level: 0,
                    layer_count: 1,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .extent(vk::Extent3D {
                    width: copy_extent.width / 2,
                    height: copy_extent.height / 2,
                    ..copy_extent
                }),
        ];

        unsafe {
            self.decoding_device.vulkan_device.device.cmd_copy_image(
                cmd_buffer.buffer(),
                decode_output.image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                *image,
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

        let semaphore_wait_value = self
            .decoding_device
            .queues
            .transfer
            .submit_chain_semaphore(
                cmd_buffer.end()?,
                &mut self.tracker,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                DecoderTrackerWaitState::DownloadImageToBuffer,
            )?;

        self.tracker.wait_for(semaphore_wait_value, u64::MAX)?;

        let image = Arc::new(image);
        let image_clone = image.clone();
        let hal_texture = unsafe {
            wgpu_device.texture_from_raw(
                **image,
                &wgpu::hal::TextureDescriptor {
                    label: Some("vulkan h265 video output texture"),
                    usage: wgpu::TextureUses::RESOURCE
                        | wgpu::TextureUses::COPY_DST
                        | wgpu::TextureUses::COPY_SRC,
                    memory_flags: wgpu::hal::MemoryFlags::empty(),
                    size: wgpu::Extent3d {
                        width: copy_extent.width,
                        height: copy_extent.height,
                        depth_or_array_layers: copy_extent.depth,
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

        let wgpu_texture = unsafe {
            self.decoding_device
                .wgpu_device()
                .create_texture_from_hal::<wgpu::hal::vulkan::Api>(
                    hal_texture,
                    &wgpu::TextureDescriptor {
                        label: Some("vulkan h265 video output texture"),
                        usage: wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                        size: wgpu::Extent3d {
                            width: copy_extent.width,
                            height: copy_extent.height,
                            depth_or_array_layers: copy_extent.depth,
                        },
                        dimension: wgpu::TextureDimension::D2,
                        sample_count: 1,
                        view_formats: &[],
                        format: wgpu::TextureFormat::NV12,
                        mip_level_count: 1,
                    },
                )
        };

        Ok(wgpu_texture)
    }

    #[cfg(feature = "wgpu")]
    fn output_to_pooled_wgpu_texture(
        &mut self,
        decode_output: &DecodeSubmissionImageInfo,
        pool_config: WgpuOutputPoolConfig,
    ) -> Result<WgpuDecodedTexture, VulkanDecoderError> {
        let pool = self.wgpu_output_pool.get_or_insert_with(|| {
            WgpuOutputTexturePool::new(
                self.decoding_device.vulkan_device.clone(),
                self.tracker.image_layout_tracker.clone(),
                pool_config,
            )
        });
        pool.copy_decode_output(&mut self.tracker, decode_output)
    }

    fn download_output(
        &mut self,
        decode_output: &DecodeSubmissionImageInfo,
    ) -> Result<Vec<u8>, VulkanDecoderError> {
        let extent = vk::Extent3D {
            width: decode_output.cropped_extent.width,
            height: decode_output.cropped_extent.height,
            depth: 1,
        };
        let (mut dst_buffer, wait_value) =
            self.copy_image_to_buffer(&decode_output.image, extent, decode_output.layer)?;

        self.tracker.wait_for(wait_value, u64::MAX)?;

        let output = unsafe {
            dst_buffer
                .download_data_from_buffer(extent.width as usize * extent.height as usize * 3 / 2)?
        };

        Ok(output)
    }

    fn copy_image_to_buffer(
        &mut self,
        image: &Image,
        dimensions: vk::Extent3D,
        layer: u32,
    ) -> Result<(Buffer, SemaphoreWaitValue), VulkanDecoderError> {
        let mut cmd_buffer = self.tracker.command_buffer_pools.transfer.begin_buffer()?;

        image.transition_layout_single_layer(
            &mut cmd_buffer,
            vk::PipelineStageFlags2::NONE..vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::NONE..vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            layer,
        )?;

        let y_plane_size = dimensions.width as u64 * dimensions.height as u64;
        let dst_buffer = Buffer::new_transfer(
            self.decoding_device.allocator.clone(),
            y_plane_size * 3 / 2,
            TransferDirection::GpuToMem,
        )?;

        let copy_info = [
            vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    mip_level: 0,
                    layer_count: 1,
                    base_array_layer: layer,
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                })
                .image_extent(vk::Extent3D {
                    width: dimensions.width,
                    height: dimensions.height,
                    depth: 1,
                })
                .buffer_offset(0),
            vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    mip_level: 0,
                    layer_count: 1,
                    base_array_layer: layer,
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                })
                .image_extent(vk::Extent3D {
                    width: dimensions.width / 2,
                    height: dimensions.height / 2,
                    depth: 1,
                })
                .buffer_offset(y_plane_size),
        ];

        unsafe {
            self.decoding_device
                .vulkan_device
                .device
                .cmd_copy_image_to_buffer(
                    cmd_buffer.buffer(),
                    **image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    *dst_buffer,
                    &copy_info,
                )
        };

        let wait_value = self
            .decoding_device
            .queues
            .transfer
            .submit_chain_semaphore(
                cmd_buffer.end()?,
                &mut self.tracker,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                DecoderTrackerWaitState::DownloadImageToBuffer,
            )?;

        Ok((dst_buffer, wait_value))
    }
}

fn prepare_references_std_ref_info(
    decode_information: &DecodeInformationH265,
) -> Vec<vk::native::StdVideoDecodeH265ReferenceInfo> {
    decode_information
        .reference_pictures
        .iter()
        .copied()
        .map(Into::into)
        .collect()
}

fn prepare_references_dpb_slot_info(
    references_std_ref_info: &[vk::native::StdVideoDecodeH265ReferenceInfo],
) -> Vec<vk::VideoDecodeH265DpbSlotInfoKHR<'_>> {
    references_std_ref_info
        .iter()
        .map(|info| vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(info))
        .collect()
}

fn prepare_reference_list_slot_info<'b>(
    reference_id_to_dpb_slot_index: &FxHashMap<ReferenceIdH265, usize>,
    reference_slots: &'b [vk::VideoReferenceSlotInfoKHR<'b>],
    references_dpb_slot_info: &'b mut [vk::VideoDecodeH265DpbSlotInfoKHR<'b>],
    decode_information: &'b DecodeInformationH265,
) -> Result<Vec<vk::VideoReferenceSlotInfoKHR<'b>>, VulkanDecoderError> {
    let mut pic_reference_slots = Vec::new();
    for (ref_info, dpb_slot_info) in decode_information
        .reference_pictures
        .iter()
        .zip(references_dpb_slot_info.iter_mut())
    {
        let i = *reference_id_to_dpb_slot_index
            .get(&ref_info.id)
            .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;
        let reference = *reference_slots
            .get(i)
            .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;
        if reference.slot_index < 0 || reference.p_picture_resource.is_null() {
            return Err(VulkanDecoderError::NonExistentReferenceRequested);
        }
        pic_reference_slots.push(reference.push_next(dpb_slot_info));
    }
    Ok(pic_reference_slots)
}

fn std_picture_info(
    decode_information: &DecodeInformationH265,
    reference_id_to_dpb_slot_index: &FxHashMap<ReferenceIdH265, usize>,
) -> Result<vk::native::StdVideoDecodeH265PictureInfo, VulkanDecoderError> {
    let mut st_curr_before = [0xff; 8];
    let mut st_curr_after = [0xff; 8];
    let mut lt_curr = [0xff; 8];

    fill_ref_pic_set(
        &mut st_curr_before,
        &decode_information.ref_pic_set_st_curr_before,
        reference_id_to_dpb_slot_index,
    )?;
    fill_ref_pic_set(
        &mut st_curr_after,
        &decode_information.ref_pic_set_st_curr_after,
        reference_id_to_dpb_slot_index,
    )?;
    fill_ref_pic_set(
        &mut lt_curr,
        &decode_information.ref_pic_set_lt_curr,
        reference_id_to_dpb_slot_index,
    )?;

    Ok(vk::native::StdVideoDecodeH265PictureInfo {
        flags: vk::native::StdVideoDecodeH265PictureInfoFlags {
            _bitfield_align_1: [],
            _bitfield_1: vk::native::StdVideoDecodeH265PictureInfoFlags::new_bitfield_1(
                decode_information.nal_unit_type.is_irap().into(),
                decode_information.nal_unit_type.is_idr().into(),
                decode_information.nal_unit_type.is_reference().into(),
                decode_information.short_term_ref_pic_set_sps_flag.into(),
            ),
            __bindgen_padding_0: [0; 3],
        },
        sps_video_parameter_set_id: decode_information.vps_id,
        pps_seq_parameter_set_id: decode_information.sps_id,
        pps_pic_parameter_set_id: decode_information.pps_id,
        NumDeltaPocsOfRefRpsIdx: decode_information.num_delta_pocs_of_ref_rps_idx,
        PicOrderCntVal: decode_information.picture_info.pic_order_cnt_val,
        NumBitsForSTRefPicSetInSlice: decode_information.num_bits_for_st_ref_pic_set_in_slice,
        reserved: 0,
        RefPicSetStCurrBefore: st_curr_before,
        RefPicSetStCurrAfter: st_curr_after,
        RefPicSetLtCurr: lt_curr,
    })
}

fn fill_ref_pic_set(
    dst: &mut [u8; 8],
    src: &[Option<ReferenceIdH265>; 8],
    reference_id_to_dpb_slot_index: &FxHashMap<ReferenceIdH265, usize>,
) -> Result<(), VulkanDecoderError> {
    for (dst, id) in dst.iter_mut().zip(src.iter().flatten()) {
        let dpb_slot = reference_id_to_dpb_slot_index
            .get(id)
            .ok_or(VulkanDecoderError::NonExistentReferenceRequested)?;
        *dst = *dpb_slot as u8;
    }
    Ok(())
}

struct H265VideoSessionResources<'a> {
    video_session: Arc<VideoSession>,
    parameters: H265SessionParams<'a>,
    parameters_manager: H265VideoSessionParametersManager,
    decoding_images: H265DecodingImages<'a>,
    vps: FxHashMap<u8, Vps>,
    sps: FxHashMap<u8, Sps>,
    pps: FxHashMap<(u8, u8), Pps>,
    decode_query_pool: Option<Arc<DecodingQueryPool>>,
    decode_buffer_pool: H265DecodeInputBufferPool<'a>,
    parameters_scheduled_for_reset: Option<H265SessionParams<'a>>,
    image_modifiers: ImageModifiers,
}

impl<'a> H265VideoSessionResources<'a> {
    fn new_from_sps(
        decoding_device: &H265DecodingDevice,
        decode_buffer: OpenCommandBuffer,
        initial_vps: Vec<Vps>,
        sps: Sps,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
        tracker: &mut DecoderTracker,
        image_modifiers: ImageModifiers,
    ) -> Result<Self, VulkanDecoderError> {
        let profile_info = Arc::new(H265DecodeProfileInfo::from_sps_decode(&sps, usage_info)?);
        let level_idc = sps.profile_tier_level.general_level_idc;
        let max_level_idc = vk_to_h265_level_idc(
            decoding_device
                .profile_capabilities
                .codec_decode_capabilities
                .max_level_idc,
        )?;
        if level_idc > max_level_idc {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream has level_idc = {level_idc}, while the GPU can decode at most {max_level_idc}"
            )));
        }

        let (width, height) = sps.cropped_size();
        let max_coded_extent = vk::Extent2D { width, height };
        let max_dpb_slots = u32::from(
            sps.dec_pic_buf_mgr.max_dec_pic_buffering_minus1
                [sps.sps_max_sub_layers_minus1 as usize],
        ) + 1;
        let max_active_references = max_dpb_slots.saturating_sub(1);
        let max_num_reorder_frames = u64::from(
            sps.dec_pic_buf_mgr.max_num_reorder_pics[sps.sps_max_sub_layers_minus1 as usize],
        );

        let video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.h265_decode_queues,
            &profile_info.profile_info.profile_info,
            max_coded_extent,
            max_dpb_slots,
            max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &decoding_device
                .profile_capabilities
                .video_capabilities
                .std_header_version,
        )?);

        let mut parameters_manager =
            H265VideoSessionParametersManager::new(decoding_device, video_session.session)?;
        for vps in &initial_vps {
            parameters_manager.put_vps(vps)?;
        }
        parameters_manager.put_sps(&sps)?;

        let decoding_images = Self::new_decoding_images(
            decoding_device,
            &profile_info,
            max_coded_extent,
            max_dpb_slots,
            decode_buffer,
            tracker,
            image_modifiers,
        )?;

        let decode_query_pool = if decoding_device
            .h265_decode_queues
            .supports_result_status_queries()
        {
            Some(Arc::new(DecodingQueryPool::new(
                decoding_device.vulkan_device.device.clone(),
                profile_info.profile_info.profile_info,
            )?))
        } else {
            None
        };

        let decode_buffer_pool =
            H265DecodeInputBufferPool::new(decoding_device.allocator.clone(), profile_info.clone());

        let parameters = H265SessionParams {
            max_coded_extent,
            max_dpb_slots,
            max_active_references,
            max_num_reorder_frames,
            profile_info,
            level_idc,
        };

        Ok(Self {
            parameters,
            video_session,
            parameters_manager,
            decoding_images,
            vps: initial_vps
                .into_iter()
                .map(|vps| (vps.vps_video_parameter_set_id, vps))
                .collect(),
            sps: HashMap::from_iter([(sps.sps_seq_parameter_set_id, sps)]),
            pps: FxHashMap::default(),
            decode_query_pool,
            decode_buffer_pool,
            parameters_scheduled_for_reset: None,
            image_modifiers,
        })
    }

    fn process_vps(&mut self, vps: Vps) -> Result<(), VulkanDecoderError> {
        self.parameters_manager.put_vps(&vps)?;
        self.vps.insert(vps.vps_video_parameter_set_id, vps);
        Ok(())
    }

    fn process_sps(
        &mut self,
        sps: Sps,
        usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<(), VulkanDecoderError> {
        let (width, height) = sps.cropped_size();
        let max_dpb_slots = u32::from(
            sps.dec_pic_buf_mgr.max_dec_pic_buffering_minus1
                [sps.sps_max_sub_layers_minus1 as usize],
        ) + 1;
        let new_session_params = H265SessionParams {
            max_coded_extent: vk::Extent2D { width, height },
            max_dpb_slots,
            max_active_references: max_dpb_slots.saturating_sub(1),
            max_num_reorder_frames: u64::from(
                sps.dec_pic_buf_mgr.max_num_reorder_pics[sps.sps_max_sub_layers_minus1 as usize],
            ),
            profile_info: Arc::new(H265DecodeProfileInfo::from_sps_decode(&sps, usage_info)?),
            level_idc: sps.profile_tier_level.general_level_idc,
        };
        let current_session_params = self
            .parameters_scheduled_for_reset
            .take()
            .unwrap_or_else(|| self.parameters.clone());
        self.parameters_scheduled_for_reset = Some(H265SessionParams::combine(
            current_session_params,
            new_session_params,
        ));

        self.parameters_manager.put_sps(&sps)?;
        self.sps.insert(sps.sps_seq_parameter_set_id, sps);
        Ok(())
    }

    fn process_pps(&mut self, mut pps: Pps) -> Result<(), VulkanDecoderError> {
        if let Some(sps) = self.sps.get(&pps.pps_seq_parameter_set_id) {
            pps.sps_video_parameter_set_id = sps.sps_video_parameter_set_id;
        }
        self.parameters_manager.put_pps(&pps)?;
        self.pps.insert(
            (pps.pps_seq_parameter_set_id, pps.pps_pic_parameter_set_id),
            pps,
        );
        Ok(())
    }

    fn ensure_session(
        &mut self,
        decoding_device: &H265DecodingDevice,
        decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
    ) -> Result<(), VulkanDecoderError> {
        let Some(new_params) = self.parameters_scheduled_for_reset.take() else {
            return Ok(());
        };
        if self.parameters.is_valid(&new_params) {
            self.parameters.max_num_reorder_frames = new_params.max_num_reorder_frames;
            return Ok(());
        }

        let max_level_idc = vk_to_h265_level_idc(
            decoding_device
                .profile_capabilities
                .codec_decode_capabilities
                .max_level_idc,
        )?;
        if new_params.level_idc > max_level_idc {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "stream has level_idc = {}, while the GPU can decode at most {}",
                new_params.level_idc, max_level_idc
            )));
        }

        if self.parameters.profile_info != new_params.profile_info {
            self.decode_query_pool = match decoding_device
                .h265_decode_queues
                .supports_result_status_queries()
            {
                true => Some(Arc::new(DecodingQueryPool::new(
                    decoding_device.vulkan_device.device.clone(),
                    new_params.profile_info.profile_info.profile_info,
                )?)),
                false => None,
            };
            self.decode_buffer_pool = H265DecodeInputBufferPool::new(
                decoding_device.allocator.clone(),
                new_params.profile_info.clone(),
            );
        }

        self.video_session = Arc::new(VideoSession::new(
            &decoding_device.vulkan_device,
            &decoding_device.h265_decode_queues,
            &new_params.profile_info.profile_info.profile_info,
            new_params.max_coded_extent,
            new_params.max_dpb_slots,
            new_params.max_active_references,
            vk::VideoSessionCreateFlagsKHR::empty(),
            &decoding_device
                .profile_capabilities
                .video_capabilities
                .std_header_version,
        )?);

        self.parameters_manager
            .change_session(self.video_session.session)?;
        self.decoding_images = Self::new_decoding_images(
            decoding_device,
            &new_params.profile_info,
            self.video_session.max_coded_extent,
            self.video_session.max_dpb_slots,
            decode_buffer,
            tracker,
            self.image_modifiers,
        )?;
        self.parameters = new_params;
        Ok(())
    }

    fn new_decoding_images(
        decoding_device: &H265DecodingDevice,
        profile: &H265DecodeProfileInfo,
        max_coded_extent: vk::Extent2D,
        max_dpb_slots: u32,
        mut decode_buffer: OpenCommandBuffer,
        tracker: &mut DecoderTracker,
        image_modifiers: ImageModifiers,
    ) -> Result<H265DecodingImages<'a>, VulkanDecoderError> {
        let mut dpb_format = decoding_device.profile_capabilities.dpb_format_properties;
        if decoding_device
            .profile_capabilities
            .dst_format_properties
            .is_none()
        {
            dpb_format.image_create_flags |= image_modifiers.create_flags;
            dpb_format.image_usage_flags |= image_modifiers.usage_flags;
        }
        let dst_format = decoding_device
            .profile_capabilities
            .dst_format_properties
            .map(|p| {
                p.image_create_flags(p.image_create_flags | image_modifiers.create_flags)
                    .image_usage_flags(p.image_usage_flags | image_modifiers.usage_flags)
            });

        let decoding_images = H265DecodingImages::new(
            decoding_device,
            &mut decode_buffer,
            tracker.image_layout_tracker.clone(),
            profile,
            &dpb_format,
            &dst_format,
            max_coded_extent,
            max_dpb_slots,
            image_modifiers.additional_queue_index as u32,
        )?;

        decoding_device.h265_decode_queues.submit_chain_semaphore(
            decode_buffer.end()?,
            tracker,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            DecoderTrackerWaitState::NewDecodingImagesLayoutTransition,
        )?;

        Ok(decoding_images)
    }

    fn free_reference_picture(&mut self, i: usize) {
        self.decoding_images.free_reference_picture(i);
    }
}

#[derive(Clone)]
struct H265SessionParams<'a> {
    max_coded_extent: vk::Extent2D,
    max_dpb_slots: u32,
    max_active_references: u32,
    max_num_reorder_frames: u64,
    profile_info: Arc<H265DecodeProfileInfo<'a>>,
    level_idc: u8,
}

impl H265SessionParams<'_> {
    fn combine(current: Self, new: Self) -> Self {
        Self {
            max_coded_extent: vk::Extent2D {
                width: current
                    .max_coded_extent
                    .width
                    .max(new.max_coded_extent.width),
                height: current
                    .max_coded_extent
                    .height
                    .max(new.max_coded_extent.height),
            },
            max_dpb_slots: current.max_dpb_slots.max(new.max_dpb_slots),
            max_active_references: current.max_active_references.max(new.max_active_references),
            max_num_reorder_frames: new.max_num_reorder_frames,
            profile_info: current.profile_info,
            level_idc: current.level_idc.max(new.level_idc),
        }
    }

    fn is_valid(&self, new: &Self) -> bool {
        self.max_coded_extent.width >= new.max_coded_extent.width
            && self.max_coded_extent.height >= new.max_coded_extent.height
            && self.max_dpb_slots >= new.max_dpb_slots
            && self.profile_info == new.profile_info
    }
}

struct H265VideoSessionParametersManager {
    parameters: Arc<VideoSessionParameters>,
    vps: HashMap<u8, VkH265VideoParameterSet>,
    sps: HashMap<u8, VkH265SequenceParameterSet>,
    pps: HashMap<(u8, u8), VkH265PictureParameterSet>,
    device: Arc<Device>,
    session: vk::VideoSessionKHR,
    update_sequence_count: u32,
}

impl H265VideoSessionParametersManager {
    fn new(
        vulkan_ctx: &H265DecodingDevice,
        session: vk::VideoSessionKHR,
    ) -> Result<Self, VulkanDecoderError> {
        Ok(Self {
            parameters: Arc::new(VideoSessionParameters::new::<H265Codec>(
                vulkan_ctx.device.clone(),
                session,
                H265VkParameters {
                    vps: Vec::new(),
                    sps: Vec::new(),
                    pps: Vec::new(),
                },
                None,
                None,
            )?),
            vps: HashMap::new(),
            sps: HashMap::new(),
            pps: HashMap::new(),
            device: vulkan_ctx.device.clone(),
            session,
            update_sequence_count: 0,
        })
    }

    fn parameters(&self) -> vk::VideoSessionParametersKHR {
        self.parameters.parameters
    }

    fn change_session(&mut self, session: vk::VideoSessionKHR) -> Result<(), VulkanDecoderError> {
        if self.session == session {
            return Ok(());
        }
        self.session = session;
        self.recreate_parameters()
    }

    fn put_vps(&mut self, vps: &Vps) -> Result<(), VulkanDecoderError> {
        let key = vps.vps_video_parameter_set_id;
        let existed = self.vps.insert(key, vps.into()).is_some();
        if existed {
            self.recreate_parameters()
        } else {
            self.add_parameters(&[self.vps[&key].vps], &[], &[])
        }
    }

    fn put_sps(&mut self, sps: &Sps) -> Result<(), VulkanDecoderError> {
        let key = sps.sps_seq_parameter_set_id;
        let existed = self.sps.insert(key, sps.into()).is_some();
        if existed {
            self.recreate_parameters()
        } else {
            self.add_parameters(&[], &[self.sps[&key].sps], &[])
        }
    }

    fn put_pps(&mut self, pps: &Pps) -> Result<(), VulkanDecoderError> {
        let key = (pps.pps_seq_parameter_set_id, pps.pps_pic_parameter_set_id);
        let existed = self.pps.insert(key, pps.into()).is_some();
        if existed {
            self.recreate_parameters()
        } else {
            self.add_parameters(&[], &[], &[self.pps[&key].pps])
        }
    }

    fn add_parameters(
        &mut self,
        vps: &[vk::native::StdVideoH265VideoParameterSet],
        sps: &[vk::native::StdVideoH265SequenceParameterSet],
        pps: &[vk::native::StdVideoH265PictureParameterSet],
    ) -> Result<(), VulkanDecoderError> {
        self.update_sequence_count += 1;
        self.parameters
            .add_h265(vps, sps, pps, self.update_sequence_count)?;
        Ok(())
    }

    fn recreate_parameters(&mut self) -> Result<(), VulkanDecoderError> {
        self.update_sequence_count = 0;
        let vps = self.vps.values().map(|vps| vps.vps).collect::<Vec<_>>();
        let sps = self.sps.values().map(|sps| sps.sps).collect::<Vec<_>>();
        let pps = self.pps.values().map(|pps| pps.pps).collect::<Vec<_>>();
        self.parameters = Arc::new(VideoSessionParameters::new::<H265Codec>(
            self.device.clone(),
            self.session,
            H265VkParameters { vps, sps, pps },
            Some(&self.parameters),
            None,
        )?);
        Ok(())
    }
}

struct H265DecodingImages<'a> {
    dpb: DecodedPicturesBuffer<'a>,
    dst_image: Option<CodingImageBundle<'a>>,
}

impl<'a> H265DecodingImages<'a> {
    fn target_picture_resource_info(
        &'a self,
        new_reference_slot_index: usize,
    ) -> Option<vk::VideoPictureResourceInfoKHR<'a>> {
        match &self.dst_image {
            Some(image) => Some(image.video_resource_info[0]),
            None => self.video_resource_info(new_reference_slot_index).copied(),
        }
    }

    fn target_info(&self, new_reference_slot_index: usize) -> (Arc<Image>, usize) {
        match &self.dst_image {
            Some(image) => (image.image_with_view.target_info(0), 0),
            None => (
                self.dpb
                    .image
                    .image_with_view
                    .target_info(new_reference_slot_index),
                new_reference_slot_index,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        decoding_device: &H265DecodingDevice,
        command_buffer: &mut OpenCommandBuffer,
        image_tracker: Arc<Mutex<ImageLayoutTracker>>,
        profile: &H265DecodeProfileInfo,
        dpb_format: &vk::VideoFormatPropertiesKHR<'a>,
        dst_format: &Option<vk::VideoFormatPropertiesKHR<'a>>,
        dimensions: vk::Extent2D,
        max_dpb_slots: u32,
        additional_queue_index: u32,
    ) -> Result<Self, VulkanDecoderError> {
        let dpb_image_usage = if dst_format.is_some() {
            dpb_format.image_usage_flags & vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
        } else {
            dpb_format.image_usage_flags
                & (vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
                    | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::STORAGE)
        };

        let queue_indices = [
            additional_queue_index,
            decoding_device.h265_decode_queues.family_index as u32,
        ];

        let dpb = DecodedPicturesBuffer::new(
            decoding_device,
            command_buffer,
            image_tracker.clone(),
            false,
            &profile.profile_info.profile_info,
            dpb_image_usage,
            dpb_format,
            dimensions,
            max_dpb_slots,
            if dst_format.is_some() {
                None
            } else {
                Some(&queue_indices)
            },
            vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
        )?;

        let dst_image = dst_format
            .map(|dst_format| {
                let dst_image_usage = dst_format.image_usage_flags
                    & (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::STORAGE);
                CodingImageBundle::new(
                    decoding_device,
                    command_buffer,
                    image_tracker,
                    &dst_format,
                    dimensions,
                    dst_image_usage,
                    false,
                    &profile.profile_info.profile_info,
                    1,
                    Some(&queue_indices),
                    vk::ImageLayout::VIDEO_DECODE_DST_KHR,
                )
            })
            .transpose()?;

        Ok(Self { dpb, dst_image })
    }

    fn reference_slot_info(&self) -> Vec<vk::VideoReferenceSlotInfoKHR<'_>> {
        self.dpb.reference_slot_info()
    }

    fn allocate_reference_picture(&mut self) -> Result<usize, VulkanDecoderError> {
        Ok(self.dpb.allocate_reference_picture()?)
    }

    fn video_resource_info(&self, i: usize) -> Option<&vk::VideoPictureResourceInfoKHR<'_>> {
        self.dpb.video_resource_info(i)
    }

    fn free_reference_picture(&mut self, i: usize) {
        self.dpb.free_reference_picture(i);
    }

    fn reset_all_allocations(&mut self) {
        self.dpb.reset_all_allocations();
    }

    fn dpb_image_with_view(&self) -> Arc<ImageWithView> {
        self.dpb.image.image_with_view.clone()
    }

    fn dst_image_with_view(&self) -> Option<Arc<ImageWithView>> {
        self.dst_image.as_ref().map(|i| i.image_with_view.clone())
    }
}

struct H265DecodeInputBufferPool<'a> {
    freelist: Arc<Mutex<Vec<H265DecodeInputBuffer>>>,
    allocator: Arc<Allocator>,
    profile: Arc<H265DecodeProfileInfo<'a>>,
}

impl<'a> H265DecodeInputBufferPool<'a> {
    fn new(allocator: Arc<Allocator>, profile: Arc<H265DecodeProfileInfo<'a>>) -> Self {
        Self {
            allocator,
            freelist: Arc::new(Mutex::new(Vec::new())),
            profile,
        }
    }

    fn buffer(&mut self) -> Result<H265DecodeInputBuffer, VulkanDecoderError> {
        if let Some(buffer) = self.freelist.lock().unwrap().pop() {
            return Ok(buffer);
        }
        H265DecodeInputBuffer::new(
            self.allocator.clone(),
            &self.profile,
            Arc::downgrade(&self.freelist),
        )
    }
}

pub(crate) struct H265DecodeInputBuffer {
    buffer: Buffer,
    capacity: u64,
    allocator: Arc<Allocator>,
    pool_freelist: Weak<Mutex<Vec<H265DecodeInputBuffer>>>,
}

impl H265DecodeInputBuffer {
    fn new(
        allocator: Arc<Allocator>,
        profile: &H265DecodeProfileInfo,
        pool_freelist: Weak<Mutex<Vec<H265DecodeInputBuffer>>>,
    ) -> Result<Self, VulkanDecoderError> {
        const INITIAL_SIZE: u64 = 1024 * 1024;
        let buffer = Buffer::new_decode(allocator.clone(), INITIAL_SIZE, &profile.profile_info)?;
        Ok(Self {
            buffer,
            capacity: INITIAL_SIZE,
            allocator,
            pool_freelist,
        })
    }

    fn upload_data(
        &mut self,
        data: &[u8],
        size: u64,
        profile: &H265DecodeProfileInfo,
    ) -> Result<(), VulkanDecoderError> {
        debug_assert!(data.len() as u64 <= size);
        if self.capacity < size {
            let new_capacity = size.max(2 * self.capacity);
            self.buffer =
                Buffer::new_decode(self.allocator.clone(), new_capacity, &profile.profile_info)?;
            self.capacity = new_capacity;
        }

        unsafe {
            let mem = self.allocator.map_memory(&mut self.buffer.allocation)?;
            let slice = std::slice::from_raw_parts_mut(mem.cast(), data.len());
            slice.copy_from_slice(data);
            self.allocator.unmap_memory(&mut self.buffer.allocation);
        }
        Ok(())
    }

    fn release_to_pool(self) {
        if let Some(pool_freelist) = self.pool_freelist.upgrade() {
            pool_freelist.lock().unwrap().push(self);
        }
    }
}

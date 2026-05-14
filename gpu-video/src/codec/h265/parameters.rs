use ash::vk;

use crate::{
    VulkanDecoderError,
    codec::h265::H265Codec,
    parser::h265::{
        DecPicBufMgr, LongTermRefPicsSps, Pps, ProfileTierLevel, ShortTermRefPicSet, Sps, Vps,
        VuiParameters,
    },
    vulkan_encoder::FullEncoderParameters,
    wrappers::ProfileInfo,
};

pub(crate) struct VkH265VideoParameterSet {
    pub(crate) vps: vk::native::StdVideoH265VideoParameterSet,
    _profile_tier_level: Box<vk::native::StdVideoH265ProfileTierLevel>,
    _dec_pic_buf_mgr: Box<vk::native::StdVideoH265DecPicBufMgr>,
}

fn profile_tier_level(
    params: &FullEncoderParameters<H265Codec>,
) -> vk::native::StdVideoH265ProfileTierLevel {
    vk::native::StdVideoH265ProfileTierLevel {
        flags: vk::native::StdVideoH265ProfileTierLevelFlags {
            _bitfield_align_1: [],
            _bitfield_1: vk::native::StdVideoH265ProfileTierLevelFlags::new_bitfield_1(
                1, 1, 0, 1, 1,
            ),
            __bindgen_padding_0: [0; 3],
        },
        general_profile_idc: params.profile.to_profile_idc(),
        general_level_idc: vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
    }
}

fn dec_pic_buf_mgr(
    params: &FullEncoderParameters<H265Codec>,
) -> vk::native::StdVideoH265DecPicBufMgr {
    let mut dec_pic_buf_mgr = vk::native::StdVideoH265DecPicBufMgr {
        max_num_reorder_pics: [0; 7],
        max_dec_pic_buffering_minus1: [0; 7],
        max_latency_increase_plus1: [0; 7],
    };
    dec_pic_buf_mgr.max_dec_pic_buffering_minus1[0] = params.max_references.get() as u8;
    dec_pic_buf_mgr.max_latency_increase_plus1[0] = 1;
    dec_pic_buf_mgr.max_num_reorder_pics[0] = 0;

    dec_pic_buf_mgr
}

impl VkH265VideoParameterSet {
    pub(crate) fn new_encode(params: &FullEncoderParameters<H265Codec>) -> Self {
        let profile_tier_level = Box::new(profile_tier_level(params));

        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr(params));

        Self {
            vps: vk::native::StdVideoH265VideoParameterSet {
                reserved1: 0,
                flags: vk::native::StdVideoH265VpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265VpsFlags::new_bitfield_1(1, 1, 0, 0),
                    __bindgen_padding_0: [0; 3],
                },
                vps_video_parameter_set_id: 0,
                vps_max_sub_layers_minus1: 0,
                reserved2: 0,
                vps_num_units_in_tick: 0,
                vps_time_scale: 0,
                vps_num_ticks_poc_diff_one_minus1: 0,
                reserved3: 0,
                pHrdParameters: std::ptr::null(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pProfileTierLevel: profile_tier_level.as_ref(),
            },
            _profile_tier_level: profile_tier_level,
            _dec_pic_buf_mgr: dec_pic_buf_mgr,
        }
    }
}

pub(crate) struct VkH265SequenceParameterSet {
    pub(crate) sps: vk::native::StdVideoH265SequenceParameterSet,
    _profile_tier_level: Option<Box<vk::native::StdVideoH265ProfileTierLevel>>,
    _dec_pic_buf_mgr: Option<Box<vk::native::StdVideoH265DecPicBufMgr>>,
    _short_term_ref_pic_sets: Option<Box<[vk::native::StdVideoH265ShortTermRefPicSet]>>,
    _long_term_ref_pics_sps: Option<Box<vk::native::StdVideoH265LongTermRefPicsSps>>,
    _vui: Option<Box<vk::native::StdVideoH265SequenceParameterSetVui>>,
}

impl VkH265SequenceParameterSet {
    pub(crate) fn new_encode(
        params: &FullEncoderParameters<H265Codec>,
        caps: &vk::VideoEncodeH265CapabilitiesKHR<'_>,
    ) -> Self {
        // TODO: VUI
        let profile_tier_level = Box::new(profile_tier_level(params));
        let dec_pic_buf_mgr = Box::new(dec_pic_buf_mgr(params));

        let ctb_log2_size = largest_supported_ctb_log2_size(caps.ctb_sizes);

        let min_cb_log2_size: u32 = 3; // MinCbSizeY = 8
        let log2_diff_max_min_luma_coding_block_size = ctb_log2_size - min_cb_log2_size;

        let min_tb_log2_size: u32 = 2; // MinTbSizeY = 4
        // MaxTbLog2SizeY = min(5, ctb_log2_size) per H.265 spec: MaxTbSizeY can be at most 32
        let max_tb_log2_size = ctb_log2_size.min(5);
        let log2_diff_max_min_luma_transform_block_size = max_tb_log2_size - min_tb_log2_size;

        let sample_adaptive_offset_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SAMPLE_ADAPTIVE_OFFSET_ENABLED_FLAG_SET)
            as u32;
        let sps_temporal_mvp_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SPS_TEMPORAL_MVP_ENABLED_FLAG_SET)
            as u32;

        Self {
            sps: vk::native::StdVideoH265SequenceParameterSet {
                flags: vk::native::StdVideoH265SpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265SpsFlags::new_bitfield_1(
                        1, // sps_temporal_id_nesting_flag
                        0, // separate_colour_plane_flag
                        0, // conformance_window_flag (driver will override if needed)
                        0, // sps_sub_layer_ordering_info_present_flag
                        0, // scaling_list_enabled_flag
                        0, // sps_scaling_list_data_present_flag
                        1, // amp_enabled_flag
                        sample_adaptive_offset_enabled_flag,
                        0, // pcm_enabled_flag
                        0, // pcm_loop_filter_disabled_flag (irrelevant when pcm disabled)
                        0, // long_term_ref_pics_present_flag
                        sps_temporal_mvp_enabled_flag,
                        1, // strong_intra_smoothing_enabled_flag
                        0, // vui_parameters_present_flag
                        0, // sps_extension_present_flag
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0, // range extension
                        0,
                        0,
                        0,
                        0,
                        0, // scc extension
                    ),
                },
                chroma_format_idc:
                    vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
                pic_width_in_luma_samples: params.width.get(),
                pic_height_in_luma_samples: params.height.get(),
                sps_video_parameter_set_id: 0,
                sps_max_sub_layers_minus1: 0,
                sps_seq_parameter_set_id: 0,
                bit_depth_luma_minus8: 0,
                bit_depth_chroma_minus8: 0,
                log2_max_pic_order_cnt_lsb_minus4: 4,
                log2_min_luma_coding_block_size_minus3: (min_cb_log2_size - 3) as u8,
                log2_diff_max_min_luma_coding_block_size: log2_diff_max_min_luma_coding_block_size
                    as u8,
                log2_min_luma_transform_block_size_minus2: (min_tb_log2_size - 2) as u8,
                log2_diff_max_min_luma_transform_block_size:
                    log2_diff_max_min_luma_transform_block_size as u8,
                // max depth = CtbLog2SizeY - MinTbLog2SizeY = ctb_log2_size - min_tb_log2_size
                max_transform_hierarchy_depth_inter: (ctb_log2_size - min_tb_log2_size) as u8,
                max_transform_hierarchy_depth_intra: (ctb_log2_size - min_tb_log2_size) as u8,
                num_short_term_ref_pic_sets: 0, // ref sets are in each slice header
                num_long_term_ref_pics_sps: 0,
                pcm_sample_bit_depth_luma_minus1: 0,   // disabled
                pcm_sample_bit_depth_chroma_minus1: 0, // disabled
                log2_min_pcm_luma_coding_block_size_minus3: 0, // disabled
                log2_diff_max_min_pcm_luma_coding_block_size: 0, //disabled
                reserved1: 0,
                reserved2: 0,
                palette_max_size: 0,                              //disabled
                delta_palette_max_predictor_size: 0,              //disabled
                motion_vector_resolution_control_idc: 0,          //disabled
                sps_num_palette_predictor_initializers_minus1: 0, //disabled
                conf_win_left_offset: 0,
                conf_win_right_offset: 0,
                conf_win_top_offset: 0,
                conf_win_bottom_offset: 0,
                pProfileTierLevel: profile_tier_level.as_ref(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pScalingLists: std::ptr::null(),
                pShortTermRefPicSet: std::ptr::null(),
                pLongTermRefPicsSps: std::ptr::null(),
                pSequenceParameterSetVui: std::ptr::null(), // TODO
                pPredictorPaletteEntries: std::ptr::null(),
            },

            _profile_tier_level: Some(profile_tier_level),
            _dec_pic_buf_mgr: Some(dec_pic_buf_mgr),
            _short_term_ref_pic_sets: None,
            _long_term_ref_pics_sps: None,
            _vui: None,
        }
    }
}

fn largest_supported_ctb_log2_size(ctb_sizes: vk::VideoEncodeH265CtbSizeFlagsKHR) -> u32 {
    if ctb_sizes.contains(vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_64) {
        6
    } else if ctb_sizes.contains(vk::VideoEncodeH265CtbSizeFlagsKHR::TYPE_32) {
        5
    } else {
        4
    }
}

pub(crate) struct VkH265PictureParameterSet {
    pub(crate) pps: vk::native::StdVideoH265PictureParameterSet,
}

impl From<&'_ ProfileTierLevel> for vk::native::StdVideoH265ProfileTierLevel {
    fn from(value: &'_ ProfileTierLevel) -> Self {
        vk::native::StdVideoH265ProfileTierLevel {
            flags: vk::native::StdVideoH265ProfileTierLevelFlags {
                _bitfield_align_1: [],
                _bitfield_1: vk::native::StdVideoH265ProfileTierLevelFlags::new_bitfield_1(
                    value.general_tier_flag.into(),
                    value.general_progressive_source_flag.into(),
                    value.general_interlaced_source_flag.into(),
                    value.general_non_packed_constraint_flag.into(),
                    value.general_frame_only_constraint_flag.into(),
                ),
                __bindgen_padding_0: [0; 3],
            },
            general_profile_idc: h265_profile_idc_to_vk(value.general_profile_idc),
            general_level_idc: h265_level_idc_to_vk(value.general_level_idc),
        }
    }
}

impl From<&'_ DecPicBufMgr> for vk::native::StdVideoH265DecPicBufMgr {
    fn from(value: &'_ DecPicBufMgr) -> Self {
        vk::native::StdVideoH265DecPicBufMgr {
            max_latency_increase_plus1: value.max_latency_increase_plus1.map(u32::from),
            max_dec_pic_buffering_minus1: value.max_dec_pic_buffering_minus1,
            max_num_reorder_pics: value.max_num_reorder_pics,
        }
    }
}

impl From<&'_ ShortTermRefPicSet> for vk::native::StdVideoH265ShortTermRefPicSet {
    fn from(value: &'_ ShortTermRefPicSet) -> Self {
        vk::native::StdVideoH265ShortTermRefPicSet {
            flags: vk::native::StdVideoH265ShortTermRefPicSetFlags {
                _bitfield_align_1: [],
                _bitfield_1: vk::native::StdVideoH265ShortTermRefPicSetFlags::new_bitfield_1(
                    value.inter_ref_pic_set_prediction_flag.into(),
                    value.delta_rps_sign.into(),
                ),
                __bindgen_padding_0: [0; 3],
            },
            delta_idx_minus1: value.delta_idx_minus1,
            use_delta_flag: value.use_delta_flag,
            abs_delta_rps_minus1: value.abs_delta_rps_minus1,
            used_by_curr_pic_flag: value.used_by_curr_pic_flag,
            used_by_curr_pic_s0_flag: value.used_by_curr_pic_s0_flag,
            used_by_curr_pic_s1_flag: value.used_by_curr_pic_s1_flag,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            num_negative_pics: value.num_negative_pics,
            num_positive_pics: value.num_positive_pics,
            delta_poc_s0_minus1: value.delta_poc_s0_minus1,
            delta_poc_s1_minus1: value.delta_poc_s1_minus1,
        }
    }
}

impl From<&'_ LongTermRefPicsSps> for vk::native::StdVideoH265LongTermRefPicsSps {
    fn from(value: &'_ LongTermRefPicsSps) -> Self {
        vk::native::StdVideoH265LongTermRefPicsSps {
            used_by_curr_pic_lt_sps_flag: value.used_by_curr_pic_lt_sps_flag,
            lt_ref_pic_poc_lsb_sps: value.lt_ref_pic_poc_lsb_sps,
        }
    }
}

impl From<&'_ VuiParameters> for vk::native::StdVideoH265SequenceParameterSetVui {
    fn from(value: &'_ VuiParameters) -> Self {
        vk::native::StdVideoH265SequenceParameterSetVui {
            flags: vk::native::StdVideoH265SpsVuiFlags {
                _bitfield_align_1: [],
                _bitfield_1: vk::native::StdVideoH265SpsVuiFlags::new_bitfield_1(
                    value.aspect_ratio_info_present_flag.into(),
                    value.overscan_info_present_flag.into(),
                    value.overscan_appropriate_flag.into(),
                    value.video_signal_type_present_flag.into(),
                    value.video_full_range_flag.into(),
                    value.colour_description_present_flag.into(),
                    value.chroma_loc_info_present_flag.into(),
                    value.neutral_chroma_indication_flag.into(),
                    value.field_seq_flag.into(),
                    value.frame_field_info_present_flag.into(),
                    value.default_display_window_flag.into(),
                    value.vui_timing_info_present_flag.into(),
                    value.vui_poc_proportional_to_timing_flag.into(),
                    0,
                    value.bitstream_restriction_flag.into(),
                    value.tiles_fixed_structure_flag.into(),
                    value.motion_vectors_over_pic_boundaries_flag.into(),
                    value.restricted_ref_pic_lists_flag.into(),
                ),
                __bindgen_padding_0: 0,
            },
            aspect_ratio_idc: h265_aspect_ratio_idc_to_vk(value.aspect_ratio_idc),
            sar_width: value.sar_width,
            sar_height: value.sar_height,
            video_format: value.video_format,
            colour_primaries: value.colour_primaries,
            transfer_characteristics: value.transfer_characteristics,
            matrix_coeffs: value.matrix_coeffs,
            chroma_sample_loc_type_top_field: value.chroma_sample_loc_type_top_field,
            chroma_sample_loc_type_bottom_field: value.chroma_sample_loc_type_bottom_field,
            reserved1: 0,
            reserved2: 0,
            def_disp_win_left_offset: value.def_disp_win_left_offset,
            def_disp_win_right_offset: value.def_disp_win_right_offset,
            def_disp_win_top_offset: value.def_disp_win_top_offset,
            def_disp_win_bottom_offset: value.def_disp_win_bottom_offset,
            vui_num_units_in_tick: value.vui_num_units_in_tick,
            vui_time_scale: value.vui_time_scale,
            vui_num_ticks_poc_diff_one_minus1: value.vui_num_ticks_poc_diff_one_minus1,
            min_spatial_segmentation_idc: value.min_spatial_segmentation_idc as u16,
            reserved3: 0,
            max_bytes_per_pic_denom: value.max_bytes_per_pic_denom as u8,
            max_bits_per_min_cu_denom: value.max_bits_per_min_cu_denom as u8,
            log2_max_mv_length_horizontal: value.log2_max_mv_length_horizontal as u8,
            log2_max_mv_length_vertical: value.log2_max_mv_length_vertical as u8,
            pHrdParameters: std::ptr::null(),
        }
    }
}

impl From<&'_ Vps> for VkH265VideoParameterSet {
    fn from(value: &'_ Vps) -> Self {
        let profile_tier_level: Box<vk::native::StdVideoH265ProfileTierLevel> =
            Box::new((&value.profile_tier_level).into());
        let dec_pic_buf_mgr: Box<vk::native::StdVideoH265DecPicBufMgr> =
            Box::new((&value.dec_pic_buf_mgr).into());
        Self {
            vps: vk::native::StdVideoH265VideoParameterSet {
                reserved1: 0,
                flags: vk::native::StdVideoH265VpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265VpsFlags::new_bitfield_1(
                        value.vps_temporal_id_nesting_flag.into(),
                        value.vps_sub_layer_ordering_info_present_flag.into(),
                        value.vps_timing_info_present_flag.into(),
                        value.vps_poc_proportional_to_timing_flag.into(),
                    ),
                    __bindgen_padding_0: [0; 3],
                },
                vps_video_parameter_set_id: value.vps_video_parameter_set_id,
                vps_max_sub_layers_minus1: value.vps_max_sub_layers_minus1,
                reserved2: 0,
                vps_num_units_in_tick: value.vps_num_units_in_tick,
                vps_time_scale: value.vps_time_scale,
                vps_num_ticks_poc_diff_one_minus1: value.vps_num_ticks_poc_diff_one_minus1,
                reserved3: 0,
                pHrdParameters: std::ptr::null(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pProfileTierLevel: profile_tier_level.as_ref(),
            },
            _profile_tier_level: profile_tier_level,
            _dec_pic_buf_mgr: dec_pic_buf_mgr,
        }
    }
}

impl From<&'_ Sps> for VkH265SequenceParameterSet {
    fn from(value: &'_ Sps) -> Self {
        let profile_tier_level: Box<vk::native::StdVideoH265ProfileTierLevel> =
            Box::new((&value.profile_tier_level).into());
        let dec_pic_buf_mgr: Box<vk::native::StdVideoH265DecPicBufMgr> =
            Box::new((&value.dec_pic_buf_mgr).into());
        let short_term_ref_pic_sets = (!value.short_term_ref_pic_sets.is_empty()).then(|| {
            value
                .short_term_ref_pic_sets
                .iter()
                .map(Into::into)
                .collect::<Vec<vk::native::StdVideoH265ShortTermRefPicSet>>()
                .into_boxed_slice()
        });
        let long_term_ref_pics_sps: Option<Box<vk::native::StdVideoH265LongTermRefPicsSps>> = value
            .long_term_ref_pics_sps
            .as_ref()
            .map(|lt| Box::new(lt.into()));
        let vui: Option<Box<vk::native::StdVideoH265SequenceParameterSetVui>> = value
            .vui_parameters
            .as_ref()
            .map(|vui| Box::new(vui.into()));

        Self {
            sps: vk::native::StdVideoH265SequenceParameterSet {
                flags: vk::native::StdVideoH265SpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265SpsFlags::new_bitfield_1(
                        value.sps_temporal_id_nesting_flag.into(),
                        value.separate_colour_plane_flag.into(),
                        value.conformance_window_flag.into(),
                        value.sps_sub_layer_ordering_info_present_flag.into(),
                        value.scaling_list_enabled_flag.into(),
                        value.sps_scaling_list_data_present_flag.into(),
                        value.amp_enabled_flag.into(),
                        value.sample_adaptive_offset_enabled_flag.into(),
                        value.pcm_enabled_flag.into(),
                        value.pcm_loop_filter_disabled_flag.into(),
                        value.long_term_ref_pics_present_flag.into(),
                        value.sps_temporal_mvp_enabled_flag.into(),
                        value.strong_intra_smoothing_enabled_flag.into(),
                        value.vui_parameters_present_flag.into(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ),
                },
                chroma_format_idc: h265_chroma_format_idc_to_vk(value.chroma_format_idc),
                pic_width_in_luma_samples: value.pic_width_in_luma_samples,
                pic_height_in_luma_samples: value.pic_height_in_luma_samples,
                sps_video_parameter_set_id: value.sps_video_parameter_set_id,
                sps_max_sub_layers_minus1: value.sps_max_sub_layers_minus1,
                sps_seq_parameter_set_id: value.sps_seq_parameter_set_id,
                bit_depth_luma_minus8: value.bit_depth_luma_minus8,
                bit_depth_chroma_minus8: value.bit_depth_chroma_minus8,
                log2_max_pic_order_cnt_lsb_minus4: value.log2_max_pic_order_cnt_lsb_minus4,
                log2_min_luma_coding_block_size_minus3: value
                    .log2_min_luma_coding_block_size_minus3,
                log2_diff_max_min_luma_coding_block_size: value
                    .log2_diff_max_min_luma_coding_block_size,
                log2_min_luma_transform_block_size_minus2: value
                    .log2_min_luma_transform_block_size_minus2,
                log2_diff_max_min_luma_transform_block_size: value
                    .log2_diff_max_min_luma_transform_block_size,
                max_transform_hierarchy_depth_inter: value.max_transform_hierarchy_depth_inter,
                max_transform_hierarchy_depth_intra: value.max_transform_hierarchy_depth_intra,
                num_short_term_ref_pic_sets: value.short_term_ref_pic_sets.len() as u8,
                num_long_term_ref_pics_sps: value.num_long_term_ref_pics_sps,
                pcm_sample_bit_depth_luma_minus1: value.pcm_sample_bit_depth_luma_minus1,
                pcm_sample_bit_depth_chroma_minus1: value.pcm_sample_bit_depth_chroma_minus1,
                log2_min_pcm_luma_coding_block_size_minus3: value
                    .log2_min_pcm_luma_coding_block_size_minus3,
                log2_diff_max_min_pcm_luma_coding_block_size: value
                    .log2_diff_max_min_pcm_luma_coding_block_size,
                reserved1: 0,
                reserved2: 0,
                palette_max_size: 0,
                delta_palette_max_predictor_size: 0,
                motion_vector_resolution_control_idc: 0,
                sps_num_palette_predictor_initializers_minus1: 0,
                conf_win_left_offset: value.conf_win_left_offset,
                conf_win_right_offset: value.conf_win_right_offset,
                conf_win_top_offset: value.conf_win_top_offset,
                conf_win_bottom_offset: value.conf_win_bottom_offset,
                pProfileTierLevel: profile_tier_level.as_ref(),
                pDecPicBufMgr: dec_pic_buf_mgr.as_ref(),
                pScalingLists: std::ptr::null(),
                pShortTermRefPicSet: short_term_ref_pic_sets
                    .as_ref()
                    .map(|sets| sets.as_ptr())
                    .unwrap_or(std::ptr::null()),
                pLongTermRefPicsSps: long_term_ref_pics_sps
                    .as_ref()
                    .map(|lt| lt.as_ref() as *const _)
                    .unwrap_or(std::ptr::null()),
                pSequenceParameterSetVui: vui
                    .as_ref()
                    .map(|vui| vui.as_ref() as *const _)
                    .unwrap_or(std::ptr::null()),
                pPredictorPaletteEntries: std::ptr::null(),
            },
            _profile_tier_level: Some(profile_tier_level),
            _dec_pic_buf_mgr: Some(dec_pic_buf_mgr),
            _short_term_ref_pic_sets: short_term_ref_pic_sets,
            _long_term_ref_pics_sps: long_term_ref_pics_sps,
            _vui: vui,
        }
    }
}

impl From<&'_ Pps> for VkH265PictureParameterSet {
    fn from(value: &'_ Pps) -> Self {
        Self {
            pps: vk::native::StdVideoH265PictureParameterSet {
                flags: vk::native::StdVideoH265PpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265PpsFlags::new_bitfield_1(
                        value.dependent_slice_segments_enabled_flag.into(),
                        value.output_flag_present_flag.into(),
                        value.sign_data_hiding_enabled_flag.into(),
                        value.cabac_init_present_flag.into(),
                        value.constrained_intra_pred_flag.into(),
                        value.transform_skip_enabled_flag.into(),
                        value.cu_qp_delta_enabled_flag.into(),
                        value.pps_slice_chroma_qp_offsets_present_flag.into(),
                        value.weighted_pred_flag.into(),
                        value.weighted_bipred_flag.into(),
                        value.transquant_bypass_enabled_flag.into(),
                        value.tiles_enabled_flag.into(),
                        value.entropy_coding_sync_enabled_flag.into(),
                        value.uniform_spacing_flag.into(),
                        value.loop_filter_across_tiles_enabled_flag.into(),
                        value.pps_loop_filter_across_slices_enabled_flag.into(),
                        value.deblocking_filter_control_present_flag.into(),
                        value.deblocking_filter_override_enabled_flag.into(),
                        value.pps_deblocking_filter_disabled_flag.into(),
                        value.pps_scaling_list_data_present_flag.into(),
                        value.lists_modification_present_flag.into(),
                        value.slice_segment_header_extension_present_flag.into(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ),
                },
                sps_video_parameter_set_id: value.sps_video_parameter_set_id,
                pps_seq_parameter_set_id: value.pps_seq_parameter_set_id,
                pps_pic_parameter_set_id: value.pps_pic_parameter_set_id,
                reserved1: 0,
                reserved2: 0,
                num_extra_slice_header_bits: value.num_extra_slice_header_bits,
                num_ref_idx_l0_default_active_minus1: value.num_ref_idx_l0_default_active_minus1,
                num_ref_idx_l1_default_active_minus1: value.num_ref_idx_l1_default_active_minus1,
                init_qp_minus26: value.init_qp_minus26,
                diff_cu_qp_delta_depth: value.diff_cu_qp_delta_depth,
                pps_cb_qp_offset: value.pps_cb_qp_offset,
                pps_cr_qp_offset: value.pps_cr_qp_offset,
                pps_beta_offset_div2: value.pps_beta_offset_div2,
                pps_tc_offset_div2: value.pps_tc_offset_div2,
                log2_parallel_merge_level_minus2: value.log2_parallel_merge_level_minus2,
                log2_max_transform_skip_block_size_minus2: 0,
                diff_cu_chroma_qp_offset_depth: 0,
                chroma_qp_offset_list_len_minus1: 0,
                cb_qp_offset_list: [0; 6],
                cr_qp_offset_list: [0; 6],
                log2_sao_offset_scale_luma: 0,
                log2_sao_offset_scale_chroma: 0,
                pps_act_y_qp_offset_plus5: 0,
                pps_act_cb_qp_offset_plus5: 0,
                pps_act_cr_qp_offset_plus3: 0,
                pps_num_palette_predictor_initializers: 0,
                luma_bit_depth_entry_minus8: 0,
                chroma_bit_depth_entry_minus8: 0,
                num_tile_columns_minus1: value.num_tile_columns_minus1,
                num_tile_rows_minus1: value.num_tile_rows_minus1,
                column_width_minus1: value.column_width_minus1,
                row_height_minus1: value.row_height_minus1,
                reserved3: 0,
                pScalingLists: std::ptr::null(),
                pPredictorPaletteEntries: std::ptr::null(),
            },
        }
    }
}

impl VkH265PictureParameterSet {
    pub(crate) fn new_encode(caps: &vk::VideoEncodeH265CapabilitiesKHR<'_>) -> Self {
        let sign_data_hiding_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::SIGN_DATA_HIDING_ENABLED_FLAG_SET)
            as u32;
        let transform_skip_enabled_flag = caps
            .std_syntax_flags
            .contains(vk::VideoEncodeH265StdFlagsKHR::TRANSFORM_SKIP_ENABLED_FLAG_SET)
            as u32;

        Self {
            pps: vk::native::StdVideoH265PictureParameterSet {
                flags: vk::native::StdVideoH265PpsFlags {
                    _bitfield_align_1: [],
                    _bitfield_1: vk::native::StdVideoH265PpsFlags::new_bitfield_1(
                        0, // dependent_slice_segments_enabled_flag
                        0, // output_flag_present_flag
                        sign_data_hiding_enabled_flag,
                        0, // cabac_init_present_flag
                        0, // constrained_intra_pred_flag
                        transform_skip_enabled_flag,
                        1, // cu_qp_delta_enabled_flag
                        0, // pps_slice_chroma_qp_offsets_present_flag
                        0, // weighted_pred_flag
                        0, // weighted_bipred_flag
                        0, // transquant_bypass_enabled_flag
                        0, // tiles_enabled_flag
                        0, // entropy_coding_sync_enabled_flag
                        0, // uniform_spacing_flag
                        0, // loop_filter_across_tiles_enabled_flag
                        1, // pps_loop_filter_across_slices_enabled_flag
                        0, // deblocking_filter_control_present_flag
                        0, // deblocking_filter_override_enabled_flag
                        0, // pps_deblocking_filter_disabled_flag
                        0, // pps_scaling_list_data_present_flag
                        0, // lists_modification_present_flag
                        0, // slice_segment_header_extension_present_flag
                        0, // pps_extension_present_flag
                        0, // cross_component_prediction_enabled_flag
                        0, // chroma_qp_offset_list_enabled_flag
                        0, // pps_curr_pic_ref_enabled_flag
                        0, // residual_adaptive_colour_transform_enabled_flag
                        0, // pps_slice_act_qp_offsets_present_flag
                        0, // pps_palette_predictor_initializers_present_flag
                        0, // monochrome_palette_flag
                        0, // pps_range_extension_flag
                    ),
                },
                sps_video_parameter_set_id: 0,
                pps_seq_parameter_set_id: 0,
                pps_pic_parameter_set_id: 0,
                reserved1: 0,
                reserved2: 0,
                num_extra_slice_header_bits: 0,
                num_ref_idx_l0_default_active_minus1: 0,
                num_ref_idx_l1_default_active_minus1: 0,
                init_qp_minus26: 0,
                diff_cu_qp_delta_depth: 1,
                pps_cb_qp_offset: 0,
                pps_cr_qp_offset: 0,
                pps_beta_offset_div2: 0,
                pps_tc_offset_div2: 0,
                log2_parallel_merge_level_minus2: 0,
                log2_max_transform_skip_block_size_minus2: 0,
                diff_cu_chroma_qp_offset_depth: 0,
                chroma_qp_offset_list_len_minus1: 0,
                cb_qp_offset_list: [0; 6],
                cr_qp_offset_list: [0; 6],
                log2_sao_offset_scale_luma: 0,
                log2_sao_offset_scale_chroma: 0,
                pps_act_y_qp_offset_plus5: 0,
                pps_act_cb_qp_offset_plus5: 0,
                pps_act_cr_qp_offset_plus3: 0,
                pps_num_palette_predictor_initializers: 0,
                luma_bit_depth_entry_minus8: 0,
                chroma_bit_depth_entry_minus8: 0,
                num_tile_columns_minus1: 0,
                num_tile_rows_minus1: 0,
                column_width_minus1: [0; 19],
                row_height_minus1: [0; 21],
                reserved3: 0,
                pScalingLists: std::ptr::null(),
                pPredictorPaletteEntries: std::ptr::null(),
            },
        }
    }
}

pub(crate) fn vk_to_h265_level_idc(
    level_idc: vk::native::StdVideoH265LevelIdc,
) -> Result<u8, VulkanDecoderError> {
    match level_idc {
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0 => Ok(30),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0 => Ok(60),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1 => Ok(63),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0 => Ok(90),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1 => Ok(93),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0 => Ok(120),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1 => Ok(123),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0 => Ok(150),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1 => Ok(153),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2 => Ok(156),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0 => Ok(180),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1 => Ok(183),
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2 => Ok(186),
        _ => Err(VulkanDecoderError::InvalidInputData(format!(
            "unknown StdVideoH265LevelIdc: {level_idc}"
        ))),
    }
}

pub(crate) fn h265_level_idc_to_vk(level_idc: u8) -> vk::native::StdVideoH265LevelIdc {
    match level_idc {
        30 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0,
        60 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0,
        63 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1,
        90 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0,
        93 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1,
        120 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0,
        123 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1,
        150 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0,
        153 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        156 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2,
        180 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0,
        183 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
        186 => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
        _ => vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_INVALID,
    }
}

fn h265_profile_idc_to_vk(profile_idc: u8) -> vk::native::StdVideoH265ProfileIdc {
    match profile_idc {
        1 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
        2 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
        3 => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_STILL_PICTURE,
        _ => vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_INVALID,
    }
}

fn h265_chroma_format_idc_to_vk(chroma_format_idc: u8) -> vk::native::StdVideoH265ChromaFormatIdc {
    match chroma_format_idc {
        0 => vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_MONOCHROME,
        1 => vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
        2 => vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_422,
        3 => vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_444,
        _ => vk::native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_INVALID,
    }
}

fn h265_aspect_ratio_idc_to_vk(aspect_ratio_idc: u8) -> vk::native::StdVideoH265AspectRatioIdc {
    match aspect_ratio_idc {
        0..=16 | 255 => aspect_ratio_idc as vk::native::StdVideoH265AspectRatioIdc,
        _ => vk::native::StdVideoH265AspectRatioIdc_STD_VIDEO_H265_ASPECT_RATIO_IDC_INVALID,
    }
}

pub(crate) struct H265DecodeProfileInfo<'a> {
    pub(crate) profile_info: ProfileInfo<'a>,
    pub(crate) profile_idc: vk::native::StdVideoH265ProfileIdc,
}

impl PartialEq for H265DecodeProfileInfo<'_> {
    fn eq(&self, other: &Self) -> bool {
        other.profile_info.profile_info.chroma_subsampling
            == self.profile_info.profile_info.chroma_subsampling
            && other.profile_info.profile_info.luma_bit_depth
                == self.profile_info.profile_info.luma_bit_depth
            && other.profile_info.profile_info.chroma_bit_depth
                == self.profile_info.profile_info.chroma_bit_depth
            && other.profile_idc == self.profile_idc
    }
}

impl Eq for H265DecodeProfileInfo<'_> {}

impl<'a> H265DecodeProfileInfo<'a> {
    pub(crate) fn from_sps_decode(
        sps: &Sps,
        decode_usage_info: vk::VideoDecodeUsageInfoKHR<'a>,
    ) -> Result<Self, VulkanDecoderError> {
        let profile_idc = h265_profile_idc_to_vk(sps.profile_tier_level.general_profile_idc);
        if profile_idc != vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN {
            return Err(VulkanDecoderError::InvalidInputData(
                "unsupported h265 profile; only Main is currently supported".into(),
            ));
        }
        if sps.chroma_format_idc != 1 {
            return Err(VulkanDecoderError::InvalidInputData(format!(
                "unsupported chroma_format_idc: {}",
                sps.chroma_format_idc
            )));
        }
        if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
            return Err(VulkanDecoderError::InvalidInputData(
                "only 8-bit h265 decode is supported".into(),
            ));
        }

        let h265_profile_info =
            vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(profile_idc);

        let h265_profile_info: Box<dyn vk::ExtendsVideoProfileInfoKHR + Send + Sync> =
            Box::new(h265_profile_info);
        let decode_usage_info: Box<dyn vk::ExtendsVideoProfileInfoKHR + Send + Sync> =
            Box::new(decode_usage_info);

        let profile_info = vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H265)
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);

        Ok(Self {
            profile_info: ProfileInfo::new(
                profile_info,
                vec![h265_profile_info, decode_usage_info],
            ),
            profile_idc,
        })
    }
}

unsafe impl Send for VkH265VideoParameterSet {}
unsafe impl Sync for VkH265VideoParameterSet {}
unsafe impl Send for VkH265SequenceParameterSet {}
unsafe impl Sync for VkH265SequenceParameterSet {}
unsafe impl Send for VkH265PictureParameterSet {}
unsafe impl Sync for VkH265PictureParameterSet {}

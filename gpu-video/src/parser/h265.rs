use super::nalu_splitter::NALUSplitter;

#[derive(Debug, thiserror::Error)]
pub enum H265ParserError {
    #[error("Error while parsing NAL header: {0}")]
    NalHeaderParseError(String),

    #[error("Error while parsing VPS: {0}")]
    VpsParseError(String),

    #[error("Error while parsing SPS: {0}")]
    SpsParseError(String),

    #[error("Error while parsing PPS: {0}")]
    PpsParseError(String),

    #[error("Error while parsing slice header: {0}")]
    SliceParseError(String),

    #[error("Unsupported H.265 stream feature: {0}")]
    Unsupported(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalUnitType {
    TrailN,
    TrailR,
    TsaN,
    TsaR,
    StsaN,
    StsaR,
    RadlN,
    RadlR,
    RaslN,
    RaslR,
    BlaWLp,
    BlaWRadl,
    BlaNLp,
    IdrWRadl,
    IdrNLp,
    CraNut,
    Vps,
    Sps,
    Pps,
    Aud,
    Eos,
    Eob,
    PrefixSei,
    SuffixSei,
    Other(u8),
}

impl NalUnitType {
    pub fn from_raw(value: u8) -> Self {
        match value {
            0 => Self::TrailN,
            1 => Self::TrailR,
            2 => Self::TsaN,
            3 => Self::TsaR,
            4 => Self::StsaN,
            5 => Self::StsaR,
            6 => Self::RadlN,
            7 => Self::RadlR,
            8 => Self::RaslN,
            9 => Self::RaslR,
            16 => Self::BlaWLp,
            17 => Self::BlaWRadl,
            18 => Self::BlaNLp,
            19 => Self::IdrWRadl,
            20 => Self::IdrNLp,
            21 => Self::CraNut,
            32 => Self::Vps,
            33 => Self::Sps,
            34 => Self::Pps,
            35 => Self::Aud,
            36 => Self::Eos,
            37 => Self::Eob,
            39 => Self::PrefixSei,
            40 => Self::SuffixSei,
            value => Self::Other(value),
        }
    }

    pub fn raw(self) -> u8 {
        match self {
            Self::TrailN => 0,
            Self::TrailR => 1,
            Self::TsaN => 2,
            Self::TsaR => 3,
            Self::StsaN => 4,
            Self::StsaR => 5,
            Self::RadlN => 6,
            Self::RadlR => 7,
            Self::RaslN => 8,
            Self::RaslR => 9,
            Self::BlaWLp => 16,
            Self::BlaWRadl => 17,
            Self::BlaNLp => 18,
            Self::IdrWRadl => 19,
            Self::IdrNLp => 20,
            Self::CraNut => 21,
            Self::Vps => 32,
            Self::Sps => 33,
            Self::Pps => 34,
            Self::Aud => 35,
            Self::Eos => 36,
            Self::Eob => 37,
            Self::PrefixSei => 39,
            Self::SuffixSei => 40,
            Self::Other(value) => value,
        }
    }

    pub fn is_vcl(self) -> bool {
        self.raw() <= 31
    }

    pub fn is_irap(self) -> bool {
        (16..=23).contains(&self.raw())
    }

    pub fn is_idr(self) -> bool {
        matches!(self, Self::IdrWRadl | Self::IdrNLp)
    }

    pub fn is_reference(self) -> bool {
        match self {
            Self::TrailN | Self::TsaN | Self::StsaN | Self::RadlN | Self::RaslN => false,
            _ => self.is_vcl(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub nal_unit_type: NalUnitType,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

#[derive(Debug, Clone)]
pub struct ProfileTierLevel {
    pub general_tier_flag: bool,
    pub general_profile_idc: u8,
    pub general_level_idc: u8,
    pub general_progressive_source_flag: bool,
    pub general_interlaced_source_flag: bool,
    pub general_non_packed_constraint_flag: bool,
    pub general_frame_only_constraint_flag: bool,
}

#[derive(Debug, Clone)]
pub struct DecPicBufMgr {
    pub max_dec_pic_buffering_minus1: [u8; 7],
    pub max_num_reorder_pics: [u8; 7],
    pub max_latency_increase_plus1: [u8; 7],
}

impl Default for DecPicBufMgr {
    fn default() -> Self {
        Self {
            max_dec_pic_buffering_minus1: [0; 7],
            max_num_reorder_pics: [0; 7],
            max_latency_increase_plus1: [0; 7],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Vps {
    pub vps_video_parameter_set_id: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: bool,
    pub vps_sub_layer_ordering_info_present_flag: bool,
    pub vps_timing_info_present_flag: bool,
    pub vps_poc_proportional_to_timing_flag: bool,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub profile_tier_level: ProfileTierLevel,
    pub dec_pic_buf_mgr: DecPicBufMgr,
}

#[derive(Debug, Clone)]
pub struct VuiParameters {
    pub aspect_ratio_info_present_flag: bool,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,
    pub overscan_info_present_flag: bool,
    pub overscan_appropriate_flag: bool,
    pub video_signal_type_present_flag: bool,
    pub video_format: u8,
    pub video_full_range_flag: bool,
    pub colour_description_present_flag: bool,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coeffs: u8,
    pub chroma_loc_info_present_flag: bool,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub neutral_chroma_indication_flag: bool,
    pub field_seq_flag: bool,
    pub frame_field_info_present_flag: bool,
    pub default_display_window_flag: bool,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,
    pub vui_timing_info_present_flag: bool,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_poc_proportional_to_timing_flag: bool,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub bitstream_restriction_flag: bool,
    pub tiles_fixed_structure_flag: bool,
    pub motion_vectors_over_pic_boundaries_flag: bool,
    pub restricted_ref_pic_lists_flag: bool,
    pub min_spatial_segmentation_idc: u32,
    pub max_bytes_per_pic_denom: u32,
    pub max_bits_per_min_cu_denom: u32,
    pub log2_max_mv_length_horizontal: u32,
    pub log2_max_mv_length_vertical: u32,
}

#[derive(Debug, Clone)]
pub struct LongTermRefPicsSps {
    pub used_by_curr_pic_lt_sps_flag: u32,
    pub lt_ref_pic_poc_lsb_sps: [u32; 32],
}

#[derive(Debug, Clone)]
pub struct Sps {
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: bool,
    pub sps_seq_parameter_set_id: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub dec_pic_buf_mgr: DecPicBufMgr,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conformance_window_flag: bool,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_sub_layer_ordering_info_present_flag: bool,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled_flag: bool,
    pub sps_scaling_list_data_present_flag: bool,
    pub amp_enabled_flag: bool,
    pub sample_adaptive_offset_enabled_flag: bool,
    pub pcm_enabled_flag: bool,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: bool,
    pub short_term_ref_pic_sets: Vec<ShortTermRefPicSet>,
    pub long_term_ref_pics_present_flag: bool,
    pub num_long_term_ref_pics_sps: u8,
    pub long_term_ref_pics_sps: Option<LongTermRefPicsSps>,
    pub sps_temporal_mvp_enabled_flag: bool,
    pub strong_intra_smoothing_enabled_flag: bool,
    pub vui_parameters_present_flag: bool,
    pub vui_parameters: Option<VuiParameters>,
}

impl Sps {
    pub(crate) fn cropped_size(&self) -> (u32, u32) {
        if !self.conformance_window_flag {
            return (
                self.pic_width_in_luma_samples,
                self.pic_height_in_luma_samples,
            );
        }

        let (sub_width_c, sub_height_c) = match self.chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };

        (
            self.pic_width_in_luma_samples
                - sub_width_c * (self.conf_win_left_offset + self.conf_win_right_offset),
            self.pic_height_in_luma_samples
                - sub_height_c * (self.conf_win_top_offset + self.conf_win_bottom_offset),
        )
    }

    pub(crate) fn max_pic_order_cnt_lsb(&self) -> i32 {
        1 << (self.log2_max_pic_order_cnt_lsb_minus4 + 4)
    }

    pub(crate) fn ctb_size_y(&self) -> u32 {
        let min_cb_log2_size_y = self.log2_min_luma_coding_block_size_minus3 as u32 + 3;
        1 << (min_cb_log2_size_y + self.log2_diff_max_min_luma_coding_block_size as u32)
    }

    pub(crate) fn pic_size_in_ctbs_y(&self) -> u32 {
        let ctb = self.ctb_size_y();
        self.pic_width_in_luma_samples.div_ceil(ctb) * self.pic_height_in_luma_samples.div_ceil(ctb)
    }
}

#[derive(Debug, Clone)]
pub struct Pps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub sps_video_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: bool,
    pub output_flag_present_flag: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: bool,
    pub cabac_init_present_flag: bool,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: bool,
    pub transform_skip_enabled_flag: bool,
    pub cu_qp_delta_enabled_flag: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_flag: bool,
    pub transquant_bypass_enabled_flag: bool,
    pub tiles_enabled_flag: bool,
    pub entropy_coding_sync_enabled_flag: bool,
    pub uniform_spacing_flag: bool,
    pub loop_filter_across_tiles_enabled_flag: bool,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    pub pps_loop_filter_across_slices_enabled_flag: bool,
    pub deblocking_filter_control_present_flag: bool,
    pub deblocking_filter_override_enabled_flag: bool,
    pub pps_deblocking_filter_disabled_flag: bool,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub pps_scaling_list_data_present_flag: bool,
    pub lists_modification_present_flag: bool,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ShortTermRefPicSet {
    pub inter_ref_pic_set_prediction_flag: bool,
    pub delta_idx_minus1: u32,
    pub delta_rps_sign: bool,
    pub abs_delta_rps_minus1: u16,
    pub use_delta_flag: u16,
    pub used_by_curr_pic_flag: u16,
    pub used_by_curr_pic_s0_flag: u16,
    pub used_by_curr_pic_s1_flag: u16,
    pub num_negative_pics: u8,
    pub num_positive_pics: u8,
    pub delta_poc_s0_minus1: [u16; 16],
    pub delta_poc_s1_minus1: [u16; 16],
    pub delta_poc_s0: Vec<i32>,
    pub delta_poc_s1: Vec<i32>,
    pub used_by_curr_pic_s0: Vec<bool>,
    pub used_by_curr_pic_s1: Vec<bool>,
}

impl ShortTermRefPicSet {
    pub(crate) fn num_delta_pocs(&self) -> u8 {
        self.num_negative_pics + self.num_positive_pics
    }

    pub(crate) fn current_ref_delta_pocs(&self) -> impl Iterator<Item = (i32, bool)> + '_ {
        self.delta_poc_s0
            .iter()
            .copied()
            .zip(self.used_by_curr_pic_s0.iter().copied())
            .chain(
                self.delta_poc_s1
                    .iter()
                    .copied()
                    .zip(self.used_by_curr_pic_s1.iter().copied()),
            )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceType {
    B = 0,
    P = 1,
    I = 2,
}

#[derive(Debug, Clone)]
pub struct Slice {
    pub nal_header: NalHeader,
    pub first_slice_segment_in_pic_flag: bool,
    pub no_output_of_prior_pics_flag: bool,
    pub slice_pic_parameter_set_id: u8,
    pub slice_segment_address: u32,
    pub slice_type: SliceType,
    pub pic_output_flag: bool,
    pub slice_pic_order_cnt_lsb: u32,
    pub short_term_ref_pic_set_sps_flag: bool,
    pub short_term_ref_pic_set_idx: usize,
    pub short_term_ref_pic_set: ShortTermRefPicSet,
    pub num_bits_for_st_ref_pic_set_in_slice: u16,
    pub num_delta_pocs_of_ref_rps_idx: u8,
    /// VPS ID used by this slice's active SPS — copied here so downstream
    /// code never needs to dereference the parser's parameter set tables.
    pub vps_id: u8,
    pub sps_id: u8,
    pub pps_id: u8,
    /// Precomputed `1 << (log2_max_pic_order_cnt_lsb_minus4 + 4)` for POC
    /// derivation (H.265 spec 7.4.2.1).
    pub max_pic_order_cnt_lsb: i32,
    /// Original NAL unit bytes including the Annex-B start code prefix. Owned
    /// here so `put_picture` can move them into the per-frame bitstream buffer
    /// without an intermediate copy.
    pub nalu_bytes: Box<[u8]>,
    /// Length of the Annex-B start code at the head of `nalu_bytes`
    /// (3 for `0,0,1`, 4 for `0,0,0,1`).
    pub start_code_len: u8,
}

#[derive(Debug)]
pub enum ParsedNalu {
    Vps(Box<Vps>),
    Sps(Box<Sps>),
    Pps(Box<Pps>),
    Slice(Slice),
    Other(NalHeader),
}

/// H.265 Network Abstraction Layer Unit.
pub struct Nalu {
    pub parsed: ParsedNalu,
    pub pts: Option<u64>,
}

/// Group of H.265 NALUs representing one picture.
pub struct AccessUnit(pub Box<[Nalu]>);

#[derive(Default)]
pub struct H265Parser {
    nal_parser: NalParser,
    nalu_splitter: NALUSplitter,
    au_splitter: AUSplitter,
}

impl H265Parser {
    pub fn parse(
        &mut self,
        bytes: &[u8],
        pts: Option<u64>,
    ) -> Result<Vec<AccessUnit>, H265ParserError> {
        let nalus = self.nalu_splitter.push(bytes, pts);
        self.parse_nalus(nalus)
    }

    pub fn flush(&mut self) -> Result<Vec<AccessUnit>, H265ParserError> {
        let nalus = self.nalu_splitter.flush();
        let mut access_units = self.parse_nalus(nalus)?;
        if let Some(au) = self.au_splitter.flush() {
            access_units.push(au);
        }
        Ok(access_units)
    }

    fn parse_nalus(
        &mut self,
        nalus: Vec<(Vec<u8>, Option<u64>)>,
    ) -> Result<Vec<AccessUnit>, H265ParserError> {
        let mut access_units = Vec::new();
        for (nalu_bytes, pts) in nalus {
            let parsed = self.nal_parser.parse_nalu(nalu_bytes)?;
            let nalu = Nalu { parsed, pts };

            let Some(au) = self.au_splitter.put_nalu(nalu) else {
                continue;
            };
            access_units.push(au);
        }
        Ok(access_units)
    }
}

#[derive(Default)]
struct AUSplitter {
    buffered_nals: Vec<Nalu>,
}

impl AUSplitter {
    fn put_nalu(&mut self, nalu: Nalu) -> Option<AccessUnit> {
        let starts_new_picture = match &nalu.parsed {
            ParsedNalu::Slice(slice) => slice.first_slice_segment_in_pic_flag,
            ParsedNalu::Other(header) if header.nal_unit_type == NalUnitType::Aud => self
                .buffered_nals
                .iter()
                .any(|n| matches!(n.parsed, ParsedNalu::Slice(_))),
            _ => false,
        };

        let result = if starts_new_picture {
            self.take_until_last_slice()
        } else {
            None
        };

        self.buffered_nals.push(nalu);
        result
    }

    fn flush(&mut self) -> Option<AccessUnit> {
        self.take_until_last_slice()
    }

    fn take_until_last_slice(&mut self) -> Option<AccessUnit> {
        let i = self
            .buffered_nals
            .iter()
            .enumerate()
            .rev()
            .find(|(_, nalu)| matches!(nalu.parsed, ParsedNalu::Slice(_)))
            .map(|(i, _)| i);
        let au = match i {
            Some(i) => self.buffered_nals.drain(..=i).collect::<Vec<_>>(),
            None => Vec::new(),
        };
        (!au.is_empty()).then_some(AccessUnit(au.into_boxed_slice()))
    }
}

// Maximum parameter set counts per H.265 spec table 7-3 — also matches
// HEVC_MAX_*_COUNT in FFmpeg's libavcodec/hevc/hevc.h. The arrays act as
// direct ID-indexed slot tables (no hashing, no per-slice clones).
const MAX_VPS_COUNT: usize = 16;
const MAX_SPS_COUNT: usize = 16;
const MAX_PPS_COUNT: usize = 64;

struct NalParser {
    vps: [Option<Box<Vps>>; MAX_VPS_COUNT],
    sps: [Option<Box<Sps>>; MAX_SPS_COUNT],
    pps: [Option<Box<Pps>>; MAX_PPS_COUNT],
}

impl Default for NalParser {
    fn default() -> Self {
        Self {
            vps: [const { None }; MAX_VPS_COUNT],
            sps: [const { None }; MAX_SPS_COUNT],
            pps: [const { None }; MAX_PPS_COUNT],
        }
    }
}

impl NalParser {
    fn parse_nalu(&mut self, nalu_bytes: Vec<u8>) -> Result<ParsedNalu, H265ParserError> {
        let start_code_len = start_code_len(&nalu_bytes)
            .ok_or_else(|| H265ParserError::NalHeaderParseError("missing start code".into()))?;
        if nalu_bytes.len() < start_code_len + 2 {
            return Err(H265ParserError::NalHeaderParseError(
                "NALU is too short".into(),
            ));
        }

        let header = parse_nal_header(&nalu_bytes[start_code_len..start_code_len + 2])?;
        if header.nuh_layer_id != 0 {
            return Err(H265ParserError::Unsupported(
                "multilayer HEVC streams are not supported".into(),
            ));
        }

        let rbsp = ebsp_to_rbsp(&nalu_bytes[start_code_len + 2..]);
        let mut reader = BitReader::new(&rbsp);

        match header.nal_unit_type {
            NalUnitType::Vps => {
                let vps = parse_vps(&mut reader).map_err(H265ParserError::VpsParseError)?;
                let id = vps.vps_video_parameter_set_id as usize;
                let boxed = Box::new(vps);
                // Parser keeps its own copy for subsequent slice parsing; the
                // returned ParsedNalu carries an independent clone that flows
                // through to the vulkan_decoder's session map. Both owners are
                // long-lived, so an Arc would not help — one heap allocation
                // per VPS arrival (Tier 3) is the irreducible cost.
                self.vps
                    .get_mut(id)
                    .ok_or_else(|| {
                        H265ParserError::NalHeaderParseError(format!(
                            "vps_video_parameter_set_id {id} out of range"
                        ))
                    })?
                    .replace(boxed.clone());
                Ok(ParsedNalu::Vps(boxed))
            }
            NalUnitType::Sps => {
                let sps = parse_sps(&mut reader).map_err(H265ParserError::SpsParseError)?;
                validate_supported_sps(&sps)?;
                let id = sps.sps_seq_parameter_set_id as usize;
                let boxed = Box::new(sps);
                self.sps
                    .get_mut(id)
                    .ok_or_else(|| {
                        H265ParserError::NalHeaderParseError(format!(
                            "sps_seq_parameter_set_id {id} out of range"
                        ))
                    })?
                    .replace(boxed.clone());
                Ok(ParsedNalu::Sps(boxed))
            }
            NalUnitType::Pps => {
                let mut pps = parse_pps(&mut reader).map_err(H265ParserError::PpsParseError)?;
                if let Some(sps) = self
                    .sps
                    .get(pps.pps_seq_parameter_set_id as usize)
                    .and_then(|o| o.as_deref())
                {
                    pps.sps_video_parameter_set_id = sps.sps_video_parameter_set_id;
                }
                let id = pps.pps_pic_parameter_set_id as usize;
                let boxed = Box::new(pps);
                self.pps
                    .get_mut(id)
                    .ok_or_else(|| {
                        H265ParserError::NalHeaderParseError(format!(
                            "pps_pic_parameter_set_id {id} out of range"
                        ))
                    })?
                    .replace(boxed.clone());
                Ok(ParsedNalu::Pps(boxed))
            }
            nal_type if nal_type.is_vcl() => {
                let slice = parse_slice(
                    &mut reader,
                    header,
                    nalu_bytes,
                    start_code_len,
                    &self.sps,
                    &self.pps,
                )
                .map_err(H265ParserError::SliceParseError)?;
                Ok(ParsedNalu::Slice(slice))
            }
            _ => Ok(ParsedNalu::Other(header)),
        }
    }
}

fn start_code_len(nalu: &[u8]) -> Option<usize> {
    if nalu.starts_with(&[0, 0, 0, 1]) {
        Some(4)
    } else if nalu.starts_with(&[0, 0, 1]) {
        Some(3)
    } else {
        None
    }
}

fn parse_nal_header(bytes: &[u8]) -> Result<NalHeader, H265ParserError> {
    let forbidden_zero_bit = bytes[0] >> 7;
    if forbidden_zero_bit != 0 {
        return Err(H265ParserError::NalHeaderParseError(
            "forbidden_zero_bit is set".into(),
        ));
    }

    let nal_unit_type = (bytes[0] >> 1) & 0x3f;
    let nuh_layer_id = ((bytes[0] & 0x01) << 5) | (bytes[1] >> 3);
    let nuh_temporal_id_plus1 = bytes[1] & 0x07;
    if nuh_temporal_id_plus1 == 0 {
        return Err(H265ParserError::NalHeaderParseError(
            "nuh_temporal_id_plus1 is zero".into(),
        ));
    }

    Ok(NalHeader {
        nal_unit_type: NalUnitType::from_raw(nal_unit_type),
        nuh_layer_id,
        nuh_temporal_id_plus1,
    })
}

fn ebsp_to_rbsp(bytes: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(bytes.len());
    let mut zero_count = 0;
    for &byte in bytes {
        if zero_count >= 2 && byte == 0x03 {
            zero_count = 0;
            continue;
        }
        rbsp.push(byte);
        if byte == 0 {
            zero_count += 1;
        } else {
            zero_count = 0;
        }
    }
    rbsp
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn bits_read(&self) -> usize {
        self.bit_pos
    }

    fn read_bit(&mut self) -> Result<bool, String> {
        Ok(self.read_bits(1)? != 0)
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, String> {
        if n > 32 {
            return Err(format!("cannot read {n} bits into u32"));
        }
        if self.bit_pos + n > self.data.len() * 8 {
            return Err("unexpected end of RBSP".into());
        }

        let mut result = 0u32;
        for _ in 0..n {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
            result = (result << 1) | bit as u32;
            self.bit_pos += 1;
        }
        Ok(result)
    }

    fn skip_bits(&mut self, n: usize) -> Result<(), String> {
        if self.bit_pos + n > self.data.len() * 8 {
            return Err("unexpected end of RBSP".into());
        }
        self.bit_pos += n;
        Ok(())
    }

    fn read_ue(&mut self) -> Result<u32, String> {
        let mut leading_zero_bits = 0usize;
        while !self.read_bit()? {
            leading_zero_bits += 1;
            if leading_zero_bits > 31 {
                return Err("Exp-Golomb value is too large".into());
            }
        }

        if leading_zero_bits == 0 {
            return Ok(0);
        }

        let suffix = self.read_bits(leading_zero_bits)?;
        Ok((1u32 << leading_zero_bits) - 1 + suffix)
    }

    fn read_se(&mut self) -> Result<i32, String> {
        let code_num = self.read_ue()? as i32;
        let value = (code_num + 1) / 2;
        if code_num % 2 == 0 {
            Ok(-value)
        } else {
            Ok(value)
        }
    }
}

fn to_u8(value: u32, name: &str) -> Result<u8, String> {
    u8::try_from(value).map_err(|_| format!("{name}={value} does not fit in u8"))
}

fn to_u16(value: u32, name: &str) -> Result<u16, String> {
    u16::try_from(value).map_err(|_| format!("{name}={value} does not fit in u16"))
}

fn to_i8(value: i32, name: &str) -> Result<i8, String> {
    i8::try_from(value).map_err(|_| format!("{name}={value} does not fit in i8"))
}

fn parse_profile_tier_level(
    reader: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
) -> Result<ProfileTierLevel, String> {
    reader.skip_bits(2)?; // general_profile_space
    let general_tier_flag = reader.read_bit()?;
    let general_profile_idc = reader.read_bits(5)? as u8;
    reader.skip_bits(32)?; // general_profile_compatibility_flags
    let general_progressive_source_flag = reader.read_bit()?;
    let general_interlaced_source_flag = reader.read_bit()?;
    let general_non_packed_constraint_flag = reader.read_bit()?;
    let general_frame_only_constraint_flag = reader.read_bit()?;
    reader.skip_bits(44)?; // remaining general_constraint_indicator_flags
    let general_level_idc = reader.read_bits(8)? as u8;

    let mut sub_layer_profile_present_flag = [false; 7];
    let mut sub_layer_level_present_flag = [false; 7];
    for i in 0..max_sub_layers_minus1 as usize {
        sub_layer_profile_present_flag[i] = reader.read_bit()?;
        sub_layer_level_present_flag[i] = reader.read_bit()?;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            reader.skip_bits(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 as usize {
        if sub_layer_profile_present_flag[i] {
            reader.skip_bits(2 + 1 + 5 + 32 + 48)?;
        }
        if sub_layer_level_present_flag[i] {
            reader.skip_bits(8)?;
        }
    }

    Ok(ProfileTierLevel {
        general_tier_flag,
        general_profile_idc,
        general_level_idc,
        general_progressive_source_flag,
        general_interlaced_source_flag,
        general_non_packed_constraint_flag,
        general_frame_only_constraint_flag,
    })
}

fn parse_sub_layer_ordering(
    reader: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
    present_flag: bool,
) -> Result<DecPicBufMgr, String> {
    let mut mgr = DecPicBufMgr::default();
    let start = if present_flag {
        0
    } else {
        max_sub_layers_minus1 as usize
    };
    for i in start..=max_sub_layers_minus1 as usize {
        mgr.max_dec_pic_buffering_minus1[i] =
            to_u8(reader.read_ue()?, "max_dec_pic_buffering_minus1")?;
        mgr.max_num_reorder_pics[i] = to_u8(reader.read_ue()?, "max_num_reorder_pics")?;
        mgr.max_latency_increase_plus1[i] = to_u8(reader.read_ue()?, "max_latency_increase_plus1")?;
    }
    for i in (0..start).rev() {
        mgr.max_dec_pic_buffering_minus1[i] = mgr.max_dec_pic_buffering_minus1[start];
        mgr.max_num_reorder_pics[i] = mgr.max_num_reorder_pics[start];
        mgr.max_latency_increase_plus1[i] = mgr.max_latency_increase_plus1[start];
    }
    Ok(mgr)
}

fn parse_vps(reader: &mut BitReader<'_>) -> Result<Vps, String> {
    let vps_video_parameter_set_id = reader.read_bits(4)? as u8;
    reader.skip_bits(1)?; // vps_base_layer_internal_flag
    reader.skip_bits(1)?; // vps_base_layer_available_flag
    let vps_max_layers_minus1 = reader.read_bits(6)?;
    if vps_max_layers_minus1 != 0 {
        return Err("VPS with more than one layer is not supported".into());
    }
    let vps_max_sub_layers_minus1 = reader.read_bits(3)? as u8;
    let vps_temporal_id_nesting_flag = reader.read_bit()?;
    reader.skip_bits(16)?; // vps_reserved_0xffff_16bits
    let profile_tier_level = parse_profile_tier_level(reader, vps_max_sub_layers_minus1)?;
    let vps_sub_layer_ordering_info_present_flag = reader.read_bit()?;
    let dec_pic_buf_mgr = parse_sub_layer_ordering(
        reader,
        vps_max_sub_layers_minus1,
        vps_sub_layer_ordering_info_present_flag,
    )?;
    let vps_max_layer_id = reader.read_bits(6)?;
    let vps_num_layer_sets_minus1 = reader.read_ue()?;
    for _ in 1..=vps_num_layer_sets_minus1 {
        for _ in 0..=vps_max_layer_id {
            reader.skip_bits(1)?;
        }
    }

    let vps_timing_info_present_flag = reader.read_bit()?;
    let mut vps_num_units_in_tick = 0;
    let mut vps_time_scale = 0;
    let mut vps_poc_proportional_to_timing_flag = false;
    let mut vps_num_ticks_poc_diff_one_minus1 = 0;
    if vps_timing_info_present_flag {
        vps_num_units_in_tick = reader.read_bits(32)?;
        vps_time_scale = reader.read_bits(32)?;
        vps_poc_proportional_to_timing_flag = reader.read_bit()?;
        if vps_poc_proportional_to_timing_flag {
            vps_num_ticks_poc_diff_one_minus1 = reader.read_ue()?;
        }
        let vps_num_hrd_parameters = reader.read_ue()?;
        if vps_num_hrd_parameters != 0 {
            return Err("VPS HRD parameters are not supported".into());
        }
    }

    Ok(Vps {
        vps_video_parameter_set_id,
        vps_max_sub_layers_minus1,
        vps_temporal_id_nesting_flag,
        vps_sub_layer_ordering_info_present_flag,
        vps_timing_info_present_flag,
        vps_poc_proportional_to_timing_flag,
        vps_num_units_in_tick,
        vps_time_scale,
        vps_num_ticks_poc_diff_one_minus1,
        profile_tier_level,
        dec_pic_buf_mgr,
    })
}

fn parse_sps(reader: &mut BitReader<'_>) -> Result<Sps, String> {
    let sps_video_parameter_set_id = reader.read_bits(4)? as u8;
    let sps_max_sub_layers_minus1 = reader.read_bits(3)? as u8;
    let sps_temporal_id_nesting_flag = reader.read_bit()?;
    let profile_tier_level = parse_profile_tier_level(reader, sps_max_sub_layers_minus1)?;
    let sps_seq_parameter_set_id = to_u8(reader.read_ue()?, "sps_seq_parameter_set_id")?;
    let chroma_format_idc = to_u8(reader.read_ue()?, "chroma_format_idc")?;
    let separate_colour_plane_flag = if chroma_format_idc == 3 {
        reader.read_bit()?
    } else {
        false
    };
    let pic_width_in_luma_samples = reader.read_ue()?;
    let pic_height_in_luma_samples = reader.read_ue()?;
    let conformance_window_flag = reader.read_bit()?;
    let (conf_win_left_offset, conf_win_right_offset, conf_win_top_offset, conf_win_bottom_offset) =
        if conformance_window_flag {
            (
                reader.read_ue()?,
                reader.read_ue()?,
                reader.read_ue()?,
                reader.read_ue()?,
            )
        } else {
            (0, 0, 0, 0)
        };
    let bit_depth_luma_minus8 = to_u8(reader.read_ue()?, "bit_depth_luma_minus8")?;
    let bit_depth_chroma_minus8 = to_u8(reader.read_ue()?, "bit_depth_chroma_minus8")?;
    let log2_max_pic_order_cnt_lsb_minus4 =
        to_u8(reader.read_ue()?, "log2_max_pic_order_cnt_lsb_minus4")?;
    let sps_sub_layer_ordering_info_present_flag = reader.read_bit()?;
    let dec_pic_buf_mgr = parse_sub_layer_ordering(
        reader,
        sps_max_sub_layers_minus1,
        sps_sub_layer_ordering_info_present_flag,
    )?;
    let log2_min_luma_coding_block_size_minus3 =
        to_u8(reader.read_ue()?, "log2_min_luma_coding_block_size_minus3")?;
    let log2_diff_max_min_luma_coding_block_size = to_u8(
        reader.read_ue()?,
        "log2_diff_max_min_luma_coding_block_size",
    )?;
    let log2_min_luma_transform_block_size_minus2 = to_u8(
        reader.read_ue()?,
        "log2_min_luma_transform_block_size_minus2",
    )?;
    let log2_diff_max_min_luma_transform_block_size = to_u8(
        reader.read_ue()?,
        "log2_diff_max_min_luma_transform_block_size",
    )?;
    let max_transform_hierarchy_depth_inter =
        to_u8(reader.read_ue()?, "max_transform_hierarchy_depth_inter")?;
    let max_transform_hierarchy_depth_intra =
        to_u8(reader.read_ue()?, "max_transform_hierarchy_depth_intra")?;

    let scaling_list_enabled_flag = reader.read_bit()?;
    let mut sps_scaling_list_data_present_flag = false;
    if scaling_list_enabled_flag {
        sps_scaling_list_data_present_flag = reader.read_bit()?;
        if sps_scaling_list_data_present_flag {
            return Err("custom SPS scaling lists are not supported".into());
        }
    }

    let amp_enabled_flag = reader.read_bit()?;
    let sample_adaptive_offset_enabled_flag = reader.read_bit()?;
    let pcm_enabled_flag = reader.read_bit()?;
    let (
        pcm_sample_bit_depth_luma_minus1,
        pcm_sample_bit_depth_chroma_minus1,
        log2_min_pcm_luma_coding_block_size_minus3,
        log2_diff_max_min_pcm_luma_coding_block_size,
        pcm_loop_filter_disabled_flag,
    ) = if pcm_enabled_flag {
        (
            reader.read_bits(4)? as u8,
            reader.read_bits(4)? as u8,
            to_u8(
                reader.read_ue()?,
                "log2_min_pcm_luma_coding_block_size_minus3",
            )?,
            to_u8(
                reader.read_ue()?,
                "log2_diff_max_min_pcm_luma_coding_block_size",
            )?,
            reader.read_bit()?,
        )
    } else {
        (0, 0, 0, 0, false)
    };

    let num_short_term_ref_pic_sets = reader.read_ue()?;
    if num_short_term_ref_pic_sets > 64 {
        return Err(format!(
            "num_short_term_ref_pic_sets={num_short_term_ref_pic_sets} is too large"
        ));
    }
    let mut short_term_ref_pic_sets = Vec::with_capacity(num_short_term_ref_pic_sets as usize);
    for st_rps_idx in 0..num_short_term_ref_pic_sets as usize {
        let rps = parse_short_term_ref_pic_set(
            reader,
            st_rps_idx,
            num_short_term_ref_pic_sets as usize,
            &short_term_ref_pic_sets,
        )?;
        short_term_ref_pic_sets.push(rps);
    }

    let long_term_ref_pics_present_flag = reader.read_bit()?;
    let mut num_long_term_ref_pics_sps = 0;
    let mut long_term_ref_pics_sps = None;
    if long_term_ref_pics_present_flag {
        num_long_term_ref_pics_sps = to_u8(reader.read_ue()?, "num_long_term_ref_pics_sps")?;
        if num_long_term_ref_pics_sps > 32 {
            return Err("too many long-term SPS reference pictures".into());
        }
        let mut used_by_curr_pic_lt_sps_flag = 0u32;
        let mut lt_ref_pic_poc_lsb_sps = [0; 32];
        let bits = log2_max_pic_order_cnt_lsb_minus4 as usize + 4;
        for i in 0..num_long_term_ref_pics_sps as usize {
            lt_ref_pic_poc_lsb_sps[i] = reader.read_bits(bits)?;
            if reader.read_bit()? {
                used_by_curr_pic_lt_sps_flag |= 1 << i;
            }
        }
        long_term_ref_pics_sps = Some(LongTermRefPicsSps {
            used_by_curr_pic_lt_sps_flag,
            lt_ref_pic_poc_lsb_sps,
        });
    }
    let sps_temporal_mvp_enabled_flag = reader.read_bit()?;
    let strong_intra_smoothing_enabled_flag = reader.read_bit()?;
    let vui_parameters_present_flag = reader.read_bit()?;
    let vui_parameters = if vui_parameters_present_flag {
        Some(parse_vui_parameters(reader, sps_max_sub_layers_minus1)?)
    } else {
        None
    };

    if reader.read_bit().unwrap_or(false) {
        return Err("SPS extensions are not supported".into());
    }

    Ok(Sps {
        sps_video_parameter_set_id,
        sps_max_sub_layers_minus1,
        sps_temporal_id_nesting_flag,
        sps_seq_parameter_set_id,
        profile_tier_level,
        dec_pic_buf_mgr,
        chroma_format_idc,
        separate_colour_plane_flag,
        pic_width_in_luma_samples,
        pic_height_in_luma_samples,
        conformance_window_flag,
        conf_win_left_offset,
        conf_win_right_offset,
        conf_win_top_offset,
        conf_win_bottom_offset,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
        log2_max_pic_order_cnt_lsb_minus4,
        sps_sub_layer_ordering_info_present_flag,
        log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size,
        log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra,
        scaling_list_enabled_flag,
        sps_scaling_list_data_present_flag,
        amp_enabled_flag,
        sample_adaptive_offset_enabled_flag,
        pcm_enabled_flag,
        pcm_sample_bit_depth_luma_minus1,
        pcm_sample_bit_depth_chroma_minus1,
        log2_min_pcm_luma_coding_block_size_minus3,
        log2_diff_max_min_pcm_luma_coding_block_size,
        pcm_loop_filter_disabled_flag,
        short_term_ref_pic_sets,
        long_term_ref_pics_present_flag,
        num_long_term_ref_pics_sps,
        long_term_ref_pics_sps,
        sps_temporal_mvp_enabled_flag,
        strong_intra_smoothing_enabled_flag,
        vui_parameters_present_flag,
        vui_parameters,
    })
}

fn parse_pps(reader: &mut BitReader<'_>) -> Result<Pps, String> {
    let pps_pic_parameter_set_id = to_u8(reader.read_ue()?, "pps_pic_parameter_set_id")?;
    let pps_seq_parameter_set_id = to_u8(reader.read_ue()?, "pps_seq_parameter_set_id")?;
    let dependent_slice_segments_enabled_flag = reader.read_bit()?;
    let output_flag_present_flag = reader.read_bit()?;
    let num_extra_slice_header_bits = reader.read_bits(3)? as u8;
    let sign_data_hiding_enabled_flag = reader.read_bit()?;
    let cabac_init_present_flag = reader.read_bit()?;
    let num_ref_idx_l0_default_active_minus1 =
        to_u8(reader.read_ue()?, "num_ref_idx_l0_default_active_minus1")?;
    let num_ref_idx_l1_default_active_minus1 =
        to_u8(reader.read_ue()?, "num_ref_idx_l1_default_active_minus1")?;
    let init_qp_minus26 = to_i8(reader.read_se()?, "init_qp_minus26")?;
    let constrained_intra_pred_flag = reader.read_bit()?;
    let transform_skip_enabled_flag = reader.read_bit()?;
    let cu_qp_delta_enabled_flag = reader.read_bit()?;
    let diff_cu_qp_delta_depth = if cu_qp_delta_enabled_flag {
        to_u8(reader.read_ue()?, "diff_cu_qp_delta_depth")?
    } else {
        0
    };
    let pps_cb_qp_offset = to_i8(reader.read_se()?, "pps_cb_qp_offset")?;
    let pps_cr_qp_offset = to_i8(reader.read_se()?, "pps_cr_qp_offset")?;
    let pps_slice_chroma_qp_offsets_present_flag = reader.read_bit()?;
    let weighted_pred_flag = reader.read_bit()?;
    let weighted_bipred_flag = reader.read_bit()?;
    let transquant_bypass_enabled_flag = reader.read_bit()?;
    let tiles_enabled_flag = reader.read_bit()?;
    let entropy_coding_sync_enabled_flag = reader.read_bit()?;
    let mut uniform_spacing_flag = false;
    let mut loop_filter_across_tiles_enabled_flag = false;
    let mut num_tile_columns_minus1 = 0;
    let mut num_tile_rows_minus1 = 0;
    let mut column_width_minus1 = [0u16; 19];
    let mut row_height_minus1 = [0u16; 21];
    if tiles_enabled_flag {
        num_tile_columns_minus1 = to_u8(reader.read_ue()?, "num_tile_columns_minus1")?;
        num_tile_rows_minus1 = to_u8(reader.read_ue()?, "num_tile_rows_minus1")?;
        if num_tile_columns_minus1 as usize > column_width_minus1.len()
            || num_tile_rows_minus1 as usize > row_height_minus1.len()
        {
            return Err("too many tile columns or rows".into());
        }
        uniform_spacing_flag = reader.read_bit()?;
        if !uniform_spacing_flag {
            for item in column_width_minus1
                .iter_mut()
                .take(num_tile_columns_minus1 as usize)
            {
                *item = u16::try_from(reader.read_ue()?)
                    .map_err(|_| "column_width_minus1 does not fit in u16")?;
            }
            for item in row_height_minus1
                .iter_mut()
                .take(num_tile_rows_minus1 as usize)
            {
                *item = u16::try_from(reader.read_ue()?)
                    .map_err(|_| "row_height_minus1 does not fit in u16")?;
            }
        }
        loop_filter_across_tiles_enabled_flag = reader.read_bit()?;
    }
    let pps_loop_filter_across_slices_enabled_flag = reader.read_bit()?;
    let deblocking_filter_control_present_flag = reader.read_bit()?;
    let mut deblocking_filter_override_enabled_flag = false;
    let mut pps_deblocking_filter_disabled_flag = false;
    let mut pps_beta_offset_div2 = 0;
    let mut pps_tc_offset_div2 = 0;
    if deblocking_filter_control_present_flag {
        deblocking_filter_override_enabled_flag = reader.read_bit()?;
        pps_deblocking_filter_disabled_flag = reader.read_bit()?;
        if !pps_deblocking_filter_disabled_flag {
            pps_beta_offset_div2 = to_i8(reader.read_se()?, "pps_beta_offset_div2")?;
            pps_tc_offset_div2 = to_i8(reader.read_se()?, "pps_tc_offset_div2")?;
        }
    }
    let pps_scaling_list_data_present_flag = reader.read_bit()?;
    if pps_scaling_list_data_present_flag {
        return Err("custom PPS scaling lists are not supported".into());
    }
    let lists_modification_present_flag = reader.read_bit()?;
    let log2_parallel_merge_level_minus2 =
        to_u8(reader.read_ue()?, "log2_parallel_merge_level_minus2")?;
    let slice_segment_header_extension_present_flag = reader.read_bit()?;
    let pps_extension_present_flag = reader.read_bit()?;
    if pps_extension_present_flag {
        return Err("PPS extensions are not supported".into());
    }

    Ok(Pps {
        pps_pic_parameter_set_id,
        pps_seq_parameter_set_id,
        sps_video_parameter_set_id: 0,
        dependent_slice_segments_enabled_flag,
        output_flag_present_flag,
        num_extra_slice_header_bits,
        sign_data_hiding_enabled_flag,
        cabac_init_present_flag,
        num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1,
        init_qp_minus26,
        constrained_intra_pred_flag,
        transform_skip_enabled_flag,
        cu_qp_delta_enabled_flag,
        diff_cu_qp_delta_depth,
        pps_cb_qp_offset,
        pps_cr_qp_offset,
        pps_slice_chroma_qp_offsets_present_flag,
        weighted_pred_flag,
        weighted_bipred_flag,
        transquant_bypass_enabled_flag,
        tiles_enabled_flag,
        entropy_coding_sync_enabled_flag,
        uniform_spacing_flag,
        loop_filter_across_tiles_enabled_flag,
        num_tile_columns_minus1,
        num_tile_rows_minus1,
        column_width_minus1,
        row_height_minus1,
        pps_loop_filter_across_slices_enabled_flag,
        deblocking_filter_control_present_flag,
        deblocking_filter_override_enabled_flag,
        pps_deblocking_filter_disabled_flag,
        pps_beta_offset_div2,
        pps_tc_offset_div2,
        pps_scaling_list_data_present_flag,
        lists_modification_present_flag,
        log2_parallel_merge_level_minus2,
        slice_segment_header_extension_present_flag,
    })
}

fn parse_slice(
    reader: &mut BitReader<'_>,
    nal_header: NalHeader,
    nalu_bytes: Vec<u8>,
    start_code_len: usize,
    sps_map: &[Option<Box<Sps>>; MAX_SPS_COUNT],
    pps_map: &[Option<Box<Pps>>; MAX_PPS_COUNT],
) -> Result<Slice, String> {
    let first_slice_segment_in_pic_flag = reader.read_bit()?;
    let no_output_of_prior_pics_flag = if nal_header.nal_unit_type.is_irap() {
        reader.read_bit()?
    } else {
        false
    };
    let slice_pic_parameter_set_id = to_u8(reader.read_ue()?, "slice_pic_parameter_set_id")?;
    let pps: &Pps = pps_map
        .get(slice_pic_parameter_set_id as usize)
        .and_then(|o| o.as_deref())
        .ok_or_else(|| format!("unknown PPS id {slice_pic_parameter_set_id}"))?;
    let sps: &Sps = sps_map
        .get(pps.pps_seq_parameter_set_id as usize)
        .and_then(|o| o.as_deref())
        .ok_or_else(|| format!("unknown SPS id {}", pps.pps_seq_parameter_set_id))?;

    let mut dependent_slice_segment_flag = false;
    let mut slice_segment_address = 0;
    if !first_slice_segment_in_pic_flag {
        if pps.dependent_slice_segments_enabled_flag {
            dependent_slice_segment_flag = reader.read_bit()?;
        }
        let address_bits = ceil_log2(sps.pic_size_in_ctbs_y());
        slice_segment_address = reader.read_bits(address_bits)?;
    }
    if dependent_slice_segment_flag {
        return Err("dependent slice segments are not supported".into());
    }

    for _ in 0..pps.num_extra_slice_header_bits {
        reader.skip_bits(1)?;
    }
    let slice_type = match reader.read_ue()? {
        0 => SliceType::B,
        1 => SliceType::P,
        2 => SliceType::I,
        value => return Err(format!("invalid slice_type {value}")),
    };
    let pic_output_flag = if pps.output_flag_present_flag {
        reader.read_bit()?
    } else {
        true
    };
    if sps.separate_colour_plane_flag {
        return Err("separate_colour_plane_flag streams are not supported".into());
    }

    let mut slice_pic_order_cnt_lsb = 0;
    let mut short_term_ref_pic_set_sps_flag = false;
    let mut short_term_ref_pic_set_idx = 0;
    let mut short_term_ref_pic_set = ShortTermRefPicSet::default();
    let mut num_bits_for_st_ref_pic_set_in_slice = 0;
    // NumDeltaPocsOfRefRpsIdx in StdVideoDecodeH265PictureInfo is only meaningful
    // when the slice carries an inline short-term RPS that uses
    // inter_ref_pic_set_prediction_flag, and must equal NumDeltaPocs of the
    // referenced SPS-defined RPS (H.265 spec 7.4.8). Otherwise it is 0.
    let mut num_delta_pocs_of_ref_rps_idx = 0;
    if !nal_header.nal_unit_type.is_idr() {
        slice_pic_order_cnt_lsb =
            reader.read_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as usize + 4)?;
        short_term_ref_pic_set_sps_flag = reader.read_bit()?;
        if short_term_ref_pic_set_sps_flag {
            if !sps.short_term_ref_pic_sets.is_empty() {
                let bits = ceil_log2(sps.short_term_ref_pic_sets.len() as u32);
                short_term_ref_pic_set_idx = if bits > 0 {
                    reader.read_bits(bits)? as usize
                } else {
                    0
                };
            }
            short_term_ref_pic_set = sps
                .short_term_ref_pic_sets
                .get(short_term_ref_pic_set_idx)
                .cloned()
                .unwrap_or_default();
        } else {
            let before = reader.bits_read();
            short_term_ref_pic_set = parse_short_term_ref_pic_set(
                reader,
                sps.short_term_ref_pic_sets.len(),
                sps.short_term_ref_pic_sets.len(),
                &sps.short_term_ref_pic_sets,
            )?;
            num_bits_for_st_ref_pic_set_in_slice =
                u16::try_from(reader.bits_read() - before).unwrap_or(u16::MAX);
            if short_term_ref_pic_set.inter_ref_pic_set_prediction_flag {
                let st_rps_idx = sps.short_term_ref_pic_sets.len();
                let ref_rps_idx = st_rps_idx
                    .checked_sub(short_term_ref_pic_set.delta_idx_minus1 as usize + 1)
                    .ok_or_else(|| "invalid delta_idx_minus1 in slice RPS".to_string())?;
                let ref_rps = sps
                    .short_term_ref_pic_sets
                    .get(ref_rps_idx)
                    .ok_or_else(|| "slice RPS references a missing SPS RPS".to_string())?;
                num_delta_pocs_of_ref_rps_idx = ref_rps.num_delta_pocs();
            }
        }

        if sps.long_term_ref_pics_present_flag {
            return Err("long-term reference pictures are not supported".into());
        }
    }

    let max_pic_order_cnt_lsb = sps.max_pic_order_cnt_lsb();
    let vps_id = sps.sps_video_parameter_set_id;
    let sps_id = sps.sps_seq_parameter_set_id;
    let pps_id = pps.pps_pic_parameter_set_id;
    Ok(Slice {
        nal_header,
        first_slice_segment_in_pic_flag,
        no_output_of_prior_pics_flag,
        slice_pic_parameter_set_id,
        slice_segment_address,
        slice_type,
        pic_output_flag,
        slice_pic_order_cnt_lsb,
        short_term_ref_pic_set_sps_flag,
        short_term_ref_pic_set_idx,
        short_term_ref_pic_set,
        num_bits_for_st_ref_pic_set_in_slice,
        num_delta_pocs_of_ref_rps_idx,
        vps_id,
        sps_id,
        pps_id,
        max_pic_order_cnt_lsb,
        nalu_bytes: nalu_bytes.into_boxed_slice(),
        start_code_len: start_code_len as u8,
    })
}

fn parse_short_term_ref_pic_set(
    reader: &mut BitReader<'_>,
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
    previous_sets: &[ShortTermRefPicSet],
) -> Result<ShortTermRefPicSet, String> {
    let mut rps = ShortTermRefPicSet::default();
    if st_rps_idx != 0 {
        rps.inter_ref_pic_set_prediction_flag = reader.read_bit()?;
    }

    if rps.inter_ref_pic_set_prediction_flag {
        if st_rps_idx == num_short_term_ref_pic_sets {
            rps.delta_idx_minus1 = reader.read_ue()?;
        }
        rps.delta_rps_sign = reader.read_bit()?;
        rps.abs_delta_rps_minus1 =
            u16::try_from(reader.read_ue()?).map_err(|_| "abs_delta_rps_minus1 too large")?;
        let ref_rps_idx = st_rps_idx
            .checked_sub(rps.delta_idx_minus1 as usize + 1)
            .ok_or_else(|| "invalid delta_idx_minus1 in short-term RPS".to_string())?;
        let ref_rps = previous_sets
            .get(ref_rps_idx)
            .ok_or_else(|| "short-term RPS references a missing set".to_string())?;
        let ref_delta_pocs = ref_rps
            .delta_poc_s0
            .iter()
            .chain(ref_rps.delta_poc_s1.iter())
            .copied()
            .collect::<Vec<_>>();
        let delta_rps = (1 - 2 * rps.delta_rps_sign as i32) * (rps.abs_delta_rps_minus1 as i32 + 1);

        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        let mut used_s0 = Vec::new();
        let mut used_s1 = Vec::new();
        for (j, ref_delta_poc) in ref_delta_pocs
            .iter()
            .copied()
            .chain(std::iter::once(0))
            .enumerate()
        {
            let used_by_curr_pic_flag = reader.read_bit()?;
            if used_by_curr_pic_flag {
                rps.used_by_curr_pic_flag |= 1 << j;
            }
            let use_delta_flag = if used_by_curr_pic_flag {
                true
            } else {
                reader.read_bit()?
            };
            if use_delta_flag {
                rps.use_delta_flag |= 1 << j;
                let delta_poc = delta_rps + ref_delta_poc;
                if delta_poc < 0 {
                    s0.push(delta_poc);
                    used_s0.push(used_by_curr_pic_flag);
                } else if delta_poc > 0 {
                    s1.push(delta_poc);
                    used_s1.push(used_by_curr_pic_flag);
                }
            }
        }
        s0.sort_by(|a, b| b.cmp(a));
        s1.sort();
        fill_delta_arrays(&mut rps, s0, s1, used_s0, used_s1)?;
    } else {
        rps.num_negative_pics = to_u8(reader.read_ue()?, "num_negative_pics")?;
        rps.num_positive_pics = to_u8(reader.read_ue()?, "num_positive_pics")?;
        if rps.num_negative_pics > 16 || rps.num_positive_pics > 16 {
            return Err("too many short-term reference pictures".into());
        }
        let mut previous_delta_poc = 0i32;
        for i in 0..rps.num_negative_pics as usize {
            rps.delta_poc_s0_minus1[i] =
                u16::try_from(reader.read_ue()?).map_err(|_| "delta_poc_s0_minus1 too large")?;
            let delta_poc = previous_delta_poc - (rps.delta_poc_s0_minus1[i] as i32 + 1);
            rps.delta_poc_s0.push(delta_poc);
            let used = reader.read_bit()?;
            rps.used_by_curr_pic_s0.push(used);
            if used {
                rps.used_by_curr_pic_s0_flag |= 1 << i;
            }
            previous_delta_poc = delta_poc;
        }

        previous_delta_poc = 0;
        for i in 0..rps.num_positive_pics as usize {
            rps.delta_poc_s1_minus1[i] =
                u16::try_from(reader.read_ue()?).map_err(|_| "delta_poc_s1_minus1 too large")?;
            let delta_poc = previous_delta_poc + rps.delta_poc_s1_minus1[i] as i32 + 1;
            rps.delta_poc_s1.push(delta_poc);
            let used = reader.read_bit()?;
            rps.used_by_curr_pic_s1.push(used);
            if used {
                rps.used_by_curr_pic_s1_flag |= 1 << i;
            }
            previous_delta_poc = delta_poc;
        }
    }

    Ok(rps)
}

fn fill_delta_arrays(
    rps: &mut ShortTermRefPicSet,
    s0: Vec<i32>,
    s1: Vec<i32>,
    used_s0: Vec<bool>,
    used_s1: Vec<bool>,
) -> Result<(), String> {
    if s0.len() > 16 || s1.len() > 16 {
        return Err("too many predicted short-term reference pictures".into());
    }
    rps.num_negative_pics = s0.len() as u8;
    rps.num_positive_pics = s1.len() as u8;
    rps.delta_poc_s0 = s0;
    rps.delta_poc_s1 = s1;
    rps.used_by_curr_pic_s0 = used_s0;
    rps.used_by_curr_pic_s1 = used_s1;
    let mut prev = 0;
    for (i, &delta) in rps.delta_poc_s0.iter().enumerate() {
        rps.delta_poc_s0_minus1[i] = u16::try_from(prev - delta - 1)
            .map_err(|_| "predicted delta_poc_s0_minus1 out of range")?;
        if rps.used_by_curr_pic_s0.get(i).copied().unwrap_or(false) {
            rps.used_by_curr_pic_s0_flag |= 1 << i;
        }
        prev = delta;
    }
    prev = 0;
    for (i, &delta) in rps.delta_poc_s1.iter().enumerate() {
        rps.delta_poc_s1_minus1[i] = u16::try_from(delta - prev - 1)
            .map_err(|_| "predicted delta_poc_s1_minus1 out of range")?;
        if rps.used_by_curr_pic_s1.get(i).copied().unwrap_or(false) {
            rps.used_by_curr_pic_s1_flag |= 1 << i;
        }
        prev = delta;
    }
    Ok(())
}

fn parse_vui_parameters(
    reader: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
) -> Result<VuiParameters, String> {
    let aspect_ratio_info_present_flag = reader.read_bit()?;
    let mut aspect_ratio_idc = 0;
    let mut sar_width = 0;
    let mut sar_height = 0;
    if aspect_ratio_info_present_flag {
        aspect_ratio_idc = reader.read_bits(8)? as u8;
        if aspect_ratio_idc == 255 {
            sar_width = reader.read_bits(16)? as u16;
            sar_height = reader.read_bits(16)? as u16;
        }
    }
    let overscan_info_present_flag = reader.read_bit()?;
    let mut overscan_appropriate_flag = false;
    if overscan_info_present_flag {
        overscan_appropriate_flag = reader.read_bit()?;
    }
    let video_signal_type_present_flag = reader.read_bit()?;
    let mut video_format = 5;
    let mut video_full_range_flag = false;
    let mut colour_description_present_flag = false;
    let mut colour_primaries = 2;
    let mut transfer_characteristics = 2;
    let mut matrix_coeffs = 2;
    if video_signal_type_present_flag {
        video_format = reader.read_bits(3)? as u8;
        video_full_range_flag = reader.read_bit()?;
        colour_description_present_flag = reader.read_bit()?;
        if colour_description_present_flag {
            colour_primaries = reader.read_bits(8)? as u8;
            transfer_characteristics = reader.read_bits(8)? as u8;
            matrix_coeffs = reader.read_bits(8)? as u8;
        }
    }
    let chroma_loc_info_present_flag = reader.read_bit()?;
    let mut chroma_sample_loc_type_top_field = 0;
    let mut chroma_sample_loc_type_bottom_field = 0;
    if chroma_loc_info_present_flag {
        chroma_sample_loc_type_top_field =
            to_u8(reader.read_ue()?, "chroma_sample_loc_type_top_field")?;
        chroma_sample_loc_type_bottom_field =
            to_u8(reader.read_ue()?, "chroma_sample_loc_type_bottom_field")?;
    }
    let neutral_chroma_indication_flag = reader.read_bit()?;
    let field_seq_flag = reader.read_bit()?;
    let frame_field_info_present_flag = reader.read_bit()?;
    let default_display_window_flag = reader.read_bit()?;
    let mut def_disp_win_left_offset = 0;
    let mut def_disp_win_right_offset = 0;
    let mut def_disp_win_top_offset = 0;
    let mut def_disp_win_bottom_offset = 0;
    if default_display_window_flag {
        def_disp_win_left_offset = to_u16(reader.read_ue()?, "def_disp_win_left_offset")?;
        def_disp_win_right_offset = to_u16(reader.read_ue()?, "def_disp_win_right_offset")?;
        def_disp_win_top_offset = to_u16(reader.read_ue()?, "def_disp_win_top_offset")?;
        def_disp_win_bottom_offset = to_u16(reader.read_ue()?, "def_disp_win_bottom_offset")?;
    }
    let vui_timing_info_present_flag = reader.read_bit()?;
    let mut vui_num_units_in_tick = 0;
    let mut vui_time_scale = 0;
    let mut vui_poc_proportional_to_timing_flag = false;
    let mut vui_num_ticks_poc_diff_one_minus1 = 0;
    if vui_timing_info_present_flag {
        vui_num_units_in_tick = reader.read_bits(32)?;
        vui_time_scale = reader.read_bits(32)?;
        vui_poc_proportional_to_timing_flag = reader.read_bit()?;
        if vui_poc_proportional_to_timing_flag {
            vui_num_ticks_poc_diff_one_minus1 = reader.read_ue()?;
        }
        if reader.read_bit()? {
            return Err("VUI HRD parameters are not supported".into());
        }
    }
    let bitstream_restriction_flag = reader.read_bit()?;
    let mut min_spatial_segmentation_idc = 0;
    let mut max_bytes_per_pic_denom = 0;
    let mut max_bits_per_min_cu_denom = 0;
    let mut log2_max_mv_length_horizontal = 0;
    let mut log2_max_mv_length_vertical = 0;
    let mut tiles_fixed_structure_flag = false;
    let mut motion_vectors_over_pic_boundaries_flag = false;
    let mut restricted_ref_pic_lists_flag = false;
    if bitstream_restriction_flag {
        tiles_fixed_structure_flag = reader.read_bit()?;
        motion_vectors_over_pic_boundaries_flag = reader.read_bit()?;
        restricted_ref_pic_lists_flag = reader.read_bit()?;
        min_spatial_segmentation_idc = reader.read_ue()?;
        max_bytes_per_pic_denom = reader.read_ue()?;
        max_bits_per_min_cu_denom = reader.read_ue()?;
        log2_max_mv_length_horizontal = reader.read_ue()?;
        log2_max_mv_length_vertical = reader.read_ue()?;
    }
    let _ = max_sub_layers_minus1;
    Ok(VuiParameters {
        aspect_ratio_info_present_flag,
        aspect_ratio_idc,
        sar_width,
        sar_height,
        overscan_info_present_flag,
        overscan_appropriate_flag,
        video_signal_type_present_flag,
        video_format,
        video_full_range_flag,
        colour_description_present_flag,
        colour_primaries,
        transfer_characteristics,
        matrix_coeffs,
        chroma_loc_info_present_flag,
        chroma_sample_loc_type_top_field,
        chroma_sample_loc_type_bottom_field,
        neutral_chroma_indication_flag,
        field_seq_flag,
        frame_field_info_present_flag,
        default_display_window_flag,
        def_disp_win_left_offset,
        def_disp_win_right_offset,
        def_disp_win_top_offset,
        def_disp_win_bottom_offset,
        vui_timing_info_present_flag,
        vui_num_units_in_tick,
        vui_time_scale,
        vui_poc_proportional_to_timing_flag,
        vui_num_ticks_poc_diff_one_minus1,
        bitstream_restriction_flag,
        tiles_fixed_structure_flag,
        motion_vectors_over_pic_boundaries_flag,
        restricted_ref_pic_lists_flag,
        min_spatial_segmentation_idc,
        max_bytes_per_pic_denom,
        max_bits_per_min_cu_denom,
        log2_max_mv_length_horizontal,
        log2_max_mv_length_vertical,
    })
}

fn validate_supported_sps(sps: &Sps) -> Result<(), H265ParserError> {
    if sps.profile_tier_level.general_profile_idc != 1 {
        return Err(H265ParserError::Unsupported(format!(
            "only HEVC Main profile is supported, got profile_idc {}",
            sps.profile_tier_level.general_profile_idc
        )));
    }
    if sps.chroma_format_idc != 1 {
        return Err(H265ParserError::Unsupported(format!(
            "only 4:2:0 chroma is supported, got chroma_format_idc {}",
            sps.chroma_format_idc
        )));
    }
    if sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err(H265ParserError::Unsupported(
            "only 8-bit HEVC is supported".into(),
        ));
    }
    if sps
        .vui_parameters
        .as_ref()
        .map(|vui| vui.field_seq_flag)
        .unwrap_or(false)
    {
        return Err(H265ParserError::Unsupported(
            "interlaced HEVC streams are not supported".into(),
        ));
    }
    Ok(())
}

fn ceil_log2(value: u32) -> usize {
    if value <= 1 {
        0
    } else {
        (u32::BITS - (value - 1).leading_zeros()) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::BitReader;

    #[test]
    fn skip_bits_accepts_hevc_constraint_field_widths() {
        let data = [0xff; 12];
        let mut reader = BitReader::new(&data);

        reader.skip_bits(44).unwrap();
        assert_eq!(reader.bits_read(), 44);

        reader.skip_bits(44).unwrap();
        assert_eq!(reader.bits_read(), 88);
    }
}

use rustc_hash::FxHashSet;

use crate::{
    parameters::MissedFrameHandling,
    parser::{
        h265::{NalUnitType, ShortTermRefPicSet, Slice},
        h265_decoder_instructions::DecoderInstructionH265,
    },
};

#[derive(Debug, thiserror::Error)]
pub enum H265ReferenceManagementError {
    #[error("The H.265 bytestream is not spec compliant: {0}")]
    IncorrectData(String),

    #[error("Missing frame. Decoder is in a corrupted state. Waiting for IDR frame")]
    MissingFrame,

    #[error("Unsupported H.265 reference feature: {0}")]
    Unsupported(String),
}

#[derive(Debug, Default, Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ReferenceIdH265(pub(crate) usize);

#[derive(Debug, Clone, Copy)]
pub(crate) enum H265RefSetKind {
    StCurrBefore,
    StCurrAfter,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ReferencePictureInfoH265 {
    pub(crate) id: ReferenceIdH265,
    pub(crate) pic_order_cnt_val: i32,
    pub(crate) used_for_long_term_reference: bool,
    pub(crate) set_kind: H265RefSetKind,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PictureInfoH265 {
    pub(crate) pic_order_cnt_val: i32,
    pub(crate) used_for_long_term_reference: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct DecodeInformationH265 {
    pub(crate) reference_pictures: Vec<ReferencePictureInfoH265>,
    pub(crate) ref_pic_set_st_curr_before: [Option<ReferenceIdH265>; 8],
    pub(crate) ref_pic_set_st_curr_after: [Option<ReferenceIdH265>; 8],
    pub(crate) ref_pic_set_lt_curr: [Option<ReferenceIdH265>; 8],
    pub(crate) picture_info: PictureInfoH265,
    pub(crate) nal_unit_type: NalUnitType,
    pub(crate) slice_segment_offsets: Vec<u32>,
    pub(crate) bitstream: Vec<u8>,
    pub(crate) vps_id: u8,
    pub(crate) sps_id: u8,
    pub(crate) pps_id: u8,
    pub(crate) short_term_ref_pic_set_sps_flag: bool,
    pub(crate) num_bits_for_st_ref_pic_set_in_slice: u16,
    pub(crate) num_delta_pocs_of_ref_rps_idx: u8,
    pub(crate) pts: Option<u64>,
}

#[derive(Debug, Clone)]
struct ReferencePicture {
    id: ReferenceIdH265,
    pic_order_cnt_val: i32,
    used_for_long_term_reference: bool,
}

#[derive(Debug, Default)]
pub(crate) struct H265ReferenceContext {
    references: Vec<ReferencePicture>,
    next_reference_id: ReferenceIdH265,
    prev_pic_order_cnt_msb: i32,
    prev_pic_order_cnt_lsb: i32,
    detected_missed_frames: bool,
    missed_frame_handling: MissedFrameHandling,
}

impl H265ReferenceContext {
    pub(crate) fn new(missed_frame_handling: MissedFrameHandling) -> Self {
        Self {
            missed_frame_handling,
            ..Default::default()
        }
    }

    pub(crate) fn mark_missed_frames(&mut self) {
        self.detected_missed_frames = true;
    }

    fn next_reference_id(&mut self) -> ReferenceIdH265 {
        let result = self.next_reference_id;
        self.next_reference_id = ReferenceIdH265(result.0 + 1);
        result
    }

    fn reset(&mut self) {
        *self = Self {
            missed_frame_handling: self.missed_frame_handling,
            ..Default::default()
        };
    }

    pub(crate) fn put_picture(
        &mut self,
        slices: Vec<(Slice, Option<u64>)>,
    ) -> Result<Vec<DecoderInstructionH265>, H265ReferenceManagementError> {
        let (first_slice, pts) = slices
            .first()
            .map(|(slice, pts)| (slice, *pts))
            .ok_or_else(|| H265ReferenceManagementError::IncorrectData("empty AU".into()))?;

        let is_idr = first_slice.nal_header.nal_unit_type.is_idr();
        let is_reference = first_slice.nal_header.nal_unit_type.is_reference();
        let pic_order_cnt_val = self.decode_pic_order_cnt(first_slice)?;

        // Build the per-AU bitstream buffer: a 3-byte Annex-B start code
        // followed by each slice's NAL unit content (original start code
        // stripped). Per FFmpeg's reference Vulkan H.265 decoder,
        // pSliceSegmentOffsets[i] points at the start code byte.
        const START_CODE: [u8; 3] = [0, 0, 1];
        let bitstream_capacity: usize = slices
            .iter()
            .map(|(s, _)| START_CODE.len() + s.nalu_bytes.len() - s.start_code_len as usize)
            .sum();
        let mut bitstream = Vec::with_capacity(bitstream_capacity);
        let mut slice_segment_offsets: Vec<u32> = Vec::with_capacity(slices.len());
        for (slice, _) in &slices {
            let content = &slice.nalu_bytes[slice.start_code_len as usize..];
            if content.is_empty() {
                continue;
            }
            slice_segment_offsets.push(bitstream.len() as u32);
            bitstream.extend_from_slice(&START_CODE);
            bitstream.extend_from_slice(content);
        }

        let mut instructions = Vec::new();
        if is_idr {
            let dropped = self.references.drain(..).map(|p| p.id).collect::<Vec<_>>();
            if !dropped.is_empty() {
                instructions.push(DecoderInstructionH265::Drop {
                    reference_ids: dropped,
                });
            }
            self.reset();
        }

        let rps = &first_slice.short_term_ref_pic_set;
        let (reference_pictures, keep_pocs) =
            self.resolve_references(pic_order_cnt_val, rps, is_idr)?;

        let mut ref_pic_set_st_curr_before = [None; 8];
        let mut ref_pic_set_st_curr_after = [None; 8];
        let ref_pic_set_lt_curr = [None; 8];
        for reference in &reference_pictures {
            match reference.set_kind {
                H265RefSetKind::StCurrBefore => {
                    insert_ref(&mut ref_pic_set_st_curr_before, reference.id)?
                }
                H265RefSetKind::StCurrAfter => {
                    insert_ref(&mut ref_pic_set_st_curr_after, reference.id)?
                }
            }
        }

        if !is_idr {
            let mut dropped = Vec::new();
            self.references.retain(|reference| {
                let keep = keep_pocs.contains(&reference.pic_order_cnt_val);
                if !keep {
                    dropped.push(reference.id);
                }
                keep
            });
            if !dropped.is_empty() {
                instructions.push(DecoderInstructionH265::Drop {
                    reference_ids: dropped,
                });
            }
        }

        let reference_id = self.next_reference_id();
        if is_reference {
            self.references.push(ReferencePicture {
                id: reference_id,
                pic_order_cnt_val,
                used_for_long_term_reference: false,
            });
        }

        let decode_info = DecodeInformationH265 {
            reference_pictures,
            ref_pic_set_st_curr_before,
            ref_pic_set_st_curr_after,
            ref_pic_set_lt_curr,
            picture_info: PictureInfoH265 {
                pic_order_cnt_val,
                used_for_long_term_reference: false,
            },
            nal_unit_type: first_slice.nal_header.nal_unit_type,
            vps_id: first_slice.vps_id,
            sps_id: first_slice.sps_id,
            pps_id: first_slice.pps_id,
            short_term_ref_pic_set_sps_flag: first_slice.short_term_ref_pic_set_sps_flag,
            num_bits_for_st_ref_pic_set_in_slice: first_slice.num_bits_for_st_ref_pic_set_in_slice,
            num_delta_pocs_of_ref_rps_idx: first_slice.num_delta_pocs_of_ref_rps_idx,
            slice_segment_offsets,
            bitstream,
            pts,
        };

        instructions.push(if is_idr {
            DecoderInstructionH265::Idr {
                decode_info,
                reference_id,
            }
        } else {
            DecoderInstructionH265::Decode {
                decode_info,
                reference_id,
            }
        });

        if !is_reference {
            instructions.push(DecoderInstructionH265::Drop {
                reference_ids: vec![reference_id],
            });
        }

        Ok(instructions)
    }

    fn decode_pic_order_cnt(&mut self, slice: &Slice) -> Result<i32, H265ReferenceManagementError> {
        if slice.nal_header.nal_unit_type.is_idr() {
            self.prev_pic_order_cnt_msb = 0;
            self.prev_pic_order_cnt_lsb = 0;
            return Ok(0);
        }

        let max_pic_order_cnt_lsb = slice.max_pic_order_cnt_lsb;
        let pic_order_cnt_lsb = slice.slice_pic_order_cnt_lsb as i32;
        let pic_order_cnt_msb = if pic_order_cnt_lsb < self.prev_pic_order_cnt_lsb
            && self.prev_pic_order_cnt_lsb - pic_order_cnt_lsb >= max_pic_order_cnt_lsb / 2
        {
            self.prev_pic_order_cnt_msb + max_pic_order_cnt_lsb
        } else if pic_order_cnt_lsb > self.prev_pic_order_cnt_lsb
            && pic_order_cnt_lsb - self.prev_pic_order_cnt_lsb > max_pic_order_cnt_lsb / 2
        {
            self.prev_pic_order_cnt_msb - max_pic_order_cnt_lsb
        } else {
            self.prev_pic_order_cnt_msb
        };

        if slice.nal_header.nuh_temporal_id_plus1 == 1
            && !matches!(
                slice.nal_header.nal_unit_type,
                NalUnitType::RaslN | NalUnitType::RaslR | NalUnitType::RadlN | NalUnitType::RadlR
            )
        {
            self.prev_pic_order_cnt_msb = pic_order_cnt_msb;
            self.prev_pic_order_cnt_lsb = pic_order_cnt_lsb;
        }

        Ok(pic_order_cnt_msb + pic_order_cnt_lsb)
    }

    fn resolve_references(
        &self,
        current_poc: i32,
        rps: &ShortTermRefPicSet,
        is_idr: bool,
    ) -> Result<(Vec<ReferencePictureInfoH265>, FxHashSet<i32>), H265ReferenceManagementError> {
        if is_idr {
            return Ok((Vec::new(), FxHashSet::default()));
        }

        let mut references = Vec::new();
        let mut keep_pocs = FxHashSet::default();
        for (delta_poc, used_by_current) in rps.current_ref_delta_pocs() {
            let poc = current_poc + delta_poc;
            keep_pocs.insert(poc);
            if !used_by_current {
                continue;
            }
            let reference = self.references.iter().find(|reference| {
                !reference.used_for_long_term_reference && reference.pic_order_cnt_val == poc
            });

            let Some(reference) = reference else {
                if self.missed_frame_handling == MissedFrameHandling::Tolerant
                    || self.detected_missed_frames
                {
                    continue;
                }
                return Err(H265ReferenceManagementError::MissingFrame);
            };

            references.push(ReferencePictureInfoH265 {
                id: reference.id,
                pic_order_cnt_val: reference.pic_order_cnt_val,
                used_for_long_term_reference: false,
                set_kind: if delta_poc < 0 {
                    H265RefSetKind::StCurrBefore
                } else {
                    H265RefSetKind::StCurrAfter
                },
            });
        }
        Ok((references, keep_pocs))
    }
}

fn insert_ref(
    refs: &mut [Option<ReferenceIdH265>; 8],
    id: ReferenceIdH265,
) -> Result<(), H265ReferenceManagementError> {
    let Some(slot) = refs.iter_mut().find(|slot| slot.is_none()) else {
        return Err(H265ReferenceManagementError::Unsupported(
            "more than 8 references in one H.265 reference set".into(),
        ));
    };
    *slot = Some(id);
    Ok(())
}

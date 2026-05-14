use crate::parser::{
    h265::{AccessUnit, ParsedNalu, Pps, Sps, Vps},
    h265_reference_manager::{
        DecodeInformationH265, H265ReferenceContext, H265ReferenceManagementError, ReferenceIdH265,
    },
};

#[derive(Debug, Clone)]
pub(crate) enum DecoderInstructionH265 {
    Decode {
        decode_info: DecodeInformationH265,
        reference_id: ReferenceIdH265,
    },

    Idr {
        decode_info: DecodeInformationH265,
        reference_id: ReferenceIdH265,
    },

    Drop {
        reference_ids: Vec<ReferenceIdH265>,
    },

    Vps(Box<Vps>),

    Sps(Box<Sps>),

    Pps(Box<Pps>),
}

pub(crate) fn compile_to_decoder_instructions_h265(
    reference_ctx: &mut H265ReferenceContext,
    access_units: Vec<AccessUnit>,
) -> Result<Vec<DecoderInstructionH265>, H265ReferenceManagementError> {
    let mut instructions = Vec::new();
    for AccessUnit(nalus) in access_units {
        let mut slices = Vec::new();
        for nalu in nalus {
            match nalu.parsed {
                ParsedNalu::Vps(vps) => instructions.push(DecoderInstructionH265::Vps(vps)),
                ParsedNalu::Sps(sps) => instructions.push(DecoderInstructionH265::Sps(sps)),
                ParsedNalu::Pps(pps) => instructions.push(DecoderInstructionH265::Pps(pps)),
                ParsedNalu::Slice(slice) => slices.push((slice, nalu.pts)),
                ParsedNalu::Other(_) => {}
            }
        }

        if slices.is_empty() {
            continue;
        }

        let mut inst = reference_ctx.put_picture(slices)?;
        instructions.append(&mut inst);
    }

    Ok(instructions)
}

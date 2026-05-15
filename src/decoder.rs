//! Thin wrapper around `gpu_video`'s H.264 / H.265 wgpu texture decoders.
//! Output frames stay on the GPU as NV12 `wgpu::Texture`s.
//!
//! The player expects `extra_data` as avcC/hvcC codec configuration records
//! and frame payloads as length-prefixed (4-byte big-endian) NAL units.
//! gpu-video's parsers require Annex B start-code framing
//! (`0x00 0x00 0x00 0x01`), so this module converts both the out-of-band
//! codec parameters and each frame as bytes are fed to the decoder.

use std::sync::Arc;

use gpu_video::{
    EncodedInputChunk, VulkanDevice, WgpuOutputPoolConfig, WgpuOutputPoolStats,
    parameters::DecoderParameters,
};

use crate::payload::TexturePayload;

const ANNEX_B_START: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

/// Wrap a GPU texture into the cfg-aliased `TexturePayload`. The real
/// decoder is never instantiated in test / sim builds, so the stand-in
/// arm just synthesizes a placeholder.
#[cfg(not(any(test, feature = "vgs-sim")))]
fn to_payload(tex: gpu_video::WgpuDecodedTexture) -> TexturePayload {
    Arc::new(tex)
}

#[cfg(any(test, feature = "vgs-sim"))]
fn to_payload(_tex: gpu_video::WgpuDecodedTexture) -> TexturePayload {
    Arc::new(crate::payload::TestPayload {
        ts_ms: 0,
        seq: 0,
        source_gop_ms: 0,
    })
}

/// One decoded NV12 frame plus its PTS. The texture is wrapped in an
/// [`Arc`]-backed [`TexturePayload`] so the UI thread can clone it into
/// [`crate::source::FrameAt`] in `O(1)` and dedup blits by pointer
/// identity. Tests substitute a CPU-only stand-in via the cfg alias.
pub struct DecodedFrame {
    pub ts_ms: i64,
    pub texture: TexturePayload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
}

impl VideoCodec {
    /// Match WebCodecs RFC 6381 strings by fourcc prefix. Short aliases
    /// keep simulator traces readable and preserve old `"h264"` fixtures.
    pub fn from_codec_string(codec: &str) -> Option<Self> {
        if codec.eq_ignore_ascii_case("h264") || codec.eq_ignore_ascii_case("avc") {
            return Some(Self::H264);
        }
        if codec.eq_ignore_ascii_case("h265")
            || codec.eq_ignore_ascii_case("hevc")
            || codec.eq_ignore_ascii_case("hev")
        {
            return Some(Self::H265);
        }

        let prefix = codec.get(..4)?;
        if prefix.eq_ignore_ascii_case("avc1") || prefix.eq_ignore_ascii_case("avc3") {
            Some(Self::H264)
        } else if prefix.eq_ignore_ascii_case("hvc1") || prefix.eq_ignore_ascii_case("hev1") {
            Some(Self::H265)
        } else {
            None
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::H265 => "H.265",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderConfig {
    pub codec: VideoCodec,
    pub extra_data: Vec<u8>,
}

enum InnerDecoder {
    H264(gpu_video::WgpuPooledTexturesDecoder),
    H265(gpu_video::WgpuPooledTexturesDecoderH265),
}

pub struct VideoDecoder {
    codec: VideoCodec,
    inner: InnerDecoder,
    /// Annex-B-converted parameter sets prepended before the first frame.
    extra_data_pending: Option<Vec<u8>>,
    /// Reused per-decode scratch for length-prefixed → Annex-B conversion.
    /// Holds the parameter-set prelude on the first call (drained from
    /// `extra_data_pending`) so subsequent calls reuse the same allocation.
    scratch: Vec<u8>,
}

impl VideoDecoder {
    pub fn new(device: &Arc<VulkanDevice>, config: DecoderConfig) -> anyhow::Result<Self> {
        let inner = match config.codec {
            VideoCodec::H264 => InnerDecoder::H264(
                device
                    .create_wgpu_pooled_textures_decoder_h264(
                        DecoderParameters::default(),
                        WgpuOutputPoolConfig::default(),
                    )
                    .map_err(|err| {
                        anyhow::anyhow!("create_wgpu_pooled_textures_decoder_h264 failed: {err}")
                    })?,
            ),
            VideoCodec::H265 => InnerDecoder::H265(
                device
                    .create_wgpu_pooled_textures_decoder_h265(
                        DecoderParameters::default(),
                        WgpuOutputPoolConfig::default(),
                    )
                    .map_err(|err| {
                        anyhow::anyhow!("create_wgpu_pooled_textures_decoder_h265 failed: {err}")
                    })?,
            ),
        };
        let extra_data_pending = converted_extra_data(config.codec, &config.extra_data)?;
        Ok(Self {
            codec: config.codec,
            inner,
            extra_data_pending,
            scratch: Vec::with_capacity(64 * 1024),
        })
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Stash renewed codec parameters to be prepended to the next input
    /// packet. Used when the stream announces a new StreamDescription for an
    /// unchanged codec.
    pub fn set_extra_data(&mut self, extra_data: Vec<u8>) -> anyhow::Result<()> {
        self.extra_data_pending = converted_extra_data(self.codec, &extra_data)?;
        Ok(())
    }

    /// Feed one encoded frame (4-byte length-prefixed NAL units). Returns however
    /// many decoded frames came out (typically 0 or 1; B-frames may delay).
    pub fn decode(&mut self, ts_ms: i64, data: &[u8]) -> anyhow::Result<Vec<DecodedFrame>> {
        // The pts unit is opaque to gpu-video; we re-use it as our key to
        // recover ts_ms after frame reordering inside the decoder.
        let pts = ts_ms as u64;

        self.scratch.clear();
        if let Some(extra) = self.extra_data_pending.take() {
            self.scratch.extend_from_slice(&extra);
        }
        length_prefixed_to_annex_b(data, &mut self.scratch)?;

        let chunk = EncodedInputChunk {
            data: &self.scratch,
            pts: Some(pts),
        };
        let outputs = match &mut self.inner {
            InnerDecoder::H264(decoder) => decoder.decode(chunk),
            InnerDecoder::H265(decoder) => decoder.decode(chunk),
        }
        .map_err(|err| {
            anyhow::anyhow!(
                "{} decode failed: {err}",
                self.codec.label().to_ascii_lowercase()
            )
        })?;

        Ok(outputs
            .into_iter()
            .map(|frame| DecodedFrame {
                ts_ms: frame.metadata.pts.unwrap_or(pts) as i64,
                texture: to_payload(frame.data),
            })
            .collect())
    }

    /// Feed a contiguous run of encoded frames and return all decoder output
    /// released by the run. This keeps the state-machine cancellation point
    /// bounded by the caller's batch size while avoiding one runtime action per
    /// encoded access unit.
    pub fn decode_many<'a>(
        &mut self,
        frames: impl IntoIterator<Item = (i64, &'a [u8])>,
    ) -> anyhow::Result<Vec<DecodedFrame>> {
        let mut out = Vec::new();
        for (ts_ms, data) in frames {
            out.extend(self.decode(ts_ms, data)?);
        }
        Ok(out)
    }

    pub fn flush(&mut self) -> anyhow::Result<Vec<DecodedFrame>> {
        let outputs = match &mut self.inner {
            InnerDecoder::H264(decoder) => decoder.flush(),
            InnerDecoder::H265(decoder) => decoder.flush(),
        }
        .map_err(|err| {
            anyhow::anyhow!(
                "{} flush failed: {err}",
                self.codec.label().to_ascii_lowercase()
            )
        })?;
        Ok(outputs
            .into_iter()
            .map(|frame| DecodedFrame {
                ts_ms: frame.metadata.pts.unwrap_or(0) as i64,
                texture: to_payload(frame.data),
            })
            .collect())
    }

    pub fn output_pool_stats(&self) -> WgpuOutputPoolStats {
        match &self.inner {
            InnerDecoder::H264(decoder) => decoder.output_pool_stats(),
            InnerDecoder::H265(decoder) => decoder.output_pool_stats(),
        }
    }
}

fn converted_extra_data(codec: VideoCodec, extra_data: &[u8]) -> anyhow::Result<Option<Vec<u8>>> {
    if extra_data.is_empty() {
        return Ok(None);
    }
    let annex_b = match codec {
        VideoCodec::H264 => avcc_extra_to_annex_b(extra_data)?,
        VideoCodec::H265 => hvcc_extra_to_annex_b(extra_data)?,
    };
    Ok((!annex_b.is_empty()).then_some(annex_b))
}

/// Convert AVCC-style extra_data (`mpegts::h264::build_avcc_extra_data`
/// layout: `1, profile, constraint, level, 0xFF, 0xE1, sps_len[u16 BE],
/// sps_bytes, 1, pps_len[u16 BE], pps_bytes`) into the Annex B sequence
/// `00000001 sps 00000001 pps`. Returns an error if the buffer is too short
/// or the SPS/PPS counts don't match the expected layout.
fn avcc_extra_to_annex_b(avcc: &[u8]) -> anyhow::Result<Vec<u8>> {
    if avcc.len() < 7 {
        anyhow::bail!("AVCC extra_data too short: {} bytes", avcc.len());
    }
    let mut out = Vec::with_capacity(avcc.len() + 16);
    let mut pos = 5usize;

    let num_sps = (avcc[pos] & 0x1F) as usize;
    pos += 1;
    for _ in 0..num_sps {
        let (len, consumed) = read_u16_be(avcc, pos)?;
        pos += consumed;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("SPS length overflow"))?;
        if end > avcc.len() {
            anyhow::bail!("AVCC SPS runs past end of buffer");
        }
        out.extend_from_slice(&ANNEX_B_START);
        out.extend_from_slice(&avcc[pos..end]);
        pos = end;
    }

    if pos >= avcc.len() {
        anyhow::bail!("AVCC extra_data missing PPS count");
    }
    let num_pps = avcc[pos] as usize;
    pos += 1;
    for _ in 0..num_pps {
        let (len, consumed) = read_u16_be(avcc, pos)?;
        pos += consumed;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("PPS length overflow"))?;
        if end > avcc.len() {
            anyhow::bail!("AVCC PPS runs past end of buffer");
        }
        out.extend_from_slice(&ANNEX_B_START);
        out.extend_from_slice(&avcc[pos..end]);
        pos = end;
    }

    Ok(out)
}

/// Convert HEVCDecoderConfigurationRecord (`hvcC`) extra_data into Annex B
/// VPS/SPS/PPS NAL units. The record layout is:
/// byte 0 = configurationVersion, bytes 1..=21 = profile/tier/level/etc.,
/// byte 22 = numOfArrays, then arrays of `(nal_type, num_nalus, nal_len,
/// nal_bytes...)`.
fn hvcc_extra_to_annex_b(hvcc: &[u8]) -> anyhow::Result<Vec<u8>> {
    if hvcc.len() < 23 {
        anyhow::bail!("hvcC extra_data too short: {} bytes", hvcc.len());
    }
    if hvcc[0] != 1 {
        anyhow::bail!("unsupported hvcC configurationVersion {}", hvcc[0]);
    }

    let mut out = Vec::with_capacity(hvcc.len());
    let num_arrays = hvcc[22] as usize;
    let mut pos = 23usize;
    for array_idx in 0..num_arrays {
        if pos + 3 > hvcc.len() {
            anyhow::bail!("truncated hvcC array header at array {array_idx}");
        }
        let _nal_type = hvcc[pos] & 0x3f;
        pos += 1;
        let (num_nalus, consumed) = read_u16_be(hvcc, pos)?;
        pos += consumed;
        for nal_idx in 0..num_nalus {
            let (len, consumed) = read_u16_be(hvcc, pos)?;
            pos += consumed;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("hvcC NAL length overflow"))?;
            if end > hvcc.len() {
                anyhow::bail!("hvcC NAL {nal_idx} in array {array_idx} runs past end of buffer");
            }
            out.extend_from_slice(&ANNEX_B_START);
            out.extend_from_slice(&hvcc[pos..end]);
            pos = end;
        }
    }

    Ok(out)
}

/// Re-frame a sequence of 4-byte length-prefixed NAL units (AVCC) into Annex
/// B by replacing each length prefix with `0x00 0x00 0x00 0x01`. Appends to
/// `out`.
fn length_prefixed_to_annex_b(avcc: &[u8], out: &mut Vec<u8>) -> anyhow::Result<()> {
    let mut pos = 0usize;
    while pos < avcc.len() {
        if pos + 4 > avcc.len() {
            anyhow::bail!("truncated AVCC NAL length prefix at offset {pos}");
        }
        let len =
            u32::from_be_bytes([avcc[pos], avcc[pos + 1], avcc[pos + 2], avcc[pos + 3]]) as usize;
        pos += 4;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("AVCC NAL length overflow"))?;
        if end > avcc.len() {
            anyhow::bail!(
                "AVCC NAL of {len} bytes overruns buffer (have {} remaining)",
                avcc.len() - pos
            );
        }
        out.extend_from_slice(&ANNEX_B_START);
        out.extend_from_slice(&avcc[pos..end]);
        pos = end;
    }
    Ok(())
}

fn read_u16_be(buf: &[u8], pos: usize) -> anyhow::Result<(usize, usize)> {
    if pos + 2 > buf.len() {
        anyhow::bail!("truncated u16 at offset {pos}");
    }
    Ok((u16::from_be_bytes([buf[pos], buf[pos + 1]]) as usize, 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avcc_extra_round_trip() {
        // Build a fake AVCC: version=1, profile=0x42, constraint=0x00,
        // level=0x1f, lengthSizeMinusOne=0xFF, numSPS=0xE1 (=1).
        let sps: [u8; 4] = [0x67, 0x42, 0x00, 0x1f];
        let pps: [u8; 2] = [0x68, 0xce];
        let avcc = build_avcc(&sps, &pps);
        let annex = avcc_extra_to_annex_b(&avcc).unwrap();
        assert_eq!(
            annex,
            [
                0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1f, // SPS
                0, 0, 0, 1, 0x68, 0xce, // PPS
            ]
        );
    }

    #[test]
    fn hvcc_extra_round_trip() {
        let vps: [u8; 3] = [0x40, 0x01, 0x0c];
        let sps: [u8; 4] = [0x42, 0x01, 0x01, 0x60];
        let pps: [u8; 2] = [0x44, 0x01];
        let hvcc = build_hvcc(&vps, &sps, &pps);

        let annex = hvcc_extra_to_annex_b(&hvcc).unwrap();
        assert_eq!(
            annex,
            [
                0, 0, 0, 1, 0x40, 0x01, 0x0c, // VPS
                0, 0, 0, 1, 0x42, 0x01, 0x01, 0x60, // SPS
                0, 0, 0, 1, 0x44, 0x01, // PPS
            ]
        );
    }

    #[test]
    fn codec_string_prefixes_select_decoder() {
        assert_eq!(
            VideoCodec::from_codec_string("avc1.640028"),
            Some(VideoCodec::H264)
        );
        assert_eq!(
            VideoCodec::from_codec_string("avc3.640028"),
            Some(VideoCodec::H264)
        );
        assert_eq!(
            VideoCodec::from_codec_string("hvc1.1.6.L153.B0"),
            Some(VideoCodec::H265)
        );
        assert_eq!(
            VideoCodec::from_codec_string("hev1.1.6.L153.B0"),
            Some(VideoCodec::H265)
        );
        assert_eq!(
            VideoCodec::from_codec_string("h264"),
            Some(VideoCodec::H264)
        );
        assert_eq!(
            VideoCodec::from_codec_string("hevc"),
            Some(VideoCodec::H265)
        );
        assert_eq!(VideoCodec::from_codec_string("vp09.00.10.08"), None);
    }

    #[test]
    fn length_prefixed_round_trip() {
        let nal1: [u8; 3] = [0x65, 0xAA, 0xBB];
        let nal2: [u8; 2] = [0x41, 0xCC];
        let mut avcc = Vec::new();
        avcc.extend_from_slice(&(nal1.len() as u32).to_be_bytes());
        avcc.extend_from_slice(&nal1);
        avcc.extend_from_slice(&(nal2.len() as u32).to_be_bytes());
        avcc.extend_from_slice(&nal2);

        let mut out = Vec::new();
        length_prefixed_to_annex_b(&avcc, &mut out).unwrap();
        assert_eq!(
            out,
            [
                0, 0, 0, 1, 0x65, 0xAA, 0xBB, // nal1
                0, 0, 0, 1, 0x41, 0xCC, // nal2
            ]
        );
    }

    pub(crate) fn build_avcc(sps: &[u8], pps: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.push(1);
        v.push(sps.get(1).copied().unwrap_or(0));
        v.push(sps.get(2).copied().unwrap_or(0));
        v.push(sps.get(3).copied().unwrap_or(0));
        v.push(0xFF);
        v.push(0xE1);
        v.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        v.extend_from_slice(sps);
        v.push(1);
        v.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        v.extend_from_slice(pps);
        v
    }

    fn build_hvcc(vps: &[u8], sps: &[u8], pps: &[u8]) -> Vec<u8> {
        let mut v = vec![0u8; 23];
        v[0] = 1;
        v[22] = 3;
        append_hvcc_array(&mut v, 32, vps);
        append_hvcc_array(&mut v, 33, sps);
        append_hvcc_array(&mut v, 34, pps);
        v
    }

    fn append_hvcc_array(out: &mut Vec<u8>, nal_type: u8, nal: &[u8]) {
        out.push(0x80 | nal_type);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        out.extend_from_slice(nal);
    }
}

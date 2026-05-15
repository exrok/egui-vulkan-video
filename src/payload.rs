//! Texture payload carried by decoded frames.
//!
//! Production builds carry an `Arc<gpu_video::WgpuDecodedTexture>` so the UI can blit
//! without a CPU readback. Test builds substitute a lightweight stand-in
//! so the cache, planner, and state-machine code paths run without a GPU.
//! The switch is a single cfg-controlled type alias — every downstream
//! signature stays type-stable, no generics required.

#[cfg(not(any(test, feature = "vgs-sim")))]
pub type TexturePayload = std::sync::Arc<gpu_video::WgpuDecodedTexture>;

#[cfg(any(test, feature = "vgs-sim"))]
pub type TexturePayload = std::sync::Arc<TestPayload>;

#[cfg(any(test, feature = "vgs-sim"))]
#[derive(Debug)]
pub struct TestPayload {
    pub ts_ms: i64,
    pub seq: u64,
    pub source_gop_ms: i64,
}

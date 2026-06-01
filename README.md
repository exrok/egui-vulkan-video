# egui-vulkan-video

Experimental video playback for egui applications, backed by Vulkan Video.

This crate is aimed at data-science and analysis tools that need smooth video
scrubbing and playback while frames are streamed from a remote server

Decoded frames stay as pooled NV12 `wgpu::Texture`s. On adapters that expose
WGPU's `TEXTURE_FORMAT_NV12` feature, `Nv12Display` paints those planes directly
inside egui-wgpu's render pass and skips the older intermediate RGBA display
texture. The RGBA conversion path remains available as a lazy fallback.

## Performance App

`nv12-render-perf` is a separate workspace crate so the library does not depend
on `eframe`. It defaults to a first-playthrough workload: one decoder reads the
file forward once, each decoded frame is rendered once, and decoded frames are
dropped instead of cached for replay.

```sh
cargo run -p nv12-render-perf -- /tmp/test.mkv --workload play --decoder pooled
cargo run -p nv12-render-perf -- /tmp/test.mkv --workload play --decoder legacy
```

Use `--workload render` only for cached renderer stress tests; it reuses
predecoded textures. `--workload seek` is a cold decoder-reset stress test, not
normal playback.

## Status

This is an experiment. The API and transport expectations may change.

The crate is disabled on macOS. It targets platforms where the bundled
`gpu-video` crate can use Vulkan Video, currently Linux and Windows with
compatible GPU drivers.

## Device Selection

Playback requires Vulkan Video decode only; encode support is not required.
By default, bootstrap chooses the first physical device that satisfies decode,
wgpu, queue, and NV12-profile requirements.

Set `VGS_VULKAN_DEVICE` to force a device when the Vulkan loader enumerates an
integrated GPU first:

```sh
VGS_VULKAN_DEVICE=1 cargo run --release
VGS_VULKAN_DEVICE=name=NVIDIA cargo run --release
VGS_VULKAN_DEVICE=vendor=0x10de,device=0x2684 cargo run --release
```

Accepted selector keys are `index`, `vendor`, `device`, and `name`. A bare
integer is treated as `index`.

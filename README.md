# egui-vulkan-video

Experimental video playback for egui applications, backed by Vulkan Video.

This crate is aimed at data-science and analysis tools that need smooth video
scrubbing and playback while frames are streamed from a remote server

## Status

This is an experiment. The API and transport expectations may change.

The crate is disabled on macOS. It targets platforms where the bundled
`gpu-video` crate can use Vulkan Video, currently Linux and Windows with
compatible GPU drivers.

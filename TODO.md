# Common

- Controls to control ambient light and artificial "sky light"
  - Load khr_lights_punctual
- Load Cameras and multiple scenes from GLTF, have egui UI for switching scenes and cameras
- Load and play animations, including UI for playback control

## Raster rendering

Have support for both Forward+ and Differed rendering, and UI to switch between them

### Forward+ rendering

- Support for full PBR features

### Deferred rendering

- Support for full PBR features
- fallback to forward+ for translucent objects

## Ray Tracing

Mess with WGPU's experimental ray tracing APIS

- Start with just position buffers
- Find out how to implement materials and vertex parameters in hit test
- Whitted method
- Stochastic path tracing with ReStir

# Fluxion RHI

One way to draw, on whichever API the machine has: a C core with a C3 module
and a C# layer over it.

OpenGL 3.3 and OpenGL ES 3.0 on a context somebody else made, Direct3D 11 and
12 on Windows, Vulkan wherever a loader is, WebGL 2 in a browser, and a
backend that draws nothing for build servers and tests. A frame is a list of
commands checked once, by the core, and handed to the backend whole: the same
answer on every backend, and a list a backend can take for granted.

## Use

```c
fx_rhi_device_desc desc = {.backend = FX_RHI_D3D11}; /* or .gl = &hooks */
fx_rhi_device *device;
if (fx_rhi_device_open(&desc, &device)) return;

fx_rhi_surface_desc sd = {.native_window = (uintptr_t)hwnd};
fx_rhi_surface surface;
fx_rhi_create_surface(device, &sd, &surface);

for (;;) {
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_surface(surface);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_set_vertex_buffer(device, 0, quad, 0);
    fx_rhi_cmd_draw(device, 4, 1, 0);
    fx_rhi_cmd_end_pass(device);
    if (fx_rhi_submit(device)) puts(fx_rhi_device_diagnostics(device));
    fx_rhi_present(device, surface);
}
```

```csharp
using var device = Device.Open(Backend.D3D11);
var surface = device.CreateSurface(new SurfaceDesc { NativeWindow = hwnd });
var frame = new CommandList();
while (running)
{
    frame.Clear();
    frame.BeginPass(PassDesc.To(surface));
    frame.SetPipeline(pipeline);
    frame.SetVertexBuffer(0, quad);
    foreach (var sprite in sprites) frame.Draw(4, 1, sprite.First);
    frame.EndPass();
    device.Submit(frame);   // one call into the core for the whole frame
    device.Present(surface);
}
```

The C3 module (`import fluxion::rhi;`) is the same calls as methods on
`rhi::Device`, and a frame as an array of `rhi::Command` recorded at once.

`fx_rhi_record` takes many commands in one call, 48 bytes each: what the C#
`CommandList` hands over, so a frame of thousands of draws crosses from
managed code once. The `fx_rhi_cmd_*` calls are for a few.

Five decisions run through it:

**2D and 3D, the same calls.** Instanced quads, textures and samplers, alpha
blending and scissor rectangles for sprites, text and UI; depth passes,
shadow maps read through a comparing sampler, multisampled targets resolved
at the end of a pass, float targets, chains of levels drawn into a level at a
time, cube maps, volumes and arrays, and the card's own clock for a 3D
renderer. `fx_rhi_device_clip` says which clip space a projection is for, and
`fx_rhi_device_caps` what this device can do, before anything is tried.

**Handles, not pointers.** Every create gives back eight bytes with a
generation in them, and zero is none. A destroyed handle is
`FX_RHI_INVALID_HANDLE`, found before any backend is asked.

**Validation once, in the core.** A draw outside a pass, a vertex buffer
where an index buffer was wanted, a texture that cannot be drawn into: the
submit refuses it with `FX_RHI_INVALID_ARGUMENT` and
`fx_rhi_device_diagnostics` names the command - on every backend, `none`
among them.

**The origin is the top left.** Viewports, scissor rectangles and the pixels
`fx_rhi_read_texture` hands back count from the top left, as Direct3D, Vulkan
and every image file do; the OpenGL backends do the arithmetic.

**Nothing here opens a window.** A device is made from what somebody else
made: a `get_proc_address` and a `swap_buffers` for OpenGL, an `HWND` for
Direct3D (and Vulkan on Windows), the window's way to make a `VkSurfaceKHR`
(`fx_rhi_window_hooks`) for Vulkan elsewhere, the page's canvas for WebGL.
[Fluxion Platform](https://github.com/kisstp2006/fluxion-platform) provides
them, and GLFW and SDL the same.

A surface is shown in a `fx_rhi_present_mode`: `DISABLED` never waits for the
display, `ENABLED` waits for its refresh, `ADAPTIVE` waits but shows a late
frame at once, `MAILBOX` shows the newest frame at each refresh. A mode a
backend has not is shown as `ENABLED`.

## The shader contract

There is no cross-compiler here. A shader is source in each backend's own
language, all of them in one `fx_rhi_shader_desc`;
[Fluxion Shader](https://github.com/kisstp2006/fluxion-shader) writes them
from one source. What has to agree between them:

| | GLSL 330 and GLSL ES 300 | HLSL 5.0 | SPIR-V |
| --- | --- | --- | --- |
| Vertex attribute at `location = n` | `layout(location = n) in` | semantic `ATTRn` | `Location n` |
| Uniform buffer in slot `n` | block named in `uniform_blocks[n]`, `std140` | `register(bn)` | set 0, binding `n` |
| Texture in slot `n` | sampler named in `textures[n]` | `register(tn)` and `register(sn)` | set 1, binding `n`, combined |
| Fragment colour | `out vec4` | `SV_TARGET` | `Location 0` |

Sixteen texture slots on every backend, and at least eight uniform buffer
slots: twelve on Vulkan and Direct3D 12, fourteen on Direct3D 11. A part of a
uniform buffer (`fx_rhi_cmd_set_uniform_buffer` with an offset and a size) is
at most 65536 bytes, from an offset that is a multiple of
`limits.uniform_offset_alignment`.

Direct3D compiles HLSL at run time with `d3dcompiler_47.dll`, which is slow.
`fx_rhi_device_desc.shader_cache` keeps each stage's bytecode under a SHA-256
of its source and target and takes it from there the next time, without
loading the compiler; Direct3D 11 and 12 read each other's. Vulkan keeps its
pipeline cache itself.

## The backends

| Backend | Where | Needs | How it presents |
| --- | --- | --- | --- |
| `GL` / `GLES` | Anywhere with OpenGL 3.3 core / ES 3.0 | `fx_rhi_device_desc.gl`: a context, current on this thread | The hooks' `swap_buffers`; a second window through `fx_rhi_window_hooks.gl` |
| `D3D11` | Windows | Nothing; `d3d11.dll` is found at run time | A flip-model swap chain on the `HWND` |
| `D3D12` | Windows | Nothing; `d3d12.dll` and `d3dcompiler_47.dll` are found at run time | A flip-model swap chain on the `HWND` |
| `VULKAN` | Windows, Linux, Android | A loader, and a Vulkan 1.3 device or a 1.2 one with `VK_KHR_dynamic_rendering` | A swapchain on the `HWND`, the surface the window hooks make, or the caller's `vulkan_surface` |
| `WEBGL` | A browser, from a `wasm32` build | Nothing; the page made the context | Returning from the frame callback |
| `NONE` | Everywhere | Nothing | Nothing |

`AUTO` takes OpenGL when hooks are given, Direct3D 11 on Windows otherwise and
WebGL on the web. `fx_rhi_available` lists what this build can open, and
`fx_rhi_device_open_with` opens a backend the program brings itself
(`fluxion_rhi_backend.h`).

Direct3D 12 and Vulkan record into a real command list, up to four frames on
their way, and never wait on a submit. A buffer written while the GPU may read
it is written into another copy, so `fx_rhi_update_buffer` means what it means
on Direct3D 11; static geometry is copied into the card's own memory, and a
"static" buffer rewritten again and again moves where the CPU writes it.
Vulkan has eight colour attachments, cubes, volumes and arrays, blits chains
of levels, and turns the Khronos validation layer on with `debug` when one is
installed. Its clip space is Direct3D's (a negative viewport height).

**The card's clock.** `fx_rhi_cmd_timestamp(mark)` keeps the time the GPU gets
there, and `fx_rhi_device_timings` gives back the newest finished frame's
marks in nanoseconds, never waiting. Vulkan, Direct3D 11 and 12 and OpenGL
have it; WebGL does not, and `FX_RHI_FEATURE_TIMESTAMPS` says which.

## Speed

Against the Zig library this replaced, on Windows with a GTX 1660 Ti, the
median of three runs taken in turn with the Zig one (`zig build bench`, a
6-core laptop). "Submitted" is the CPU's side alone, "finished" waits for the
GPU by reading the target back:

| Case | Zig | C | |
| --- | --- | --- | --- |
| 2000 draws recorded | 7.6 µs | 7.7 µs | memory's time: 96 KiB written |
| `none`: 2000 draws with state changes, submitted | 166 µs | 53 µs | 3.2× |
| Direct3D 11: 2000 draws, finished | 352 µs | 239 µs | 32% less |
| Direct3D 11: 2000 draws with state changes, submitted | 767 µs | 714 µs | 7% less |
| Direct3D 11: a 4 MiB dynamic buffer written | 15.1 ms | 15.5 ms | the driver's time |
| Direct3D 11: a 1024² texture written | 1.83 ms | 1.84 ms | the driver's time |
| Direct3D 12: 2000 draws, finished | 1.53 ms | 0.37 ms | 4.2× |
| Direct3D 12: a 64² target read back | 1054 µs | 204 µs | 5.2× |
| Direct3D 12: a 1024² texture written, finished | 3.87 ms | 1.88 ms | half |
| Vulkan: 2000 draws, submitted | 159 µs | 178 µs | within the runs' spread (148-174 against 153-183) |
| Vulkan: 2000 draws, finished | 974 µs | 385 µs | 2.5× |
| Vulkan: 2000 draws with state changes, finished | 5.23 ms | 3.39 ms | 35% less |
| Vulkan: a 64² target read back | 734 µs | 150 µs | 4.9× |
| Vulkan: a 4 MiB static buffer written | 2.46 ms | 1.24 ms | half |
| Vulkan: a 4 MiB dynamic buffer written | 1.21 ms | 1.25 ms | memcpy's time |
| OpenGL: 2000 draws, finished | 584 µs | 501 µs | 14% less |
| OpenGL: 2000 draws with state changes, finished | 8.64 ms | 7.62 ms | 12% less |
| OpenGL: 2000 draws with state changes, submitted | 0.44 ms | 6.97 ms | the driver's queue: either one takes 0.4 or 7 ms from run to run |
| OpenGL: a 1024² texture written | 656 µs | 585 µs | 11% less |
| OpenGL ES: 2000 draws with state changes, submitted | 600 µs | 379 µs | 37% less (nine runs) |
| OpenGL ES: a 4 MiB dynamic buffer written | 1.8 ms | 1.5 ms | 14% less |
| OpenGL ES: a 64² target read back | 120 µs | 134 µs | within this machine's spread: alone 61 against 58 µs, and two builds of the same C differ as much |
| Direct3D 11: a 960×540 window, 17 sprites, presented without vsync | 0.203 ms | 0.205 ms | even (the median frame, seven runs) |
| Direct3D 12: the same | 0.362 ms | 0.361 ms | even |

A frame is recorded in place, by calls the header inlines, and handed over in
one call from C3 and C#; Direct3D 12 and Vulkan record uploads into an arena
of the frame they belong to and readbacks into a buffer kept for the next
one; OpenGL pipelines with the same vertex layout share one vertex array. A
copy into memory the GPU reads, and the driver's own work behind a map, take
what they take on both.

## Layout

| Folder | What is in it |
| --- | --- |
| `Code/RendererRHI/` | The C headers (`fluxion_rhi.h`, and `fluxion_rhi_backend.h` for a backend of one's own), the C3 module (`C3/`) and the C# layer (`Managed/Fluxion.Rhi/`). |
| `Code/RendererRHI/Implementation/` | The core (the device, handles, recording, validation, readback and timing), the backend that draws nothing (`Null/`), and each API's part: `GLCommon/` (what OpenGL and WebGL share), `GL/`, `WebGL/`, `D3DCommon/` (what Direct3D 11 and 12 share), `D3D11/`, `D3D12/` and `Vulkan/`. |
| `UnitTests/RendererTest/RHI/` | The C tests (on `none`, against scripted drivers, and on this machine's GPU), the C3 and the C# tests. |
| `Tools/Bench/`, `Tools/Common/` | The benchmark, and the hidden OpenGL (or ES) window it and the GPU tests draw on. |
| `Data/Base/Shaders/` | The shaders the code embeds: Direct3D 12's mipmaps and the benchmark's. |

## Build

```bash
zig build test                    # the C API on none, the GL and WebGL rules, Direct3D on WARP
zig build test-gpu                # every backend this machine has, on its GPU
zig build native                  # fluxion_rhi (shared) and fluxion_rhi_static
zig build native -Dtarget=wasm32-freestanding
zig build test-c3 -Dc3c=<c3c>     # the C3 module
zig build test-managed            # the C# layer (.NET 10)
zig build bench [-- --out rhi.json]
```

Nothing a system may not have is linked: OpenGL's commands, `d3d11.dll`,
`d3d12.dll`, the shader compiler and the Vulkan loader are opened at run time
through [Fluxion Dyn](https://github.com/kisstp2006/fluxion-dyn), and a missing
one is a backend that does not open.

The Zig API (`src/`) was replaced by this C core on 2026-12-07; a Zig program
uses the C header (`@cImport` or `addTranslateC`). Versions up to 0.2 are the
Zig library.

## Licence

Boost Software License 1.0. See [LICENSE](LICENSE).

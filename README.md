# Fluxion RHI

One way to draw, on whichever API the machine has. For Zig 0.17.

| Module | What it is |
| --- | --- |
| `Device` | One backend, the resources made on it, and the frame being recorded. Handles in, validated command lists out. |
| `types` | Everything a program says to a device - formats, descriptions, states, passes - as plain values that know no backend. |
| `commands` | A frame written down before it is drawn: a `CommandList` the backend walks once at `submit`. |
| `backend` | What a backend has to answer to: one vtable. The seam a new one is written against. |
| `backend/gl` | OpenGL 3.3 core or OpenGL ES 3.0, on a context somebody else made, through [Fluxion GL](https://github.com/kisstp2006/fluxion-gl). |
| `backend/d3d11` | Direct3D 11 at feature level 11.0, through [Fluxion D3D](https://github.com/kisstp2006/fluxion-d3d). Windows only. |
| `backend/d3d12` | Direct3D 12 at feature level 11.0, through Fluxion D3D. Windows only. Pictures and volumes; no cubes or arrays yet. |
| `backend/vulkan` | Vulkan 1.0 with `VK_KHR_maintenance1`, through [Fluxion Vulkan](https://github.com/kisstp2006/fluxion-vulkan). Pictures and volumes; no cubes or arrays yet. |
| `backend/webgl` | WebGL 2 in a browser, through [Fluxion WebGL](https://github.com/kisstp2006/fluxion-webgl): pictures, cubes, volumes and arrays. A `wasm32` build only. |
| `backend/none` | Accepts everything, draws nothing. For build servers, headless programs and tests. |

```zig
const rhi = @import("fluxion_rhi");

var device = try rhi.Device.init(gpa, .{ .gl = window.hooks() });   // or .{} for Direct3D
defer device.deinit();

const surface = try device.createSurface(.{ .native_window = hwnd });
const shader = try device.createShader(.{
    .glsl = .{ .vertex = glsl_vs, .fragment = glsl_fs },
    .glsl_es = .{ .vertex = essl_vs, .fragment = essl_fs },
    .hlsl = .{ .vertex = hlsl_vs, .fragment = hlsl_ps },
});
const pipeline = try device.createPipeline(.{
    .shader = shader,
    .attributes = &.{
        .{ .location = 0, .format = .float2, .offset = 0, .buffer = 0 },
        .{ .location = 1, .format = .float4, .offset = 0, .buffer = 1 },
    },
    .buffers = &.{ .{ .stride = 8 }, .{ .stride = 16, .step = .instance } },
    .topology = .triangle_strip,
    .blend = .alpha,
    .uniform_blocks = &.{"Frame"},
    .textures = &.{"atlas"},
});

const cmd = device.begin();
try cmd.beginPass(.{ .color = .{ .target = .{ .surface = surface }, .clear_color = .{ 0, 0, 0, 1 } } });
try cmd.setPipeline(pipeline);
try cmd.setVertexBuffer(0, quad, 0);
try cmd.setVertexBuffer(1, instances, 0);
try cmd.setUniformBuffer(0, frame);
try cmd.setTexture(0, atlas, sampler);
try cmd.draw(.{ .vertex_count = 4, .instance_count = sprite_count });
try cmd.endPass();
try device.submit();
try device.present(surface);
```

Five decisions run through it:

**2D and 3D, the same calls.** Sprites, text, UI and tilemaps want instanced
quads, textures and samplers, alpha blending and scissor rectangles; a 3D
renderer wants depth passes, shadow maps sampled through a comparing
sampler, multisampled targets resolved at the end of a pass, float targets,
chains of levels drawn into a level at a time, cube maps, volumes drawn into
a slice at a time, and the card's own clock to see where a frame goes. All of
it is here, on every backend that can do it, and Fluxion's 3D renderer is
built on nothing else. `Device.clip` answers which clip space a projection
is for, and `caps` what this device can do, before anything is tried.

**Handles, not pointers.** Every `create` returns eight bytes with a
generation in them, from [Fluxion Id](https://github.com/kisstp2006/fluxion-id).
A destroyed handle is `error.InvalidHandle`, from `Device` and before any
backend sees it.

**Validation once, in `Device`.** A draw outside a pass, a vertex buffer bound
where an index buffer was wanted, a texture that cannot be rendered to:
`submit` refuses these with `error.InvalidArgument` and `diagnostics` names
the command. A backend can assume a list that makes sense, and a program gets
the same answer on every backend - including `none`, on a machine with no GPU.

**The origin is the top left.** Viewports, scissor rectangles and the pixels
`readTexture` hands back all count from the top left, the way Direct3D,
Vulkan, Metal and every image file do. OpenGL counts from the bottom left,
and its backend does the arithmetic. The tests draw the same triangle on
both and read the same pixels back.

**Nothing here opens a window.** A device is made from what somebody else
made: a `getProcAddress` and a `swapBuffers` for OpenGL, an `HWND` for
Direct3D, the window's way to make a `VkSurfaceKHR` for Vulkan
(`SurfaceDesc.window`), the page's canvas for WebGL. [Fluxion Platform](https://github.com/kisstp2006/fluxion-platform)
provides all but the last, and GLFW and SDL the same; the page and
[Fluxion WebGL](https://github.com/kisstp2006/fluxion-webgl)'s glue provide
the canvas. The library depends on none of them for that. A program that
describes its window once - its handle and its hooks - opens a surface with
the same `SurfaceDesc` on every backend.

**A surface is shown in a `PresentMode`**: `disabled` never waits for the
display, `enabled` waits for its refresh and never tears, `adaptive` waits but
shows a late frame at once, `mailbox` shows the newest frame at each refresh
without the program waiting. Vulkan has all four. Direct3D's flip model shows
`mailbox` whole, the compositor keeping it from tearing, and `disabled` with
tearing allowed where the system allows it (Windows 10 and later): a frame
goes up at once, and tears where nothing composites the window - fullscreen,
or a borderless window over the whole screen. OpenGL has `adaptive` where the
driver has late swaps. A mode a backend has not is shown as `enabled`.
`setPresentMode` changes it from the next `present`.

**One program for every backend.** The same calls, the same shader handed
over in every language it is written in (Fluxion Shader writes them all from
one source), the same picture: the origin at the top left everywhere, a
texture drawn into sampled with the coordinates of one uploaded - except on
OpenGL and WebGL, which `Features.render_target_origin_bottom_left` says -
and clip space as `Device.clip()` says. Nothing above the library asks which
backend it is on.

Nothing here allocates except through the allocator handed to `Device.init`.

## Install

```bash
zig fetch --save git+https://github.com/kisstp2006/fluxion-rhi
```

Or, for a checkout next to your project, add to `build.zig.zon`:

```zig
.dependencies = .{
    .fluxion_rhi = .{ .path = "../fluxion-rhi" },
},
```

Either way, wire it up in `build.zig`:

```zig
const fluxion = b.dependency("fluxion_rhi", .{
    .target = target,
    .optimize = optimize,
});
exe_mod.addImport("fluxion_rhi", fluxion.module("fluxion_rhi"));
```

Five dependencies come with it, fetched the same way and needing nothing from
you: [Fluxion GL](https://github.com/kisstp2006/fluxion-gl),
[Fluxion D3D](https://github.com/kisstp2006/fluxion-d3d) and
[Fluxion WebGL](https://github.com/kisstp2006/fluxion-webgl) are the three
backends' entry points, [Fluxion Math](https://github.com/kisstp2006/fluxion-math)
is where `Clip` comes from, and [Fluxion Id](https://github.com/kisstp2006/fluxion-id)
is the handles. Each backend's library is imported on every target and
analysed only where that backend can run - Fluxion D3D on Windows, Fluxion GL
off the web, Fluxion WebGL on it - so a Linux build never sees Direct3D and a
browser build never sees a driver to load. Fluxion WebGL is the exception
that proves it: off wasm it is a stub, and the WebGL backend's tests run
against that stub on any machine.

Nothing else. The desktop examples draw into a window of
[Fluxion Platform](https://github.com/kisstp2006/fluxion-platform), save a
frame as a PNG with [Fluxion Image](https://github.com/kisstp2006/fluxion-image)
and write their shaders in
[Fluxion Shader](https://github.com/kisstp2006/fluxion-shader): all three are
above this package, so those examples, and the tests that open a window, are in
[Fluxion Examples](https://github.com/kisstp2006/fluxion-examples) and this
package does not name them.

## The shader contract

There is no cross-compiler here. A shader is source in the backend's own
language, and a program that ships on several backends ships each of them.
That is a seam rather than a burden: a shader compiler produces all of them
without `ShaderDesc` changing shape, and
[Fluxion Shader](https://github.com/kisstp2006/fluxion-shader) is the one
these examples use - one source in, GLSL, GLSL ES and HLSL out, plus the
locations and slots to describe the pipeline with. What has to agree between
them, whether a compiler wrote them or a person did:

| | GLSL 330 and GLSL ES 300 | HLSL 5.0 |
| --- | --- | --- |
| Vertex attribute at `location = n` | `layout(location = n) in` | semantic `ATTRn` |
| Uniform buffer in slot `n` | block named in `uniform_blocks[n]`, `std140` | `register(bn)` |
| Texture in slot `n` | sampler named in `textures[n]` | `register(tn)` and `register(sn)` |
| Fragment colour | `out vec4` | `SV_TARGET` |

Every backend has sixteen texture slots, `0` to `15` - `max_texture_slots`,
the most OpenGL 3.3 and WebGL 2 promise a fragment shader - and at least
eight uniform buffer slots, `0` to `7`: twelve on Vulkan and Direct3D 12,
fourteen on Direct3D 11. A texture slot past the last is refused when the
list is submitted.

`uniform_blocks` and `textures` exist because neither GLSL has
`layout(binding = n)`: the OpenGL and WebGL backends bind them by name once,
when the pipeline is made, and after that `setUniformBuffer(slot, ...)` means
the same thing on every API. GLSL ES is `glsl_es` rather than `glsl` because
the two are not interchangeable, even where the text below the first line is
the same: WebGL wants `#version 300 es` and a precision, and compiles a shader
without the version as GLSL ES 1.00.

**Many blocks in one buffer.** `setUniformBufferRange(slot, buffer, offset,
size)` binds a part of a uniform buffer as the block: every draw's material in
one buffer, written once, each from an offset that is a multiple of
`caps().limits.uniform_offset_alignment` - 256 on Direct3D, what the device
says on Vulkan and OpenGL. Direct3D 11 binds the part from Direct3D 11.1 on,
and copies it into a buffer of the slot's own on a runtime older than that;
Direct3D 12 binds its address; Vulkan writes it into the descriptor; OpenGL
and WebGL call `bindBufferRange`. A part is at most 65536 bytes.

**HLSL compiled once.** Direct3D 11 and 12 compile HLSL at run time with
`d3dcompiler_47.dll`, which is slow: a large pixel shader takes seconds. Give
`DeviceDesc.shader_cache` a `ShaderCache` - a `load` and a `store` the program
writes, over files or anything else - and each stage's bytecode is kept under
a SHA-256 of its source and target, and taken from there the next time,
without loading the compiler at all. Both backends compile the same way, so
they read each other's. A store hands back what it was given or nothing; the
device takes only what reads as DXBC, and compiles and keeps again what does
not. The other backends never ask: SPIR-V comes compiled, and a GL driver
keeps its own.

## The backends

| Backend | Where | Needs | How it presents |
| --- | --- | --- | --- |
| `gl` | Anywhere with OpenGL 3.3 core | `DeviceDesc.gl`: a context, current on this thread | `GlHooks.swap_buffers`: the context's own framebuffer; and another window's, in its own context sharing the device's objects, given by `WindowHooks.gl` |
| `d3d11` | Windows | Nothing; `d3d11.dll` is found at run time | A flip-model swap chain on the `HWND` in `SurfaceDesc` |
| `d3d12` | Windows | Nothing; `d3d12.dll` and `d3dcompiler_47.dll` are found at run time | A flip-model swap chain on the `HWND` in `SurfaceDesc` |
| `vulkan` | Windows, Linux, Android | A Vulkan loader, and a device with `VK_KHR_swapchain` and `VK_KHR_maintenance1` | A swapchain on the surface `SurfaceDesc.window` makes, or the one in `vulkan_surface` |
| `webgl` | A browser, from a `wasm32` build | Nothing; the page made the context, and Fluxion WebGL's glue hands it over | Returning from the frame callback; one surface, the canvas |
| `none` | Everywhere | Nothing | Nothing |

**More than one window on OpenGL.** A device's own surface is its
context's framebuffer. A surface on another window comes with that window's
own context, made to share the device's - Fluxion Platform's
`share_gl_with` - through `WindowHooks.gl`: a pass into it is drawn in its
context, and every other pass, and everything made, in the device's, which
needs `GlHooks.make_current` to come back to. The two share buffers,
textures, samplers and programs; a vertex array is each context's own, so a
pipeline gets one in each it draws in. Each switch flushes, so what one
context did the other sees. A multisampled image cannot be resolved into
another window's surface.

`Device.init(.{})` with `.backend = .auto` takes OpenGL when hooks were given,
Direct3D 11 on Windows otherwise and WebGL on the web; it never chooses
`none`, Direct3D 12 or Vulkan on its own. `Device.available()` lists what this
build could open.

**Direct3D 12 and Vulkan** draw the picture Direct3D 11 and OpenGL do - a
3D frame of a few hundred draws, with shadows, multisampling, float targets
and fog volumes, on all of them alike - and the sprites example's tests (in
Fluxion Examples) check the same for 2D. Both are narrower than Direct3D 11
in two ways: one colour attachment a pass, and pictures and volumes but no
cubes or arrays yet. Both filter anisotropically, and take a chain of
levels, written and read a level at a time, drawn into a level at a time,
and filled by `generateMips` - Vulkan blits each level down from the one
above with a linear filter, and Direct3D 12, which has no call for it, draws
each level from the one above with a shader of its own. Both draw with depth - a depth texture beside a colour target, or
alone, cleared or kept from an earlier pass - and a depth texture made
`sampled` is read after, as a shadow map: typeless on Direct3D 12, written
through a view of its depth format and read through another, and kept where a
shader reads it between passes on Vulkan. A submit does not wait for the GPU: up to four are on their
way at once, and a buffer written while the GPU may still read it is
written into another copy of its memory, which keeps the rest of its bytes -
so `updateBuffer` means what it means on Direct3D 11. Vulkan gives every
viewport a negative height, so its clip space is Direct3D's. With
`DeviceDesc.debug` it turns the Khronos validation layer on, when one is
installed.

**Static geometry stays on the card.** Vertex and index buffers with
`dynamic = false` are copied into the card's own memory - on Vulkan through
bounded staging batches, retired with the recording's fence; on Direct3D 12
through a staging buffer the open command list copies from, in list order,
so a draw recorded before a write reads the old bytes and one after it the
new. Dynamic buffers and uniform blocks stay mapped. Unified-memory devices
prefer mapped device-local memory for static geometry as well. A buffer said
to be static but written over and over is moved where the CPU writes it, on
Direct3D 12, rather than paying a copy each time. Partial writes preserve the
rest of the buffer and any draws already recorded with its previous contents.

**A multisampled target stays a render target.** Nothing samples one; it is
drawn into and resolved. Direct3D 12 keeps it in the render-target state
between passes rather than moving it to a shader resource and back, which
would make the card decompress all its samples each time.

**The card's clock.** `CommandList.timestamp(mark)` keeps the time the GPU
gets there - everything before it in the queue done - as one of the frame's
`max_timestamps` marks, and `Device.timings()` gives back the marks of the
newest frame the card has finished, in nanoseconds, without waiting: a frame
being whatever was recorded between two calls of it, a ring of four of them
on their way. What a part of a frame cost the card is the time between two
marks around it. Vulkan writes timestamp queries, Direct3D 12 resolves a
query heap into a readback buffer, Direct3D 11 times inside a disjoint query
and drops a frame whose clock changed speed, OpenGL uses its 3.3 query
counter and OpenGL ES `GL_EXT_disjoint_timer_query`; WebGL has none, and
`Features.timestamps` says which.

**A shadow map is a depth texture, a bias, and a sampler that compares.**
`DepthState.bias` and `slope_bias` push each depth a pipeline writes back -
that many of the format's smallest steps, and that much times the triangle's
depth slope - so that a surface does not shadow itself; every backend has
them. A depth texture made with `usage.sampled` is drawn into by a depth-only
pass and then bound with `setTexture` and a sampler whose `compare` is set,
which a `texture2d_shadow` in Fluxion Shader reads with `sample_compare`. For
a depth format, `FormatSupport.filterable` says such a sampler filters it.

**What the OpenGL backend cannot do**, and says so: instancing and a base
vertex in the same indexed draw (`glDrawElementsInstancedBaseVertex` is 4.2),
and a second surface. **What the Direct3D backend does differently, and
hides**: a dynamic buffer keeps a CPU copy, because a constant buffer cannot
be updated in part and a discarding map hands back nothing - so
`updateBuffer(offset, ...)` means the same thing on both.

**What the WebGL backend does differently, and hides.** WebGL 2 has no base
vertex at all, so an indexed draw with one moves the per-vertex attribute
pointers that many vertices on instead - they are written at the draw anyway,
and unlike on OpenGL 3.3 it combines with instancing. It takes no BGRA upload,
so a `bgra8_unorm` texture is stored as RGBA with red and blue swapped on the
way in. A volume or an array is made a level at a time with `texImage3D`,
written a slice at a time and drawn into a slice through
`framebufferTextureLayer`. It has no debug callback, so `DeviceDesc.debug` drains the error queue
after every submit instead. And it wants `ShaderDesc.glsl_es`: GLSL ES 3.00,
which is what Fluxion Shader writes beside its GLSL.

Off wasm, `Device` opens the WebGL backend only under test, where it talks to
Fluxion WebGL's stub. The stub draws nothing, and a program that asked for
`.webgl` on the desktop would get a device that answers every call and shows
nothing - so outside a test it gets `error.Unsupported` instead.

**Choosing a backend without the enum.** `Device.init` picks from the backends
above. A program that wants to decide some other way - by name, from a
configuration file, from what a registry holds - uses openers: `Device.opener(tag)`
returns the `Opener` of a built-in backend (`name`, `clip`, and the function that
opens it), or null if this build does not bring it, and `Device.initWith(gpa,
desc, opener)` opens a device on any opener. `Device.init` is `initWith` on the
opener it chose.

**Adding a backend** is one file that fills `backend.Vtable` and an `Opener`
that says how to open it. It does not have to be in this library:
`initWith` takes an opener from anywhere, and the device reports it as
`Backend.other`, with the opener's `name` in `info()` and its `clip` from
`Device.clip()`. The list a backend receives has already been validated; what
it has to get right is its own API, and the top-left origin. Vulkan and Direct3D
12 record the same list into a real command buffer, which is why the list
exists. A backend that lives here also gets a case in `Device.opener`.

## Examples

The first two are in [Fluxion Examples](https://github.com/kisstp2006/fluxion-examples)
and run from there; the web one is built here, because it needs nothing
above this package.

| Example | What it shows |
| --- | --- |
| `zig build example-rhi` | Which backends this build has; a frame validated against `none`; a triangle through Direct3D's software rasteriser with no window anywhere, printed as text. |
| `zig build example-rhi-sprites` | 2D: two dozen textured sprites bouncing in a window, in one instanced draw, with alpha blending and a top-left orthographic matrix, from one shader source compiled into every language and an atlas read off the disk. `-- --backend gl`, `d3d11`, `d3d12` or `vulkan`; `-- --capture out.png` draws one frame to a file instead. |
| `zig build example-web` | The WebGL backend in a browser, built into `zig-out/web` with a page and Fluxion WebGL's glue. It checks its own work before drawing anything - a pattern drawn into a texture and read back - and puts the verdict on the page. Serve the directory and open it; see below. |

The web example's check is the test a stub cannot be. Before the first frame
it draws four cells into a 64-pixel texture and reads it back: two from one
instanced draw out of an atlas uploaded as BGRA, one from an indexed draw
whose square starts four vertices into its buffer, and one through a scissor
rectangle with black left beside it. Every cell is chosen by an integer
attribute, the target size comes from a uniform block, and the atlas is read
through a sampler - so a swap of red and blue gone wrong, a base vertex not
applied, and a rectangle measured from the bottom each show as one wrong
pixel, named in the console. Then it draws the same pattern on the canvas,
four times the size, and sprites crossing the rest of it, every frame. The
suite builds it for `wasm32-freestanding`, which is what compiles the backend
for the target it exists for.

The sprite example loads `examples/rhi/atlas.png` at run time, which is why it
wants to be run from the root of Fluxion Examples; `-- --atlas PATH` says
otherwise. The file there was written by the example itself, and
`-- --write-atlas examples/rhi/atlas.png` writes it again - so the one binary
is not one nobody can account for.

`examples/rhi/window.zig` is the window and the device on it, through Fluxion
Platform: the `GlHooks` for one backend and the `HWND` for the other, and the
`TestDevice` every test that needs a real GPU opens - OpenGL on a hidden
window, Direct3D on WARP.

The tests draw. The library's own suite draws a triangle through Direct3D on
WARP and reads it back; the window's suite (in Fluxion Examples) draws the same triangle through
OpenGL, checks that the point is at the top and that a scissor rectangle
counts from the top left; the sprite example renders its frame on both
backends and checks that the two pictures agree to within a rasteriser's
rounding. On a machine without a display or a GPU, each of those skips rather
than fails, and the `none` backend carries the validation tests everywhere.

## Build

```bash
zig build test                  # run the test suite
zig build bench                 # draws, state changes, uploads per backend (-- --out rhi.json)
zig build example-web           # the WebGL backend, into zig-out/web
zig build docs                  # generate API docs into zig-out/docs
```

and, in Fluxion Examples:

```bash
zig build example-rhi           # the tour, no window
zig build example-rhi-sprites   # sprites in a window, default backend
zig build example-rhi-sprites -- --backend gl
zig build examples              # every example of every library, frames to zig-out/
```

A page cannot load a module from `file://`, so the web example wants a
server - any that sends `.js` as JavaScript:

```bash
python -m http.server 8000 --directory zig-out/web
```

## Licence

`BSD-2-Clause`. See [LICENSE](LICENSE).

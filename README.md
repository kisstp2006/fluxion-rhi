# Fluxion RHI

One way to draw, on whichever API the machine has: a C core with a C3 module
and a C# layer over it.

OpenGL 3.3 and OpenGL ES 3.0 on a context somebody else made, Direct3D 11 and
12 on Windows, Vulkan wherever a loader is, WebGL 2 in a browser, and a
backend that draws nothing for build servers and tests. A frame is a list of
commands checked once, by the core, and handed to the backend whole: the same
answer on every backend, and a list a backend can take for granted.

Beyond drawing, where the card has it: compute and storage, indirect and mesh
draws, bindless tables, a second queue with fences, pipelines kept between
runs, HDR surfaces, a picture that sets a pass's shading rate, and ray meshes
and scenes that shaders trace rays through, with the caps saying which device
has what.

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

### Beyond drawing

```c
/* draws: FX_RHI_STORAGE_BUFFER with FX_RHI_BUFFER_INDIRECT, a draw an object */
fx_rhi_begin(device);
fx_rhi_cmd_barrier_buffer(device, draws, FX_RHI_ACCESS_STORAGE);
fx_rhi_cmd_set_pipeline(device, cull);                /* a compute pipeline */
fx_rhi_cmd_set_storage_buffer(device, 0, draws, 0, 0);
fx_rhi_cmd_dispatch(device, objects / 64, 1, 1);
fx_rhi_cmd_barrier_buffer(device, draws, FX_RHI_ACCESS_READ);
fx_rhi_cmd_begin_pass(device, &pass);
fx_rhi_cmd_set_pipeline(device, scene);
fx_rhi_cmd_set_vertex_buffer(device, 0, vertices, 0);
fx_rhi_cmd_set_index_buffer(device, indices, FX_RHI_INDEX_U32);
fx_rhi_cmd_draw_indexed_indirect(device, draws, 0, objects, 0, (fx_rhi_buffer){0}, 0);
fx_rhi_cmd_end_pass(device);
fx_rhi_submit(device);
```

Outside a pass a pipeline and its bindings are a dispatch's, inside one a
draw's. Every buffer and texture shaders write is in one of two accesses,
`READ` (draws, dispatches, copies and indirect arguments read it) or
`STORAGE` (bound for shaders to write), and starts in `READ`; a barrier moves
it from one to the other, or from writing to writing, and the core keeps
where each one is. So a storage write without its barrier, a dispatch inside
a pass or an offset off `limits.storage_offset_alignment` is refused like any
other mistake, on every backend; the backends only record what the core
hands them. `fx_rhi_read_buffer` gives back what the GPU left in a buffer,
once everything submitted is done. `fx_rhi_read_buffer_later` copies the same
bytes behind the work submitted so far without waiting for it, and
`fx_rhi_take_readback` hands them over once the GPU is past the copy, never
waiting, so a renderer can read what a frame measured a frame or two later;
Direct3D 11, 12 and Vulkan copy storage buffers that way, and anything else is
read at once.

A binding ends with its pass, or its submit, and a storage or texture slot
lets go of what a barrier takes away from it. What a shader reads from a
storage slot nothing was bound to is zero and what it writes there goes
nowhere, on every backend (on Vulkan by `VK_EXT_robustness2`; a device without
it, as some phones are, may read in one empty slot what was written to
another). A uniform slot nothing was bound to in a submit reads as zeros. A ray
scene a shader reads has to be bound: Direct3D 12 keeps an address there with
no way to say none, and a card may stop at it.

`fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, wait, &done)` sends a list of
dispatches to a second queue, which runs beside the one that draws; the fence
it gives back is what another submit waits for, or what
`fx_rhi_fence_reached` and `fx_rhi_wait_fence` ask after on the CPU. A
bindless table (`fx_rhi_create_bindless`) holds textures and samplers a shader
picks by index. A place in it is written while nothing in flight reads it, so
one that is let go waits for its point: `fx_rhi_point_now` says how far the
device was given work, on every queue and handed over or not, and
`fx_rhi_point_passed` whether the GPU is past that, never waiting. A point is
of what was submitted, so it is taken after the last list that names the
place, not while one is still recorded:

```c
fx_rhi_submit(device);                                                    /* the last list that read place */
leaving[count++] = (struct leaving){place, fx_rhi_point_now(device)};
/* each frame, the oldest first */
while (first < count && fx_rhi_point_passed(device, leaving[first].point)) free_place(leaving[first++].place);
```

`fx_rhi_cmd_draw_mesh` draws with a task and a mesh stage in
place of vertices. `fx_rhi_set_color_space` remakes a surface in scRGB or
HDR10 where `fx_rhi_surface_color_spaces` says the display takes it, and
`fx_rhi_surface_format` names the format its pipelines draw in.

`fx_rhi_cmd_upscale` makes a frame drawn smaller into a larger one from it
and the frames before, by AMD FidelityFX Super Resolution 3.1: colour, depth
and motion in `READ`, the output in `STORAGE`, and the projection's jitter,
the motion's scale and the camera's planes beside them. The frames before
are the output texture's own, made the first time and again when the flags
change or the drawn size grows past them, and gone with the texture. AMD's
`amd_fidelityfx_dx12.dll` and `amd_fidelityfx_vk.dll`, as AMD builds and
signs them, are opened from the folder this library is in; where they are
not, there is no upscaler. AMD's Vulkan library takes what a device lists as
turned on, so a Vulkan device turns on the half floats, 16-bit integers and
storage, subgroup sizes, and the old names of the memory requirements and
dedicated allocations wherever it lists them.

A pass may be shaded more coarsely in some places than others, as a small
picture says, a byte for each tile of `limits.shading_rate_tile` pixels a
side:

```c
uint32_t tile = fx_rhi_device_caps(device)->limits.shading_rate_tile;   /* 0 where there are no rates */
fx_rhi_texture_desc desc = {.width = (width + tile - 1) / tile, .height = (height + tile - 1) / tile,
                            .format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE,
                            .data = rates, .data_size = sizeof rates};  /* a byte a tile: an fx_rhi_shading_rate */
fx_rhi_create_texture(device, &desc, &picture);
pass.shading_rate = picture;                                            /* of this pass alone */
```

`FX_RHI_SHADE_2X4` is two pixels across and four down for each run of the
fragment shader, and so on for `1X1`, `1X2`, `2X1`, `2X2`, `4X2` and `4X4`;
`limits.shading_rates` has a bit for each the device has (the three with a
four in them are not everywhere). The byte is the height's power of two in
its low two bits and the width's in the next two: Direct3D 12's own, and the
one Vulkan's fragment shading rate attachments read, so nothing is converted,
and a compute shader may write the picture too, made with
`FX_RHI_USAGE_STORAGE` and moved to `READ` before the pass. The picture alone
decides, whatever rate a vertex or mesh stage gives, and the rate ends with
the pass; a pass that names no picture shades every pixel, on every backend.
Depth, stencil and coverage stay a pixel's own (a sample's, multisampled), so
edges are as sharp as before. A multisampled target may be shaded more finely
than the picture says, as a run takes only so many samples (at 4 samples WARP
and a GTX 1660 Ti go no coarser than four pixels a run). Its depth may also
differ, in the last bits, from the same draw's in a pass with no picture (it
does on WARP): where one pass tests `EQUAL` against another's depth, give both
a picture, of `1X1` where every pixel is to be shaded. A `discard` throws away
all the pixels its run would have coloured, so cut-out shapes get coarse
edges. A depth the shader writes itself is one for all of them on some devices
(WARP), and makes others (NVIDIA's) shade every pixel. What a shader counts or
writes to storage, it does once a run. `FX_RHI_R8_UINT` is read and written,
never filtered, blended or drawn into, and OpenGL and WebGL do not have it.

### Rays

```c
/* Once: vertices, indices and instances are made with FX_RHI_BUFFER_RAYS. */
fx_rhi_ray_range range = {.index_count = index_count};
fx_rhi_create_ray_mesh(device, &(fx_rhi_ray_mesh_desc){.ranges = &range, .range_count = 1, .vertex_stride = 32,
    .vertex_count = vertex_count, .index_format = FX_RHI_INDEX_U32, .flags = FX_RHI_RAY_COMPACTABLE}, &mesh);
fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = 1024}, &scene);
fx_rhi_ray_info info;
fx_rhi_ray_mesh_info_of(device, mesh, &info);         /* info.address is an instance's mesh */

fx_rhi_begin(device);
fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, 0, indices, 0, FX_RHI_RAY_BUILD);
fx_rhi_cmd_build_ray_scene(device, scene, instances, 0, instance_count);
fx_rhi_cmd_set_pipeline(device, shadows);             /* a compute pipeline */
fx_rhi_cmd_set_ray_scene(device, scene);              /* t0 of space 2 */
fx_rhi_cmd_set_storage_texture(device, 0, shadow, 0);
fx_rhi_cmd_dispatch(device, width / 8, height / 8, 1);
fx_rhi_submit(device);
```

A ray mesh is triangles in ranges of an index buffer, each solid or cut out
(a shader is asked about every triangle of it a ray meets, for leaves and
fences); a ray scene is instances of ray meshes, each an
`fx_rhi_ray_instance` of 64 bytes in a buffer the CPU or a shader wrote: where
it stands, a number of the caller's, a mask, flags and its mesh's address.
`fx_rhi_cmd_set_ray_scene` gives a dispatch, or a pass's draws, the scene
their shaders trace with HLSL's `RayQuery`. Two capabilities tell what a card
does: `FX_RHI_FEATURE_RAY_STRUCTURES` builds, and
`FX_RHI_FEATURE_RAY_QUERIES` traces too. Direct3D 12 has both, Vulkan the first
alone.

A mesh made with `FX_RHI_RAY_REFITTABLE` is refitted (`FX_RHI_RAY_REFIT`) where
its vertices moved, for less than a build. One made with
`FX_RHI_RAY_COMPACTABLE` is told by the GPU, some frames after its build, how
little memory it needs: `fx_rhi_ray_mesh_info_of` never waits, and once its
`compacted_bytes` is not zero `fx_rhi_cmd_compact_ray_mesh` moves the mesh
there. Its address is then another, asked after the submit, for the instances
to be given; a scene is built again after any mesh in it was built, refitted
or compacted. The memory builds work in and the barriers between builds and
tracing are the library's own. Building goes on the graphics queue; the
compute queue may trace what a fence it waits for says is built.

## When the card stops

A card may stop at what it was given, or get stuck in it, and the program
sees no more than a call that says `FX_RHI_DEVICE_LOST`, or one that does not
come back. `fx_rhi_device_diagnostics` then says why the device went, as far
as the system knows, and on Direct3D 12 what it was at: the parts of the
frame that had begun and not ended, by the names `fx_rhi_cmd_name` gave them.

```c
static void tell(void *context, const char *sentence) { log_line(context, sentence); }

fx_rhi_teller teller = {log, tell};
fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D12, .teller = &teller}, &device);

fx_rhi_cmd_name(device, "the sun's shadows");           /* before the pass and its barriers */
```

```
the graphics card has got nothing done for 10 s; it was past "the sky" and had not begun "the sun's shadows"
```

Every wait of the library's own for the card, in a read, a submit, a present
or a close, has an end on Direct3D 12 and Vulkan. After ten seconds in which
the card got nothing done the teller hears of it, on the thread that waits.
After a minute the device is given up and lost; on a software device, and
with a debugger on the process, the wait goes on. Giving up on Direct3D 12
removes the device, which Direct3D shares among all that one process opened on
a card, so they are all lost with it. Direct3D 11 is told of and never given
up, as it does not say how far the card is.

What a card gets done is seen where a named part, a pass or a submit begins or
ends on Direct3D 12, and where what was handed over at once (by a present, a
flush, a submit with a fence) is done on Vulkan. A card that comes to the next
of these within the minute is waited for as long as it takes; a program whose
one dispatch, or on Vulkan whose one frame, takes longer splits it, and one
that lets others use the device's queue (`fx_rhi_device_native`) minds what
they make it wait for: a queue that stands on another's fence for a minute is
a card that got nothing done.

The first call that hands a lost device its work, waits for it or shows what
it drew says `FX_RHI_DEVICE_LOST`, and from then on so does every submit,
present, resize, flush and wait, and whatever else fails on it; Direct3D 11
alone takes submits without a word, and tells at a present or a flush. What
needs nothing of the card may still succeed (a uniform buffer written, a
sampler made), a readback never comes, and closing works as ever. The device
is lost for good: a program opens another.

What the card is at is kept on every Direct3D 12 device and not only on one
opened with `debug`: as each named part begins and as it ends, the card
writes the part's number into memory of the process's own, which outlives the
device. A submit without a name is told of by its number, and so is each of
its passes. A name costs about 0.4 µs of recording, so it is for a frame's few
dozen parts and not for its draws; it is cut to `FX_RHI_MAX_NAME` bytes. The
other backends let names by. A device opened with `debug` also says which
command in the part it was, and whose memory it reached for in vain.

## Sharing the device with an XR runtime

An OpenXR runtime draws on the card it names and takes the application's
device on that card. Six things in the header make that work on Direct3D 11,
12 and Vulkan. GL, GLES, WebGL and `NONE` have none of this: opening with a
LUID and wrapping a texture are `UNSUPPORTED`, `fx_rhi_device_native` returns
`false`, `fx_rhi_native_format` and `fx_rhi_texture_native` return 0, the
Vulkan hooks are ignored, and a flush is `OK`.

| Call | What it does |
| --- | --- |
| `fx_rhi_device_desc.adapter_luid` | Opens the device on the card with that LUID, the one the runtime names. It wins over `adapter`, is refused with `software` (`INVALID_ARGUMENT`), and is `NO_DEVICE` where no card has it. |
| `fx_rhi_device_native`, `fx_rhi_native_device` | The device, queue and LUID to give the runtime; on Vulkan also the instance, physical device and queue family and index. |
| `fx_rhi_native_format` | A format as the runtime's swapchain format list names it: a `DXGI_FORMAT` or a `VkFormat`. |
| `fx_rhi_device_desc.vulkan`, `fx_rhi_vulkan_hooks` | For `XR_KHR_vulkan_enable2`: the runtime makes the instance and device from the create infos the device gives it, and names the card. With hooks set the device does not pick a card itself, so `adapter` and `adapter_luid` choose nothing. |
| `fx_rhi_wrap_texture`, `fx_rhi_outside_texture_desc`, `fx_rhi_outside_state` | A swapchain image as a texture, and `fx_rhi_texture_native` gives a texture's own image back. |
| `fx_rhi_flush` | Hands everything submitted so far to the queue now, without waiting and without a surface, so the runtime finds the frame there before it takes a swapchain image back. |

A wrapped image is in the state it arrived in between submits, and every
submit hands it back in that state, whatever barriers moved it on the way.
One handed back as `RENDER_TARGET` or `DEPTH_WRITE` is drawn into and copied
but refused for sampling; one handed back `SAMPLED` is sampled. A usage of zero
is the one the state implies, and only a usage with sampling gets shader views,
so an image made without shader access wraps as it is. Destroying the wrapper,
or closing the device, leaves the image to its owner. Destroying the wrapper
waits for the GPU where the backend needs it, so the runtime may destroy its
swapchain straight after.

Direct3D 12 and Vulkan record lazily: `fx_rhi_submit` checks the frame's list
and records it, and the queue gets it at the next `fx_rhi_present`,
`fx_rhi_flush`, `fx_rhi_submit_to` with a fence, a read that waits for the GPU,
`fx_rhi_read_buffer_later` or `fx_rhi_device_timings`, and on Vulkan when the
wrapper of an outside image is destroyed. So an integration calls
`fx_rhi_flush` before it releases a swapchain image to the runtime. On
Direct3D 11 it flushes the context.

## Sharing pictures with another program

Two programs on one card can share a picture on Windows: one draws into it and
the other shows it, and nothing is copied. An editor shows a game in its own
window so, and a game that hangs or is ended takes nothing of the editor with
it. The picture is made on Direct3D 12 and opened on Direct3D 11, 12 or Vulkan.

| Call | What it does |
| --- | --- |
| `fx_rhi_create_shared_texture` | A picture to share and a Windows handle to it: D2, one level, not multisampled, in a colour format, without data. |
| `fx_rhi_open_shared_texture` | The same picture in the other program, by a handle good there; both say its width, height and format. |
| `fx_rhi_create_shared_fence`, `fx_rhi_open_shared_fence` | A number both see that only grows. Without a handle it is one device's own. |
| `fx_rhi_signal_shared_fence` | The number to reach once the card has done everything submitted so far. |
| `fx_rhi_shared_fence_value` | How far it is, never waiting. |

```c
/* the program that shows */
fx_rhi_create_shared_texture(device, &shape, &picture, &picture_handle);
fx_rhi_create_shared_fence(device, &drawn, &drawn_handle);
/* DuplicateHandle gives both to the other program, opened on the same card
 * (fx_rhi_device_desc.adapter_luid); each program closes its own with CloseHandle */

/* the program that draws, after the frame's submit */
fx_rhi_signal_shared_fence(device, drawn, ++frame);

/* the program that shows, each frame */
uint64_t reached = fx_rhi_shared_fence_value(device, drawn);
```

Nothing but the fence keeps the two off the picture at once, so one shares a
few pictures and goes round them: the drawing program takes one that is free,
the showing one shows the newest whose value is reached, and gives the one
before back once a fence of its own says that its last frame with it is done.
Then nobody waits for anybody. Once the device of either has stopped, the
number is `UINT64_MAX`: what was still to be drawn is then not drawn.

## The shader contract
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
| Storage buffer in slot `n`, read-only or not | | `RWByteAddressBuffer`, `register(un)` | set 2, binding `n` |
| Storage texture in slot `n` | | `RWTexture2D`, `register(u(8 + n))` | set 2, binding `8 + n`, its format named |
| Bindless table | | an unbounded `Texture2D` array at `register(t0, space1)` and a `SamplerState` array at `register(s0, space1)` | set 3: samplers at binding 0, sampled images at 1, as many as the table holds |
| Task and mesh stages | | DXIL in `fx_rhi_shader_desc.dxil`, shader model 6.5 | `TaskEXT` and `MeshEXT` |
| Ray scene | | `RaytracingAccelerationStructure`, `register(t0, space2)`, traced with `RayQuery` in DXIL of shader model 6.5 | Bound by no backend yet; Fluxion Shader names it set 2, binding 12 |

Sixteen texture slots on every backend, and at least eight uniform buffer
slots: twelve on Vulkan and Direct3D 12, fourteen on Direct3D 11. A part of a
uniform buffer (`fx_rhi_cmd_set_uniform_buffer` with an offset and a size) is
at most 65536 bytes, from an offset that is a multiple of
`limits.uniform_offset_alignment`.

Eight storage buffer slots and four storage texture slots where
`limits.max_storage_buffers` and `max_storage_textures` say so. A storage
buffer is raw bytes (`ByteAddressBuffer` in HLSL) on every backend, and one a
shader only reads is a storage buffer too: bound with
`fx_rhi_cmd_set_storage_buffer` and in `STORAGE` like one it writes, since a
texture slot holds textures. A shader may ask a buffer its length
(`GetDimensions`, `OpArrayLength`), which is the part bound's; so Direct3D 12
binds each through a raw view in a table of one - made the first time that
part is bound, kept until the buffer goes, 16384 at once - rather than as a
root UAV, which has no size to ask. A storage texture is one level of a texture made with
`FX_RHI_USAGE_STORAGE`, in a format whose support has
`FX_RHI_FORMAT_STORAGE`, and a SPIR-V one names its format
(`[[spv::format_rgba8]]` for glslang).

A bindless table's textures and samplers are two arrays, and a shader pairs
any texture with any sampler by index: Direct3D 12's sampler heap holds
2048, which a sampler for each of thousands of textures would not fit in,
and a few samplers serve them all. HLSL is compiled for shader
model 5.0, and on Direct3D 12 for 5.1 where the source names a register space
or a pixel stage writes storage. Direct3D 12 takes task and mesh stages, and
those that trace rays, compiled already, as DXIL, since `d3dcompiler_47.dll`
does not know them. The tests' shaders are in `Data/Base/Shaders/Tests`,
their SPIR-V and DXIL built by `Tools/Shaders/compile-test-shaders.ps1`; the C# tests compile the `.fxs`
ones there with Fluxion Shader and run them on each backend that has what
they use - storage, bools and small matrices in a buffer, the bindless table
from a dispatch, a draw and meshlets - so the two keep to one contract.

Direct3D compiles HLSL at run time with `d3dcompiler_47.dll`, which is slow.
`fx_rhi_device_desc.shader_cache` keeps each stage's bytecode under a SHA-256
of its source and target and takes it from there the next time, without
loading the compiler; Direct3D 11 and 12 read each other's.
`fx_rhi_hlsl_precompile` compiles a stage into that cache with no device, as a
device would and under the same key, from any thread: a program that starts
with no cache can compile what it will draw on every core at once, rather
than a stage at a time on the device's thread. Where
`FX_RHI_FEATURE_PIPELINE_CACHE` says so, Direct3D 12 (a pipeline library) and
Vulkan (a pipeline cache) keep the driver's compiled pipelines there too,
under a key of the card and the driver, read at open and written at close.
From C#, `Device.ShaderCache` is the cache a device was opened with, for what
compiles its shaders - Fluxion Shader's DXIL, say - to keep them there too.

A texture or a buffer of many megabytes takes the driver milliseconds to make.
`fx_rhi_begin_texture` and `fx_rhi_begin_buffer` check it on the device's
thread, `fx_rhi_make_store` has the driver make it on any thread, and
`fx_rhi_finish_texture` and `fx_rhi_finish_buffer` give the handle on the
device's thread again; Direct3D 11, Direct3D 12 and Vulkan make it beside the
frames, OpenGL and WebGL, whose context is one thread's, in the finishing. It
is begun without data. From C#, `Device.BeginTexture` and
`Device.BeginBuffer`, on the thread pool or a scheduler of yours.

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
installed. Its clip space is Direct3D's (a negative viewport height). It
makes a surface's swapchain when a pass first draws into the surface, so a
surface that is only asked about costs none. NVIDIA's driver presents through
a Direct3D 12 queue of its own and leaves work there that only the device's
first present finishes; with the Direct3D 12 debug layer on anywhere in the
process, a device that made a swapchain and never presented dies in
`vkDestroyDevice`.

**The card's clock.** `fx_rhi_cmd_timestamp(mark)` keeps the time the GPU gets
there, and `fx_rhi_device_timings` gives back the newest finished frame's
marks in nanoseconds, never waiting. Vulkan, Direct3D 11 and 12 and OpenGL
have it; WebGL does not, and `FX_RHI_FEATURE_TIMESTAMPS` says which.

**Beyond drawing.** What each backend has, where the card and driver have it
too; OpenGL, OpenGL ES, WebGL and `none` have none of it and refuse it as
`FX_RHI_UNSUPPORTED`. `fx_rhi_device_desc.adapter` picks the card that uses
least power where there are two.

| `FX_RHI_FEATURE_` | Direct3D 11 | Direct3D 12 | Vulkan |
| --- | --- | --- | --- |
| `COMPUTE`: dispatches, storage, atomics, barriers | Yes; storage textures from feature level 11.1 | Yes; storage textures from resource binding tier 2 | Yes |
| `GRAPHICS_STORAGE`: storage in vertex and pixel stages | No | Yes | With `vertexPipelineStoresAndAtomics` and `fragmentStoresAndAtomics` |
| `INDIRECT`: draws and dispatches from a buffer | Yes | Yes | With `multiDrawIndirect` and `drawIndirectFirstInstance` |
| `INDIRECT_COUNT`: as many draws as a buffer counts | No | Yes | With `drawIndirectCount` |
| `MESH_SHADERS` | No | With mesh shader tier 1 | With `VK_EXT_mesh_shader` |
| `BINDLESS` | No | From resource binding tier 2 | With descriptor indexing, updated after bind |
| `ASYNC_COMPUTE`: a compute queue and fences | No | Yes | A compute family's queue, or a second queue of the graphics family |
| `PIPELINE_CACHE` | No | A pipeline library | A pipeline cache |
| `HDR`: scRGB and HDR10 surfaces | Where the display takes them | Where the display takes them | With `VK_EXT_swapchain_colorspace`, where the display takes them |
| `UPSCALE`: AMD FSR 3.1 | No | With `amd_fidelityfx_dx12.dll` beside this library, on Windows | With `amd_fidelityfx_vk.dll` beside this library, on Windows |
| `RAY_STRUCTURES`: ray meshes and scenes built, refitted and compacted | No | From ray tracing tier 1.0 | With `VK_KHR_acceleration_structure`, `VK_KHR_deferred_host_operations` and `bufferDeviceAddress` |
| `RAY_QUERIES`: rays traced from compute and fragment shaders | No | From ray tracing tier 1.1, with shader model 6.5 | No: binding a scene takes `VK_KHR_ray_query`, and no card this was tested on has it |
| `SHADING_RATE`: a picture sets a pass's rates | No | With variable shading rate tier 2 | No: Fluxion Vulkan has no `vkGetPhysicalDeviceFragmentShadingRatesKHR` to ask which rates there are |
| `OPENS_SHARED`: pictures and fences another program shares | With Direct3D 11.4, on Windows since 2017 | Yes | With `VK_KHR_external_memory_win32` and `VK_KHR_external_semaphore_win32`, where the driver takes Direct3D 12's |
| `MAKES_SHARED`: and made for it | No | Yes | No |

On Direct3D 12 each ray mesh and scene is a resource of its own, which takes
whole 64 KiB pages of the card's memory whatever its `bytes` say: a mesh of a
few triangles costs as much as one of a few hundred. On Vulkan each is an
allocation of its own, as every buffer and texture is, and some drivers allow
no more than 4096 of those at once. Up to 65536 meshes made with
`FX_RHI_RAY_COMPACTABLE` can be alive at once; the next is refused as out of
memory. On a GTX 1660 Ti the sizes are the same on both: a mesh of 4608
triangles is 350976 bytes, compacted 295424, and a scene of 96 instances 16640.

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

Compute, storage, indirect and mesh draws, bindless tables and the async
queue cost these cases nothing. Against ddb27c5, the commit before them, the
median of five runs taken in turn:

- `none`: 2000 draws submitted in 8.5 µs (was 9.0); with state changes,
  34.3 µs (was 33.4, within the runs' spread).
- Direct3D 11: 2000 draws submitted in 25.5 µs (was 30.6).
- Direct3D 12: 2000 draws finished in 192 µs (was 200); the windowed frame
  in 218 µs (was 240).
- Vulkan: 2000 draws with state changes submitted in 2.1 ms (was 3.2).
- OpenGL and OpenGL ES: even. Their 4 MiB uploads move by up to 15% from run
  to run on the same code.

The core checks a draw with one mask test against what the pass has bound,
and each backend looks in line at whether a draw binds anything new, with
the work for what changed in a function of its own.

Direct3D 12's storage buffers through raw views in place of root UAVs, against
7a16b41, five runs taken in turn: every case even or faster (state changes
submitted 0.81 → 0.68 ms, finished 1.27 → 1.09 ms), but 2000 draws submitted,
43 → 48 µs, where nothing new runs; a build of 7a16b41 with one unused
function added reads 46.5 µs, so most of that is where the code lands.

## Layout

| Folder | What is in it |
| --- | --- |
| `Code/RendererRHI/` | The C headers (`fluxion_rhi.h`, and `fluxion_rhi_backend.h` for a backend of one's own), the C3 module (`C3/`) and the C# layer (`Managed/Fluxion.Rhi/`). |
| `Code/RendererRHI/Implementation/` | The core (the device, handles, recording, validation, readback and timing), the backend that draws nothing (`Null/`), and each API's part: `GLCommon/` (what OpenGL and WebGL share), `GL/`, `WebGL/`, `D3DCommon/` (what Direct3D 11 and 12 share), `D3D11/`, `D3D12/` and `Vulkan/`. |
| `UnitTests/RendererTest/RHI/` | The C tests (on `none`, against scripted drivers, on this machine's GPU, and Direct3D's and Vulkan's part from the inside), the C3 and the C# tests. |
| `Tools/Bench/`, `Tools/Common/` | The benchmark, the hidden OpenGL (or ES) window it and the GPU tests draw on, and the Direct3D 12 debug layer's messages the GPU tests check. |
| `Data/Base/Shaders/` | The shaders the code embeds: Direct3D 12's mipmaps, the benchmark's and the tests'. |
| `Tools/Shaders/` | `compile-test-shaders.ps1`, which builds the tests' SPIR-V (glslang) and DXIL (the Windows SDK's dxc). |

## Build

```bash
zig build test                    # the C API on none, the GL and WebGL rules, Direct3D on WARP
zig build test-gpu                # every backend this machine has, on its GPU, and beyond drawing on each card
zig build test-inside             # what a frame does not show: waiting for a card that stands still, names, lost devices (in test-gpu too)
zig build test-rays               # ray meshes and scenes on Direct3D 12's software device (test-gpu: on each card, and on Vulkan, too)
zig build native                  # fluxion_rhi (shared) and fluxion_rhi_static
zig build native -Dffx=<folder>   # and AMD's two FSR DLLs from <folder> beside the shared one
zig build native -Dtarget=wasm32-freestanding
zig build test-c3 -Dc3c=<c3c>     # the C3 module, on none and on each card
zig build test-managed            # the C# layer (.NET 10), on none and on each card
zig build bench [-- --out rhi.json]
```

On an x86-64 computer it is built for processors with AVX2 and FMA (x86-64-v3),
whichever computer that is. `-Dcpu=` names another, `-Dcpu=native` its own; with
`-Dtarget=` alone it is the plainest of that kind.

Nothing a system may not have is linked: OpenGL's commands, `d3d11.dll`,
`d3d12.dll`, the shader compiler and the Vulkan loader are opened at run time
through [Fluxion Dyn](https://github.com/kisstp2006/fluxion-dyn), and a missing
one is a backend that does not open.

The Zig API (`src/`) was replaced by this C core on 2026-12-07; a Zig program
uses the C header (`@cImport` or `addTranslateC`). Versions up to 0.2 are the
Zig library.

## Licence

MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). AMD FidelityFX SDK 1.1.4, whose
DLLs `-Dffx` installs and the C# layer copies, is MIT licensed by AMD; it is
not part of this repository.
